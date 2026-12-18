"""NemoChonk Nano image preprocessing: unholy-vision-test nemochonk vs vLLM + mistral-common, bit for bit.

    /work/env/nemochonk/bin/python tools/ref/nemochonk_vision_compare.py --tool build/unholy-vision-test \
        --tekken /scratch/models/nemochonk-nano-95b-a7b-preview/tekken.json --out /work/runs/<day>/nemochonk-vision

The reference side is what vLLM's Mistral path does with an image URL: ImageMediaIO (Pillow open, ImageOps.exif_transpose,
convert_image_mode to RGB with transparency composited onto white; the functions are copied below from the fork's
vllm/multimodal/image.py), then mistral-common's ImageEncoder from the checkpoint's tekken.json (token grid, cv2 INTER_AREA
resize, CLIP normalisation). Generates test images (growing, shrinking, integer-scale and mixed resizes, tiny and extreme
sizes, every EXIF orientation in JPEG / PNG / WebP, XMP orientation, alpha and tRNS transparency, grey, palette, CMYK,
16-bit grey), runs both sides on the same bytes and compares the decoded RGB, the grid and the float32 pixels.
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps


# ---- vLLM's image loading (vllm/multimodal/image.py, Apache-2.0) -----------------------------------------------------
def normalize_image(image):
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    return image


def rgba_to_rgb(image, background_color=(255, 255, 255)):
    assert image.mode == "RGBA"
    converted = Image.new("RGB", image.size, background_color)
    converted.paste(image, mask=image.split()[3])
    return converted


def _has_transparency(image):
    if image.mode in ("RGBA", "LA", "PA"):
        return True
    return "transparency" in getattr(image, "info", {})


def convert_image_mode(image, to_mode, background_color=(255, 255, 255)):
    if to_mode == "RGB" and _has_transparency(image):
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        return rgba_to_rgb(image, background_color)
    if image.mode == to_mode:
        return image
    return image.convert(to_mode)


def vllm_load(data):
    image = Image.open(io.BytesIO(data))
    image = normalize_image(image)
    image.load()
    return convert_image_mode(image, "RGB")


# ---- test images --------------------------------------------------------------------------------------------------
def make_rgb(rng, w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 255 // max(w - 1, 1), yy * 255 // max(h - 1, 1), ((xx + yy) * 7) % 256], -1)
    noise = rng.integers(0, 256, size=(h, w, 3))
    mask = rng.random((h, w, 1)) < 0.3
    return np.where(mask, noise, base).astype(np.uint8)


def exif_with_orientation(o):
    e = Image.Exif()
    e[0x0112] = o
    return e


def cases(out):
    rng = np.random.default_rng(7)
    items = []

    def add(name, im, fmt, **kw):
        path = os.path.join(out, f"{name}.{fmt.lower()}")
        im.save(path, fmt, **kw)
        items.append((name, path))

    rgb = lambda w, h: Image.fromarray(make_rgb(rng, w, h))  # noqa: E731
    for w, h in [(640, 480), (500, 1000), (1000, 500), (10, 10), (1, 1), (3000, 2500), (333, 701), (1, 200),
                 (4000, 20), (20, 4000), (1600, 100), (100, 1600), (560, 280), (1540, 1540), (1541, 1541),
                 (3080, 2240), (4620, 3360), (2000, 700), (1555, 30), (29, 29), (57, 85), (6000, 4000)]:
        add(f"rgb-{w}x{h}", rgb(w, h), "PNG")
    add("jpeg-777x555", rgb(777, 555), "JPEG", quality=90)
    add("jpeg-grey-400x300", rgb(400, 300).convert("L"), "JPEG", quality=90)
    add("jpeg-cmyk-321x123", rgb(321, 123).convert("CMYK"), "JPEG", quality=90)
    for o in range(1, 9):
        add(f"jpeg-orient{o}-300x200", rgb(300, 200), "JPEG", quality=92, exif=exif_with_orientation(o))
    add("png-orient6-301x157", rgb(301, 157), "PNG", exif=exif_with_orientation(6))
    add("webp-orient8-210x330", rgb(210, 330), "WEBP", lossless=True, exif=exif_with_orientation(8))
    xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description tiff:Orientation="3"/></rdf:RDF></x:xmpmeta>'
    add("jpeg-xmp-orient3-250x190", rgb(250, 190), "JPEG", quality=90, xmp=xmp)
    rgba = rgb(640, 480).convert("RGBA")
    rgba.putalpha(Image.fromarray((np.arange(640 * 480).reshape(480, 640) % 256).astype(np.uint8)))
    add("png-rgba-640x480", rgba, "PNG")
    add("webp-rgba-lossless-640x480", rgba, "WEBP", lossless=True)
    add("webp-rgba-lossy-640x480", rgba, "WEBP", quality=80)
    la = rgb(300, 300).convert("LA")
    la.putalpha(Image.fromarray(rng.integers(0, 256, size=(300, 300)).astype(np.uint8)))
    add("png-la-300x300", la, "PNG")
    pal = rgb(389, 257).quantize(64)
    add("png-palette-trns-389x257", pal, "PNG", transparency=bytes(range(0, 255, 4)))
    add("png-palette-389x257", rgb(389, 257).quantize(64), "PNG")
    grey = rgb(200, 150).convert("L")
    add("png-grey-trns-200x150", grey, "PNG", transparency=int(np.asarray(grey)[10, 10]))
    rgb_t = rgb(180, 120)
    add("png-rgb-trns-180x120", rgb_t, "PNG", transparency=tuple(int(v) for v in np.asarray(rgb_t)[5, 5]))
    i16 = Image.fromarray((rng.integers(0, 1024, size=(90, 120))).astype(np.uint16))
    add("png-grey16-120x90", i16, "PNG")
    add("webp-lossy-1024x768", rgb(1024, 768), "WEBP", quality=85)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    enc = MistralTokenizer.from_file(a.tekken).instruct_tokenizer.image_encoder
    print("image config:", enc.image_config, enc.special_ids)
    bad = 0
    items = cases(a.out)
    for name, path in items:
        with open(path, "rb") as f:
            data = f.read()
        ref_img = vllm_load(data)
        ref_rgb = np.asarray(ref_img, dtype=np.uint8)
        e = enc(ImageChunk(image=ref_img))
        h_tok = sum(1 for t in e.tokens if t in (enc.special_ids.img_break, enc.special_ids.img_end))
        w_tok = sum(1 for t in e.tokens if t == enc.special_ids.img) // max(h_tok, 1)
        ref_px = np.ascontiguousarray(e.image, dtype=np.float32)
        rgb_out, px_out = os.path.join(a.out, name + ".rgb"), os.path.join(a.out, name + ".px")
        r = subprocess.run([a.tool, "nemochonk", path, rgb_out, px_out], capture_output=True, text=True)
        try:
            got = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            print(f"{name}: tool failed: {r.stdout} {r.stderr}")
            bad += 1
            continue
        if "error" in got:
            print(f"{name}: tool error {got['error']}")
            bad += 1
            continue
        notes = []
        mine_rgb = np.fromfile(rgb_out, dtype=np.uint8)
        if (got["w"], got["h"]) != ref_img.size:
            notes.append(f"decoded size {got['w']}x{got['h']} vs {ref_img.size[0]}x{ref_img.size[1]}")
        elif mine_rgb.size != ref_rgb.size or not np.array_equal(mine_rgb, ref_rgb.reshape(-1)):
            d = np.abs(mine_rgb.astype(int) - ref_rgb.reshape(-1).astype(int))
            notes.append(f"rgb differs at {int((d > 0).sum())} of {d.size} (max {int(d.max())})")
        if (got["w_tokens"], got["h_tokens"]) != (w_tok, h_tok):
            notes.append(f"grid {got['w_tokens']}x{got['h_tokens']} vs {w_tok}x{h_tok}")
        mine_px = np.fromfile(px_out, dtype=np.float32)
        if mine_px.size != ref_px.size:
            notes.append(f"pixels {mine_px.size} vs {ref_px.size} (ref shape {ref_px.shape})")
        else:
            diff = mine_px.view(np.uint32) != ref_px.reshape(-1).view(np.uint32)
            if diff.any():
                md = float(np.max(np.abs(mine_px - ref_px.reshape(-1))))
                notes.append(f"pixels differ at {int(diff.sum())} of {diff.size} (max |d| {md:.3g})")
        status = "OK" if not notes else "DIFF " + "; ".join(notes)
        bad += bool(notes)
        print(f"{name:32s} {ref_img.size[0]}x{ref_img.size[1]} -> {w_tok}x{h_tok} tokens: {status}")
    print(f"{bad} of {len(items)} cases differ" if bad else f"all {len(items)} cases identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
