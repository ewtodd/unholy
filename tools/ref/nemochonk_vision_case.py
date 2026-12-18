"""A NemoChonk Nano image test case for the oracle (tools/ref/nemochonk_oracle/run.py --images) and unholy-nemochonk-test.

    /work/env/nemochonk/bin/python -I tools/ref/nemochonk_vision_case.py \
        --tekken /scratch/models/nemochonk-nano-95b-a7b-preview/tekken.json --out /work/data/nemochonk/vision/case1

Draws two images (a menu sign with text, a labelled bar chart; PNG without EXIF or alpha, so mistral-common's own image
loading is vLLM's), writes a two-turn OpenAI request with them as data URLs (the second image after its question, which
mistral-common moves first), and encodes it with mistral-common (encode_chat_completion), then appends a teacher-forced
answer ([THINK] reasoning [/THINK] text </s>).

Out: request.json, ids.bin (uint32: the prompt then the answer), prompt_tokens.txt (how many of the ids are the prompt),
images.json ({"image_token", "images": [{"file", "width", "height", "w_tokens", "h_tokens"}]}), img_K.f32 (the
processor's float32 [3, height, width]), img_K.png.
"""
import argparse
import base64
import io
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa: BLE001 - Pillow without FreeType
        return ImageFont.load_default()


def sign():
    im = Image.new("RGB", (420, 280), (250, 248, 240))
    d = ImageDraw.Draw(im)
    d.rectangle((8, 8, 411, 271), outline=(20, 20, 20), width=4)
    d.text((40, 30), "OPEN 24 HOURS", fill=(180, 20, 20), font=font(38))
    d.text((40, 110), "Espresso   $2.50", fill=(10, 10, 10), font=font(28))
    d.text((40, 160), "Bagels     $3.00", fill=(10, 10, 10), font=font(28))
    d.text((40, 210), "Cash only", fill=(10, 60, 160), font=font(24))
    return im


def chart():
    im = Image.new("RGB", (336, 336), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.line((30, 300, 320, 300), fill=(0, 0, 0), width=2)
    d.line((30, 20, 30, 300), fill=(0, 0, 0), width=2)
    for i, (label, h, c) in enumerate([("A", 120, (200, 60, 60)), ("B", 80, (60, 160, 60)),
                                       ("C", 250, (60, 90, 200)), ("D", 170, (220, 170, 40))]):
        x = 50 + i * 68
        d.rectangle((x, 300 - h, x + 44, 299), fill=c)
        d.text((x + 14, 306), label, fill=(0, 0, 0), font=font(20))
    return im


def data_url(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(a.tekken)
    inner = tok.instruct_tokenizer.tokenizer
    imgs = [sign(), chart()]
    for k, im in enumerate(imgs):
        im.save(os.path.join(a.out, f"img_{k}.png"))
    req = {"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(imgs[0])}},
                                     {"type": "text", "text": "What does this sign say? Answer briefly."}]},
        {"role": "assistant", "content": "It says OPEN 24 HOURS, espresso for $2.50, bagels for $3.00, cash only."},
        {"role": "user", "content": [{"type": "text", "text": "And in this chart, which bar is the tallest?"},
                                     {"type": "image_url", "image_url": {"url": data_url(imgs[1])}}]},
    ], "reasoning_effort": "high"}
    with open(os.path.join(a.out, "request.json"), "w") as f:
        json.dump(req, f)
    t = tok.encode_chat_completion(ChatCompletionRequest.from_openai(**req))
    sp = inner.get_special_token
    answer = ([sp("[THINK]")] + inner.encode("The chart has four bars labelled A to D. Bar C reaches the highest, "
                                             "about 250 pixels, well above D.", bos=False, eos=False)
              + [sp("[/THINK]")] + inner.encode("Bar C is the tallest.", bos=False, eos=False) + [inner.eos_id])
    ids = list(t.tokens) + answer
    np.asarray(ids, dtype=np.uint32).tofile(os.path.join(a.out, "ids.bin"))
    with open(os.path.join(a.out, "prompt_tokens.txt"), "w") as f:
        f.write(f"{len(t.tokens)}\n")
    enc = tok.instruct_tokenizer.image_encoder
    spec = {"image_token": enc.special_ids.img, "image_break": enc.special_ids.img_break,
            "image_end": enc.special_ids.img_end, "images": []}
    for k, arr in enumerate(t.images):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        arr.tofile(os.path.join(a.out, f"img_{k}.f32"))
        _, h, w = arr.shape
        spec["images"].append({"file": f"img_{k}.f32", "width": w, "height": h, "w_tokens": w // 28,
                               "h_tokens": h // 28})
    with open(os.path.join(a.out, "images.json"), "w") as f:
        json.dump(spec, f, indent=1)
    n_img = sum(1 for x in ids if x == enc.special_ids.img)
    print(f"{len(ids)} ids ({len(t.tokens)} prompt), {len(t.images)} images, {n_img} image tokens; "
          f"images {[im['width'] for im in spec['images']]} x {[im['height'] for im in spec['images']]}")


if __name__ == "__main__":
    main()
