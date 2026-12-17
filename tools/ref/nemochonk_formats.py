"""NemoChonk Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview): what each weight's stored format holds exactly.

    /work/env/hy4/bin/python -I tools/ref/nemochonk_formats.py --ckpt /scratch/models/nemochonk-nano-95b-a7b-preview

The release keeps its dense linears in bf16. Some carry a `qscale_weight` (f32 [out, in/32]): params.json says MXFP8
(e4m3 values, power-of-two scales per 1x32 block), trained fake-quantized, so bf16(w) should be e4m3(w / s) * s
exactly. The rest (the GDP mixers' projections, the latent MoE projections, the router, embeddings, LM head) have no
scale. This prints, per tensor kind:

  scaled:   whether every scale is a power of two and every w / s is an e4m3 value (|x| <= 448), i.e. the bf16
            tensor converts to MXFP8 with no loss;
  unscaled: the share of 1x32 blocks that some power-of-two scale makes exact in e4m3, and the relative error of the
            OCP rule (scale = 2^(floor(log2 amax) - 8)) on the rest, i.e. what an fp8 copy would cost.
  experts:  the MXFP4 scales' exponent range (e8m0 bytes) and the share of 0x7f/0xff codes.

Reads tensors by offset from the shards (no safetensors package); one tensor at a time.
"""
import argparse
import json
import os
import re
import struct
from collections import defaultdict

import numpy as np
import torch

_DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}


class Ckpt:
    def __init__(self, root):
        self.root = root
        index = json.load(open(os.path.join(root, "consolidated.safetensors.index.json")))
        self.where = index["weight_map"]
        self.headers = {}
        for shard in sorted(set(self.where.values())):
            with open(os.path.join(root, shard), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self.headers[shard] = (8 + n, h)

    def names(self):
        return list(self.where)

    def get(self, name):
        shard = self.where[name]
        base, h = self.headers[shard]
        meta = h[name]
        lo, hi = meta["data_offsets"]
        with open(os.path.join(self.root, shard), "rb") as f:
            f.seek(base + lo)
            buf = bytearray(f.read(hi - lo))
        return torch.frombuffer(buf, dtype=_DT[meta["dtype"]]).reshape(meta["shape"])


def e4m3_exact(x):
    """x (f32) holds e4m3fn values exactly (finite, |x| <= 448)."""
    return (x.abs() <= 448) & (x.to(torch.float8_e4m3fn).float() == x)


def check_scaled(w, s):
    w = w.float()
    out, inn = w.shape
    pow2 = bool(((torch.frexp(s)[0].abs() == 0.5) | (s == 0)).all())
    x = w.view(out, inn // 32, 32) / s.view(out, inn // 32, 1)
    return pow2, float(e4m3_exact(x).float().mean())


def check_unscaled(w):
    w = w.float()
    out, inn = w.shape
    b = w.view(out, inn // 32, 32)
    amax = b.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -126)
    e = torch.floor(torch.log2(amax)) - 8
    best = torch.zeros(out, inn // 32, dtype=torch.bool)
    for d in (-1, 0, 1, 2, 3):  # e4m3 has 3 mantissa bits; a smaller scale may keep more of a block exact
        s = torch.exp2(e - d)
        best |= e4m3_exact(b / s).all(-1)
    s = torch.exp2(e)
    q = (b / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    rel = float((q - b).norm() / b.norm())
    return float(best.float().mean()), rel


def kind(name):
    k = re.sub(r"\.\d+\.", ".N.", name)
    return re.sub(r"\.\d+\.", ".N.", k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--per-kind", type=int, default=3, help="tensors checked per kind (spread over layers)")
    args = ap.parse_args()
    ck = Ckpt(args.ckpt)
    names = ck.names()
    by_kind = defaultdict(list)
    for n in names:
        by_kind[kind(n)].append(n)

    print("== scaled (bf16 + qscale_weight)")
    for k, ns in sorted(by_kind.items()):
        if not k.endswith(".qscale_weight"):
            continue
        wk = k[: -len(".qscale_weight")] + ".weight"
        picks = by_kind[k][:: max(1, len(by_kind[k]) // args.per_kind)][: args.per_kind]
        res = []
        for sn in picks:
            w = ck.get(sn[: -len(".qscale_weight")] + ".weight")
            res.append(check_scaled(w, ck.get(sn)))
        print(f"{wk:60s} pow2 {all(r[0] for r in res)}  e4m3-exact {min(r[1] for r in res):.6f}  ({len(picks)} of {len(ns)})")

    print("== unscaled bf16 2-D linears (no qscale_weight)")
    scaled = {k[: -len(".qscale_weight")] + ".weight" for k in by_kind if k.endswith(".qscale_weight")}
    for k, ns in sorted(by_kind.items()):
        if not k.endswith(".weight") or k in scaled or ".experts." in k:
            continue
        meta = ck.headers[ck.where[ns[0]]][1][ns[0]]
        if meta["dtype"] != "BF16" or len(meta["shape"]) != 2 or meta["shape"][1] % 32:
            continue
        if meta["shape"][0] * meta["shape"][1] < 1 << 20:
            continue
        picks = ns[:: max(1, len(ns) // args.per_kind)][: args.per_kind]
        res = [check_unscaled(ck.get(n)) for n in picks]
        print(f"{k:60s} {str(meta['shape']):16s} exact-blocks {min(r[0] for r in res):.4f}  "
              f"ocp-fp8 rel err {max(r[1] for r in res):.2e}  ({len(picks)} of {len(ns)})")

    print("== routed experts (MXFP4: U8 nibbles + e8m0 scales)")
    for k in sorted(by_kind):
        if not (".experts." in k and k.endswith(".weight_scale")):
            continue
        ns = by_kind[k]
        picks = ns[:: max(1, len(ns) // 16)][:16]
        hist = torch.zeros(256, dtype=torch.long)
        for n in picks:
            hist += torch.bincount(ck.get(n).flatten().long(), minlength=256)
        used = hist.nonzero().flatten()
        print(f"{k:60s} e8m0 bytes {int(used.min())}..{int(used.max())}  "
              f"0xff share {float(hist[255] / hist.sum()):.2e}  ({len(picks)} of {len(ns)})")


if __name__ == "__main__":
    with torch.no_grad():
        main()
