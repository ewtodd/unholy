"""KL of unholy's NemoChonk logits against the oracle on an image case, by kind of position.

    /work/env/nemochonk/bin/python -I tools/ref/nemochonk_vision_kl.py --case /work/data/nemochonk/vision/case1 \
        --oracle /work/data/nemochonk/oracle/vision1 --ours ours.bin [--floor /work/data/nemochonk/oracle/vision1-fp32]

Positions holding image tokens ([IMG] rows, [IMG_BREAK], [IMG_END]) predict tokens the model never emits; their
distributions say little, so the KL is reported separately for them, for the text positions and for the assistant
answers (after each [/INST]). --floor: the same split for the oracle against its fp32 twin (the noise floor).
"""
import argparse
import json

import numpy as np


def kl_rows(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    la = a - (np.log(np.exp(a - a.max(1, keepdims=True)).sum(1, keepdims=True)) + a.max(1, keepdims=True))
    lb = b - (np.log(np.exp(b - b.max(1, keepdims=True)).sum(1, keepdims=True)) + b.max(1, keepdims=True))
    return (np.exp(la) * (la - lb)).sum(1), la.argmax(1) == lb.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--floor", default="")
    a = ap.parse_args()
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    tok = MistralTokenizer.from_file(json.load(open(f"{a.oracle}/meta.json"))["ckpt"] + "/tekken.json")
    inner = tok.instruct_tokenizer.tokenizer
    spec = json.load(open(f"{a.case}/images.json"))
    ids = np.fromfile(f"{a.case}/ids.bin", dtype=np.uint32).astype(np.int64)
    S = len(ids)
    image = np.isin(ids, [spec["image_token"], spec["image_break"], spec["image_end"]])
    inst_end = inner.get_special_token("[/INST]")
    answer = np.zeros(S, bool)
    on = False
    for i, t in enumerate(ids):
        if on and t == inner.eos_id:
            answer[i] = True
            on = False
        elif on:
            answer[i] = True
        if t == inst_end:
            on = True
    classes = {"image positions": image, "text positions": ~image, "assistant answers": answer}
    pairs = [("ours vs the oracle", a.ours, a.oracle + "/logits.bin")]
    if a.floor:
        pairs.append(("the oracle vs its fp32 twin", a.oracle + "/logits.bin", a.floor + "/logits.bin"))
    for name, pa, pb in pairs:
        x = np.memmap(pa, dtype=np.float32, mode="r").reshape(S, -1)
        y = np.memmap(pb, dtype=np.float32, mode="r").reshape(S, -1)
        kl = np.empty(S)
        agree = np.empty(S, bool)
        for r0 in range(0, S, 32):
            kl[r0:r0 + 32], agree[r0:r0 + 32] = kl_rows(np.asarray(y[r0:r0 + 32]), np.asarray(x[r0:r0 + 32]))
        for cname, m in classes.items():
            print(f"{name:30s} {cname:18s} ({int(m.sum()):3d}): mean KL {kl[m].mean():.3e}  median {np.median(kl[m]):.3e}"
                  f"  top-1 agreement {agree[m].mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
