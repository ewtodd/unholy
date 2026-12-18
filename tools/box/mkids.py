"""Token ids for the oracle, the benches and the curves: code text through the model's own tokenizer.

    $REF_PY tools/box/mkids.py --tokenizer /scratch/models/hy4-flash-fp8/tokenizer.json --src /work/unholy-perf \
        --corpus /work/data/code-corpus.txt --out /work/data/hy4/ids_code32768.bin --bos 120000

The corpus is the tree's C++/HIP sources in sorted path order. It is written next to the ids and reused
when it exists, so the ids can be regenerated exactly after the tree has changed. Output: uint32, BOS first
(--bos; -1: none, --prefix: text before the corpus, as a chat template starts). For a Mistral tekken
tokenizer (NemoChonk) pass --tekken FILE instead of --tokenizer, and --bos 1 (needs mistral-common, e.g.
/work/env/nemochonk/bin/python).
"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", help="a tokenizers JSON file")
ap.add_argument("--tekken", help="a Mistral tekken.json (instead of --tokenizer)")
ap.add_argument("--src", required=True, help="tree whose src/ and tools/ sources make the corpus")
ap.add_argument("--corpus", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--count", type=int, default=32768)
ap.add_argument("--bos", type=int, default=0, help="BOS id put first; -1 for none")
ap.add_argument("--prefix", default="", help="text (special tokens allowed) encoded before the corpus")
args = ap.parse_args()

if not os.path.exists(args.corpus):
    paths = []
    for top in ("src", "tools"):
        for root, _, files in os.walk(os.path.join(args.src, top)):
            paths += [os.path.join(root, f) for f in files if f.endswith((".cpp", ".hpp", ".hip"))]
    parts = []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as f:
            parts.append(f"// {os.path.relpath(p, args.src)}\n{f.read()}")
    with open(args.corpus, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

with open(args.corpus, encoding="utf-8") as f:
    text = f.read()
if args.tekken:
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tek = Tekkenizer.from_file(args.tekken)
    if args.prefix:
        raise SystemExit("--prefix is not supported with --tekken")
    ids = ([args.bos] if args.bos >= 0 else []) + tek.encode(text, bos=False, eos=False)
else:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    ids = ([args.bos] if args.bos >= 0 else []) + (tok.encode(args.prefix, add_special_tokens=False).ids
                                                   if args.prefix else []) + tok.encode(text, add_special_tokens=False).ids
if len(ids) < args.count:
    raise SystemExit(f"corpus has only {len(ids)} tokens, need {args.count}")
np.array(ids[: args.count], dtype=np.uint32).tofile(args.out)
print(f"{len(ids)} tokens in {args.corpus}; wrote the first {args.count} to {args.out}")
