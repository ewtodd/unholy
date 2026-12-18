"""The NemoChonk drafter's shortlist: the token ids its MTP passes score (an eighth of the vocabulary instead of all
262144; a draft outside it is a rejected draft, never a wrong token: the target verifies every one).

    /work/env/nemochonk/bin/python -I tools/ref/nemochonk_shortlist.py --tekken DIR/tekken.json --out data/F \
        [--size 32768] FILE...

Counts the tokens of the given texts (.jsonl: every string value in every line, e.g. an agent session replay;
anything else: the whole file), puts the output markers first (</s>, [THINK], [/THINK], [TOOL_CALLS], [ARGS]), then
the most frequent ids (ties: lower id), then fills up to --size with the lowest ids not yet chosen. Writes one id
per line after a comment header, and prints how much of the counted text the list covers.
"""
import argparse
import collections
import json
import sys

from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def strings(v, out):
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, dict):
        for x in v.values():
            strings(x, out)
    elif isinstance(v, list):
        for x in v:
            strings(x, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=32768)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    tok = Tekkenizer.from_file(args.tekken)
    n_special = tok.num_special_tokens
    counts = collections.Counter()
    total = 0
    for path in args.files:
        texts = []
        if path.endswith(".jsonl"):
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        strings(json.loads(line), texts)
                    except ValueError:
                        pass
        else:
            with open(path, encoding="utf-8", errors="replace") as f:
                texts.append(f.read())
        for t in texts:
            ids = tok.encode(t, bos=False, eos=False)
            counts.update(ids)
            total += len(ids)
    markers = [tok.get_special_token(s) for s in ("</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")]
    chosen, seen = [], set()
    for i in markers + [i for i, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]:
        if i not in seen and len(chosen) < args.size:
            chosen.append(i)
            seen.add(i)
    i = n_special
    while len(chosen) < args.size:
        if i not in seen:
            chosen.append(i)
            seen.add(i)
        i += 1
    covered = sum(c for i, c in counts.items() if i in seen)
    with open(args.out, "w") as f:
        f.write(f"# NemoChonk draft shortlist: {args.size} token ids (tools/ref/nemochonk_shortlist.py); "
                f"covers {covered / max(total, 1) * 100:.2f}% of {total} counted tokens\n")
        for i in chosen:
            f.write(f"{i}\n")
    print(f"{len(chosen)} ids, {len(counts)} distinct tokens counted, coverage {covered / max(total, 1) * 100:.3f}% "
          f"of {total} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
