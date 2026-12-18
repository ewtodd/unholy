"""Prefix-store check against a running unholy server: a long document turn, and a follow-up whose prompt extends it (a
fixed assistant reply, so the prompts are the same in every run), greedy, with logprobs. Writes each turn's text, its
tokens' logprobs, the cached prompt tokens and the wall time as JSON (tools/box/store-check.sh): a turn resumed from
the store after a restart must match the same turn resumed from memory (or computed) before it, bit for bit.

    /work/env/py tools/box/store-check.py --url http://127.0.0.1:8390 --model nemochonk-nano --chars 120000 --out A.json
"""
import argparse
import json
import pathlib
import time
import urllib.request


def document(tree, chars):
    parts = []
    for p in sorted(pathlib.Path(tree).glob("src/**/*")):
        if p.suffix in (".cpp", ".hpp", ".hip") and p.is_file():
            parts.append(f"// file: {p.relative_to(tree)}\n{p.read_text(errors='replace')}")
        if sum(map(len, parts)) >= chars:
            break
    return "".join(parts)[:chars]


def chat(url, model, messages, max_tokens, effort):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "logprobs": True,
            "stream": False}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    dt = time.time() - t0
    c = r["choices"][0]
    lp = [t["logprob"] for t in ((c.get("logprobs") or {}).get("content") or [])]
    m = c["message"]
    return {"text": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "logprobs": lp,
            "cached": r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "prompt": r["usage"]["prompt_tokens"], "seconds": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8390")
    ap.add_argument("--model", default="nemochonk-nano")
    ap.add_argument("--tree", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--chars", type=int, default=120000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--order", default="12", help="the turns to send, in order (C: 21, the follow-up first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = document(a.tree, a.chars)
    m1 = [{"role": "user", "content": doc + "\n\nIn three sentences: what does this code do?"}]
    m2 = m1 + [{"role": "assistant", "content": "It is a serving engine: a scheduler, a paged KV cache and the models' "
                                                "forward passes behind an OpenAI-compatible server."},
               {"role": "user", "content": "Which of these files would you read first, and why? One sentence."}]
    res = {}
    for k in a.order:
        res["turn" + k] = chat(a.url, a.model, m1 if k == "1" else m2, a.max_tokens, a.effort)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, t in res.items():
        print(f"{k}: prompt {t['prompt']}, cached {t['cached']}, {t['seconds']:.1f} s, {len(t['logprobs'])} tokens: "
              f"{t['text'][:80]!r}")


if __name__ == "__main__":
    main()
