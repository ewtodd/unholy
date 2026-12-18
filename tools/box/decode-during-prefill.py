"""Decode while another request prefills deep in a long context, against a running unholy server (several agents at
once): request B's long prefix is cached first (a one-token turn), then A (a short prompt, streamed) decodes while B's
follow-up adds new tokens on top of that prefix. Reports A's rate before B and while B prefilled, A's longest wait
between two steps, and B's time to its first token. Compare servers started with different
--long-prefill-token-threshold values (the same store dir keeps B's prefix across their restarts).

    /work/env/py tools/box/decode-during-prefill.py --url http://127.0.0.1:8381 --model nemochonk-nano \\
        --chars 700000 --new-chars 35000
"""
import argparse
import json
import pathlib
import threading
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


def post(url, body, stream=False):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=7200)


def turn(url, model, messages, max_tokens, effort):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": False}
    if effort:
        body["reasoning_effort"] = effort
    t0 = time.time()
    r = json.load(post(url, body))
    u = r["usage"]
    return {"prompt": u["prompt_tokens"], "cached": u.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "seconds": time.time() - t0}


def streamed(url, model, messages, max_tokens, effort, out):
    """A streamed turn: out["chunks"] = [(time, chars)] per chunk with text, out["completion"] = its tokens."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
    out["start"] = time.time()
    out["chunks"] = []
    for line in post(url, body):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        j = json.loads(line[6:])
        if j.get("usage"):
            out["completion"] = j["usage"]["completion_tokens"]
        for c in j.get("choices", []):
            d = c.get("delta", {})
            n = len(d.get("content") or "") + len(d.get("reasoning_content") or "")
            if n:
                out["chunks"].append((time.time(), n))
    out["end"] = time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8381")
    ap.add_argument("--model", default="nemochonk-nano")
    ap.add_argument("--tree", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--chars", type=int, default=700000, help="B's cached prefix (characters of source)")
    ap.add_argument("--new-chars", type=int, default=35000, help="B's follow-up: new characters on top of it")
    ap.add_argument("--new-offset", type=int, default=0,
                    help="where in the source B's new characters start, past the prefix (another per run: what one "
                         "run's B prefilled the store keeps)")
    ap.add_argument("--decode-tokens", type=int, default=768, help="A's completion")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--out", default=None, help="JSON with the raw timings")
    a = ap.parse_args()
    doc = document(a.tree, a.chars + a.new_offset + a.new_chars)
    b0 = [{"role": "user", "content": doc[:a.chars] + "\n\nIn one sentence: what does this code do?"}]
    b1 = b0 + [{"role": "assistant", "content": "It is a serving engine for large language models."},
               {"role": "user", "content": doc[a.chars + a.new_offset:] + "\n\nWhich file above is the most complex? "
                                                                          "One sentence."}]
    a_msgs = [{"role": "user", "content": "Write a long, detailed technical essay on how GPUs hide memory latency."}]

    warm = turn(a.url, a.model, b0, 1, a.effort)
    print(f"B's prefix: prompt {warm['prompt']}, cached {warm['cached']}, {warm['seconds']:.1f} s")
    ra = {}
    th = threading.Thread(target=streamed, args=(a.url, a.model, a_msgs, a.decode_tokens, a.effort, ra))
    th.start()
    while not ra.get("chunks"):
        time.sleep(0.05)
    time.sleep(3.0)  # A decoding on its own for a while
    tb = time.time()
    rb = turn(a.url, a.model, b1, 1, a.effort)
    tb_end = time.time()
    th.join()

    ch = ra["chunks"]
    total_chars = sum(n for _, n in ch)
    per_char = ra.get("completion", 0) / max(1, total_chars)
    def rate(t0, t1):
        sel = [n for t, n in ch if t0 <= t < t1]
        return sum(sel) * per_char / max(1e-9, t1 - t0), len(sel)
    before, nb = rate(ch[0][0], tb)
    during, nd = rate(tb, tb_end)
    after, na = rate(tb_end, ch[-1][0] + 1e-6)
    gaps = [t2 - t1 for (t1, _), (t2, _) in zip(ch, ch[1:]) if tb <= t2 <= tb_end + 1]
    print(f"A: {ra.get('completion')} tokens; {before:.1f} tok/s before B ({nb} steps), {during:.1f} tok/s while B "
          f"prefilled ({nd} steps in {tb_end - tb:.1f} s), {after:.1f} after; longest wait between steps "
          f"{max(gaps, default=0):.2f} s")
    print(f"B: prompt {rb['prompt']}, cached {rb['cached']}, {rb['prompt'] - rb['cached']} new tokens, first token "
          f"after {rb['seconds']:.1f} s")
    if a.out:
        json.dump({"warm": warm, "a": ra, "b": rb, "b_sent": tb, "b_done": tb_end}, open(a.out, "w"))


if __name__ == "__main__":
    main()
