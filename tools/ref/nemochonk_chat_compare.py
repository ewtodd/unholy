"""Compare unholy's NemoChonk Nano chat format (text/nemochonk_chat.hpp) with mistral-common.

    /work/env/nemochonk/bin/python -I tools/ref/nemochonk_chat_compare.py <unholy-text-test> <checkpoint dir>
        [--random N] [--seed S] [--parse N]

Rendering: golden and random OpenAI requests (system prompts, tools with and without descriptions / parameters,
assistant turns with reasoning, content and tool calls whose arguments are JSON text, numbers in Python's int /
float forms or not JSON at all, tool results, every reasoning_effort spelling) through
ChatCompletionRequest.from_openai + encode_chat_completion (the effort mapped as unholy documents it: none /
minimal -> low, medium -> high, xhigh -> max) and through unholy-text-test nemochonk-request. Compared: the prompt
text (mistral-common's tokens decoded with special tokens kept) and the token ids (unholy's prompt through
Tokenizer::load_tekken). A request mistral-common rejects must be rejected by unholy too.

Parsing: random completions ([THINK]reasoning[/THINK] or none, content, [TOOL_CALLS]name[ARGS]{json} calls) fed to
unholy-text-test nemochonk-parse in random chunk sizes; the reasoning, content and calls must come back as made.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

EFFORT = {"low": "low", "high": "high", "max": "max", "none": "low", "minimal": "low", "medium": "high",
          "xhigh": "max"}
WORDS = ["hello", "Paris", "temperature", "x", "日本語", "naïve", "  two spaces", "line\nbreak", "tab\tsep",
         "quote\"d", "back\\slash", "emoji 👍", "{json-ish}", "[bracket]", "123", "3.14", "",
         "def f(x):\n    return x", "SELECT * FROM t;"]


def text(rng, n=6):
    return "".join(rng.choice(WORDS) + rng.choice(["", " ", "\n"]) for _ in range(rng.randint(1, n)))


def tool(rng, i):
    f = {"name": f"tool_{i}_" + rng.choice(["get", "set", "find"])}
    if rng.random() < 0.6:
        f["description"] = text(rng, 3)
    if rng.random() < 0.8:
        f["parameters"] = {"type": "object", "properties": {"a": {"type": "string", "description": text(rng, 2)},
                                                             "n": {"type": "integer", "minimum": 0},
                                                             "r": {"type": "number", "default": 1.5}},
                           "required": ["a"]}
    if rng.random() < 0.2:
        f["strict"] = True
    return {"type": "function", "function": f}


def args_text(rng):
    r = rng.random()
    if r < 0.6:
        return json.dumps({"a": text(rng, 2), "n": rng.randint(0, 99), "r": rng.choice([1.0, 2.5, 1e-07, 3])},
                          ensure_ascii=rng.random() < 0.5)
    if r < 0.8:
        return '{"a":"compact","n":7,"nested":{"k":[1,2.0,"x"]}}'
    return "not json " + text(rng, 1)


def request(rng, idx):
    msgs = []
    if rng.random() < 0.6:
        msgs.append({"role": rng.choice(["system", "system", "developer"]), "content": text(rng)})
    tools = [tool(rng, i) for i in range(rng.randint(1, 3))] if rng.random() < 0.5 else None
    turns = rng.randint(1, 4)
    calln = 0
    for t in range(turns):
        content = text(rng)
        if rng.random() < 0.2:
            content = [{"type": "text", "text": content}]
        msgs.append({"role": "user", "content": content})
        if t == turns - 1 and rng.random() < 0.5:
            break
        a = {"role": "assistant"}
        r = rng.random()
        if tools and r < 0.4:
            a["content"] = None if rng.random() < 0.5 else ""
            a["tool_calls"] = []
            for _ in range(rng.randint(1, 2)):
                calln += 1
                a["tool_calls"].append({"id": f"call{calln:05d}", "type": "function",
                                        "function": {"name": tools[0]["function"]["name"],
                                                     "arguments": args_text(rng)}})
            msgs.append(a)
            for c in a["tool_calls"]:
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": text(rng, 3)})
            if rng.random() < 0.5:
                msgs.append({"role": "assistant", "content": text(rng)})
            continue
        a["content"] = text(rng)
        if rng.random() < 0.4:
            a[rng.choice(["reasoning", "reasoning_content"])] = text(rng)
        msgs.append(a)
    req = {"messages": msgs}
    if tools:
        req["tools"] = tools
    e = rng.choice([None, None, "low", "high", "max", "none", "medium", "minimal", "xhigh"])
    if e is not None:
        req["reasoning_effort"] = e
    return req


GOLDEN = [
    {"messages": [{"role": "user", "content": "How many primes are there below 100?"}], "reasoning_effort": "high"},
    {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"},
                  {"role": "assistant", "content": "ok", "reasoning": "think1"},
                  {"role": "user", "content": "weather?"},
                  {"role": "assistant", "content": None, "tool_calls": [
                      {"id": "abc123xyz", "type": "function",
                       "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"n\": 1.0}"}}]},
                  {"role": "tool", "tool_call_id": "abc123xyz", "content": "Sunny 22C"}],
     "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {
         "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]},
    {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": None}]},  # rejected
]


def reference(tok, req):
    r = dict(req)
    if "reasoning_effort" in r:
        r["reasoning_effort"] = EFFORT[r["reasoning_effort"]]
    try:
        ccr = ChatCompletionRequest.from_openai(**r)
        t = tok.encode_chat_completion(ccr)
    except Exception as e:  # noqa: BLE001 - any rejection
        return None, None, repr(e)[:200]
    inner = tok.instruct_tokenizer.tokenizer
    return inner.decode(t.tokens, special_token_policy=SpecialTokenPolicy.KEEP), t.tokens, None


def run_tool(tool, cmd, path, payload):
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "in.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        args = [tool, cmd] + ([path] if path else []) + [p]
        return json.loads(subprocess.run(args, check=True, capture_output=True).stdout)


def completion(rng):
    reasoning = text(rng) if rng.random() < 0.7 else None
    content = text(rng) if rng.random() < 0.7 else ""
    calls = []
    if rng.random() < 0.4:
        for i in range(rng.randint(1, 3)):
            calls.append({"name": f"fn_{i}", "arguments": json.dumps({"q": text(rng, 2), "k": i}, ensure_ascii=False)})
    s = ("[THINK]" + reasoning + "[/THINK]" if reasoning is not None else "") + content
    s += "".join("[TOOL_CALLS]" + c["name"] + "[ARGS]" + c["arguments"] for c in calls)
    return s, {"reasoning": reasoning or "", "content": content, "tool_calls": calls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tool")
    ap.add_argument("ckpt")
    ap.add_argument("--random", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--parse", type=int, default=3000)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tekken = os.path.join(args.ckpt, "tekken.json")
    tok = MistralTokenizer.from_file(tekken)

    reqs = GOLDEN + [request(rng, i) for i in range(args.random)]
    ours = run_tool(args.tool, "nemochonk-request", None, reqs)
    refs = [reference(tok, r) for r in reqs]
    ok_text = ok_ids = rejected_both = 0
    bad = []
    to_tokenize, which = [], []
    for i, (o, (rt, rids, err)) in enumerate(zip(ours, refs)):
        o_err = isinstance(o, dict) and "error" in o
        if err is not None or o_err:
            if err is not None and o_err:
                rejected_both += 1
            else:
                bad.append((i, f"rejection differs: ref {err} ours {o}"))
            continue
        if o == rt:
            ok_text += 1
        else:
            k = next((j for j, (x, y) in enumerate(zip(o, rt)) if x != y), min(len(o), len(rt)))
            bad.append((i, f"text differs at {k}: ours {o[max(0, k - 40):k + 60]!r}\n    ref  {rt[max(0, k - 40):k + 60]!r}"))
        to_tokenize.append(o)
        which.append(i)
    ids = run_tool(args.tool, "tokenize", tekken, to_tokenize)
    for i, our_ids in zip(which, ids):
        if our_ids == refs[i][1]:
            ok_ids += 1
        else:
            bad.append((i, "token ids differ"))
    for i, msg in bad[:12]:
        print(f"request {i}: {msg[:600]}")
    n = len(reqs)
    print(f"render: {ok_text} identical prompts, {ok_ids} identical token sequences, {rejected_both} rejected by "
          f"both, of {n} requests ({len(bad)} differences)")

    cases, want = [], []
    for _ in range(args.parse):
        s, w = completion(rng)
        cases.append({"text": s, "chunk": rng.choice([1, 2, 3, 5, 8, 64, 1 << 20])})
        want.append(w)
    got = run_tool(args.tool, "nemochonk-parse", None, cases)
    pbad = 0
    for c, g, w in zip(cases, got, want):
        if g["reasoning"] != w["reasoning"] or g["content"] != w["content"] or \
                [(t["name"], t["arguments"]) for t in g["tool_calls"]] != [(t["name"], t["arguments"]) for t in w["tool_calls"]]:
            pbad += 1
            if pbad <= 5:
                print(f"PARSE MISMATCH {c['text'][:160]!r} chunk {c['chunk']}\n  got  {g}\n  want {w}")
    print(f"parse: {len(cases) - pbad}/{len(cases)} completions as made")
    sys.exit(1 if bad or pbad else 0)


if __name__ == "__main__":
    main()
