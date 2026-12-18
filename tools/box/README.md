# tools/box: dev scripts for son-of-anton

The scripts behind the numbers in STATUS / DECISIONS, kept in the repo so a cleanup of the box can't lose
them. Everything they write goes under `/work` (the SATA dev array); `/scratch` holds model weights only.
The DeepSeek-V4-Flash and GLM-5.3-Flash scripts went with those models (2026-12-18); the tag
`deepseek-glm-final` has them (`tools/retired.sh worktree DIR`).

| path on the box | what |
|---|---|
| `/work/unholy-perf` | this checkout, synced and built by `sync.sh` (`.synced-rev` says which commit) |
| `/work/data` | inputs made once: `code-corpus.txt`, `gsm48.jsonl`; `hy4/` (code ids, oracles `code1024` / `code4096`), `nemochonk/` (ids, oracle, vision cases); the retired models' `glm/`, `oracle/`, `ids_code32768.bin` |
| `/work/runs/<date>-<label>` | one directory per run: logs, logits, outputs |
| `/work/env/py` | python with ROCm torch for the oracles (a GC root to a pinned env); `/work/env/hy4`, `/work/env/nemochonk`: venvs over it |

The scripts that use `with_gpus` (`env.sh`) stop the llm-mode services first and restore the mode that was
serving when they exit, also on failure or Ctrl-C; the `hy4-*.sh` scripts instead expect `llm-mode pause`. Paths
and flags can be overridden through the variables at the top of `env.sh` (Hy4 flash by default).

## Setup

```sh
tools/box/sync.sh                                         # on the dev machine: rsync to /work/unholy-perf, build
ssh son-of-anton /work/unholy-perf/tools/box/setup.sh     # python envs, token ids, request set
```

## Scripts

| script | does |
|---|---|
| `sync.sh [--no-build]` | (dev machine) copy the checkout to the box and build it |
| `setup.sh` | one-time inputs: `/work/env/py`, the Hy4 venv, the code token ids (`mkids.py`), the GSM8K request set (`mkgsm.py`) |
| `hy4-validate.sh BASE OUT [stages]` | Hy4 flash checks of a change set against a baseline tree: logits (`logits-diff.py`), DFly2 drafts, expert GEMVs, serving |
| `decode-during-prefill.py --url U --new-offset N` | one request decoding (streamed) while another prefills new tokens on a long cached prefix: the first's rate and longest wait between steps, the second's time to first token; compare servers with different `--long-prefill-token-threshold` |
| `kernel-steps.py TRACE.csv --marker K` | a rocprofv3 kernel trace (`--kernel-trace --output-format csv`) per forward pass: the kernels taking the most of chosen steps |
| `store-check.sh OUT [nemochonk\|hy4]` | the persistent prefix store: a long turn and its follow-up without a cache, with a fresh store, and with that store after a restart (`store-check.py`); the same turn resumed from disk must match it resumed from memory |
| `hy4-formats.sh`, `hy4-cache.sh`, `hy4-tp2.sh` | Hy4 flash's expert formats side by side, the per-conversation expert cache off and on, TP2 (docs/PLAN-hy4-tp2.md) |
| `curve.sh LABEL` | `unholy-curve` to 512k: prefill by depth, decode probes |
| `ab.sh BUILD_A BUILD_B [ROUNDS]` | decode timing of two builds' `unholy-curve`, alternating (a second tree: `/work/unholy-base`, synced without its `.git`) |
| `serve.sh [flags]` | the perf tree's Hy4 flash server with the hy4 instance's flags on port 8300, foreground |
| `served-decode.sh LOG [PORT]` | single-stream decode of a running server: code, prose and reasoning requests, its own request lines |
| `served-prefill.py` | prefill curve of a running server on unique text |
| `served-concurrency.py` | aggregate decode throughput of a running server at several concurrencies |
| `replay-chat.py` | a recorded conversation replayed turn by turn against a server |
| `hold.sh CMD...` | run CMD (e.g. `bash -c 'a.sh && b.sh'`) with the services stopped once, not once per script |
| `mkids.py`, `mkchat.py`, `mklong.py` | token ids through a model's tokenizer: code text, a multi-turn chat through its template, long text with depth offsets |
| `mkgsm.py`, `mkcodegen.py` | request sets: GSM8K questions, code rewrites |
| `mixprofile.py` | a routing profile mixed from several, each normalized per layer |
| `logits-diff.py A B N` | two logits dumps: max diff, KL, top-1 agreement, prefill and decode rows apart |
| `trace-summary.py TRACE [flags]` | a rocprofv3 kernel trace (csv): per device, busy time and kernels by total time |
| `trace-grids.py TRACE [flags]` | the same trace by kernel and grid (blocks, VGPRs, LDS), flagging grids that fill a card's wave slots exactly |
| `trace-gaps.py TRACE` | idle time between kernels, per device, bucketed by gap length |
| `isa.sh SRC ARCH OUT.s` | a source file's device assembly with the build's flags |
