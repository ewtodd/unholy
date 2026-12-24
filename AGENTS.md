## Commits
- A lowercase summary line, `scope: change` (scope = engine, model, kernel, bench,
  docs, or tools), then a blank line, then a body that explains what changed and why.
  Not
  Conventional Commits.
  Some older commits cram everything into one long subject line; don't copy them.
- Agent commits: `--author="son-of-anton-bot <307402699+son-of-anton-bot@users.noreply.github.com>"`.
  Don't change the repo's git config. Do not add co-authored trailers.
- End an agent commit's body with a `Model:` trailer naming the model that
  wrote it: son-of-anton instances use `$SOA_MODEL` (e.g.
  `Model: radiance/qwen4-35b-a3b`); other agents give their own model ID
  (e.g. `Model: claude-opus-5-5`).
<!---->
## Where things run
- `/home/e-play/Software/unholy` is the source tree. The GPU box runs a synced
  copy at `/work/unholy-perf` (`tools/box/sync.sh`); edit the local tree, then
  sync, never the box copy as the source of truth.
- Weights live only under `/scratch`. Scripts, inputs, runs and snapshots live
  under `/work`. `/tmp` on son-of-anton is wiped on reboot.
- Before GPU tests pause the model services with `llm-mode pause`, and resume
  the previous mode when done. Only one model set can own the GPUs.
## Build and validation
- Local build: `nix develop -c ninja -C build`, and `nix build .#unholy` for the
  packaged binary.
- Host tests: `unholy-sched-test`, `unholy-sampler-test`,
  `unholy-expert-cache-test`, `unholy-hy4-parse-test`.
- Model accuracy runs go through `tools/ref/hy4_oracle/run.py` (in
  `/work/env/hy4/bin/python`, transformers pin in `tools/box/env.sh`) and
  `tools/ref/kl.py`; the current Hy4.1 baseline is
  `/work/data/hy41/oracle/code1024`. Record benchmark numbers under
  `docs/bench/` and update `STATUS.md` / `DESIGN.md` when behavior changes.
- Ask before changing bit-for-bit layouts or wire/format formats. Model work
  itself is autonomous; no downloads without explicit approval.
## Models
- Main serves Hy4.1 flash (DFly2.1) and NemoChonk Nano. Hy4 flash (DFly2) was
  retired and old checkpoints are rejected.
- Hy4.1's BF16 routed experts are quantized to e4m3 at load by default.
  `--mxfp4 1` is a faster MXFP4 option with lower accuracy. NVFP4 GGUF experts
  use `--experts-gguf` or `--apu-experts-gguf` plus `--expert-cache`.
