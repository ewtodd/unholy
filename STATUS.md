# STATUS

Live state. Design and targets: `DESIGN.md`; history and evidence: `DECISIONS.md`.

## Where things are

- Source of truth: `github.com/ewtodd/unholy`. The build/run tree on son-of-anton is
  `/work/unholy-perf`, a checkout synced from the dev machine by `tools/box/sync.sh` (`.synced-rev`
  says which commit). `/scratch` holds model weights only; `/work` holds the dev scripts, inputs,
  runs and snapshots (`tools/box/README.md`).
- Toolchain: `github:ewtodd/therock-sdk-nix` (ROCm 10.1.0, gfx120X-all dist; fat binaries for
  gfx1201 + gfx1151), available through `nix develop` in that tree.
- Weights:
  - DeepSeek-V4-Flash-VE: `/scratch/dsv4-ve` (native checkpoint, about 168 GB on disk).
  - GLM-5.3-Flash: `/scratch/models/glm53-flash-exl3-4.05bpw` (EXL3 4.05 bits, 165 GB).
  - Hy4 flash: `/scratch/models/hy4-flash-fp8` (FP8 release, 287 GB), the packed Engram tables
    `/scratch/models/hy4-flash-engram` (61 GB), and AngelSlim's NVFP4 routed experts
    `/scratch/models/hy4-flash-angelslim/Hy4-flash-SPARK-4Bit.gguf` (84 GB).
- Production instances of `services.unholy`, each on its own port: `ds4` (served name `dsv4-flash`,
  port 8200), `glm` (`glm5.3-flash`, port 8250) and `hy4` (`hy4-flash`, port 8270).
  `services.llmMode` serves one at a time; hy4 is serving now, and the configured default is ds4.
  Disk snapshots go to `/work/unholy-snapshots`, on the SATA array.

## Build / run (on son-of-anton)

`tools/box/sync.sh` runs on the dev machine: it copies the checkout to `/work/unholy-perf` and builds
there (`--no-build` copies only). The GPU scripts stop and restore the llm-mode services around their
work. Build by hand in that tree with:

```
cd /work/unholy-perf
nix develop -c bash -c 'cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=$CMAKE_HIP_COMPILER \
  -DCMAKE_HIP_COMPILER=$CMAKE_HIP_COMPILER -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH && ninja -C build'
```

Production geometry, written with the CLI's own flag names (all three pass
`--snapshot-dir /work/unholy-snapshots` for the disk tier):

- `ds4`: `--model /scratch/dsv4-ve --kv-tokens 1572864 --max-model-len 786432 --max-num-seqs 8
  --spec-drafts 5 --prefix-snapshots 64 --disk-snapshots 1024 --port 8200`.
- `glm`: `--model /scratch/models/glm53-flash-exl3-4.05bpw --kv-tokens 1048576 --max-model-len 786432
  --max-num-seqs 8 --max-batch-tokens 3072 --spec-drafts 1 --prefix-snapshots 64 --disk-snapshots 256
  --port 8250`.
- `hy4`: `--model /scratch/models/hy4-flash-fp8 --engram /scratch/models/hy4-flash-engram
  --experts-gguf /scratch/models/hy4-flash-angelslim/Hy4-flash-SPARK-4Bit.gguf --kv-tokens 1048576
  --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 2048 --spec-drafts 5
  --prefix-snapshots 64 --disk-snapshots 256
  --routing-log /work/unholy-snapshots/hy4/routing-log.txt --port 8270`.

For development, run the built binary with the same model flags on port 8300 (`tools/box/serve.sh`).
`unholy serve` with no arguments lists every flag; `--max-slots`, `--max-seq` and `--num-pages` are the
older names of `--max-num-seqs`, `--max-model-len` and `--kv-tokens`.

## Hy4 flash

### Done

- [x] The forward runs the FP8 release through the oracle's arithmetic and is at the oracle's noise
      floor on code: at 1032 tokens mean KL 5.115e-3 and top-1 97.77%, where the oracle's own bf16
      run differs from its fp32 twin by 5.83e-3 / 98.06%. At 4104 tokens it is 5.693e-2 / 94.88%
      against that twin (the oracle's own bf16 run: 6.11e-2). Resident test, 2026-11-21 build.
- [x] The resident model splits the layers at layer 20 between the two cards and keeps the cold
      experts on the APU, with device-side flags and two steps in flight. The Engram tables are
      packed (61 GB) on the NVMe and read by 64 reader threads while the cards run; uncached reads
      take 0.53 ms for a decode step and 2.4 ms for a verify step.
- [x] Experts are served in the release's FP8 format and, for production speed, in NVFP4 from
      AngelSlim's GGUF (84 GB instead of 149 GB). DFly2 drafts five tokens per step, verified while
      their cumulative probability holds (0.2 with NVFP4, 0.4 with FP8); its drafts match an
      independent PyTorch drafter, and greedy decoding gives the same tokens with and without them.
- [x] Vision is in: preprocessing bit-exact with transformers' processor, the tower on the APU and
      M-RoPE positions. A synthetic image with shapes and the text "UNHOLY 42" was read correctly,
      followed by 24-29 tok/s decode and prefix reuse across requests with the same image.
- [x] Serving is in production as llm-mode `hy4`, with a 1M-token pool, 2048-token steps, NVFP4
      experts, DFly2, the vision tower, 64 RAM snapshots, 256 more on disk and a routing log that
      keeps the hot experts following traffic. The owner's gate of 20 tok/s decode was met.
- [x] Decode work since the first served version: few-row GEMVs, fused sublayer boundaries,
      split-key attention for short steps and a shortlist for DFly2's head. Served NVFP4 decode
      went from 45.7 to 50.2 tok/s mean, FP8 from 34.9 to 38.7 (DECISIONS 2026-11-20).

### Production numbers (2026-11-21, `docs/bench/perf-hy4-2026-11-21.txt`)

- With NVFP4 experts and production DFly2, one stream decodes at 45.0 / 41.0 / 61.9 tok/s on code /
  prose / short reasoning (43.7 / 41.0 / 63.7 in the second round), with 36.2-56.5% of the drafts
  accepted and 1.94-3.47 tokens per step.
- Prefill of unique text: 983 tok/s at 4k (4.50 s to the first token), 1197 at 34k, 1200 at 144k and
  1174 at 586k (498.63 s); decode after the 586k prompt is 37.6 tok/s.
- The 48 GSM8K chat requests over HTTP, at concurrency 1 / 2 / 4 / 8: 47.9 / 63.3 / 81.4 / 93.7
  tok/s aggregate.
- With the release's FP8 experts (the owner's preference for quality), on a dev server with the
  production flags on 2026-11-20: 29.0-49.5 tok/s on the same decode prompts, at 54.7% of the
  routing predicted on the cards against 72.1% for the production NVFP4 profile.
- Accuracy of the production build against the layer-streamed transformers oracle: code1024 KL
  5.115e-3 / top-1 97.77%; code4096 against its fp32 twin KL 5.693e-2 / 94.88%; code1024 with
  NVFP4 experts KL 2.636e-2 / 95.93%.

### Open items

- [ ] Only 48% (card 1's layers) to 66% (card 0's) of the pairs in the served prompts are on the
      cards, where the plan predicted 73%. A placement made from those prompts' routing in sample
      gives 77-82% on the cards, 45.3 ms a step and 58.2 tok/s mean against 49.9 ms and 53.5;
      the owner's production log does not fit those prompts (50.5 ms). 2026-12-02: the
      per-conversation expert cache is in (`--expert-cache`, with FP8 on the cards and every expert
      in NVFP4 on the APU); its share of the decode routing is 51-60%, bounded by the cards' 4640
      FP8 slots.
- [ ] A six-row verify step reads three to four times the expert bytes of a one-row decode step
      (the APU's cold experts take 32 ms instead of 11 ms), which holds back the draft gain.
- [ ] Rare logits outliers in full engine-batch runs, one request in some runs at concurrency 1,
      still have no cause (DECISIONS 2026-10-15: not the 230 W cap, no PCIe AER errors, VRAM ECC
      off).
- [ ] The owner prefers the release's FP8 experts for quality, while production runs NVFP4 for
      speed; speed work therefore targets FP8, where fewer experts fit on the cards. 2026-12-02:
      `--apu-experts-gguf` keeps FP8 on the cards and NVFP4 on the APU: 47.6 tok/s against 37.9 (FP8)
      and 52.2 (NVFP4), accuracy between the two; `--expert-cache 32` moves the cards' FP8 copies with
      the conversations: decode steps 4-9% shorter, 55% of the decode routing on the cards instead of
      48% (DECISIONS 2026-12-02).

The milestone checklist below is DeepSeek-V4's history; it is kept as written, and the live state of
all three models is above.

## Milestone 1 (foundation)

- [x] flake + CMake (TheRock 10.1 SDK, fat gfx1201/gfx1151)
- [x] `unholy-probe`: PCIe paths, verified transfers, signalling latency (DECISIONS 2026-10-11)
- [x] checkpoint reader + CPU reference decoders: native (MXFP4, fp8 block-scaled) and EXL3 (bit-exact vs exllamav3)
- [x] device weight loader (O_DIRECT coalesced uploads into per-device arenas; full resident load ~21 s)
- [ ] memory planner dry-run against the probe JSON (4 x 512k slots, hot/cold expert split)

## Milestone 2 (correct forward)

- [x] oracle: DeepSeek's model.py layer-streamed on one R9700 (`tools/ref/oracle`), 2606/223/18/11/4054
- [x] reference kernels (`src/kernels/ref_*.hip`) and the reference layer forward (`src/model/dsv4.hip`):
      reference rounding points, chunked prefill, window ring + compressor rings + paged compressed rows
- [x] per-layer comparison against the oracle (`unholy-layer-test`) and intermediate dumps
      (`UNHOLY_DUMP`, `tools/ref/compare_dump.py`)
- [x] full-model logits vs oracle (`unholy-ref-run`): mean KL 9.6e-3, top-1 95.7% vs the oracle's own
      noise floor 9.9e-3 / 96.2% (DECISIONS 2026-10-11) — correct
- [x] DSpark (the checkpoint's `mtp.*` block drafter): matches the reference; speculative decoding
      with exact acceptance, ring backups/restores, --spec-drafts (DECISIONS 2026-10-12)

## Milestone 3 (serving)

- [x] tokenizer (`src/text/tokenizer.cpp`, PCRE2): identical to HF `tokenizers` on 91k adversarial +
      real strings except code points assigned after HF's Oniguruma tables; decode identical;
      5.3M tok/s (`tools/ref/tok_compare.py`)
- [x] chat format + streaming output parser (`src/text/chat.cpp`): byte-identical to
      `encoding_dsv4.py` (golden 4/4, 20k random conversations), request path identical to vLLM's
      `apply_chat_template` (text and ids), parser identical to the reference at any chunking
      (`tools/ref/chat_compare.py`)
- [x] scheduler + paged cache manager (`src/engine/engine.cpp`): continuous batching, decode-first
      steps with chunked prefill in the remaining budget, shared page pool with recompute preemption,
      slots; verified against a fake paged model under contention (`unholy-sched-test`)
- [x] OpenAI-compatible server (`src/server/openai.cpp`, cpp-httplib): chat + completions with SSE,
      tool calls, reasoning (`reasoning` and `reasoning_content`), stop strings, logprobs, usage,
      /tokenize, /detokenize, /metrics; `unholy serve` (`tools/unholy/main.cpp`)
- [x] NixOS module / service (/etc/nixos modules/services/unholy: native experts, 2M-token pool, 1M per
      request; polkit lets son-of-anton stop/start it for development)
- [x] prefix caching (page hashes + slot-state snapshots; logprobs identical to uncached), vLLM-style
      KV flags, cached_tokens in usage
- [x] GPU fault: c7 under the 230 W power cap (DECISIONS 2026-10-12); clean at 300 W
- [x] vision: CPU preprocessing bit-exact with the reference, ViT + Aligner on the APU at the reference's
      own noise floor, image tokens end to end (DECISIONS 2026-10-12)
- [x] logging: a line per finished request (queue, ttft, prefill / decode tok/s, draft acceptance) and a
      periodic engine line (`--log-interval`, default 10 s: throughput, queue, KV use, prefix hit rate,
      draft acceptance by position); request log checked against deliveries in `unholy-sched-test`
- [x] PLX switch (both cards on one Gen4 x4 uplink): compact card <-> APU expert transport (fp8 inputs per
      token, bit-identical; outputs combined per token on the APU): prefill 1062 tok/s average to 512k
      (971 before the switch), card <-> card 26 GB/s (DECISIONS 2026-10-12)
- [x] decode latency (DECISIONS 2026-10-14/15): single-stream 56.7 -> 34.2 ms/token at 4k, 87.6 -> 44.8 ms at
      512k (W8A8 GEMV fp8 decode, single-workgroup kernels spread, attention staging bank conflict and split
      across workgroups, top-k on several workgroups for long rows, fewer launches); bit-identical logits
- [x] disk tier for the prefix cache: `--snapshot-dir DIR --disk-snapshots N` (snapshots spilled to /work, DECISIONS 2026-11-03)
- [x] decode scaling: one attention / top-k launch for all chunks, skinny WMMA GEMMs for verify steps of 9-64
      rows and the APU's expert GEMM with the weights in registers (all bit-identical); serve's defaults add
      more hot experts, 64-token expert GEMVs and the drafter's WMMA attention (noise-level changes): GSM8K
      sweep 22.2 / 36.5 / 45.5 / 56.3 -> 31.6 / 54.3 / 69.9 / 85.5 tok/s at 1 / 2 / 4 / 8; `--exact 1`
      (2026-10-12 outputs token for token, unholy-engine-batch) 31.2 / 51.8 / 62.4 / 72.1. Two decode
      micro-batches: across steps (`--decode-split 1`) or exactly within a step (`UNHOLY_MICROBATCH=1`), both
      off: no gain on this build (DECISIONS 2026-10-15)
- [ ] rare run-to-run outliers in the logits (one request in some full runs at concurrency 1), in the 2026-10-12
      build as in this one; cause open (not the 230 W cap, which is deliberate; no PCIe AER errors; VRAM ECC off).
      DECISIONS 2026-10-15
- [ ] multi-stream decode and prefill are bound by the cold experts' bytes on the APU (65-82% busy): more
      routing on the cards (scratch went 3.21 -> 2.24 GB per card; KV pool size is the other lever) or a
      faster APU grouped GEMM (MXFP4: 18.8 TFLOPS at 28 rows per expert, 26.9 at 57, after the v_perm dequant
      and double-buffered A; its weight stream caps it at ~25 at 28 rows. DECISIONS 2026-11-03)
- [x] two steps in flight (card pipelining): 16k prefill 1087 -> 1680 tok/s
- [x] routing profile from our own traffic (`data/expert_profile_unholy_mixed.txt`, default for runs)

### Reference path vs oracle, per layer (1024 prefill + 8 decode, code prompt)

| layer | type | prefill rel L2 | decode rel L2 | bit-identical |
|---|---|---|---|---|
| 0 | window, hash-routed | 1.1e-2 | 1.3e-2 | 73% |
| 2 | CSA, hash-routed | 4.5e-3 | 3.1e-3 | 59% |
| 3 | HCA | 7.7e-3 | 5.2e-3 | 44% |

Bisected on layer 0 (`compare_dump.py`): projections 99.9% bit-identical; the attention kernel on the
oracle's exact inputs 98.5% (rel 4e-4); the wo_a einsum turns the 1.5% one-ulp differences into 12%
(K = 4096 sums); every fp8 activation quantization then amplifies ~3x (an e4m3 step is 12.5%, so a
0.4% input change flips some roundings): wo_b 3e-3, MoE input 3.8e-3, MoE output 1.2e-2. Inherent to
re-implementing a QAT'd fp8-activation model with a different fp32 summation order; judged end to end.
