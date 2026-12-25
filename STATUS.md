# STATUS

Live state. Design and targets: `DESIGN.md`; history and evidence: `DECISIONS.md`.

## Where things are

- Source of truth: `github.com/ewtodd/unholy`. The build/run tree on son-of-anton is
  `/work/unholy-perf`, a checkout synced from the dev machine by `tools/box/sync.sh` (`.synced-rev`
  says which commit). `/scratch` holds model weights only; `/work` holds the dev scripts, inputs,
  runs and snapshots (`tools/box/README.md`).
- Toolchain: `github:ewtodd/therock-sdk-nix` (ROCm 10.1.0, gfx120X-all dist; fat binaries for
  gfx1201 + gfx1151), available through `nix develop` in that tree.
- Models served: **Hy4.1 flash** across both R9700s and the iGPU (BF16 release, experts quantized to e4m3
  at load), **NemoChonk Nano** on the iGPU alone. Hy4 flash (DFly2) was retired from main on 2026-12-24;
  DeepSeek-V4-Flash and GLM-5.3-Flash were retired on 2026-12-18 (the tag `deepseek-glm-final` serves
  them, `tools/retired.sh`; their weights are in son-of-anton's cold storage, `/cold`).
- Weights:
  - Hy4 flash: `/scratch/models/hy4-flash-fp8` (FP8 release, 287 GB), the packed Engram tables
    `/scratch/models/hy4-flash-engram` (61 GB), and AngelSlim's NVFP4 routed experts
    `/scratch/models/hy4-flash-angelslim/Hy4-flash-SPARK-4Bit.gguf` (84 GB).
  - Hy4.1 flash: `/scratch/models/hy4.1-flash` (BF16 release, 411 GB) and the packed Engram tables
    `/scratch/models/hy4.1-flash-engram` (61 GB).
  - NemoChonk Nano: `/scratch/models/nemochonk-nano-95b-a7b-preview` (Mistral's release, 63 GB).
- Production instances of `services.unholy` are defined in `/etc/nixos/hosts/son-of-anton/configuration.nix`
  on e-workstation (owner deploys to son-of-anton): `hy4.1` (served name `hy4.1-flash`, port 8270, its own
  llm-mode `hy4.1`) and `nemochonk` (`nemochonk-nano`, port 8280, `devices = "2"`), which runs beside
  Radiance's Qwen 4 on the cards in llm-mode `mistral`. Disk snapshots go to `/work/unholy-snapshots`,
  on the SATA array. As of 2026-12-24 17:10 CST, son-of-anton is in llm-mode `hy4.1` and the `hy4.1`
  instance is active (binary `8a22c978`); `nemochonk` is inactive in that mode.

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

Production geometry, written with the CLI's own flag names (from `/etc/nixos/hosts/son-of-anton/configuration.nix`):

- `hy4.1`: `--model /scratch/models/hy4.1-flash --apu-experts-gguf
  /scratch/models/hy4.1-flash-angelslim/Hy4.1-flash-SPARK-4Bit.gguf --expert-cache 32 --kv-tokens 1048576
  --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 2048 --spec-drafts 7 --prefix-snapshots 64
  --snapshot-dir /work/unholy-snapshots/hy4.1 --cache-gb 150 --cache-days 30
  --routing-log /work/unholy-snapshots/hy4.1/routing-log.txt --port 8270`.
- `nemochonk` (`HIP_VISIBLE_DEVICES=2`): `--model /scratch/models/nemochonk-nano-95b-a7b-preview
  --kv-tokens 1048576 --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 4096 --prefix-snapshots 32
  --spec-drafts 3 --snapshot-dir /work/unholy-snapshots/nemochonk --cache-gb 150 --cache-days 30 --port 8280`.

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

## Hy4.1 flash

Tencent's `tencent/Hy4.1-flash` BF16 release is supported by the same engine. The backbone config is identical to
Hy4 flash; the differences are in the drafter (DFly2.1: 7 drafts, block of 8, fuse012, low-rank logit correction,
confidence head) and in expert storage (BF16 in the release, quantized to the FP8 release's e4m3 + bf16 128x128
layout at load). `Hy4Config::from_hf` reads the drafter fields from the checkpoint config, so both releases share
the same binary.

Measured 2026-12-24 (`docs/bench/perf-hy41-2026-12-24.txt`), FP8 experts on the cards and APU, `--spec-drafts 7`:

- `unholy-curve`, without the drafter: prefill 1711 tok/s at 33k, 1240 at 98k, 1170 at 295k, 1165 at 492k, 1181
  tok/s average over the 524k run; decode 24.4 / 23.8 / 23.1 / 21.0 tok/s at 4k / 33k / 131k / 524k.
- served with DFly2.1: decode 30.2, 30.6, 38.4 tok/s on code, prose and reasoning (temperature 0), drafts 45-64%
  accepted, 2.3-3.9 tokens per step; prefill 849 / 956 / 1051 tok/s at 4k / 32k / 146k tokens; two concurrent
  256-token requests 35.4 tok/s aggregate.
- `--mxfp4 1` (MXFP4 experts): curve prefill 2033 tok/s at 33k, 1961 at 131k; decode 26.7 / 26.1 tok/s at
  4k / 131k. Served with DFly2.1: decode 51.5, 41.1, 57.6 tok/s on code, prose and reasoning; two concurrent
  256-token requests 59.2 tok/s aggregate. Accuracy is much lower than fp8: mean KL 2.65e-1 / 92.25% top-1
  against the BF16 oracle, so it is a speed option, not the quality default.
- AngelSlim SPARK-4Bit NVFP4 GGUF (`AngelSlim/Hy4.1-flash-GGUF`, 162.5 GB): all-NVFP4 KL 9.94e-2 / 94.28%
  top-1, 24.9 s load, 48.9 tok/s at 2 users; APU-only NVFP4 with `--expert-cache 32` KL 3.26e-2 / 96.51%
  top-1, 34.3 s load, 37.2 / 40.5 / 54.2 tok/s decode and 51.3 tok/s at 2 users. The expert cache now fills
  BF16-release card slots through `hy4_bf16_block_fp8`. The 2026-12-24 `/etc/nixos` config selects APU-only
  NVFP4 plus cache 32.
- load takes ~65-73 s (including BF16 expert quantization and the Engram mapping).

Accuracy (2026-12-24, transformers PR #50903 head `aac86b4`, `code1024`, 1032 positions): engine with fp8
experts against the BF16 oracle mean KL 4.70e-2 / top-1 96.12%; against an oracle with the same fp8 expert
quantization 1.57e-2 / 97.97%. Hy4.1's transformers code differs from Hy4's in two ways the engine now follows:
Engram embeddings always get the per-vector fp8 round trip, and RoPE cos/sin stay fp32.

Deployed (2026-12-24 17:10 CST): `/etc/nixos` ba6fad31 (unholy `8a22c978`) is live on son-of-anton in llm-mode
`hy4.1`. Startup with the routing log gives card 0 layers 0-20 (2138 hot experts, 15.36 GB), card 1 layers 21-41
(1807, 13.02 GB), APU cold experts 83.58 GB, 49.7% of predicted routing on the cards; with vision loaded,
card 1's dense weights are 9.42 GB and each card's cache is 7.73 GB (vs 6.91 / 3.84 in `unholy-curve`).
In served traffic to 101k tokens (prefix hit 97-99%, store ~25.4 GB / 4934 pages / 394 snapshots) decode
runs 51-58 tok/s with 65-70% of drafts accepted
and 3.5-4.3 tokens per step, while the expert cache does 449-669 swaps/60 s and has 47.8-57.5% of the picks
on the cards. `spec_min_conf` is the 0.4 cumulative confidence default (production passes no
`--spec-min-conf`; `--apu-experts-gguf` leaves `experts_gguf` empty, so `tools/unholy/main.cpp:414` picks 0.4).

Indexer top-k (2026-12-24, `docs/bench/perf-hy41-indexer-2026-12-24.txt`): `hy4_topk` replaces glm_topk for the
pooled-group selection (12-bit histogram, ordered compaction, bitonic sort; 2.4-4.1x faster at 16k-524k, bit-exact
in `unholy-hy4-topk-test`) and `idx_scores_kernel` stages a 64-key tile once per block. A/B against `8a22c978`:
524k curve 443.8 -> 436.8 s (1181 -> 1200 tok/s, +1.6%), deep chunks 2.9-5.4% shorter, decode logits bit-identical
at 32k/131k/262k. Committed as `dc0808c`.

Grouped expert GEMM (2026-12-24, `docs/bench/perf-hy41-grouped-gemm-2026-12-24.txt`): 128-row tiles and 64-K
prefetched slabs in `fp8_grouped_kernel` (both fp8 and NVFP4). 131k curve 1274 -> 1473 tok/s (+15.6%, bit-identical);
production flags (APU NVFP4 + cache) 1300 -> 1561 tok/s (+20.1%). It was the largest kernel in a 32k trace (2036 ms
of a 2.3 s chunk on the APU).

Dense bf16 GEMM (2026-12-24, `docs/bench/perf-hy41-bf16-gemm-2026-12-24.txt`): 128-row tiles and 64-K prefetched
slabs in `bf16_kernel` (the cards' dense projections, ~850 ms per card per 32k chunk in the trace). 131k curve
1473 -> 1804 tok/s (+22.5%, bit-identical); production flags 1557 -> 1940 tok/s (+24.6%).

Expert epilogues (2026-12-24, `docs/bench/perf-hy41-epilogue-2026-12-24.txt`): `swiglu_clamp`, `swiglu_clamp2`,
`scale_rows`, `moe_sum` vectorized to 8 columns a thread and SwiGLU bounded to each side's own pair rows. 131k curve
1804 -> 1859 tok/s (+3.0%, bit-identical); production flags 1921 -> 2020 tok/s (+5.1%).

Attention transpose (2026-12-24, `docs/bench/perf-hy41-attn-transpose-2026-12-24.txt`): `mla_attn_kernel` stages
sK then transposes to sVt with lanes across keys instead of the 32-way-conflicted per-thread scalar stores.
131k curve 1861 -> 2072 tok/s (+11.3%, bit-identical).

Open items:

- [x] The `/etc/nixos` Hy4.1 changes are deployed; `hy4.1` llm-mode serves `hy4.1-flash` from binary `8a22c978`.
- [ ] A published Hy4.1 FP8 checkpoint (standard block-FP8 experts, BF16 dense) has not been generated yet.

## NemoChonk Nano

Plan, checks and numbers: `docs/PLAN-nemochonk-nano.md`; production numbers:
`docs/bench/perf-nemochonk-2026-12-18.txt`, at long contexts `docs/bench/perf-nemochonk-depth-2026-12-18.txt`.
Prefill ~2000 tok/s to 16k (one sequence, 4096-token steps), a step at 400k 3.3 s (1226 tok/s); decode
48 ms a step without drafts at 32k (54 before the fp8 linears), served with MTP drafts 30 tok/s on code and 21 on prose; images through its Pixtral
encoder; KL at the oracle's noise floor for text and images.

### Open items

- [x] Prefixes on disk: the persistent prefix store (2026-12-18), for both models.
- [x] Deterministic past 2048 positions (2026-12-18): the top-k wrote its picks in an order atomics chose, and
      attention summed in that order (KL ~5e-3 between identical runs); now a fixed order, bit-identical.
- [x] Long contexts (2026-12-18): the top-k was 85% of a prefill step at 400k (16 of 18.5 s) and 10.7 ms of a
      decode step; two passes at memory speed instead of six at its latency.
- [x] Decode: fp8 storage of the MXFP8 linears (2026-12-18): bit-identical, 54.2 -> 48.4 ms plain at 32k.
- [ ] Prefill: the wide residual's write and read in one kernel, attention over the key union of neighbouring rows
      at long contexts; the indexer's histogram in its scoring kernel (one read of the scores less).

## Improvement audit (2026-12-24)

Code audit of both served models against the deployed config above. Gains are estimates from code and existing
traces, not new measurements, except where a number is quoted from `docs/bench/` or `DECISIONS.md`.

- **Hy4.1 prefill at depth (first target).** Done 2026-12-24: `hy4_topk` replaces `topk_seg_kernel` and
  `idx_scores_kernel` now shares each 64-key pooled tile across the pass's queries. Measured: 524k curve +1.6%
  overall, deep chunks 2.9-5.4% shorter, logits bit-identical (see the Hy4.1 section). The audit's estimate that
  indexer scores + top-k were the whole ~1.1 s depth growth was too high: top-k was ~290 ms per 3.5 s deep chunk
 per card, and idx_scores compute remains, so profile a deep chunk before the next attempt there. Done 2026-12-24
 (second step): `fp8_grouped_kernel` now uses 128-row tiles and 64-K prefetched slabs (mx_moe tiling; profile had
 it at 2036 ms of a 2.3 s chunk on the APU). Measured: 131k curve 1274 -> 1473 tok/s (+15.6%, bit-identical);
 production NVFP4/cache flags 1300 -> 1561 tok/s (+20.1%) (see `docs/bench/perf-hy41-grouped-gemm-2026-12-24.txt`).
 Next: the cards' dense bf16 `bf16_kernel` (~850 ms/card/32k chunk) and fusing the SwiGLU / scale epilogues
 (285 ms of the APU's chunk). Served-only prefill loses time to 262k sub-100 B Engram `pread`s per 2048-token step
 (`src/model/hy4.hip:1077-1102`) competing with BF16 expert-cache fills on `/scratch`.
- **Hy4.1 decode.** `draft()` (`src/engine/hy4_resident.hip:1320-1365`) puts the whole DFly2.1 compute behind the
  `drafted_` event that gates card 1's next step (`:1294`) and blocks the host; splitting the shared-state
  dependency from the drafter compute should hide 5-7 ms/step. Verify rows still scale APU bytes
  (`DECISIONS.md:1958-1985`, 7.2 ms at 1 row vs 38.5 ms at 8); sweep `--spec-min-conf` above the current 0.4
  or cap verify rows by APU load. `hy4_mla_attn` uses 16 splits for every `n<=8` chunk, which costs partial
  traffic and 336 combine launches at 8 requests.
- **Accuracy.** Load-time FP8 (`hy4_bf16_block_fp8`) is bit-exact to the oracle twin, so the remaining gap is
  quantization and small arithmetic details. `--mxfp4` from the BF16 release double-quantizes and searches only
  two exponents (`src/kernels/hy4.hip:1165`): a load-time-only fix, no runtime format change. `rope_parameters`
  beyond `rope_theta` are ignored (`src/model/hy4.hip:80-86`), and the Engram lookup norm misses one bf16
  rounding (`src/kernels/hy4.hip:661-683`). Finer card-expert quantization would improve accuracy but changes
  bit-for-bit layouts, so it needs the owner's approval.
- **NemoChonk.** Indexer scores re-read all keys per verify/draft row with no key sharing
  (`src/kernels/nemochonk.hip:768-796`); MTP confidence is normalized over the 32k shortlist rather than the
  full vocabulary (`src/engine/nemochonk_model.hip:950-959`), inflating acceptance thresholds; KV is stored as
  fp8-rounded-in-bf16 (1024 B) where the kernel already supports true e4m3 (528 B), bit-identical.
- **Correctness (shared engine).** Abort or early EOS/stop during a verify chunk leaves `s.computed` and
  `valid_end` past `s.tokens` (`src/engine/engine.cpp:904-936`), so `hash_pages` (`:292-300`) and
  `commit_snapshot` (`:1033-1035`) can read past the token vector and register/persist hashes for KV that
  contains unaccepted drafts. Clamp both to `s.tokens.size()` and skip `commit_snapshot` unless
  `valid_end == it.end`.
