# Plan: DeepSeek-V4.1-Flash as a three-device model in unholy

Date: 2026-12-22. Direction set by the owner: build it in unholy. The point is the
unholy-specific work, splitting the model across the two R9700s and the Strix Halo APU
(expert placement, attention, KV, kernel tuning) to get a better quant and better
prefill/decode than any single engine gives today.

## Goal

Serve DeepSeek-V4.1-Flash-1214 on son-of-anton across 2x R9700 (gfx1201) + the Strix
Halo APU (gfx1151), beating gufo's single-APU numbers with a less-quantized model.

The bar to beat, all measured on this class of hardware:

| engine | layout | quant | decode | prefill |
|---|---|---|---|---|
| gufo | Strix Halo only | UD-IQ2_XXS (2-bit, KL 0.142) | ~18-21 tok/s | ~1,137 tok/s warm |
| Maya | 2x R9700 + CPU lane | 2-3 bit | 49 tok/s | 845 tok/s |
| Strata (removed) | 4x R9700 | 2.0-2.25 bit | ~48-59 tok/s | ~1,160 tok/s |

Target: decode well above gufo's ~18-21 and prefill at or above its ~1,137, at a
quant better than UD-IQ2_XXS. Prefill is the priority (the owner's floors: prefill
>1,000 tok/s at depth, decode >20 tok/s at 2 users; every number labelled with context depth).

## Why this is winnable

- **Fewer active parameters in prefill.** V4.1-Flash activates 8B per token in prefill
  (16B in decode), against V4-Flash's 13B. The Causal Encoder-Decoder split means the
  20 decoder layers run only over a prompt's last ~140 positions; the 20 encoder layers
  carry the prefill. DeepSeek designed it for cheap prefill in coding agents.
- **The R9700s do the work gufo cannot.** gufo runs everything on the APU's bf16-only
  path. The R9700s have fp8 tensor cores (radiance measures gfx1201 sustained fp8 330,
  int8 334, bf16 170 TFLOP/s) and far more bandwidth than the APU's ~212-240 GB/s.
  Attention, dense weights, KV and the hot experts belong on the cards.
- **The APU's 124 GB is expert capacity, not compute.** Together the devices give
  ~188 GB, enough to hold a larger quant than gufo's 2-bit with only a cold tail
  streamed.
- **Streaming is cheap when done right.** Maya's skip-unpicked, heat-driven placement
  and next-layer prefetch, and gufo's expert-stream store, all show a streamed expert
  costing little when the hot set stays resident. The engines that stream well reach
  ~99% decode route hits.

The hard part is not kernels, it is the split: which layers and experts live where, how
the cold tail streams, and how the two cards and the APU overlap. That is the work this
plan is for.

## The model (verified against the checkpoint and gufo/radiance source)

- 40 layers: 20-layer causal encoder (0-19) + 20-layer decoder (20-39). hidden 5120.
- Attention: MLA (q_lora 1280, o_lora 1024), 64 heads, head_dim 512, 1 KV head,
  sliding window 128, plus a two-level sparse indexer (top-k 512, hierarchical candidate
  pool) and a sink token. Compressed KV ~890 bytes/token.
- MoE: top-6 of 384 routed + 1 shared, sqrt-softplus router. Routed experts natively
  MXFP4 (E2M1 + E8M0 scale per 1x32), 15,360 experts x 18.8 MB = 288.8 GB. Non-expert
  weights block-FP8.
- Engram: n-gram conditional memory on layers 1 and 14, native MXFP8 (189 GiB = 203 GB),
  read from SSD, 24 rows per token.
- Drafter: DSpark, in-checkpoint (block 5, target layers 37/38/39, Markov rank 256, the
  drafter is itself a 128-expert top-3 MoE). No MTP for late V4/V4.1.
- 748B total (552B backbone + 196B Engram), 8B/16B active prefill/decode. 1M context
  (YaRN x16 from 64K). MIT license. Vision: 32-layer DeepSeek-ViT + 2-layer projector.
- DeepSeek-V4-Flash is a different, older model (284B, 43 layers, 256 experts). Do not
  conflate. The retired unholy engine ran V4-Flash, not V4.1.

## Memory budget (to be measured, not assumed)

Device memory: APU 124 GB usable + 2x R9700 32 GB = ~188 GB. The Strix Halo's GTT is
carved from system RAM, so a large host tier is not available; the cards' VRAM and the
APU are what there is.

| part | size | home |
|---|---|---|
| dense (attention, shared expert, router, mix) | ~7-10 GB | cards (fp8) |
| vision tower (if enabled) | ~1 GB | APU or card |
| KV cache | ~890 B/token, small | cards (fp8/i8) |
| DSpark drafter + its experts | ~5-15 GB | a card |
| routed experts | 146-289 GB by quant | cards (hot) + APU (bulk) + SSD (cold tail) |
| Engram table | 203 GB | SSD, rows read per token |

Expert room after dense/KV/drafter/scratch is roughly 150-160 GB. That decides the quant.
Only the routed experts are quantized; the Engram stays at high precision (below), which
is the common mix.

**Target: EXL3 at about 2.9-3 bpw for the routed experts.** Mia-AiLab's V4.1-1214 EXL3
builds are reliable (owner). Separately, a 3 bpw V4.1 EXL3 build reports mean KL ~0.011
nats on agentic coding text. That is roughly 197-204 GB of experts (estimate from bpw;
M0 confirms), so ~76-80% stays resident and only a ~45-50 GB cold tail streams, at quality
well above gufo's 2-bit.

| routed experts | size | resident at ~155 GB | quality |
|---|---|---|---|
| UD-IQ2_XXS (gufo's, the bar) | 146 GiB | ~all | KL 0.142 |
| **EXL3 ~2.9-3 bpw (target)** | **~197-204 GB** | **~76-80%** | **KL ~0.011 reported** |
| UD-Q2_K_XL | 178 GiB | ~87% | KL 0.088 |
| UD-Q4_K_XL = native MXFP4 | 288.8 GB | ~54% | lossless |

EXL3 caveats: third-party V4.1 EXL3 loads have known gaps (Project Maya issue #806), and
unholy's EXL3 kernels are from the V4 engine and need porting to V4.1. UD-Q4_K_XL's experts
are native MXFP4 (lossless, and note it is not a "middle ground" but the top), which the
retired engine already has kernels for, so it is the fallback if EXL3 stalls. M0 measures
KL/top-1 of the candidates against the oracle before committing.

**Engram: native MXFP8 (189 GiB = 203 GB) on the SSD, not heavily quantized.** The DeepSeek
release and Unsloth's GGUFs ship it at IQ4_NL (110 GB) to save space, but that degrades
quality; an independent port re-measures at MXFP8 for this reason. Q5_K/Q6_K are acceptable.
The 2.9-3 bpw figure above is the experts only; the Engram is separate and points at the
original high-precision shards on SSD.

## Relationship to Hy4 flash (the template)

Hy4 flash is the same family as V4.1 and unholy already serves it across the two cards
and the APU (`engine/hy4_resident.hpp`): hyper-connection streams, gated MLA, an indexed
(sparse) plus sliding-window attention split, a latent MoE with a shared expert, an Engram
read from the SSD, hot experts on the cards and cold ones on the APU with a per-conversation
decayed expert cache, two steps in flight, a drafter, and vision. V4.1 is an extension of
that path, not a new engine. The work is the deltas:

- **CED:** 20 encoder + 20 decoder layers; the decoder runs only over the prompt's last
  ~140 positions (Hy4 has no encoder/decoder split).
- **Router:** sqrt-softplus, top-6 of 384 (Hy4: sigmoid + bias, top-16 of 512).
- **Expert format:** native MXFP4 / EXL3 ~2.9-3 bpw (Hy4: fp8 e4m3).
- **Engram:** V4.1's n-gram memory on layers 1 and 14, MXFP8, 24 rows/token (Hy4: bi/trigram
  96-value rows on layers 1/11/21/31).
- **Indexer:** V4.1's two-level hierarchical candidate pool, top-k 512 (Hy4 recalls 511 of
  the 4-token groups past 2048).
- **Drafter:** DSpark, in-checkpoint (Hy4: DFly2).
- **MLA dims:** q_lora 1280, o_lora 1024, head_dim 512.
- **An SSD expert tier:** V4.1's routed experts (~200 GB at the target quant) exceed the
  APU plus cards, so the coldest tail streams from SSD. Hy4's experts all fit on the APU,
  so this tier is new infrastructure the Hy4 cache does not have.
- **Vision:** the DeepSeek-ViT tower (Hy4 has its own vision path to adapt).

Keep the Hy4 engine's scheduler, prefix store, StepModel and 3-device orchestration. Build
the V4.1 model path and the SSD expert tier against the M0 oracle. Do not inherit the
retired DSV4 engine's numbers (see the engine-trust note); treat it and the mined engines
as references.

## The three-device split (the core of the work)

This is the unholy-specific part. Initial placement, to be tuned by a search like
Strata's `dsv41_fit.py` against a routing profile:

- **Cards (2x R9700):** attention (MLA + sparse indexer), dense weights, KV, the hot
  experts (routing is skewed: the top ~30% of experts take ~80% of picks), and the DSpark
  drafter. These are the per-token-critical reads, so they run at card bandwidth on fp8.
- **APU (124 GB):** the bulk of the experts (warm set), read from pinned host memory the
  way the retired engine's `ApuExperts` already does, with device-side signalling.
- **SSD (NVMe + /stream, 7.78 GB/s together):** the cold expert tail and the Engram
  table, streamed with prefetch.

The retired engine already splits V4-Flash this way (card 0 layers 0-21, card 1 layers
22-42, APU cold experts) and hit 34-40 tok/s decode with the experts resident. V4.1 is
the same shape with more experts, so the cold tail must stream. The split search balances
how much of the hot set each device's cache holds, weighted by the routing profile.

## Making streaming cheap (the techniques, all published)

- **Skip-unpicked (Maya):** a prefill chunk transfers only the experts its router picked.
  Maya measured a chunk going from 51 GB to 5-7 GB, prefill 2K 53.8->210 and 8K
  171.7->330 tok/s, bit-identical. The single biggest prefill lever for a streamed model.
- **Heat-driven placement (radiance, Maya, gufo):** LFU-with-decay keeps the decode hot
  set resident. radiance's finding: the move budget, not the ranking, bounds the hit rate.
- **Next-layer prefetch (gufo, radiance, Maya):** run layer l+1's router on layer l's
  input and read the predicted misses in the background.
- **Split hit/miss launches (gufo):** resident experts run while misses read; every row
  keeps single-launch arithmetic, so output is bit-identical.
- **Peer-VRAM all-reduce (Maya):** between the two cards, a direct peer reduce measured
  3.46 ms against 18.16 ms host-mapped on an R9700 pair. Works on gfx1201 (fails on
  gfx1100, whose L2 caches the peer mapping).
- **Dual-drive tails (gufo):** split each expert read across the NVMe and /stream.

## Prefill and decode strategy

- **Prefill:** encoder layers 0-19 over every token, decoder layers 20-39 only over the
  last ~140 positions (CED/YoCo, as DeepSeek's own engine and gufo do). The cards' fp8
  GEMMs for attention and dense. Two-lane prefill (halo-hybrid: 1,450->2,200 tok/s) so a
  card's attention hides the APU trip. Skip-unpicked for the streamed experts.
- **Decode:** the per-token floor is the dense + attention + hot-expert reads, all on the
  cards. The APU and SSD supply the cold tail with prefetch. DSpark drafting (the
  in-checkpoint drafter) for the multi-token steps.

## Kernel and technique sources

| need | source |
|---|---|
| APU (gfx1151) routed-expert GEMM, indexer, sparse attention, hyper-connection, DSpark walk | gufo `src/models/deepseek41flash/kernels/rocm/` |
| APU expert-stream store design | gufo `src/runtime/hip/expert_stream/` |
| APU tuning tables, WMMA switch inventory, parity harnesses | Strata `docs/STRIX_HALO.md`, `engine/src/dsv41/*.hip.inc` |
| Cards (gfx1201) WMMA fp8/int8/bf16, sparse indexer, DSpark walk | radiance `libr4d/` |
| Cards + APU HIP scheduler and kernel work, two-lane prefill | sixvolts/llama-halo-hybrid `HALO-HYBRID.md` |
| Streaming: skip-unpicked, profile refresh, peer-VRAM AR, CPU lane | Project Maya `src/ds4/`, `docs/` |
| Tiered-expert placement, FileStager, heat engine, CPU-tail | radiance `core/place/`, `core/runtime/` |
| MoE cache + Direct-I/O expert streaming | llama.cpp / halo-hybrid `docs/moe-cache.md` |
| Model correctness reference | DeepSeek `inference/model.py`; llama.cpp `src/models/deepseek41.cpp` |

Licences: gufo MIT, radiance (check), Maya MIT overall but its DFlash2 drafter files are
CC BY-NC-ND (avoid if commercial; DSpark drafters from DeepSeek are MIT), halo-hybrid MIT,
Strata MIT. These are references to mine and re-derive in clean-room HIP, not to link.

## Milestones

Each ends with a measurement against the bar, a commit with numbers, and a DECISIONS
entry. GPU work needs a service window (the owner stops the mode, we restore it after).

**M0: ground truth and the quant confirmation (1-2 days, mostly compute).**
Stand up DeepSeek's reference `model.py` for V4.1 on this hardware, layer-streamed, as
the oracle: teacher-forced logits, per-layer dumps, the noise floor. Given the note about
the engine, treat every inherited number as unverified until it reproduces here. Fetch
V4.1-1214 (native MXFP4 + the MXFP8 Engram) and Mia-AiLab's EXL3 ~2.9-3 bpw experts.
Measure KL/top-1 of the EXL3 target (and the UD-Q4_K_XL fallback) against the oracle to
confirm the reported ~0.011 and settle the resident/streamed split. Exit: oracle
reproduces DeepSeek's generation; the EXL3 target confirmed or the fallback chosen.

**M1: V4.1 decodes on the Hy4 engine's 3-device path (the first measurable win).**
The V4.1 model code (CED, sqrt-softplus router, MLA, Engram, the hierarchical indexer) on
the Hy4 resident engine's scheduler, prefix store, expert cache and card/APU orchestration.
Place attention/dense/hot-experts on the cards, the bulk on the APU. Run at a quant that
fits without the SSD tier first. Exit: KL/top-1 against the oracle; decode beats gufo's
~18-21. This proves the split on V4.1.

**M2: the expert-streaming tier (the better-quant enabler).**
The NVMe + /stream store with skip-unpicked, heat placement, next-layer prefetch, split
hit/miss launches; the Engram store with read-ahead. Run the EXL3 ~2.9-3 bpw experts with
the ~45-50 GB cold tail streamed. Exit: the target quant serves; skip-unpicked's prefill
win lands; route hits stay high.

**M3: the cards' fp8 path, interconnect and prefill (the prefill win).**
fp8 GEMMs for attention/dense on the cards; peer-VRAM all-reduce between them; two-lane
prefill; CED/YoCo. Exit: prefill at or above gufo's ~1,137; the prefill techniques land.

**M4: DSpark, vision, serving.**
DSpark tuning; the DeepSeek-ViT vision tower (in scope), adapted from Hy4's vision path;
llm-mode, maitred and prefix-store integration. Exit: served end to end with images;
concurrency checks; production-ready.

## Correctness gates and known traps

- Every milestone is gated on KL/top-1 against the M0 oracle. Where a technique claims
  bit-identical output (skip-unpicked, split launches, peer-AR), check it.
- Traps other engines paid for: quantized K-cache breaks sparse-attention rotation
  (llama.cpp #25382); the indexer score buffer must not scale with context (#25468);
  Engram history corrupts cached-prefix reuse (#30944); Maya's peer-AR fails on RDNA3's
  L2 (fine on gfx1201); Strata's shared-expert side stream is faster on Linux, slower on
  Windows.

## Open questions and risks

- **Does radiance already use the APU for DeepSeek?** Its DeepSeek path targets the cards
  (TP/EP); the APU's role is not established. If radiance already does the 3-device split
  well, M1-M3 overlap with it. Worth a day of checking before building.
- **Memory:** whether the split leaves enough for experts + KV + dense + drafter at the
  chosen quant. Measured in M0/M1.
- **gfx1201 expert kernels are untuned in Maya** (its own docs say so). An opportunity and
  a risk.
- **Engine trust:** the retired engine's code and numbers are treated as unverified until
  the M0 oracle confirms them.
- **GPUs:** available arbitrarily (owner), so no service-window constraint. The production
  mode is stopped for a run and restored after.

## Decisions

- Quant: settled. EXL3 ~2.9-3 bpw for the routed experts (Mia-AiLab), Engram at native
  MXFP8. UD-Q4_K_XL (native MXFP4, lossless) is the fallback if EXL3 stalls; M0 confirms.
- Scope: includes vision (the DeepSeek-ViT tower), adapted from Hy4's vision path.
- GPUs: available arbitrarily; no service-window constraint on the milestones.
- Retired engine: keep the Hy4 engine's scheduler, prefix store, StepModel and 3-device
  orchestration; build the V4.1 model path and the SSD expert tier against the M0 oracle.
  The retired DSV4 engine and the mined engines are references, not a base; no inherited
  number is trusted until the oracle reproduces it.