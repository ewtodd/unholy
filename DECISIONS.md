# DECISIONS

Dated decisions with the evidence behind them. Newest last.

## 2026-10-11 — restart as `unholy`

The owner's requirements (DESIGN.md) rule out the three previous paths:

- `/scratch/dsv4-engine` (custom C++/HIP): 745 tok/s prefill at 32k but 3.2 tok/s decode,
  one sequence, a host-serialized scheduler (`block.hip` alone had 92 `hipDeviceSynchronize`).
- llama.cpp `ds4-hybrid` (sixvolts/llama-halo-hybrid, local branch): 927 tok/s at 32k,
  761 at 100k, 20.2 tok/s decode, but llama.cpp slots, not continuous batching or paged
  state; concurrent prefill is slower than serial (605/843 vs 949 aggregate).
- vllm.cpp: builds on ROCm, but its DS4 device forward is a `VT_CHECK(false)`; its placement
  is CPU/GPU only and it fit a 380-token KV budget.

So: a new tree, vLLM-shaped from the first commit (paged state, scheduler, plan-driven
executor), taking kernels and lessons from all of them plus gufo, Strata and exllamav3
(DESIGN.md "Donors").

## 2026-10-11 — model: DeepSeek-V4-Flash-Vision-Exp, not V4.1-Flash

`deepseek-ai/DeepSeek-V4.1-Flash` (2026-10-01) has `text_config`: 40 layers, hidden 5120,
384 routed experts x inter 2304, q_lora 1280, index_n_heads 32, compress_ratios 2/1 (a
different compression scheme). Routed parameters alone: 40 x 384 x 3 x 5120 x 2304 =
543.6B -> ~204 GB at 3 bpw, more than the 64 GB of VRAM plus ~115 GB of usable APU memory.
Published EXL3 quants of it target 2x RTX PRO 6000 (192 GB). Out of scope.

Target: V4-Flash-Vision-Exp (same 284B architecture as V4-Flash / 0731, plus the vision
tower), because it is already local (`/scratch/dsv4-ve`, native) and turboderp publishes EXL3
quants of exactly it (`turboderp/DeepSeek-V4-Flash-Vision-Exp-exl3`, branches 2.04-3.04 bpw).
The 3.04 bpw branch (118.4 GB, exllamav3 1.4.8, `mul1` codebook; `bits` 3.04, `head_bits` 5,
`vision_bits` 5, `mtp_bits` 3; attention projections stored at 5 bpw) is at
`/scratch/models/dsv4-ve-exl3-3.04bpw`.

## 2026-10-11 — the probe: what moves data on this machine, and what does not

`unholy-probe` (tools/probe) on the current layout, ROCm 10.1.0 TheRock SDK; full record in
`docs/probe/son-of-anton-2026-10-11.json`. Device order: 0, 1 = R9700 (gfx1201, 32 WGPs),
2 = Strix Halo iGPU (gfx1151, 20 WGPs, 124 GiB).

Links. Each card sits behind its own Gen4 x4 root port (00:02.5, 00:03.2); the R9700's
internal switch reports 32 GT/s x16 on the endpoint, and idle root ports show 2.5 GT/s
(ASPM), which is why the planner uses the minimum of every hop's *maximum* link, then
measures.

| path | measured | verified |
|---|---|---|
| host -> card / card -> host (pinned) | 7.16 / 6.96 GB/s | yes |
| both cards at once, h2d / d2h aggregate | 14.4 / 14.0 GB/s (separate root ports today) | yes |
| host -> APU / APU -> host | 46.1 / 68.3 GB/s | yes |
| card local read | 595 / 535 GB/s (card 0 / 1) | — |
| APU local read / APU read of pinned host | 237 / 234 GB/s | — |
| card read of pinned host (zero-copy) | 7.2 GB/s | — |
| card <- card, kernel pull (reader on the destination) | 7.1 GB/s | yes |
| card <- APU memory, kernel pull | 7.2 GB/s | yes |
| card -> APU memory, kernel push | 7.2 GB/s | yes |
| host-staged pipeline (d2h + h2d, 16 MiB slots, event-ordered) | 6.5-7.1 GB/s | yes |
| `hipMemcpyPeerAsync`, any pair | 5.6-7.1 GB/s | yes |

Broken — never used by the engine:

- **APU reading card memory** (kernel pull into the APU): every word wrong, at an
  impossible 23 GB/s. The iGPU's peer mapping of the R9700 BAR does not reach the card.
- **Kernel push into a card's coarse-grained memory** (from the other card or the APU):
  exactly ~30 MiB of the 256 MiB destination reads stale after the writer's stream
  completes. Incoming PCIe writes do not invalidate the destination's caches for a
  following kernel. Pull (the reader issues the loads) is correct.
- **APU writing a flag into card fine-grained memory**: never observed by the card.
- **`hipMemcpyPeer` (sync)** returns before the copy runs ("13-62 TB/s"); the data was
  correct here only because the check kernel queued behind it.

Transport rule that follows: the reader pulls, or the card pushes into APU/host memory; the
APU only ever touches its own memory and pinned host memory. Every card <-> APU exchange
uses APU-local or pinned host buffers as the rendezvous.

Signalling round trip (A signals B, B signals back), per mechanism:

| mechanism | card<->card | card<->APU |
|---|---|---|
| host `hipStreamSynchronize` each way | 64 us | 41-51 us |
| `hipStreamWaitEvent` cross-device, pre-enqueued | 22 us | 18 us |
| `hipStreamWaitValue32`/`WriteValue32` on coherent host flags | 14 us | 12 us |
| persistent kernels spinning on coherent host flags (device-timed) | 3.2 us | 2.3-2.6 us |
| persistent kernels on peer fine-grained flags | 2.4 us | fails (APU->card write) |

The decode critical path has 43 card<->APU hops per token: at 2.5 us that is ~0.1 ms/token,
at 12 us ~0.5 ms. The APU hop is not the decode bottleneck as long as the host stays off the
path (host sync would be ~2 ms/token). The two stream-level numbers include host enqueue cost
and are upper bounds.

## 2026-10-11 — EXL3 decoded exactly; first weight-space error numbers

`src/model/exl3.cpp` decodes EXL3 linears on the CPU (format notes in `exl3.hpp`): tail-biting
16-bit trellis windows over an MSB-first bitstream of little-endian uint32 words, the `mul1`
codebook (`x * 0x83DCD12D`, byte sum + 0x6400 as fp16, `fma(h, 1/147.7, -10.39)`), the
tensor-core tile permutation, and W = diag(suh) H128 W_inner H128 diag(svh). Checked against
exllamav3's own `get_inner_weight_tensor()` (built from source on son-of-anton against the vLLM
stack's ROCm torch, `tools/ref/build_exllamav3.sh`): **0 mismatches** over 21M weights
(experts.0.w1 / experts.17.w2 at K=3, attn.wq_a at K=5); dense weights within exllamav3's per-step
fp16 rounding (rel 4.1e-4).

Weight-space error of the turboderp 3.04 bpw checkpoint against the native weights
(`unholy-ckpt compare`):

| tensor | K | rel L2 | cosine |
|---|---|---|---|
| routed experts w1/w2/w3 (layers 0, 20, 42) vs MXFP4 | 3 | 0.144-0.159 | 0.9874-0.9897 |
| shared expert w1 vs fp8 | 5 | 0.038 | 0.9993 |
| attention wq_a / wq_b / wkv / wo_b vs fp8 | 5 | 0.038-0.041 | 0.9992-0.9993 |

The native MXFP4 experts are the trained weights (QAT), so ~15% expert weight error is pure loss.
Output KL decides, but this already argues for (a) native fp8 attention (lossless, and the fast
path on gfx1201) and (b) measuring MXFP4-hot / EXL3-cold mixes and a 4 bpw EXL3 tier.

## 2026-10-11 — the oracle: DeepSeek's own model.py, layer-streamed

`tools/ref/oracle/run.py` runs the checkpoint's own `inference/model.py` (MIT, shipped in
`/scratch/dsv4-ve/inference`) **unmodified** on one R9700 through the vLLM stack's ROCm torch,
one `Block` at a time (build, load weights, push every position through, free), teacher-forced:
the prompt as one prefill at `start_pos` 0, then the continuation one token at a time, which
exercises the decode-path state (window ring, compressor `kv_state`/`score_state`, indexer).
`tools/ref/oracle/kernel.py` replaces the tilelang kernels with torch code that keeps their
arithmetic: power-of-two scales by the same ceil(log2) bit rule, amax floors, fp32 per-block
(128 fp8 / 32 fp4) partial sums scaled then accumulated, 64-key online-softmax blocks with bf16
probabilities, the sink added last, the 20-iteration Sinkhorn.

Validation: on `ids_code32768.bin[:1024]` the oracle's next-token argmax is **2606** (logit
33.141) and the following argmaxes are `[223, 18, 11, 4054, ...]` — the same five tokens
dsv4-engine and gufo (antirez's quant) agreed on. A full 43-layer run (1024 prefill + 8 decode)
takes ~2.5 min and dumps every layer's HC residual and the full logits.

What reading the reference changed in the design (DESIGN.md updated):
- the checkpoint's `mtp.*` layers are a **DSpark** block drafter (block 5, target layers
  40-42, markov head rank 256, confidence head), not classic MTP;
- the reference is QAT'd at fp8 activations (128-blocks) for every fp8/fp4 linear, fp8-simulated
  KV (64-blocks, nope dims only) and fp4-simulated indexer q/k after a 128-point Hadamard — so
  storing KV as fp8 and indexer keys as fp4 loses nothing against the reference (~1.8 GB per
  512k slot instead of 3.6 GB);
- `wo_a` is dequantized to bf16 and run as a bf16 grouped einsum; compressor `wkv`/`wgate`, the
  router and the LM head run in fp32.

## 2026-10-11 — the reference path is correct (KL at the noise floor)

`src/model/dsv4.hip` + `src/kernels/ref_*.hip`: the whole forward in our own C++/HIP, following
model.py's rounding points, generalised to chunked prefill (window ring, compressor projection rings,
paged compressed rows, page tables). `unholy-ref-run` streams all 43 layers on one R9700 (1024-token
prefill + 8 teacher-forced decode steps, 63 s including loading) and compares logits with the oracle:

| comparison (1032 positions, code prompt) | mean KL | median KL | p99 | top-1 agree |
|---|---|---|---|---|
| oracle vs oracle with GEMM K-blocks summed in reverse (`ORACLE_PERTURB=1`) | 9.9e-3 | 1.1e-3 | 8.8e-2 | 96.2% |
| oracle vs unholy reference path | 9.6e-3 | 1.0e-3 | 9.9e-2 | 95.7% |

Every argmax after the prompt matches (2606, 223, 18, 11, 4054, 223, 18, 4658, 1313). The engine is
as close to the oracle as the oracle is to itself under an equally valid fp32 summation order: the
fp8-activation QAT design amplifies 1-ulp differences (see the per-layer bisection in STATUS.md), so
this ~1e-2 mean KL / ~96% top-1 is the floor for any re-implementation, and the reference for judging
the fast path and the quantization study is "within the noise floor", not "bit-identical".

Loading: mmap + hipMemcpy from pageable memory faulted the 168 GB checkpoint in a page at a time once
it no longer fit the page cache (20+ min per pass). `src/model/loader.hip`: O_DIRECT reads of
4 KiB-aligned ranges straight into pinned staging buffers, double-buffered against async H2D copies,
a layer's ~1500 tensors sorted by offset and coalesced into chunk-sized reads: 0.64 s per 3.6 GB layer
(~5.6 GB/s), ~30 s for the whole checkpoint.

## 2026-10-11 — first quant number: EXL3 3.04 experts

`src/kernels/ref_exl3.hip`: reference EXL3 linear (H(H(x*suh) W_inner)*svh in fp32, W_inner decoded
from the trellis in the GEMM loader); `load_layer(..., exl3=...)` takes the routed experts from the
EXL3 checkpoint, everything else native (fp8 attention/shared experts). The expert inputs keep the
fp8 fake quantization the experts were trained with (A8), so only the weights change.

`unholy-ref-run --exl3 /scratch/models/dsv4-ve-exl3-3.04bpw` vs the native-MXFP4 oracle, code prompt,
1032 positions:

| | mean KL | median KL | p99 | top-1 agree |
|---|---|---|---|---|
| noise floor (oracle vs reordered oracle) | 9.9e-3 | 1.1e-3 | 8.8e-2 | 96.2% |
| native experts (reference path) | 9.6e-3 | 1.0e-3 | 9.9e-2 | 95.7% |
| **EXL3 3.04 experts** | **2.7e-2** | 3.4e-3 | 3.1e-1 | 92.7% |

All 9 post-prompt argmaxes still match. 3-bit experts cost ~1.7e-2 nats over the floor on this
prompt. One prompt type only; the quant study needs a mixed eval set (prose, chat, math, code, long
context) and per-expert mixes (MXFP4 for the most-used / most-sensitive experts).

## 2026-10-11 — batched, paged forward; chunk- and batch-invariant

`src/model/forward_ref.{hpp,hip}` replaces the single-sequence forward: a batch is a list of chunks
(slot, s0, n, t0); HC mixing, norms, projections, wo_a/wo_b and the MoE run over all T tokens,
compressors / indexer / attention / window ring per chunk. Compressed rows (CSA 64, HCA 2, indexer 64
rows per 256-token page) live in per-layer pools addressed through one block table per slot (physical
page ids shared by all layers on a device, so pages are allocated once per position range). Window
rings and compressor rings are per-slot arrays. The MoE writes every (token, expert) pair to its own
output row and `moe_combine` sums each token's pairs in ascending expert order, so hot and cold
experts can later run on different devices without changing the reference accumulation order.

Checks: the oracle comparison is unchanged to every printed digit; prefill in 300-token chunks (not
aligned to the 4/128 compression blocks) gives bit-identical output to one 1024-token chunk;
`unholy-batch-test` runs three sequences (600/523/333 tokens) interleaved in mixed batches (chunks of
1/37/128/211 tokens, shuffled slots, shuffled physical pages) and every element matches the solo runs
on layers 0 (window), 2 (CSA) and 3 (HCA).

## 2026-10-11 — the model resident across both cards and the APU

`src/engine/plan.cpp` sizes everything from the checkpoint and the real allocation functions
(`dense_layer_bytes`, `expert_bytes`, `layer_cache_bytes`, `scratch_bytes`, `hipMemGetInfo`): layers
split to balance dense + cache bytes (0-21 / 22-42), each card's remaining VRAM filled greedily with
that card's most-routed experts (usage from `data/expert_profile_dsv4engine_code32k.txt`, dsv4-engine's
32k-token code calibration), every other expert on the APU. With EXL3 3.04 experts, 1 slot x 2k:
card 0 2907 hot experts (27.5 GB), card 1 2861 (27.1 GB), APU 49.6 GB cold, **95% of routing predicted
on the cards**.

`src/engine/resident.hip`: per-card weights/caches/scratch, the APU's experts behind
`RemoteExperts` (inputs and outputs in pinned host memory: the APU reads and writes it zero-copy, the
cards DMA), residual handoff card 0 -> card 1 through pinned memory, head on card 1. Weights come from
per-device arenas (256 MiB slabs): one hipMalloc per tensor rounded each 3 MiB trellis up to 4 MiB and
ran the cards out of memory. The uploader's events are recreated when the caller switches devices.

`unholy-resident-test` (load 37.7 s; code prompt, 1024 prefill + 8 teacher-forced decode steps):
**all 133,416,960 logits bit-identical to the single-card streaming run**, KL vs the oracle 2.667e-2
(the EXL3 number). Reference-kernel speed, the baseline the fast path replaces: prefill 1024 tokens
27.5 s (37 tok/s), decode ~1.0 s/token.

## 2026-10-11 — grouped EXL3 MoE kernels (fast path, first piece)

The reference profile (rocprofv3, resident run): 41.3 of 50.8 GPU-seconds (81%) in the reference
EXL3 GEMM (per-element trellis decode, 35664 launches), sparse_attn 3.7 s, W8A8 GEMMs 2.8 s.

`src/kernels/exl3_moe.hip`, one launch per projection for every resident expert of a layer:
`exl3_xform_in` (A8 fake quant + suh + 128-point Hadamard -> fp16, per (row, 128-segment)),
`exl3_grouped_gemm` (tile list of <= 64 rows of one expert x 128 columns; the K-slab's trellis words
into LDS, decoded to fp16 [n][k], fp16 WMMA with fp32 accumulators, gfx12 and gfx11 fragment
layouts; epilogue: output Hadamard over the 128 columns in LDS * svh -> bf16), `exl3_swiglu_xform`
(clamped SwiGLU * routing weight, bf16 round, A8 fake quant, w2's suh + Hadamard -> fp16). Pointer
tables per layer and device ([w1, w3, w2] x [trellis, suh, svh] x E, null where the expert lives
elsewhere) are built at load; the same kernels run on the APU (gfx1151) for the cold experts.
Not adopted: exllamav3's own fused MoE (its RDNA kernels are excellent but bound to its Python tier
orchestration); its decode math and the tensor-core permutation are what these follow.

Results: one layer (3, HCA) vs the oracle is identical to the reference EXL3 path to 3-4 digits
(prefill rel 3.592e-2 both; the difference is the fp16 rounding of the transformed input); resident
model, code prompt: KL 2.52e-2 (reference EXL3 path 2.67e-2), prefill 1024 tokens 27.5 -> 8.0 s,
decode 1.0 -> 0.47 s/token, load 38 -> 22 s.

## 2026-10-11 — WMMA dense GEMMs

`src/kernels/gemm_wmma.hip`: fp8 x fp8 WMMA (gfx12) for every W8A8 linear, with the reference's
structure kept exactly (each 128-wide K block accumulates in a raw WMMA accumulator, folded into the
output with sa[m][kb] * sw[n/128][kb] at the block end); bf16 WMMA (gfx11 + gfx12) for the fp32
linears whose inputs are bf16-valued (compressor projections, router, head: products exact, only
summation order differs), the indexer weights and the grouped wo_a (fp8 x 128x128 scale dequantized
to bf16 in LDS, exact). Dispatch in forward_ref (`UNHOLY_REF_DENSE=1` keeps the references).
Layer 2 vs oracle unchanged (prefill rel 4.56e-3 vs 4.48e-3); resident EXL3 model: KL 2.64e-2,
prefill 1024 tokens 8.0 -> 6.67 s, decode 0.47 -> 0.24 s/token.

## 2026-10-11 — WMMA sparse attention

`src/kernels/attn_wmma.hip` (gfx12): one 256-thread block per query computes all 64 heads (MQA: one
KV row set for all heads, loaded once). Wave (hg, dh) holds heads 16hg.. and dims 256dh.. : Q slice as
bf16 WMMA A fragments in registers, output slice in 16 accumulators; keys 16 at a time staged in LDS
key-major (Q K^T) and dim-major (P V); partner waves sum partial scores through LDS; per-head online
softmax with bf16 P, sink in the denominator. Softmax blocks are 16 keys instead of the reference's
64 (bf16 rounding of P against a different running max: noise-level). Layers 2/3 vs oracle:
4.62e-3 / 7.79e-3 (reference attention 4.56e-3 / 7.67e-3). Resident EXL3 model: KL 2.59e-2, prefill
1024 tokens 6.67 -> 3.06 s (~335 tok/s), decode 0.23 s/token.

## 2026-10-11 — head on WMMA, contiguous remote pairs, token-tiled HC mixing

- LM head: bf16 WMMA with fp32 output on the bf16 normed state (the reference's fp32 linear, exact
  products).
- Pair rows are laid out local experts first, then remote (APU) experts, so the rows shipped to the
  APU and back are one contiguous block each way (was one copy per remote expert: ~71k tiny
  copyBuffer launches per run). The combine follows pidx, so the summation order is unchanged.
- `hc_pre_tiled` (src/kernels/hc_fast.hip): 16 tokens per block share each LDS-staged chunk of the
  [24, 16384] fp32 mixing matrix (the reference kernel re-read 1.5 MB per token).
Resident EXL3 model: KL 2.44e-2, prefill 1024 tokens 3.06 -> 2.68 s, decode 0.24 s/token.

## 2026-10-11 — device-side MoE dispatch, APU behind stream flags

`src/kernels/moe_dispatch.hip`: count -> plan (pair offsets with resident experts first, remote0, the
<=64-row tile lists of both groups) -> scatter (each token's picks sorted by expert, atomic row
placement within an expert's block; row-independent experts and the pidx-ordered combine make the
placement irrelevant to the result) -> gather. The grouped EXL3 GEMM takes its tile count from
device memory (grid sized for the maximum). Remote rows, weights, experts, plan and tiles go to
pinned memory on the card's stream; `ApuExperts::enqueue` raises a sequence-numbered request flag
(hipStreamWriteValue32), the APU stream waits on it, runs the remote tiles, raises done; `join`
makes the card stream wait for done. The compressor's row positions are computed on the device. The
EXL3 fast path now has no host synchronization in a layer.

Single EXL3 layer on one card, 1024 prefill: 162 -> 75 ms; resident model: KL 2.438e-2 (same),
prefill 1024 tokens 2.68 -> 2.44 s, decode 0.24 -> 0.20 s/token (~4.4 ms per layer per token).

## 2026-10-11 — small-M (decode) kernels

The decode trace of one layer (T = 1, 49 launches, 4.4 ms) showed prefill-shaped kernels: the tiled
HC pre-mix ran one block over K = 16384 (575 us x2), the router one thread with a serial top-6
(543 us), the EXL3 GEMM 64-row tiles holding one row (333 us per projection), the WMMA GEMMs
4-block grids for small N. Added (`src/kernels/gemv.hip`, `hc_fast.hip`, `ref_moe.hip`,
`exl3_moe.hip`), selected by shape:
- skinny GEMMs for M <= 8: W8A8 (each 16-wide chunk's exact sum scaled by its 128-block scale
  product), bf16 -> bf16 / fp32, grouped fp8-weight wo_a; wave per column, lanes over K;
- HC pre-mix for T <= 32: 32-way split-K partial sums, then Sinkhorn + mix per token;
- router: a block per token, parallel scores, K argmax rounds (ties -> lower id, as the reference);
- EXL3 GEMV for batches of <= 8 tokens: block per (tile, 16-column block), K over 8 waves, each lane
  decoding its 8 trellis steps of a tile in registers (rows {r0, r0+1, r0+8, r0+9} x columns
  {c0, c0+8}), then the output Hadamard * svh per row.
Decode error vs the oracle unchanged (layer 3: 3.612e-2); per-layer decode 4.4 -> ~1.7 ms;
resident model decode 0.20 s -> 79 ms/token (12.7 tok/s raw), KL 2.438e-2.
Follow-up from the full decode-step trace (87 ms, 3702 launches): the EXL3 GEMV/out grids were sized
for the worst-case tile count (257) and launched ~50k empty blocks per call (now bounded by the
pair-row count), the HC finish ran Sinkhorn out of scratch memory (runtime-indexed arrays; now
compile-time hc = 4, registers), and the LM head used the 64-row WMMA tile at M = 1 (now the GEMV;
1.06 GB of bf16 head per token is its floor). Decode 79 -> 58 ms/token (~17 tok/s raw), KL unchanged.

## 2026-10-11 — serving text layer: tokenizer, chat format, output parser

Own implementations rather than embedding Python or the Rust `tokenizers` crate: the server is one
C++ binary.
- JSON (`src/text/json.cpp`): ordered, numbers kept as their source text, `dump_py()` = Python's
  `json.dumps(ensure_ascii=False)` (", "/": " separators, ints as ints, floats as `repr`). The chat
  format embeds tool schemas and arguments through `json.dumps`, so this has to be exact.
- Tokenizer (`src/text/tokenizer.cpp`): HF's pipeline for this tokenizer.json — added tokens cut out
  first (special + non-normalized in one leftmost-longest pass, normalized ones in a second), the three
  Isolated Split regexes each applied to the pieces of the previous one, byte-level alphabet, BPE by
  merge rank with HF's queue order. PCRE2 (UTF+UCP, JIT) stands in for Oniguruma; the one semantic
  difference found is `\s`: PCRE2's includes U+180E, Oniguruma's is the White_Space property, so
  `\s`/`\S` are rewritten to the explicit set at load. Against HF on 91k strings (adversarial
  whitespace/digits/CJK/emoji/special-token fragments + real source files): identical except 2 strings
  containing code points newly assigned in Unicode 17 (PCRE2 10.48 has newer tables than HF's
  Oniguruma; not worth emulating). Decode (incl. a streaming detokenizer holding back incomplete UTF-8)
  identical on 6k sequences. 5.3M tok/s vs HF's 0.76M on the same 3 MB text (a 512k prompt in ~0.1 s).
- Chat format (`src/text/chat.cpp`): a port of the checkpoint's `encoding_dsv4.py` text path, plus
  vLLM's two deliberate changes: a system message that is last or followed by an assistant turn opens
  a generation turn, and object-valued tool-call arguments render as parameters. Request semantics as
  vLLM's DSV4 tokenizer wrapper: tools become a leading system message, thinking defaults on,
  `reasoning_effort` defaults to high when thinking (none -> chat mode; low/minimal/medium -> low).
  Golden files 4/4, 20k randomized conversations byte-identical to the reference (cases with the two
  deliberate differences filtered), 400 OpenAI requests identical to vLLM's `apply_chat_template` in
  text and token ids.
- Output parser: vLLM's DSV4 state machine (reasoning until `</think>`, content, DSML tool blocks
  anywhere, arguments via `_dsml_arg_converter` + wrapper unwrapping), streaming with held-back
  partial terminals; the "\n\n" before a tool block is dropped from content as the reference does.
  Identical to `parse_message_from_completion_text` on 24k reference-rendered completions fed in
  chunks of 1..13 bytes and whole.

## 2026-10-11 — engine loop, scheduler, OpenAI server: first served tokens

- `StepModel` (`src/engine/step.hpp`) is the scheduler's whole view of a model (one batched step over
  chunks + block tables), so the scheduler is tested on the CPU: `unholy-sched-test` runs a fake model
  that stores tokens in its own paged pool through the block tables it is given and derives one-hot
  logits from the whole sequence read back through them; greedy outputs must equal a standalone
  simulation under random arrivals, aborts, tiny page pools (constant preemption), small step budgets
  (chunking) and slot/page reuse. 5 configurations x 3 seeds x 400 requests: all identical, no leaks.
- Scheduling (vLLM V1-like): every running sequence with one token left to feed decodes; prefills
  fill the remaining token budget in admission order, one chunk per sequence per step; pages are
  allocated as positions advance; when the pool cannot cover a step, the most recently admitted
  sequence is preempted (cache dropped, recomputed later from prompt + output). Admission wants pages
  for the first chunk plus one page of headroom per running sequence.
- Sampling on the host from the step's fp32 logits (penalties, temperature, top-k/top-p/min-p, per
  request seeded RNG, raw logprobs). Logits come back through a pinned buffer sized for the logit rows
  a step can request (not max_tokens rows: 0.53 GB at 1024).
- HTTP: cpp-httplib (header-only, via pkg-config so its CMake config does not pull in OpenSSL), one
  thread per in-flight request; deliveries go engine thread -> per-request channel -> HTTP thread,
  which runs detokenizer -> stop strings -> DSV4 parser. A disconnected client or a matched stop
  string aborts the request in the engine.
- First served run (4 slots x 32k, 1024-token steps, EXL3 3.04 bpw experts, load 21 s): correct
  answers with reasoning, parallel tool calls in one streamed response with finish_reason
  tool_calls. Decode: 16.4 tok/s for one stream; 4 streams 29.7 tok/s aggregate (7.8 each) — the step
  is launch/latency-bound (a batch-1 token reads ~2.5 GB of weights, ~4 ms at the cards' bandwidth,
  but takes 58 ms), and per-chunk attention/compressor work plus more distinct experts (and more APU
  round trips) grow with the batch. Next: profile the batch-4 decode step.

## 2026-10-11 — long context, part 1: fp4 indexer keys, int8-WMMA scores, bounded score scratch

Baseline before (bf16 keys, fp32 scalar scores over a [T, max_seq/4] fp32 buffer): the indexer cost
grew linearly with depth (0.58 -> 1.6 s per 4096-token chunk from 4k to 8k), the score scratch was
N x keys x 4 bytes (2 GB at 512k).
- Keys are stored as the reference already quantizes them: Hadamard, then e2m1 codes + one e8m0
  scale per 32 (68 B/key instead of 256). `store_rows_fp4` round-trips to exactly fake_quant_fp4's
  bf16 values (0 differences on 20M values). The reference indexer reads the same pool.
- Fast scores: queries -> int8 codes (2 x e2m1) + scales; int8 WMMA per 32-value block (exact integer
  dot), scaled by the two exact power-of-two scales; then the reference's bf16(dot), ReLU, bf16(x w_h)
  and in-order fp32 head sum. Scores are bf16 [T, keys]; top-k is a 16-bit radix select. Against the
  reference kernels (`unholy-indexer-test`, up to 131k keys, shuffled block tables): scores and top-512
  indices identical. Queries go through a 256 MB score buffer in sub-batches.
- Measured (1 slot, 4096-token chunks): 16k 679 tok/s, 64k 585 tok/s, 128k 521 tok/s average; the
  last 128k chunk 9.3 s (442 tok/s). Decode at 128k depth 65 ms/token. Profile of that chunk: indexer
  2.1 s (~22 TOPS: the per-element scaling/epilogue dominates), EXL3 GEMM 2.0 s on the cards and 3.2 s
  on the APU (now on the critical path: 1.5 s of card waits), remote-row copies 0.95 s, sparse
  attention 0.73 s (HCA: one block per query re-reads every compressed row).

## 2026-10-11 — routing profile from our own traffic; EXL3 grouped GEMM v2

- The placement profile inherited from dsv4-engine (`data/expert_profile_dsv4engine_code32k.txt`)
  matches this model's routing only in the early layers: per-layer correlation with our own histogram
  of the same code prompt is 0.88-1.0 for layers 0-12 and 0.13-0.49 from layer 16 on. With it, a
  4096-token prefill chunk sent 11-50% of a layer's pairs to the APU (planner prediction: 7%) — the
  copies and the APU's GEMMs were on the critical path. Our histogram's top-128 experts per layer hold
  86% of the routing mass vs 75% for the old profile's top-128.
- The device MoE count now also accumulates a running per-layer histogram (one more atomic per pair,
  no extra launch); `unholy serve` exposes it at GET /unholy/routing_profile (profile format) with
  POST /unholy/routing_profile/reset, and `tools/ref/routing_workload.py` drives a mixed workload
  (code, math, English/Chinese/other-language writing, tool calls, long documents, thinking on/off)
  through a server to produce the profile the planner should use.
- EXL3 grouped GEMM v2 (prefill): 128-row tiles (an expert's weights are decoded once per step for
  up to 128 rows instead of once per 64), each wave decodes exactly the 16-column trellis slice it
  multiplies into wave-private LDS (no block barrier for B), a lane decodes its 8 consecutive trellis
  steps from three words with funnel shifts and the mul1 byte sum is one `v_dot4_u32_u8`, next-slab
  loads are in flight during the current slab. Same k-step order and epilogue as v1: outputs
  bit-identical on gfx1201 and gfx1151 (`unholy-exl3-gemm-test`); 3.1-4x faster (~300 G weights/s,
  44 TFLOPS on a shared card). The decode-path GEMV uses the same lane decode (agrees with the GEMM to
  rel L2 1e-4; it sums in a different order).

## 2026-10-11 — two steps in flight (card pipelining)

`StepModel` is asynchronous (submit -> ticket, wait in order, up to max_inflight). The resident model
keeps two steps in flight: card 0 runs step k + 1 while card 1 finishes step k. Each in-flight step
has its own pinned staging (ids/positions/logit rows, block tables, the card 0 -> 1 residual, logits)
and three events (residual written, residual consumed, logits ready); block tables are uploaded on the
card streams with the next step instead of synchronously; each card has its own channel to the APU
experts (stream, flags, pinned staging, scratch; weights shared), so both cards can have expert work
on the APU at once. Stream order keeps every step after the ones submitted before it, so consecutive
prefill chunks of one sequence overlap safely. The engine plans only sequences that are not waiting
for logits, advances positions at submission, preempts only sequences with nothing in flight, and
defers aborts of in-flight sequences to their step's completion (fake-model scheduler test at depth 1
and 2: all outputs identical, no leaks). UNHOLY_INFLIGHT=1 restores one step at a time.

Measured (16k context, 4096-token chunks, mixed-traffic profile, EXL3 GEMM v2): prefill 1087 tok/s
one step at a time, 1680 tok/s with two in flight (679 tok/s earlier today with v1 and the old
profile); single-stream decode 53.4 ms/token (18.7 tok/s).

Full-model KL vs the oracle moves with placement (old profile 2.445e-2, mixed profile 2.833e-2) but
per-layer errors are the same on a card and on the APU (layer 5: 3.255e-2 vs 3.262e-2, layer 16
3.727e-2 vs 3.701e-2, layer 30 1.842e-2 both) and the grouped GEMM agrees across gfx1201/gfx1151 to
bf16 rounding: the spread is accumulation-order noise amplified through 43 layers of fp8 activation
quantization. Single-prompt KL numbers need averaging (several prompts/perturbations) before they
can rank quantizations.

`unholy plan` prints the placement for a geometry without loading. With the mixed profile and bf16
KV: native MXFP4 experts at 4 x 512k fit (APU 109 GB of 129.5 GB free; 52.8% of routing on the cards;
1 x 512k: 59.7%); EXL3 3.04 bpw at 4 x 512k: 63.9%. fp8 KV storage would free ~6 GB more on the cards.

## 2026-10-11 — native MXFP4 experts on grouped kernels; depth curves to 512k

Native experts get the EXL3 path's device dispatch, 128-row tiles and APU channels with their own
kernels (`src/kernels/mx_moe.hip`): activations fake-quantized to fp8 per 128 into bf16 (exact), each
wave dequantizes the weight slice it multiplies into LDS through a 256-entry byte -> bf16-pair table
with the power-of-two scale added to the exponents (per half: a negative offset borrows), bf16 WMMA with
fp32 accumulation. The GEMV takes the unscaled values and scales each 32-block's partial sum (exact for
powers of two). Weights are repacked at load into a tile-major layout (one contiguous 512-byte read per
wave and 64-input slab; lossless; the reference GEMM reads it too and gives identical bits). Against
the reference A8W4 GEMM: rel L2 ~1e-6, i.e. ulp-level, on gfx1201 and gfx1151. Card: GEMM 38 TFLOPS,
GEMV 383 GB/s; APU: GEMV 212 GB/s (near its bandwidth). Native load (167.8 GB, with repack) 41.7 s.

`unholy-curve` (one sequence, 4096-token chunks, two in flight, decode probes; logs in docs/bench/):

| depth | prefill EXL3 | prefill native | decode EXL3 | decode native |
|---|---|---|---|---|
| 4k | | | 52.5 ms | 50.3 ms |
| 16k | 2001 tok/s | 1693 tok/s | | |
| 32k | 1763 | 1574 | 55.9 ms | 53.6 ms |
| 128k | 1299 | ~1150 | 62.0 ms | 59.8 ms |
| 256k | 1090 | 1037 | 71.4 ms | 68.0 ms |
| 512k | 850 | 819 | 84.9 ms | 82.5 ms |
| average 0-512k | 1044 | 971 | | |

Native (lossless, 59.7% of routing on the cards at 1 x 512k) decodes slightly faster than EXL3 3.04
bpw (71.9%) — MXFP4 dequantization is far cheaper than trellis decoding — and prefills 3-15% slower
(more APU work). Both hold the >= 500 tok/s prefill target at 512k depth.

## 2026-10-12 — GPU memory fault serving native experts: investigation

Symptom: with native MXFP4 experts the server faults (HSA_STATUS_ERROR_MEMORY_FAULT, amdgpu "[gfxhub]
page fault ... PERMISSION_FAULTS 0x3, client TCP") after 2-25 sequential chat requests; every later
request then fails. 9 of 9 runs. With EXL3 experts: 0 faults (3 runs of 48 requests).
Always physical card c7 (logical card 1), always the first kernel of card 1's part of a new prefill
(hc_pre_tiled), always an address that is a card-1 weight with bit 44 cleared — attributed exactly:
inside layer 25's hc_attn_fn at +0xb000, the tensor that kernel reads first (UNHOLY_DEBUG_TENSORS).
Ruled out, each by a run:
- our host pointers (UNHOLY_CHECK_PTRS: unchanged), out-of-bounds indexing (the access is in-bounds
  on a live allocation), kernel scratch (removed from all kernels: hc_pre_tiled's runtime-indexed
  Sinkhorn arrays, compress_rows' 2 x 128 locals, a staging array in the bf16 WMMA GEMM — numerics
  unchanged, KL 2.445e-2), pipelining (UNHOLY_INFLIGHT=1 faults), kernarg placement
  (HIP_FORCE_DEV_KERNARG=0 faults), VRAM headroom (3 GB margin faults; `--card-margin-gb`, default
  now 3), memory pressure / reclaim (vmstat reclaim and swap counters and PSI unchanged during a
  faulting run; EXL3 under 46 GB of stress-ng pressure: clean), idle power states (card kept busy by
  a second process: faults), async copies (all per-step staging now by kernels pulling from /
  pushing to pinned memory, the per-layer APU metadata by one kernel: faults), VRAM cells (pattern
  test, 6 passes x 33.6 GB on both cards: 0 bit errors), PCIe (no AER errors).
- Any kernel or copy serialization (AMD_SERIALIZE_KERNEL / AMD_SERIALIZE_COPY) hides it.
- Swapping the cards' roles (HIP_VISIBLE_DEVICES=1,0,2: c3 runs layers 22-42 + head, c7 layers 0-21):
  0 faults in 48 requests (concurrency sweep on that order running for confirmation).
Working hypothesis: a timing-dependent hardware/firmware-level problem on c7's path in the card-1
role (one bit of a kernel-argument pointer, bit 44, arrives cleared). Kept from the investigation:
no kernel uses scratch, staging by kernels, `stage_remote`, `--card-margin-gb`, the debug dumps.

## 2026-10-12 — the fault: a register bit flip on c7 under the 230 W power cap

Follow-up to the entry above. Two more facts settled it:
- One hardware queue per card (GPU_MAX_HW_QUEUES=1, as the vLLM service runs) still faulted (21
  requests in). The kernel log also shows vLLM itself faulting on these cards before unholy existed
  (c7 on 2026-09-28, c3 on 2026-10-04) — but those were ordinary out-of-bounds reads (runs of
  consecutive pages; c3's other faults were null pointers from an early engine build), not this.
- A canary in hc_pre_tiled (UNHOLY_CANARY, kept): the kernel gets the weight pointer twice, once more as
  an integer at the end of the argument list, and checks every load address against one recomputed
  from the copy. At kernel entry the two always agreed. The faulting address is fn + 0xb000: 44 of the
  64 K-chunks had been read with the same base before it. In the ISA (gfx1201) the base lives in a VGPR
  pair that the loop only increments by 0x400 (v_add_co_u32 / v_add_co_ci_u32, carry via s0); nothing
  in the code can clear bit 12 of the high dword. A register changed under the kernel, on c7 only
  (13/13 faulting runs; never on c3, including when c3 ran the identical role).

c7 also runtime-suspends/resumes (BACO, "PSP is resuming") about once a minute when idle — 340 times
the day before — which c3 never does, and the unclean host reset at 05:08 on 2026-10-12 followed a
burst of those cycles every ~6 s.

Resolution: the LACT power cap (230 W on both cards; stock 300 W) was removed in /etc/nixos. At 300 W:
96/96 requests with the plain kernel and 48/48 with the canary, no fault and no canary event (at 230 W
every run faulted within 2-25 requests). Working explanation: power-limit throttling transients push
the weaker chip (c7) past its timing margin. If it recurs, the canary names the wave's HW_ID1 (SE / SA
/ WGP / SIMD) so the unit can be masked with HSA_CU_MASK.

## 2026-10-12 — prefix caching, vLLM-style KV settings, 1M context

KV settings follow vLLM: `--kv-tokens` is one pool of 256-token pages shared by all requests,
`--max-model-len` caps a request, `--max-num-seqs` caps concurrency (a slot is ~17 MB of fixed state:
the attention window and compressor rings). ~5.8 KB per token of pool (bf16 compressed rows + fp4
indexer keys), split across the cards; every GB displaces ~80 hot experts.

Prefix caching (engine.cpp): pages are named by a hash chained over the tokens to their end; a finished
request's pages stay cached until evicted (LRU, a sequence's tail before its head). DSV4's unpaged
per-slot state means a prefix is reusable only where that state was saved: snapshots (window rows +
ratio-4 compressor and indexer rings, ~7 MB, pinned host memory, `--prefix-snapshots`) at the prompt's
last page boundary, every 4k/16k/64k of prefill, and every page decoding completes (each superseding the
previous). The ratio-128 rings are skipped: at a page boundary (a multiple of 128) no later block reads
them. Restores and saves are StepInput ops run in stream order on each card around the step's layers.
Verified: the scheduler test's fake model checks restored state against the slot's pages; on DSV4 a
16.8k-token prompt repeated, with a different question, and as the next chat turn reused 16,640 tokens
each, with logprobs identical to uncached runs.

1M context: the rope tables (512 B per position per card) were not in the plan — 0.5 GB per card at 1M,
which overflowed the 1.5 GB default margin; now planned, and the planner's default margin is serve's
3 GB. Two 1M requests (a 2M-token pool) fit native: 6 GB of cache per card, 50% of routing on the cards.

## 2026-10-12 — DSpark speculative decoding

The checkpoint's mtp.* is DeepSeek's DSpark block drafter (model.py DSparkBlock): 3 stages, each a full
Block (HC, attention, 256-expert MoE) with compress ratio 0. Its attention keys are a 128-position
window of "main-KV" — each stage's wkv/kv_norm/rope/fp8-sim of main_x = main_norm(main_proj(the
target's HC means after layers 40-42, concatenated)) — in slot order, plus the whole draft block
(bidirectional). A draft block is [the last sampled token, 4 noise tokens] at the next 5 positions; the
last stage adds hc_head, norm, the target's LM head, a rank-256 Markov bias of the previous token and
an argmax chain (temperature 0), and a confidence head.

Implementation:
- Weights: dense parts on card 1 (0.74 GB), routed experts on the APU (10.3 GB, own channel).
- Every target step records the HC means of the target layers for each chunk's last <= 128 rows and
  writes the stages' main-KV of them (so prefill fills the windows, verify steps extend them).
- Verify chunks: a decoding sequence feeds its token plus k drafts with logits for every row. Before
  the chunk, every per-slot ring the positions overwrite (attention windows, ratio-4 and ratio-128
  compressor rings, indexer rings, the stages' windows) is backed up on both cards; after the drafts
  are judged, the rejected positions are restored (paged rows need nothing: they are rewritten before
  any later query can read them). Snapshots for prefix caching include the stages' windows and are kept
  only when the whole chunk was accepted.
- Acceptance: speculative sampling with a deterministic proposal — accept draft d with probability
  p(d) under the request's own sampling (penalties, temperature, top-k/p, min-p), else draw from p
  without d — so outputs are distributed exactly as without speculation (greedy: accept iff argmax).
- Drafts run on a card-1 stream of their own (scratch, APU channel) after the verify step completes,
  alongside the other in-flight step.

Verified: tools/ref/oracle/dspark.py (the reference stages on the oracle's hidden states) vs
unholy-dspark-test on the same inputs — identical drafts at 7/7 positions, confidences within 0.03,
logits rel L2 1-4%; the scheduler test with a fake drafter (25% wrong tokens) gives outputs identical
to non-speculative greedy in every configuration (with prefix caching, preemption, aborts); on DSV4
greedy outputs with and without speculation are identical. 4 drafts, single stream, short context:
code 19.9 -> 35.1 tok/s, prose 18.9 -> 23.0 (52% of drafts accepted, 3.1 tokens per verify step).

## 2026-10-12 — vision

The checkpoint is DeepSeek-V4-Flash-Vision-Exp: a 32-layer ViT (1024 wide, 16 heads, 2-D rope,
bidirectional), an Aligner (3 x 3 unfold, linear, GELU, linear) and image tokens (vocab + type) laid out
by build_image_block in an "N-layout" that puts each 2 x 2 patch square into one 4-token compression
block. Image tokens embed as the aligner rows (or learned start / pad / newline / end rows), route with
gate.bias_vl (by score on the hash layers too), and see their whole image span both ways in the
sliding-window attention (512 window entries); compressed attention stays causal.

- Preprocessing on the CPU, bit-exact with the reference: libjpeg-turbo with PIL's decoder settings,
  libpng (16-bit grey clipped to 255 as PIL's convert does), libwebp, Pillow's bicubic resampler ported
  (fixed point, two passes), load_image's sizing / pad / normalisation. 60 synthetic + 2 example images:
  identical bf16 patches and blocks; 12 multi-image prompts expand to identical ids; 4134 random
  conversations with image blocks encode identically (text_test / chat_compare.py, vision_compare.py).
- The ViT runs on the APU (1.2 GB with scratch): bf16 WMMA GEMMs with the reference's rounding points,
  a flash-style attention. Against the reference block rows: rel L2 2.2e-2 mean — the same as the
  reference's own CPU vs GPU difference (2.24e-2, worst rows 0.2-0.3; the ViT is that sensitive).
  Encode: 870 ms on the APU, 409 ms on an R9700, for a 42 x 61 patch grid.
- End to end (oracle run.py --vl-request, teacher-forced on our output): identical 329- and 119-token
  prompts; our greedy tokens are the reference's argmax at 3/3 and 40/41 positions, median |logprob
  difference| 0.010; the one difference (the first word) also flips between two reference runs whose
  only difference is where the ViT ran.
- The engine keeps an image block whole in one chunk, keys page hashes on the image's hash (identical
  type ids otherwise), never resumes a cached prefix inside a block (its tokens see the whole block), and
  refuses blocks that cannot fit a step.

Memory: three 512k requests + DSpark + the vision tower did not fit (a pinned allocation failed at load).
The card margin goes 3 -> 2 GB (the faults it was raised for were the power cap) and son-of-anton keeps
64 prefix snapshots: loads with ~2 GB more experts on the cards (53.3% of routing vs 51.6%); GSM8K at
concurrency 4 (warm cache): 44.5 tok/s aggregate, 97.9%.

## 2026-10-12 — PLX switch; compact card <-> APU expert transport

Topology since today: both R9700s behind a PEX88048 switch card (2 x16 downstream ports, Gen4) in the M.2
slot at root port 00:02.5, i.e. one Gen4 x4 uplink to the Strix Halo shared by both cards. `unholy-probe`:

| path | before | behind the switch |
|---|---|---|
| card <- card, kernel pull (verified) | 7.1 GB/s (root complex) | 26.3 / 26.7 GB/s |
| host -> card / card -> host, one card | 7.16 / 6.96 GB/s | 4.6-5.2 / 5.5-5.8 GB/s |
| both cards at once, h2d / d2h aggregate | 14.4 / 14.0 GB/s | 6.1 / 5.2 GB/s |
| card <- APU memory pull / card -> APU push | 7.2 / 7.2 GB/s | 5.8-6.0 / 5.5-5.6 GB/s |

Kernel parameters (hosts/son-of-anton): `pci=disable_acs_redir=pci:1000:c012` — with ACS redirect on (the
kernel requests it whenever an IOMMU driver is loaded, `iommu=pt` included) card -> card reads are sent
to the root complex, which does not route them back down the port they came from: the reading queue
wedges (killing it forced a GPU reset that took the box down). Bring-up also hit "device lost from bus"
dropouts and data-fabric sync-flood resets under load (`x86/amd: Previous system reset reason`); they
were a physical short on the new boards, not software. 25 min of sweep + 512k curve + a 3-minute
card <-> card soak at 26 GB/s afterwards: nothing lost.

Cost, old transport (`unholy-curve` 1 x 512k, docs/bench/curve-native-1x512k-plx-old-transport-*.txt):
average prefill 971 -> 851 tok/s. A rocprofv3 trace of a 64k prefill showed why: per card, 28% of the
time in `copy_remote_rows` (bf16 pair rows to the APU and back over the shared uplink), 28% waiting for
the APU, ~30% computing; the APU computing 58% of the time.

Transport changes (native MXFP4 experts; `moe_device_dispatch`, `ApuExperts`):
- Inputs: one fp8 row per token with remote pairs (e4m3 codes + an e8m0 exponent per 128 —
  `quant_remote_tokens`) instead of one bf16 row per remote pair: the exact values `mx_xform_in` computes
  on the APU, which rebuilds them (`mx_xform_in_q`). ~5x fewer bytes out; bit-identical (code1024
  oracle: 133,416,960 / 133,416,960 logits). The first version launched a block per 128-value segment
  with a system-scope fence each (131k fences per layer) and was slower than the copy it replaced
  (11.0 vs 8.7 s per card); grid-stride with one fence per block fixed it.
- Outputs: the APU sums each token's remote pairs (fp32, ascending expert order, `remote_combine`) and
  returns one bf16 row per token (~2.6x fewer bytes back); the card adds it after its local pairs
  (`moe_combine_partial`). This rounds the remote share to bf16 once and makes the sum order depend on
  placement (the reference model accumulates every expert's output in bf16). code1024: KL vs the oracle
  1.027e-2 -> 1.000e-2, top-1 96.32% -> 95.64% (7 near-ties of ~1032); GSM8K, 200 questions,
  concurrency 8: strict 0.615 vs 0.645 (CI +-0.067), flexible 0.980 vs 0.980.
- Switches: `UNHOLY_REMOTE_COMBINE=0` (pair rows back, bit-exact), `UNHOLY_REMOTE_Q=0` (the old
  transport); `unholy-resident-test --out` saves logits for a later `--ref`.

| 128k curve, same plan (60.5% on cards) | avg prefill | decode at 4k |
|---|---|---|
| old transport | 1018 tok/s | 57.1 ms |
| fp8 inputs (bit-identical) | 1114 tok/s | 57.2 ms |
| fp8 inputs + combined outputs | 1254 tok/s | 56.4 ms |

512k curve (docs/bench/curve-native-1x512k-plx-2026-10-12.txt): average 1062 tok/s (971 before the
switch), 896 tok/s at 491k. GSM8K production sweep (3 x 512k, DSpark 5, vision): concurrency 1/2/4/8
22.2 / 36.5 / 45.5 / 56.3 tok/s aggregate (before the switch 20.1 / 34.2 / 39.9-44.5 / 50.8).

Open: raw single-sequence decode is ~5.7 ms/token slower behind the switch with the same code (58422ca:
51.6 -> 57.3 ms at 4k), ~130 us per layer. The card links stay at Gen4 throughout decode (not PCIe DPM);
the suspect is per-round-trip latency of the per-layer card <-> APU handoffs (flags, polls, copies)
through the switch. With DSpark (several tokens per round trip) the sweep shows no decode loss.

## 2026-10-12 — prefill order: shortest remaining first

In production a 164k-token prompt (1291 tok/s, TTFT 127 s) held up a continuation that arrived 1.6 s
later with 18,176 of its 18,678 tokens cached: ~500 tokens of prefill, TTFT 115 s. Prefill chunks were
packed in arrival order, so the long prompt took the whole 4096-token budget every step. vLLM's V1
scheduler does the same by default (running requests in admission order, each taking min(remaining,
budget); checked at vllm 189bbfb), and the old vLLM service here set nothing else; its only remedy is
`--long-prefill-token-threshold` (off by default; `-adaptive` floors it at budget / requests).

Now decodes still go first, then prefill chunks shortest-remaining-first (`--prefill-order shortest`, the
default); the earliest-submitted prefill keeps a quarter of each step so a stream of short prompts cannot
stall it. `--prefill-order fcfs` is the old behaviour, and `--long-prefill-token-threshold[-adaptive]`
are vLLM's knobs with vLLM's semantics. A prefill chunk that gets less than its whole remainder ends on a
page boundary (snapshots are only taken there). unholy-sched-test runs the whole matrix in all three
modes and races a 2000-token prompt against a 20-token one a step later (64-token steps): shortest
31 / 1 (finish steps, long / short), fcfs 31 / 31, fcfs + threshold 16 32 / 2.

## 2026-10-14 — decode profile; the shared expert overlaps the APU

rocprofv3 kernel traces (`unholy-bench`, 4k context, native experts, mixed profile; the profiler adds
8-15%) of where a decode step goes. Batch 1, 60 ms profiled (52.6 unprofiled): each card ~30 ms, of
which ~22 ms kernels: dense GEMVs 20 ms per token (wq_b / wo_a / wo_b, 32 MB each, at 370-400 GB/s of
the 595 measured), single-workgroup kernels 15.4 ms (sparse_attn 87 us avg, 145 us on CSA layers;
moe_plan 58 us x 43; hc_post 28 us x 86; hc_finish 16 us x 86; rmsnorm 7 us x 181; moe_combine_partial
23 us x 43; topk 38 us x 21), ~1350 launches per card per token with a median 4.6 us gap between
kernels (~13 ms per token). Host enqueue is ~2 ms per card (UNHOLY_STEP_TIMING), so the step is
GPU-side latency, not launch submission. Batch 1/2/4/8 steps: 52.6 / 68.7 / 101.7 / 168.4 ms; at batch
8 the per-chunk attention alone is 344 single-workgroup launches (28.8 ms) and top-k 168 (6 ms). The
APU's MXFP4 GEMV at decode runs 16-32 workgroups (~100-135 GB/s). Single-stream DSpark (serve, greedy):
a cycle is ~100 ms profiled: verify 87 (43 + 44 on the cards), draft 10.5 (3 of it waiting for the
APU), host ~2. Prefill at 48-64k: the cards are busy 48-57% and wait for the APU 6.3 / 7.1 s of a 16.8 s
window; the APU is 57% busy (its MXFP4 GEMM ~11 TFLOPS).

`unholy-resident-test --batch N` now checks batching bit-exactly: N sequences decoded alone, then
together, then two as 4-token verify chunks. Baseline: identical in both; with 4 x 4-token chunks
(16 rows, past kGemvMaxRows) the GEMM kernels sum in another order than the GEMVs and nothing matches,
so verify steps of several streams are not bit-identical to single-stream ones (pre-existing).

First change: the shared expert was computed after the card stream joined the APU's experts; it is
now queued between the APU request and the join (moe_device_dispatch / moe_device_join), so it runs
while the APU works. Same kernels on the same inputs: logits bit-identical (code1024, both
geometries, batch checks). Decode 52.6 / 68.7 / 101.7 / 168.4 -> 49.3 / 65.2 / 96.4 / 157.8 ms at
batch 1 / 2 / 4 / 8; 4k prefill 1187 -> 1240 tok/s (one chunk), 1827 -> 1891 (8 sequences).

## 2026-10-14 — single-workgroup decode kernels spread out

At decode a token's elementwise kernels ran one workgroup per row: `hc_post` 28 us, `hc_finish` 16 us
(a 20-iteration Sinkhorn on one thread, then the mix), `moe_combine_partial` 23 us, `rmsnorm` 7 us, and
`moe_plan` 58 us (thread 0 walking 256 experts twice). Now:
- `rmsnorm_slices`, `hc_post_slices` (`src/kernels/elem_fast.hip`), `moe_combine_partial` and the mix of
  `hc_finish`: (row, slice of dim) workgroups, ~64 per launch at small T; the per-element arithmetic is
  unchanged (rmsnorm's sum of squares is repeated per slice with the same partition; out of place only).
- `hc_finish`'s Sinkhorn on 16 lanes of wave 0, one comb entry each, row / column sums through shuffles in
  index order: the same operations per value as the serial loop.
- `moe_plan`: block-wide scans (pair rows and tiles of the resident and the remote group) instead of the
  serial walk: same offsets and tile order.
`UNHOLY_REF_ELEM=1` keeps the reference rmsnorm / hc_post. Logits bit-identical (both geometries, batch
checks). Decode 49.3 / 65.2 / 96.4 / 157.8 -> 42.6 / 58.1 / 89.6 / 151.0 ms at batch 1 / 2 / 4 / 8.

## 2026-10-14 — one attention launch per layer for all chunks

A step's chunks ran attention (one workgroup per query) and the indexer's top-k (one workgroup per row)
chunk by chunk: at batch 8, 344 serialized single-workgroup attention launches (28.8 ms of the step) and
168 top-k launches (6 ms). Now each layer runs the indexer for every chunk first (score rows of several
chunks share the score buffer; `topk_bf16_batch` takes up to 32 row groups with their own n and k, chunk
c's top-k at idx + t0 * idx_topk), then one `sparse_attn_wmma_batch` launch over all chunks (a table of
up to 32 chunks in the kernel arguments; each block finds its chunk and runs exactly the single-call
code), then the window rings. Chunks of one step are of different slots, so no chunk reads another's
ring update (a step with two chunks of one slot keeps the old order; `UNHOLY_ATTN_PER_CHUNK=1` forces it).
Logits bit-identical (both geometries, batch checks), indexer kernel test unchanged. Decode at batch
1 / 2 / 4 / 8: 42.6 / 58.1 / 89.6 / 151.0 -> 42.5 / 53.6 / 76.0 / 119.5 ms.

## 2026-10-14 — the W8A8 GEMV was ALU-bound on the fp8 decode

`unholy-gemv-test` (new) times the decode GEMVs on the model's shapes with the weights streamed from DRAM
(enough copies to defeat the 64 MB last-level cache; one 32 MB matrix repeated runs from cache at
>1.3 TB/s) and checks that outputs do not depend on the columns per wave. The bf16 GEMVs ran at 500-630
GB/s, the W8A8 one at ~380 GB/s with one row and ~85 GB/s with eight: every weight and (per row) every
activation went through the bit-level e4m3 decode (~7 ALU ops each). `dev::e4m3x4_to_f32` uses gfx12's
`v_cvt_pk_f32_fp8` instead (exact: all 254 finite codes give the bit decode's values, checked by the
test; gfx1151 keeps the bit decode). wq_b / wo_b / wo_a (32 MB each) now stream at 540-556 GB/s with one
row and 370-420 GB/s with eight (wo_b at M = 8: 399 -> 79 us). More columns per wave (sharing the
activation decode) only cost occupancy once the decode was cheap: one column per wave stays the default.
Logits bit-identical. Decode at batch 1 / 2 / 4 / 8: 42.5 / 53.6 / 76.0 / 119.5 -> 37.8 / 45.3 / 59.0 /
89.0 ms.

## 2026-10-14 — verify steps of several streams: GEMVs up to 16 rows, MoE GEMVs up to 64 tokens

Production decodes with DSpark verify chunks of up to 6 rows per stream, so two or more streams are past
8 rows, where every projection switched to the WMMA GEMMs (64 / 128-row tiles). `unholy-bench --verify 6`
at batch 1 / 2 / 4 / 8: 66 / 172 / 243 / 417 ms per step. At 12 rows the MoE ran `mx_grouped_gemm` on
~45 experts of 1-2 rows each (cards 52 ms, APU 91 ms per step, 705 us per call on the APU), and the dense
WMMA tiles are latency-bound at small M (few workgroups: wq_a / wkv / the router 76-87 us whatever M;
unholy-gemv-test now times both).
- MoE: steps of up to `mx_gemv_max_tokens()` tokens (64, `UNHOLY_MX_GEMV_TOKENS`) plan their experts in
  8-row tiles (`moe_plan` tile_rows) and run `mx_grouped_gemv` on the cards and the APU (bandwidth-bound:
  ~570 GB/s on a card, ~190 on the APU at 12 rows). A row's GEMV result does not depend on its tile.
- Dense: the GEMVs take up to 16 rows (`kGemvMaxRows`; templated on a row capacity of 8 / 16 / 32 so small
  M keeps its registers). At 12-16 rows they beat the WMMA tiles on every dense shape but wq_b and the
  head (net ~240-430 us per layer); past ~24 rows the tiles win.
Rows of steps up to 8 tokens are unchanged (logits bit-identical, both geometries). Rows of 9-16-row steps
now get exactly the single-stream GEMV values instead of the GEMM ones: `--batch 4`'s 4 x 4-token verify
chunks (16 rows), which matched nothing before, are bit-identical to the solo runs. Verify-6 steps at batch
2: 171.7 -> 115.3 ms; batch 4 / 8 (24 / 48 rows): 243 / 417 -> 182 / 317 ms (MoE only).

## 2026-10-14 — two decode micro-batches

With every decoding sequence in every step, a pure-decode workload had one step in flight: the next step
found all of them waiting for logits, so card 0 idled while card 1 finished and the reverse. Now
(`--decode-split`, default on) a step takes half of the decoders, counting the ones in the step already
in flight (ceil((in flight + eligible) / 2)); the rest are not waiting for logits, so the next step takes
them. Two halves then alternate, each submitted when the other's predecessor completes. The count matters:
"half when nothing is in flight" alone left a 1 + 7 split when one request started before the others
(the server trace showed T = 4 steps once balanced). unholy-sched-test: all ok.

Server, production flags, N concurrent greedy requests of 256 tokens (ignore_eos), aggregate tok/s at
N = 1 / 2 / 4 / 8 (this build, before -> after the split):
- no speculation: 27.2 / 49.0 / 64.5 / 80.8 -> 27.2 / 48.9 / 69.6 / 90.0
- DSpark 5 drafts: 42.1 / 51.5 / 62.2 / 75.2 -> 41.6 / 50.6 / 66.8 / 84.7
Under 8 streams the cards now run kernels ~40% of the time and wait for the APU ~41%; the APU is 65% busy
and its expert GEMVs share its ~200 GB/s between the two cards' channels (385 us per call vs ~200 alone,
unholy-mx-test --dev 2): multi-stream decode is bound by the cold experts' bytes on the APU.

## 2026-10-14 — attention: a bank conflict in the V transpose; DSpark stages on the WMMA kernel

`unholy-attn-test` (new): the WMMA attention against the reference kernel on decode-sized calls over a
paged pool (window, CSA top-512, HCA all rows, at 4k / 128k / 512k), time per call. A query's keys go
through the workgroup 16 at a time, ~3 us per block whatever the pointer loads (prefetching the next
block's rows during the current one, kept, changed nothing measurable): the staging wrote V transposed
(`sVt[dim][key]`, 2-byte stores) from lanes holding one key and dims 32 apart, so the 16 lanes of a
half-wave hit one LDS bank on each of their 32 stores. Lanes now hold the 16 keys of one dim range (same
LDS contents): CSA 134 -> 81 us, window 40 -> 26, HCA at 128k 205 -> 117, at 512k 812 -> 434 us per call.
Packing two keys per 4-byte store through a lane shuffle was slower (95 us CSA). Four workgroups per query
(one per 16-head group, each reading every key) was no faster: the block loop is latency-bound, not
compute-bound.

DSpark stages used the reference attention (one block per head per query: 350 us per stage); the WMMA
kernel now has the stage key order (ring slots in order, then the draft block): unholy-dspark-test 7/7
drafts identical to the reference, logits rel L2 1-4% as before.

Logits bit-identical (both geometries, batch checks). Decode at batch 1 / 8: 38.1 / 89.2 -> 36.4 / 87.3 ms;
4k prefill 1303 -> 1371 tok/s (one sequence), 1948 -> 2046 (eight).

## 2026-10-14 — top-k for a few long rows on several workgroups

At decode the indexer's top-512 ran one workgroup per row: four serial passes over the row with 256
threads, then the threshold ties collected by one wave walking the row in order. `unholy-indexer-test`
(now timing it, as the model calls it): 224 us at 32k keys (128k context), 727 at 131k (512k), 1538 at
262k (1M) per row: at 512k, ~15 ms of each token across the 21 CSA layers. `topk_bf16_batch` now takes
scratch and, for up to 64 rows of which the longest has >= 8192 keys, runs five launches of (row,
2048-key slice) workgroups: per-slice high-byte histograms; their sum -> the threshold's high byte and
per-slice low-byte histograms of that bin; the threshold and per-slice counts above / at it; the
candidates, ties ranked by index through the slices' prefix; a sort per row. Same selection, ties and
order as the one-workgroup kernel (indexer test: 0 differing indices at 8k-262k keys, T = 1 / 2 / 3 / 6 /
37). 32k / 131k / 262k keys: 224 / 727 / 1538 -> 57 / 72 / 94 us. The scratch is the score buffer past the
pending rows (a buffer of its own moved experts in the plan: with the APU's bf16 combine, and even
without it, a different placement changes the logits).

## 2026-10-15 — fewer launches per layer; long-context decode at 20 tok/s

A token ran ~63 kernels per layer on a card, ~4.5 us apart. Removed, bit-identically:
- `gemv_w8a8_parts` / `gemv_bf16_f32out_parts`: up to three GEMVs on one input in one launch (each wave
  finds its part, then the single GEMV's code): wq_a + wkv, wq_b + the indexer's wq_b (both on the
  quantized qr), the shared expert's w1 + w3, each compressor's wkv + wgate. `UNHOLY_NO_GEMV_PARTS=1`
  launches them separately: same bench, 37.5 / 60.7 / 92.5 -> 36.7 / 59.2 / 91.0 ms at batch 1 / 4 / 8.
- the bf16 -> fp32 copies of the compressor and router inputs, which only the reference GEMMs read;
- the per-layer memset of the MoE counts: moe_plan leaves them zero for the next layer.

`unholy-curve` to 512k with tonight's kernels (the attention staging, the long-row top-k): decode 36.6 /
38.8 / 40.8 / 44.6 / 48.9 ms per token at 4k / 32k / 128k / 256k / 512k (before tonight 56.7 / 58.4 /
64.2 / - / 87.6): 20.4 tok/s at 512k without speculation. Prefill average 0-512k 1245 tok/s (1062).
- `rmsnorm_quant_slices`: the attention, q-LoRA and FFN norms quantize their output for the next W8A8
  GEMV in the same launch (the 128-block amax is exact in any order; codes and scales as act_quant_fp8);
  `kv_chain` (kv_norm in place, rope, fp8 fake quant) and `head_rms_rope` (q's per-head RMS and rope) do
  their reference kernels' arithmetic in one launch each. 6 launches fewer per layer, bit-identical: decode
  36.7 / 59.2 / 91.0 -> 35.7 / 58.3 / 89.9 ms at batch 1 / 4 / 8.
- `index_q_chain`: the indexer query's rope, Hadamard and fp4 codes in one launch (CSA layers), the three
  kernels' arithmetic: bit-identical, 35.7 -> 35.6 ms at batch 1. The launches left at decode are mostly
  the MoE dispatch chain and the HC split-K pair, where a fused kernel would serialize work that now runs
  across workgroups.

## 2026-10-15 — tried: two-batch overlap within a prefill step (not adopted)

Splitting a >= 512-row step into two halves and interleaving them per layer (one half's attention on the
card while the other's remote experts run on the APU; MoE half split into begin / end with its own HC
buffers) was bit-identical to the whole-batch step, but slower: 16k prefill 1885 -> 1744 tok/s, the
1024-token prefill 1.37 -> 1.54 s. Each half carries half of every expert's rows, so every expert's weights
are dequantized twice per layer (on the cards and on the APU, whose grouped GEMM pays per tile, not per
row): the APU's work grows more than the overlap hides. At long context the cards seldom wait for the APU
(attention and the indexer dominate). Reverted; `unholy-resident-test --card-margin-bytes` (to keep the
expert placement when a change adds scratch) stays.

## 2026-10-15 — scratch the native path never touches

Each card's activation scratch (3.21 GB in production, planner-counted) held buffers the native-MXFP4 fast
path never reads: three leftovers no code used (`kYF`, `kG`, `kY2F`: 160 MB at 4096 tokens), the EXL3 path's
second transformed input and GEMV partials (`xh3`, `yp`: 603 MB; `yp` was not even in the planner's count),
and the reference expert path's scratch (~200 MB). They are now allocated only when their path can run:
`make_scratch(..., exl3)` / `ApuExperts(..., exl3)` for the EXL3 buffers, `ref_experts_needed()`
(UNHOLY_REF_EXL3 / UNHOLY_REF_MX, or a host-side expert histogram, which `unholy-bench --hist` now sets
before planning) for the reference one. Production plan: scratch 3.21 / 3.34 -> 2.64 / 2.77 GB, hot
experts 1481 / 1393 -> 1524 / 1436, predicted routing on the cards 53.3% -> 54.1%; the ~400 MB of `yp` per
card the planner never counted is now free margin too. At the old placement (`--card-margin-bytes` raised
by the planner's difference) logits are bit-identical.
- The routed experts' w1 and w3 (MXFP4 GEMV and GEMM, cards and APU) run in one launch (grid z picks the
  projection): bit-identical (unholy-mx-test on both architectures, resident checks); decode 35.6 / 89.9 ->
  34.9 / 88.4 ms at batch 1 / 8.
- `moe_dispatch_small`: for steps of <= 32 tokens, moe_count + moe_plan + moe_scatter + remote_tokens +
  stage_remote in one single-block launch (counts, offsets and fill counters in LDS; the same outputs):
  bit-identical, decode 34.9 / 88.4 -> 34.2 / 87.7 ms at batch 1 / 8; unholy-sched-test all ok.
- Native experts with the fp8 remote transport no longer gather their inputs into pair rows: `mx_xform_in`
  reads the tokens through the pair -> token map (`x_rows`), and `kPairIn` (201 MB at 4096 tokens) exists
  only for the EXL3 experts, the bf16 remote transport (UNHOLY_REMOTE_Q=0) and the reference path. The
  indexer's score sub-batch buffer is 64 MB instead of 256 (48 decode rows at 1M context plus their top-k
  scratch fit; prefill takes more, smaller sub-batches). Bit-identical at the old placement; decode 34.2 ->
  33.9 ms at batch 1. Production plan now: scratch 2.24 / 2.36 GB, hot experts 1554 / 1467, routing on the
  cards 54.8% (53.3% before these three changes).

## 2026-10-15 — where the night's work leaves it

`unholy-curve` 1 x 512k (docs/bench/curve-native-1x512k-plx-2026-10-15.txt): decode 34.4 / 36.7 / 38.7 /
42.0 / 47.5 ms per token at 4k / 32k / 128k / 256k / 512k (29.1 -> 21.1 tok/s; the 2026-10-12 curve: 56.7 ...
87.6 ms), prefill 2283 / 1796 / 1472 / 1013 tok/s at 32k / 128k / 256k / 491k, 1246 average (1062).

GSM8K production sweep (serve with the production flags, check-source gsm8k-chat, 48 items, seed 1234,
temperature 1): 29.9 / 55.4 / 68.6 / 82.5 tok/s aggregate at concurrency 1 / 2 / 4 / 8 (2026-10-12: 22.2 /
36.5 / 45.5 / 56.3), median single-stream decode 48.5 tok/s with DSpark (31.0). Flexible match 46 / 46 / 46 /
47 of 48 (2026-10-12: 47 / 47 / 48 / 48): item 2 is wrong in all four runs here, right in the old ones; with
12 seeds both builds get it right 11 times (the same per-request seed lands on another sample when the
logits move by noise). 200 items at concurrency 8: flexible 0.970, strict 0.655 (2026-10-12: 0.980 /
0.645).

Kernels whose arithmetic did not change were checked bit for bit at every step (unholy-resident-test
against the original build at the same expert placement, its batch / verify-chunk checks, combine off);
the numerics that did change are rows of 9-16-row steps (GEMV instead of GEMM: now equal to single-stream
rows), the expert placement (more hot experts) and the DSpark stages' attention (WMMA kernel; same drafts
as the reference).
- The MXFP4 grouped GEMM takes two 16-column tiles per wave on gfx1201 (`mx_gemm_cols`, UNHOLY_MX_GEMM_CW):
  every A fragment read from LDS feeds two WMMAs, each output's k order unchanged. unholy-mx-test, 64
  experts: card 28.4 / 50.9 / 65.1 -> 30.8 / 52.7 / 71.5 TFLOPS at 32 / 96 / 256 rows per expert; on the APU
  (gfx1151) no gain (13.0 / 19.5 / 23.9 vs 13.0 / 19.2 / 23.1), so it keeps one. Its GEMM costs ~31 us per
  expert and projection (the weights' read is ~21 us at its ~210 GB/s) plus ~0.6 us per row. Prefill stays
  bound by the APU. Bit-identical.

End-to-end check of the server (vision on, DSpark off, greedy, logprobs with top 3): the two image
requests of /scratch/vl-test through the original build and through this one with `--card-margin-gb`
raised by exactly the scratch freed (973,602,240 bytes per card, so the plan holds the same 1481 / 1450 hot
experts): every token, logprob and top logprob bit-identical (2 / 2 and 40 / 40). At the production plan
the outputs move as any placement change moves them (the original build with --card-margin-gb 1.1 shows
the same kind of spread). The EXL3 experts' path: bit-identical to the original at its placement too
(unholy-resident-test --exl3 with the margin lowered by the 8,257,536 bytes the planner now counts more).
The several-workgroup top-k end to end: `unholy-bench --out` (decode logits) at 40k context, 2 sequences,
3-token verify steps (rows of 10k keys: the split path), with and without it (`UNHOLY_TOPK_SPLIT=0`): all
18.6 MB of logits bit-identical.

## 2026-10-15 — defaults keep the 2026-10-12 outputs; the rest is opt-in

Three of the night's changes moved outputs (at the noise level), so they are now opt-in and the defaults
give that build's outputs for the same batches:
- the planner plans with that build's scratch count (`scratch_bytes_legacy`), so the expert placement is
  the same (production: 1481 / 1393 hot experts, 53.3% routing on the cards); `--reclaim-scratch 1` (serve,
  plan) uses the ~0.9 GB per card the native path never touches for hot experts (54.8%);
- the dense GEMVs take up to 8 rows (`UNHOLY_GEMV_ROWS=16` opts into 16) and the MoE GEMVs up to 8 tokens
  (`UNHOLY_MX_GEMV_TOKENS=64`): steps of 9-16 rows keep the GEMM values;
- the DSpark stages keep the reference attention (`UNHOLY_DSPARK_WMMA_ATTN=1` for the WMMA kernel), so the
  drafts, and with them which random draws seeded sampling makes, are the same.
Checked without any margin adjustment: unholy-resident-test bit-identical to the original build (both
geometries, batch checks, combine off); `unholy plan` with the production flags prints the same plan; and
end to end, the production server (DSpark 5, vision, seeded sampling at temperature 1) answers the 48 GSM8K
questions of the single-stream sweep with identical text and token counts on both builds (48 / 48;
flexible 47 / 48 on both), at 29.4 vs 22.1 tok/s aggregate (decode median 46.5 vs 30.8 tok/s).

## 2026-10-15 — attention split across workgroups, bit-exactly

A query's attention ran in one workgroup because its online softmax is a chain over 16-key blocks; splitting
the keys with an LSE merge changes the roundings. But only the softmax state and P V are a chain: the scores
are not. `sparse_attn_wmma_split` / `_batch_split`: phase 1, workgroups over (query, 8 key blocks) compute
every head's score of every entry exactly as the fused kernel (its two half-dim WMMA chains, their sum, the
scale, -inf when masked) into scratch; phase 2, four workgroups per query, one per quarter of the output
dims, each walk the 16-key blocks with the fused kernel's softmax code on those scores (identical state in
all four) and do P V for their quarter (a quarter of V staged per block). unholy-attn-test: 32768 / 32768
outputs (1, 6 and 48 queries, window / CSA / HCA, 4k-512k) identical to the fused kernel; one query: CSA
81.6 -> 69.2 us, HCA at 128k 117 -> 91, at 512k 435 -> 310 us; 48 queries: slower (the fused grid is wide
enough). Used for launches of <= 16 queries with >= 256 entries (`UNHOLY_ATTN_SPLIT=0`: off), scores in the
indexer's score buffer (read by the top-k before). Resident checks bit-identical; 40k-context decode logits
(bench --out) with and without it identical. Decode 33.9 -> 33.6 ms at batch 1 and 4k.

Measured with the defaults (outputs as 2026-10-12): `unholy-curve` 1 x 512k on the same plan as that day's
curve (1706 / 1696 hot experts; docs/bench/curve-native-1x512k-plx-2026-10-15.txt): decode 34.2 / 36.6 / 38.1
/ 41.2 / 44.8 ms at 4k / 32k / 128k / 256k / 512k (56.7 ... 87.6 before), prefill 2259 / 1784 / 1462 / 1003 tok/s
at 32k / 128k / 256k / 491k, 1240 average (1062). GSM8K production sweep: 29.4 / 54.0 / 56.0 / 61.4 tok/s at
concurrency 1 / 2 / 4 / 8 (22.2 / 36.5 / 45.5 / 56.3); flexible 47 / 46 / 47 / 47 of 48. With the opt-ins
(reclaimed scratch, 16-row GEMVs, 64-token MoE GEMVs, WMMA drafter attention) 29.9 / 55.4 / 68.6 / 82.5.

## 2026-10-15 — outputs under concurrency: a deterministic check; the decode split goes opt-in

A row's values depend on the size of the step it is in (the dense projections take the GEMVs up to 8 rows
and the WMMA GEMMs above, the routed experts likewise at 8 tokens, the HC mix its small path up to 32), and
which requests share a step depends on when they arrive and when steps complete. Under concurrency the
2026-10-12 build's tokens are therefore not a function of the requests: its HTTP sweep at concurrency 2
(evals/plx2) and the same 48 GSM8K requests through the batch runner below on the same build agree on 9 of
48 answers (at concurrency 1, 48 of 48), and in the runner its tokens at concurrency 2 / 4 / 8 equal its
concurrency-1 tokens for 16 / 6 / 4 of the 48 requests (seeded sampling at temperature 1 turns any logit
change into another draw). No build can match that build token for token under a load test; what can be
checked is that it forms the same steps and computes each of them alike.

`unholy-engine-batch` (new, tools/engine_batch): chat requests through the serving engine with no HTTP and
no engine thread -- the Engine constructed with start = false and driven by iterate() once every request is
submitted, `--concurrency N` capping the running requests as a client holding N open does -- so the steps
(which requests share one, prompt chunking, prefix hits) follow from the requests and the flags alone. The
file builds unchanged against the 2026-10-12 tree (/scratch/unholy-orig: /scratch/unholy's source plus it).
Its concurrency-1 answers are that build's HTTP sweep's, text for text (48 / 48), and two runs of the
original at concurrency 8 are identical (48 / 48).

The 48 GSM8K requests of the sweep (gsm8k-chat, seed 1234, temperature 1) at the production flags (DSpark
5, vision, 8 slots, 4096-token steps), every token compared with the 2026-10-12 build:

| this build | c1 | c2 | c4 | c8 |
|---|---|---|---|---|
| decode split off (now the default) | 48 / 48 | 48 / 48 | 48 / 48 | 48 / 48 |
| decode split on | -- | 17 / 48 | 6 / 48 | 6 / 48 |

(At c1 there is one decoder, nothing to split.) So with the defaults the engine forms the original's steps
and computes them bit for bit, mixed prefill + verify steps of 12-48 rows included. The decode micro-batches
put different decoders in each step by design (half of the 12-48 verify rows: GEMVs where the original ran
GEMMs), so with them the tokens under concurrency are not the original's: `--decode-split` (serve,
unholy-engine-batch) is now off by default, an opt-in like the others. The runner's times are not the
sweep's beyond concurrency 1 (with every request queued up front, a newcomer's prefill always joins the
decoders' step instead of the second in-flight slot): 22.0 / 27.6 / 33.6 / 40.2 tok/s at concurrency 1 / 2 /
4 / 8 for the original (its c2 run shared the CPUs with a build), 29.0 / 33.6 / 37.4 / 42.7 for this build
without the split, 37.9 / 39.4 / 43.9 at 2 / 4 / 8 with it.

## 2026-10-15 — skinny WMMA GEMMs for steps of 9-64 rows, bit-identical

With the decode split off, the steps of several streams carry 12-48 verify rows, which take the WMMA GEMMs,
and their 64 x 128 tiles left those GEMMs few workgroups: wq_a's 1024 columns made 8 blocks (84 us for its
4 MB, 50 GB/s). Skinny kernels with every output's arithmetic unchanged, for M <= 64:
- `gemm_w8a8_wmma`: a block per 16 columns. Each 128-wide K block's raw WMMA chain starts from zero (its
  scale product folds in at the block's end), so the 8 waves run different K blocks at once, park the raw
  accumulators in LDS, and the block folds them in K order with the same `acc += raw * (asc * wsc)`;
  the next round's weights are in flight during the fold.
- the bf16 GEMMs (router gate, compressor, indexer weights, grouped wo_a): a wave per (16 columns, 16-row
  fragment), the chain over all of K as before, fragments straight from global memory, the fragments of a
  column tile neighbours in a block (the weights come from DRAM once). Not for the vocabulary head (N >
  16384: the tiles are as fast) nor fp8 weights above 32 rows (slower).
- `mx_grouped_gemm` (routed experts, on the cards and the APU), steps of <= 64 tokens: waves that each work
  alone on 16 outputs -- A fragments from global memory, the slab dequantized into the wave's own LDS -- instead
  of the block staging 128 rows of A per 64-input slab between two barriers; two slabs' codes in flight.
  A tile of more rows than the launch planned for takes more passes (correct for any tile).
UNHOLY_GEMM_SKINNY=0 / UNHOLY_MX_SKINNY=0 take the tiles.

unholy-gemv-test (tiles vs skinny, every decode shape, M = 9-64): identical everywhere; at M = 12 / 48: wq_a
84 -> 15 / 112 -> 22 us, wkv 77 -> 12 / 104 -> 19, wq_b 117 -> 67 / 141 -> 82, wo_b 179 -> 62 / 255 -> 88,
sw1 88 -> 22 / 118 -> 33, sw2 50 -> 22 / 64 -> 35, comp_wkv 96 -> 34 / 91 -> 35, gate 87 -> 27 / 86 -> 27,
idx_wproj 71 -> 26 / 75 -> 33, wo_a 268 -> 167 at 12 (tiles from 40 rows). unholy-mx-test, 64 experts of
1-3 rows plus one of 37: identical; card 304 -> 411 GB/s of weights, APU 135 -> 163 (the GEMV, a different
arithmetic, reaches 221 there: the 16-row WMMA on 1-3-row tiles bounds the APU). Tried: dequantizing without
the LDS tables (same bits) was slower on both (378 / 144 GB/s); a second slab in flight changed nothing.

End to end: unholy-resident-test bit-identical (both geometries, the batch-of-4 and 2 x 4-token verify
checks, combine off); unholy-engine-batch against the 2026-10-12 build: 48 / 48 identical at concurrency 1 /
2 / 4 / 8; its throughput 29.1 / 35.2 / 41.5 / 47.2 tok/s (29.0 / 33.6 / 37.4 / 42.7 without the skinny
kernels; the original 22.0 / 27.6 / 33.6 / 40.2). GSM8K sweep (HTTP, production flags, the defaults: the
2026-10-12 outputs for the same steps): 29.4 / 50.2 / 59.9 / 69.1 tok/s at concurrency 1 / 2 / 4 / 8 (2026-10-12:
22.2 / 36.5 / 45.5 / 56.3; this morning's defaults, with the decode split: 29.4 / 54.0 / 56.0 / 61.4), flexible
47 / 48 / 47 / 47 of 48; the concurrency-1 answers are the original's HTTP ones, text and token counts (48 / 48).
With the opt-ins (`--decode-split 1 --reclaim-scratch 1`, UNHOLY_GEMV_ROWS=16, UNHOLY_MX_GEMV_TOKENS=64,
UNHOLY_DSPARK_WMMA_ATTN=1): 29.9 / 55.3 / 68.2 / 83.5 (flexible 46 of 48 at each level).

## 2026-10-15 — the APU's expert GEMM keeps the weights in registers

Under several streams and in prefill the APU is the critical path (unholy-engine-batch at concurrency 4 under
rocprofv3: the APU busy ~42 of 51 s, both cards waiting on it about half the time; its 128-row-tile expert
GEMM alone 20 s, at 15-24 TFLOPS of its ~59). Ablations on unholy-mx-test (48 rows per expert, 2.99 ms):
without the WMMAs 2.29 ms, without the dequantization 2.34, without the A loads 2.66, without the barriers
2.65 -- no single cost, and more weight slabs in flight (2, 4, 8) changed nothing: the slab's dequantization,
staging and WMMAs run back to back between two barriers, and with 38 KB of LDS (A 128 x 64 and B per wave)
one block per CU leaves nothing to overlap them with. Double-buffering A (one barrier per slab, 57 KB) and
sharing A fragments between the half-waves (permlanex16, half the LDS reads) were both slower.

`mx_gemm_rb_kernel` (gfx11): B never goes through LDS. Each lane dequantizes half of its column's 64-input
slab with the same LUT code (lane: column lane % 16, input half lane / 16, reading those 16 code bytes
directly) and takes the other half from the lane 16 away (permlanex16), which is exactly the 16-input B
fragment of every k step that the gfx11 WMMA reads from both half-waves. A stays staged (shared by the 8
waves); 20 KB of LDS, three blocks per CU. Same A, same B values, same WMMA chain per output: unholy-mx-test
compares it with the LDS kernel bit for bit (prefill tiles, 16-256 rows per expert, and decode tiles):
identical, 8.5 / 15.7 / 19.2 / 24.2 -> 10.6 / 16.9 / 21.9 / 27.3 TFLOPS at 16 / 48 / 96 / 256 rows per expert,
and on decode tiles (1-3 rows) 182 GB/s of weights against the skinny kernel's 162, so on gfx11 it takes every
step's tiles (UNHOLY_MX_GEMM_RB=0: the LDS kernel). Both tiled kernels skip staging A rows past a tile's last
16-row fragment (never read). The cards (gfx12, two column tiles per wave) keep the LDS kernel: unchanged
there.

End to end: unholy-resident-test bit-identical (both geometries, batch checks, combine off; its 1024-token
prefill 1.62 -> 1.24 s); unholy-engine-batch 48 / 48 identical to the 2026-10-12 build at concurrency 1 / 2 /
4 / 8, 30.8 / 38.1 / 45.6 / 52.4 tok/s (29.1 / 35.2 / 41.5 / 47.2 before). `unholy-curve` 1 x 512k, same plan
(docs/bench/curve-native-1x512k-plx-2026-10-15-apu-rb.txt): prefill 2404 / 1886 / 1542 / 1048 tok/s at 32k /
128k / 256k / 491k, 1322 average (1240); decode unchanged (34.1 ... 44.6 ms per token at 4k ... 512k).
GSM8K sweep (HTTP, production flags, defaults): 31.2 / 51.8 / 62.4 / 72.1 tok/s at concurrency 1 / 2 / 4 / 8
(29.4 / 50.2 / 59.9 / 69.1 before; 2026-10-12: 22.2 / 36.5 / 45.5 / 56.3), flexible 47 / 47 / 47 / 46 of 48; the
concurrency-1 answers are the original's, text and token counts (48 / 48).

## 2026-10-15 — the prefill indexer keeps each query in registers

rocprofv3 over a one-sequence prefill to 256k (unholy-curve), the last 30% (depth ~180k-262k): the APU ~78%
busy, the cards 63-70%, and on the cards the fp4 indexer's scores are the largest item (27-29% of their
kernel time, 6.6-7 ms per call of 512 queries x ~60k keys), ahead of the fp8 GEMMs (17%) and the prefill
attention (13%). Its blocks are 4 queries x 128 keys, and a query's codes (64 heads x 128 dims, 8 KB) are
staged from L2 again for every 128 keys: ~16 GB per layer and 4096-token chunk at 64k keys.

`indexer_fp4_q_kernel` (T >= 64 queries; decode keeps the old kernel): a wave per query holds its fp8 codes
(the A fragments of all 4 head groups x 8 k steps) and its head weights in registers, and the block (8
queries) stages 8 key tiles of 128 one after the other with the old kernel's code. Every score is computed
as before -- the same WMMA chain per head group, the same head-ordered bf16 reduction across the two
half-waves. unholy-indexer-test: bit-identical to the old kernel (and the reference) at 37 x 5000, 512 x 16k,
4096 x 16k and 4096 x 64k queries x keys, and over 300 repeats; 2.18 -> 1.02 ms at 512 x 16k, 59 -> 36 ms at
4096 x 64k. UNHOLY_INDEXER_Q=0 takes the old kernel.

End to end: unholy-resident-test bit-identical (both geometries, batch checks, combine off); unholy-engine-batch
at concurrency 4 48 / 48 identical to the 2026-10-12 build. `unholy-curve` 1 x 512k, same plan
(docs/bench/curve-native-1x512k-plx-2026-10-15-indexer.txt): prefill 2463 / 2012 / 1702 / 1212 tok/s at 32k /
128k / 256k / 491k, 1406 average (1322); decode unchanged.

A run at concurrency 1 differed from the original in one answer (request 42 from its 16th token). That turned
out not to be this change: `unholy-engine-batch --logprobs 1` (new) writes every sampled token's logprob bit
pattern, a fingerprint of the logits finer than the tokens, and repeated full runs at concurrency 1 show that
the 2026-10-12 build itself is not repeatable there -- two of its three runs agree, the third differs in
request 3's prefill logits (first logprob -0.0303 vs -0.0313, and later tokens). This build, with or without
the new kernel (UNHOLY_INDEXER_Q=0), gives exactly the original's fingerprints in every run that does not show
such an outlier (all 48 requests, every logprob), and its outliers are of the same kind (request 33's prefill
logits in one of three runs with the kernel). The same 48 prompts prefilled alone (max_tokens 1) were
identical over 10 runs: the variation needs decoding with the drafter in the run. Being chased (next entry).

## 2026-10-15 — run-to-run variation at concurrency 1: the cards are capped at 230 W again

The rare outliers of the entry above, chased with logprob fingerprints (`unholy-engine-batch --logprobs 1`,
48 GSM8K requests, concurrency 1, production flags):
- Size: request 33's second-token logprob -0.288 in two runs, -0.432 in the third; request 3's first
  -0.0303 vs -0.0313. Not summation-order noise: some value in the computation was wrong.
- Frequency: about one request in one of three full runs, with the 2026-10-12 build (1 of 3 runs) as with this
  one (with and without the new indexer kernel); every run without an outlier gives exactly the same
  fingerprint across builds.
- Not reproducible: the same request alone, or the same run repeated, comes out right.
- Prefill-only runs (max_tokens 1): 0 outliers in 10 runs (480 prefills) -- but those are 10 GPU-minutes
  against ~40 for the full runs that showed 3, so not a significant difference.
- Coherent pinned staging (HIP_HOST_COHERENT=1, which would rule out stale cached lines of the card <-> APU
  buffers): 0 outliers in 4 runs -- and 0 in 4 plain runs alongside; all three outliers of the night fell
  between 05:45 and 06:10 (token-level comparisons of some 25 runs since 03:00 were all consistent, and the 8
  fingerprinted runs after were too).

No race in the engine or the card <-> APU handoff was found by reading it (per-card APU channels and staging,
event-ordered flights, the drafter on its own stream and synchronized before the next step). What was found
instead: `/etc/lact/config.yaml` (from /etc/nixos, active since 2026-10-13 11:28) sets `power_cap: 230.0` on
both cards, and the sysfs caps read 230 W -- the setting under which c7 flipped register bits on 2026-10-12
(DECISIONS: "the fault"), which that entry records as removed. At 230 W the failure then was a fault within
2-25 requests; silent corruption of single values is the milder form of the same timing-margin problem and
fits everything above (random, rare, moderate, both builds). Not changed here (the system configuration is
the owner's): to confirm, run the fingerprint comparison at 300 W.

Also tried this morning, not kept: the MXFP4 dequantization from one {pair, nonzero mask} table with a
packed 16-bit add (exactly the same values over every (code byte, scale) pair, checked exhaustively) was
8-20% slower on both chips than the two 4-byte table reads (the 8-byte entries conflict more in LDS).

## 2026-10-15 — per-change attribution; two decode micro-batches, exactly, within a step (opt-in)

`unholy-bench` at 4k context, batches 1 / 2 / 4 / 8 of 6-token verify steps (6-48 rows), with each of this
morning's kernel changes switched off by its variable, every decode step's logits written (`--out`, 558 MB
per run): all five runs bit-identical. Step medians (ms):

| | B=1 | B=2 | B=4 | B=8 |
|---|---|---|---|---|
| all on (HEAD) | 63.4 | 116.3 | 174.6 | 331.0 |
| UNHOLY_INDEXER_Q=0 | 63.5 | 116.3 | 174.7 | 331.5 |
| UNHOLY_MX_GEMM_RB=0 | 63.6 | 121.9 | 184.4 | 348.0 |
| UNHOLY_GEMM_SKINNY=0 UNHOLY_MX_SKINNY=0 | 63.8 | 143.6 | 203.0 | 358.1 |
| all three off | 63.7 | 163.4 | 236.8 | 418.9 |

So one stream's 6-row steps are untouched (the GEMV paths; single-stream decode's 34.0 vs 34.2 ms per token
in the curves is run-to-run spread), the skinny GEMMs take ~27 ms off every multi-stream verify step and the
APU kernel 6-17 ms; the indexer kernel only runs for prefill rows (curve: 1322 -> 1406 tok/s).

Two decode micro-batches pipelined across the cards, the last item of the night's list, in the two forms
it can take:
- Across steps (`--decode-split 1`, 2026-10-14): each step takes half of the decoders and two steps are in
  flight. It cannot keep the outputs: the halves are different steps from the original's, a row's kernel
  path (GEMV up to 8 rows, the small HC path up to 32, the experts' GEMV up to 8 tokens) follows its step's
  size, and the size of the step the original would have formed is not known when a half is submitted (it
  needs the other half's next draft count, decided only when that half's step completes); the drafter's
  batches change too. Measured on this build (unholy-engine-batch, its tokens differ so wall time compares):
  c2 146.2 -> 137.9 s, c4 123.0 -> 120.8 s, c8 103.8 -> 107.5 s. Stays opt-in.
- Within a step (new, `UNHOLY_MICROBATCH=1`): a step of decode / verify chunks of distinct sequences runs
  as two halves of its chunks; card 0 hands the first half to card 1 (its own event, `handoff2` for the
  second) before computing the second, so card 1 works on the first half meanwhile. `model::ClassRows`
  (new) makes every size-dependent kernel choice in the forward use the whole step's rows while a half
  runs, and since a row's arithmetic within a path does not depend on the other rows, the halves compute
  every row exactly as the whole step: bench decode logits at B = 1-8 bit-identical with and without it, and
  unholy-engine-batch at concurrency 4 with it 48 / 48 identical to the 2026-10-12 build (124.4 -> 130.8 s).
  It is slower: 131.5 / 198.4 / 399.2 ms at B = 2 / 4 / 8 against 116.7 / 175.0 / 332.0. Decode here is bound by weight
  reads, each half reads all the dense weights and most of the experts' again, and the fill and drain of a
  two-stage pipeline inside one step outweigh the overlap. Kept as an option (off).

With the other kernel work the default (whole steps, original composition) is now ahead of what the
cross-step split gave on the old kernels at every concurrency (unholy-engine-batch: 38.0 / 45.6 / 51.7 tok/s
at 2 / 4 / 8 vs 37.9 / 39.4 / 43.9). Verification of this commit: bench decode logits (B = 1-8, 6-token verify
steps) bit-identical to the previous commit's, with and without the micro-batches; unholy-resident-test
bit-identical (both geometries, batch checks, combine off); unholy-engine-batch 48 / 48 against the original
at concurrency 2 and 4; unholy-sched-test all ok (180 configurations, 0 bad, 0 errors).

## 2026-10-15 — the outputs, run by run: majority fingerprints; the WMMA's arithmetic is not scalar-emulable

Every full concurrency-1 run of the 48 GSM8K requests with logprob fingerprints today (unholy-engine-batch
`--logprobs 1`, production flags), grouped by build, with each request's most common fingerprint (its tokens
and every logprob bit pattern) per build (`tools/engine_batch/compare.py --modal`):
- the 2026-10-12 build: 7 runs, one outlier (request 3 in one run);
- this build (with and without the morning's kernels, coherent or plain staging): 19 runs, one outlier
  (request 33 in one run);
- majority fingerprints identical for all 48 requests (every token and every logprob).
So the two builds compute the same outputs; what differs between runs is a rare single-request outlier that
both builds show and that never repeats. The interleaved runs had the hardware canary on (UNHOLY_CANARY=1,
which caught the register bit flips of 2026-10-12), 4 runs of each build alternating: all 8 runs identical to
the majority fingerprints, and no canary event.

A way past the APU's multi-stream bound, tried and closed: on 1-3-row expert tiles the 16-row WMMA wastes most
of its work (182 GB/s of weights against the GEMV's 221), and a scalar kernel could do better if it could
reproduce the WMMA chain's bits. A probe (one 16x16x16 bf16 WMMA on random operands against emulations: fp32
adds in k order, fmaf, the exact sum rounded once, the exact 16-product dot then + c, a pairwise tree) matches
none of them: at best 45% of outputs on gfx1151 and 64% on gfx1201. The instruction's internal rounding is
something else, so the expert GEMM stays on WMMA.

## 2026-10-15 — correction: the 230 W cap is not the explanation

The owner: the 2026-10-12 faults turned out to be the PEX switch, not the power cap; with the switch fixed the
cap was put back on purpose. So the two entries above that point at the cap are wrong on that point. Since
then: every AER counter on both cards and both switch ports reads 0 (correctable and non-fatal), and the
kernel log has no PCIe error between 04:30 and 06:30, when the outliers happened; VRAM ECC is off ("GECC is
disabled"), so a memory error would not be logged either. The outliers stand as measured -- one request in
one run, 1 of 7 runs of the 2026-10-12 build and 1 of 19 of this one, majority fingerprints identical -- with
their cause open: silent hardware (no ECC), or a race the original code already has.

## 2026-10-15 — serve's defaults: the noise-level options on, `--exact 1` for the 2026-10-12 outputs

The owner: noise-level output changes are fine for production. `unholy serve` now turns on, unless `--exact 1`:
`--reclaim-scratch 1` (1554 / 1467 hot experts instead of 1481 / 1393, 54.8% of routing on the cards instead
of 53.3%: less for the APU, the multi-stream bound), the experts' GEMVs for steps of up to 64 tokens
(UNHOLY_MX_GEMV_TOKENS=64: on the APU's 1-3-row decode tiles the GEMV moves 221 GB/s of weights where the
register-B WMMA kernel moves 182) and the drafter's attention on the WMMA kernel (UNHOLY_DSPARK_WMMA_ATTN=1,
~1 ms less per draft). Each can still be set alone (an explicit environment setting wins). Left off: the
16-row dense GEMVs (this build's skinny GEMMs are faster at 9-16 rows: wq_a 15 vs 43 us at 12 rows) and both
kinds of decode micro-batches (entry above). Tests and tools keep the exact defaults.

GSM8K sweep, production flags: 31.6 / 54.3 / 69.9 / 85.5 tok/s at concurrency 1 / 2 / 4 / 8 (flexible 46 / 47 /
46 / 47 of 48), against 31.2 / 51.8 / 62.4 / 72.1 with `--exact 1` and 29.9 / 55.3 / 68.2 / 83.5 for the earlier
opt-in set (which had the split and the 16-row GEMVs, before the APU kernel).

## 2026-10-24 — G3: GLM-5.3-Flash wiring next to DSV4, DSV4's outputs and speed unchanged

docs/PLAN-glm-dsv41.md G3. The scheduler already drove an abstract `StepModel`, so DSV4's kernels, forward,
resident model and scheduler stayed as they were; what moved is the model-specific wiring around them: `serve` /
`plan` dispatch on the checkpoint's `model_type` (`model/family`), the OpenAI server renders and parses through a
`ChatFormat` (DSV4's renderer and parser behind it unchanged), the tokenizer handles `ignore_merges`, and
`text/glm_chat` ports GLM's chat template and vLLM's GLM-4.7 completion parser. CPU checks: DSV4 chat format and
tokenizer unchanged against their references; GLM tokenizer vs HF tokenizers 28,439 / 28,440; GLM rendering vs
transformers' `apply_chat_template` 10,000 / 10,000; GLM parsing vs vLLM 8,791 / 8,791 (870 up to leading
whitespace before a tool call, which a stream has already sent).

GPU checks against the M0 baselines of 2026-10-23 (same expert placement): `unholy-resident-test` 133,416,960 /
133,416,960 logits bit-identical (KL 4.191e-3 and top-1 98.26% against the oracle, as before); `unholy-curve`
decode 29.0 / 28.3 / 25.8 / 22.5 tok/s at 4k / 32k / 128k / 512k and prefill 1438 tok/s averaged to 512k, against
29.0 / 28.2 / 25.7 / 22.6 and 1423 (`docs/bench/curve-native-1x512k-plx-2026-10-24-g3.txt`); `unholy-engine-batch`
at concurrency 8: 48 / 48 requests token- and logprob-identical, 63.9 tok/s against 63.4.

## 2026-10-24 — G4: GLM-5.3-Flash reference forward at the oracle's noise floor; KL of builds A-D

docs/PLAN-glm-dsv41.md G4. `src/kernels/ref_glm.*` + `src/model/glm5*` implement transformers' glm5_next layer by
layer with its bf16 rounding points (fp32 inside KDA and attention): KDA (conv + SiLU, lower-bounded forget gate,
token-recurrent delta rule, gated output norm), DSA (absorbed NoPE MLA over the 512-wide latent, pooled indexer:
softmax-weighted 4-token pool keys, top-512 complete pools + the query's incomplete pool), sigmoid router with
selection bias and x2.5, clamped SwiGLU, mHC (DSV4's pre-mix kernel, a bf16 post-mix, mean head). Weights from
the FP8 release (fp8 with fp32 128x128 block scales, dequantized to bf16 as transformers does) or exllamav3
quants (EXL3 linears; fp16 small projections; the indexer's pooling weights from the release when the quant
lacks them). `unholy-glm-ref` streams the layers on one R9700 (~90 s per pass) and compares with the oracle.

Against the oracle (1024 + 8 positions): code KL 3.10e-3, top-1 98.64% (oracle eager vs SDPA: 3.42e-3, 97.87%);
math chat 2.55e-2, 96.03% (2.25e-2, 96.41%). Single layers from the oracle's input: rel. error ~2e-3. Prefill in
256-token chunks and two sequences batched in 512-token chunks: logits bit-identical to one 1024-token chunk.
Indexer on a 4096-token oracle (`run.py --dump-topk --prefill-chunk 1024`): every query that sees all keys picks
the oracle's set; past 2048 keys mean Jaccard 0.9996, worst query 2 of 512 pools swapped (near-ties).

Builds (KL code / chat, top-1 code / chat): A (EXL3 3.05 everywhere) 2.72e-2 / 1.37e-1, 95.06 / 91.18%; B (EXL3
4.05) 1.27e-2 / 7.06e-2, 96.71 / 93.22%; C (3.05 experts, fp8 dense with our fp8 KDA) 2.84e-2 / 1.34e-1, 95.83 /
91.38%; D (4.05 experts, same dense) 1.33e-2 / 6.57e-2, 96.61 / 93.31%. With the release's bf16 KDA instead
(E3 / E4): 2.70e-2 / 1.25e-2 on code. Dynamic fp8 activations (W8A8): release 3.10e-3 -> 5.50e-3, D 1.33e-2 ->
1.51e-2. So the expert width decides (4.05 halves the KL on both prompts), the dense format is quality-neutral
within a few percent, and a weight-only fp8 path avoids the activation cost. Decision for the owner: 3.05 vs 4.05
experts, EXL3 vs fp8 dense.

## 2026-10-24 — GLM build: B (EXL3 4.05 everywhere)

The owner chose build B from the G4 table: turboderp's 4.05 branch for the routed experts and the dense weights
alike (165.05 GB; 10.98 GB read per decode token, 0.98x DSV4; KL 1.27e-2 code / 7.06e-2 chat against the FP8
oracle, half of the 3.05 builds'). Consequences for G5: an EXL3 dense GEMV / GEMM path (the expert kernels are
the start), no fp8 path for GLM; 4 x 512k fits with +7.9 GB of headroom on paper (GLM's scratch is not measured
yet; A is the fallback if it does not fit), and placement needs ~62% of the routing on the cards to keep the
APU's load at DSV4's level.

## 2026-10-24 — G5: GLM-5.3-Flash fast path serves build B; both speed targets met

`model/glm5_fast` + `kernels/glm_fast` + `engine/glm5_resident` serve build B through `unholy serve` (card 0: the
embedding and layers 0-22, card 1: layers 23-44 and the head, cold experts on the APU, two steps in flight). The fast
path keeps the reference's KL (code 1.329e-2 vs 1.326e-2). Decode kernels (two-stage top-k, compact selection lists,
split-key attention, sliced MoE combine) took the curve from 21.4 / 19.2 / 17.2 / 16.2 to 23.0 / 20.4 / 18.7 / 19.0
tok/s at 4k / 32k / 128k / 512k; prefill 782 tok/s averaged to 512k. Served one request at a time: decode 21.6 /
21.3 / 20.4 tok/s at 32k / 128k / 512k, prefill 891 / 869 / 799; with MTP drafting 25.8 / 26.2 / 24.8 tok/s, 83-86%
of drafts accepted (`docs/bench/serve-glm53-b-long-2026-10-24.txt`). The exit targets (>= 500 prefill, >= 20 decode
at 512k) hold without MTP. MTP rolls back a rejected draft's KDA states from a backup taken after the verify chunk's
first token; a rejected draft used to leave its row in the pool tail (fixed: the tail always takes the chunk's last
<= 4 positions), and a forced rejection now gives logits bit-identical to plain decoding.

Prefix snapshots hold a slot's KDA conv and recurrent state and its MTP hidden row (148 MB, pinned host memory; the
DSA rows are paged and their tails empty at page boundaries). Pinned memory is TTM pages under the same limit as the
APU's GTT (8 GiB pinned took 8.6 GB off the APU's free bytes), so the planner gives snapshots what is left beside the
cold experts and the 4 GB margin: 57 in the production geometry without MTP, 16 with. MemAvailable is no guide on
this box: `ttm.page_pool_size` lets TTM keep freed pages, which it reports as used. Reuse is bit-identical to a run
without snapshots, with and without MTP. With 57 snapshots the host has ~2 GB available (no swapping), so MTP,
snapshots and the KV pool now compete for the same RAM.

## 2026-10-24 — GLM prefill waits on the host link; compact inputs (+18%, exact), combined outputs parked

A kernel trace of a 256k-token prefill (4096-token steps, `tools/box` + rocprofv3) put neither side near saturation:
per shallow step (3.35 s) each card computed ~1.6 s and the APU ~2.0 s, the rest waiting. Each MoE layer moved its
APU-routed pair rows (~120 MB at 4096 tokens: 8 experts, ~45% on the APU, dim 4096) to the APU and back through the
host link both cards share behind the PCIe switch, at ~6-7 GB/s: ~20 ms per copy, ~0.9 s per step per card on the
critical path. The APU's input transforms also launched over every pair row of the step (~1M one-segment workgroups
per layer, most exiting at once): 0.67 s of its 2.65 s per step. The indexer and the KDA recurrence, the suspects
before the trace, are ~0.3 s and 0.2 s per card per step even at 250k.

- Compact inputs (3b1c7f1): one bf16 row per token with a remote pair crosses instead of one per remote pair (3.6x
  fewer bytes; the APU reads pair row p from token row p2u[p]); the transforms loop over a device row range with a
  capped grid. Same values, same arithmetic: GLM tokens and logprobs bit-identical with and without MTP, DSV4
  validate bit-identical. Traced step 3.39 -> 2.99 s; served 11.7k-token prompt 857 -> 1007 tok/s.
- Combined outputs (ed7347e): the APU sums each token's remote pairs into one fp32 row (0.56x the output bytes).
  The combine's fp32 sum is regrouped, so outputs move: logprobs by up to 0.075 (0.27 with MTP) on the prefix pair,
  4 of 16 greedy GSM8K requests token-identical (all 16 final answers the same); +4% served prefill (+8% traced).
  Parked at first (a GLM resident-vs-reference check like DSV4's validate needs bit-exactness); the owner chose to
  take it. GLM's resident outputs now depend on the expert placement, as DSV4's do.

GLM service configuration (owner, for G6): MTP drafting on, `--kv-tokens 1048576` (room for one 786k request and
smaller ones), about 40 prefix snapshots in the RAM that frees on the APU.
- At depth the APU's expert time grows (1.8 -> 3.1 s per step at 250k) while the cards' shrinks, on a curve that
  repeats a 32k-token file: a routing shift toward cold experts, to be checked on real long prompts.

Throughput, engine-batch on the GSM8K set with production flags (MTP for GLM, DSpark for DSV4): GLM 24.0 / 29.0 /
32.6 / 44.6 tok/s at concurrency 1 / 2 / 4 / 8, DSV4 37.9 / 48.1 / 55.3 / 63.6. check-source's sweep was not run: its
CLI is changing (`--max-tokens` required, levels none / medium / xhigh).

## 2026-10-24 — GLM: routing profile from broad traffic; steps as two overlapping parts

The "share falls with depth" seen on the curve was the profile, not depth. Measured by depth segment through the
server (`/unholy/routing_share`, `tools/box/routing-depth.sh` over `mklong.py` texts), the placement from
expert_profile_glm53_mixed.txt (10k tokens of unholy sources and GSM8K chat) served 24-26% of the routed pairs on the
cards for Pile or Python text at every depth to 512k, 37% for fresh GSM8K reasoning and 27% for generated code,
against the 56% it predicts; only repeated text drifted with depth. GLM's routing differs a lot by kind of text.

- expert_profile_glm53_broad.txt (e38c017, the GLM default): five sources normalized per layer with equal weight
  (Pile and Python at 524k tokens each, GSM8K and code-rewrite requests with their generations, the old profile).
  An offline greedy placement reproduced measured shares to 0.1 points and chose the mix; held-out results in the
  production configuration: Pile 23% -> 56% on the cards, prefill +6-29%; unseen code generation 27% -> 35%, decode
  +5%; GSM8K test set +4-5% (25.8 / 50.3 tok/s at concurrency 1 / 8).
- Two-part steps (840106a, 77ea75b): the layer split into pre / MoE start / post; model::glm5_layers_fast runs steps
  of >= 1024 rows as two parts software-pipelined on the card's stream, so the card computes one part's attention
  while the APU has the other's experts. Each part has its own MoE pair rows, plan, tiles and staging; a card's two
  APU channels share one stream and working buffers. Every kernel works per row, so outputs are bit-identical with
  UNHOLY_GLM_SPLIT=0. Served 11.7k-token prompt 1010 -> 1156 tok/s (920 -> 1131 with MTP), curve to 64k 1193 ->
  1452 tok/s, held-out Pile up to 1469 tok/s at 64-128k.
- The APU staging now holds one row per token (it never needed pair rows after the compact transport) and the
  planner counts it: 39 snapshots with MTP.

Where prefill stands (estimate, DECISIONS above): hardware bounds ~7k tok/s (host link, then the APU's share of the
expert math); with today's kernels overlapped perfectly ~2.5k; next lever is the APU's EXL3 GEMM (~26% of peak).

## 2026-10-24 — DSV4 prefill: two-part steps (+17%, bit-identical)

The GLM two-part scheme carries over to DSV4 (865efc7). DSV4's prefill trace (4096-token steps at 64k: cards busy
68-70%, the APU 65% of each 1.65 s step) showed less idle than GLM's but the same shape. DSV4 already shipped compact
fp8 token rows to the APU and combined rows back, so the transport was not the gap. Exactness: resident-test
--chunk shows that DSV4 prefilled in 256-, 300- or 512-token steps gives the one-step logits bit for bit, so a cut
inside a step changes nothing; the part buffers that live from a MoE start to its finish are double-buffered behind
a thread-local model::ScratchPart (attention untouched), outside the legacy scratch count the planner plans with, so
the placement does not move. Gates: validate bit-identical, eb c8 48/48 against M0 (64.3 tok/s), curve to 64k
1960 -> 2290 tok/s, decode unchanged. Steps split from 2048 rows on both models: at 1024 rows the split is 8-10%
slower, at 2048 1-4% faster, at 4096 16-17%. The ds4 service picks it up when the flake input moves to this commit.

## 2026-10-27 — decode launches and the APU's transforms; what did not pay

Single-stream decode at 4k (unholy-curve): GLM 42.2 -> 35.9 ms/token, DSV4 33.1 -> 32.9. Prefill to 32k: GLM 1339 ->
1419 tok/s, DSV4 2437 -> 2527. Byte rooflines: ~19 ms (GLM) and ~17 ms (DSV4) per decode token. Commits 8f08be4 ..
a947f9d. Every change after 8f08be4 is bit-identical: GLM logits, GLM decode logits through the APU (unholy-curve
--out), and DSV4's gates (validate, eb c8 48/48).

- GLM decode was instruction bound in the cards' EXL3 GEMV, not memory bound: ~17 cycles per weight from a
  quarter-rate v_mul_lo_u32, 64-bit window shifts, and register-relative moves for acc[m]. Fixing those took 42.2 ->
  38.1 ms (fp32 sums reordered: one bf16 ulp in ~0.02% of outputs, KL unchanged). The remaining launch-bound glue
  went into producer/consumer kernels with "last block per segment" counters: the EXL3 transforms, the mHC pre-mix
  with its norm (DSV4: two launches, since one block for the whole quantized row was slower), and routing with
  dispatch. That took GLM to 35.9 ms.
- Launch boundaries on the cards measure ~4.6 us under rocprofv3, with ~2 us of that from the profiler; host
  submit is 2.5 ms per step. A removed launch is worth 2.3-3.9 us (git history). In GLM's MoE layers the APU's
  experts (~270 us) run alongside the card's (~290 us), so card-side savings often turn into waiting at the join.
  A scoping pass on a persistent decode kernel recommended more fusion rather than a megakernel: 1-2 ms beyond
  fusion for weeks of work, and grid-sync and second-stream deadlock risks.
- Prefill on both models is bound by the APU (99.6-99.8% busy). Its EXL3 / MXFP4 transforms ran a block per
  (row, 128-value segment) with LDS barriers; DSV4's grids were ~786k blocks per 4096-token step, mostly exiting at
  once. On a wave per segment with shuffles they cost a fraction: +6% / +3.7% prefill.
- Not adopted:
  - EXL3 trellis words n-major for the APU: loads alone +12-17%, the GEMV +4-11% on single rows, but -6% on 1-8
    rows and -7-10% for the v2 GEMM that prefill runs.
  - Fusing the input transform into the experts' GEMVs: every block repeats it, and on the APU it reads uncached
    pinned memory. 36.7 -> 37.2 / 37.8 ms.
  - 64-row tiles for the v2 GEMM: the register count stays at 217, so no occupancy gain; slower.
  - A register-B EXL3 GEMM for gfx11, after mx_gemm_rb: bit-identical, 156 VGPRs and 22.5 KB of LDS, so two
    blocks per CU, but -9 .. +6% by shape, neutral on average. On RDNA3.5 the WMMAs and the trellis decode share
    the SIMD's issue, so overlap buys nothing. Without the decode the same kernel reaches only ~26 TFLOPS at
    32-96 rows per expert (decode is 20-30% of the time).
- Rows per APU job are the remaining prefill lever:
  - GLM 6144-token steps (two 3072-token parts): prefill 1373 -> 1478 tok/s, but routing on cards 53.2 -> 48.9% and
    decode +2-3% (35.6 -> 36.4 ms at 6k). That is the owner's trade; the production config stays at 3072.
  - Unsplit 3072-token steps: 1199 tok/s.
  - DSV4 8192-token steps: slower (2193 vs 2299 tok/s).

## 2026-10-27 — decode: the trellis decode's instructions, the APU's stream, exactly-full grids

Single-stream decode against fa9ff21: GLM 35.9 -> 32.1 ms/token at 4k (6k 35.6 -> 31.8, 32k 39.1 -> 35.0), DSV4
33.0 -> 31.8; GLM prefill to 32k 1375 -> 1417 tok/s. Commits 5d1dc73 .. 59d9f5c, all bit-identical: GLM logits
(unholy-glm-ref, code1024) and 64 curve decode steps against fa9ff21; DSV4's gates.

- The EXL3 trellis decode took 55 VALU per lane and tile on gfx1151 (4-bit): masked windows, then s * 0x83DCD12D as
  mul_u24 + shift + mad_u24. With the windows in a register's high half, v_pk_mul_lo_u16 + v_mad_u32_u16 (op_sel)
  and one v_perm to pack: 39. The cards' 4-bit GEMV is +15% at 32 tiles; the v2 GEMM (prefill) uses it too.
- The APU's expert GEMV is bound by its memory stream, not by instructions: 2-, 3- and 4-bit ran at the same ~400 G
  weights/s and 5-bit at 198 GB/s; after the decode change 4-bit still streams 195 GB/s. Rotating over 64 experts,
  so the weights come from memory as in decode (unholy-exl3-gemm-test --gemv-tiles), a launch costs ~19 us plus
  21 us per 4096 x 2048 4-bit tile (~200 GB/s; plain reads 237).
- So GLM's MoE layers wait on the APU. Gate, up and the SwiGLU in one launch, both input transforms in one, and the
  token sums in the down GEMV took its chain per layer from 7 launches and 330 us to 3 and 302 us, against ~215 us
  of card work. The cards still wait ~6 ms per step, mostly in card 1's layers (median wait 110 us vs ~0 on card 0).
- gfx1201 completion cliff: a kernel whose grid fills every wave slot exactly (2048 waves, e.g. 253-256 blocks of 8
  waves, or 509-512) runs its blocks in ~6 us but takes ~22 us to complete. There is no cliff when LDS or registers
  limit the blocks per CU, and none on the APU; kernels longer than ~20 us hide it. 4 idle blocks: KDA's small-K
  GEMV 22 -> 9 us, DSV4's shared w2 37 -> 21 us.
- Small kernels serialized on loads: GLM's top-k read its row from L2 in each of 6 passes and walked the 256-bin
  histogram on one thread; the split attention's combine made 32 dependent loads per thread and kept its weights in a
  runtime-indexed array; the mHC finish read 32 partials per thread in 4-load batches. Warp reductions and the
  128-point Hadamard ran on ds_bpermute; DPP and v_permlanex16 take the same partners.
- Not adopted:
  - Unconditional GEMV prefetch loads, so the waits count (s_wait_loadcnt 3) instead of draining each round: slower,
    a card's 4-tile launch 42.8 -> 55.3 us and the APU's 101 -> 109, at 2 or 4 tiles in flight alike.
  - Global instead of flat trellis loads: no measurable change (kept: LDS waits no longer wait for them).
  - Moving GLM's layer split (22 -> 23..25) to give card 1's layers more hot experts: 33.2 -> 33.1 ms, routing on
    cards unchanged at 53.3%.
  - The small-K GEMV's input rows through LDS (an L2 hot-spot guess): no change; the cliff was the cause.
  - One idle block for bf16_skinny's 512-block grid: -5 us per DSA layer (0.05 ms per step), not worth a special case.
- Left: the APU's chain (down chained into the gate/up launch would save one ~19 us ramp and tail per layer), card 1
  reading the APU's partial across the link (combine 20 us vs 8 on card 0), hc_pre_fused (18 us x 96 per step),
  moe_dispatch_small (17 us x 45), bf16_skinny at 250-300 GB/s (1.3 ms per step).

## 2026-10-29 — what a speculative verify step costs; DFlash2 for GLM not worth building now

`unholy-curve --decode-tokens 1,2,3,4,6,8`: synchronous steps of K consecutive tokens of one sequence with logits for
every row (a verify step without its drafter), median of 24, production placement. Ratio to a one-token step:

| K | GLM 6k | GLM 32k | DSV4 4k | DSV4 32k |
|---:|---:|---:|---:|---:|
| 1 | 31.7 ms | 32.8 ms | 32.2 ms | 35.0 ms |
| 2 | 1.39x | 1.39x | 1.21x | 1.24x |
| 3 | 1.74x | 1.82x | 1.38x | 1.48x |
| 4 | 2.16x | 2.30x | 1.50x | 1.68x |
| 6 | 2.97x | 3.12x | 1.85x | 2.02x |
| 8 | 3.59x | 3.84x | 2.22x | 2.52x |

- Each extra token costs ~12.5 ms on GLM and ~6 ms on DSV4: the APU streaming that token's cold experts (GLM: 8
  active, 47% off the cards, ~2.0 GB per token; DSV4: 6 active, 39% off the cards, ~1.35 GB). Consecutive tokens
  share few experts.
- incoai/GLM-5.3-Flash-DFlash2 (block diffusion, 5 layers at 4096, conditioned on target layers 5/14/24/33/42,
  2.3 GB bf16, CC BY-NC-ND) publishes no GLM numbers; on Qwen3.8-27B its blog reports 4.80 accepted tokens per step
  at block 8 (that model's chained MTP: 4.28), a per-position acceptance of ~0.85, the same as our single-token GLM
  MTP's 83-86%. At 0.85 the best verify width is 3-4 tokens: ~1.4x plain decode at 6k and ~1.35x at 32k after a
  ~4 ms drafter pass, against ~1.3x for MTP's two-token steps (1.2x measured served). Even at 0.9 it is ~1.5x. Not
  worth a drafter, a multi-token verify path and KDA rollback to any position while the APU's expert bytes set the
  price of every verified token; cutting those (more routing on the cards, fewer bits for the cold experts) raises
  every speculation gain, and multi-stream throughput.
- DSV4's DSpark at --spec-drafts 5 (6-token steps, 1.85-2.02x) pays once ~2 tokens per step are accepted.

## 2026-11-01 — V4.1-Flash: Unsloth's UD-Q2_K_XL GGUF instead of our own EXL3 quantization

`docs/dsv41-flash-quant.md`. Published 2-3 bpw GGUF builds of DeepSeek-V4.1-Flash-1017 replace D2's EXL3 3.0
quantization run. From their headers (`tools/ref/gguf_inventory.py`) and Unsloth's measurements: UD-Q2_K_XL has
191.1 GB of routed experts (~41 GB past the ~150 GB of expert room that DSV4's and GLM's plans leave), averages 87.49
on six benchmarks against its Q8's 87.68, KL 0.088 on long17k; UD-IQ2_XXS (156.9 GB, 86.63, 0.142) is the fallback.
ISTA's GSQ-RCO builds measure lower at every size when re-measured with more samples (IQ2_XS 98.2% of the reference
on ISTA's three benchmarks, not 99.8%); ISTA's IQ2_XS was deleted, its IQ1_M kept for the APU-only test. The ~41 GB
go to the SSD tier or come from a smaller build's experts; the D4 oracle checks the KL independently of both
quantizers.

## 2026-11-03 — DFlash2 for GLM, F1: acceptance on our GLM is below MTP's

`docs/PLAN-dflash2-glm.md` F1. `incoai/GLM-5.3-Flash-DFlash2` (bf582e4) in plain PyTorch (`tools/ref/dflash2_ref.py`,
ported from z-lab/dflash; selftest: z-lab's attention mask, context K/V per position vs all at once, the selector's
lattice walk vs z-lab's greedy loop), replayed as greedy speculative decoding over 32 continuations of our served GLM
(build B; `unholy-glm-features`, features = the hc-stream mean after layers 5, 14, 24, 33, 42): 16 codegen48 requests
(8,192 tokens, all inside thinking, mostly the model reciting the stdlib file it rewrites) and 16 GSM8K requests
(3,379 tokens, thinking and answer). Speedup = tokens per step / (verify cost of 2026-10-29 + 0.15 for the draft):

| width | tokens / step | speedup | code | math |
|---:|---:|---:|---:|---:|
| 2 | 1.74 | 1.13x | 1.11x | 1.17x |
| 3 | 2.17 | 1.15x | 1.12x | 1.24x |
| 4 | 2.37 | 1.03x | 0.99x | 1.14x |
| 6 | 2.51 | 0.81x | 0.77x | 0.91x |
| 8 | 2.54 | 0.68x | 0.65x | 0.77x |

MTP on the same basis: 1.30x (one draft, 83-86% accepted; 1.2x measured served). DFlash2's first draft is accepted
72-74% of the time, later positions 0.59 / 0.51 / 0.47 / 0.40 / 0.38 conditionally; incoai's blog implies ~0.85 per
position on Qwen3.8-27B. Even at 0.85 the best width (3) would give ~1.36x, about MTP: each verified token costs
~12.5 ms of APU expert streaming here. Unconfirmed: whether the 0.73 is the drafter on a 4.05 bpw target, our capture,
or a port bug (no run of a reference implementation on the same inputs yet).
- Decision (owner): stop after F1; MTP stays GLM's drafter. DFlash2 fits dense targets (radiance's Qwen3.8-27B),
  where a wide verify costs about one step.

## 2026-11-03 — DSV4 decode: card-side fusions, split attention, multi-row GEMVs (32.3 -> 27.2 ms/token, bit-identical)

Single-stream decode (unholy-curve, production placement) at 4k: one-token steps 32.3 -> 27.2 ms, six-token steps
(DSpark's verify at --spec-drafts 5, the served shape) 58.7 -> 52.5 ms; 32k one-token 33.8 -> 29.7 (c0cb2a2). Commits
9cd6a48 .. (this entry). Every step bit-identical: validate against the saved baseline, curve decode logits of one-,
two- and six-token steps against 863eff2, eb c8 48/48 with the reference's draft acceptance (9347 / 12152); GLM's
decode logits (8k, 32 steps) against 863eff2 for the shared kernels.

- A fresh trace (the 10-27 one predated most of that day's work) showed decode card-bound, not APU-bound: in the
  median layer the APU's chain (145 us under the profiler) ends ~45 us before the card's work in the MoE window, and
  the cards' ~1.3 ms of "waiting" at the join is the stream wait's own latency and the tails of a few layers. So
  APU-side work does not pay here: a spin kernel instead of the APU stream's wait packet (~11 us from the card's flag
  to the APU's first kernel) changed nothing (30.2 vs 30.1 ms), and was dropped.
- Decode attention ran on 1 workgroup (window and HCA layers, 25-28 us) or 4-5 (CSA, 15 + 53 us). The split path
  now runs every decode-sized call with phase 2 on 16 workgroups per query (16 heads x a quarter of the dims): row
  pointers from phase 1, loads three key blocks ahead with exact wait counts (branch-free; a zero row for masked
  entries; barriers that wait for LDS only, since __syncthreads waits for every outstanding global load), and the
  softmax of block b + 1 on two waves while two others run P V of block b. CSA 4k 81 -> 26 us, window 25 -> 14,
  HCA 512k 436 -> 105 (unholy-attn-test). The output rope and one-row window updates moved into it.
- Launches per step ~1770 -> ~1100 by folding small kernels into their producers: the router's routing, the fp8
  token inputs and the APU's request flag into the dispatch; the combine reads the APU's rows across the link and
  does the mHC post-mix; wo_b's post-mix, the compressors' ape and ring updates and the indexer weights' scale in the
  GEMVs' stores; act_quant, the shared expert's and the card experts' SwiGLU by each segment's last block
  (counters); q's, kv's and the indexer query's row chains in one launch.
- Epilogue operands must load before the K loop: two dependent loads in the stores added their latency to every
  wave of a multi-round grid (wo_b 42 -> 46 us); taking the address of a by-value kernel argument put it in
  scratch (36 -> 52 us). With both fixed the same fusions gave -0.8 ms instead of +0.3.
- hc_finish's Sinkhorn on DPP / v_permlane16 instead of __shfl (GLM's mHC shares it: the same values), and the
  indexer's top-k with its row in LDS, the radix bins from suffix scans and a rank sort (decode 33 -> ~12 us).
- Dense GEMVs at 2-8 rows (verify steps): every wave (one column) re-read all rows' activations from L2, ~6x the
  weights' bytes at 6 rows; wo_b took 61 / 85 / 114 us at 1 / 4 / 8 rows. Each 512-input step's rows now go through
  LDS once per block, prefetched a step ahead (one LDS-only barrier per step): wo_b 70 / 77 us at 4 / 8, wq_a 35 ->
  16 us at 8, the compressors 35 -> 20, the router 19 -> 12. Not for the LM head (its re-reads hit L1; 5% slower
  staged) nor wo_a's grouped GEMV (slower at 8 rows). The skinny WMMA kernels are faster still at 4-16 rows (wo_b 61
  us at 8) but give verify rows other values than a one-token step's (the GEMV's rows do not depend on the row
  count), which would let speculative and plain decoding diverge: the owner's call, not taken.
- Single runs of unholy-curve vary by ~0.3 ms/token: tools/box/ab.sh alternates two builds.

## 2026-11-03 — the APU's MXFP4 expert GEMM: v_perm dequant, A double-buffered (DSV4 prefill +14-15%, bit-identical)

Prefill is bound by the APU (99.6-99.8% busy, 2026-10-27). gufo's V4.1-Flash prefill on one Strix Halo looked 2-3x
faster per FLOP than our APU experts; most of that is V4.1's layout (its decoder layers 20-39 run over the prompt's
last 140 rows only, DeepInfer's "compact" default). Its routed FP16 kernel on this APU at the same per-expert row
counts (tools/bench/gufo_routed.hip, IQ2_XXS gate+up): 18.9 / 23.1 / 20.8 TFLOPS against ours 14.0 / 21.0 / 15.4 at
28 / 57 / 32 rows.

- Measured (tools/box/apu-gemm.sh; `unholy-mx-test --counts` with DSV4's APU cold experts of one layer in a 2048-row
  part: 175 experts, 28 rows mean, tools/box/mkcounts.py): 5.95 ms, 14.0 TFLOPS. The 779 MB of MXFP4 weights alone
  are 3.25 ms at 240 GB/s. Ablations (throwaway variants): no WMMA, with or without the dequant, 3.77 ms (the
  weight stream: the matrix work does not overlap it); no dequant 4.55; no A staging 4.93; no barriers 5.20.
  rocprofv3 counters work on gfx1151: SIMDs ~53% busy at ~8 waves each, ~2 LDS bank-conflict cycles per LDS
  instruction (the LUT's random indices).
- `mx_dequant32_perm` (rb kernel only): T_m = bf16(e2m1(m)) + the scale's exponent offset mod 2^16 for m = 1..7
  (T_0 = 0), split into high and low bytes as two 8-byte tables in registers, looked up four at a time with v_perm;
  the sign is an XOR (adding 0x8000 mod 2^16). The same bits as the LUT for every scale and code byte
  (`--check-dequant 1`: 0 of 2,097,152 words differ; a host emulation agrees). Per slab 145 VALU + 16 LDS -> 106 VALU.
- A double-buffered (36 KB of LDS, 217 VGPRs): one barrier per slab; faster despite fewer waves.
  `UNHOLY_MX_RB_DB=0` keeps one buffer and two barriers.
- Kernel, paused box, two rounds: 5.84 -> 4.43 ms at 28 rows (14.2 -> 18.8 TFLOPS), 7.91 -> 6.27 at 57
  (21.2 -> 26.9), 13.0 -> 9.85 at 32 uniform (15.9 -> 20.9); the perm dequant alone 4.95 / 6.97 / 10.9 ms.
- End to end against the perf tree (c0cb2a2+dirty): unholy-curve prefill averaged to 64k 2229 -> 2540 tok/s
  (+14.0%, two rounds each), to 256k 2044 -> 2349 (+14.9%); decode unchanged. validate 133,416,960 / 133,416,960
  logits bit-identical (KL 4.191e-3, top-1 98.26%); eb c8 48/48 tokens and logprobs against eb-fuse9, drafts
  9347 / 12152, 65.8 -> 74.8 tok/s. Every other kernel's ISA is unchanged on gfx1151 and gfx1201.
- Not adopted: weights prefetched 2 / 4 slabs ahead in a register ring (6.08 / 6.16 ms vs 5.95: latency is not the
  limit).
- GLM's EXL3 v2 GEMM at ~28 rows: 13.6 TFLOPS, 224 VGPRs, 40 KB LDS, few LDS conflicts, 18% of wave cycles waiting.
  The LUT fix does not apply (its decode is the trellis); w1 / w3 in one block would.
- Next: w1 / w3 in one block with the SwiGLU epilogue (as the decode GEMV's MxGlu). The weight stream caps this
  kernel at ~25 TFLOPS at 28 rows.

## 2026-11-03 — GLM's EXL3 expert GEMM on the APU: where its time goes; register-B does not pay

- Measured at GLM's APU row counts (tools/box/mkcounts.py on the broad profile and the GLM plan: layer 24 of a
  1536-row part, 211 experts, 28 rows mean; layers 12, 36 and the w2 shape alike): v2 7.00 ms, 14.2 TFLOPS.
  Throwaway ablations: no trellis decode 6.54, no WMMA 5.27, neither 5.05 against 3.69 ms for streaming the weights
  (unlike the MXFP4 kernel, whose skeleton sat at its weight stream), no A staging 6.47, no barriers 6.59, no output
  transform 6.91; A double-buffered 8.32 (58 KB of LDS, fewer blocks). Counters: few LDS bank conflicts, 18% of wave
  cycles waiting. The descriptor reserves 217 VGPRs (`.amdhsa_next_free_vgpr`) for 132 used (the v1 GEMM 241); the
  40 KB of LDS caps occupancy first.
- Register-B v2 for gfx11 (each lane decodes its own column's trellis steps straight into the WMMA layout,
  step(k, n) = 8 (4 (n & 7) + ((k & 7) >> 1)) + 4 (n >> 3) + 2 (k >> 3) + (k & 1), halves swapped with permlanex16; no
  sB, no sW): bit-identical for BITS 2-6 but 8.18 ms (+15%), 7.29 with A double-buffered (+3%): per-lane trellis
  loads (25 per slab against 14), 183 VGPRs, LDS still 34 KB (the epilogue's sC). As on 2026-10-27, not adopted.
- unholy-exl3-gemm-test: --counts FILE, --reps, --gemm-only, --no-v1.
- GLM prefill trace (unholy-curve, 64k in 3072-token steps, curve placement 53.1% on the cards; rocprofv3, the last
  46 s): the APU computes 92.8% of the time and its EXL3 expert GEMM alone covers 86.8%; the transforms and the
  partial combine are ~6% of its compute. The cards compute 62.6 / 65.7% and wait (mostly on the APU) 27-28%. So GLM
  prefill follows this GEMM about one for one, with ~1.5x of card headroom.
- More throwaway ablations at the same counts (production 6.99 ms): no trellis loads 6.68, no B round trip through LDS
  7.08 (no cost), no A fragment reads 6.50. 32-input slabs (bit-identical, half the A and B LDS): 8.60 ms, 8.59 with A
  double-buffered (+23%: twice the per-slab overhead; LDS only falls to 35 KB, the epilogue's sC sets it).
  `.amdhsa_next_free_vgpr` follows the LDS-limited occupancy (217 for every variant at 35-43 KB whatever its real
  count, 241 at 59 KB): the compiler pads to the occupancy bound, harmless.
- No single item of the 1.3 ms above the weight stream dominates (loads, staging, fragment reads, barriers 4-8% each;
  the WMMAs not overlapping the stream 25%): EXL3 v2 is near what its structure allows at 28 rows per expert. A
  larger gain needs another expert format (or more expert room on the cards), not kernel work.

## 2026-11-03 — w1 / w3 in one block with the SwiGLU epilogue (gfx11 MXFP4 prefill, bit-identical)

- `mx_gemm_rb_glu_kernel`: 16 waves per (tile, 128 columns), waves 0-7 w1 and 8-15 w3, each running
  `mx_gemm_rb_kernel`'s per-wave code, A staged once for both (double-buffered); the epilogue goes through LDS in
  32-row chunks (the bf16 g / u tiles), then a wave per (row, 128-value segment) applies `mx_swiglu`'s arithmetic
  (clamp, SwiGLU, route weight, bf16, fp8 fake quantization) into hh. 144 VGPRs, 36 KB of LDS. `UNHOLY_MX_GLU=0`: the
  w1 / w3 GEMM + mx_swiglu as before.
- APU, the up half (w1 + w3 + SwiGLU), `unholy-mx-test --glu 1`: 9.00 -> 8.09 ms at 28 rows per expert (DSV4's APU
  counts, 2048-row part), 13.24 -> 12.16 at 57, 20.25 -> 18.63 at 32 uniform, 2.71 -> 2.29 at 16; bit-identical.
  With A in one buffer 9.82 ms (slower than before).
- End to end against 003e5ad, two rounds each: unholy-curve prefill to 64k 2532 -> 2569 tok/s (+1.5%), to 256k
  2391 -> 2433 (+1.8%); decode unchanged; validate bit-identical; eb c8 48/48 tokens and logprobs against eb-fuse9,
  74.8 -> 75.4 tok/s. The APU's expert time fell ~7% but prefill only ~1.5-2%: since the dequant and double-buffer
  change, the APU is no longer the only limit of DSV4 prefill (to be traced).

## 2026-11-03 — prefix snapshots on disk (`/work`), off by default

GLM's snapshots are 148 MB of pinned host memory each (26 in production with the vision tower, 3.85 GB); the owner wants
many more, on `/work` (the SATA RAID 0), never the NVMe.

- `--snapshot-dir DIR --disk-snapshots N` (EngineConfig `snapshot_dir`, `disk_snapshots`, `save_wait_ms`): one
  preallocated file of N slots, O_DIRECT (buffered + DONTNEED when refused), one I/O thread with pread / pwrite (no
  io_uring: the service's 8 MiB memlock limit). Write-back on eviction: while fewer than R (1-2) RAM snapshots are
  free, the least-recently-used unreferenced cached one goes to the LRU disk slot, its RAM slot freed once written;
  stale rolling snapshots and hashes already on disk are dropped. A disk hit reads into a free RAM slot while that
  sequence waits; the engine loop never blocks. An unspilled cached snapshot is never discarded to make room:
  ordinary saves are skipped when no slot is free or droppable, a prompt's last-boundary save waits up to
  `save_wait_ms` (1 s). Reads are checksummed; any error turns the tier off. Snapshot blocks are padded to whole
  4 KiB pages; with the tier on, card 0's saves (after its handoff) are waited for before the engine reads them.
- unholy-sched-test: FakeModel snapshots checked byte for byte on every restore; the old 180 cases byte-identical;
  3 RAM + 200 disk: 34.9k of 52.6k prompt tokens cached (2.9k RAM-only), outputs as with unlimited RAM; a GLM-like
  pattern (a 32791-token prompt, four followers) resumed at 32768 every time (30720 / 32768 / 32768 / 32768 before the
  back-pressure fix).
- Box: tier off, validate bit-identical, eb c8 48/48. Tier on, 2 RAM + 64 disk on `/work`: DSV4 and GLM perf-depth
  (8k / 32k documents, five requests each) 10 / 10 responses identical to RAM-only, every follow-up at the deepest
  boundary (GLM's 32k follow-ups 0.28-0.41 s TTFT against 0.28-0.30 s RAM-only).
- The service needs a writable directory under `/work` and the two flags (NixOS module).

## 2026-11-04 — GLM: calls to undeclared tools no longer vanish (departs from vLLM)

Glm5OutputParser copied vLLM's `validate_tool_names`: a call whose name was not in the request's tools was dropped
(recorded as deliberate in d4e1efd), `saw_tool_calls()` stayed false, and `tools_seen_` dropped the content after it.
Production, 2026-11-04 09:29:48: `stop`, 354 completion tokens, and the client got no reasoning, content or calls; a
son-of-anton turn ended silently. A clean 200 with nothing in it cannot be told from an empty reply, and son-of-anton
re-sending it cannot recover a dropped call. The raw text was never logged, so which shape that was is unknown: a name
not in the list, or a declared name with arguments not in `<arg_key>` form (`name_` then holds everything up to
`</tool_call>`). The DSV4 parser never validated names and is unchanged.

- Name not declared and valid (`[A-Za-z0-9_-]{1,64}`): emitted like any other call, on the `</tool_call>` path and the
  partial path in `finish()`, so `finish_reason` is `tool_calls` (`length` if cut off, as for any call) and the client
  can answer "unknown tool" and let the model correct itself.
- A name neither declared nor valid is no call, on a request without tools too, where vLLM emits it (clients store
  names and replay them; a strict upstream can reject an invalid name in history, which would wedge the session): the
  raw block, `<tool_call>` through `</tool_call>` as generated, goes in the content with the whitespace before it.
  Unless a real call came first, the content carries on after the block.
- Either way one line on stderr, in `journalctl -u unholy-glm`, with the id of the request log:
  `10:51:31 request chatcmpl-...: call to undeclared tool passed through: strace`, or
  `... tool call with an invalid name returned as content: "<tool_call>execute_code {...` (the block's first 200 bytes
  on whole characters, JSON-escaped so it stays one line). The parser has no request id: it fills `ParsedDelta::log` and
  `TextState` writes the lines, which covers streaming and non-streaming in one place. The log will tell which shapes
  occur; JSON arguments are deliberately not salvaged until it does.
- A bare `<tool_call>`, closed or not, is no call and is not logged, without tools too (a closed one used to be a call
  named ""), and the content carries on after it, as after a raw block. A block with arguments but no name is not bare
  and comes back as content.
- Unchanged: declared calls (a declared name is checked first, whatever its characters), valid names on requests without
  tools (a call, not logged), content after an emitted call (dropped, as vLLM).
- `tools/text_test/glm_parse_cases.json` + `unholy-glm-parse-test`: 57 cases at chunks 1 / 5 / whole, no vLLM, GPU or
  ROCm (the compile line is in the test). 171 / 171; on cbda888's parser 40 of the cases fail and the controls pass.
  `glm_chat_compare.py` cannot cover this: `deviates()` skips those cases, and reads names as the parser does (a name
  runs on through a `<tool_call>` inside it). cbda888 against this parser on its completion generator, outside those
  cases: 152,969 / 152,969 with tools and 154,536 / 154,536 without byte-identical.
- OpenAIServer + Engine over HTTP with a scripted fake model and a byte tokenizer (not checked in), streaming and not:
  cbda888 gives `stop` and nothing for an undeclared call, as production did; now `tool_calls` with the call, and a raw
  block with `stop`. A history replaying both outcomes renders (200).

## 2026-11-08 — /metrics for llmtop: per-stream seconds, first token, engine info

llmtop (the terminal monitor) scrapes `/metrics` every second. Aggregate tok/s is `delta tokens / delta wall`, but
what one request experiences needs the time sequences spent in each phase, so the engine now counts it:

- `unholy_prefill_sequence_seconds_total`, `unholy_decode_sequence_seconds_total`: in the `iterate()` that completes
  a step, that iteration's `dt` (the one `busy_seconds` already adds) times the step's sequences in each phase. The
  phase split is the one `prefill_tokens` / `decode_tokens` already use, and the time is charged at the same
  completion, so with `max_inflight` 2 (submit in one iteration, complete in another) `delta decode_tokens / delta
  decode_sequence_seconds` is still tokens per sequence per second. Waiting requests count toward neither.
- `unholy_first_token_seconds_total` / `unholy_first_tokens_total`: submit() to the first generated token handed to
  the sink, once per request; a request that never delivers a token is not counted.
- Gauges: `unholy_info{model=...} 1`, `unholy_slots`, `unholy_context_tokens`, `unholy_kv_usage_ratio`
  ((total - free) / total pages; cached-unreferenced pages count as free).
- The text is built by `format_metrics()` (`src/server/metrics.hpp`, no device) into a `std::string`; the 2048-byte
  buffer was nearly full. Existing lines keep their names and values.

Changes nothing served: counters under `stats_mu_` and text. `unholy-sched-test` (`metrics_test`) checks the
counters against a fake model with 3 ms steps (326 tok/s per stream with 1 and with 4 sequences, depth 1 and 2) and
the text, including label escaping.

## 2026-11-12 — sampling defaults from generation_config.json (vLLM's --generation-config auto)

The owner saw GLM-5.3-Flash reasoning in Chinese in the son-of-anton harness and in opencode. Nothing in the serving
path had changed: the deployed unholy build (son-of-anton system 333+, since 2026-11-08 19:13), the GLM template and
parser (last change 2026-11-04), maitred's GLM entry and binary, and opencode (1.19.5, config byte-identical) were all
unchanged. What both clients send: no `top_p` and no `temperature` for GLM. The harness's wire request has no `top_p`
field; opencode's built-in per-model defaults match only `glm-4.6` / `glm-4.7`. unholy then used its own defaults,
temperature 1 and **top_p 1**, while the checkpoint's `generation_config.json` says top_p 0.95 and vLLM applies that
file by default (`--generation-config auto`) to the fields a request leaves out. So GLM sampled the full tail. Because
the harness has sent `reasoning_content` back since 2026-11-05 and the template keeps every turn's thinking
(`clear_thinking` false, as upstream), a single drift into Chinese stays in every later prompt of that conversation.

Now `unholy serve` reads `--model DIR/generation_config.json` at start (`server::generation_config_defaults`):
temperature, top_p, top_k, min_p and repetition_penalty where the file sets them become the defaults for requests
that omit them, as in vLLM (max_new_tokens is not read; presence/frequency penalties stay 0). Logged once at start.
A value that is not a number or is out of range stops the server at start instead of failing every request.

- GLM-5.3-Flash (`glm53-flash-exl3-4.05bpw`): temperature 1, **top_p 0.95** (was 1). Requests that state their
  sampling are unchanged.
- DSV4 (`/scratch/dsv4-ve`): temperature 1, top_p 1, the same as before.
- `unholy-engine-batch` keeps the neutral defaults (it builds against older trees too); request files state their
  sampling.

Checked on son-of-anton (CPU only, service untouched): `unholy_server` and serve's main compile; a throwaway test of
the loader on both real model directories, a missing file, nulls / top_k / min_p / repetition_penalty, and four bad
files (string, top_p 1.5, temperature -1, not JSON): all as above. No served A/B yet (needs the GPUs).

## 2026-11-20 — Hy4 flash: the forward at the oracle's noise floor (FP8 release, one card, layer-streamed)

The owner wants Tencent's Hy4 flash in unholy (quality about DSV4-VE / GLM-5.3-Flash, several users at 1M context,
faster), a working version first, evaluated by the owner. Weights: the FP8 release, tencent/Hy4-flash-FP8 @
bd0e136 (`/scratch/models/hy4-flash-fp8`, 287 GB, of which 127 GB are the Engram tables in bf16), so the owner judges
the model and not a quant of it. Routed experts are e4m3 with bf16 128x128 scales (148.6 GB, about DSV4's native
147 GB); the dense weights (fp8 ones dequantized to bf16(w * s) at load, the oracle's arithmetic) about 9-13 GB.

- Oracle: transformers' hy_v4_flash (PR #50903, ManaEstras/transformers@b865850, venv `/work/env/hy4`),
  layer-streamed on one R9700 (`tools/ref/hy4_oracle/run.py`; masks, positions, n-grams built as
  HYV4FlashTextModel does). On the code corpus (BOS 120000): next-token top-1 83.3%, mean NLL 0.677 (GLM 86.0% /
  0.585, DSV4 85.2% / 0.583). Its own floor (bf16 eager attention vs the same math in fp32): mean KL 5.83e-3, top-1
  98.06% at 1024 tokens; 6.11e-2 / 94.59% at 4096, growing with position (5.7e-3 for 0-1k, 3.7e-2 for 1-2k, 1.1e-1
  for 2-3k): transformers' eager path rounds the scores to bf16 before the softmax.
- Engram tables packed as e4m3 codes + one bf16 scale per row (`tools/ref/hy4_engram_pack.py`,
  `/scratch/models/hy4-flash-engram`, 61 GB): exactly the values transformers reads (`_fp8_round_trip` per 96-value
  row). The hash multipliers come from numpy's default_rng and are precomputed into the pack. Rows are read with
  pread (page cache) per step.
- `nn.RMSNorm(eps=None)` on bf16 inputs uses fp32's epsilon (1.19e-7, ATen's opmath type), not bf16's 2^-7 that its
  docstring promises: with 2^-7 the Engram gates came out 2-3x too large (layer 1 rel err 1.09).
- unholy (`model/hy4*`, `kernels/hy4.hip`, `tools/hy4_ref`): iHC, RoPE with bf16-rounded cos / sin, absorbed MLA
  (576-wide key rows: latent + roped key; sinks; bf16 rows, paged for the 12 indexed layers, a 512-row ring per slot for
  the 30 window layers), the compressed indexer (fp32 pooling, 16 heads, 511 groups + the query's own), latent MoE with
  a new grouped e4m3 expert GEMM (gfx11 + gfx12), Engram. Layers in isolation: 5.7e-3 / 3.4e-3 / 2.7e-3 relative error
  (dense + indexed / Engram + MoE / window + MoE). Full model at 1024 tokens (chunks of 512, then 8 decode steps):
  mean KL 5.82e-3, top-1 97.29% vs the oracle (its floor: 5.83e-3, 98.06%); against the fp32 twin 7.0e-3 / 97.97%.
  At 4096 tokens (indexer selecting past 2048): 6.07e-2 / 94.40% against the fp32 twin, the same per-position
  profile as the oracle's own floor; one chunk or four, the same.
- `moe_scatter` sorted each token's picks in 8-entry arrays; Hy4 routes to 16 (K <= 16 now, DSV4 / GLM arithmetic
  unchanged).

Single-card numbers (all 512 experts of a layer on one R9700, no multi-device plan yet, not tuned): ~1000 tok/s
prefill summed over layers, 58-64 ms per decode token. Next: the resident plan over both cards and the APU, then
serving.

## 2026-11-20 — Hy4 flash: decode speed, expert formats (AngelSlim's NVFP4), the owner's gate for a hy4 mode

Owner: no `hy4` llm-mode until speculative decoding and vision work and decode reaches >= 20 tok/s; quantize the experts
rather than the KV, leaning towards an AngelSlim quant.

- Speed (one stream, short context): the dense fp8 linears stay fp8 (the kernels dequantize bf16(w * s), the oracle's
  values) and a few-row e4m3 GEMV replaces the 64-row tile kernel for decode-sized steps (cards ~600 GB/s); MoE
  bookkeeping of steps <= 32 tokens in one launch (moe_dispatch_small now takes 16 picks; DSV4 / GLM unchanged). Served,
  FP8 experts, 1M-token pool: decode 11.3 -> 15.2 tok/s. Resident test: 67 -> 50 ms/token (FP8), 47 ms (NVFP4).
- Expert formats against the oracle (code, 1024 tokens; mean KL / top-1): FP8 release 5.7e-3 / 97.3% (the floor);
  AngelSlim Q4_K_M (in the oracle, `run.py --experts-gguf`) 2.31e-2 / 95.7%; AngelSlim SPARK-4Bit NVFP4 (in unholy,
  `--experts-gguf`) 2.72e-2 / 95.9%; MXFP4 by rounding to nearest (best of two scales, `--mxfp4`) 3.59e-2 / 94.7%.
  AngelSlim's own agentic benchmarks put both within 1-2 points of the full model. Both AngelSlim builds hold the
  release's weights (their Q8_0 dense tensors differ from the FP8 release by 0.54%, Q8_0's noise; both carry an extra
  MTP layer, blk.42, instead of DFly2).
- NVFP4 experts load straight from the GGUF (`Checkpoint::open_gguf`; ggml's NVFP4: e2m1 x unsigned-e4m3 scale per
  16, exact in bf16; split into codes and scales on the device) and run on the e4m3 kernels' structure: 84 GB instead
  of 149 GB, 94% of routing on the cards in the test plan.
- Specs from vLLM's merged Hy4 support (b067b6f) for DFly2 (a stateless block drafter: 5 MLA layers over the KV and
  indexer picks of target layers 25..41, 5 drafts per step) and the vision tower: scratchpad, to be turned into code.

## 2026-11-20 — Hy4 flash: DFly2 speculative decoding, split-key attention for few queries

- DFly2, the checkpoint's 5-layer block drafter, as vLLM's `dfly` (spec from vLLM b067b6f): per request a block of 6
  rows at anchor .. anchor + 5 (the bonus token fused with the target's final hidden state of the last accepted row,
  then 5 mask tokens), 5 dense MLA + SwiGLU layers attending to the KV rows target layer 25 + 4 i holds at the
  positions its indexer picked for that row, plus the block's own rows (causal); then 5 sequential hidden-correction +
  LM-head steps, argmax. Weights (0.85B, fp8 as released) and an extra copy of the embedding table on card 1, its own
  stream; no state of its own. The target keeps per slot what the drafter reads (final hidden rows and indexer picks
  of the last 6 positions) and what a verify chunk overwrites (window ring rows, indexer tails); draft() puts back the
  rejected positions' state and the Engram history before drafting. The drafter's probability of each token is its
  confidence (the checkpoint's confidence head is unused, as in vLLM and SGLang); Hy4 defaults to
  `--spec-min-conf 0.7` (0.3 / 0.5 / 0.85 were slower).
- Checks: greedy decoding with drafts gives the same 200 tokens as without (`unholy-hy4-resident-test --spec`, short
  and 4096-token prompts); one draft call against an independent PyTorch drafter written from the spec
  (`tools/ref/hy4_dfly_check.py` on an `UNHOLY_HY4_DFLY_DUMP`): the same 5 tokens and probabilities, block rows within
  1.1-1.6% (bf16 vs fp32 roundings over 5 layers). Acceptance is low-ish on this model's terse reasoning text: about
  25% of all 5 drafts greedy, first draft 57-75%.
- The attention kernel ran one workgroup per query row: a decode row streamed its 2048 indexer picks (or 512 window
  rows) through one workgroup, 0.9 ms per sparse layer, ~15 ms of a ~60 ms token. Steps of <= 64 query rows now split
  the keys over up to 16 workgroups and merge the partial softmax states (flash-decoding); prefill-sized chunks are
  unchanged (bit-identical logits), decode rows differ at bf16 noise and agree with the oracle as well (98.06% vs
  97.97% top-1 on code, 1k). The drafter's attention uses it too.
- Served (NVFP4 experts, 1M-token pool, 8 slots), one stream: without drafts 19.4-20.2 tok/s (17.1-17.6 before the
  attention change); with drafts 22-28 tok/s on code and prose, ~34 on short reasoning, 26.6 at 131k tokens of context
  (prefill 1268 tok/s); four streams ~12 tok/s each, ~48 aggregate. A 6-row verify step reads 3-4x the expert bytes
  of a 1-row step (more distinct experts; the APU's cold experts 11 -> 32 ms), which is what holds the gain back.

## 2026-11-20 — Hy4 flash: images (preprocessing, the vision tower, M-RoPE)

- Preprocessing bit-exact with transformers' HYV4VL image processor as the checkpoint configures it (18 test images:
  grid, resized pixels and pixel_values identical; `tools/ref/hy4_preprocess_check.py`): smart_resize to multiples of
  32 within [4096, 4194304] pixels, torch's uint8 antialiased bicubic (not PIL's), (x - 127.5) / 127.5 (the
  checkpoint's 0.5 / 0.5, which the reference applies; vLLM's CLIP comments do not), raster 16-pixel patches; each
  image pad of the chat template becomes (gh / 2) * (gw / 2 + 1) pads.
- The tower (`model/hy4_vision`) on the APU, encoding at request parse time as GLM's: patch embedding + the learned
  128 x 128 position table resampled bilinearly as F.interpolate does with the PR's (g + 0.1) / 128 scale factors;
  27 LayerNorm blocks with 72-dim heads (padded to 80 for a WMMA flash attention; the MLP's 4304 padded to 4320 with
  zeros); RMSNorm, the 2 x 2 conv as a GEMM over unfolded cells, GELU, the 1 x 1 conv, a newline row per merged row.
  ~85 ms for a 640 x 480 image.
- LM side: image rows over the pad tokens' embeddings (every iHC stream); the Engram skips pads (as before); M-RoPE's
  three planes from each chunk's image layout (`Chunk::mrope`, computed per step by `mrope_position`): RoPE of the
  attention and the indexer queries, the pooled indexer groups at their first slot's planes, and the DFly2 block's
  positions past the image (shifted by the block's max(rows, cols) - rows * cols).
- Checks against the oracle (`run.py --image`, transformers' processor, tower and get_rope_index) and its fp32 twin
  (`--attn-fp32 --vision-fp32`): positions identical; tower rows 2.20e-2 from the fp32 tower, the reference's bf16
  tower 2.19e-2; text after the image KL 2.1e-2 / top-1 100% against the twin (the reference's bf16 run: 5.0e-2 /
  91.7%). Served with drafts: a synthetic image (shapes and "UNHOLY 42") read correctly, decode 24-29 tok/s after it,
  prefix reuse across requests with the same image.

## 2026-11-20 — Hy4 flash: speed without changing outputs (Engram reads, decoders, placement, sampler)

Found from traces and the first served traffic, all logits bit-identical to before (tools/box/hy4-validate.sh: the
resident test against a baseline build, FP8 and NVFP4 experts, prefill and 64 decode rows: max |diff| 0; DFly2's
drafts and continuation identical):
- Placement: on the owner's traffic only 56% of the expert picks were on the cards (the code profile predicted 82%).
  data/expert_profile_hy4_mixed.txt (half that traffic's histogram, half code) is the default; `--routing-log FILE`
  makes the logged picks of earlier runs half of the placement and adds this run's (every 10 min and at exit).
- Engram: a decode step read 128 rows from the SSD pack on 2 freshly made threads before the cards could start.
  Now a pool of 64 readers, one job per (memory, position, head), memories in layer order, each raising a flag the
  stream waits for before its Engram layer (only layer 1's memory is waited for up front). Uncached reads
  (unholy-hy4-engram-bench --random): decode 3.3 -> 0.53 ms, verify 20.7 -> 2.4 ms, a 2048-token prefill step
  5.4 -> 0.54 s.
- Expert GEMVs: the APU (gfx1151) has no fp8 conversion; its bit decode and a NaN-checking bf16 rounding made the
  GEMV compute-bound. An e4m3 (e2m1) code shifted into an fp16 is the value times 2^-8 (2^-14), exact for every code
  (checked for all of them), the factor folded into the scale; finite-only rounding. unholy-hy4-gemv-bench, 16
  experts x 6 rows (larger than the APU's cache): APU FP8 358 -> 261 us, NVFP4 238 -> 179; card 0 FP8 133 -> 101,
  NVFP4 146 -> 98 (decode-sized: APU FP8 96 -> 39 us, card 0 38 -> 22).
- dense_tiles once per row count (~40 launches per card per step); DFly2's argmax split over 64 blocks (one block
  read the 120k-entry row twice, ~170 us x 5 per draft).
- Sampler (all models): the whole-vocabulary case (temperature only) in one fp32 pass with block sums, 462 ->
  164 us per row; unholy-sampler-test checks it against the exact softmax.
- UNHOLY_HY4_HOST_TIMING=1 (host time per step), UNHOLY_HY4_DFLY_CONF=product (cumulative draft confidence; not
  measured yet).

Resident test: decode 46-48 -> 38-40 ms/token (FP8 and NVFP4 experts), DFly2 on 4k code 35.5 -> 46.3 tok/s. Served
(1M pool, 8 slots, drafts on; code / prose / short reasoning, two rounds): NVFP4 experts 29.5-34.0 / 34.0-34.6 /
49.9-51.2 tok/s (22-28 / 22-28 / ~34 before); FP8 experts (the owner's preference; 54.7% predicted on the cards)
20.8-26.4 / 26.3-29.3 / 32.8-35.4. A step now spends ~12 ms in DFly2's draft (5 LM-head passes on card 1).

## 2026-11-20 — Hy4 flash: fewer, faster kernels per decode step; the draft rule; where the APU's time goes

From served traces (rocprofv3 over tools/box/served-decode.sh): a step was ~60 ms, of which ~17 ms the cards idle
between dependent kernels (~4.7 us each, the GPU's dispatch latency: kernel arguments already in device memory, so
fewer kernels is the only fix), the rest weights, the APU's experts, the draft. Commits 17f513b .. 8799520:
- Few-row WMMA GEMV for every decode-sized linear and expert (fp8, NVFP4, bf16; gfx12 and gfx11 variants, the
  latter exchanging operand halves with permlanex16), used at any row count so a row's result never depends on the
  step's size (drafted == plain greedy stays exact). Its epilogue (Hy4GemvEpilogue) also adds (the routed + shared
  sum), scales rows (the routing weight) and, with two operands, computes the gate and up of the same columns and
  their clamped SwiGLU: a decode-sized expert step is 2 launches instead of 5 (cards and APU).
- One kernel per sublayer boundary (hy4_ihc_fused: the previous output's norm and stream add, the next mix and its
  norm), the mix's 393 KB of fp32 weights read by 24 blocks per token instead of one; each layer's last add deferred
  into the next layer's kernel (not across the cards or into an Engram layer). 31 -> 15 us a boundary.
- The attention's per-head products as a few-row WMMA GEMV per head (hy4_heads_gemv: q read in place, the packed
  query written directly with its rope pairs rotated on the way; the value-up gated in the epilogue): 48 -> 24 and
  60 -> 35 us a layer. q_a + kv_a one linear (weights adjacent at load) and one kernel for both norms and the key
  row's rope; the shared expert's gate + up one linear; the ring backup inside the ring store.
- DFly2's head on a shortlist (one LM-head pass over the 5 uncorrected rows, their top 256, per-step corrections of
  those only): draft 10.3 -> 7.2 ms; the pick over 32 blocks per row: -> 5.5 ms.
- Drafts verified while their cumulative probability (the product of the drafter's) holds: default 0.2 with NVFP4
  experts, 0.4 with fp8 (served means: NVFP4 45.7 vs 44 for each draft >= 0.7; fp8 34.9 at 0.4 vs 31.6 at 0.2).
Tried and dropped: split-K for the few-column-block GEMVs (o_proj's 96 blocks; partials reduced by the last block):
slower at every shape (q_a 14.1 -> 16.1 us, o_proj 119 -> 123); most of a small matrix's time is the launch gap.
Moving the card split (card 1 from layer 22 or 24): the same step time, the APU's work only moves.

Checks: code1024 prefilled in 16-row chunks (every position through the few-row kernels) against the oracle, FP8
experts, KL 5.35e-3 / top-1 97.87% before, 6.84e-3 / 97.97% after (the parallel mix sums and the per-head GEMV round
differently, 1 ulp; the per-head GEMV alone was 4.91e-3 / 98.55%); the fusions after that bit-identical; drafted ==
plain greedy 200 of 200 (FP8, NVFP4). Served (1M pool, 8 slots, drafts on; code / prose / reasoning x 2): NVFP4
experts 45.7 -> 50.2 tok/s mean (49.2 ms a step), FP8 experts 34.9 -> 38.7.

Where a step's time goes now (NVFP4, ~49 ms, ~2.1 tokens): card 0's layers ~17 ms, card 1's ~19, the LM head and
sampling ~2.5, the draft 5.5. Weights at bandwidth are ~25 ms of it; launch gaps ~7 ms. The rest is the APU:
UNHOLY_HY4_REMOTE_STATS shows only 48% (card 1's layers) to 66% (card 0's) of the pairs on the cards for these
prompts (the plan predicted 73%; Hy4 routes 16 of 512 experts per token), and the APU streams ~15 cold experts a layer
at its bandwidth (~185 GB/s, 109 us per matrix call; the bench: 7 experts x 3 rows 49 us), so card 1 waits ~160 us
a layer for it. A placement made from the same prompts' routing (--routing-log, in-sample): 77-82% on the cards, 45.3
ms a step (49.9), 58.2 tok/s mean (53.5); the owner's production log does not fit these prompts (50.5 ms). So the
hot set's fit to the workload is worth ~10%: the next lever is a per-conversation expert cache (swaps within a
layer's slots, the APU holding every expert: 84 GB in NVFP4, fits; fp8's 149 GB does not, it would need two-way
swaps).

## 2026-12-02 — Hy4 flash: fp8 experts on the cards, NVFP4 on the APU

The owner prefers the release's fp8 experts; production serves AngelSlim's NVFP4 for speed (fp8 37.9 vs NVFP4 52.2
tok/s below). The difference is the APU's: fp8 experts are twice NVFP4's size, so fewer fit on the cards and each cold
one the APU streams costs twice the bytes. `--apu-experts-gguf FILE` (serve and unholy-hy4-resident-test) keeps the
release's fp8 for the cards' hot experts and loads only the APU's cold ones from the GGUF. No kernel changed: each
device's layer weights carry their format and the expert dispatch reads it; fp8 and NVFP4 take the same tile rows.
The plan sizes the cards' experts as fp8 and the APU's as NVFP4 (cold experts 64.9 GB, vs 115.3 GB fp8 and 50.3 GB
NVFP4).

Measured with tools/box/hy4-formats.sh (production paused; /work/runs/2026-12-02-hy4-formats), the placement as
production's: data/expert_profile_hy4_mixed.txt plus a copy of production's routing log.
- Served decode, one stream, drafts on, code / prose / reasoning twice each, mean: fp8 37.9 tok/s (draft rule 0.4),
  the hybrid 47.6 (0.4; 45.5 at 0.3, 45.2 at 0.2), NVFP4 52.2 (0.2). Code and prose alone: 33.3 / 40.2 / 45.4. The
  cards took 37.4% / 37.2% / 59.9% of these prompts' routing (the plan predicted 48.4 / 48.4 / 68.1%).
- Accuracy with the expert room serve leaves the cards beside its 1M-token pool (resident test, --card-margin-gb
  11.8; 47% of the routing predicted on the cards for fp8 and the hybrid, 66.5% for NVFP4), mean KL / top-1:
  code1024 against the oracle fp8 7.38e-3 / 97.58%, hybrid 1.90e-2 / 96.12%, NVFP4 2.57e-2 / 95.54%; code4096
  against its fp32 twin 7.00e-2 / 94.03%, 9.05e-2 / 92.64%, 1.44e-1 / 91.40%. With the test's own larger room (64%
  predicted on the cards): hybrid 1.23e-2 / 97.29% and 8.75e-2 / 93.59% (fp8 8.72e-3 / 97.67%, 6.76e-2 / 94.52%;
  NVFP4 2.47e-2 / 95.74%, 1.51e-1 / 91.28%).

So the hybrid keeps three quarters of NVFP4's speed gain (+25% over fp8, -9% against NVFP4) and gives back between a
quarter and two thirds of NVFP4's accuracy loss, depending on how much of the routing lands on the cards. Its quality
follows the cards' share; the per-conversation expert cache (above) would raise both its speed and its fp8 share. The
draft rule stays 0.4 for it: a verify row's cost is set by the cards' fp8 experts and the share left to the APU.
fp8's own KL moves with the placement (7.4e-3 and 8.7e-3 here, 5.1e-3 with 2026-11-21's): the card and APU kernels
round differently and the mean is carried by a few positions (median 2e-5). Which format production serves is the
owner's choice.

## 2026-12-02 — Hy4 flash: a per-conversation expert cache on the cards

With fp8 experts on the cards and NVFP4 on the APU (above), the cards hold 4640 of the 20992 routed experts and take
37-48% of the routing; what is not on them runs in NVFP4 on the APU, slower and less accurate. `--expert-cache N`
(with `--apu-experts-gguf`) lets the cards' fp8 copies follow the conversations being served:
- The APU holds every expert in NVFP4 (83.6 GB instead of 64.9), so a card can drop an expert by its table alone.
  Each card keeps N spare slots (32: 227 MB, out of the hot experts' room); a card's slots serve any of its layers.
- engine/expert_cache.hpp (host-only): a thread reads the routing histograms every 100 ms; an expert's demand is its
  recent picks, halved every 2048 routed tokens, plus the placement profile worth 256 tokens; a candidate replaces the
  card's least-wanted resident when it beats it 1.5 times plus 2 picks, up to 150 swaps a second per card.
- A filler thread per card reads the candidate's four fp8 slices (7.1 MB) from the release with O_DIRECT into a spare
  slot on its own stream. submit() publishes the filled swaps at the start of each card's part of a step, one kernel
  rewriting the layers' expert tables and residency on the card's stream: the steps before it keep the old tables, and
  the victim's slot is free once that step is waited.
- The routing histogram is now kept in two parts, steps of up to 64 tokens (decodes, verify rows) and the rest;
  routing_histogram(), the routing log and the endpoints still sum both. The cache weighs a prefill pick 0.1: counting
  every pick alike, its demand followed each turn's prefill, and an agent session's decode gained nothing (60.7 vs
  61.0 ms a step below).

Checks: unholy-expert-cache-test (CPU: the policy's slot ledger and behaviour; written by Hy4 flash as a son-of-anton
delegate). Churn (tools/box/hy4-cache.sh): the resident test with the cache swapping at its full rate all along
(margin 0, ~2270 swaps a run), against the oracle: code1024 in 16-token chunks KL 1.87e-2 vs 1.94e-2 without the
cache, code4096 in 64-token chunks against its fp32 twin 9.93e-2 vs 9.25e-2, medians equal, no failed fill.

Served (production flags; /work/runs/2026-12-02-hy4-cache), as decode step time (tok/s over tokens per step, so the
drafts' acceptance, which the runs' sampled outputs change, falls out): short prompts with 600-token answers 56.9 ->
51.9 ms (-8.8%); a recorded agent session replayed (tools/box/replay-chat.py, 23 turns to 64k tokens of context, 256
tokens each) 60.7 -> 58.1 ms (-4.3%). The cards took 55% of the decode picks (51-60% a minute) where the load's
placement predicts 48%. A 512-token half-life with 300 swaps a second: 57% on the cards, no faster (52.7 / 58.7 ms),
the swaps' own traffic eating the gain.

## 2026-12-02 — what a Hy4 flash verify step costs (fp8 on the cards, NVFP4 on the APU)

`unholy-curve` now runs Hy4 flash (`--apu-experts-gguf`, `--routing-log`, `--card-margin-gb`, `--expert-cache`).
Steps of K consecutive tokens with logits for every row (a verify step without its drafter), median of 16, the code
ids at 4k and 32k, production's placement (profile plus routing log; --card-margin-gb 11.8 left the cards 4116 hot
experts, 44.6% predicted, a little under serve's 4640 and 48%), the expert cache off:

| K | 4k | 32k |
|---:|---:|---:|
| 1 | 32.6 ms | 33.2 ms |
| 2 | 1.16x | 1.18x |
| 3 | 1.32x | 1.34x |
| 4 | 1.41x | 1.50x |
| 6 | 1.74x | 1.81x |
| 8 | 2.03x | 2.10x |

- Each extra row costs ~5 ms (4.8-5.4), against ~6 ms for DSV4 and ~12.5 ms for GLM (2026-10-29): the APU streaming
  the cold experts the row adds, now in NVFP4. A six-row verify step is 1.74-1.81x a one-row step; with the drafter's
  5.5 ms, drafting pays from about 2 accepted tokens a step, and code and prose run at 2.0-2.3 (reasoning 3.2-3.7).
- Without drafts one stream decodes at 30 tok/s (33 ms a token); served with drafts, 40-45 on code and prose and
  55-65 on short reasoning.
- With the expert cache on, these short probes are no faster (32k: 35.1 ms one row, 60.4 ms six): the cache was still
  swapping during the timed steps (1339 swaps, 55% of the picks on the cards). Its gain shows in longer decodes
  (above); whether a fill's 7 MB copy delays the step's own small transfers on the shared uplink is open.

## 2026-12-02 — Hy4 flash: where a decode step goes, and what a TP2 split of the cards would gain

rocprofv3 traces of `unholy-curve` steps at 32k (production's placement, 48.8% predicted on the cards, cache off;
/work/runs/2026-12-02-hy4-profile, -tp2), per step, under the profiler (36.7 ms one row, 70.7 ms eight):

| | 1 row | 8 rows |
|---|---|---|
| card 0 computing / waiting on the APU / launch gaps | 13.3 / 0.8 / 2.7 ms | 21.6 / 10.2 / 2.8 ms |
| card 1 computing / waiting on the APU / launch gaps | 15.2 / 0.8 / 3.4 ms | 26.4 / 7.3 / 3.7 ms |
| APU computing (NVFP4 experts) | 7.2 ms | 38.5 ms |

The cards take turns (the layer split): each is idle half of every step, one stream or several (all streams' rows
are one step; the micro-batch overlap stays off, 2026-10). At one row the step is the cards reading their weights
once each; the APU hides behind them. With more rows the cards' time grows slowly (each weight still read once) and
the APU's fast (more distinct cold experts): at eight rows it is the critical path.

TP2 (every layer split over both cards, experts spread over both for every layer), checked three ways:
- unholy-allreduce-bench (new): 3072 fp32 per row, 84 dependent exchanges per token through the PEX switch, each
  card's partial in its fine-grained memory and a remote flag, the reader pulling: +9.1 us per exchange at 1 row
  (0.76 ms a token), +15 us at 8 rows (1.26 ms a step), 42-64 us at 64, ~1 ms at 2048 (82-85 ms a prefill step;
  bf16 would halve it). Sums checked. Stream-level flags cost about the same from 8 rows up.
- Expert room: one pool over all layers places as well as two (48.1% vs 48.0% with the same 4640 slots). With the
  KV cache copied to both cards at the 1M-token pool, ~2520 slots fit: 32.9% predicted. Splitting the KV by context
  (pages over the cards, merged softmax partials, a top-2048 merge for the indexer) or a 512k pool keeps ~4700: 48.4%.
- Estimates from the traces: one row ~33 -> ~20-21 ms (1.6x plain decode); a 6-row verify ~60 -> ~45 ms and an
  8-row step ~70 -> ~55 ms (1.3x), the APU then the limit; more streams, more rows, less gain.

## 2026-12-02 — Hy4 TP2, phase A measured: correct, little faster; not for production

Phase A of docs/PLAN-hy4-tp2.md (4643ba5, the 16-head attention instantiation after it) on the box
(/work/runs/2026-12-02-hy4-tp2-a, -b; tools/box/hy4-tp2.sh):
- Correct. Without --tp2 the hybrid's code1024 run gives the same KL line as before TP2 (1.234e-02 / 97.29%, every
  digit). With it: code1024 1.285e-2 / 97.38% (512-token chunks), 1.281e-2 / 97.29% (16-token chunks); code4096
  against the fp32 twin 1.015e-1 / 93.52% (the layer split, similar placement: 8.75e-2 / 93.59%); the cards' streams
  bit-identical every step (UNHOLY_HY4_TP2_CHECK); DFly2 drafted == plain greedy 200 of 200.
- Little faster. unholy-curve at 32k (production's placement, margin 9.7): 1 token 33.1 -> 29.3 ms, 2 tokens 38.7 ->
  36.5, 4 / 6 / 8 tokens unchanged (48.2 / 58.4 / 67.5 -> 48.7 / 58.3 / 67.5); prefill 1020 -> 847 tok/s; the host's
  submit 2.0 -> 4.2 ms a step.
- Why (rocprofv3, 8k): each card now runs every layer's kernels, 1450 a step instead of ~600, and most are
  latency-bound, so halving them does not halve their time (the fp8 GEMVs 59 -> 31 us a call, 12.2 ms over both cards
  before, 7.0 ms on each now); the replicated work (hyper-connection mixes, routing and dispatch, the indexer) runs on
  both; the 16-head attention takes 139 us a call against 60 us for 32 heads (half the threads stream the same keys);
  the exchanges' waits are 3.3-4.3 ms a step. At eight rows the APU computes 35.8 ms of NVFP4 experts a step and the
  cards wait for it (15-17 ms in tp_reduce, 11-13 ms on its flags): TP2 cannot help multi-row steps, which is what
  verify steps and several agents at once make.
So --tp2 stays off. The layer split is unchanged by the TP2 code (checked bit for bit). What bounds the steps the owner
runs most (several streams, drafts) is the APU's cold experts; for one row, the launches. Either would have to move
before TP2 could pay: fewer, fused kernels (the all-reduce folded into its neighbours, a 16-head attention that shares
the key stream), and less work on the APU.

## 2026-12-18 — DeepSeek-V4-Flash and GLM-5.3-Flash leave main

The owner asked to reduce unholy to the two models in use, since the others can be restored from git. The tag
`deepseek-glm-final` (b55eef5) keeps them; `tools/retired.sh` builds it (its flake pins the toolchain), checks it out,
or copies their weights back from son-of-anton's cold storage (/cold, anton's tank/son-of-anton; SHA-256 of every file
checked on both ends before the /scratch copies went). 0a2f0fe deleted their code, tools, data and docs (~29,600 lines)
and the kernels only they used; the kept kernels lost the branches only they took. No behaviour change: 476 kernels
compile to the same instructions, Hy4 flash's and NemoChonk Nano's logits are bit-identical to b55eef5's (Hy4: fp8 and
NVFP4 experts, decode probe and code1024; NemoChonk: code1024, the two-image case, MTP drafts), and both units'
command lines serve (/work/runs/2026-12-18-retire-check).

## 2026-12-18 — A persistent prefix store

The owner's ask (with the son-of-anton harness's design note on resuming sessions): prefixes should survive restarts,
llm-mode switches and deploys, on a finite disk with entries aged out after about a month; RAM snapshots can go to disk
at the end of a session. The old disk tier could not do this: it spilled snapshots only, into a file truncated at
every start, and a snapshot is useless without its KV pages, which lived only in VRAM.

What it is (engine/prefix_store.hpp, engine.cpp): as a request finishes, its pages up to its deepest saved boundary
(and the snapshot there, and the one at its prompt's end) are written by the I/O thread, one file per page / snapshot
named by the chained page hash the prefix cache uses; pages already stored are only touched (a file's mtime is its last
use). A request's match runs over the pool, the RAM snapshots and the store together; what only the store has is read
back into pool pages and a RAM slot while the request waits and the others run. Each page record carries its chain
(hash, parent, index) and its tokens' keys, each snapshot a second hash of its boundary's tokens, both a payload
checksum: a record that is not exactly what was asked for is removed and that prefix recomputed. The model copies its
pages (StepModel::copy_pages) on its own streams beside the steps (only full cache pages, or pages no step reads yet).
Decided with the owner: entries keyed by the checkpoint, the cache layout and the flags that change cached values (Hy4's
expert formats), not by the build or the expert placement (their differences are at the noise level); 150 GB per
instance, least recently used first; 30 days unused, gone. It replaces the spill file. With the store, a prefill save
supersedes the same request's previous one, and a RAM snapshot that loses nothing (superseded, or stored) is dropped
first, otherwise the least recently used.

Checked:
- unholy-sched-test (fake model whose restores check the pages they continue over): workloads with 2-3 RAM snapshots
  (7x the cached tokens of RAM alone, same outputs), a fresh engine and model resuming from the store, another key
  reading nothing, a damaged record recomputed and removed, age and budget sweeps, reads that do not block others,
  aborts while loading, a 32k prompt's followers resuming at 32768 with 2 RAM snapshots, requests running at shutdown.
- NemoChonk Nano (unholy-nemochonk-test --roundtrip: pages and snapshot copied out and into another slot's pages):
  bit-identical at 1032 tokens. At 4096 the copies are as close as two identical runs are to each other: NemoChonk is
  not deterministic past 2048 positions (KL ~5e-3 between identical runs, each as close to the oracle): its top-k's
  order (next entry); below 2048 every run is bit-identical, also in a reused slot.
- Served (tools/box/store-check.sh, drafts off): Hy4 flash's turns resumed from disk after a restart are bit-identical to
  the same turns resumed from memory and to them computed (49k-token prompt: 1.65 s to the first token from disk, 0.7 GB
  read, against 49 s); NemoChonk Nano resumed a 48k-token prompt from disk in 0.82 s against 36 s.

## 2026-12-18 — NemoChonk's top-k at memory speed: long contexts 5.5x faster to prefill, and deterministic

Served, prompts over 100k (two thirds of the requests) took 22-56 s to the first token for a median 6-10k new tokens
and decoded at ~10 tok/s against 27 below 100k, with the same draft acceptance. A kernel trace of a 400k-token prompt
(docs/bench/perf-nemochonk-depth-2026-12-18.txt): the indexer's top-k was 15.8 of a 4096-token step's 18.5 s at 405k
and 10.7 of a decode step's 65 ms. It ran one 256-thread workgroup per row: four 8-bit radix passes, the keys above and
the ties at the k-th, six reads of the row, each thread one 4-byte score a turn and then an LDS atomic: ~20 GB/s, the
memory's latency over a few loads in flight. A long prefill step also stalls every decode sharing it: the slow decode
above.

Now (kernels/nemochonk.hip, topk_kernel): a 12-bit histogram pass; the k-th's bin and the count above it by a block
scan; a second pass writing the keys above that bin straight to the output in index order (an ordered compaction:
per-thread counts, one block scan per 4096-key tile) and the bin's own keys with their positions to LDS (up to 3072;
a bin that does not fit takes its passes over the row instead); the k-th within the bin by two 10-bit passes over LDS,
then its picks in index order (ties at the k-th by lowest index, as before). Each thread reads 16 consecutive scores a
turn with four 16-byte loads. Same selection; unholy-nc-indexer-test (new) checks it against a CPU selection at 32k to
400k with 1 / 4 / 64 rows, and with repeated keys (--distinct: all 400k equal, ~8k ties at the k-th, bins past LDS;
rows just past 2048): 29.2 -> 1.09 ms for 64 rows at 400k (~190 GB/s over the two passes), 1.16 -> 0.19 ms for one.

The picks also come in a fixed order now: the old kernel's order depended on which wave's atomic came first, and the
sparse attention sums in list order, so two identical computations past 2048 positions differed at KL ~5e-3. Now
bit-identical (--roundtrip 2048 on code4096: 0 of 537M logits differ). Against the oracle at 4096: KL 5.10e-3, top-1
98.07% (before 5.3-6.4e-3 between runs). The prefix store keeps its key: values move at the noise level.

Results, 4096-token steps: at 405k 18.5 -> 3.34 s (221 -> 1226 tok/s), at 127k ~4.8 -> 2.46 s; decode at 409k 66.6
-> 57.7 ms (54.6 at 32k). Drafted at 128k: 84 ms a step with four rows and three draft passes, the continuation equal
to the plain one. Not done: several workgroups per row for decode's few rows (the retired engines' topk_bf16_batch did:
0.19 ms x 8 layers is ~1.5 ms of a step); the scores written and read back once more than a fused kernel would.

## 2026-12-18 — NemoChonk's MXFP8 linears in fp8 for decode

The attention, shared-expert, dense-MLP, indexer-query and MTP linears are MXFP8 in the reference: bf16 masters rounded
at load to e4m3 x a power-of-two scale per 32, and stored as those bf16 values, 2.6 GB of the ~9.4 a decode token reads
(the bf16 GEMVs ran at ~198 GB/s, the memory's practical ~212: decode is bytes). Now each is also packed after the
rounding (nc_mxfp8_pack) as e4m3 codes [N][K] and the scales' f32 exponent bytes [N][K / 32]; loading refuses to go on
if any code x scale is not exactly its bf16 weight. kernels::gemv_mxfp8 is gemv_bf16 with another weight loader
(bf16_cols takes the loader as a template parameter: Bf16Weights, Mxfp8Weights): a lane's 16 weights of a 512-step lie
in one 32-block, so one 16-byte load of codes and one scale byte, decoded by e4m3x4_scaled to exactly the f32 values
gemv_bf16 reads, then the same FMA chain and wave sum. Outputs bit-identical (unholy-nc-mxfp8-test, every MXFP8 shape
at 1 / 2 / 4 / 8 rows; the oracle comparison at code4096 identical to the digit; drafts accepted in the same pattern).
Prefill keeps the bf16 copies (its GEMMs are compute-bound; +1.3 GB, 59.2 GB of weights). UNHOLY_NC_BF16_LINEARS=1
loads without the fp8 copies.

GEMVs, one row from DRAM: dense w1 345 -> 185 us, w2 482 -> 261 (two columns a wave: slower at 1 row, faster for w2
at 4-8 rows, 1.28x -> 1.60x; four: much slower; one stays). Decode at 32k: 54.2 -> 48.4 ms plain (18.4 -> 20.7
tok/s); drafted 35.6 -> 38.8 tok/s at the same 2.91 tokens a step.

A drafted step (tools/box/kernel-steps.py on a trace of --spec 64 at 32k, before this change): 83 ms against 56.5
plain: +14.5 ms in the bf16 GEMVs (~5 the three draft passes, ~9 the four rows: 198 -> ~160 GB/s), +9.2 in the routed
experts (four rows' distinct experts), ~2 in attention and the rest.

Several agents at once: a request decoding beside another's prefill deep in a long context gets one step per prefill
step (tools/box/decode-during-prefill.py, B adding ~12k tokens on a cached 238k prefix): 1.3 tok/s with 4096-token
steps (longest wait 2.8 s), 2.0 with --long-prefill-token-threshold 1024 (0.9 s), B's prefill 17% slower. The cap
stays off: it cannot keep a decoder going there (even 1024 tokens at that depth take ~0.9 s); that would take
decode-only steps between prefill steps, a share of the APU's time taken from the prefill, a policy for the owner.

## 2026-12-18 — Decode-only steps beside long prefill steps (--decode-share, default 1/3)

vLLM's scheduler (and unholy's until now) puts every decode in each step first and fills the rest of the token budget
with prefill chunks: a decoder gets one token per prefill step. On a datacenter GPU a step of a few thousand tokens
takes well under 100 ms; on the APU, deep in a long context, a NemoChonk step takes ~3 s and even 1024 tokens ~0.9 s,
so capping the prefill (the entry above) cannot keep a decoder going. With several agents, one agent's long turn
stalled the others for its whole prefill (before the top-k fix, ~1 minute at 300k+).

Now (EngineConfig::decode_share, --decode-share F, default 1/3 on the command line, 0 in the library): while requests
decode beside prefills, the engine counts the time of prefill steps of at least decode_share_min_s (0.25 s) and of the
decode-only steps it gives the decoders; a step leaves the prefills out while the decode time is below F / (1 - F) of
the prefill time, and the counts start over when the two stop competing. Decodes still ride in every prefill step.
With two steps in flight (Hy4), a prefill step counts when it was submitted while they competed (only one of two can
carry a decoder), and during a decode turn no prefill is submitted while the decoders' step is in flight.

Checked: unholy-sched-test, a mode with the share always on (no minimum step time) over every configuration: outputs
equal to the reference simulation; a timing case (fake steps of 1 ms + 20 us a token, A decoding while B's 12k prompt
prefills) at 1 and 2 steps in flight: 0.31 / 0.32 of B's prefill time went to A at 1/3, 0.47 / 0.48 at 1/2 (B's last
step's share goes unused when B finishes). Served, NemoChonk (tools/box/decode-during-prefill.py, the unit's flags, B
adding ~11-13k tokens on a cached 238k prefix): A 1.0 tok/s while B prefilled at 0, 10.7 at 1/3, 13.4 at 1/2; B's
prefill 1362 / 872 / 637 tok/s (first token after 8.5 / 12.7 / 20.1 s). A's longest wait stays one prefill step
(~2.8 s at that depth); the share goes between steps. Hy4 gets the same default: checked on the CPU only so far (the
cards were radiance's).


## 2026-12-24 — Hy4.1 indexer top-k at memory speed (prefill at depth +1.6%)

The indexer's per-query top-511 over the pooled groups read each score row four times through glm_topk's segment
radix (four 8-bit passes with shared atomics, then a merge) and idx_scores_kernel staged the same 64-key pooled tile
for every 8 queries. Both were depth-dependent and grew linearly with the context.

Now `hy4_topk` (kernels/hy4.hip) does what NemoChonk's topk_kernel does: one 12-bit histogram pass over the row's
valid scores [0, pos/4), an ordered compaction of the keys above the k-th's bin, two 10-bit radix passes over the
bin (LDS candidates when they fit, re-reading the row otherwise), then a bitonic sort of the <= k picks. It
reproduces glm_topk's order (value descending, lowest group on ties, -1 padded) exactly. idx_scores_kernel keeps one
block per 64-key tile and loops over the queries, with gridDim.y = min(cdiv(n,8), max(1, cdiv(256, tiles))) so
shallow chunks still have enough blocks to fill the cards.

Checked: unholy-hy4-topk-test (new; tools/kernel_test/hy4_topk.hip) against glm_topk at ld 16384..524288, ties and
not, own from 13 to ld-1: 0 of 32704 entries differ in every case; 2.43x (16k), 3.71x (65k), 4.08x (131k), 3.23x
(524k) faster (0.142 -> 0.058, 0.416 -> 0.112, 0.757 -> 0.186, 2.864 -> 0.887 ms per 64-row call). The first GPU run
caught a bug in the fallback for a bin larger than the LDS cap (it compared key >> 20 against the 22-bit threshold);
fixed. A CPU emulation of the kernel then matched the reference over signed, tied and zero rows.

Prefill A/B on son-of-anton (unholy-curve, Hy4.1 flash, fp8 experts, chunk 4096, base 8a22c978 against the same
tree plus this change; docs/bench/perf-hy41-indexer-2026-12-24.txt):
- 262k: 211.5 -> 211.3 s; the final chunk 2701 -> 2584 ms; decode logits at 32k/131k/262k (24 rows) max |diff| 0
  (identical, not just KL-equal).
- 524k: 443.8 -> 436.8 s, 1181 -> 1200 tok/s (+1.6%); deep chunks 2.9-5.4% shorter (e.g. 426k: 3590 -> 3395 ms).
  Decode unchanged within noise; placement identical.
The per-chunk saving scales with depth as the top-k call does (about 0.3 ms at 65k, 0.57 ms at 131k per 64-row
call, over 6 sparse layers x 64 blocks per card), so the depth gain is real but modest: the top-k was about
290 ms of a 3.5 s deep chunk per card, not the whole of its 1.1 s depth growth. The rest is idx_scores compute and
the attention/KV traffic; profile a deep chunk before the next prefill attempt.

## 2026-12-24 — Hy4.1 grouped expert GEMM at 128 rows / 64-K slabs (+15.6% prefill, +20% with production flags)

A rocprofv3 kernel trace of the 32k prefill curve (after the indexer top-k change) put the APU's fp8_grouped_kernel
at 2036 ms of a ~2.3 s chunk (82 calls for 41 layers x 2 GEMMs, 24.8 ms each): the largest kernel in the model. Its
tiles were 64 rows with 32-K slabs, no prefetch, and cooperative dequantization of a 128-column weight slab by all
threads. mx_moe.hip's gemm (the mxfp4 fast path) uses 128-row tiles and 64-K slabs with the next slab loaded into
registers while the WMMAs run; this port does the same for both fp8 and NVFP4 grouped GEMMs:

- Tiles up to kMoeTileRows (128) rows (hy4_expert_tile_rows returns 128 for non-mx prefill; moe_dispatch already
  supported it, and the scratch/remote tile arrays are sized from P / kHy4TileRows so they hold enough).
- KS = 64 (one fp8 128x128 scale block, or 4 NVFP4 16-value groups per column per slab), sA/sW 128 x 72 uint16
  each (37 KB LDS), next slab's A and W loads into registers before the WMMAs; lds_barrier() for the two LDS
  barriers so the gfx12 barrier does not wait for those outstanding global loads (dev.hip.hpp's note).
- Each thread handles column tid & 127, half tid >> 7 of the K slab: fp8 32 codes (two uint4) and one scale;
  NVFP4 one uint4 (two 16-value groups) and two scale bytes. Dequantization uses e4m3x4_scaled and e2m1x8_scaled
  (NVFP4's e4m3 scale x e2m1 products are exact in bf16), rounded with f32_to_bf16 as the oracle does.
- 8 WMMA row fragments with `i < mtiles` instead of 4 fixed, same k order 0,16,...,K-16 and same per-element math.
- Dense fp8 linears (64-row tiles) run through the same kernel with mtiles = 4.

Checked (unholy-curve, base dc0808c, logs in /work/runs/2026-12-24-hy41-grouped-gemm-ab and -prod-ab):
- fp8 experts, ctx 131072, probes 32768/131072: 102.9 -> 89.0 s (1274 -> 1473 tok/s, +15.6%); per chunk 32k
  2312 -> 2151 ms (-7.0%), 65k 3110 -> 2713 (-12.8%), 98k 3157 -> 2756 (-12.7%), 131k 2449 -> 2236 (-8.7%).
  Decode logits (16 rows) max |diff| 0: bit-identical.
- production flags (--apu-experts-gguf SPARK-4Bit --expert-cache 32 --routing-log), ctx 131072: 100.8 -> 84.0 s
  (1300 -> 1561 tok/s, +20.1%); per chunk -9.5%, -15.9%, -19.0%, -12.5%. With the expert cache, logits are not
  comparable run to run (two runs of the same binary differed by KL 7.2e-3, top-1 93.75%: swaps depend on
  timing); without the cache, NVFP4 at ctx 32768 dropped 25.5 -> 21.1 s (+21%) and was bit-identical (max |diff| 0).
- To verify the check caught real placement churn and not a kernel bug, both repeats were run: same binary with
  the cache differed, NVFP4 without the cache matched exactly on both builds.

Profiled after the change the next targets are the cards' dense bf16 GEMMs (bf16_kernel, ~850 ms per card per
32k chunk) and the separate swiglu_clamp/scale_rows kernels (285 ms of the APU's chunk).

## 2026-12-24 — Hy4.1 dense bf16 GEMM at 128 rows / 64-K slabs (+22.5% prefill, +24.6% with production flags)

After the grouped expert GEMM and indexer top-k changes, a rocprofv3 kernel trace of the 32k curve showed the cards'
dense bf16 GEMMs (bf16_kernel, 227 calls per chunk) at 854 ms on card 0 and 826 ms on card 1, the largest kernel on
the cards. It shared the old grouped kernel's shape: 64-row x 128-column tiles, KS=32, no prefetch, cooperative
loads. Each 64-row tile re-reads the whole weight matrix; with 128-row tiles the weight traffic halves.

bf16_kernel (kernels/gemm_wmma.hip) now uses BM = 128, KS = 64 with the next slab's A and W loads in registers during
the WMMAs and lds_barrier for the two LDS barriers (the gfx12 barrier no longer waits on those loads), one thread per
column-half of the slab (thread tid: column tid & 127, half tid >> 7, 4 uint4 each), and 8 WMMA row fragments with
i < mtiles. K % 32 shapes are zero-padded in the last slab (adding zero products leaves the fp32 accumulator
unchanged). Same k order and per-element arithmetic as before. The skinny M <= 64 path is unchanged.

Checked (unholy-curve, base 58663af; docs/bench/perf-hy41-bf16-gemm-2026-12-24.txt):
- fp8 experts at 131k, probes 32768/131072: 89.0 -> 72.7 s (1473 -> 1804 tok/s, +22.5%); chunks 32k 2129 -> 1681
  ms (-21.0%), 65k 2669 -> 2197 (-17.7%), 98k 2764 -> 2243 (-18.9%), 131k 2236 -> 1785 (-20.2%).
  Decode logits (16 rows) max |diff| 0: bit-identical.
- production flags (APU NVFP4 + expert cache 32 + routing log) at 131k: 84.2 -> 67.5 s (1557 -> 1940 tok/s,
  +24.6%); chunks -21.1%, -25.0%, -15.0%, -20.1%.

## 2026-12-24 — Hy4.1 expert epilogues vectorized and bounded to their own rows (+3.0%, +5.1% prod)

After the GEMM tiling changes, a 32k rocprofv3 trace still had swiglu_clamp at 227 ms + scale_rows 58 ms on the APU
and moe_sum 124/127 + swiglu 23/25 + scale 11/14 ms per card. All four kernels were scalar bf16 per element, and the
SwiGLU kernels ran over all P pair rows on both sides: on a card only [0, remote0) are local and on the APU only
[remote0, P) are remote, so SwiGLU computed 1.6x-2.6x the rows that have data (scale_rows already took the bounds).

- swiglu_clamp_kernel, swiglu_clamp2_kernel, scale_rows_kernel and moe_sum_kernel now process 8 columns per thread
  with uint4 loads and stores (moe_sum's remote add uses two float4 loads; its pidx order is unchanged), with the
  same per-element arithmetic, rounding and fp32 accumulation order. Host wrappers require dim/I % 8 and size the
  grid by the vector count.
- hy4_swiglu_clamp / hy4_swiglu_clamp2 take r0_dev/r1_dev like hy4_scale_rows; hy4_experts_dev passes its existing
  row0_dev/row1_dev. The card side computes [0, remote0) and the APU [remote0, P).

Checked (unholy-curve, base bc1dce7; docs/bench/perf-hy41-epilogue-2026-12-24.txt):
- fp8 experts at 131k, probes 32768/131072: 72.7 -> 70.5 s (1804 -> 1859 tok/s, +3.0%); chunks -2.7% to -3.4%.
  Decode logits (16 rows) max |diff| 0: bit-identical.
- production flags (APU NVFP4 + cache 32 + routing log): 68.2 -> 64.9 s (1921 -> 2020 tok/s, +5.1%).

## 2026-12-24 — Hy4.1 attention LDS transpose without the 32-way bank conflict (+11.3% prefill)

The 32k curve trace after the epilogue changes had mla_attn_kernel<32> at 302 ms and <64> at 225 ms per card per
chunk: the largest kernels on the cards. In the key staging loop every thread stored its uint4 key chunk into sK
and then wrote the 8 bf16 values transposed into sVt[d0 + j][key] as scalar stores. With sVt [512][KB + 8] = stride
24 uint16 (required for 16-byte row alignment on the WMMA fragment loads) and lanes stepping d0 by 8, the address
stride between lanes is 8 * 24 * 2 = 384 bytes = 96 words = 0 mod 32: all 32 lanes of a warp hit one LDS bank on
each of the 8 scalar stores (32-way conflict, ~8k LDS cycles per 16-key tile, matching the ~10.9k cycles/tile
block time).

mla_attn_kernel now stages sK only, then transposes sK -> sVt in a second pass with lanes across keys (dim = u / KB,
key = u % KB; 16 keys spread over 8 banks, 2-way conflicts). The transpose runs before the score block; the existing
post-score __syncthreads orders it before P V reads sVt (no extra barrier).

Checked (unholy-curve, base b3498c1; docs/bench/perf-hy41-attn-transpose-2026-12-24.txt):
- ctx 131072, fp8 experts: 70.4 -> 63.2 s (1861 -> 2072 tok/s, +11.3%); chunks -10.5% to -12.8%.
- ctx 32768 with --out: 17.1 -> 15.5 s; decode logits (8 rows) max |diff| 0: bit-identical.
  Decode timings unchanged within noise; the draft's MLA attention uses the same kernel and should gain too.
