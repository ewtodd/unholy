# PLAN: NemoChonk Nano (Mistral 5 Nano Preview) on the Strix Halo alone

Owner, 2026-12-17: "need to get this going. strix only perhaps?" for
`mistralai/NemoChonk-Nano-95B-A7B-Preview` (released 2026-12-16; 95.2B total, 6.7B active; text + image in; 1M
context; reasoning effort low / high / max). Mistral's own numbers: AA Intelligence Index 35.7 (Qwen3.8-Flash-Next
28.2, Qwen4 35B A3B 24.7), AIME25 94.2, coding-agent index 31.1 against GLM-5.3-Flash's 36.8.

Weights: `son-of-anton:/scratch/models/nemochonk-nano-95b-a7b-preview` (revision 9cd610c, 63.3 GB, sha256 of the
four shards and tekken.json checked against the hub). The only implementation is Mistral's vLLM fork
(github.com/mistral/Mistral5-NemoChonk-Preview, `vllm/models/nemotron_shortcut/nvidia/`): NVIDIA only (FlashInfer,
CuTe DSL, FLA / Triton). No llama.cpp, transformers or ROCm support exists yet.

## The model

72 sublayers in Mistral's consolidated format (`layers.0..71`), pattern
`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`; a block is one mixer (`M` or `*`) and
at most one feed-forward after it (`-` or `E`), so 40 blocks:

| block | count | what |
|---|---:|---|
| GDP (`M`) | 8 | gated DeltaProduct linear attention: 24 heads, key 128, value 64, 3 Householder steps per token, short conv (4) on q / k / v, softplus decay (A_log, dt_bias), sigmoid beta per step, L2-normed q / k, gated RMSNorm (silu gate, `wo_gate`) then `wo`. bf16. |
| GDP + dense MLP (`M-`) | 4 | the first two and last two blocks; squared ReLU, 3072 -> 12288 -> 3072 |
| GDP + shortcut MoE (`ME`) | 20 | a latent MoE whose routed branch reads the block's input (before the mixer writes), its shared expert after |
| attention + shortcut MoE (`*E`) | 8 | NoPE MQA (16 heads x 256, one KV head) with DSA-style sparse selection: an indexer (4 heads x 128, LayerNorms with bias, fp8) picks the top 2048 keys; fp8 KV cache |

- Wide residual: 3 streams of 3072. A branch reads `RMSNorm(sum_k sigmoid(read_k) X_k)` and writes
  `X_k <- r_k X_k + 2 sigmoid(write_k) U` (r_k = 1 - 0.1 sigmoid(-retention_k)). Readout before the final norm the
  same way. Much simpler than the hyper-connections of DSV4 / Hy4.
- Latent MoE: 512 routed experts, top 10, one shared expert (3072 -> 4096 -> 3072, squared ReLU). Routed: router
  on the block input (sigmoid scores with a selection bias, renormalized, x 3.16), `routed_expert_down_proj`
  3072 -> 768, the experts on the 768-wide latent (768 -> 4096 -> 768, squared ReLU; params.json also names a tanh
  clamp, scale 16, to place in N1), RMSNorm(768), `routed_expert_up_proj` 768 -> 3072.
- MTP: one block (attention + MoE, plain residual) applied 3 deep; the reference serves 3 speculative tokens.
- Vision: 30-layer Pixtral-style encoder (2048 wide, patch 14, 2x2 patch merge, 1540 px), adapter to 3072.
- Tokenizer: tekken (`tekken.json`, ~262k), Mistral's v15 chat format with reasoning and tool calls.

### Formats (tools/ref/nemochonk_formats.py, run on the box)

| tensors | stored | the reference serves | unholy |
|---|---|---|---|
| routed experts | MXFP4 (e2m1 nibbles, e8m0 scale per 32) | MXFP4 x MXFP8 activations | MXFP4, as stored |
| attention q / k / v / o, indexer q, shared experts, dense MLPs, `mtp_linear` | bf16 + power-of-two `qscale_weight` per 1x32 | MXFP8 (e4m3(w / s) x s) x MXFP8 activations | MXFP8 at load: exact w.r.t. the reference |
| GDP projections, latent up / down, router, embedding, LM head, vision | bf16, no scale | bf16 | bf16 |

The scaled weights are the unrounded masters (only ~5% of w / s land on an e4m3 code), so the rounding at load is
the reference's own. The unscaled ones are true bf16: an fp8 copy would cost ~3% relative error per tensor, an
accuracy trade for the owner, measured before it is offered.

## Where: the APU alone

It fits in the Strix Halo's memory at the release's precision, no SSD streaming (the obstacle of
docs/PLAN-strix-only.md):

| part | GB |
|---|---:|
| routed experts (+ MTP's) | 47.9 + 1.7 |
| GDP projections (bf16) | 3.95 |
| MXFP8 dense (attention, shared experts, MLPs) | 1.3 |
| latent projections, routers, norms | 0.35 |
| embedding + LM head (bf16) | 3.2 |
| vision | 3.35 |
| **weights** | **~62** |
| KV: 8 layers x (K + V 256 fp8 + indexer key) + MTP layer, ~6.5 KB / token | 6.5 per 1M tokens |
| GDP state per sequence (32 x 24 x 64 x 128 fp32, + conv) | 0.03 |

~70 GB at a 1M-token pool, against the ~110 GB unholy can have beside radiance: ~20 GB less than gufo-deepseek
holds in `dual` today. Prefix snapshots are small (the GDP state plus nothing else per prefix: ~28 MB).

Decode bytes per token: routed experts 0.94 GB (280 picks x 3.34 MB), GDP 3.95, MXFP8 dense 1.3, LM head 1.61, rest
0.35: **~8.1 GB, ~26 tok/s ceiling at 212 GB/s**, ~20 expected plain. With MTP-3 (verify of 4 rows: the dense bytes
once, ~2.5x the experts; drafts through a shortlist head, as Hy4's DFly2) ~35-45 tok/s. GDP and the head in fp8
would take ~2.8 GB off (~33 plain), only if the owner wants that trade.

Prefill target: **~2000 tok/s** to ~128k context (owner, 2026-12-17: Qwen3.8-Flash-Next, 6B active and also a
gated-delta hybrid, prefills about that fast in gufo on this APU). Compute per prompt token is ~10.2 GFLOP, not the
13.4 first written here: the embedding is a lookup and the LM head runs on the last position only. Of it, routed
experts 3.5 GFLOP (MXFP4; unholy's APU kernel measured 18.8 TFLOPS at 28 rows per expert after the 2026-11-03 fix,
gufo's 20-24 served) and dense 6.7 GFLOP (bf16 GDP projections; MXFP8 converted exactly to bf16, as e4m3 fits it,
since gfx11 has no fp8 WMMA; M = the chunk's tokens, ~30 TFLOPS of the 59 peak is a fair aim): ~0.17 + ~0.22 ms. The
GDP recurrence (3 steps a token, chunked) ~0.2 GFLOP, attention over 2048 selected keys ~0.5: ~0.05 ms. ~0.45 ms a
token, ~2200 tok/s. What can hold it back: rows per expert (a 2048-token chunk gives ~40; 4096-8192 chunks help),
the chunked GDP kernel's latency, and the indexer, which grows with the context (8 layers x 4 heads x 128 x 2 FLOP a
key: 1 GFLOP a token at 128k, ~8.6 at 1M, so a 1M-token prefill averages ~1500). gufo-deepseek (V4.1 IQ1_M, today's
`dual` occupant) does ~950-1100 prefill, ~28-31 decode.

The alternative, for the record: on the two R9700s the whole model nearly fits (dense on the cards, ~50 GB of
expert room), ~3x the decode, but the cards are radiance's. The model code stays placement-agnostic so that remains
open.

## What unholy has, and what is new

Reused: safetensors loader; the APU's MXFP4 expert GEMM / GEMV (DSV4 native) and few-row WMMA GEMVs (fp8, bf16;
Hy4); bf16 GEMM on the APU (vision); sampler; server, snapshots (RAM + disk tier), speculative-decoding plumbing
(DFly2 / MTP), vision preprocessing structure.

New:
1. **GDP**: decode recurrence (state 64 x 128 per head, 3 delta steps a token, verify rows keep a state per draft)
   and a chunked prefill (WY / chunkwise form over the 3 x T keys), the short conv with its state, the gated
   RMSNorm. The largest new piece.
2. **SDSA on gfx1151**: the indexer (fp8 keys, top-2048) and MQA NoPE attention over the selected rows (head 256);
   the gfx12 DSA kernels are donors for structure only (gfx11 WMMA differs).
3. **MXFP8 dense** on the APU: decode via the fp8 GEMV with 1x32 power-of-two scales; prefill via fp16 WMMA on
   exactly converted e4m3 (activations rounded to MXFP8 the reference's way, exact in fp16).
4. Wide residual, latent MoE glue (relu^2 with the tanh clamp instead of a GLU), router.
5. One-device plan: everything on the APU; no transport.
6. Tekken tokenizer and the v15 chat format (reasoning effort, `[THINK]`, tool calls), checked token for token
   against mistral-common.
7. MTP-3 drafts; vision tower and its rows.

## Oracle

A plain-PyTorch reference written from the fork's modules (model.py, gdp.py's recurrence, moe, sdsa, mtp) with the
reference's numerics: MXFP8 weights and activations where it uses them, bf16 elsewhere, the GDP recurrence in fp32
as the fork's tests state it. It runs layer-streamed on the box's CPU (or a GPU when free), dumps logits and per-layer
streams for code1024 / code4096, plus an fp32 twin for its noise floor. Self-checks, since no NVIDIA run exists
here: greedy continuations make sense, GSM8K-chat on a handful, and the fork's own GDP recurrence test as an
equation-level check.

## Oracle results (2026-12-17, son-of-anton CPU, `/work/data/nemochonk/oracle/`)

| run | mean NLL | top-1 vs next id | vs its fp32 twin (KL, top-1 agreement) | time |
|---|---:|---:|---|---:|
| code1024 | 0.553 | 84.9% | 4.51e-3, 98.63% | 74 s |
| code4096 | 0.723 | 82.3% | 5.40e-3, 97.88% | 190 s |

Ids: `/work/data/nemochonk/ids_code32768.bin` (the shared code corpus through tekken, BOS first). The sparse path at
4096 (16384 rows past the 2048-key limit): NLL by quarter top-2048 0.555 / 1.131 / 0.530 / 0.677, the same run with
dense attention (`--index-topk 1000000`) 0.555 / 1.130 / 0.530 / 0.686: selection costs nothing (slightly better, as
trained). The quarter that is dense in both still moves by 0.0016: the CPU oracle has a little run-to-run noise
(BLAS blocking), far below the bf16 floor. unholy's gate is KL at that floor (~5e-3) against code1024 / code4096.

## Phases

| phase | what | gate |
|---|---|---|
| N0 | download, hashes, formats (done 2026-12-17) | - |
| N1 | oracle (tools/ref/nemochonk_oracle/run.py) + tekken / chat format (mistral-common) | done 2026-12-17, below |
| N2 | reference forward on the APU (simple kernels) | done 2026-12-17 (4c58de5): code1024 KL 3.42e-3 / 98.83% (floor 4.51e-3), code4096 5.60e-3 / 97.95% (floor 5.40e-3); same to every digit with 16-token steps in another slot |
| N3 | serve: one-device plan, chat, snapshots; MTP-3 | done 2026-12-17: serve, tekken (28124/28124 strings = mistral-common), v15 chat (0 differences over 3003 requests), prefix snapshots (cbbb9c6); MTP-3 with a 32k-token shortlist draft head (c10b777): greedy drafted == plain, 3.23 tokens a step on code |
| N4 | speed: GDP chunked prefill, MoE chunking, fused decode, shortlist drafts | round 1 (70c3261, c10b777): prefill 615 -> 1120 tok/s at 8k (tile GEMM 19 TFLOPS, GDP 2.7x), decode 67 -> 55 ms plain; served with MTP 34 tok/s code / 28 prose (temp 1). Round 2 (3ebdf02 .. ba78991, 4096-token steps): prefill **2055 / 2036 / 2000 / 1922 tok/s at 4k / 8k / 16k / 32k**, plain decode 54 ms; register-B bf16 GEMM (~32 TFLOPS, about the ceiling under the APU's power limit: 256-row, 192-row and 32-wide-slab variants no better), WMMA attention on the cache's bf16 rows with bf16 P, GDP conv + prep + recurrence in one kernel with preparing waves, f16 WMMA indexer, top-k without serial loops. Tried, slower: the MoE activation in the w1 GEMM's epilogue (compute-bound GEMM; +0.1 s), GDP 8 lanes a row, 4 dot-product chains, conv 8 channels a thread. 16k profile (8.2 s): GEMMs 5.9 s, attention 0.56, GDP 0.54, relu2 0.37, wide residual 0.46, top-k 0.14. Open: fp8 storage of the MXFP8 linears (decode), wide write + read fusion, attention over key unions of neighbouring rows (long contexts) |
| N5 | vision; `llm-mode dual` with unholy on the APU (e-workstation `/etc/nixos`, owner deploys) | `llm-mode mistral` (radiance-qwen4 + unholy-nemochonk) deployed 2026-12-18. Vision (f46334b, ba270da, c484d0c): vLLM's image loading and mistral-common's encoder bit-exact in C++ (46 images; OpenCV's INTER_AREA ported), image parts in the chat format (9006 requests, 0 differences), the Pixtral ViT in the oracle and on the APU (rows at the bf16 floor, KL 8.5e-3 at text positions against 1.0e-2), image rows into the steps and the MTP input (drafted == plain 160/160); 79.3 GB of GTT with the unit's flags. Open: the disk tier for snapshots |

GPU windows: N2 on needs the APU, which gufo-deepseek fills in `dual` (~88 GiB). `llm-mode qwen` (radiance alone)
leaves it free while radiance keeps serving.

## Open for the owner

1. APU alone (this plan) vs the cards.
2. Release precision (decode ~20 / ~40 with MTP) vs fp8 GDP + head (faster, ~3% per-tensor rounding, KL measured
   first).
3. GPU windows for N2+ (`llm-mode qwen`).
