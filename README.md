# unholy
<!---->
A from-scratch serving engine for **DeepSeek-V4-Flash**, **GLM-5.3-Flash**, **Hy4 flash** and **NemoChonk Nano**
on a single desktop machine.
It runs the first three across two AMD Radeon AI PRO R9700 cards and the Radeon 8060S iGPU of a Ryzen AI Max+ 395
("Strix Halo"): DeepSeek-V4-Flash at native precision (MXFP4 routed experts, fp8 dense weights, bf16 KV),
GLM-5.3-Flash as an EXL3 4.05-bit quant, Hy4 flash from Tencent's FP8 release (fp8 dense weights, bf16 KV; routed
experts in fp8, or in NVFP4 from AngelSlim's 4-bit build). NemoChonk Nano (Mistral's, 95B with 7B active) runs at
its release's precision on the iGPU alone, so the cards stay free for another server.
It serves an
OpenAI-compatible API with vLLM-style continuous batching, prefix caching, speculative decoding with
each checkpoint's own drafter, image input, and contexts up to 1M tokens.
<!---->
C++20 and HIP; no Python at runtime; every kernel is our own (no rocBLAS / hipBLASLt / CK). It builds
with Nix against TheRock's ROCm 10 SDK.
<!---->
It is *vertical*: a few models, one machine.
The first working version was built in one day by Claude Opus 5.5 (RIP software engineering), with an engineering log
(`DECISIONS.md`) that records every measurement and dead end along the way.
<!---->
## The machine
<!---->
```
                Ryzen AI Max+ 395, 128 GB LPDDR5X
          ┌─────────────────────────────────────────────┐
          │  CPU: tokenizer, scheduler, HTTP server       │
          │  Radeon 8060S iGPU (gfx1151, ~124 GB GTT):    │
          │    ~100-120 GB of "cold" routed experts,      │
          │    drafter experts, vision tower              │
          └──────────────┬──────────────────────────────┘
                         │ PCIe Gen4 x4 (M.2), shared
                ┌────────┴────────┐
                │ PEX88048 switch │  card <-> card at 26 GB/s
                └───┬─────────┬───┘
            Gen4 x16│         │Gen4 x16
          ┌─────────┴──┐   ┌──┴─────────┐
          │ R9700 #0   │   │ R9700 #1   │  gfx1201, 32 GB each
          │ layers 0-21│   │layers 22-42│  dense weights, KV, "hot" experts,
          │ + embedding│   │ + head     │  drafter (dense, card 1)
          └────────────┘   └────────────┘
```
<!---->
DeepSeek-V4-Flash (43 layers, 256 routed experts with 6 active per token, hyper-connections, compressed
sparse attention with an fp4 indexer, hash-routed layers, a 3-stage DSpark drafter, a 32-layer ViT) is
about 168 GB on disk.
GLM-5.3-Flash (45 layers: 34 of Kimi delta attention, a linear recurrence, and 11 of DSA, sparse MLA over the
2048 positions its indexer selects; 288 routed experts with 8 active; hyper-connections; one MTP layer) is
165 GB as the EXL3 4.05 quant (`docs/glm53-flash-quant.md` for why that build).
Hy4 flash (42 layers of gated MLA: 30 over a 512-token sliding window and 12 sparse, over the 2048 positions a
compressed indexer picks; 512 routed experts with 16 active in a 1536-wide latent MoE; hyper-connections; n-gram
"Engram" memories at 4 layers; a 5-layer DFly2 drafter; a SigLIP2 ViT) is 287 GB as the FP8 release, 127 GB of it
the Engram tables in bf16. Those stay on the NVMe (61 GB as unholy packs them, fp8 with a scale per row): each step
reads its rows there while the cards run. Its routed experts are 149 GB in fp8, or 84 GB in AngelSlim's NVFP4
build.
NemoChonk Nano (40 blocks: 32 gated DeltaProduct mixers, a linear recurrence with 3 Householder steps a token, and
8 of sparse MQA over the 2048 positions an fp8 indexer picks; 28 latent MoE layers with 512 routed experts, 10
active; three residual streams; one MTP layer; a 30-layer Pixtral ViT) is 63 GB on disk, MXFP4 experts and bf16 for
the rest, and ~64 GB loaded with the ViT: it fits the iGPU's memory with ~10 GB of KV for 1M tokens.
The other three are each more than the 64 GB of VRAM, so the planner splits the layers between
the two cards (the diagram shows DeepSeek-V4-Flash; GLM-5.3-Flash splits at layer 23, Hy4 flash at 20).
Each layer's dense weights, caches and its most-used ("hot") experts live on its card;
the hot set is chosen from routing histograms measured on real traffic, and fills the VRAM left after
the dense weights and KV. The rest of the experts live on the iGPU and are computed there, with
device-side flags between the cards and the iGPU so the host never waits. For DeepSeek-V4-Flash and
GLM-5.3-Flash, large prefill steps run as two overlapping halves, so the iGPU computes one half's experts while
the cards compute the other half's attention.
<!---->
## Performance
<!---->
Measured on that machine, behind the PCIe switch. The three split models through `unholy serve` with their production
settings: DeepSeek-V4-Flash on 2026-11-03 (`docs/bench/perf-dsv4-2026-11-03.txt`), GLM-5.3-Flash on 2026-10-24
(`docs/bench/compare-perf-dsv4-glm-2026-10-24.txt`), Hy4 flash on 2026-11-21 (`docs/bench/perf-hy4-2026-11-21.txt`):
<!---->
| | DeepSeek-V4-Flash | GLM-5.3-Flash | Hy4 flash |
|---|---|---|---|
| prefill, one request, unique text (time to first token) | 1837 tok/s at 8k, 2187 at 32k, 2194 at 128k, 1929 at 512k (266 s) | 1037 tok/s at 8k, 1249 at 32k, 1425 at 128k, 1476 at 512k (355 s) | 983 tok/s at 4k, 1197 at 34k, 1200 at 144k, 1174 at 586k (499 s) |
| decode, one stream, production drafting | 37-41 tok/s to 128k, 35-37 at 256-512k (DSpark, 5 drafts, 55-86% accepted) | 24-25 tok/s from 8k to 512k (MTP, 1 draft, 75-94% accepted) | 53-54 tok/s to 144k, 38 at 586k; on chat prompts 41-45, 62-64 on short reasoning (DFly2, 5 drafts, 36-59% of the verified accepted) |
| GSM8K chat, engine-batch, 1 / 2 / 4 / 8 requests | 42.0 / 53.9 / 64.3 / 74.8 tok/s | 25.8 / 32.1 / 36.5 / 50.2 tok/s | 47.9 / 63.3 / 81.4 / 93.7 tok/s (served: the same 48 requests over HTTP) |
<!---->
NemoChonk Nano on the iGPU alone, with Radiance serving on the cards meanwhile (2026-12-18,
`docs/bench/perf-nemochonk-2026-12-18.txt`): served prefill (time to first token, one request, unique text) 1881
tok/s at 11k, 1794 at 34k, 1698 at 65k; one sequence in 4096-token steps (`unholy-nemochonk-test --bench`) 2055 tok/s
at 4k, 2036 at 8k, 2000 at 16k, 1922 at 32k. Decode 54 ms a step from 4k to 32k without drafts (18.5 tok/s); with
the MTP layer's drafts (up to 3) served at 30 tok/s on code at temperature 0 (2.4 tokens a step) and 21 on prose at
temperature 1 (1.6).
<!---->
DeepSeek-V4-Flash's own curves (`unholy-curve`, one sequence in 4096-token chunks, 2026-11-03): prefill 2540 tok/s
averaged over 0-64k, 2349 over 0-256k; decode without speculation 34.4 tok/s at 4k depth, 32.1 at 64k, 29.9 at
256k. Its check-source GSM8K chat sweep (2026-10-15): 31.6 / 54.3 / 69.9 / 85.5 tok/s aggregate at 1 / 2 / 4 / 8
concurrent requests.
<!---->
For DeepSeek-V4-Flash, `unholy serve` trades bit-identical outputs for speed by default: more hot experts on
the cards (the scratch the native path never touches), the experts' GEMVs for verify steps of up to 64 tokens
and the drafter's attention on the WMMA kernel; outputs move at the noise level, like any change of expert
placement.
`--exact 1` gives the 2026-10-12 build's outputs for the same steps instead -- token for token under
concurrency too when the requests reach the engine alike (`unholy-engine-batch`) -- at 31.2 / 51.8 / 62.4 /
72.1 tok/s on the same sweep. Prefill and single-stream decode are the same either way. (DECISIONS 2026-10-15)
<!---->
Production settings: DeepSeek-V4-Flash with a 1.5M-token KV pool shared by up to 8 requests of up to 768k
tokens each, DSpark with 5 drafts, 64 prefix-cache snapshots, the vision tower loaded; GLM-5.3-Flash with a
1M-token pool, 3072-token steps, MTP drafts, the vision tower and the snapshots that fit (26; 40 without the tower);
Hy4 flash with a 1M-token pool (requests up to 1M tokens), 2048-token steps, NVFP4 experts, DFly2 with 5 drafts
(verified while their cumulative probability is at least 0.2), the vision tower, 64 snapshots and 256 more on disk,
and a routing log that keeps its hot experts following the traffic. With the release's fp8 experts instead (fewer
of them fit on the cards: a predicted 55% of the routing there instead of 73%; drafts verified to a cumulative 0.4),
Hy4 flash decodes at 29-39 tok/s on chat prompts and 43-50 on short reasoning (the same build on a dev server with
the production flags); NemoChonk Nano with a 1M-token pool shared by up to 8 requests of up to 1M tokens,
4096-token steps, MTP drafts (up to 3, verified while their cumulative confidence is at least 0.3), 32 snapshots and
the ViT.
Depth curves are in `docs/bench/`.
<!---->
## Accuracy
<!---->
Correctness is checked against DeepSeek's own inference code (`inference/` in the checkpoint), run
layer by layer on one card as an oracle (`tools/ref/oracle`).
Two checks:
<!---->
- **Against the reference.** On a 1032-position code prompt, the native path's mean KL to the oracle is
  9.6e-3, with 95.7% top-1 agreement. That is the reference's own noise floor: reordering the reference's
  operations gives 9.9e-3 and 96.2%. The production transport, which sums the iGPU's experts in bf16, is
  at 1.0e-2.
  GSM8K (chat, 200 questions) scores 98% (flexible match).
- **Bit for bit with itself.** Chunk boundaries, batch composition, step pipelining and expert placement
  change nothing: the logits are bit-identical across all of them.
  The one exception is the bf16 sum of
  the iGPU's experts; `UNHOLY_REMOTE_COMBINE=0` turns it off for these checks.
<!---->
GLM-5.3-Flash is checked against the transformers implementation running Z.AI's FP8 release
(`tools/ref/glm_oracle`). Our reference forward of that release is at the oracle's noise floor (KL 3.1e-3,
98.6% top-1 on code; reordering the oracle's attention gives 3.4e-3). The EXL3 4.05 build served here is at
1.27e-2 / 96.7% on code and 7.1e-2 / 93.2% on GSM8K chat turns, and the fast path keeps that (1.33e-2). Its
outputs do not depend on chunking, the two-part steps or speculative drafts (a rejected draft
rolls the recurrent state back exactly); the iGPU's experts come back as one fp32 sum per token, so like
DeepSeek-V4-Flash's they depend on the expert placement at the noise level.
<!---->
Hy4 flash is checked against the transformers implementation (huggingface/transformers#50903) running Tencent's
FP8 release (`tools/ref/hy4_oracle`, layer-streamed on one card). With the release's experts the served path is at
the oracle's noise floor on code: KL 5.1e-3 and 97.8% top-1, where the oracle's bf16 run differs from its fp32
twin by 5.8e-3; at 4096 tokens it is 5.7e-2 from the fp32 twin, the oracle's bf16 run 6.1e-2. AngelSlim's NVFP4
experts are at 2.6e-2 / 95.9% (their Q4_K_M build, run in the oracle: 2.3e-2 / 95.7%). Image preprocessing is
bit-exact with transformers' processor, and the image path (ViT, the rows in the embedding, M-RoPE) is as far from
an fp32 run as the reference's own bf16 run. DFly2's drafts match an independent PyTorch version of the drafter,
and greedy decoding gives the same tokens with drafts as without. Like the others, its outputs depend on the
expert placement at the noise level.
<!---->
NemoChonk Nano is checked against a plain PyTorch forward written from Mistral's vLLM implementation
(github.com/mistral/Mistral5-NemoChonk-Preview) with the release's numerics (MXFP8 rounding of the scaled bf16
weights at load, MXFP8 activations, fp8 KV and indexer; `tools/ref/nemochonk_oracle`, on the CPU). The served path
is at its noise floor: KL 3.3e-3 and 98.7% top-1 on 1024 positions of code, where the oracle differs from its fp32
twin by 4.5e-3 / 98.6%; 5.4-5.6e-3 and 97.7-98.1% on 4096 positions, floor 5.4e-3 / 97.9%. Its tokenizer (tekken)
and chat format match mistral-common on 28124 strings and 3003 conversations, and greedy decoding gives the same
tokens with MTP drafts as without. Images: the decoded pixels, token grid and normalized pixels are bit-identical
with vLLM's loading and mistral-common's image encoder on 46 images (every resize path, EXIF orientations, alpha
and tRNS transparency; `tools/ref/nemochonk_vision_compare.py`), and chats with images render the same tokens
(9006 random requests, `nemochonk_chat_compare.py`). The oracle runs the ViT as vLLM's Pixtral code does; on a
two-image case the ViT's rows are as far from the oracle's (relative RMS 0.134) as the oracle's from its fp32 twin
(0.124), and the KL at text positions is 8.5e-3 against a floor of 1.0e-2 (`tools/ref/nemochonk_vision_kl.py`).
<!---->
Every optimized kernel has a reference kernel next to it (`src/kernels/ref_*.hip`), and its test compares
against that reference: bit-identical where the math allows, ulp-level where it doesn't (`tools/kernel_test`).
<!---->
## Features
<!---->
- **OpenAI-compatible server** (`unholy serve`):
  - endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`,
    `/health`, `/metrics` (Prometheus: engine counters, plus `unholy_info`, `unholy_slots`, `unholy_context_tokens`,
    `unholy_kv_usage_ratio` and the per-stream `unholy_{prefill,decode}_sequence_seconds_total` and
    `unholy_first_token{_seconds,s}_total` that llmtop reads);
  - request features: SSE streaming with keepalives, tool calls, reasoning (`reasoning` and
    `reasoning_content`; `reasoning_effort` none/low/high/max, low/high/max for GLM-5.3-Flash, which
    always thinks, none/high for Hy4 flash and low/high/max for NemoChonk Nano), stop strings, logprobs, usage
    with `cached_tokens`;
  - optional API key (`--api-key` or `UNHOLY_API_KEY`).
- **The chat formats and tokenizers, matching the references exactly**: a PCRE2 BPE tokenizer
  identical to Hugging Face's; the DSV4 template with its streaming tool-call / reasoning parser,
  checked against the reference on thousands of generated conversations; GLM-5.3-Flash's template and a
  parser following vLLM's GLM-4.7 one; Hy4 flash's template and parser, checked against the transformers template;
  NemoChonk Nano's tekken tokenizer and v15 instruct format with its reasoning and tool-call markers, identical to
  mistral-common's.
- **Scheduling as in vLLM**, configured the same way: one KV pool of `--kv-tokens` positions in
  256-token pages, `--max-model-len`, `--max-num-seqs`.
  - Continuous batching with chunked prefill and recompute preemption.
  - Decodes always go first. Prefill chunks are packed shortest-remaining first, so a chat continuation
    is not queued behind a long new prompt; `--prefill-order fcfs` restores arrival order, and vLLM's
    `--long-prefill-token-threshold` is available.
  - Two steps in flight, so the cards and the iGPU overlap.
- **Prefix caching**: pages named by chained token hashes and refcounted, with LRU eviction.
  All four
  keep per-sequence state outside the paged cache (DSV4: the sliding window and compressor rings; GLM: the
  delta-attention recurrent states, ~148 MB a sequence; Hy4: the window rings and the indexer's partial
  groups, ~18 MB; NemoChonk: the DeltaProduct states and conv windows, ~28 MB).
  That
  state is snapshotted to pinned host memory at page boundaries, so a cached prefix is resumed exactly.
  With `--snapshot-dir DIR --disk-snapshots N` the least recently used snapshots spill to a preallocated file
  on a disk (O_DIRECT, one I/O thread; a disk hit is read back while other requests run), so the pinned
  RAM can stay small (`--prefix-snapshots 2`) and many more prefixes stay resumable (not yet for NemoChonk Nano).
- **Speculative decoding** with each checkpoint's drafter: DeepSeek-V4-Flash's 3-stage DSpark block drafter,
  its drafts filtered by its confidence head; GLM-5.3-Flash's MTP layer, one draft per step, with the
  recurrent state rolled back when the draft is rejected; Hy4 flash's DFly2, a 5-layer block drafter over the
  target's own KV rows and indexer picks, 5 drafts per step, verified while the drafter's cumulative
  probability for them holds (at least 0.2 with NVFP4 experts, 0.4 with fp8), with the window rings, indexer
  tails and n-gram history rolled back for rejected ones; NemoChonk Nano's MTP layer applied up to 3 deep, its
  drafts through a 32768-token shortlist of the head (`data/nemochonk_draft_shortlist.txt`), verified while
  their cumulative confidence is at least 0.3, with the recurrent states rolled back. Drafts are verified with
  exact speculative sampling, so outputs are distributed exactly as without them.
- **Vision**: images in chat messages (data URLs; JPEG, PNG, WebP), preprocessed on the CPU bit-exactly
  as the reference does, and encoded by the model's ViT on the iGPU. DeepSeek-V4-Flash's blocks (up to 384
  tokens) encode in under a second. GLM-5.3-Flash's images run up to 8000 tokens, encoded with the release's
  bf16 tower (`tools/box/extract-glm-vision.py`) at its reference's accuracy: 0.55 s for 1000 tokens, 11 s at
  8000. Its image tokens are causal, so an image may span prefill steps and prefix-cache pages. Hy4 flash's
  images (up to 4160 tokens, 2048 x 2048) are preprocessed bit-exactly as transformers' processor does
  (torch's antialiased bicubic), encoded on the iGPU (85 ms for 640 x 480) and positioned with the model's
  three-plane M-RoPE. NemoChonk Nano's images (up to 1540 px a side, larger ones scaled down; JPEG, PNG, WebP)
  are loaded as vLLM loads them (EXIF orientation applied, transparency composited onto white) and preprocessed
  bit-exactly as mistral-common's image encoder (its OpenCV area resize ported), then encoded by the Pixtral ViT on
  the iGPU: ~0.15 s for a 420 x 280 image, ~2.3 s from upload to rows for a 3000 x 2000 one (scaled to 1540 x 1036,
  2102 tokens). Its image tokens are causal, as text.
- **Contexts to 1M tokens**: DeepSeek-V4-Flash with bf16 KV only, by design; GLM-5.3-Flash keeps its DSA
  latent in fp8 (e4m3, a power-of-two scale per 64 values); Hy4 flash with bf16 KV, its attention reading at
  most 2048 picked positions or a 512-token window per layer; NemoChonk Nano with its reference's fp8 K and V
  values held as bf16 (no decode in the attention, 9.2 KB a token over its 8 attention layers), reading at most
  2048 picked positions.
- **Engram** (Hy4 flash): the n-gram memory tables (61 GB) stay on the NVMe. A pool of reader threads fetches a
  step's rows, one read per head, all in flight together, while the cards run the layers before each memory's;
  that layer waits on a device-side flag. (A decode step's 128 reads take ~0.5 ms uncached.)
- **Placement planner** (`unholy plan`): what goes where for a given KV geometry, from the checkpoint and
  real allocation sizes. Routing histograms of live traffic are exported at `GET /unholy/routing_profile`
  for re-planning, and for GLM-5.3-Flash and Hy4 flash `GET /unholy/routing_share` gives the share served by
  the cards' experts; Hy4 flash's `--routing-log FILE` keeps the runs' picks and makes them half of the next
  start's placement; `tools/box/mklong.py`, `routing-depth.sh` and `mixprofile.py` build profiles from broad traffic
  (`data/expert_profile_glm53_broad.txt`).
- **Two-part prefill steps** (DeepSeek-V4-Flash, GLM-5.3-Flash): steps of 2048 tokens or more run as two halves software-pipelined on each
  card, so the iGPU's experts for one half overlap the cards' attention for the other; outputs are
  bit-identical either way (`UNHOLY_DSV4_SPLIT=0` / `UNHOLY_GLM_SPLIT=0` turn it off).
- **Logs**: one line per request (queue time, time to first token, prefill and decode tok/s, draft
  acceptance), and a periodic engine line (throughput, queue, KV use, prefix-cache hit rate, draft
  acceptance by position).
- **EXL3 3-bit experts** (`--exl3`), as an alternative to the native ones.
<!---->
## Building
<!---->
You need an x86-64 Linux machine with Nix (flakes enabled). The toolchain is TheRock's ROCm 10 SDK,
packaged by [`therock-sdk-nix`](https://github.com/ewtodd/therock-sdk-nix).
The build produces fat
binaries for gfx1201 and gfx1151.
<!---->
```sh
nix build github:ewtodd/unholy          # result/bin/unholy and the test tools
```
<!---->
For development:
<!---->
```sh
nix develop -c bash -c 'cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=$CMAKE_HIP_COMPILER \
  -DCMAKE_HIP_COMPILER=$CMAKE_HIP_COMPILER -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH && ninja -C build'
```
<!---->
Other flakes can build it against their own nixpkgs with `lib.x86_64-linux.mkUnholy { pkgs = ...; }`.
<!---->
## Running
<!---->
```sh
unholy serve --model /path/to/DeepSeek-V4-Flash \
  --kv-tokens 1572864 --max-model-len 524288 --max-num-seqs 8 --max-batch-tokens 4096 \
  --prefix-snapshots 64 --spec-drafts 5 \
  --served-model-name dsv4-flash --host 0.0.0.0 --port 8200
```
<!---->
GLM-5.3-Flash (the EXL3 quant directory; `unholy serve` picks the engine from the checkpoint):
<!---->
```sh
unholy serve --model /path/to/glm53-flash-exl3-4.05bpw \
  --kv-tokens 1048576 --max-model-len 786432 --max-num-seqs 8 --max-batch-tokens 3072 \
  --prefix-snapshots 64 --spec-drafts 1 \
  --served-model-name glm53 --host 0.0.0.0 --port 8250
```
<!---->
NemoChonk Nano (the release's directory, on the iGPU alone; `HIP_VISIBLE_DEVICES` naming only the iGPU):
<!---->
```sh
HIP_VISIBLE_DEVICES=2 unholy serve --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --kv-tokens 1048576 --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 4096 \
  --prefix-snapshots 32 --spec-drafts 3 \
  --served-model-name nemochonk-nano --host 0.0.0.0 --port 8280
```
<!---->
Hy4 flash (the FP8 release; its Engram pack, made once by `tools/ref/hy4_engram_pack.py`, in the model
directory's sibling `hy4-flash-engram` or at `--engram DIR`; without `--experts-gguf` it serves the release's fp8
experts):
<!---->
```sh
unholy serve --model /path/to/Hy4-flash-FP8 \
  --experts-gguf /path/to/Hy4-flash-SPARK-4Bit.gguf \
  --kv-tokens 1048576 --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 2048 \
  --prefix-snapshots 64 --spec-drafts 5 --routing-log /path/to/hy4-routing.txt \
  --served-model-name hy4-flash --host 0.0.0.0 --port 8270
```
<!---->
```sh
curl http://localhost:8200/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "dsv4-flash",
  "messages": [{"role": "user", "content": "Why is the sky blue?"}],
  "reasoning_effort": "high",
  "stream": true
}'
```
<!---->
Loading takes about 35 s.
`unholy plan` with the same flags prints the placement without
loading anything.
`unholy serve` with no arguments lists every flag; the comment at the top of
`tools/unholy/main.cpp` explains them.
<!---->
`unholy-probe` measures what the machine's PCIe paths actually do: bandwidth and signalling latency
between every pair of devices, with every transfer method verified. It's the first thing to run on
new hardware.
<!---->
## Hardware assumptions
<!---->
This is not a general-purpose engine:
- The device layout is two gfx1201 cards for the layers plus one large-memory gfx1151 iGPU for the
  cold experts.
  The planner sizes everything from what the devices report, but the split itself is
  fixed.
- It needs roughly 100-120 GB of iGPU-visible memory (GTT) beyond the cards' 64 GB; NemoChonk Nano, which uses
  the iGPU alone, ~79 GB of it with a 1M-token pool and the ViT (~75 GB with `--vision 0`).
- Hy4 flash reads its Engram tables from an SSD: ~128 random 4 KB reads per generated token, 128 per prompt
  token, so an NVMe that keeps many reads in flight.
- Transfers follow the rules measured on this platform (`DECISIONS.md`, 2026-10-11): the reading side
  pulls, and the iGPU only touches its own memory and pinned host memory. Some peer paths that the
  runtime reports as available are broken on this machine, and the engine avoids them.
- Card-to-card reads behind a PCIe switch need ACS redirect off
  (`pci=disable_acs_redir=<switch vendor:device>` on the kernel command line). Without it they hang
  at the root complex.
<!---->
## Repository
<!---->
| | |
|---|---|
| `src/engine` | scheduler and paged cache (`engine`), placement planner, the resident multi-device model, sampler |
| `src/model` | checkpoint loading, the DSV4 forward pass, the vision tower, GLM-5.3-Flash (`glm5*`: reference and fast paths), Hy4 flash (`hy4*`: the forward, DFly2, Engram, the vision tower), NemoChonk Nano's configuration (`nemochonk`; its forward is `src/engine/nemochonk_model`) |
| `src/kernels` | HIP kernels: WMMA GEMMs (fp8, bf16, MXFP4, EXL3), sparse attention, the fp4 indexer, hyper-connections, MoE dispatch, DSpark, ViT, GLM's delta attention and DSA (`glm_fast`), Hy4's MLA, indexer, Engram and expert GEMVs (`hy4`), NemoChonk's DeltaProduct, sparse MQA, indexer and register-B GEMMs (`nemochonk`); `ref_*` are the reference kernels |
| `src/server`, `src/text`, `src/vision` | HTTP/OpenAI layer, tokenizer and chat format, image preprocessing |
| `tools/` | `unholy`, `unholy-probe`, benchmarks (`unholy-bench`, `unholy-curve`), tests, the reference/oracle scripts (`tools/ref`), and the scripts for the dev box (`tools/box`) and the model comparison (`tools/compare`) |
| `data/` | expert routing profiles for the planner, NemoChonk Nano's draft shortlist |
| `DESIGN.md` | the target and the shape of the system |
| `DECISIONS.md` | dated decisions with their measurements: why each piece is the way it is |
| `STATUS.md` | what's done and what's open |
<!---->
## Third-party code and credits
<!---->
Code taken from other projects, with its license:
<!---->
- `third_party/gufo/json.hpp`: from [gufo](https://github.com/gufo-org/gufo), MIT License,
  Copyright (c) 2026 gufo contributors (`third_party/gufo/LICENSE`).
- `src/vision/image.cpp` (`resize_bicubic` and its coefficient tables): a port of Pillow's
  `libImaging/Resample.c` ([Pillow](https://github.com/python-pillow/Pillow)), MIT-CMU License,
  Copyright (c) 1997-2011 by Secret Labs AB, Copyright (c) 1995-2011 by Fredrik Lundh and contributors,
  Copyright (c) 2010 by Jeffrey 'Alex' Clark and contributors (`third_party/pillow/LICENSE`).
- `src/vision/image.cpp` (`resize_area_cv`): a port of OpenCV's `INTER_AREA` resize for float images
  (`modules/imgproc/src/resize.cpp`, [OpenCV](https://github.com/opencv/opencv) 4.13), 3-clause BSD License,
  Copyright (C) 2000-2008, 2017, Intel Corporation, Copyright (C) 2009, Willow Garage Inc., Copyright (C) 2014-2015,
  Itseez Inc. (`third_party/opencv/LICENSE`).
- `src/model/exl3.*`: the EXL3 format (trellis layout, codebooks, tensor-core permutation) follows
  [exllamav3](https://github.com/turboderp-org/exllamav3), MIT License, Copyright (c) 2025 Turboderp.
- `data/expert_profile_dsv4engine_code32k.txt`: a routing histogram from dsv4-engine (Apache-2.0).
- GLM-5.3-Flash's EXL3 quants are turboderp's (exllamav3, MIT); the GLM output parser follows vLLM's
  GLM-4.7 parser (Apache-2.0) without copying code.
<!---->
The model's math follows DeepSeek's reference inference code (`inference/` in the DeepSeek-V4-Flash
checkpoint).
The oracle scripts in `tools/ref` import it from the checkpoint at run time; none of it
is copied here.
DeepSeek-V4-Flash's weights and reference code are DeepSeek's, under their own license.
GLM-5.3-Flash's math follows the transformers implementation and Z.AI's release; its weights are Z.AI's,
under their own license.
Hy4 flash's math follows the transformers implementation (huggingface/transformers#50903) and Tencent's release,
with vLLM's Hy4 support for DFly2 and the image path; its weights are Tencent's, under the Tencent Hy license, and
the NVFP4 experts are AngelSlim's build of them.
NemoChonk Nano's math follows Mistral's vLLM implementation (github.com/mistral/Mistral5-NemoChonk-Preview, with
vLLM's Pixtral encoder and image loading; Apache-2.0) and mistral-common's tokenizer, chat format and image encoder
(Apache-2.0), without copying code; its weights are Mistral AI's, under the Mistral 5 ecosystem open-weight license.
<!---->
The design also draws on these projects, without copying code: gufo (MIT), antirez ds4.c (MIT),
exllamav3 (MIT), Strata (MIT), llama.cpp / ggml and the llama-halo-hybrid ds4-hybrid branch (MIT),
vLLM and sglang (Apache-2.0), radiance libr4d (Apache-2.0), dsv4-engine (Apache-2.0). Hy4 flash's image resize
reimplements PyTorch's antialiased bicubic (BSD-3-Clause) from its algorithm, and the sampler's fp32 exp uses the
polynomial of the Cephes library's `expf`.
<!---->
## License
<!---->
Copyright 2026 Ethan Todd.
Licensed under the Apache License, Version 2.0 (`LICENSE`).
