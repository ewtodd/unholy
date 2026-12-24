# unholy
<!---->
A from-scratch serving engine for **Hy4.1 flash** and **NemoChonk Nano** on a single desktop machine.
Hy4.1 flash runs across two AMD Radeon AI PRO R9700 cards and the Radeon 8060S iGPU of a Ryzen AI Max+ 395
("Strix Halo") from Tencent's BF16 release; its routed experts are quantized to e4m3 with bf16 128x128 scales at
load (or MXFP4 with `--mxfp4 1`), bf16 KV. Hy4 flash was retired from main on 2026-12-24. NemoChonk Nano
(Mistral's, 95B with 7B active) runs at its release's precision on the iGPU alone, so the cards stay free for
another server.
It serves an
OpenAI-compatible API with vLLM-style continuous batching, prefix caching, speculative decoding with
each checkpoint's own drafter, image input, and contexts up to 1M tokens.
<!---->
C++20 and HIP; no Python at runtime; every kernel is our own (no rocBLAS / hipBLASLt / CK). It builds
with Nix against TheRock's ROCm 10 SDK.
<!---->
It is *vertical*: a few models, one machine.
The first working version was built in one day by Claude Opus 5.5 (RIP software engineering), with an engineering log
(`DECISIONS.md`) that records every measurement and dead end along the way. It was built for DeepSeek-V4-Flash and
later served GLM-5.3-Flash too; both were retired on 2026-12-18 (see [Retired models](#retired-models)).
<!---->
## The machine
<!---->
```
                Ryzen AI Max+ 395, 128 GB LPDDR5X
          ┌─────────────────────────────────────────────┐
          │  CPU: tokenizer, scheduler, HTTP server,    │
          │       Engram rows from the NVMe             │
          │  Radeon 8060S iGPU (gfx1151, ~124 GB GTT):  │
          │    every routed expert in NVFP4 (84 GB),    │
          │    vision tower                             │
          └──────────────┬──────────────────────────────┘
                         │ PCIe Gen4 x4 (M.2), shared
                ┌────────┴────────┐
                │ PEX88048 switch │  card <-> card at 26 GB/s
                └───┬─────────┬───┘
            Gen4 x16│         │Gen4 x16
          ┌─────────┴──┐   ┌──┴─────────┐
          │ R9700 #0   │   │ R9700 #1   │  gfx1201, 32 GB each
          │ layers 0-19│   │layers 20-41│  dense weights, KV, "hot" experts
          │ + embedding│   │ + head     │  in fp8, DFly2 drafter (card 1)
          └────────────┘   └────────────┘
```
<!---->
Hy4 flash (42 layers of gated MLA: 30 over a 512-token sliding window and 12 sparse, over the 2048 positions a
compressed indexer picks; 512 routed experts with 16 active in a 1536-wide latent MoE; hyper-connections; n-gram
"Engram" memories at 4 layers; a 5-layer DFly2 drafter; a SigLIP2 ViT) is 287 GB as the FP8 release, 127 GB of it
the Engram tables in bf16. Those stay on the NVMe (61 GB as unholy packs them, fp8 with a scale per row): each step
reads its rows there while the cards run. Its routed experts are 149 GB in fp8, or 84 GB in AngelSlim's NVFP4
build.
That is more than the 64 GB of VRAM, so the planner splits the layers between the two cards (at layer 20).
Each layer's dense weights, caches and its most-used ("hot") experts live on its card;
the hot set is chosen from routing histograms measured on real traffic, and fills the VRAM left after
the dense weights and KV. The rest of the experts are computed on the iGPU, with
device-side flags between the cards and the iGPU so the host never waits. In production the cards hold the release's
fp8 experts and the iGPU every expert in NVFP4, so the cards' copies can follow the conversations being served
(`--expert-cache`).
<!---->
NemoChonk Nano (40 blocks: 32 gated DeltaProduct mixers, a linear recurrence with 3 Householder steps a token, and
8 of sparse MQA over the 2048 positions an fp8 indexer picks; 28 latent MoE layers with 512 routed experts, 10
active; three residual streams; one MTP layer; a 30-layer Pixtral ViT) is 63 GB on disk, MXFP4 experts and bf16 for
the rest, and ~64 GB loaded with the ViT: it fits the iGPU's memory with ~10 GB of KV for 1M tokens.
<!---->
## Performance
<!---->
Measured on that machine, behind the PCIe switch. Hy4 flash (retired 2026-12-24) through `unholy serve` with the
production settings of 2026-11-21 (NVFP4 experts everywhere; `docs/bench/perf-hy4-2026-11-21.txt`):
<!---->
| | Hy4 flash |
|---|---|
| prefill, one request, unique text (time to first token) | 983 tok/s at 4k, 1197 at 34k, 1200 at 144k, 1174 at 586k (499 s) |
| decode, one stream, production drafting | 53-54 tok/s to 144k, 38 at 586k; on chat prompts 41-45, 62-64 on short reasoning (DFly2, 5 drafts, 36-59% of the verified accepted) |
| GSM8K chat, the same 48 requests over HTTP, 1 / 2 / 4 / 8 at once | 47.9 / 63.3 / 81.4 / 93.7 tok/s |
<!---->
Since 2026-12-02 production keeps the release's fp8 experts on the cards and NVFP4 on the iGPU: 47.6 tok/s served
decode (one stream, drafts on, the mean over code, prose and reasoning prompts), against 37.9 with fp8 everywhere and
52.2 with NVFP4, at an accuracy between the two; the per-conversation expert cache makes decode steps 4-9% shorter
(DECISIONS 2026-12-02).
<!---->
Hy4.1 flash, measured 2026-12-24 with the BF16 experts quantized to fp8 at load, no NVFP4 and no expert cache
(`docs/bench/perf-hy41-2026-12-24.txt`): prefill 1711 tok/s at 33k, 1240 at 98k, 1170 at 295k and 1181 tok/s
average over a 524k run; plain decode 24.4 to 21.0 tok/s at 4k to 524k. Served with DFly2.1 (7 drafts) decode is
30.2, 30.6 and 38.4 tok/s on code, prose and reasoning prompts, with 45-64% of drafts accepted and 2.3-3.9 tokens
per step; served prefill is 849 / 956 / 1051 tok/s at 4k / 32k / 146k tokens; two concurrent 256-token requests
reach 35.4 tok/s aggregate. With `--mxfp4 1` (MXFP4 experts) prefill is 2033 tok/s at 33k, served decode is
51.5 / 41.1 / 57.6 tok/s on the same prompts, and two concurrent requests reach 59.2 tok/s aggregate, at a much
lower accuracy (mean KL 0.265, 92.25% top-1 against the BF16 oracle). AngelSlim's SPARK-4Bit NVFP4 GGUF with
APU-only placement plus `--expert-cache 32` gives 37.2 / 40.5 / 54.2 tok/s decode, 51.3 tok/s at 2 users, and
KL 3.26e-2 / 96.51% top-1 against the BF16 oracle.
<!---->
NemoChonk Nano on the iGPU alone, with Radiance serving on the cards meanwhile (2026-12-18,
`docs/bench/perf-nemochonk-2026-12-18.txt`): served prefill (time to first token, one request, unique text) 1881
tok/s at 11k, 1794 at 34k, 1698 at 65k; one sequence in 4096-token steps (`unholy-nemochonk-test --bench`) 2055 tok/s
at 4k, 2036 at 8k, 2000 at 16k, 1922 at 32k. Decode 54 ms a step from 4k to 32k without drafts (18.5 tok/s); with
the MTP layer's drafts (up to 3) served at 30 tok/s on code at temperature 0 (2.4 tokens a step) and 21 on prose at
temperature 1 (1.6).
<!---->
Production settings: Hy4 flash with a 1M-token pool (requests up to 1M tokens), 2048-token steps, fp8 experts on the
cards and NVFP4 on the iGPU with the expert cache, DFly2 with 5 drafts (verified while their cumulative probability is
at least 0.4 with fp8 on the cards, 0.2 with NVFP4 everywhere), the vision tower, 64 snapshots and 256 more on disk,
and a routing log that keeps its hot experts following the traffic; NemoChonk Nano with a 1M-token pool shared by up
to 8 requests of up to 1M tokens, 4096-token steps, MTP drafts (up to 3, verified while their cumulative confidence is
at least 0.3), 32 snapshots and the ViT.
<!---->
## Accuracy
<!---->
Hy4 flash is checked against the transformers implementation (huggingface/transformers#50903) running Tencent's
FP8 release (`tools/ref/hy4_oracle`, layer-streamed on one card). With the release's experts the served path is at
the oracle's noise floor on code: KL 5.1e-3 and 97.8% top-1, where the oracle's bf16 run differs from its fp32
twin by 5.8e-3; at 4096 tokens it is 5.7e-2 from the fp32 twin, the oracle's bf16 run 6.1e-2. AngelSlim's NVFP4
experts are at 2.6e-2 / 95.9% (their Q4_K_M build, run in the oracle: 2.3e-2 / 95.7%). Image preprocessing is
bit-exact with transformers' processor, and the image path (ViT, the rows in the embedding, M-RoPE) is as far from
an fp32 run as the reference's own bf16 run. DFly2's drafts match an independent PyTorch version of the drafter,
and greedy decoding gives the same tokens with drafts as without. Its outputs depend on the expert placement at the
noise level (the cards' and the iGPU's kernels sum in different orders).
<!---->
Hy4.1 flash has been compared against transformers' Hy4.1 implementation (PR #50903 head `aac86b4`): with fp8
experts against the BF16 oracle mean KL 4.70e-2 / 96.12% top-1 at 1032 positions, and against an oracle with the
same fp8 expert quantization 1.57e-2 / 97.97%. The drafter (DFly2.1) has been run end to end with 45-67% drafts
accepted but has not yet been compared against a PyTorch reference.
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
Reference kernels (`src/kernels/ref_*.hip`) follow the references' arithmetic op by op; the fast kernels are tested
against them or against a second path to the same values, bit-identical where the math allows (`tools/kernel_test`,
`unholy-hy4-resident-test`, `unholy-nemochonk-test`).
<!---->
## Features
<!---->
- **OpenAI-compatible server** (`unholy serve`):
  - endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`,
    `/health`, `/metrics` (Prometheus: engine counters, plus `unholy_info`, `unholy_slots`, `unholy_context_tokens`,
    `unholy_kv_usage_ratio` and the per-stream `unholy_{prefill,decode}_sequence_seconds_total` and
    `unholy_first_token{_seconds,s}_total` that llmtop reads);
  - request features: SSE streaming with keepalives, tool calls, reasoning (`reasoning` and
    `reasoning_content`; `reasoning_effort` none/high for Hy4 flash, low/high/max for NemoChonk Nano), stop strings,
    logprobs, usage with `cached_tokens`;
  - optional API key (`--api-key` or `UNHOLY_API_KEY`).
- **The chat formats and tokenizers, matching the references exactly**: a PCRE2 BPE tokenizer
  identical to Hugging Face's; Hy4 flash's template and parser, checked against the transformers template;
  NemoChonk Nano's tekken tokenizer and v15 instruct format with its reasoning and tool-call markers, identical to
  mistral-common's.
- **Scheduling as in vLLM**, configured the same way: one KV pool of `--kv-tokens` positions in
  256-token pages, `--max-model-len`, `--max-num-seqs`.
  - Continuous batching with chunked prefill and recompute preemption.
  - Decodes always go first. Prefill chunks are packed shortest-remaining first, so a chat continuation
    is not queued behind a long new prompt; `--prefill-order fcfs` restores arrival order, and vLLM's
    `--long-prefill-token-threshold` is available.
  - Not as in vLLM: while requests decode beside long prefill steps (deep in a long context a step takes
    seconds), up to `--decode-share` of the time (default 1/3) goes to steps of the decodes alone between them,
    so an agent keeps generating while another's long turn prefills.
  - Two steps in flight, so the cards and the iGPU overlap.
- **Prefix caching**: pages named by chained token hashes and refcounted, with LRU eviction.
  Both models keep per-sequence state outside the paged cache (Hy4: the window rings and the indexer's partial
  groups, ~18 MB; NemoChonk: the DeltaProduct states and conv windows, ~28 MB).
  That
  state is snapshotted to pinned host memory at page boundaries, so a cached prefix is resumed exactly.
- **Persistent prefix store** (`--snapshot-dir DIR`): as a request finishes, its KV pages and its deepest snapshot
  (and the one at its prompt's end) are written to DIR, one file each (O_DIRECT, one I/O thread; pages already there
  are only touched), and at shutdown whatever is still queued. A prefix thus outlives the KV pool, the RAM snapshots
  and the process: after a restart, a redeploy or an llm-mode switch, NemoChonk Nano resumed a 48k-token prompt in
  0.8 s instead of 36 s. A request whose prefix is only on disk gets pool pages for it and waits while they are read
  back and checked (each record names its page's chain, tokens and checksum); the others keep running. Entries are
  keyed by the checkpoint, the cache layout and the flags that change cached values (Hy4's expert formats), not by the
  build; `--cache-gb` (default 150) bounds the directory, least recently used first, and entries unused for
  `--cache-days` (default 30) go. A page is 3.7 MB for Hy4 flash and 2.7 MB for NemoChonk Nano (256 tokens).
- **Speculative decoding** with each checkpoint's drafter: Hy4 flash's DFly2, a 5-layer block drafter over the
  target's own KV rows and indexer picks, 5 drafts per step, verified while the drafter's cumulative
  probability for them holds (at least 0.2 with NVFP4 experts, 0.4 with fp8), with the window rings, indexer
  tails and n-gram history rolled back for rejected ones; NemoChonk Nano's MTP layer applied up to 3 deep, its
  drafts through a 32768-token shortlist of the head (`data/nemochonk_draft_shortlist.txt`), verified while
  their cumulative confidence is at least 0.3, with the recurrent states rolled back. Drafts are verified with
  exact speculative sampling, so outputs are distributed exactly as without them.
- **Vision**: images in chat messages (data URLs; JPEG, PNG, WebP), preprocessed on the CPU bit-exactly
  as the reference does, and encoded by the model's ViT on the iGPU. Hy4 flash's
  images (up to 4160 tokens, 2048 x 2048) are preprocessed bit-exactly as transformers' processor does
  (torch's antialiased bicubic), encoded on the iGPU (85 ms for 640 x 480) and positioned with the model's
  three-plane M-RoPE. NemoChonk Nano's images (up to 1540 px a side, larger ones scaled down)
  are loaded as vLLM loads them (EXIF orientation applied, transparency composited onto white) and preprocessed
  bit-exactly as mistral-common's image encoder (its OpenCV area resize ported), then encoded by the Pixtral ViT on
  the iGPU: ~0.15 s for a 420 x 280 image, ~2.3 s from upload to rows for a 3000 x 2000 one (scaled to 1540 x 1036,
  2102 tokens). Image tokens are causal, as text, so an image may span prefill steps and prefix-cache pages.
- **Contexts to 1M tokens**: Hy4 flash with bf16 KV, its attention reading at
  most 2048 picked positions or a 512-token window per layer; NemoChonk Nano with its reference's fp8 K and V
  values held as bf16 (no decode in the attention, 9.2 KB a token over its 8 attention layers), reading at most
  2048 picked positions.
- **Engram** (Hy4 flash): the n-gram memory tables (61 GB) stay on the NVMe. A pool of reader threads fetches a
  step's rows, one read per head, all in flight together, while the cards run the layers before each memory's;
  that layer waits on a device-side flag. (A decode step's 128 reads take ~0.5 ms uncached.)
- **Placement planner** (`unholy plan`): what goes where for a given KV geometry, from the checkpoint and
  real allocation sizes. Routing histograms of live traffic are exported at `GET /unholy/routing_profile`
  for re-planning, and `GET /unholy/routing_share` gives the share served by the cards' experts; Hy4 flash's
  `--routing-log FILE` keeps the runs' picks and makes them half of the next start's placement;
  `tools/box/mklong.py` and `mixprofile.py` build profiles from broad traffic (`data/expert_profile_hy4_mixed.txt`).
- **Per-conversation expert cache** (Hy4 flash, `--expert-cache N` with `--apu-experts-gguf`): the iGPU holds every
  expert in NVFP4, so the cards' fp8 copies can follow the experts the running conversations pick: a filler thread
  per card reads a wanted expert's fp8 slices from the release (O_DIRECT) into a spare slot, and a step publishes the
  filled swaps on the card's stream.
- **Logs**: one line per request (queue time, time to first token, prefill and decode tok/s, draft
  acceptance), and a periodic engine line (throughput, queue, KV use, prefix-cache hit rate, draft
  acceptance by position).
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
Hy4 flash (the FP8 release; its Engram pack, made once by `tools/ref/hy4_engram_pack.py`, in the model
directory's sibling `hy4-flash-engram` or at `--engram DIR`; without a GGUF it serves the release's fp8 experts,
`--experts-gguf` serves the GGUF's NVFP4 experts everywhere, `--apu-experts-gguf` only on the iGPU):
<!---->
```sh
unholy serve --model /path/to/Hy4-flash-FP8 \
  --apu-experts-gguf /path/to/Hy4-flash-SPARK-4Bit.gguf --expert-cache 32 \
  --kv-tokens 1048576 --max-model-len 1048576 --max-num-seqs 8 --max-batch-tokens 2048 \
  --prefix-snapshots 64 --spec-drafts 5 --routing-log /path/to/hy4-routing.txt \
  --served-model-name hy4-flash --host 0.0.0.0 --port 8270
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
```sh
curl http://localhost:8270/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "hy4-flash",
  "messages": [{"role": "user", "content": "Why is the sky blue?"}],
  "reasoning_effort": "high",
  "stream": true
}'
```
<!---->
Hy4 flash loads in about 30 s.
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
- The device layout for Hy4 flash is two gfx1201 cards for the layers plus one large-memory gfx1151 iGPU for the
  cold experts.
  The planner sizes everything from what the devices report, but the split itself is
  fixed.
- Hy4 flash's experts in NVFP4 take 84 GB of iGPU-visible memory (GTT) beyond the cards' 64 GB; NemoChonk Nano, which
  uses the iGPU alone, ~79 GB of it with a 1M-token pool and the ViT (~75 GB with `--vision 0`).
- Hy4 flash reads its Engram tables from an SSD: ~128 random 4 KB reads per generated token, 128 per prompt
  token, so an NVMe that keeps many reads in flight.
- Transfers follow the rules measured on this platform (`DECISIONS.md`, 2026-10-11): the reading side
  pulls, and the iGPU only touches its own memory and pinned host memory. Some peer paths that the
  runtime reports as available are broken on this machine, and the engine avoids them.
- Card-to-card reads behind a PCIe switch need ACS redirect off
  (`pci=disable_acs_redir=<switch vendor:device>` on the kernel command line). Without it they hang
  at the root complex.
<!---->
## Retired models
<!---->
DeepSeek-V4-Flash (native precision: MXFP4 routed experts, fp8 dense weights, bf16 KV; a 3-stage DSpark drafter; its
ViT) and GLM-5.3-Flash (an EXL3 4.05-bit quant; its MTP layer and ViT) were served across the same three devices from
October to December 2026, and removed from main on 2026-12-18 to keep the code to the models in use. The tag
`deepseek-glm-final` keeps them, with their kernels, tools, numbers and README: `tools/retired.sh build` builds it
(its flake pins the whole toolchain), `tools/retired.sh worktree DIR` checks it out, and `tools/retired.sh restore
deepseek|glm` copies a model's weights back from son-of-anton's cold storage. `DECISIONS.md` keeps their history.
<!---->
## Repository
<!---->
| | |
|---|---|
| `src/engine` | scheduler and paged cache (`engine`), placement plan, Hy4 flash across the devices (`hy4_resident`) and its expert cache, NemoChonk Nano's forward (`nemochonk_model`), sampler |
| `src/model` | checkpoint loading, Hy4 flash (`hy4*`: the forward, DFly2, Engram, the vision tower), NemoChonk Nano's configuration (`nemochonk`) |
| `src/kernels` | HIP kernels: WMMA GEMMs (bf16, MXFP4), skinny GEMVs, MoE dispatch, ViT, Hy4's MLA, indexer, Engram and expert GEMVs (`hy4`), NemoChonk's DeltaProduct, sparse MQA, indexer and register-B GEMMs (`nemochonk`), kernels kept from GLM-5.3-Flash (`glm_fast`: router, top-k, remote partial sums); `ref_*` are the reference kernels |
| `src/server`, `src/text`, `src/vision` | HTTP/OpenAI layer, tokenizer and chat formats, image preprocessing |
| `tools/` | `unholy`, `unholy-probe`, benchmarks (`unholy-curve`, `unholy-hy4-*-bench`), tests, the reference/oracle scripts (`tools/ref`), the scripts for the dev box (`tools/box`), `retired.sh` |
| `data/` | Hy4 flash's expert routing profiles for the planner, NemoChonk Nano's draft shortlist |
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
- `src/vision/image.cpp` (`resize_area_cv`): a port of OpenCV's `INTER_AREA` resize for float images
  (`modules/imgproc/src/resize.cpp`, [OpenCV](https://github.com/opencv/opencv) 4.13), 3-clause BSD License,
  Copyright (C) 2000-2008, 2017, Intel Corporation, Copyright (C) 2009, Willow Garage Inc., Copyright (C) 2014-2015,
  Itseez Inc. (`third_party/opencv/LICENSE`).
<!---->
Hy4 flash's math follows the transformers implementation (huggingface/transformers#50903) and Tencent's release,
with vLLM's Hy4 support for DFly2 and the image path; its weights are Tencent's, under the Tencent Hy license, and
the NVFP4 experts are AngelSlim's build of them.
NemoChonk Nano's math follows Mistral's vLLM implementation (github.com/mistral/Mistral5-NemoChonk-Preview, with
vLLM's Pixtral encoder and image loading; Apache-2.0) and mistral-common's tokenizer, chat format and image encoder
(Apache-2.0), without copying code; its weights are Mistral AI's, under the Mistral 5 ecosystem open-weight license.
The oracle scripts in `tools/ref` import the reference implementations at run time; none of them is copied here.
<!---->
The design also draws on these projects, without copying code: gufo (MIT), antirez ds4.c (MIT),
exllamav3 (MIT), Strata (MIT), llama.cpp / ggml and the llama-halo-hybrid ds4-hybrid branch (MIT),
vLLM and sglang (Apache-2.0), radiance libr4d (Apache-2.0), dsv4-engine (Apache-2.0), and DeepSeek's reference
inference code for DeepSeek-V4-Flash, for which the engine was first written. Hy4 flash's image resize
reimplements PyTorch's antialiased bicubic (BSD-3-Clause) from its algorithm, NemoChonk Nano's image loading
reproduces Pillow's EXIF orientation handling (MIT-CMU) without its code, and the sampler's fp32 exp uses the
polynomial of the Cephes library's `expf`.
<!---->
## License
<!---->
Copyright 2026 Ethan Todd.
Licensed under the Apache License, Version 2.0 (`LICENSE`).
