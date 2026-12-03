# PLAN: Hy4 flash with both cards on every layer (TP2)

Owner's go: 2026-12-02 ("2!"), after DECISIONS 2026-12-02 "where a decode step goes, and what a TP2 split of the
cards would gain". Today the layers are split between the cards (card 0: 0-19, card 1: 20-41), so a step runs on one
card and then the other; each card is idle half of every step, for one stream or several (all streams' rows are one
step). The aim: every layer on both cards at once.

Expected (from the 2026-12-02 traces and unholy-allreduce-bench): one row ~33 -> ~20-21 ms (1.6x plain decode); a
6-row verify ~60 -> ~45 ms and an 8-row step ~70 -> ~55 ms (1.3x), the APU's cold experts then the limit. Prefill:
about the same (the cards already overlap two steps; TP2 adds ~40 ms of exchanges per 2048-token step in bf16).

## The split, per layer

| part | how |
|---|---|
| Engram add, hyper-connection mixes, norms (hc kernels) | both cards, same inputs, same results: the 4-stream residual stays identical on both without an exchange |
| q_a + kv_a (one linear), their norms, the key row's rope | both cards (~5 MB a layer): both need the latent query and the KV row |
| indexer (12 indexed layers): its projections, scores, top-k | both cards (phase A): the scores sum over all indexer heads, so splitting them would mean exchanging a score per 4-token group of the context |
| q_b, the output gate, kv_b's per-head parts (w_ukT, w_uv), sinks, attention | by head: card k takes heads [k H/2, (k+1) H/2) (16 or 32) |
| o_proj | by its input columns (the card's heads): a partial sum on each card -> **all-reduce 1** -> post_proj_norm |
| router, pre_expert (to the 1536-wide latent) | both cards (identical routing) |
| routed experts | each card computes the picks of its own hot experts, for every layer; one card per layer (alternating) sends the rest to the APU and adds its result |
| shared expert | gate / up by rows, down by columns |
| post_expert (latent -> full width) | both cards, each on its own latent partial (the projection is linear), the shared partial added in its epilogue -> **all-reduce 2** -> combine_norm |
| dense MLP (layer 0) | gate / up by rows, down by columns -> all-reduce 2 |
| embedding | both cards (card 1 reuses DFly2's copy of the table) |
| final hc head, norm, LM head, DFly2 | card 1, as today (phase A); the LM head by vocabulary halves later |

The all-reduce (unholy-allreduce-bench's peer-flags protocol): each card writes its partial (bf16 rows of 3072) into
a fine-grained exchange buffer and raises a flag in the other card's fine-grained memory; the next kernel spins on
its own flag and pulls the other card's partial (the reader pulls, DECISIONS 2026-10-11). Both cards then hold the
same sum (a + b = b + a), so everything after it stays identical. ~9 us per exchange at one row, 84 per token.

## Memory

Dense weights: about half each, plus the replicated parts (~0.3 GB) and the embedding on card 1 (shared with
DFly2's). The KV cache is the question: every head reads the same MLA latent rows, so with heads split both cards
need every layer's rows.

| KV | per card at 1M tokens | fp8 expert slots | predicted on the cards |
|---|---:|---:|---:|
| today (layer split) | 7.7 GB | 4640 | 48.0% |
| A: copied to both cards | 15.45 GB | ~2520 | 32.9% |
| A at a 512k-token pool | ~7.7 GB | ~4700 | 48.4% |
| B: indexed layers' pages split by context | ~7.7 GB (+ window rings) | ~4700 | 48.4% |

Phase A copies the KV (the pool is a flag: production chooses 1M with fewer experts on the cards, or 512k with as
many as today). Phase B splits the 12 indexed layers' pages over the cards (each card scores and selects among its
own pages, the two top-k lists merged exactly, attention over each card's selected rows for all heads, the two
softmax partials merged by their log-sum-exp) to keep 1M tokens and today's expert room.

## Phases

**A1 Plan and load.** `make_hy4_plan` with `tp2`: every layer on both cards; budgets from the halves plus the
replicated parts plus the full KV; one pool of hot experts over all layers, each layer's picks dealt alternately to
the two cards so their expert work is even. The loader takes a shard (0 or 1): row slices for q_b / gate / shared
gate+up / dense gate+up, column slices for o_proj / shared down / dense down (fp8 128x128 scales sliced with them),
per-head slices of w_ukT / w_uv / sinks; the rest whole.

**A2 Forward.** `hy4_layer_forward` with a TP link (the two cards' exchange buffers and flags, a sequence number per
exchange): attention over the card's heads, the two all-reduces, the MoE as above. Hy4ResidentModel submits every
layer to both cards' streams; no residual handoff; the APU channel of the card that owns a layer's APU half.

**A3 State.** Prefix snapshots, verify-chunk backups and restores, DFly2 (card 1: it reads the target's rows of
layers 25 + 4 i, which card 1 now has) over the new layout; snapshots saved from card 0 (both identical), restored to
both.

**A4 Expert cache.** The policy's slots per card serve every layer; candidates from any layer.

**A5 Validation and speed.** unholy-hy4-resident-test against the oracle (code1024 / code4096: at the noise floor as
today; the partial sums round once more, bf16 level), the spec test (drafted == plain, 200 of 200), the served A/B
(tools/box/hy4-formats.sh / hy4-cache.sh: decode means, step times, the replay), unholy-curve's K sweep. Production
switches only on the owner's word.

**Status 2026-12-02:** phase A built and correct, but 1.13x on one row and no faster on multi-row steps (DECISIONS
2026-12-02, "Hy4 TP2, phase A measured"); --tp2 stays off, B and later are on hold.

**B Context-split KV** (if the owner wants 1M tokens with today's expert room).

**Later:** the LM head by vocabulary halves (1.5 ms on card 1 alone today), DFly2 over both cards (5.5 ms), the
host's submit off the critical path (~2 ms a step), the APU's share (it bounds every multi-row step).

## Not changing

The routing, the formats (fp8 cards, NVFP4 APU), the expert cache's policy, the Engram reader, the scheduler. The
layer split stays as the default until TP2 is validated (`--tp2` on serve and the tools).
