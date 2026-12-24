"""Hy4 flash oracle: transformers' hy_v4_flash (PR huggingface/transformers#50903) on the FP8 release, layer-streamed
on one GPU, teacher-forced.

    /work/env/hy4/bin/python tools/ref/hy4_oracle/run.py --ckpt /scratch/models/hy4-flash-fp8 \
        --ids ids.bin --prompt 1024 --decode 8 --out DIR

The checkpoint (287 GB, 127 GB of it the Engram tables in bf16) does not fit one card, so the text model runs one
decoder layer at a time, as the retired GLM oracle did: build the layer on the meta device, load its weights
(fp8 block-scaled ones dequantized to bf16(w * s)), push every position through it (the prompt in calls of
--prefill-chunk tokens, then the teacher-forced continuation one token at a time), free it, next layer. An Engram
layer's table stays in host memory (memory-mapped, as transformers' `_no_placement_params` leaves it when a GPU
cannot hold it): only the looked-up rows go to the GPU. The layer code is transformers' own (pinned in
/work/env/hy4); this file does the loading and the model-level glue of HYV4FlashTextModel.forward: the
embedding into hc_mult streams, positions (text: the three M-RoPE planes equal), the causal / sliding-window masks
(built here: HYV4FlashTextModel builds them from the cache of the first layer of each type, which a layer-streamed
run does not have), the indexer's position history, the n-gram tokens and Engram mask
(HYV4FlashModel.build_engram_inputs), then the hyper-head, norm and the fp32 LM head.

Outputs in --out: meta.json, logits.bin (f32 [S, vocab]), h_LLL.bin (bf16 [S, hc_mult, hidden] after layer LLL, for
--dump-layers), routing.json (per MoE layer, how often each expert was picked over all S positions).

--attn-fp32 swaps the eager attention for the same math in fp32 (transformers' eager path runs the softmax in bf16):
the oracle against itself with that change is the noise floor.

--image FILE --question TEXT (instead of --ids / --prompt): one user turn with an image, rendered and preprocessed by
transformers' own HYV4Flash processor (chat template, smart_resize, pad expansion); the vision tower
(HYV4VLVisionModel, sdpa attention, its checkpoint names renamed as transformers' conversion mapping does) gives the
image rows, which replace the pad tokens' embeddings; positions are HYV4FlashModel.get_rope_index's three planes (for
RoPE and the indexer's group phases). Extra outputs: rows.bin (bf16 [pads][3072]), positions.bin (int32 [3][S]);
meta.json gets the grid. No decode steps (the logits of every prompt position are compared).

--experts-gguf SHARD[,SHARD..] takes the routed experts from a GGUF build of the same weights (blk.L.ffn_{gate,up,down}_exps,
dequantized by gguf-py, e.g. AngelSlim's Q4_K_M or SPARK-4Bit NVFP4): the oracle with a quantization's experts, for KL
against the release.
"""
import argparse
import json
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers.cache_utils import DynamicCache
from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hym
from transformers.models.hy_v4_flash.configuration_hy_v4_flash import HYV4FlashConfig

_DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
    "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8,
}
_NP = {"BF16": np.uint16, "F16": np.uint16, "F32": np.float32, "I32": np.int32, "I64": np.int64, "U8": np.uint8,
       "F8_E4M3": np.uint8}
QUANT_EXPERTS = False  # --experts-fp8-block: quantize the BF16 release's routed experts as unholy loads them


def fp8_block_round(t):
    """The BF16 experts through unholy's load-time e4m3 + bf16 128x128 quantization (hy4_bf16_block_fp8)."""
    out = torch.empty_like(t, dtype=torch.bfloat16)
    for e0 in range(0, t.shape[0], 8):
        x = t[e0:e0 + 8].float()
        E, N, K = x.shape
        xb = x.reshape(E, N // 128, 128, K // 128, 128)
        amax = xb.abs().amax(dim=(2, 4))
        scale = (amax / 448.0).to(torch.bfloat16).float()
        s = scale[:, :, None, :, None]
        q = (xb / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        out[e0:e0 + 8] = (q * s).reshape(E, N, K).to(torch.bfloat16)
    return out


class Ckpt:
    """Raw sharded-safetensors reader (fp8 included, no safetensors-package dependency)."""

    def __init__(self, d):
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
        self.maps, self.index = {}, {}
        for fn in sorted(set(wm.values())):
            path = os.path.join(d, fn)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            self.maps[fn] = np.memmap(path, dtype=np.uint8, mode="c")
            for k, v in hdr.items():
                if k != "__metadata__":
                    b, e = v["data_offsets"]
                    self.index[k] = (fn, 8 + n + b, 8 + n + e, v["dtype"], v["shape"])

    def has(self, name):
        return name in self.index

    def host(self, name):
        """The tensor in host memory without a copy (memory-mapped, copy-on-write)."""
        fn, b, e, dt, shape = self.index[name]
        a = self.maps[fn][b:e].view(_NP[dt])
        return torch.from_numpy(a).view(_DTYPES[dt]).reshape(shape)

    def raw(self, name, dev):
        fn, b, e, dt, shape = self.index[name]
        t = torch.from_numpy(np.array(self.maps[fn][b:e])).to(dev)
        return t.view(_DTYPES[dt]).reshape(shape)

    def get(self, name, dev, block):
        """A weight as stored, except fp8 + weight_scale_inv (or the stacked experts' `<name>_scale_inv`), which is
        dequantized to bf16(w * s) per 128 x 128 block."""
        t = self.raw(name, dev)
        if t.dtype != torch.float8_e4m3fn:
            if QUANT_EXPERTS and t.dtype == torch.bfloat16 and ".experts." in name and t.dim() == 3:
                return fp8_block_round(t)
            return t
        s = self.raw(name + "_scale_inv", dev).float()
        out, inp = t.shape[-2], t.shape[-1]

        def deq(tc, sc):
            sc = sc.repeat_interleave(block[0], -2)[..., :out, :].repeat_interleave(block[1], -1)[..., :inp]
            return (tc.float() * sc).to(torch.bfloat16)

        if t.dim() == 2:
            return deq(t, s)
        res = torch.empty(t.shape, dtype=torch.bfloat16, device=dev)  # stacked experts, in slices
        for e in range(0, t.shape[0], 32):
            res[e:e + 32] = deq(t[e:e + 32], s[e:e + 32])
        return res


# transformers' conversion mapping for hy_v4_flash (checkpoint name -> module name), reversed. This is the
# hy_v4_flash entry of transformers' conversion_mapping.py as of the Hy4.1 PR head (aac86b4).
_RENAMES = [
    (".self_attn.sinks", ".self_attn.learnable_sink_param"),
    (".self_attn.gate_proj.weight", ".self_attn.linear_gate.weight"),
    (".post_self_attn_layernorm.weight", ".self_attn.post_proj_norm.weight"),
    (".post_mlp_layernorm.weight", ".mlp.post_fc2_norm.weight"),
    (".mlp.pre_expert_proj.weight", ".mlp.routed_expert_down_proj.weight"),
    (".mlp.post_expert_proj.weight", ".mlp.routed_expert_up_proj.weight"),
    (".mlp.post_experts_norm.weight", ".mlp.combine_output_norm.weight"),
    (".self_attn.indexer.wq_b.weight", ".self_attn.compressed_indexer.query_projection.weight"),
    (".self_attn.indexer.selector.weights_proj.weight", ".self_attn.compressed_indexer.head_weight_projection.weight"),
    (".self_attn.indexer.wk.weight", ".self_attn.compressed_indexer.token_key_projection.weight"),
    (".self_attn.indexer.k_norm.weight", ".self_attn.compressed_indexer.token_key_norm.weight"),
    (".self_attn.indexer.key_compressor.position_bias", ".self_attn.compressed_indexer.intra_group_ape"),
    (".self_attn.indexer.key_compressor.gate_proj.weight", ".self_attn.compressed_indexer.key_gate_projection.weight"),
    (".self_attn.indexer.key_compressor.value_proj.weight", ".self_attn.compressed_indexer.key_value_projection.weight"),
    (".self_attn.indexer.key_compressor.norm.weight", ".self_attn.compressed_indexer.key_norm.weight"),
    (".attn_hc.fn", ".hc_attn_layer.hc_pre.hc_fn"),
    (".attn_hc.base", ".hc_attn_layer.hc_pre.hc_base"),
    (".attn_hc.scale", ".hc_attn_layer.hc_pre.hc_scale"),
    (".ffn_hc.fn", ".hc_mlp_layer.hc_pre.hc_fn"),
    (".ffn_hc.base", ".hc_mlp_layer.hc_pre.hc_base"),
    (".ffn_hc.scale", ".hc_mlp_layer.hc_pre.hc_scale"),
    (".hc_head.hc_fn", ".hc_head.hc_head_fn"),
    (".hc_head.hc_base", ".hc_head.hc_head_base"),
    (".hc_head.hc_scale", ".hc_head.hc_head_scale"),
]


def checkpoint_name(L, key):
    full = f"model.layers.{L}.{key}"
    for mod, ck in _RENAMES:
        if full.endswith(mod):
            return full[: -len(mod)] + ck
    return full


class GgufExperts:
    """Routed experts of a GGUF build, dequantized to bf16 in the release's layout."""

    def __init__(self, paths):
        import gguf
        from gguf.quants import dequantize
        self.dequantize = dequantize
        self.t = {}
        for p in paths:
            for t in gguf.GGUFReader(p).tensors:
                self.t[t.name] = t

    def get(self, name, dev):
        t = self.t[name]
        a = self.dequantize(t.data, t.tensor_type)  # [experts, out, in] (gguf dims reversed)
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev).to(torch.bfloat16)


def layer_state(layer, L, ck, dev, block, gx=None):
    sd = {}
    for key, p in list(layer.named_parameters()) + list(layer.named_buffers()):
        if key not in layer.state_dict():
            continue  # non-persistent buffer: rebuilt by fix_buffers
        name = checkpoint_name(L, key)
        if key == "engram_layer.multi_head_embedding.embedding.weight":
            sd[key] = ck.host(name)  # stays in host memory
        elif gx is not None and key == "mlp.experts.gate_up_proj":
            sd[key] = torch.cat([gx.get(f"blk.{L}.ffn_gate_exps.weight", dev), gx.get(f"blk.{L}.ffn_up_exps.weight", dev)],
                                dim=1)
        elif gx is not None and key == "mlp.experts.down_proj":
            sd[key] = gx.get(f"blk.{L}.ffn_down_exps.weight", dev)
        else:
            # As stored (assign=True keeps the checkpoint's dtype: bf16, or fp32 where the release keeps fp32,
            # which are the modules transformers keeps in fp32), fp8 dequantized to bf16.
            sd[key] = ck.get(name, dev, block)
    return sd


def fix_buffers(layer, cfg, dev):
    """Non-persistent buffers left on meta by the meta-device construction, rebuilt as _init_weights does."""
    for name, mod in layer.named_modules():
        if isinstance(mod, hym.HYV4FlashEngramEmbedding):
            mod.offsets = mod.head_offsets().to(dev)
        elif isinstance(mod, hym.HYV4FlashEngramLayer):
            mod.head_vocab_sizes = torch.tensor(mod.config_head_vocab_sizes, device=dev)
            compressed = int(mod.lookup_table.max()) + 1
            mod.hash_multipliers = mod.draw_hash_multipliers(compressed).to(dev)
    left = [n for n, b in list(layer.named_parameters()) + list(layer.named_buffers()) if b.is_meta]
    if left:
        raise SystemExit(f"tensors left on meta: {left}")


def eager_attention_fp32(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """hym.eager_attention_forward with the scores, softmax and value sum in fp32."""
    q, k, v = query.float(), key.float(), value.float()
    w = torch.matmul(q, k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w + attention_mask.float().clamp(min=-1e30)
    if module.sinks is not None:
        w = torch.cat([w, module.sinks.float().reshape(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[-2], -1)], -1)
    p = torch.softmax(w - w.max(dim=-1, keepdim=True).values, dim=-1)
    if module.sinks is not None:
        p = p[..., :-1]
    o = torch.matmul(p, v).to(value.dtype)
    return o.transpose(1, 2).contiguous(), p


def mask_for(layer_type, s0, s1, window, dev, dtype):
    """The additive mask transformers' create_causal_mask / create_sliding_window_causal_mask gives a call over
    positions [s0, s1) for this layer type's cache: indexed layers hold every position, sliding layers return the
    last window - 1 cached positions plus the call's own."""
    q = torch.arange(s0, s1, device=dev).unsqueeze(1)
    if layer_type == "sliding_attention":
        off = s0 - min(s0, window - 1)
        k = torch.arange(off, s1, device=dev).unsqueeze(0)
        ok = (k <= q) & (k > q - window)
    else:
        k = torch.arange(0, s1, device=dev).unsqueeze(0)
        ok = k <= q
    m = torch.zeros(ok.shape, dtype=dtype, device=dev).masked_fill(~ok, torch.finfo(dtype).min)
    return m[None, None]


def ngram_tokens(ids, n, pad):
    """HYV4FlashTextModel.build_ngram_tokens for one document: [S, n] = (t, t-1, ..., t-n+1), pad before the start."""
    S = ids.shape[0]
    cols = [ids]
    for o in range(1, n):
        prev = torch.full_like(ids, pad)
        prev[o:] = ids[: S - o]
        cols.append(prev)
    return torch.stack(cols, -1)


_VIT_RENAMES = [  # HYV4VLVisionModel key -> checkpoint name (transformers' hy_v4_vl conversion mapping, reversed)
    (r"^layers\.(\d+)\.layer_norm1\.", r"vit.layers.\1.input_layernorm."),
    (r"^layers\.(\d+)\.layer_norm2\.", r"vit.layers.\1.post_attention_layernorm."),
    (r"\.mlp\.fc1\.", ".mlp.dense_h_to_4h."),
    (r"\.mlp\.fc2\.", ".mlp.dense_4h_to_h."),
    (r"^patch_merger\.before_rms\.", "vit.perceive.norm."),
    (r"^patch_merger\.proj_conv\.", "vit.perceive.proj.0."),
    (r"^patch_merger\.proj_out\.", "vit.perceive.proj.2."),
    (r"^patch_merger\.", "vit.perceive."),
    (r"^(?!vit\.)", "vit."),
]


def vit_name(key):
    import re
    for a, b in _VIT_RENAMES:
        key = re.sub(a, b, key)
    return key


def vision_inputs(args, full, ck, dev, block):
    """The processor's ids / pixel_values / grid for one image turn, the tower's rows, get_rope_index's positions."""
    import types
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.models.hy_v4_vl import modeling_hy_v4_vl as hvl
    proc = AutoProcessor.from_pretrained(args.ckpt)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.question}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[text], images=[Image.open(args.image)], return_tensors="pt")
    ids = enc["input_ids"][0]
    grid = enc["image_grid_thw"]
    vcfg = full.vision_config
    vcfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        tower = hvl.HYV4VLVisionModel(vcfg)
    sd = {k: ck.get(vit_name(k), dev, block) for k in tower.state_dict()}
    tower.load_state_dict(sd, strict=True, assign=True)
    left = [n for n, b in list(tower.named_parameters()) + list(tower.named_buffers()) if b.is_meta]
    if left:
        raise SystemExit(f"vision tower tensors left on meta: {left}")
    tower.eval()
    dt = torch.float32 if args.vision_fp32 else torch.bfloat16
    tower = tower.to(dt)
    with torch.no_grad():
        rows = tower(enc["pixel_values"].to(dev).to(dt), grid_thw=grid.to(dev)).pooler_output.squeeze(0)
        rows = rows.to(torch.bfloat16)
    rows.contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(args.out, "rows.bin"))
    del tower, sd
    torch.cuda.empty_cache()
    mm = (ids == full.image_token_id).int().unsqueeze(0)
    fake = types.SimpleNamespace(config=full)
    fake.get_vision_position_ids = types.MethodType(hym.HYV4FlashModel.get_vision_position_ids, fake)
    positions, delta = hym.HYV4FlashModel.get_rope_index(fake, ids.unsqueeze(0), mm, image_grid_thw=grid)
    positions.to(torch.int32).numpy().tofile(os.path.join(args.out, "positions.bin"))
    print(f"image: grid {grid.tolist()}, {int(mm.sum())} pads, {len(ids)} tokens, rope delta {int(delta)}", flush=True)
    return {"ids": ids.numpy().astype(np.int64), "grid": grid[0].tolist(), "rows": rows, "positions": positions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/scratch/models/hy4-flash-fp8")
    ap.add_argument("--ids", help="uint32 token ids")
    ap.add_argument("--prompt", type=int, help="prompt length within --ids")
    ap.add_argument("--image", help="an image for one user turn (with --question), instead of --ids")
    ap.add_argument("--question", default="Describe this image.")
    ap.add_argument("--vision-fp32", action="store_true", help="the vision tower in fp32 (rows rounded to bf16 for the "
                    "LM): with --attn-fp32, the image path's noise-floor twin")
    ap.add_argument("--decode", type=int, default=0, help="teacher-forced decode steps after the prompt")
    ap.add_argument("--prefill-chunk", type=int, default=0, help="push the prompt through in calls of this many "
                    "tokens (0: one call); eager attention takes heads x S x S bf16 scores per call")
    ap.add_argument("--layers", type=int, default=None, help="run only the first N layers (no logits)")
    ap.add_argument("--dump-layers", default="all", help="'all', 'none' or a comma list")
    ap.add_argument("--attn-fp32", action="store_true", help="fp32 scores / softmax (the noise-floor twin)")
    ap.add_argument("--experts-gguf", default=None, help="comma-separated GGUF shards to take the routed experts from")
    ap.add_argument("--experts-fp8-block", action="store_true",
                    help="BF16 release: quantize the routed experts to e4m3 + bf16 128x128 blocks as unholy loads them")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global QUANT_EXPERTS
    QUANT_EXPERTS = args.experts_fp8_block

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda", 0)
    full = HYV4FlashConfig.from_pretrained(args.ckpt)
    cfg = full.text_config
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"  # transformers' reference per-expert loop
    if args.attn_fp32:
        hym.eager_attention_forward = eager_attention_fp32
    with open(os.path.join(args.ckpt, "config.json")) as f:
        # FP8 releases carry quantization_config; the BF16 release (Hy4.1 flash) has no scales to block-dequantize.
        block = json.load(f)["text_config"].get("quantization_config", {}).get("weight_block_size", [128, 128])
    ck = Ckpt(args.ckpt)
    gx = GgufExperts(args.experts_gguf.split(",")) if args.experts_gguf else None
    dt = torch.bfloat16

    image = None
    if args.image:
        image = vision_inputs(args, full, ck, dev, block)
        ids_all = image["ids"]
        args.prompt, args.decode = len(ids_all), 0
    elif args.ids is None or args.prompt is None:
        raise SystemExit("--ids and --prompt, or --image")
    else:
        ids_all = np.fromfile(args.ids, dtype=np.uint32).astype(np.int64)
    P, S = args.prompt, args.prompt + args.decode
    ids = torch.tensor(ids_all[:S], device=dev)
    # RoPE / indexer positions [3, 1, S]: the three planes equal for text, get_rope_index's with an image
    positions = (image["positions"].to(dev) if image is not None
                 else torch.arange(S, device=dev).view(1, 1, -1).expand(3, 1, -1))
    n_layers = args.layers if args.layers is not None else cfg.num_hidden_layers
    dump = (set(range(n_layers)) if args.dump_layers == "all" else set()
            if args.dump_layers == "none" else {int(x) for x in args.dump_layers.split(",")})

    with torch.no_grad():
        from transformers.masking_utils import create_compression_mask, create_sliding_window_causal_mask
        rope = hym.HYV4FlashRotaryEmbedding(cfg).to(dev)
        embed = ck.get("model.embed_tokens.weight", dev, block)
        e = embed[ids]
        if image is not None:  # masked_scatter of the image rows over the pad tokens
            pads = ids == full.image_token_id
            if int(pads.sum()) != image["rows"].shape[0]:
                raise SystemExit("image rows and pad tokens differ")
            e[pads] = image["rows"].to(e.dtype)
        h = e.unsqueeze(0).unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()  # [1, S, hc, hidden]
        ple_input_ids = ngram_tokens(ids, cfg.ngram_size, cfg.ple_pad_id).unsqueeze(0)  # [1, S, n]
        ple_mask = ((ids != full.image_token_id) & (ids != full.video_token_id) & (ids != cfg.ple_pad_id)).unsqueeze(0)
        # The full-sequence masks the new HYV4FlashTextModel builds (no cache: one call per layer).
        mask_kwargs = {"config": cfg, "inputs_embeds": e.unsqueeze(0), "attention_mask": None, "cache": None,
                       "position_ids": None}
        causal_masks = {"indexed_attention": create_compression_mask(**mask_kwargs),
                        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs)}
        del embed, e
        routing = {}

        for L in range(n_layers):
            t0 = time.time()
            with torch.device("meta"):
                layer = hym.HYV4FlashDecoderLayer(cfg, L)
            layer.load_state_dict(layer_state(layer, L, ck, dev, block, gx), strict=True, assign=True)
            fix_buffers(layer, cfg, dev)
            layer.eval()
            lt = layer.attention_type
            t_load = time.time() - t0

            picks = []
            hook = None
            if isinstance(layer.mlp, hym.HYV4FlashMoE):
                hook = layer.mlp.gate.register_forward_hook(lambda m, i, o: picks.append(o[2].flatten().cpu()))

            cos, sin = rope(h, position_ids=positions, layer_type=lt)
            h = layer(
                h,
                attention_mask=causal_masks[lt],
                position_ids=positions,
                cache=None,
                use_cache=False,
                position_embeddings=(cos, sin),
                ple_input_ids=ple_input_ids,
                ple_mask=ple_mask,
            )
            if hook is not None:
                hook.remove()
                routing[L] = torch.bincount(torch.cat(picks), minlength=cfg.num_local_experts).tolist()
            del layer
            torch.cuda.empty_cache()
            print(f"layer {L:2d} ({lt:>17s}): load {t_load:5.1f} s  run {time.time() - t0 - t_load:5.1f} s"
                  f"  |h| {h.float().norm():.4e}", flush=True)
            if L in dump:
                h[0].contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(args.out, f"h_{L:03d}.bin"))

        meta = {"S": S, "prompt": P, "decode": args.decode, "ids": ids_all[:S].tolist(), "ckpt": args.ckpt,
                "layers": n_layers, "attn_fp32": args.attn_fp32, "experts_gguf": args.experts_gguf,
                "transformers": transformers.__version__,
                "torch": torch.__version__}
        if image is not None:
            meta.update({"image": args.image, "question": args.question, "grid": image["grid"]})
        if n_layers == cfg.num_hidden_layers:
            with torch.device("meta"):
                head = hym.HYV4FlashHyperHead(cfg)
                norm = hym.HYV4FlashRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            head.load_state_dict({"hc_fn": ck.get("model.hc_head.hc_head_fn", dev, block).float(),
                                  "hc_base": ck.get("model.hc_head.hc_head_base", dev, block).float(),
                                  "hc_scale": ck.get("model.hc_head.hc_head_scale", dev, block).float()},
                                 strict=True, assign=True)
            norm.load_state_dict({"weight": ck.get("model.norm.weight", dev, block)}, strict=True, assign=True)
            x = norm(head(h))
            w = ck.get("lm_head.weight", dev, block).float()  # the LM head is kept in fp32
            logits = F.linear(x.float(), w)[0]
            logits.cpu().numpy().tofile(os.path.join(args.out, "logits.bin"))
            am = logits.argmax(-1).tolist()
            meta["argmax_after_prompt"] = am[P - 1]
            meta["teacher_forced_argmax"] = am[P - 1:]
            print(f"argmax after prompt: {am[P - 1]}; teacher-forced argmax: {am[P - 1:]}")
        with open(os.path.join(args.out, "routing.json"), "w") as f:
            json.dump(routing, f)
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(meta, f)


if __name__ == "__main__":
    main()
