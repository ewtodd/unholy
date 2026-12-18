"""NemoChonk Nano oracle (mistralai/NemoChonk-Nano-95B-A7B-Preview): plain PyTorch on the CPU, block-streamed,
teacher-forced, with the arithmetic of Mistral's reference (vLLM fork github.com/mistral/Mistral5-NemoChonk-Preview,
`vllm/models/mistral/mistral_large5/nvidia/`, which serves this Mistral-format checkpoint).

    /work/env/nemochonk/bin/python -I tools/ref/nemochonk_oracle/run.py \
        --ckpt /scratch/models/nemochonk-nano-95b-a7b-preview --ids ids.bin --prompt 1024 --out DIR [--fp32]

No transformers implementation exists, so this is written from the fork's modules (file names below are theirs).
Every position goes through one block at a time (its weights read, used, freed): the logits of all positions in one
pass, as a prefill of the whole sequence.

The model (params.json): 72 sublayers in `hybrid_layer_pattern`, grouped into 44 blocks of one mixer (`M` gated
DeltaProduct, `*` sparse MQA) and at most one feed-forward (`-` dense, `E` latent MoE) after it
(common/layer_pattern.py). The residual is 3 streams of 3072 (wide_residual.py): a branch reads
`RMSNorm(sum_k bf16(sigmoid(read_k)) X_k)`, writes `X_k <- bf16(X_k r_k + 2 sigmoid(write_k) U)` with
`r_k = 1 - 0.1 sigmoid(-retention_k)`. In a MoE block the router and the routed experts read the block's input
streams (the shortcut read), the shared expert the streams after the mixer's write (model.py).

The reference's numerics, reproduced here (activations are fp32 tensors holding bf16 values; `rb` rounds to bf16):
- MXFP8 linears (attention q/k/v/o, the indexer's q, shared experts, dense MLPs): weights e4m3(w / s) * s at load
  (model.py quantize_weight_to_mxfp8, s the shipped power-of-two `qscale_weight` per 1x32), inputs quantized to MXFP8
  per 1x32 with the scale rounded up to a power of two (wide_residual.py _rms_norm_store), fp32 accumulation, bf16 out.
- bf16 linears (GDP projections, latent projections, indexer k / weights, the router in fp32, the LM head in fp32).
- Routed experts: MXFP4 (e2m1 nibbles, low nibble first; e8m0 scale per 32) x MXFP8 activations, both GEMMs
  (mxfp4_routed_experts.py); activation relu(bf16(16 tanh(x / 16)))^2 (moe.py clamped_relu2). Dense / shared:
  bf16(relu(16 tanh(x / 16))^2) (mlp.py).
- Router (moe.py sigmoid_bias_routing, bias in score space): fp32 logits, top 10 of sigmoid + bias, weights the
  sigmoids renormalized x 3.16. Latent: bf16 down 3072 -> 768, experts, RMSNorm(768), bf16 up.
- GDP (gdp.py): q / k / v / gate one bf16 GEMM; decay / beta one; causal conv (4) + silu on q|k|v (bf16 out);
  g = -exp(A_log) softplus(decay + dt_bias), beta = sigmoid (fp32); per token the state [64 x 128] per head decays
  once, then takes 3 delta steps (L2-normed keys, eps 1e-6), and is read with the L2-normed q x 128^-0.5 (the
  recurrence of the fork's tests/models/nemotron_shortcut/test_gdp_kernels.py); gated RMSNorm per 64 (silu gate,
  before the norm), bf16 o_proj.
- Sparse MQA (sparse_mqa.py, sparse_mqa_fp8_cache.py, indexer.py): NoPE, 16 heads x 256, one KV head; K and V
  stored e4m3 with a power-of-two scale per 128 (rounded up); the indexer: q = MXFP8 wq_b(LayerNorm(x)) per head
  e4m3 (ue8m0 scale up), k = LayerNorm(bf16 wk x) e4m3 per token (ue8m0 up), score = sum_h w_h q_scale 128^-0.5
  4^-0.5 relu(q_h . k); top 2048 of the causal positions; softmax(q . k 256^-0.5) over them.

Images (--images CASE, made by tools/ref/nemochonk_vision_case.py): the Pixtral encoder as vLLM runs it
(model_executor/models/pixtral.py with the NemoChonk wrapper's settings): patches [3 x 14 x 14] in raster order through
the patch conv (a bf16 linear), RMSNorm (eps 1e-5, vLLM's order: bf16(bf16(x rstd) w)); 30 blocks of
x + wo(attn(RoPE-2D(q), RoPE-2D(k), v)) over the norm, then x + w2(bf16(silu(w1 h) w3 h)) over the norm; attention over
the whole image, 16 heads of 128, softmax(q k^T / sqrt(128)) in fp32; RoPE-2D on interleaved pairs, pair i turned by
row * f[2i] (i < 32) or col * f[2(i - 32) + 1], f[j] = 10000^(-2j / 128), the complex product in fp32 then bf16. Then
RMSNorm (the text norm_eps), the 2 x 2 patch merger (unfold channel-major, a bf16 linear 8192 -> 2048) and the adapter
(w_out(gelu_tanh(w_in x)), no biases). The rows replace the [IMG] tokens' embeddings in order (all three streams);
image_rows.bin (f32 [rows, 3072]) keeps them.

--fp32: the same with no bf16 rounding anywhere (quantization points kept): the twin whose distance from the plain
run is the oracle's own noise floor.

Outputs in --out: meta.json, logits.bin (f32 [S, vocab]), stats (mean NLL and top-1 against the next id) in
meta.json, blocks/h_BBB.bin (f32 [S, 3, 3072]) for --dump-blocks, routing.json (per MoE block, picks per expert).
"""
import argparse
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
E4M3 = torch.float8_e4m3fn
_DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
MIXERS = {"M": "gdp", "*": "attention"}
FFNS = {"-": "dense", "E": "moe"}


class Ckpt:
    """Raw reader of the consolidated shards: tensors by offset, one at a time."""

    def __init__(self, root):
        self.root = root
        self.where = json.load(open(os.path.join(root, "consolidated.safetensors.index.json")))["weight_map"]
        self.headers = {}
        for shard in sorted(set(self.where.values())):
            with open(os.path.join(root, shard), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self.headers[shard] = (8 + n, h)

    def has(self, name):
        return name in self.where

    def get(self, name):
        shard = self.where[name]
        base, h = self.headers[shard]
        meta = h[name]
        lo, hi = meta["data_offsets"]
        with open(os.path.join(self.root, shard), "rb") as f:
            f.seek(base + lo)
            buf = bytearray(f.read(hi - lo))
        return torch.frombuffer(buf, dtype=_DT[meta["dtype"]]).reshape(meta["shape"])

    def f32(self, name):
        return self.get(name).float()


def parse_blocks(pattern):
    """[(mixer, ffn or None, [sublayer indices])] (common/layer_pattern.py)."""
    blocks = []
    for i, ch in enumerate(pattern):
        if ch in MIXERS:
            blocks.append([MIXERS[ch], None, [i]])
        elif ch in FFNS and blocks and blocks[-1][1] is None:
            blocks[-1][1] = FFNS[ch]
            blocks[-1][2].append(i)
        else:
            raise ValueError(f"unexpected {ch!r} at {i} of {pattern!r}")
    return blocks


# ---------------------------------------------------------------- numerics

class Num:
    def __init__(self, fp32):
        self.fp32 = fp32

    def rb(self, x):
        return x if self.fp32 else x.to(BF16).float()


def pow2_up(s):
    """Smallest power of two >= s (s >= 0, fp32), as fp32; 0 stays 0 (the kernels' bit trick)."""
    bits = s.contiguous().view(torch.int32)
    return ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)


def mxfp8_act(x):
    """Dynamic MXFP8 of the last dim, blocks of 32, scale = amax / 448 rounded up to a power of two (e8m0)."""
    shape = x.shape
    y = x.reshape(*shape[:-1], shape[-1] // 32, 32)
    s = (y.abs().amax(-1, keepdim=True) * (1.0 / 448.0)).contiguous()
    bits = s.view(torch.int32)
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    up = (m != 0) & ((e != 0) | (m > 0x400000))
    e8 = torch.clamp(e + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros_like(s), ((254 - e8) << 23).view(torch.float32))
    scale = torch.where(e8 == 0, torch.zeros_like(s), (e8 << 23).view(torch.float32))
    q = (y * inv).clamp(-448.0, 448.0).to(E4M3).float()
    return (q * scale).reshape(shape)


def e4m3_pow2(x, group, floor=0.0):
    """e4m3 with one power-of-two scale (rounded up from amax / 448) per `group` values of the last dim: (q, scale)
    with x ~ q * scale."""
    shape = x.shape
    y = x.reshape(*shape[:-1], shape[-1] // group, group)
    amax = y.abs().amax(-1, keepdim=True).clamp_min(floor)
    scale = pow2_up(amax / 448.0)
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q = (y * inv).clamp(-448.0, 448.0).to(E4M3).float()
    return q.reshape(shape), scale.squeeze(-1)


def mxfp8_weight(w, qscale):
    """model.py quantize_weight_to_mxfp8, dequantized: e4m3(clamp(w / s)) * s (exact in fp32)."""
    out, inn = w.shape
    m, n = qscale.shape
    s = qscale.float().view(m, 1, n, 1)
    q = (w.float().view(m, out // m, n, inn // n) / s).clamp(-448.0, 448.0).to(E4M3).float()
    return (q * s).reshape(out, inn)


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def mxfp4_weight(packed, scale):
    """[out, in/2] u8 (low nibble = even column) + [out, in/32] e8m0 -> fp32 [out, in] (exact)."""
    out = packed.shape[0]
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    vals = torch.stack([_E2M1[lo], _E2M1[hi]], dim=-1).reshape(out, -1)
    s = torch.exp2(scale.float() - 127.0)
    return (vals.view(out, scale.shape[1], 32) * s.unsqueeze(-1)).reshape(out, -1)


# ---------------------------------------------------------------- model pieces

class Model:
    def __init__(self, ck, params, num):
        self.ck = ck
        self.p = params
        self.num = num
        self.eps = params["norm_eps"]
        self.max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
        self.streams = params["residual"]["wide_residual"]["num_residuals"]
        self.blocks = parse_blocks(params["hybrid_layer_pattern"])
        moe = params["moe"]
        self.topk = moe["num_experts_per_tok"]
        self.routed_scale = moe["routed_scale"]
        assert moe["router_bias_space"] == "score" and moe["renorm_strategy"] == "NORMALIZED_SIGMOID"
        self.clamp = params["squared_relu_tanh_clamp_scale"]
        g = params["gdp"]
        self.gdp_heads, self.gdp_k, self.gdp_v, self.gdp_n = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g[
            "num_householder"]
        self.heads, self.head_dim = params["n_heads"], params["head_dim"]
        d = params["dsa"]
        self.index_topk, self.index_heads, self.index_dim = d["topk"], d["n_heads"], d["head_dim"]
        self.index_eps = d["norm_eps"]

    # weights of a block: name relative to "layers.{i}." for any of its sublayers
    def wname(self, subs, rest):
        for i in subs:
            n = f"layers.{i}.{rest}"
            if self.ck.has(n):
                return n
        return None

    def w(self, subs, rest):
        n = self.wname(subs, rest)
        if n is None:
            raise KeyError(f"{rest} in sublayers {subs}")
        return self.ck.f32(n)

    def w_lin(self, subs, rest):
        """A linear's weight as the reference serves it: MXFP8-dequantized if it ships a qscale, else bf16."""
        n = self.wname(subs, rest + ".weight")
        sn = self.wname(subs, rest + ".qscale_weight")
        if sn is not None:
            return mxfp8_weight(self.ck.get(n), self.ck.get(sn)), True
        return self.ck.f32(n), False

    def linear(self, x, w, mx8):
        if mx8:
            x = mxfp8_act(x)
        return self.num.rb(x @ w.T)

    def rmsnorm(self, x, w, eps=None):
        eps = self.eps if eps is None else eps
        var = (x * x).mean(-1, keepdim=True)
        return self.num.rb(x * torch.rsqrt(var + eps) * w)

    def layernorm(self, x, w, b, eps):
        return self.num.rb(F.layer_norm(x, (x.shape[-1],), w, b, eps))

    # wide residual
    def read(self, X, logit, norm_w):
        f = self.num.rb(torch.sigmoid(logit.float()))
        mix = f[0] * X[:, 0]
        for k in range(1, self.streams):
            mix = mix + f[k] * X[:, k]
        return self.rmsnorm(self.num.rb(mix), norm_w)

    def write(self, X, update, write_logit, retention_logit):
        wr = 2.0 * torch.sigmoid(write_logit.float())
        ret = 1.0 - self.max_forget * torch.sigmoid(-retention_logit.float())
        return self.num.rb(X * ret.view(1, -1, 1) + update.unsqueeze(1) * wr.view(1, -1, 1))

    def clamped_relu2_dense(self, x):
        c = self.clamp * torch.tanh(x / self.clamp)
        return self.num.rb(torch.relu(c).square())

    def clamped_relu2_moe(self, x):
        c = self.num.rb(self.clamp * torch.tanh(x / self.clamp))
        return self.num.rb(torch.relu(c).square())

    def mlp(self, x, subs, prefix):
        w1, q1 = self.w_lin(subs, prefix + ".w1")
        h = self.clamped_relu2_dense(self.linear(x, w1, q1))
        del w1
        w2, q2 = self.w_lin(subs, prefix + ".w2")
        return self.linear(h, w2, q2)

    # GDP mixer
    def gdp(self, x, subs):
        T = x.shape[0]
        H, K, V, N = self.gdp_heads, self.gdp_k, self.gdp_v, self.gdp_n
        Wqkvg = torch.cat([self.w(subs, f"attention.{n}.weight") for n in ("wq", "wk", "wv", "wo_gate")])
        qkvg = self.linear(x, Wqkvg, False)
        del Wqkvg
        qd, kd, vd = H * K, H * N * K, H * N * V
        mixed, gate = qkvg[:, : qd + kd + vd], qkvg[:, qd + kd + vd:]
        db = self.linear(x, torch.cat([self.w(subs, "attention.w_decay.weight"),
                                       self.w(subs, "attention.w_beta.weight")]), False)
        decay, beta_logits = db[:, :H], db[:, H:].view(T, H, N)
        conv_w = torch.cat([self.w(subs, f"attention.{n}_conv1d.weight") for n in ("q", "k", "v")])  # [C, 4]
        width = conv_w.shape[1]
        padded = torch.cat([mixed.new_zeros(width - 1, mixed.shape[1]), mixed])
        acc = torch.zeros_like(mixed)
        for i in range(width):
            acc = acc + padded[i: i + T] * conv_w[:, i]
        mixed = self.num.rb(F.silu(acc))
        q = mixed[:, :qd].view(T, H, K)
        k = mixed[:, qd: qd + kd].view(T, H, N, K)
        v = mixed[:, qd + kd:].view(T, H, N, V)
        A_log = self.w(subs, "attention.decay.A_log")
        dt_bias = self.w(subs, "attention.decay.dt_bias")
        g = -A_log.exp() * F.softplus(decay + dt_bias)  # [T, H] log decay
        beta = torch.sigmoid(beta_logits)  # [T, H, N]

        def l2(t):
            return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)

        qn, kn = l2(q), l2(k)
        decay_f = g.exp()
        S = torch.zeros(H, V, K)
        out = torch.empty(T, H, V)
        scale = K ** -0.5
        for t in range(T):
            S.mul_(decay_f[t].view(H, 1, 1))
            for j in range(N):
                key = kn[t, :, j]  # [H, K]
                residual = v[t, :, j] - torch.einsum("hvk,hk->hv", S, key)
                S.add_((beta[t, :, j].view(H, 1) * residual).unsqueeze(-1) * key.unsqueeze(1))
            out[t] = torch.einsum("hvk,hk->hv", S, qn[t]) * scale
        o = self.num.rb(out)
        # gated RMSNorm per head (norm_before_gate=False: x * silu(gate), then the norm)
        y = o * F.silu(gate.view(T, H, V))
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        y = self.num.rb(y.reshape(T, H * V) * self.w(subs, "attention.o_norm.weight"))
        return self.linear(y, self.w(subs, "attention.wo.weight"), False)

    # sparse MQA mixer
    def attention(self, x, subs, stats):
        T = x.shape[0]
        Wq, _ = self.w_lin(subs, "attention.wq")
        Wk, _ = self.w_lin(subs, "attention.wk")
        Wv, _ = self.w_lin(subs, "attention.wv")
        xq = mxfp8_act(x)
        q = self.num.rb(xq @ Wq.T).view(T, self.heads, self.head_dim)
        k = self.num.rb(xq @ Wk.T)
        v = self.num.rb(xq @ Wv.T)
        del Wq, Wk, Wv
        kq, ks = e4m3_pow2(k, 128)
        vq, vs = e4m3_pow2(v, 128)
        k_c = (kq.view(T, 2, 128) * ks.unsqueeze(-1)).view(T, -1)
        v_c = (vq.view(T, 2, 128) * vs.unsqueeze(-1)).view(T, -1)

        # indexer
        qin = self.layernorm(x, self.w(subs, "attention.indexer.q_input_norm.weight"),
                             self.w(subs, "attention.indexer.q_input_norm.bias"), self.index_eps)
        Wqb, _ = self.w_lin(subs, "attention.indexer.wq_b")
        qi = self.linear(qin, Wqb, True).view(T, self.index_heads, self.index_dim)
        kw = self.linear(x, torch.cat([self.w(subs, "attention.indexer.wk.weight"),
                                       self.w(subs, "attention.indexer.weights_proj.weight")]), False)
        ki = self.layernorm(kw[:, : self.index_dim], self.w(subs, "attention.indexer.k_norm.weight"),
                            self.w(subs, "attention.indexer.k_norm.bias"), self.index_eps)
        wts = kw[:, self.index_dim:]
        qi_q, qi_s = e4m3_pow2(qi, 128, floor=1e-10)  # per head: scale [T, heads, 1]
        wts = wts * qi_s[..., 0] * (self.index_dim ** -0.5 * self.index_heads ** -0.5)
        ki_q, ki_s = e4m3_pow2(ki, 128, floor=1e-10)
        ki_c = ki_q * ki_s

        out = torch.empty(T, self.heads, self.head_dim)
        chunk = 256
        pos = torch.arange(T)
        sparse_rows = 0
        for t0 in range(0, T, chunk):
            t1 = min(T, t0 + chunk)
            causal = pos[None, :] <= pos[t0:t1, None]  # [c, T]
            if t1 > self.index_topk:
                score = torch.einsum("chd,sd->chs", qi_q[t0:t1], ki_c).relu()
                score = (score * wts[t0:t1].unsqueeze(-1)).sum(1)
                score = score.masked_fill(~causal, float("-inf"))
                sel = torch.zeros_like(causal)
                top = score.topk(self.index_topk, dim=-1).indices
                sel.scatter_(1, top, True)
                sel &= causal
                dense = (pos[t0:t1] < self.index_topk).unsqueeze(-1)
                sel = torch.where(dense, causal, sel)
                sparse_rows += int((~dense).sum())
            else:
                sel = causal
            att = torch.einsum("chd,sd->chs", q[t0:t1], k_c) * (self.head_dim ** -0.5)
            att = att.masked_fill(~sel.unsqueeze(1), float("-inf")).softmax(-1)
            out[t0:t1] = torch.einsum("chs,sd->chd", att, v_c)
        stats["sparse_rows"] = stats.get("sparse_rows", 0) + sparse_rows
        o = self.num.rb(out).view(T, -1)
        Wo, _ = self.w_lin(subs, "attention.wo")
        return self.linear(o, Wo, True)

    # latent MoE
    def moe(self, shortcut, ffn_in, subs, routing):
        T = shortcut.shape[0]
        logits = shortcut @ self.w(subs, "gate.weight").T  # fp32 router
        scores = torch.sigmoid(logits)
        keys = scores + self.w(subs, "router_biases")
        ids = keys.topk(self.topk, dim=-1).indices
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * self.routed_scale
        r_in = self.linear(shortcut, self.w(subs, "routed_expert_down_proj.weight"), False)  # [T, 768]
        r_in_q = mxfp8_act(r_in)
        acc = torch.zeros_like(r_in)
        counts = torch.bincount(ids.flatten(), minlength=512)
        routing.append(counts.tolist())
        name_w1 = self.wname(subs, "experts.0.w1.weight")
        prefix = name_w1[: -len("0.w1.weight")]
        for e in counts.nonzero().flatten().tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            w1 = mxfp4_weight(self.ck.get(f"{prefix}{e}.w1.weight"), self.ck.get(f"{prefix}{e}.w1.weight_scale"))
            h = self.clamped_relu2_moe(self.num.rb(r_in_q[rows] @ w1.T))
            w2 = mxfp4_weight(self.ck.get(f"{prefix}{e}.w2.weight"), self.ck.get(f"{prefix}{e}.w2.weight_scale"))
            y = self.num.rb(mxfp8_act(h) @ w2.T)
            acc.index_add_(0, rows, y * wts[rows, slot].unsqueeze(-1))
        routed = self.rmsnorm(self.num.rb(acc), self.w(subs, "routed_expert_norm.weight"))
        routed = self.linear(routed, self.w(subs, "routed_expert_up_proj.weight"), False)
        shared = self.mlp(ffn_in, subs, "shared_experts")
        return routed + shared

    def block(self, X, b, stats, routing):
        mixer, ffn, subs = self.blocks[b]
        conn = "attention_connection"
        attn_read = self.w(subs, f"{conn}.reader.read_logit")
        x = self.read(X, attn_read, self.w(subs, "attention_norm.weight"))
        if ffn == "moe":
            shortcut = self.read(X, self.w(subs, "shortcut_moe_reader.read_logit"),
                                 self.w(subs, "shortcut_moe_pre_norm.weight"))
        y = self.gdp(x, subs) if mixer == "gdp" else self.attention(x, subs, stats)
        X = self.write(X, y, self.w(subs, f"{conn}.writer.write_logit"),
                       self.w(subs, f"{conn}.writer.discount.retention_logit"))
        if ffn is None:
            return X
        fconn = "ffn_connection"
        f_in = self.read(X, self.w(subs, f"{fconn}.reader.read_logit"), self.w(subs, "ffn_norm.weight"))
        if ffn == "moe":
            u = self.moe(shortcut, f_in, subs, routing)
        else:
            u = self.mlp(f_in, subs, "ffn.ffn")
        return self.write(X, u, self.w(subs, f"{fconn}.writer.write_logit"),
                          self.w(subs, f"{fconn}.writer.discount.retention_logit"))


class Vision:
    """The Pixtral encoder + patch merger + adapter (see the module docstring)."""

    def __init__(self, ck, params, num):
        self.ck, self.num = ck, num
        v = params["vision_encoder"]
        self.dim, self.heads, self.layers = v["hidden_size"], v["num_attention_heads"], v["num_hidden_layers"]
        self.patch, self.merge, self.theta = v["patch_size"], v["spatial_merge_size"], v["rope_theta"]
        self.head_dim = self.dim // self.heads
        self.text_eps = params["norm_eps"]
        hd = self.head_dim
        self.freqs = 1.0 / (self.theta ** (torch.arange(0, hd, 2).float() / hd))  # [64] fp32, as torch

    def rmsnorm(self, x, w, eps):
        var = (x * x).mean(-1, keepdim=True)
        return self.num.rb(self.num.rb(x * torch.rsqrt(var + eps)) * w)

    def lin(self, x, name):
        return self.num.rb(x @ self.ck.f32(name).T)

    def rope(self, x, cos, sin):  # x [N, H, 128]: pairs (2i, 2i + 1)
        a, b = x[..., 0::2], x[..., 1::2]
        out = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
        return self.num.rb(out)

    def encode(self, img):
        """img: float32 [3, H, W] (the processor's output) -> rows [H / 28 * W / 28, 3072]."""
        num, P, D, H = self.num, self.patch, self.dim, self.heads
        _, h, w = img.shape
        gh, gw = h // P, w // P
        x = img.reshape(3, gh, P, gw, P).permute(1, 3, 0, 2, 4).reshape(gh * gw, 3 * P * P)
        x = num.rb(x)
        wc = self.ck.f32("vision_encoder.patch_conv.weight").reshape(D, -1)
        x = num.rb(x @ wc.T)
        x = self.rmsnorm(x, self.ck.f32("vision_encoder.ln_pre.weight"), 1e-5)
        rows = torch.arange(gh).repeat_interleave(gw).float()
        cols = torch.arange(gw).repeat(gh).float()
        ang = torch.cat([torch.outer(rows, self.freqs[0::2]), torch.outer(cols, self.freqs[1::2])], -1)  # [N, 64]
        cos, sin = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
        scale = self.head_dim ** -0.5
        for i in range(self.layers):
            pre = f"vision_encoder.transformer.layers.{i}."
            hn = self.rmsnorm(x, self.ck.f32(pre + "attention_norm.weight"), 1e-5)
            q = self.lin(hn, pre + "attention.wq.weight").reshape(-1, H, self.head_dim)
            k = self.lin(hn, pre + "attention.wk.weight").reshape(-1, H, self.head_dim)
            v = self.lin(hn, pre + "attention.wv.weight").reshape(-1, H, self.head_dim)
            q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
            att = torch.empty_like(q)
            for hh in range(H):
                s = (q[:, hh] @ k[:, hh].T) * scale
                att[:, hh] = torch.softmax(s, -1) @ v[:, hh]
            att = num.rb(att.reshape(-1, D))
            x = num.rb(x + self.lin(att, pre + "attention.wo.weight"))
            hn = self.rmsnorm(x, self.ck.f32(pre + "ffn_norm.weight"), 1e-5)
            g, u = self.lin(hn, pre + "feed_forward.w1.weight"), self.lin(hn, pre + "feed_forward.w3.weight")
            a = num.rb(F.silu(g) * u)
            x = num.rb(x + self.lin(a, pre + "feed_forward.w2.weight"))
        y = self.rmsnorm(x, self.ck.f32("pre_mm_projector_norm.weight"), self.text_eps)
        m = self.merge
        y = y.reshape(gh // m, m, gw // m, m, D).permute(0, 2, 4, 1, 3).reshape(-1, D * m * m)
        z = self.lin(y, "patch_merger.merging_layer.weight")
        t = self.lin(z, "vision_language_adapter.w_in.weight")
        t = num.rb(F.gelu(t, approximate="tanh"))
        return self.lin(t, "vision_language_adapter.w_out.weight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", required=True, help="uint32 token ids (BOS first)")
    ap.add_argument("--prompt", type=int, required=True, help="positions run (the first N ids)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp32", action="store_true", help="no bf16 rounding (the noise-floor twin)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dump-blocks", default="", help="comma list of block indices whose output streams to dump")
    ap.add_argument("--blocks", type=int, default=0, help="run only the first N blocks (debugging; no logits)")
    ap.add_argument("--index-topk", type=int, default=0,
                    help="override the indexer's top-k (e.g. 1000000: dense attention, to check the selection)")
    ap.add_argument("--images", default="", help="a case directory of tools/ref/nemochonk_vision_case.py (images.json)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    ck = Ckpt(args.ckpt)
    params = json.load(open(os.path.join(args.ckpt, "params.json")))
    num = Num(args.fp32)
    m = Model(ck, params, num)
    if args.index_topk:
        m.index_topk = args.index_topk
    ids_all = np.fromfile(args.ids, dtype=np.uint32).astype(np.int64)
    ids = torch.from_numpy(ids_all[: args.prompt])
    S = ids.shape[0]
    dump = {int(b) for b in args.dump_blocks.split(",") if b}

    t0 = time.time()
    emb = ck.get("tok_embeddings.weight")
    X = emb[ids].float().unsqueeze(1).repeat(1, m.streams, 1)  # [S, 3, 3072]
    del emb
    if args.images:
        spec = json.load(open(os.path.join(args.images, "images.json")))
        vis = Vision(ck, params, num)
        rows = []
        for im in spec["images"]:
            pix = np.fromfile(os.path.join(args.images, im["file"]), dtype=np.float32).reshape(3, im["height"], im["width"])
            tv = time.time()
            rows.append(vis.encode(torch.from_numpy(pix)))
            print(f"image {im['file']}: {im['width']}x{im['height']} -> {rows[-1].shape[0]} rows, "
                  f"{time.time() - tv:.1f} s", flush=True)
        rows = torch.cat(rows)
        where = (ids == spec["image_token"]).nonzero()[:, 0]
        if where.numel() != rows.shape[0]:
            raise SystemExit(f"{where.numel()} image tokens in the first {S} ids but {rows.shape[0]} image rows")
        X[where] = rows.unsqueeze(1).repeat(1, m.streams, 1)
        rows.numpy().astype(np.float32).tofile(os.path.join(args.out, "image_rows.bin"))
    stats, routing = {}, []
    n_blocks = args.blocks or len(m.blocks)
    for b in range(n_blocks):
        tb = time.time()
        X = m.block(X, b, stats, routing)
        mixer, ffn, subs = m.blocks[b]
        print(f"block {b:2d} {mixer:9s} {str(ffn):5s} sublayers {subs} {time.time() - tb:6.1f} s "
              f"|X| {X.abs().mean():.4f}", flush=True)
        if b in dump:
            os.makedirs(os.path.join(args.out, "blocks"), exist_ok=True)
            X.numpy().astype(np.float32).tofile(os.path.join(args.out, "blocks", f"h_{b:03d}.bin"))
    meta = {"S": S, "fp32": args.fp32, "blocks_run": n_blocks, "ids": args.ids, "ckpt": args.ckpt,
            "index_topk": m.index_topk, "sparse_rows": stats.get("sparse_rows", 0), "images": args.images}
    if n_blocks == len(m.blocks):
        f = num.rb(torch.sigmoid(ck.f32("wide_residual_readout.read_logit")))
        mix = f[0] * X[:, 0]
        for k in range(1, m.streams):
            mix = mix + f[k] * X[:, k]
        h = m.rmsnorm(num.rb(mix), ck.f32("norm.weight"))
        out_w = ck.get("output.weight").float()  # the head in fp32 (unemb_logits_in_fp32)
        nxt = torch.from_numpy(ids_all[1: S + 1])
        nll, hits, counted = 0.0, 0, 0
        row_nll = []
        with open(os.path.join(args.out, "logits.bin"), "wb") as f:
            for r0 in range(0, S, 256):
                logits = h[r0: r0 + 256] @ out_w.T
                logits.numpy().tofile(f)
                n = max(0, min(logits.shape[0], nxt.shape[0] - r0))
                if n:
                    lp = torch.log_softmax(logits[:n], -1)
                    r = -lp.gather(1, nxt[r0: r0 + n, None])[:, 0]
                    row_nll.append(r)
                    nll += float(r.sum())
                    hits += int((logits[:n].argmax(-1) == nxt[r0: r0 + n]).sum())
                    counted += n
        if counted:
            meta["mean_nll"] = nll / counted
            meta["top1"] = hits / counted
            r = torch.cat(row_nll)
            meta["mean_nll_by_quarter"] = [float(c.mean()) for c in r.chunk(4)]
        meta["vocab"] = int(out_w.shape[0])
    with open(os.path.join(args.out, "routing.json"), "w") as f:
        json.dump(routing, f)
    meta["seconds"] = time.time() - t0
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
