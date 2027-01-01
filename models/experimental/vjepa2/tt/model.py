# SPDX-FileCopyrightText: © 2026 tt-vjepa2 contributors
# SPDX-License-Identifier: Apache-2.0
"""V-JEPA 2 (Meta, facebook/vjepa2-*) on one Tenstorrent chip with TTNN.

Reference: transformers.models.vjepa2.modeling_vjepa2 (VJEPA2Model, VJEPA2ForVideoClassification).
Parts: video encoder (ViT with 3D rotary positions), attentive pooler + classifier head, predictor.
The tubelet patch cut (a strided Conv3d whose kernel equals its stride) is done as a host reshape plus one
linear layer on the chip, which is the same arithmetic.
"""

from __future__ import annotations

import math
import os

import torch

import ttnn

Q_CHUNK = int(os.environ.get("VJ_Q_CHUNK", 128))
K_CHUNK = int(os.environ.get("VJ_K_CHUNK", 256))


def _rope_tables(pos_ids, head_dim: int, heads: int):
    """cos / sin tables that reproduce VJEPA2RopeAttention.apply_rotary_embeddings exactly.

    The reference lays the angles out as [w0..w9, w0..w9] per axis segment (not pair-interleaved),
    while the rotation itself swaps interleaved pairs. We keep that layout. Returns [1, 1, N, head_dim]."""
    d_ids, h_ids, w_ids = pos_ids
    seg = int(2 * ((head_dim // 3) // 2))
    cos_parts, sin_parts = [], []
    for ids in (d_ids, h_ids, w_ids):
        omega = torch.arange(seg // 2, dtype=torch.float64) / (seg / 2.0)
        omega = 1.0 / 10000**omega
        freq = ids.to(torch.float64).unsqueeze(-1) * omega  # [N, seg/2]
        cos_parts.append(freq.cos().repeat(1, 2))
        sin_parts.append(freq.sin().repeat(1, 2))
    rest = head_dim - 3 * seg
    n = d_ids.shape[0]
    if rest:
        cos_parts.append(torch.ones(n, rest, dtype=torch.float64))
        sin_parts.append(torch.zeros(n, rest, dtype=torch.float64))
    cos = torch.cat(cos_parts, dim=-1).float().reshape(1, 1, n, head_dim)
    sin = torch.cat(sin_parts, dim=-1).float().reshape(1, 1, n, head_dim)
    return cos, sin


def position_ids(token_ids: torch.Tensor, grid_size: int):
    per_frame = grid_size * grid_size
    frame = token_ids // per_frame
    rem = token_ids - per_frame * frame
    height = rem // grid_size
    width = rem - grid_size * height
    return frame, height, width


class _Base:
    def __init__(self, device, dtype=ttnn.float32, weights_dtype=ttnn.bfloat16):
        # dtype = the residual stream. float32 (default) keeps features at 0.995 correlation with the fp32
        # reference on real video; bfloat16 is faster (0.069 s against 0.09 s per 16-frame clip in the README) and
        # drifts as much as PyTorch's own bf16 run (0.97).
        # Attention always runs on bfloat16 inputs (the SDPA op takes no float32).
        self.device = device
        self.dtype = dtype
        self.weights_dtype = weights_dtype
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        grid = device.compute_with_storage_grid_size()
        self.grid = grid
        self.core_grid = ttnn.CoreGrid(x=grid.x, y=grid.y)
        self.attn_cast = dtype == ttnn.float32 and os.environ.get("VJ_ATTN_FP32", "0") != "1"

    def _t(self, x: torch.Tensor, dtype=None):
        return ttnn.from_torch(x.contiguous(), dtype=dtype or self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _linear_params(self, sd, name, extra=None):
        w = sd[name + ".weight"]
        b = sd.get(name + ".bias")
        return (self._t(w.T, self.weights_dtype), None if b is None else self._t(b.reshape(1, 1, -1)))

    def _norm_params(self, sd, name):
        return (self._t(sd[name + ".weight"].reshape(1, 1, -1)), self._t(sd[name + ".bias"].reshape(1, 1, -1)))

    def linear(self, x, wb, activation=None):
        return ttnn.linear(
            x, wb[0], bias=wb[1], compute_kernel_config=self.ckc, core_grid=self.core_grid, activation=activation
        )

    def norm(self, x, wb, eps):
        return ttnn.layer_norm(x, weight=wb[0], bias=wb[1], epsilon=eps, compute_kernel_config=self.ckc)

    def sdpa_cfg(self, q_len, k_len):
        r = lambda n: -(-n // 32) * 32
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=min(r(q_len), Q_CHUNK),
            k_chunk_size=min(r(k_len), K_CHUNK),
            exp_approx_mode=False,
        )


class _Layer(_Base):
    """VJEPA2Layer: pre-norm block, attention with 3D rotary positions on q and k."""

    def __init__(self, device, sd, prefix, heads, eps, **kw):
        super().__init__(device, **kw)
        self.heads, self.eps = heads, eps
        a = prefix + "attention."
        w = torch.cat([sd[a + n + ".weight"] for n in ("query", "key", "value")], dim=0)
        b = torch.cat([sd[a + n + ".bias"] for n in ("query", "key", "value")], dim=0)
        self.qkv = (self._t(w.T, self.weights_dtype), self._t(b.reshape(1, 1, -1)))
        self.proj = self._linear_params(sd, a + "proj")
        self.norm1 = self._norm_params(sd, prefix + "norm1")
        self.norm2 = self._norm_params(sd, prefix + "norm2")
        self.fc1 = self._linear_params(sd, prefix + "mlp.fc1")
        self.fc2 = self._linear_params(sd, prefix + "mlp.fc2")

    def __call__(self, x, cos, sin):
        n = x.shape[1]
        h = self.norm(x, self.norm1, self.eps)
        qkv = self.linear(h, self.qkv)
        ttnn.deallocate(h)
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=self.heads, transpose_key=False)
        ttnn.deallocate(qkv)
        q = q * cos + ttnn.alt_complex_rotate90(q) * sin
        k = k * cos + ttnn.alt_complex_rotate90(k) * sin
        if self.attn_cast:
            q, k, v = (ttnn.typecast(t, ttnn.bfloat16) for t in (q, k, v))
        a = ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, program_config=self.sdpa_cfg(n, n), compute_kernel_config=self.ckc
        )
        ttnn.deallocate(q), ttnn.deallocate(k), ttnn.deallocate(v)
        a = ttnn.transformer.concatenate_heads(a)
        if self.attn_cast:
            a = ttnn.typecast(a, self.dtype)
        x = x + self.linear(a, self.proj)
        ttnn.deallocate(a)
        h = self.norm(x, self.norm2, self.eps)
        h = self.linear(h, self.fc1)
        h = ttnn.gelu(h, fast_and_approximate_mode=False)
        x = x + self.linear(h, self.fc2)
        ttnn.deallocate(h)
        return x


class TtVJEPA2Encoder(_Base):
    def __init__(self, device, sd, config, prefix="encoder.", **kw):
        super().__init__(device, **kw)
        c = config
        self.c = c
        self.grid_size = c.crop_size // c.patch_size
        pw = sd[prefix + "embeddings.patch_embeddings.proj.weight"]  # [hidden, 3, t, p, p]
        self.patch = (
            self._t(pw.reshape(pw.shape[0], -1).T, self.weights_dtype),
            self._t(sd[prefix + "embeddings.patch_embeddings.proj.bias"].reshape(1, 1, -1)),
        )
        self.layers = [
            _Layer(device, sd, f"{prefix}layer.{i}.", c.num_attention_heads, c.layer_norm_eps, **kw)
            for i in range(c.num_hidden_layers)
        ]
        self.final = self._norm_params(sd, prefix + "layernorm")
        self.head_dim = c.hidden_size // c.num_attention_heads
        self._rope = {}

    def patchify(self, video: torch.Tensor) -> torch.Tensor:
        """[B, T, C, H, W] float -> [B, N, C*t*p*p], same element order as the Conv3d weight."""
        c = self.c
        b, t, ch, hh, ww = video.shape
        if t < c.tubelet_size:
            video = video.repeat(1, c.tubelet_size, 1, 1, 1)
            t = video.shape[1]
        ts, p = c.tubelet_size, c.patch_size
        x = video.permute(0, 2, 1, 3, 4)  # B C T H W
        x = x.reshape(b, ch, t // ts, ts, hh // p, p, ww // p, p)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)  # B T' H' W' C ts p p
        return x.reshape(b, (t // ts) * (hh // p) * (ww // p), ch * ts * p * p)

    def rope(self, n):
        if n not in self._rope:
            cos, sin = _rope_tables(
                position_ids(torch.arange(n), self.grid_size), self.head_dim, self.c.num_attention_heads
            )
            self._rope[n] = (self._t(cos), self._t(sin))
        return self._rope[n]

    def __call__(self, video: torch.Tensor, return_layers=False):
        x = self._t(self.patchify(video.float()))
        cos, sin = self.rope(x.shape[1])
        x = self.linear(x, self.patch)
        taps = []
        for layer in self.layers:
            x = layer(x, cos, sin)
            if return_layers:
                taps.append(ttnn.to_torch(x).float())
        x = self.norm(x, self.final, self.c.layer_norm_eps)
        return (x, taps) if return_layers else x


class _PoolLayer(_Base):
    def __init__(self, device, sd, prefix, heads, eps, cross=False, **kw):
        super().__init__(device, **kw)
        self.heads, self.eps, self.cross = heads, eps, cross
        a = prefix + ("cross_attn." if cross else "self_attn.")
        if cross:
            self.q = self._linear_params(sd, a + "q_proj")
            w = torch.cat([sd[a + n + ".weight"] for n in ("k_proj", "v_proj")], dim=0)
            b = torch.cat([sd[a + n + ".bias"] for n in ("k_proj", "v_proj")], dim=0)
            self.kv = (self._t(w.T, self.weights_dtype), self._t(b.reshape(1, 1, -1)))
        else:
            w = torch.cat([sd[a + n + ".weight"] for n in ("q_proj", "k_proj", "v_proj")], dim=0)
            b = torch.cat([sd[a + n + ".bias"] for n in ("q_proj", "k_proj", "v_proj")], dim=0)
            self.qkv = (self._t(w.T, self.weights_dtype), self._t(b.reshape(1, 1, -1)))
            self.out = self._linear_params(sd, a + "out_proj")
        self.norm1 = self._norm_params(sd, prefix + "layer_norm1")
        self.norm2 = self._norm_params(sd, prefix + "layer_norm2")
        self.fc1 = self._linear_params(sd, prefix + "mlp.fc1")
        self.fc2 = self._linear_params(sd, prefix + "mlp.fc2")

    def _mlp(self, x):
        h = self.norm(x, self.norm2, self.eps)
        h = self.linear(h, self.fc1)
        h = ttnn.gelu(h, fast_and_approximate_mode=False)
        return x + self.linear(h, self.fc2)

    def self_layer(self, x):
        n = x.shape[1]
        h = self.norm(x, self.norm1, self.eps)
        qkv = self.linear(h, self.qkv)
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=self.heads, transpose_key=False)
        if self.attn_cast:
            q, k, v = (ttnn.typecast(t, ttnn.bfloat16) for t in (q, k, v))
        a = ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, program_config=self.sdpa_cfg(n, n), compute_kernel_config=self.ckc
        )
        a = ttnn.transformer.concatenate_heads(a)
        if self.attn_cast:
            a = ttnn.typecast(a, self.dtype)
        x = x + self.linear(a, self.out)
        return self._mlp(x)

    def cross_layer(self, query, x):
        """One learned query token attends over all tokens. Done with matmul + softmax (1 x N scores per head)."""
        b, n, d = x.shape
        hd = d // self.heads
        h = self.norm(x, self.norm1, self.eps)
        kv = self.linear(h, self.kv)  # [B, N, 2d]
        k = ttnn.reshape(kv[:, :, :d], (b, n, self.heads, hd))
        v = ttnn.reshape(kv[:, :, d:], (b, n, self.heads, hd))
        k = ttnn.permute(k, (0, 2, 3, 1))  # B H hd N
        v = ttnn.permute(v, (0, 2, 1, 3))  # B H N hd
        q = self.linear(query, self.q)  # [B, 1, d]
        q = ttnn.permute(ttnn.reshape(q, (b, 1, self.heads, hd)), (0, 2, 1, 3))  # B H 1 hd
        s = ttnn.matmul(q, k, compute_kernel_config=self.ckc) * (hd**-0.5)  # B H 1 N
        s = ttnn.softmax(s, dim=-1, compute_kernel_config=self.ckc, numeric_stable=True)
        o = ttnn.matmul(s, v, compute_kernel_config=self.ckc)  # B H 1 hd
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (b, 1, d))
        return self._mlp(query + o)


class TtVJEPA2Classifier(_Base):
    """VJEPA2ForVideoClassification: encoder + attentive pooler + linear head."""

    def __init__(self, device, sd, config, **kw):
        super().__init__(device, **kw)
        c = config
        self.c = c
        self.encoder = TtVJEPA2Encoder(device, sd, c, prefix="vjepa2.encoder.", **kw)
        self.self_layers = [
            _PoolLayer(device, sd, f"pooler.self_attention_layers.{i}.", c.num_attention_heads, c.layer_norm_eps, **kw)
            for i in range(c.num_pooler_layers)
        ]
        self.cross = _PoolLayer(
            device, sd, "pooler.cross_attention_layer.", c.num_attention_heads, c.layer_norm_eps, cross=True, **kw
        )
        self.query = self._t(sd["pooler.query_tokens"].reshape(1, 1, -1))
        self.head = self._linear_params(sd, "classifier")

    def pool(self, x):
        for layer in self.self_layers:
            x = layer.self_layer(x)
        return self.cross.cross_layer(self.query, x)

    def __call__(self, video: torch.Tensor, return_features=False):
        feats = self.encoder(video)
        pooled = self.pool(feats)
        logits = self.linear(pooled, self.head)
        out = ttnn.to_torch(logits).float().reshape(video.shape[0], -1)
        if return_features:
            return out, ttnn.to_torch(feats).float(), ttnn.to_torch(pooled).float()
        return out


class TtVJEPA2Predictor(_Base):
    """VJEPA2Predictor with explicit context / target token id lists (batch 1, one mask each).

    Token selection and ordering are index work and run on the host; all layers run on the chip."""

    def __init__(self, device, sd, config, prefix="predictor.", **kw):
        super().__init__(device, **kw)
        c = config
        self.c = c
        self.grid_size = c.crop_size // c.patch_size
        self.embed = self._linear_params(sd, prefix + "embeddings.predictor_embeddings")
        self.mask_tokens = sd[prefix + "embeddings.mask_tokens"].float()  # [num, 1, 1, pred_hidden]
        self.layers = [
            _Layer(device, sd, f"{prefix}layer.{i}.", c.pred_num_attention_heads, c.layer_norm_eps, **kw)
            for i in range(c.pred_num_hidden_layers)
        ]
        self.final = self._norm_params(sd, prefix + "layernorm")
        self.proj = self._linear_params(sd, prefix + "proj")
        self.head_dim = c.pred_hidden_size // c.pred_num_attention_heads

    def __call__(self, encoder_out: torch.Tensor, context_ids: torch.Tensor, target_ids: torch.Tensor, mask_index=1):
        ctx = encoder_out[:, context_ids]  # host gather, [1, Nc, hidden]
        n_ctx = ctx.shape[1]
        ctx = ttnn.to_torch(self.linear(self._t(ctx), self.embed)).float()
        tgt = (
            self.mask_tokens[mask_index % self.mask_tokens.shape[0]].reshape(1, 1, -1).repeat(1, target_ids.shape[0], 1)
        )
        tokens = torch.cat([ctx, tgt], dim=1)
        ids = torch.cat([context_ids, target_ids])
        order = torch.argsort(ids)
        tokens, ids = tokens[:, order], ids[order]
        cos, sin = _rope_tables(position_ids(ids, self.grid_size), self.head_dim, self.c.pred_num_attention_heads)
        cos, sin = self._t(cos), self._t(sin)
        x = self._t(tokens)
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.norm(x, self.final, self.c.layer_norm_eps)
        x = ttnn.to_torch(x).float()
        x = x[:, torch.argsort(order)][:, n_ctx:]
        return ttnn.to_torch(self.linear(self._t(x), self.proj)).float()
