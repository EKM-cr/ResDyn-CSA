"""Core neural network modules for ResDyn-CSA and MQA baselines."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(x.dtype) * self.weight


class PartialRotaryEmbedding(nn.Module):
    """Partial Rotary Position Embedding (RoPE) applied to the trailing `pos_dim` channels."""

    def __init__(self, pos_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        if pos_dim % 2 != 0:
            raise ValueError(f"pos_dim must be even, got {pos_dim}")
        self.pos_dim = pos_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, pos_dim, 2).float() / pos_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, max_seq_len: int) -> None:
        t = torch.arange(max_seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        stride: int = 1,
    ) -> torch.Tensor:
        # x: [S, B, ..., D]
        sq = x.shape[0]
        nope_dim = x.shape[-1] - self.pos_dim
        if positions is None:
            needed = sq * stride
            if needed > self.cos_cached.shape[0]:
                self._build_cache(needed)
            cos = self.cos_cached[:needed:stride][:sq]
            sin = self.sin_cached[:needed:stride][:sq]
        else:
            max_pos = int(positions.max().item()) + 1
            if max_pos > self.cos_cached.shape[0]:
                self._build_cache(max_pos)
            cos = self.cos_cached[positions]
            sin = self.sin_cached[positions]

        x_nope, x_pe = torch.split(x, [nope_dim, self.pos_dim], dim=-1)
        x1, x2 = x_pe[..., 0::2], x_pe[..., 1::2]
        while cos.dim() < x1.dim():
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        out_pe = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
        return torch.cat([x_nope, out_pe], dim=-1)


class SwiGLU(nn.Module):
    """Standard SwiGLU feed-forward block."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.w_gate_up = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class NonDestructiveResDynShift(nn.Module):
    """Non-destructive bigram-gated residual dynamic shift over K causal offsets.

    Starts from near-identity initialization (c[0]=1 on the static branch, small random W_up
    perturbation on the dynamic branch) without a convex simplex zero-sum constraint, adding
    bounded residual lag modulation conditioned on the local bigram boundary (x_t, x_{t-1})
    across G channel groups:
        h_t     = SiLU(W_cur x_t + W_prev x_{t-1})
        delta_t = tanh(W_up h_t + b_up) in (-1, 1)^{K x G}
        y_{t,g} = sum_{l=0}^{K-1} (c_{l,g} + delta_{t,l,g}) * x_{t-l,g}

    Args:
        d_model: Hidden dimension D.
        n_groups: Number of channel groups G (must divide D).
        hid: Bottleneck dimension r_h for bigram gating.
        lag_seed: Unified initialization parameter lambda_0 (0.0 for natural LM, 0.15 for synthetic bigram tasks).
        kernel_size: Number of causal offsets K (default 4; set K=m for matching block stride).
    """

    def __init__(
        self,
        d_model: int,
        n_groups: int = 8,
        hid: int = 16,
        lag_seed: float = 0.0,
        kernel_size: int = 4,
    ):
        super().__init__()
        if d_model % n_groups != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_groups={n_groups}")
        self.d_model = d_model
        self.n_groups = n_groups
        self.d_g = d_model // n_groups
        self.hid = hid
        self.lag_seed = lag_seed
        self.kernel_size = kernel_size

        self.c = nn.Parameter(torch.zeros(kernel_size, d_model))
        self.dyn_cur = nn.Linear(d_model, hid, bias=False)
        self.dyn_prev = nn.Linear(d_model, hid, bias=False)
        self.dyn_up = nn.Linear(hid, kernel_size * n_groups, bias=True)
        self.reset_special_inits()

    def reset_special_inits(self) -> None:
        with torch.no_grad():
            self.c.zero_()
            if self.lag_seed > 0.0:
                self.c[0] = 1.0 - self.lag_seed
                if self.kernel_size > 1:
                    self.c[1] = self.lag_seed
                if self.kernel_size > 2:
                    self.c[2] = 0.3 * self.lag_seed
                if self.kernel_size > 3:
                    self.c[3] = 0.1 * self.lag_seed
            else:
                self.c[0] = 1.0
        nn.init.normal_(self.dyn_cur.weight, std=0.02)
        nn.init.normal_(self.dyn_prev.weight, std=0.02)
        nn.init.normal_(self.dyn_up.weight, std=0.005)
        nn.init.zeros_(self.dyn_up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [S, B, D]
        sq, b, d = x.shape
        g, dg, k = self.n_groups, self.d_g, self.kernel_size
        z1 = F.pad(x[:-1], (0, 0, 0, 0, 1, 0)) if sq > 1 else torch.zeros_like(x)
        h = F.silu(self.dyn_cur(x) + self.dyn_prev(z1))
        delta = torch.tanh(self.dyn_up(h)).view(sq, b, k, g)

        out = x.float() * self.c[0].float() + (
            x.view(sq, b, g, dg).float() * delta[:, :, 0, :, None].float()
        ).reshape(sq, b, d)
        for lag in range(1, k):
            zl = F.pad(x[:-lag], (0, 0, 0, 0, lag, 0)) if sq > lag else torch.zeros_like(x)
            out = out + zl.float() * self.c[lag].float() + (
                zl.view(sq, b, g, dg).float() * delta[:, :, lag, :, None].float()
            ).reshape(sq, b, d)
        return out.to(x.dtype)


class DecoupledSoftmaxCompressor(nn.Module):
    """Decoupled K/V per-channel Softmax block compressor.

    - Key path:   per-channel Softmax compression -> RMSNorm -> stride-m partial RoPE
    - Value path: per-channel Softmax compression (unrotated, no forced RMSNorm)
    - Default overlap=False (non-overlapping m -> 1 blocks)
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        rope: PartialRotaryEmbedding,
        compress_ratio: int = 4,
        overlap: bool = False,
    ):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.overlap = overlap
        self.coff = 1 + int(overlap)
        self.rope = rope

        proj_out = self.coff * head_dim
        self.linear_wk = nn.Linear(hidden_size, proj_out, bias=False)
        self.linear_wv = nn.Linear(hidden_size, proj_out, bias=False)
        self.linear_wgate_k = nn.Linear(hidden_size, proj_out, bias=False)
        self.linear_wgate_v = nn.Linear(hidden_size, proj_out, bias=False)
        self.ape_k = nn.Parameter(torch.randn(compress_ratio, proj_out) * 0.02)
        self.ape_v = nn.Parameter(torch.randn(compress_ratio, proj_out) * 0.02)
        self.k_norm = RMSNorm(head_dim)

    def _overlap_transform(self, tensor: torch.Tensor, fill_value: float = 0.0) -> torch.Tensor:
        n_groups, ratio, b_dim, _ = tensor.size()
        d = self.head_dim
        out = tensor.new_full((n_groups, 2 * ratio, b_dim, d), fill_value)
        out[:, ratio:] = tensor[:, :, :, d:]
        if n_groups > 1:
            out[1:, :ratio] = tensor[:-1, :, :, :d]
        return out

    def forward(self, x: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        sq, b, _ = x.shape
        r = self.compress_ratio
        if sq < r:
            return None, None
        cutoff = (sq // r) * r
        n_c = cutoff // r
        xc = x[:cutoff]

        k_in = self.linear_wk(xc).view(n_c, r, b, -1)
        sk = self.linear_wgate_k(xc).view(n_c, r, b, -1) + self.ape_k.view(1, r, 1, -1)
        v_in = self.linear_wv(xc).view(n_c, r, b, -1)
        sv = self.linear_wgate_v(xc).view(n_c, r, b, -1) + self.ape_v.view(1, r, 1, -1)

        if self.overlap:
            k_in = self._overlap_transform(k_in, fill_value=0.0)
            sk = self._overlap_transform(sk, fill_value=float("-inf"))
            v_in = self._overlap_transform(v_in, fill_value=0.0)
            sv = self._overlap_transform(sv, fill_value=float("-inf"))

        wk = torch.softmax(sk.float(), dim=1)
        wv = torch.softmax(sv.float(), dim=1)
        k_comp = (k_in.float() * wk).sum(dim=1).to(x.dtype)
        v_comp = (v_in.float() * wv).sum(dim=1).to(x.dtype)

        k_comp = self.rope(self.k_norm(k_comp), stride=r)
        return k_comp, v_comp


class IndexerKeyCompressor(nn.Module):
    """Per-channel Softmax key compressor for the detached Lightning Indexer."""

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        rope: PartialRotaryEmbedding,
        compress_ratio: int = 4,
        overlap: bool = False,
    ):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.overlap = overlap
        self.coff = 1 + int(overlap)
        self.rope = rope

        proj_out = self.coff * head_dim
        self.linear_wk = nn.Linear(hidden_size, proj_out, bias=False)
        self.linear_wgate = nn.Linear(hidden_size, proj_out, bias=False)
        self.ape = nn.Parameter(torch.randn(compress_ratio, proj_out) * 0.02)
        self.norm = RMSNorm(head_dim)

    def _overlap_transform(self, tensor: torch.Tensor, fill_value: float = 0.0) -> torch.Tensor:
        n_groups, ratio, b_dim, _ = tensor.size()
        d = self.head_dim
        out = tensor.new_full((n_groups, 2 * ratio, b_dim, d), fill_value)
        out[:, ratio:] = tensor[:, :, :, d:]
        if n_groups > 1:
            out[1:, :ratio] = tensor[:-1, :, :, :d]
        return out

    def forward(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        sq, b, _ = x.shape
        r = self.compress_ratio
        if sq < r:
            return None
        cutoff = (sq // r) * r
        n_c = cutoff // r
        xc = x[:cutoff]

        k_in = self.linear_wk(xc).view(n_c, r, b, -1)
        score = self.linear_wgate(xc).view(n_c, r, b, -1) + self.ape.view(1, r, 1, -1)
        if self.overlap:
            k_in = self._overlap_transform(k_in, fill_value=0.0)
            score = self._overlap_transform(score, fill_value=float("-inf"))
        weights = torch.softmax(score.float(), dim=1)
        k_comp = (k_in.float() * weights).sum(dim=1).to(x.dtype)
        return self.rope(self.norm(k_comp), stride=r)


class LightningIndexer(nn.Module):
    """Detached Lightning Indexer for block-level top-k selection in CSA."""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        rope: PartialRotaryEmbedding,
        compress_ratio: int = 4,
        index_topk: int = 32,
        overlap: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.index_topk = index_topk
        self.softmax_scale = head_dim ** -0.5
        self.rope = rope

        self.wq = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.ww = nn.Linear(hidden_size, n_heads, bias=False)
        self.compressor = IndexerKeyCompressor(
            hidden_size=hidden_size,
            head_dim=head_dim,
            rope=rope,
            compress_ratio=compress_ratio,
            overlap=overlap,
        )

    def forward(
        self,
        x_q_det: torch.Tensor,
        x_k_det: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_q_det, x_k_det: [S, B, D]
        sq, b, _ = x_q_det.shape
        q_i = self.rope(self.wq(x_q_det).view(sq, b, self.n_heads, self.head_dim))
        w_i = self.ww(x_q_det) * (self.n_heads ** -0.5)
        k_i = self.compressor(x_k_det)  # [N_c, B, d_I]

        q_b = q_i.permute(1, 0, 2, 3).float()
        k_b = k_i.permute(1, 0, 2).float()
        w_b = w_i.permute(1, 0, 2).float()

        logits = torch.einsum("bshd,bcd->bshc", q_b, k_b).relu()
        scores = torch.einsum("bshc,bsh->bsc", logits, w_b) * self.softmax_scale
        scores = scores + causal_mask

        k_sel = min(self.index_topk, k_i.shape[0])
        topk_scores, topk_idx = torch.topk(scores, k=k_sel, dim=-1)
        return scores, topk_idx, topk_scores


class ResDynCSAAttention(nn.Module):
    """Separate-K/V ResDyn-CSA and windowed compressed attention (WCA) controls.

    Args:
        hidden_size: Model dimension D.
        num_heads: Number of query heads H (MQA: single KV head).
        head_dim: Per-head dimension d.
        pos_dim: Partial RoPE dimension d_pos (must be even and <= min(head_dim, index_head_dim)).
        compress_ratio: Block compression ratio m (e.g., 4 or 8).
        window_size: None or 0 for current-block prefix access, >0 for a local window.
        index_n_heads: Number of Lightning Indexer heads H_I.
        index_head_dim: Lightning Indexer head dimension d_I.
        index_topk: Number of compressed blocks selected per query.
        use_res_dyn_shift: Enable symmetric NonDestructiveResDynShift at attention entrance.
        shift_k: Number of causal offsets K (default 4).
        shift_groups: Number of channel groups G (default 8).
        shift_hid: Bigram gate bottleneck r_h (default 16).
        lag_seed: Unified initialization lag seed lambda_0 (0.0 for LM, 0.15 for synthetic bigram tasks).
        overlap: False for non-overlapping m->1 compression (default); True for 2m overlapping baseline.
        max_seq_len: Initial RoPE cache length.
        rope_base: RoPE base frequency (default 10000.0).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        pos_dim: int,
        compress_ratio: int = 4,
        window_size: Optional[int] = None,
        index_n_heads: int = 4,
        index_head_dim: int = 32,
        index_topk: int = 32,
        use_res_dyn_shift: bool = True,
        shift_k: int = 4,
        shift_groups: int = 8,
        shift_hid: int = 16,
        lag_seed: float = 0.0,
        overlap: bool = False,
        indexer_overlap: Optional[bool] = None,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.pos_dim = pos_dim
        self.compress_ratio = compress_ratio
        self.window_size = window_size
        self.overlap = overlap
        self.indexer_overlap = (compress_ratio == 4) if indexer_overlap is None else indexer_overlap
        self.softmax_scale = head_dim ** -0.5

        self.rope = PartialRotaryEmbedding(pos_dim=pos_dim, max_seq_len=max_seq_len, base=rope_base)
        if use_res_dyn_shift:
            g = shift_groups if (hidden_size % shift_groups == 0) else num_heads
            self.entrance_shift: Optional[NonDestructiveResDynShift] = NonDestructiveResDynShift(
                d_model=hidden_size,
                n_groups=g,
                hid=shift_hid,
                lag_seed=lag_seed,
                kernel_size=shift_k,
            )
        else:
            self.entrance_shift = None

        self.wq = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.wv = nn.Linear(hidden_size, head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

        self.compressor = DecoupledSoftmaxCompressor(
            hidden_size=hidden_size,
            head_dim=head_dim,
            rope=self.rope,
            compress_ratio=compress_ratio,
            overlap=overlap,
        )
        self.indexer = LightningIndexer(
            hidden_size=hidden_size,
            n_heads=index_n_heads,
            head_dim=index_head_dim,
            rope=self.rope,
            compress_ratio=compress_ratio,
            index_topk=index_topk,
            overlap=self.indexer_overlap,
        )
        self.attn_sink = nn.Parameter(torch.zeros(num_heads))
        self.wo = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def _get_local_indices(self, sq: int, device: torch.device) -> torch.Tensor:
        base = torch.arange(sq, device=device).unsqueeze(1)
        if self.window_size is not None and self.window_size > 0:
            offsets = torch.arange(self.window_size, device=device).unsqueeze(0)
            idx = (base - self.window_size + 1).clamp(min=0) + offsets
            return torch.where(idx > base, -1, idx)
        r = self.compress_ratio
        idx = (base // r) * r + torch.arange(r, device=device).unsqueeze(0)
        return torch.where(idx > base, -1, idx)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [S, B, D]
        if self.entrance_shift is not None:
            x = self.entrance_shift(x)
        sq, b, _ = x.shape
        r = self.compress_ratio

        q = self.rope(self.q_norm(self.wq(x).view(sq, b, self.num_heads, self.head_dim)))
        k_raw = self.rope(self.k_norm(self.wk(x)))
        v_raw = self.wv(x)

        k_comp, v_comp = self.compressor(x)
        if k_comp is not None:
            k_full = torch.cat([k_raw, k_comp], dim=0)
            v_full = torch.cat([v_raw, v_comp], dim=0)
            n_compressed = k_comp.shape[0]
        else:
            k_full, v_full = k_raw, v_raw
            n_compressed = 0

        local_idx = self._get_local_indices(sq, x.device).unsqueeze(0).expand(b, -1, -1)
        indexer_loss = x.new_zeros((), dtype=torch.float32)

        if n_compressed > 0:
            c_pos = torch.arange(n_compressed, device=x.device).unsqueeze(0)
            valid_counts = torch.arange(1, sq + 1, device=x.device).unsqueeze(1) // r
            causal_mask = torch.where(c_pos >= valid_counts, float("-inf"), 0.0).unsqueeze(0).expand(b, -1, -1)
            idx_scores, topk_comp, _ = self.indexer(x.detach(), x.detach(), causal_mask)
            valid = (topk_comp >= 0) & (topk_comp < valid_counts.unsqueeze(0))
            comp_idxs = torch.where(valid, topk_comp + sq, -1)
            all_idxs = torch.cat([local_idx, comp_idxs], dim=-1)
        else:
            all_idxs = local_idx
            idx_scores = topk_comp = valid = None

        n_kv = k_full.shape[0]
        k_sel = all_idxs.shape[-1]
        k_flat = k_full.permute(1, 0, 2).reshape(b * n_kv, self.head_dim)
        v_flat = v_full.permute(1, 0, 2).reshape(b * n_kv, self.head_dim)
        b_off = (torch.arange(b, device=x.device, dtype=torch.long) * n_kv).view(b, 1, 1)
        safe_idx = all_idxs.clamp(min=0).long() + b_off
        k_g = k_flat.index_select(0, safe_idx.reshape(-1)).view(b, sq, k_sel, self.head_dim)
        v_g = v_flat.index_select(0, safe_idx.reshape(-1)).view(b, sq, k_sel, self.head_dim)

        q_b = q.permute(1, 2, 0, 3).float()
        scores = torch.einsum("bhsd,bskd->bhsk", q_b, k_g.float()) * self.softmax_scale
        scores = scores.masked_fill((all_idxs < 0).unsqueeze(1), float("-inf"))

        sink = self.attn_sink.view(1, self.num_heads, 1, 1).float()
        s_max = torch.maximum(scores.max(dim=-1, keepdim=True).values, sink)
        exp_s = torch.exp(scores - s_max)
        attn_probs = exp_s / (exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - s_max))

        out = torch.einsum("bhsk,bskd->bhsd", attn_probs, v_g.float()).to(x.dtype)
        out = out.permute(2, 0, 1, 3).contiguous().view(sq, b, self.num_heads * self.head_dim)
        out = self.wo(out)

        if self.training and n_compressed > 0 and idx_scores is not None:
            n_loc = local_idx.shape[-1]
            comp_probs = attn_probs[:, :, :, n_loc:].detach().sum(dim=1)
            comp_probs = comp_probs.masked_fill(~valid, 0.0)
            row_sum = comp_probs.sum(dim=-1, keepdim=True)
            has_mass = (row_sum > 1e-12).squeeze(-1)
            if has_mass.any():
                target_p = comp_probs / row_sum.clamp_min(1e-30)
                sel_logits = idx_scores.gather(-1, topk_comp.clamp(min=0)).masked_fill(~valid, -1e9)
                log_q = F.log_softmax(sel_logits, dim=-1)
                kl = (target_p * (target_p.clamp_min(1e-30).log() - log_q)).sum(dim=-1)
                indexer_loss = kl[has_mass].mean()

        return out, indexer_loss


class FullMQAAttention(nn.Module):
    """Exact dense MQA baseline using PyTorch FlashAttention-2 SDPA."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        pos_dim: int,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rope = PartialRotaryEmbedding(pos_dim=pos_dim, max_seq_len=max_seq_len, base=rope_base)
        self.wq = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.wv = nn.Linear(hidden_size, head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.wo = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sq, b, _ = x.shape
        q = self.rope(self.q_norm(self.wq(x).view(sq, b, self.num_heads, self.head_dim)))
        k = self.rope(self.k_norm(self.wk(x)))
        v = self.wv(x)

        q_b = q.permute(1, 2, 0, 3)  # [B, H, S, D]
        k_b = k.permute(1, 0, 2).unsqueeze(1).expand(b, self.num_heads, sq, self.head_dim)
        v_b = v.permute(1, 0, 2).unsqueeze(1).expand(b, self.num_heads, sq, self.head_dim)
        out = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)
        out = out.permute(2, 0, 1, 3).contiguous().view(sq, b, self.num_heads * self.head_dim)
        return self.wo(out), x.new_zeros((), dtype=torch.float32)
