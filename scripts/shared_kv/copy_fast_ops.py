"""Optimizations for the fixed-shape shared-KV Copy experiment only."""
from types import MethodType

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

import reference as ref


@triton.jit
def _shift_fwd(X, C, Gate, Y, B: tl.constexpr, D: tl.constexpr,
               G: tl.constexpr, K: tl.constexpr):
    # One program covers all channel groups of a token. Gate is [S,B,K,G].
    row = tl.program_id(0)
    d = tl.arange(0, D)
    g = d // (D // G)
    acc = tl.full([D], 0., tl.float32)
    for k in tl.static_range(K):
        src = row - k * B
        z = tl.load(X + src * D + d, mask=src >= 0, other=0.).to(tl.float32)
        c = tl.load(C + k * D + d).to(tl.float32)
        a = tl.load(Gate + (row * K + k) * G + g).to(tl.float32)
        acc = (acc + z * c) + z * a
    tl.store(Y + row * D + d, acc)


@triton.jit
def _shift_bwd(X, C, Gate, DY, DX, DG, N: tl.constexpr, B: tl.constexpr,
               D: tl.constexpr, G: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    g = d // (D // G)
    dy = tl.load(DY + row * D + d).to(tl.float32)
    dx = tl.full([D], 0., tl.float32)
    # Accumulate most recent additions first, as in the eager autograd chain.
    for rev in tl.static_range(K):
        k = K - 1 - rev
        src = row - k * B
        z = tl.load(X + src * D + d, mask=src >= 0, other=0.).to(tl.float32)
        da = tl.sum(tl.reshape(z * dy, (G, D // G)), axis=1)
        tl.store(DG + (row * K + k) * G + tl.arange(0, G), da)
        dst = row + k * B
        upstream = tl.load(DY + dst * D + d, mask=dst < N, other=0.).to(tl.float32)
        a = tl.load(Gate + (dst * K + k) * G + g, mask=dst < N, other=0.).to(tl.float32)
        c = tl.load(C + k * D + d).to(tl.float32)
        if k == 0:
            dx = (dx + upstream * a) + upstream * c
        else:
            dx += upstream * c + upstream * a
    tl.store(DX + row * D + d, dx)


class _Shift(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, gate):
        s, b, d = x.shape
        k, g = gate.shape[-2:]
        assert (d, k, g) == (128, 4, 8)
        x, c, gate = x.contiguous(), c.contiguous(), gate.contiguous()
        y = torch.empty_like(x)
        _shift_fwd[(s*b,)](x, c, gate, y, b, d, g, k, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(x, c, gate)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, c, gate = ctx.saved_tensors
        s, b, d = x.shape
        k, g = gate.shape[-2:]
        dy = dy.contiguous()
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        _shift_bwd[(s*b,)](x, c, gate, dy, dx, dg, s*b, b, d, g, k,
                            num_warps=1, enable_fp_fusion=False)
        # Small shared coefficients: accumulate in fp32, without atomic adds.
        dc = torch.zeros_like(c)
        for lag in range(min(k, s)):
            dc[lag] = (dy[lag:].float() * x[:s-lag].float()).sum((0, 1))
        return dx, dc, dg


def shift(module, x):
    prev = F.pad(x[:-1], (0, 0, 0, 0, 1, 0))
    h = F.silu(module.dyn_cur(x) + module.dyn_prev(prev))
    gate = module.dyn_up(h).tanh().view(*x.shape[:2], module.kernel_size, module.n_groups)
    return _Shift.apply(x, module.c, gate)


def masked_kl(scores, valid, teacher, nonpad=None):
    # Same reduction as ref by default, with optional per-query padding mask.
    # No .any() host sync or variable-length boolean indexing in the CUDA graph.
    teacher = teacher.masked_fill(~valid, 0.)
    mass = teacher.sum(-1, keepdim=True)
    p = teacher / mass.clamp_min(1e-30)
    log_q = F.log_softmax(scores.masked_fill(~valid, -1e9), dim=-1)
    kl = (p * (p.clamp_min(1e-30).log() - log_q)).sum(-1)
    keep = mass.squeeze(-1) > 1e-12
    if nonpad is not None:
        keep = keep & nonpad
    return kl.masked_fill(~keep, 0.).sum() / keep.sum().clamp_min(1)


def attention(self, x, capture=None):
    s, b, _ = x.shape
    r, h, d = self.compress_ratio, self.num_heads, self.head_dim
    if s < r:
        return ref.SharedInvRoPECSAAttention.forward(self, x, capture)
    z = shift(self.short_conv, x) if self.short_conv is not None else x
    q = self.rope(self.q_norm(self.wq(z).view(s, b, h, d)))
    raw = self.rope(self.kv_norm(self.wkv(z)))
    comp = self.compressor(z)
    if capture is not None and raw.requires_grad:
        raw.retain_grad()
        comp.retain_grad()
    idx = self.indexer
    xd = z.detach()
    qi = idx.rope(idx.wq(xd).view(s, b, idx.n_heads, idx.head_dim))
    wi = idx.ww(xd) * idx.n_heads**-0.5
    ki = idx.compressor(xd)
    scores, selected = ref.triton_lightning_indexer_topk(
        qi.permute(1, 2, 0, 3), ki.transpose(0, 1), wi.permute(1, 2, 0),
        idx.softmax_scale, r, idx.index_topk)
    # The top-k op returns in-range indices even for masked -inf slots.
    valid = selected < (torch.arange(1, s+1, device=x.device) // r)[None, :, None]
    local = self._get_local_indices(s, x.device).expand(b, -1, -1)
    nloc = local.size(-1)
    slots = torch.cat((local, torch.where(valid, selected + s, -1)), -1)
    n = s + comp.size(0)
    kv = torch.cat((raw, comp), 0).transpose(0, 1).reshape(b*n, d)
    flat = slots.clamp_min(0) + torch.arange(b, device=x.device)[:, None, None] * n
    gathered = kv.index_select(0, flat.flatten()).view(b*s, -1, d)
    # Keep the original reduction order. Appending a sink to torch.softmax
    # changes a few rounding decisions before the bf16 value product.
    qb = q.transpose(0, 1).reshape(b*s, h, d)
    logits = torch.bmm(qb, gathered.transpose(1, 2)) * self.softmax_scale
    logits = logits.view(b, s, h, -1).transpose(1, 2)
    logits = logits.masked_fill((slots < 0).unsqueeze(1), -torch.inf)
    sink = self.attn_sink.view(1, h, 1, 1)
    peak = torch.maximum(logits.max(-1, keepdim=True).values, sink)
    weights = (logits - peak).exp()
    probs = weights / (weights.sum(-1, keepdim=True) + (sink - peak).exp())
    pv = torch.bmm(probs.transpose(1, 2).reshape(b*s, h, -1), gathered)
    out = pv.to(z.dtype).view(b, s, h, d).transpose(0, 1)
    out = ref.apply_inverse_rope(self.rope, out)
    p = probs.detach()
    loss = z.new_zeros((), dtype=torch.float32)
    if self.training:
        loss = masked_kl(scores, valid, p[..., nloc:].sum(1), self._nonpad)
    if capture is not None:
        capture.update(kv_raw=raw, kv_comp=comp, p_loc_sum=p[..., :nloc].sum(-1),
                       p_comp_sum=p[..., nloc:].sum(-1))
    return self.wo(out.reshape(s, b, h*d)), loss


def _set_nonpad(model, inputs):
    # Only the Copy task uses this hook. Inputs are [B,S] with PAD = V+4.
    # Compute inside forward so replay evaluates it on each new batch.
    nonpad = inputs[0].ne(model.vocab_size - 1) if model.training else None
    for block in model.blocks:
        block.mixer._nonpad = nonpad


def optimize(model, exclude_pad_kl=False):
    """Only bind this instance. No global patches or parameter replacements."""
    for block in model.blocks:
        block.mixer._nonpad = None
        block.mixer.forward = MethodType(attention, block.mixer)
    if exclude_pad_kl:
        model.register_forward_pre_hook(_set_nonpad)
    return model
