"""Archived W64 control and shared utilities. The reference uses the package Indexer."""
import math
import random
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from resdyn_csa.modules import LightningIndexer, NonDestructiveResDynShift, PartialRotaryEmbedding, RMSNorm
from resdyn_csa.triton_kernels import triton_lightning_indexer_topk

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_P, MIN_L, MAX_L, MAX_Q, SEQ_PAD_LEN = 15, 16, 64, 23, 176


class SwiGLUMatched(nn.Module):
    """Three-projection SwiGLU. The copy control uses hidden_dim=384."""
    def __init__(self, d_model: int = 384, hidden_dim: int = 1024):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


def sample_hard_copy_batch(batch_size: int, content_vocab: int, device: torch.device = DEVICE):
    """
    Build batch of variable-lag, random-phase incompressible random strings.
    Right-padded with PAD_ID (strictly causal -> zero leakage to valid positions).
    Returns:
      x        : [B, SEQ_PAD_LEN] long
      y        : [B, SEQ_PAD_LEN] long (-100 everywhere except copy target positions)
      meta     : list of (src_start, tgt_start, L, lag) per example for diagnostic splits
    """
    bos_id = content_vocab
    start_id = content_vocab + 1
    end_id = content_vocab + 2
    copy_id = content_vocab + 3
    pad_id = content_vocab + 4

    x_cpu = torch.full((batch_size, SEQ_PAD_LEN), pad_id, dtype=torch.long)
    y_cpu = torch.full((batch_size, SEQ_PAD_LEN), -100, dtype=torch.long)
    meta = []

    for i in range(batch_size):
        P = random.randint(0, MAX_P)
        L = random.randint(MIN_L, MAX_L)
        Q = random.randint(0, MAX_Q)

        noise1 = torch.randint(0, content_vocab, (P,), dtype=torch.long)
        A = torch.randint(0, content_vocab, (L,), dtype=torch.long)
        noise2 = torch.randint(0, content_vocab, (Q,), dtype=torch.long)

        pos = 0
        x_cpu[i, pos] = bos_id
        pos += 1
        if P > 0:
            x_cpu[i, pos : pos + P] = noise1
            pos += P
        x_cpu[i, pos] = start_id
        pos += 1
        src_start = pos
        x_cpu[i, pos : pos + L] = A
        pos += L
        x_cpu[i, pos] = end_id
        pos += 1
        if Q > 0:
            x_cpu[i, pos : pos + Q] = noise2
            pos += Q
        x_cpu[i, pos] = copy_id
        tgt_start = pos
        # At <COPY> (tgt_start), predict A_0; at tgt_start+1 (input A_0), predict A_1; ...
        if L > 1:
            x_cpu[i, tgt_start + 1 : tgt_start + L] = A[:-1]
        y_cpu[i, tgt_start : tgt_start + L] = A

        lag = tgt_start - src_start  # = L + Q + 1 in [17, 88]
        meta.append((src_start, tgt_start, L, lag))

    return x_cpu.to(device, non_blocking=True), y_cpu.to(device, non_blocking=True), meta


def get_lr(step: int, total_steps: int, base_lr: float = 2e-3, min_lr: float = 1e-4, warmup: int = 150) -> float:
    if step <= warmup:
        return base_lr * (step / max(1, warmup))
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def build_fixed_probe_batches(content_vocab: int, batch_size: int = 32, n_batches: int = 8, probe_seed: int = 9999):
    """Fixed unseen evaluation/gradient-probe batches so every step is compared apples-to-apples."""
    py_state = random.getstate()
    th_state = torch.get_rng_state()
    cu_state = torch.cuda.get_rng_state_all()

    random.seed(probe_seed)
    torch.manual_seed(probe_seed)
    torch.cuda.manual_seed_all(probe_seed)

    batches = [sample_hard_copy_batch(batch_size, content_vocab, DEVICE) for _ in range(n_batches)]

    random.setstate(py_state)
    torch.set_rng_state(th_state)
    torch.cuda.set_rng_state_all(cu_state)
    return batches


def build_paired_iso_distance_probe(content_vocab: int = 512, repeats_per_cfg: int = 16, probe_seed: int = 20260):
    """
    Construct 12(L=44..55) * 4(p0=0..3) * repeats_per_cfg paired 4-tuples
    spanning lags {56, 60, 64, 68} with matched copy strings, lengths, target positions and source phases.
    Returns dict: lag -> list of (x_batch, y_batch) on CPU.
    """
    py_state = random.getstate()
    th_state = torch.get_rng_state()
    random.seed(probe_seed)
    torch.manual_seed(probe_seed)

    bos_id = content_vocab
    start_id = content_vocab + 1
    end_id = content_vocab + 2
    copy_id = content_vocab + 3
    pad_id = content_vocab + 4

    lags_grid = (56, 60, 64, 68)
    by_lag_x = {lg: [] for lg in lags_grid}
    by_lag_y = {lg: [] for lg in lags_grid}

    max_pred_pos = 0
    for L in range(44, 56):  # 12 lengths
        for p0 in range(4):  # 4 mod-4 phases
            total_noise = 67 + p0 - L  # P + Q is strictly invariant across g=0..3
            for _ in range(repeats_per_cfg):
                A = torch.randint(0, content_vocab, (L,), dtype=torch.long)
                noise_pool = torch.randint(0, content_vocab, (total_noise,), dtype=torch.long)
                for g, lg in enumerate(lags_grid):
                    P = p0 + 4 * (3 - g)
                    Q = (55 - L) + 4 * g
                    assert P + Q == total_noise
                    assert 0 <= P <= 15 and 0 <= Q <= 23

                    x = torch.full((SEQ_PAD_LEN,), pad_id, dtype=torch.long)
                    y = torch.full((SEQ_PAD_LEN,), -100, dtype=torch.long)
                    pos = 0
                    x[pos] = bos_id; pos += 1
                    if P > 0:
                        x[pos : pos + P] = noise_pool[:P]; pos += P
                    x[pos] = start_id; pos += 1
                    src_start = pos
                    x[pos : pos + L] = A; pos += L
                    x[pos] = end_id; pos += 1
                    if Q > 0:
                        x[pos : pos + Q] = noise_pool[P : P + Q]; pos += Q
                    x[pos] = copy_id
                    tgt_start = pos
                    assert tgt_start == 70 + p0
                    assert tgt_start - src_start == lg
                    assert src_start % 4 == (p0 + 2) % 4
                    x[tgt_start + 1 : tgt_start + L] = A[:-1]
                    y[tgt_start : tgt_start + L] = A
                    max_pred_pos = max(max_pred_pos, tgt_start + L - 1)

                    by_lag_x[lg].append(x)
                    by_lag_y[lg].append(y)

    assert max_pred_pos <= 127, f"Expected max_pred_pos <= 127 (<=32 blocks), got {max_pred_pos}"
    random.setstate(py_state)
    torch.set_rng_state(th_state)

    # Pack into batches of 64
    probe = {}
    for lg in lags_grid:
        X = torch.stack(by_lag_x[lg], dim=0)
        Y = torch.stack(by_lag_y[lg], dim=0)
        probe[lg] = [(X[i : i + 64], Y[i : i + 64]) for i in range(0, X.shape[0], 64)]
    return probe, X.shape[0], max_pred_pos


@torch.no_grad()
def eval_paired_probe(model, probe: dict) -> dict:
    was_train = model.training
    model.eval()
    out = {}
    for lg, batches in probe.items():
        tok_c = tok_t = ex_c = ex_t = 0
        for xb, yb in batches:
            xb_g = xb.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(xb_g)
            preds = logits.argmax(dim=-1).cpu()
            mask = (yb != -100)
            corr = (preds == yb) & mask
            tok_c += int(corr.sum().item())
            tok_t += int(mask.sum().item())
            ex_c += int((corr | ~mask).all(dim=-1).sum().item())
            ex_t += int(yb.shape[0])
        out[str(lg)] = {
            "tok": round(100.0 * tok_c / max(1, tok_t), 2),
            "exact": round(100.0 * ex_c / max(1, ex_t), 2),
            "tok_correct": tok_c,
            "tok_total": tok_t,
            "exact_correct": ex_c,
            "n_seqs": ex_t,
        }
    if was_train:
        model.train()
    return out


def apply_inverse_rope(rope: PartialRotaryEmbedding, x: torch.Tensor) -> torch.Tensor:
    """Exact inverse partial RoPE R(-t) on the last `pos_dim` channels of x: [S, B, H, d]."""
    sq = x.shape[0]
    nope_dim = x.shape[-1] - rope.pos_dim
    if sq > rope.cos_cached.shape[0]:
        rope._build_cache(sq)
    cos = rope.cos_cached[:sq]
    sin = -rope.sin_cached[:sq]  # R(-t) has sin(-t*theta) = -sin(t*theta)
    x_nope, x_pe = torch.split(x, [nope_dim, rope.pos_dim], dim=-1)
    x1, x2 = x_pe[..., 0::2], x_pe[..., 1::2]
    while cos.dim() < x1.dim():
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    out_pe = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([x_nope, out_pe], dim=-1)


class SharedNoOverlapCompressor(nn.Module):
    """Non-overlapping shared-KV per-channel Softmax compressor with RMSNorm + stride-m partial RoPE."""

    def __init__(self, hidden_size: int, head_dim: int, rope: PartialRotaryEmbedding, compress_ratio: int = 4):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.rope = rope
        self.linear_wkv = nn.Linear(hidden_size, head_dim, bias=False)
        self.linear_wgate = nn.Linear(hidden_size, head_dim, bias=False)
        self.ape = nn.Parameter(torch.randn(compress_ratio, head_dim) * 0.02)
        self.norm = RMSNorm(head_dim)

    def forward(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        sq, b, _ = x.shape
        r = self.compress_ratio
        if sq < r:
            return None
        cutoff = (sq // r) * r
        n_c = cutoff // r
        xc = x[:cutoff]
        kv_in = self.linear_wkv(xc).view(n_c, r, b, self.head_dim)
        sc = self.linear_wgate(xc).view(n_c, r, b, self.head_dim) + self.ape.view(1, r, 1, self.head_dim)
        w = torch.softmax(sc.float(), dim=1)
        kv_pool = (kv_in.float() * w).sum(dim=1).to(x.dtype)
        return self.rope(self.norm(kv_pool), stride=r)


class SharedInvRoPECSAAttention(nn.Module):
    """Small shared K=V CSA control with Output Inverse-RoPE, non-overlapping m=4 compression."""

    def __init__(
        self,
        hidden_size: int = 128,
        num_heads: int = 4,
        head_dim: int = 32,
        pos_dim: int = 16,
        compress_ratio: int = 4,
        window_size: Optional[int] = 64,
        index_n_heads: int = 4,
        index_head_dim: int = 16,
        index_topk: int = 32,
        use_shift: bool = False,
        lag_seed: float = 0.15,
        max_seq_len: int = 256,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.compress_ratio = compress_ratio
        self.window_size = window_size
        self.softmax_scale = head_dim ** -0.5

        self.rope = PartialRotaryEmbedding(pos_dim=pos_dim, max_seq_len=max_seq_len)
        self.short_conv = (
            NonDestructiveResDynShift(hidden_size, n_groups=8, hid=16, lag_seed=lag_seed, kernel_size=4)
            if use_shift
            else None
        )

        self.wq = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.wkv = nn.Linear(hidden_size, head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.kv_norm = RMSNorm(head_dim)

        self.compressor = SharedNoOverlapCompressor(hidden_size, head_dim, self.rope, compress_ratio=compress_ratio)
        self.indexer = LightningIndexer(
            hidden_size=hidden_size,
            n_heads=index_n_heads,
            head_dim=index_head_dim,
            overlap=(compress_ratio == 4),
            rope=self.rope,
            compress_ratio=compress_ratio,
            index_topk=index_topk,
        )
        self.attn_sink = nn.Parameter(torch.zeros(num_heads))
        self.wo = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def _get_local_indices(self, sq: int, device: torch.device) -> torch.Tensor:
        base = torch.arange(sq, device=device).unsqueeze(1)
        if self.window_size is not None:
            offsets = torch.arange(self.window_size, device=device).unsqueeze(0)
            idx = (base - self.window_size + 1).clamp(min=0) + offsets
            return torch.where(idx > base, -1, idx)
        r = self.compress_ratio
        idx = (base // r) * r + torch.arange(r, device=device).unsqueeze(0)
        return torch.where(idx > base, -1, idx)

    def forward(self, x: torch.Tensor, capture: Optional[dict] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        sq, b, _ = x.shape
        r = self.compress_ratio
        x_in = self.short_conv(x) if self.short_conv is not None else x

        q = self.rope(self.q_norm(self.wq(x_in).view(sq, b, self.num_heads, self.head_dim)))
        kv_raw = self.rope(self.kv_norm(self.wkv(x_in)))
        kv_comp = self.compressor(x_in)
        n_comp = 0 if kv_comp is None else kv_comp.shape[0]

        if capture is not None and kv_raw.requires_grad:
            kv_raw.retain_grad()
            if kv_comp is not None:
                kv_comp.retain_grad()

        local_idx = self._get_local_indices(sq, x_in.device).unsqueeze(0).expand(b, -1, -1)
        n_loc = local_idx.shape[-1]
        indexer_loss = x_in.new_zeros((), dtype=torch.float32)

        if n_comp > 0:
            kv_full = torch.cat([kv_raw, kv_comp], dim=0)
            valid_counts = torch.arange(1, sq + 1, device=x_in.device).unsqueeze(1) // r
            x_det = x_in.detach()
            q_i = self.indexer.rope(self.indexer.wq(x_det).view(sq, b, self.indexer.n_heads, self.indexer.head_dim))
            w_i = self.indexer.ww(x_det) * (self.indexer.n_heads ** -0.5)
            k_i = self.indexer.compressor(x_det)
            topk_scores, topk_comp = triton_lightning_indexer_topk(
                q_i.permute(1, 2, 0, 3), k_i.permute(1, 0, 2), w_i.permute(1, 2, 0),
                self.indexer.softmax_scale, r, self.indexer.index_topk,
            )
            valid = (topk_comp >= 0) & (topk_comp < valid_counts.unsqueeze(0))
            comp_idxs = torch.where(valid, topk_comp + sq, -1)
            all_idxs = torch.cat([local_idx, comp_idxs], dim=-1)
        else:
            kv_full = kv_raw
            all_idxs = local_idx
            topk_scores = valid = None

        n_kv = kv_full.shape[0]
        k_sel = all_idxs.shape[-1]
        kv_flat = kv_full.permute(1, 0, 2).reshape(b * n_kv, self.head_dim)
        b_off = (torch.arange(b, device=x_in.device, dtype=torch.long) * n_kv).view(b, 1, 1)
        safe_idx = all_idxs.clamp(min=0).long() + b_off
        kv_g = kv_flat.index_select(0, safe_idx.reshape(-1)).view(b, sq, k_sel, self.head_dim)

        q_b = q.permute(1, 2, 0, 3).float()  # [B, H, S, d]
        scores = torch.einsum("bhsd,bskd->bhsk", q_b, kv_g.float()) * self.softmax_scale
        scores = scores.masked_fill((all_idxs < 0).unsqueeze(1), float("-inf"))
        sink = self.attn_sink.view(1, self.num_heads, 1, 1).float()
        s_max = torch.maximum(scores.max(dim=-1, keepdim=True).values, sink)
        exp_s = torch.exp(scores - s_max)
        exp_sink = torch.exp(sink - s_max)
        attn_probs = exp_s / (exp_s.sum(dim=-1, keepdim=True) + exp_sink)

        out = torch.einsum("bhsk,bskd->bhsd", attn_probs, kv_g.float()).to(x_in.dtype)  # [B, H, S, d]

        # Inverse RoPE precedes the output projection.
        out_sbhd = out.permute(2, 0, 1, 3).contiguous()  # [S, B, H, d]
        out_sbhd = apply_inverse_rope(self.rope, out_sbhd)

        if self.training and n_comp > 0 and topk_scores is not None:
            comp_probs = attn_probs[:, :, :, n_loc:].detach().sum(dim=1)
            comp_probs = comp_probs.masked_fill(~valid, 0.0)
            row_sum = comp_probs.sum(dim=-1, keepdim=True)
            has_mass = (row_sum > 1e-12).squeeze(-1)
            if has_mass.any():
                target_p = comp_probs / row_sum.clamp_min(1e-30)
                sel_logits = topk_scores.masked_fill(~valid, -1e9)
                log_q = F.log_softmax(sel_logits, dim=-1)
                kl = (target_p * (target_p.clamp_min(1e-30).log() - log_q)).sum(dim=-1)
                indexer_loss = kl[has_mass].mean()

        if capture is not None:
            capture["p_loc_sum"] = attn_probs[:, :, :, :n_loc].detach().sum(dim=-1)
            capture["p_comp_sum"] = attn_probs[:, :, :, n_loc:].detach().sum(dim=-1)
            capture["kv_raw"] = kv_raw
            capture["kv_comp"] = kv_comp

        out_flat = out_sbhd.reshape(sq, b, self.num_heads * self.head_dim)
        return self.wo(out_flat), indexer_loss


class SharedInvRoPEBlock(nn.Module):
    def __init__(self, window_size: Optional[int], use_shift: bool):
        super().__init__()
        self.norm1 = nn.RMSNorm(128)
        self.norm2 = nn.RMSNorm(128)
        self.mlp = SwiGLUMatched(128, 384)
        self.mixer = SharedInvRoPECSAAttention(
            hidden_size=128, num_heads=4, head_dim=32, pos_dim=16,
            compress_ratio=4, window_size=window_size, index_n_heads=4,
            index_head_dim=16, index_topk=32, use_shift=use_shift, lag_seed=0.15, max_seq_len=256,
        )

    def forward(self, x: torch.Tensor, capture: Optional[dict] = None):
        h = self.norm1(x)
        out_sbd, il = self.mixer(h.permute(1, 0, 2).contiguous(), capture=capture)
        x = x + out_sbd.permute(1, 0, 2).contiguous()
        x = x + self.mlp(self.norm2(x))
        return x, il


class SharedInvRoPELM(nn.Module):
    def __init__(self, window_size: Optional[int], use_shift: bool, vocab_size: int = 517):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, 128)
        self.blocks = nn.ModuleList([SharedInvRoPEBlock(window_size, use_shift) for _ in range(4)])
        self.norm_f = nn.RMSNorm(128)
        self.lm_head = nn.Linear(128, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        self.apply(self._init_base)
        for m in self.modules():
            if isinstance(m, NonDestructiveResDynShift):
                m.reset_special_inits()

    @staticmethod
    def _init_base(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, return_captures: bool = False):
        x = self.embed(idx)
        tot_il = x.new_zeros((), dtype=torch.float32)
        caps = []
        for b in self.blocks:
            cap = {} if return_captures else None
            x, il = b(x, capture=cap)
            tot_il = tot_il + il
            if return_captures:
                caps.append(cap)
        logits = self.lm_head(self.norm_f(x))
        if return_captures:
            return logits, tot_il / 4.0, caps
        return logits, tot_il / 4.0


def probe_snapshot(model: SharedInvRoPELM, probe_batches: list, vocab_size: int) -> dict:
    was_train = model.training
    model.eval()

    tok_c = tok_t = str_c = str_t = 0
    le64_c = le64_t = gt64_c = gt64_t = 0
    loc_sum = comp_sum = cnt_all = 0.0

    act_loc_sq = act_comp_sq = 0.0
    nb_grad = 0

    for bi_idx, (xv, yv, meta) in enumerate(probe_batches):
        mask_all = (yv != -100)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, caps = model(xv, return_captures=True)
        preds = logits.argmax(dim=-1).cpu()
        gold = yv.cpu()
        for bi, (src_start, tgt_start, L, lag) in enumerate(meta):
            eq = (preds[bi, tgt_start : tgt_start + L] == gold[bi, tgt_start : tgt_start + L])
            c = int(eq.sum().item())
            tok_c += c; tok_t += L
            str_c += int(c == L); str_t += 1
            if lag <= 64:
                le64_c += c; le64_t += L
            else:
                gt64_c += c; gt64_t += L

        c_all = int(mask_all.sum().item())
        for cap in caps:
            loc_sum += float(cap["p_loc_sum"].mean(dim=1)[mask_all].sum().item())
            comp_sum += float(cap["p_comp_sum"].mean(dim=1)[mask_all].sum().item())
            cnt_all += c_all

        # Pure copy-CE KV gradient split on first 4 batches (128 sequences)
        if bi_idx < 4:
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_g, _, caps_g = model(xv, return_captures=True)
                ce_g = F.cross_entropy(logits_g.view(-1, vocab_size), yv.view(-1), ignore_index=-100)
            ce_g.backward()
            for cap in caps_g:
                act_loc_sq += float(cap["kv_raw"].grad.float().pow(2).sum().item())
                act_comp_sq += float(cap["kv_comp"].grad.float().pow(2).sum().item())
            nb_grad += 1

    model.zero_grad(set_to_none=True)
    if was_train:
        model.train()

    loc_share = 100.0 * loc_sum / max(1e-12, loc_sum + comp_sum)
    comp_grad_sq_share = 100.0 * act_comp_sq / max(1e-12, act_loc_sq + act_comp_sq)
    return {
        "acc": {
            "tok": round(100.0 * tok_c / max(1, tok_t), 2),
            "exact_str": round(100.0 * str_c / max(1, str_t), 2),
            "lag_le64": round(100.0 * le64_c / max(1, le64_t), 2),
            "lag_gt64": round(100.0 * gt64_c / max(1, gt64_t), 2),
        },
        "local_attn_share_pct": round(loc_share, 2),
        "comp_kv_grad_sq_share_pct": round(comp_grad_sq_share, 2),
        "act_loc_rms": round(math.sqrt(act_loc_sq / max(1, nb_grad)), 5),
        "act_comp_rms": round(math.sqrt(act_comp_sq / max(1, nb_grad)), 5),
    }


@torch.no_grad()
def eval_800(model: SharedInvRoPELM, content_vocab: int = 512, seed_eval: int = 12345) -> dict:
    py_s, th_s = random.getstate(), torch.get_rng_state()
    random.seed(seed_eval); torch.manual_seed(seed_eval)
    model.eval()
    tok_c = tok_t = str_c = str_t = le_c = le_t = gt_c = gt_t = 0
    for _ in range(25):  # 25 * 32 = 800 seqs
        xv, yv, meta = sample_hard_copy_batch(32, content_vocab, DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xv)
        preds = logits.argmax(dim=-1).cpu()
        gold = yv.cpu()
        for bi, (src_start, tgt_start, L, lag) in enumerate(meta):
            eq = (preds[bi, tgt_start : tgt_start + L] == gold[bi, tgt_start : tgt_start + L])
            c = int(eq.sum().item())
            tok_c += c; tok_t += L
            str_c += int(c == L); str_t += 1
            if lag <= 64:
                le_c += c; le_t += L
            else:
                gt_c += c; gt_t += L
    random.setstate(py_s); torch.set_rng_state(th_s)
    model.train()
    return {
        "tok": round(100.0 * tok_c / max(1, tok_t), 2),
        "exact_str": round(100.0 * str_c / max(1, str_t), 2),
        "lag_le64": round(100.0 * le_c / max(1, le_t), 2),
        "lag_gt64": round(100.0 * gt_c / max(1, gt_t), 2),
    }


CONFIGS = {
    "A_w64_noshift": (64, False),
    "B_w64_resdyn": (64, True),
    "C_nowin_noshift": (None, False),
    "D_nowin_resdyn": (None, True),
}
