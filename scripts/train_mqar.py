"""Reproduce Cross-Boundary Bigram MQAR (Section 4.4, Figure 5)."""

import argparse
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resdyn_csa import ResDynCSAConfig, ResDynCSALM, TRITON_AVAILABLE, enable_triton_kernels


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate_mqar_batch(batch_size: int, seq_len: int, num_pairs: int, device: torch.device):
    """Vectorized Cross-Boundary Bigram MQAR generator (half aligned, half straddling mod-4 boundaries)."""
    if seq_len == 256 and num_pairs == 12:
        aligned_starts = [i * 8 for i in range(6)]
        boundary_starts = [48 + i * 8 + 3 for i in range(6)]
        q_base = 180
    elif seq_len == 1024 and num_pairs == 24:
        aligned_starts = [i * 32 for i in range(12)]
        boundary_starts = [384 + i * 32 + 3 for i in range(12)]
        q_base = 860
    else:
        raise ValueError("Supported presets: (seq_len=256, num_pairs=12) or (seq_len=1024, num_pairs=24)")

    half = num_pairs // 2
    slots = torch.tensor(aligned_starts + boundary_starts, dtype=torch.long, device=device)
    slot_is_bnd = torch.tensor([False] * half + [True] * half, dtype=torch.bool, device=device)

    rand_scores = torch.rand((batch_size, 49 * 49), device=device)
    flat_keys = torch.topk(rand_scores, k=num_pairs, dim=-1, largest=False).indices
    k1 = (flat_keys // 49) + 1
    k2 = (flat_keys % 49) + 1
    vals = torch.randint(50, 100, (batch_size, num_pairs), device=device)

    x = torch.randint(101, 128, (batch_size, seq_len), device=device)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)
    is_bnd = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    b_idx = torch.arange(batch_size, device=device).unsqueeze(1)
    s_exp = slots.unsqueeze(0)
    x[b_idx, s_exp] = k1
    x[b_idx, s_exp + 1] = k2
    x[b_idx, s_exp + 2] = vals

    q_perm = torch.argsort(torch.rand((batch_size, num_pairs), device=device), dim=-1)
    qk1 = k1.gather(1, q_perm)
    qk2 = k2.gather(1, q_perm)
    qv = vals.gather(1, q_perm)
    qbnd = slot_is_bnd.unsqueeze(0).expand(batch_size, -1).gather(1, q_perm)

    q_pos = q_base + torch.arange(num_pairs, device=device) * 4
    q_exp = q_pos.unsqueeze(0)
    x[b_idx, q_exp] = 100  # SEP
    x[b_idx, q_exp + 1] = qk1
    x[b_idx, q_exp + 2] = qk2
    x[b_idx, q_exp + 3] = 0  # Fixed post-query delimiter matching paper benchmark
    targets[b_idx, q_exp + 2] = qv
    is_bnd[b_idx, q_exp + 2] = qbnd
    return x, targets, is_bnd


@torch.no_grad()
def evaluate(model: ResDynCSALM, batch_size: int, seq_len: int, num_pairs: int, device: torch.device, n_batches: int = 30):
    model.eval()
    tot_c = tot_n = al_c = al_n = bn_c = bn_n = 0
    for _ in range(n_batches):
        x, y, bnd = generate_mqar_batch(batch_size, seq_len, num_pairs, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(x)
        preds = logits.argmax(dim=-1)
        mask = y != -100
        corr = (preds == y) & mask
        tot_c += int(corr.sum())
        tot_n += int(mask.sum())
        al_c += int((corr & mask & ~bnd).sum())
        al_n += int((mask & ~bnd).sum())
        bn_c += int((corr & mask & bnd).sum())
        bn_n += int((mask & bnd).sum())
    model.train()
    return 100.0 * tot_c / tot_n, 100.0 * al_c / al_n, 100.0 * bn_c / bn_n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn", choices=["resdyn_csa", "windowed_csa", "full_attn"], default="resdyn_csa")
    parser.add_argument("--seq-len", type=int, choices=[256, 1024], default=1024)
    parser.add_argument("--compress-ratio", type=int, default=4)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_pairs = 24 if args.seq_len == 1024 else 12
    topk = {4: 24, 8: 12, 16: 3}[args.compress_ratio] if args.seq_len == 1024 else {4: 12, 8: 6, 16: 3}[args.compress_ratio]

    cfg = ResDynCSAConfig(
        vocab_size=128,
        hidden_size=128,
        num_layers=4,
        num_heads=4,
        head_dim=32,
        pos_dim=16,
        mlp_hidden_dim=256,
        attn_type=args.attn,
        compress_ratio=args.compress_ratio,
        window_size=32 if args.attn == "windowed_csa" else None,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=topk,
        lag_seed=0.15,
        max_seq_len=args.seq_len + 64,
        init_std=None,  # Matched PyTorch default init across all S=1024 MQAR baselines
    )
    model = ResDynCSALM(cfg).to(device)
    if device.type == "cuda" and TRITON_AVAILABLE and args.attn != "full_attn" and args.compress_ratio <= 8:
        enable_triton_kernels(model)

    lr_max, lr_min, warmup = 2e-3, 1e-4, 200
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)
    print(f"Training {args.attn} (m={args.compress_ratio}, S={args.seq_len}, pairs={num_pairs}, seed={args.seed})")
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        lr = lr_max * step / warmup if step <= warmup else lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        x, y, _ = generate_mqar_batch(args.batch_size, args.seq_len, num_pairs, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, idx_loss = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100) + 0.5 * idx_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (1000, 2000, 3000, 4500, args.steps):
            tot, al, bn = evaluate(model, args.batch_size, args.seq_len, num_pairs, device)
            print(f"step {step:4d} | acc={tot:6.2f}% (aligned={al:5.1f}%, cross-bnd={bn:5.1f}%) | {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
