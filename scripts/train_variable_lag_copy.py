"""Reproduce the Variable-Lag, Random-Phase, High-Vocab Verbatim Copy benchmark (Section 4.3, Table 3)."""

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


def generate_variable_lag_batch(
    batch_size: int,
    content_vocab: int = 512,
    pad_len: int = 176,
    device: torch.device = torch.device("cuda"),
):
    """[BOS, Noise1(P), START, A(L), END, Noise2(Q), COPY, A(L)] with P~U[0,15], L~U[16,64], Q~U[0,23]."""
    PAD, BOS, START, END, COPY = 0, 1, 2, 3, 4
    OFF = 5
    x = torch.full((batch_size, pad_len), PAD, dtype=torch.long, device=device)
    y = torch.full((batch_size, pad_len), -100, dtype=torch.long, device=device)
    lags = torch.zeros(batch_size, dtype=torch.long, device=device)

    for b in range(batch_size):
        p = random.randint(0, 15)
        l = random.randint(16, 64)
        q = random.randint(0, 23)
        noise1 = torch.randint(OFF, OFF + content_vocab, (p,), device=device)
        src = torch.randint(OFF, OFF + content_vocab, (l,), device=device)
        noise2 = torch.randint(OFF, OFF + content_vocab, (q,), device=device)

        seq = [torch.tensor([BOS], device=device)]
        if p > 0:
            seq.append(noise1)
        seq.extend([torch.tensor([START], device=device), src, torch.tensor([END], device=device)])
        if q > 0:
            seq.append(noise2)
        seq.extend([torch.tensor([COPY], device=device), src[:-1]])
        full = torch.cat(seq, dim=0)
        x[b, : full.numel()] = full

        src_start = 1 + p + 1  # index of first source token A_0
        copy_pos = src_start + l + 1 + q  # index of COPY token (predicting A_0)
        y[b, copy_pos : copy_pos + l] = src
        lags[b] = copy_pos - src_start  # = l + q + 1, matching paper benchmark

    return x, y, lags


@torch.no_grad()
def evaluate(model: ResDynCSALM, content_vocab: int, device: torch.device, n_seqs: int = 800, batch_size: int = 32):
    model.eval()
    tot_c = tot_n = ex_c = ex_n = le_c = le_n = gt_c = gt_n = 0
    for _ in range(n_seqs // batch_size):
        x, y, lags = generate_variable_lag_batch(batch_size, content_vocab=content_vocab, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        preds = logits.argmax(dim=-1)
        mask = y != -100
        corr = (preds == y) & mask
        tot_c += int(corr.sum())
        tot_n += int(mask.sum())
        ex_c += int(((corr | ~mask).all(dim=-1)).sum())
        ex_n += batch_size

        le_mask = (lags <= 64).unsqueeze(1) & mask
        gt_mask = (lags > 64).unsqueeze(1) & mask
        le_c += int((corr & le_mask).sum())
        le_n += int(le_mask.sum())
        gt_c += int((corr & gt_mask).sum())
        gt_n += int(gt_mask.sum())

    model.train()
    return {
        "tok": 100.0 * tot_c / max(1, tot_n),
        "exact": 100.0 * ex_c / max(1, ex_n),
        "lag_le64": 100.0 * le_c / max(1, le_n),
        "lag_gt64": 100.0 * gt_c / max(1, gt_n),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn", choices=["resdyn_csa", "windowed_csa", "w64_resdyn_csa", "full_attn"], default="resdyn_csa")
    parser.add_argument("--compress-ratio", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-triton", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topk = 32 if args.compress_ratio == 4 else 16
    cfg = ResDynCSAConfig(
        vocab_size=args.vocab + 5,
        hidden_size=128,
        num_layers=4,
        num_heads=4,
        head_dim=32,
        pos_dim=16,
        mlp_hidden_dim=384,
        attn_type=args.attn,
        compress_ratio=args.compress_ratio,
        window_size=64 if "windowed" in args.attn or "w64" in args.attn else None,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=topk,
        lag_seed=0.15,
        max_seq_len=256,
        init_std=0.02,
    )
    model = ResDynCSALM(cfg).to(device)
    if device.type == "cuda" and TRITON_AVAILABLE and not args.no_triton and args.attn != "full_attn":
        enable_triton_kernels(model)

    lr_max, lr_min, warmup = 2e-3, 1e-4, 150
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)
    print(f"Training {args.attn} (m={args.compress_ratio}, V={args.vocab}, params={model.count_parameters():,})")
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        lr = lr_max * step / warmup if step <= warmup else lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        x, y, _ = generate_variable_lag_batch(args.batch_size, content_vocab=args.vocab, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, idx_loss = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100) + 0.5 * idx_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (500, 1000, 2000, 3000, args.steps):
            ev = evaluate(model, args.vocab, device)
            print(
                f"step {step:4d} | tok={ev['tok']:6.2f}% exact={ev['exact']:6.2f}% | "
                f"lag<=64: {ev['lag_le64']:5.1f}%  lag>64: {ev['lag_gt64']:5.1f}% | {time.perf_counter()-t0:.1f}s"
            )


if __name__ == "__main__":
    main()
