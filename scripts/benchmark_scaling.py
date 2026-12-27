"""Single-layer bf16 forward+backward latency, peak training VRAM, and inference KV cache benchmark."""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resdyn_csa import FullMQAAttention, ResDynCSAAttention, enable_triton_kernels


def bench_layer(layer: torch.nn.Module, seq_len: int, batch_size: int, hidden_size: int, warmup: int = 3, iters: int = 10):
    device = torch.device("cuda")
    layer = layer.to(device).train()
    x = torch.randn(seq_len, batch_size, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)

    for _ in range(warmup):
        x.grad = None
        layer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, il = layer(x)
            loss = out.float().square().mean() + 0.5 * il
        loss.backward()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        x.grad = None
        layer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, il = layer(x)
            loss = out.float().square().mean() + 0.5 * il
        loss.backward()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del x, layer
    torch.cuda.empty_cache()
    return ms, vram_gb


def inference_kv_mb(seq_len: int, head_dim: int, compress_ratio: int, window_size: int = 0, index_head_dim: int = 0) -> float:
    # bf16 = 2 bytes/elem, B=1, single MQA KV head
    if compress_ratio == 1:
        elems = 2 * seq_len * head_dim
    else:
        n_comp = seq_len // compress_ratio
        rem = seq_len % compress_ratio
        elems = 2 * (n_comp + rem + window_size) * head_dim + n_comp * index_head_dim
    return elems * 2 / (1024 ** 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--seqs", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    args = parser.parse_args()

    D, H, d, pos_d = args.hidden_size, args.num_heads, args.head_dim, args.head_dim // 2
    print(f"GPU: {torch.cuda.get_device_name(0)} | bf16, B={args.batch_size}, D={D}, H={H}, d={d}")
    print("-" * 92)
    print(f"{'Layer':34s} | " + " | ".join(f"S={s:<5d} (ms/GB)" for s in args.seqs))
    print("-" * 92)

    configs = [
        ("FlashAttention-2 SDPA (Full)", lambda s: FullMQAAttention(D, H, d, pos_d, max_seq_len=s)),
        ("ResDyn-CSA (m=4, Eager)", lambda s: ResDynCSAAttention(D, H, d, pos_d, compress_ratio=4, window_size=None, index_topk=32, max_seq_len=s)),
        ("CSA (m=4, w=64, Triton)", lambda s: enable_triton_kernels(ResDynCSAAttention(D, H, d, pos_d, compress_ratio=4, window_size=64, overlap=True, use_res_dyn_shift=False, index_topk=32, max_seq_len=s))),
        ("ResDyn-CSA (m=4, No-Win, Triton)", lambda s: enable_triton_kernels(ResDynCSAAttention(D, H, d, pos_d, compress_ratio=4, window_size=None, index_topk=32, max_seq_len=s))),
        ("ResDyn-CSA (m=8, No-Win, Triton)", lambda s: enable_triton_kernels(ResDynCSAAttention(D, H, d, pos_d, compress_ratio=8, window_size=None, index_topk=16, max_seq_len=s))),
    ]

    for name, fn in configs:
        cells = []
        for s in args.seqs:
            ms, gb = bench_layer(fn(s), s, args.batch_size, D)
            cells.append(f"{ms:5.2f} / {gb:4.2f}")
        print(f"{name:34s} | " + " | ".join(cells))

    s_max = max(args.seqs)
    full_kv = inference_kv_mb(s_max, d, compress_ratio=1)
    m4_kv = inference_kv_mb(s_max, d, compress_ratio=4)
    m8_kv = inference_kv_mb(s_max, d, compress_ratio=8)
    m4_kv_idx = inference_kv_mb(s_max, d, compress_ratio=4, index_head_dim=32)
    m8_kv_idx = inference_kv_mb(s_max, d, compress_ratio=8, index_head_dim=32)
    print("-" * 92)
    print(f"Per-layer Inference KV Cache @ B=1, S={s_max}:")
    print(f"  Full MQA:        {full_kv:.3f} MB (1.00x)")
    print(f"  ResDyn-CSA m=4:  {m4_kv:.3f} MB ({full_kv/m4_kv:.2f}x smaller; incl. d_I=32 indexer: {m4_kv_idx:.3f} MB, {full_kv/m4_kv_idx:.2f}x)")
    print(f"  ResDyn-CSA m=8:  {m8_kv:.3f} MB ({full_kv/m8_kv:.2f}x smaller; incl. d_I=32 indexer: {m8_kv_idx:.3f} MB, {full_kv/m8_kv_idx:.2f}x)")


if __name__ == "__main__":
    main()
