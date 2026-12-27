"""Verify fp32 numerical equivalence and strict causality of fused Triton kernels vs. eager PyTorch."""

import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resdyn_csa import (
    NonDestructiveResDynShift,
    ResDynCSAAttention,
    ResDynCSAConfig,
    ResDynCSALM,
    enable_triton_kernels,
    triton_csa_sparse_attn,
    triton_res_dyn_shift,
)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to verify Triton kernels.")
    device = torch.device("cuda")
    torch.manual_seed(42)

    print("=== 1. NonDestructiveResDynShift (fp32) ===")
    S, B, D, G, K = 128, 2, 128, 8, 4
    GD = D // G
    x_ref = torch.randn(S, B, D, device=device, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    mod_ref = NonDestructiveResDynShift(D, n_groups=G, hid=16, lag_seed=0.15, kernel_size=K).to(device)
    mod_tri = copy.deepcopy(mod_ref)
    enable_triton_kernels(mod_tri)

    y_ref = mod_ref(x_ref)
    y_tri = mod_tri(x_tri)
    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_tri.backward(grad_out)

    fwd_err = (y_ref - y_tri).abs().max().item()
    dx_err = (x_ref.grad - x_tri.grad).abs().max().item()
    dc_err = (mod_ref.c.grad - mod_tri.c.grad).abs().max().item()
    dup_err = (mod_ref.dyn_up.weight.grad - mod_tri.dyn_up.weight.grad).abs().max().item()
    print(f"  fwd={fwd_err:.2e}  dx={dx_err:.2e}  dc={dc_err:.2e}  dW_up={dup_err:.2e}")
    assert fwd_err < 1e-5 and dx_err < 1e-5 and dc_err < 1e-4

    print("=== 2. Fused MQA Sparse Attention + Attention Sink (fp32) ===")
    B, S, H, d, N_KV, K_SEL = 2, 64, 6, 64, 80, 36
    q1 = torch.randn(B, S, H, d, device=device, requires_grad=True)
    k1 = torch.randn(B, N_KV, d, device=device, requires_grad=True)
    v1 = torch.randn(B, N_KV, d, device=device, requires_grad=True)
    s1 = torch.randn(H, device=device, requires_grad=True)
    idxs = torch.randint(-2, N_KV, (B, S, K_SEL), device=device)
    scale = d ** -0.5

    q2, k2, v2, s2 = [t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, s1)]
    out_tri, _ = triton_csa_sparse_attn(q2, k2, v2, idxs, s2, scale, n_loc=4, compute_comp_probs=False)

    # Eager reference
    b_off = (torch.arange(B, device=device) * N_KV).view(B, 1, 1)
    safe = idxs.clamp(min=0) + b_off
    k_g = k1.reshape(B * N_KV, d).index_select(0, safe.reshape(-1)).view(B, S, K_SEL, d)
    v_g = v1.reshape(B * N_KV, d).index_select(0, safe.reshape(-1)).view(B, S, K_SEL, d)
    scores = torch.einsum("bshd,bskd->bhsk", q1, k_g) * scale
    scores = scores.masked_fill((idxs < 0).unsqueeze(1), float("-inf"))
    sink = s1.view(1, H, 1, 1)
    m = torch.maximum(scores.max(dim=-1, keepdim=True).values, sink)
    exp_s = torch.exp(scores - m)
    probs = exp_s / (exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - m))
    out_ref = torch.einsum("bhsk,bskd->bshd", probs, v_g)

    do = torch.randn_like(out_ref)
    out_ref.backward(do)
    out_tri.backward(do)
    print(
        f"  fwd={(out_ref - out_tri).abs().max().item():.2e}  "
        f"dq={(q1.grad - q2.grad).abs().max().item():.2e}  "
        f"dk={(k1.grad - k2.grad).abs().max().item():.2e}  "
        f"dv={(v1.grad - v2.grad).abs().max().item():.2e}  "
        f"ds={(s1.grad - s2.grad).abs().max().item():.2e}"
    )
    assert (out_ref - out_tri).abs().max().item() < 1e-5

    print("=== 3. Full ResDynCSAAttention Layer (fp32) ===")
    attn_ref = ResDynCSAAttention(
        hidden_size=128, num_heads=4, head_dim=32, pos_dim=16,
        compress_ratio=4, window_size=None, index_n_heads=4, index_head_dim=16, index_topk=12,
        use_res_dyn_shift=True, lag_seed=0.15, overlap=False, max_seq_len=256,
    ).to(device)
    attn_tri = copy.deepcopy(attn_ref)
    enable_triton_kernels(attn_tri)

    x1 = torch.randn(96, 2, 128, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    o1, il1 = attn_ref(x1)
    o2, il2 = attn_tri(x2)
    g = torch.randn_like(o1)
    (o1 * g).sum().add(0.5 * il1).backward()
    (o2 * g).sum().add(0.5 * il2).backward()
    print(
        f"  fwd={(o1 - o2).abs().max().item():.2e}  "
        f"dx={(x1.grad - x2.grad).abs().max().item():.2e}  "
        f"d_idx_loss={abs(il1.item() - il2.item()):.2e}"
    )
    assert (o1 - o2).abs().max().item() < 1e-5
    assert (x1.grad - x2.grad).abs().max().item() < 1e-5

    print("=== 4. Strict Autoregressive Causality Check (3-Layer ResDynCSALM) ===")
    cfg = ResDynCSAConfig(
        vocab_size=256, hidden_size=128, num_layers=3, num_heads=4, head_dim=32,
        pos_dim=16, mlp_hidden_dim=256, compress_ratio=4, index_head_dim=16, index_topk=8,
        lag_seed=0.15, max_seq_len=128,
    )
    lm = ResDynCSALM(cfg).to(device).eval()
    enable_triton_kernels(lm)
    inp1 = torch.randint(0, 256, (2, 64), device=device)
    inp2 = inp1.clone()
    inp2[:, 32:] = torch.randint(0, 256, (2, 32), device=device)
    with torch.no_grad():
        log1, _ = lm(inp1)
        log2, _ = lm(inp2)
    prefix_leak = (log1[:, :32] - log2[:, :32]).abs().max().item()
    suffix_diff = (log1[:, 32:] - log2[:, 32:]).abs().max().item()
    print(f"  prefix_leak={prefix_leak:.2e}  suffix_diff={suffix_diff:.2f}")
    assert prefix_leak == 0.0 and suffix_diff > 0.1
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
