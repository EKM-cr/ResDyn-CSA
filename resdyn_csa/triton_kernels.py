"""Fused MQA-aware Triton kernels for ResDyn-CSA:
1. triton_res_dyn_shift:        Fused NonDestructiveResDynShift (forward + zero-atomic backward)
2. triton_csa_sparse_attn:      Fused MQA sparse gather + online-softmax + attention sink
3. triton_lightning_indexer_topk: Fused ReLU-weighted Lightning Indexer + O(S * k_sel) sparse backward
"""

import os
import types
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F

if os.name == "nt" and not os.environ.get("CUDA_PATH"):
    _cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if _cuda_root.exists():
        _vers = sorted(_cuda_root.glob("v*"), reverse=True)
        if _vers:
            os.environ["CUDA_PATH"] = str(_vers[0])

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    # =========================================================================
    # 1. Fused NonDestructiveResDynShift Kernel
    # =========================================================================

    @triton.jit
    def _res_dyn_shift_fwd_kernel(
        x_ptr,      # [S, B, G, GD]
        c_ptr,      # [K, G, GD] (fp32)
        delta_ptr,  # [S, B, G, K] (fp32)
        y_ptr,      # [S, B, G, GD]
        S: tl.constexpr,
        B: tl.constexpr,
        G: tl.constexpr,
        GD: tl.constexpr,
        K: tl.constexpr,
        BLOCK_GD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid % G
        tmp = pid // G
        b = tmp % B
        s = tmp // B

        offs_d = tl.arange(0, BLOCK_GD)
        mask_d = offs_d < GD

        d_base = ((s * B + b) * G + g) * K
        acc = tl.zeros((BLOCK_GD,), dtype=tl.float32)

        for k in tl.static_range(K):
            src_s = s - k
            if src_s >= 0:
                c_val = tl.load(c_ptr + (k * G + g) * GD + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                del_val = tl.load(delta_ptr + d_base + k).to(tl.float32)
                x_val = tl.load(
                    x_ptr + ((src_s * B + b) * G + g) * GD + offs_d,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
                acc += (c_val + del_val) * x_val

        y_off = ((s * B + b) * G + g) * GD + offs_d
        tl.store(y_ptr + y_off, acc.to(y_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _res_dyn_shift_bwd_kernel(
        x_ptr,       # [S, B, G, GD]
        c_ptr,       # [K, G, GD] (fp32)
        delta_ptr,   # [S, B, G, K] (fp32)
        dy_ptr,      # [S, B, G, GD]
        dx_ptr,      # [S, B, G, GD]
        ddelta_ptr,  # [S, B, G, K] (fp32)
        S: tl.constexpr,
        B: tl.constexpr,
        G: tl.constexpr,
        GD: tl.constexpr,
        K: tl.constexpr,
        BLOCK_GD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid % G
        tmp = pid // G
        b = tmp % B
        s = tmp // B

        offs_d = tl.arange(0, BLOCK_GD)
        mask_d = offs_d < GD

        cur_base_d = ((s * B + b) * G + g) * GD
        dy_cur = tl.load(dy_ptr + cur_base_d + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        dd_base = ((s * B + b) * G + g) * K
        dx_acc = tl.zeros((BLOCK_GD,), dtype=tl.float32)

        for k in tl.static_range(K):
            src_s = s - k
            if src_s >= 0:
                x_src = tl.load(
                    x_ptr + ((src_s * B + b) * G + g) * GD + offs_d,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
                dd_val = tl.sum(dy_cur * x_src, axis=0)
            else:
                dd_val = 0.0
            tl.store(ddelta_ptr + dd_base + k, dd_val)

            dst_s = s + k
            if dst_s < S:
                c_val = tl.load(c_ptr + (k * G + g) * GD + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                del_dst = tl.load(delta_ptr + ((dst_s * B + b) * G + g) * K + k).to(tl.float32)
                dy_dst = tl.load(
                    dy_ptr + ((dst_s * B + b) * G + g) * GD + offs_d,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
                dx_acc += (c_val + del_dst) * dy_dst

        tl.store(dx_ptr + cur_base_d + offs_d, dx_acc.to(dx_ptr.dtype.element_ty), mask=mask_d)

    class _ResDynShiftFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, c: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            x = x.contiguous()
            S, B, G, GD = x.shape
            K = delta.shape[-1]
            c_f32 = c.float().contiguous().view(K, G, GD)
            delta_f32 = delta.float().contiguous()
            y = torch.empty_like(x)
            BLOCK_GD = triton.next_power_of_2(GD)
            _res_dyn_shift_fwd_kernel[(S * B * G,)](
                x, c_f32, delta_f32, y, S=S, B=B, G=G, GD=GD, K=K, BLOCK_GD=BLOCK_GD
            )
            ctx.save_for_backward(x, c_f32, delta_f32)
            ctx.c_dtype = c.dtype
            ctx.delta_dtype = delta.dtype
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            x, c_f32, delta_f32 = ctx.saved_tensors
            dy = dy.contiguous()
            S, B, G, GD = x.shape
            K = delta_f32.shape[-1]
            D = G * GD
            dx = torch.empty_like(x)
            ddelta = torch.empty_like(delta_f32)
            BLOCK_GD = triton.next_power_of_2(GD)
            _res_dyn_shift_bwd_kernel[(S * B * G,)](
                x, c_f32, delta_f32, dy, dx, ddelta, S=S, B=B, G=G, GD=GD, K=K, BLOCK_GD=BLOCK_GD
            )
            x_flat = x.view(S, B, D).float()
            dy_flat = dy.view(S, B, D).float()
            dc = torch.zeros((K, D), device=x.device, dtype=torch.float32)
            for k in range(K):
                if S > k:
                    dc[k] = (dy_flat[k:] * x_flat[: S - k]).sum(dim=(0, 1))
            return dx, dc.to(ctx.c_dtype), ddelta.to(ctx.delta_dtype)

    # =========================================================================
    # 2. Fused MQA Sparse Attention Kernel with Online-Softmax Attention Sink
    # =========================================================================

    @triton.jit
    def _csa_sparse_attn_fwd_kernel(
        q_ptr,          # [B, S, H, D]
        k_ptr,          # [B, N_KV, D]
        v_ptr,          # [B, N_KV, D]
        idx_ptr,        # [B, S, K_SEL] (int32)
        sink_ptr,       # [H] (fp32)
        out_ptr,        # [B, S, H, D]
        lse_ptr,        # [B, S, H] (fp32)
        comp_prob_ptr,  # [B, S, K_COMP] (fp32)
        scale,
        B, S, N_KV, K_SEL, N_LOC, K_COMP,
        H: tl.constexpr,
        D: tl.constexpr,
        H_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COMPUTE_COMP_PROBS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        s = pid % S
        b = pid // S

        offs_h = tl.arange(0, H_PAD)
        offs_d = tl.arange(0, D_PAD)
        mask_h = offs_h < H
        mask_d = offs_d < D

        q_base = (b * S + s) * H * D
        q = tl.load(
            q_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)

        sink = tl.load(sink_ptr + offs_h, mask=mask_h, other=-1e9).to(tl.float32)

        m_i = sink
        l_i = tl.full((H_PAD,), 1.0, dtype=tl.float32)
        acc = tl.zeros((H_PAD, D_PAD), dtype=tl.float32)

        idx_base = (b * S + s) * K_SEL
        kv_batch_base = b * N_KV * D

        for k_start in range(0, K_SEL, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            in_k = offs_k < K_SEL
            raw_idx = tl.load(idx_ptr + idx_base + offs_k, mask=in_k, other=-1)
            valid_k = in_k & (raw_idx >= 0)
            safe_idx = tl.where(valid_k, raw_idx, 0)

            k_blk = tl.load(
                k_ptr + kv_batch_base + safe_idx[:, None] * D + offs_d[None, :],
                mask=valid_k[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_ptr + kv_batch_base + safe_idx[:, None] * D + offs_d[None, :],
                mask=valid_k[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)

            scores = tl.dot(q, tl.trans(k_blk), input_precision="ieee") * scale
            scores = tl.where(valid_k[None, :], scores, float("-inf"))

            m_blk = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(valid_k[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v_blk, input_precision="ieee")
            m_i = m_new

        inv_l = 1.0 / l_i
        out = acc * inv_l[:, None]
        lse = m_i + tl.log(l_i)

        tl.store(
            out_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_h[:, None] & mask_d[None, :],
        )
        lse_base = (b * S + s) * H
        tl.store(lse_ptr + lse_base + offs_h, lse, mask=mask_h)

        if COMPUTE_COMP_PROBS:
            comp_base = (b * S + s) * K_COMP
            for c_start in range(0, K_COMP, BLOCK_K):
                offs_c = c_start + tl.arange(0, BLOCK_K)
                in_c = offs_c < K_COMP
                offs_k = N_LOC + offs_c
                raw_idx = tl.load(idx_ptr + idx_base + offs_k, mask=in_c, other=-1)
                valid_c = in_c & (raw_idx >= 0)
                safe_idx = tl.where(valid_c, raw_idx, 0)

                k_blk = tl.load(
                    k_ptr + kv_batch_base + safe_idx[:, None] * D + offs_d[None, :],
                    mask=valid_c[:, None] & mask_d[None, :],
                    other=0.0,
                ).to(tl.float32)

                scores = tl.dot(q, tl.trans(k_blk), input_precision="ieee") * scale
                probs = tl.exp(scores - lse[:, None])
                probs = tl.where(mask_h[:, None] & valid_c[None, :], probs, 0.0)
                prob_sum = tl.sum(probs, axis=0)
                tl.store(comp_prob_ptr + comp_base + offs_c, prob_sum, mask=in_c)

    @triton.jit
    def _csa_sparse_attn_bwd_kernel(
        q_ptr,      # [B, S, H, D]
        k_ptr,      # [B, N_KV, D]
        v_ptr,      # [B, N_KV, D]
        idx_ptr,    # [B, S, K_SEL] (int32)
        sink_ptr,   # [H] (fp32)
        out_ptr,    # [B, S, H, D]
        lse_ptr,    # [B, S, H] (fp32)
        do_ptr,     # [B, S, H, D]
        dq_ptr,     # [B, S, H, D]
        dk_ptr,     # [B, N_KV, D] (fp32, zero-init)
        dv_ptr,     # [B, N_KV, D] (fp32, zero-init)
        dsink_ptr,  # [H] (fp32, zero-init)
        scale,
        B, S, N_KV, K_SEL,
        H: tl.constexpr,
        D: tl.constexpr,
        H_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        s = pid % S
        b = pid // S

        offs_h = tl.arange(0, H_PAD)
        offs_d = tl.arange(0, D_PAD)
        mask_h = offs_h < H
        mask_d = offs_d < D

        q_base = (b * S + s) * H * D
        q = tl.load(
            q_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.load(
            out_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)

        lse_base = (b * S + s) * H
        lse = tl.load(lse_ptr + lse_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        sink = tl.load(sink_ptr + offs_h, mask=mask_h, other=-1e9).to(tl.float32)

        delta = tl.sum(out * do, axis=1)
        p_sink = tl.where(mask_h, tl.exp(sink - lse), 0.0)
        tl.atomic_add(dsink_ptr + offs_h, -p_sink * delta, mask=mask_h)

        dq = tl.zeros((H_PAD, D_PAD), dtype=tl.float32)
        idx_base = (b * S + s) * K_SEL
        kv_batch_base = b * N_KV * D

        for k_start in range(0, K_SEL, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            in_k = offs_k < K_SEL
            raw_idx = tl.load(idx_ptr + idx_base + offs_k, mask=in_k, other=-1)
            valid_k = in_k & (raw_idx >= 0)
            safe_idx = tl.where(valid_k, raw_idx, 0)

            k_blk = tl.load(
                k_ptr + kv_batch_base + safe_idx[:, None] * D + offs_d[None, :],
                mask=valid_k[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_ptr + kv_batch_base + safe_idx[:, None] * D + offs_d[None, :],
                mask=valid_k[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)

            scores = tl.dot(q, tl.trans(k_blk), input_precision="ieee") * scale
            p = tl.exp(scores - lse[:, None])
            p = tl.where(mask_h[:, None] & valid_k[None, :], p, 0.0)

            dp = tl.dot(do, tl.trans(v_blk), input_precision="ieee")
            ds = p * (dp - delta[:, None]) * scale
            ds = tl.where(mask_h[:, None] & valid_k[None, :], ds, 0.0)

            dq += tl.dot(ds, k_blk, input_precision="ieee")
            dv_local = tl.dot(tl.trans(p), do, input_precision="ieee")
            dk_local = tl.dot(tl.trans(ds), q, input_precision="ieee")

            tl.atomic_add(
                dk_ptr + kv_batch_base + safe_idx[:, None] * D + offs_d[None, :],
                dk_local,
                mask=valid_k[:, None] & mask_d[None, :],
            )
            tl.atomic_add(
                dv_ptr + kv_batch_base + safe_idx[:, None] * D + offs_d[None, :],
                dv_local,
                mask=valid_k[:, None] & mask_d[None, :],
            )

        tl.store(
            dq_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            dq.to(dq_ptr.dtype.element_ty),
            mask=mask_h[:, None] & mask_d[None, :],
        )

    class _CSASparseAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            q: torch.Tensor,
            k_full: torch.Tensor,
            v_full: torch.Tensor,
            all_idxs: torch.Tensor,
            attn_sink: torch.Tensor,
            softmax_scale: float,
            n_loc: int,
            compute_comp_probs: bool,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            q = q.contiguous()
            k_full = k_full.contiguous()
            v_full = v_full.contiguous()
            all_idxs_i32 = all_idxs.to(torch.int32).contiguous()
            sink_f32 = attn_sink.float().contiguous()

            B, S, H, D = q.shape
            N_KV = k_full.shape[1]
            K_SEL = all_idxs_i32.shape[-1]
            K_COMP = max(0, K_SEL - n_loc)

            H_PAD = max(16, triton.next_power_of_2(H))
            D_PAD = max(16, triton.next_power_of_2(D))
            BLOCK_K = 32

            out = torch.empty_like(q)
            lse = torch.empty((B, S, H), device=q.device, dtype=torch.float32)
            if compute_comp_probs and K_COMP > 0:
                comp_probs = torch.empty((B, S, K_COMP), device=q.device, dtype=torch.float32)
                do_comp = True
            else:
                comp_probs = torch.empty((1,), device=q.device, dtype=torch.float32)
                do_comp = False

            _csa_sparse_attn_fwd_kernel[(B * S,)](
                q, k_full, v_full, all_idxs_i32, sink_f32, out, lse, comp_probs,
                softmax_scale, B, S, N_KV, K_SEL, n_loc, K_COMP,
                H=H, D=D, H_PAD=H_PAD, D_PAD=D_PAD, BLOCK_K=BLOCK_K,
                COMPUTE_COMP_PROBS=do_comp,
            )

            ctx.save_for_backward(q, k_full, v_full, all_idxs_i32, sink_f32, out, lse)
            ctx.softmax_scale = softmax_scale
            ctx.H_PAD = H_PAD
            ctx.D_PAD = D_PAD
            ctx.BLOCK_K = BLOCK_K
            ctx.mark_non_differentiable(comp_probs)
            return out, comp_probs

        @staticmethod
        def backward(ctx, do: torch.Tensor, _dcomp_probs):
            q, k_full, v_full, all_idxs_i32, sink_f32, out, lse = ctx.saved_tensors
            do = do.contiguous()
            B, S, H, D = q.shape
            N_KV = k_full.shape[1]
            K_SEL = all_idxs_i32.shape[-1]

            dq = torch.empty_like(q)
            dk = torch.zeros((B, N_KV, D), device=q.device, dtype=torch.float32)
            dv = torch.zeros((B, N_KV, D), device=q.device, dtype=torch.float32)
            dsink = torch.zeros((H,), device=q.device, dtype=torch.float32)

            _csa_sparse_attn_bwd_kernel[(B * S,)](
                q, k_full, v_full, all_idxs_i32, sink_f32, out, lse, do, dq, dk, dv, dsink,
                ctx.softmax_scale, B, S, N_KV, K_SEL,
                H=H, D=D, H_PAD=ctx.H_PAD, D_PAD=ctx.D_PAD, BLOCK_K=ctx.BLOCK_K,
            )
            return dq, dk.to(k_full.dtype), dv.to(v_full.dtype), None, dsink.to(sink_f32.dtype), None, None, None

    # =========================================================================
    # 3. Fused Lightning Indexer Scoring + O(S * k_sel) Sparse Backward
    # =========================================================================

    @triton.jit
    def _lightning_indexer_fwd_kernel(
        q_ptr,    # [B, H_I, S, D_I]
        k_ptr,    # [B, N_C, D_I]
        w_ptr,    # [B, H_I, S]
        out_ptr,  # [B, S, N_C] (fp32)
        scale,
        B, S, N_C, RATIO,
        H_I: tl.constexpr,
        D_I: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_c = tl.program_id(2)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_d = tl.arange(0, D_PAD)
        mask_s = offs_s < S
        mask_c = offs_c < N_C
        mask_d = offs_d < D_I

        max_s = tl.minimum((pid_s + 1) * BLOCK_S - 1, S - 1)
        min_c = pid_c * BLOCK_C
        if min_c >= (max_s + 1) // RATIO:
            neg_inf = tl.full((BLOCK_S, BLOCK_C), float("-inf"), dtype=tl.float32)
            out_base = pid_b * S * N_C
            tl.store(
                out_ptr + out_base + offs_s[:, None] * N_C + offs_c[None, :],
                neg_inf,
                mask=mask_s[:, None] & mask_c[None, :],
            )
            return

        k_base = pid_b * N_C * D_I
        k = tl.load(
            k_ptr + k_base + offs_c[:, None] * D_I + offs_d[None, :],
            mask=mask_c[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for h in tl.static_range(H_I):
            q_base = (pid_b * H_I + h) * S * D_I
            q = tl.load(
                q_ptr + q_base + offs_s[:, None] * D_I + offs_d[None, :],
                mask=mask_s[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            w_base = (pid_b * H_I + h) * S
            w = tl.load(w_ptr + w_base + offs_s, mask=mask_s, other=0.0).to(tl.float32)

            dots = tl.dot(q, tl.trans(k), input_precision="ieee")
            dots = tl.maximum(dots, 0.0)
            acc += dots * w[:, None]

        acc = acc * scale
        valid_causal = offs_c[None, :] < ((offs_s[:, None] + 1) // RATIO)
        acc = tl.where(valid_causal, acc, float("-inf"))

        out_base = pid_b * S * N_C
        tl.store(
            out_ptr + out_base + offs_s[:, None] * N_C + offs_c[None, :],
            acc,
            mask=mask_s[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _lightning_indexer_bwd_sparse_kernel(
        q_ptr,     # [B, H_I, S, D_I]
        k_ptr,     # [B, N_C, D_I]
        w_ptr,     # [B, H_I, S]
        topk_ptr,  # [B, S, K_SEL] (int32)
        dsel_ptr,  # [B, S, K_SEL] (fp32)
        dq_ptr,    # [B, H_I, S, D_I] (fp32)
        dk_ptr,    # [B, N_C, D_I] (fp32, zero-init)
        dw_ptr,    # [B, H_I, S] (fp32)
        scale,
        B, S, N_C, K_SEL,
        H_I: tl.constexpr,
        D_I: tl.constexpr,
        D_PAD: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        s = pid % S
        b = pid // S

        offs_k = tl.arange(0, K_PAD)
        offs_d = tl.arange(0, D_PAD)
        mask_k = offs_k < K_SEL
        mask_d = offs_d < D_I

        sel_base = (b * S + s) * K_SEL
        idx = tl.load(topk_ptr + sel_base + offs_k, mask=mask_k, other=0)
        dsel = tl.load(dsel_ptr + sel_base + offs_k, mask=mask_k, other=0.0).to(tl.float32) * scale
        valid_k = mask_k & (idx >= 0) & (idx < N_C) & (dsel != 0.0)
        safe_idx = tl.where(valid_k, idx, 0)

        k_base = b * N_C * D_I
        k_mat = tl.load(
            k_ptr + k_base + safe_idx[:, None] * D_I + offs_d[None, :],
            mask=valid_k[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)

        dk_local = tl.zeros((K_PAD, D_PAD), dtype=tl.float32)

        for h in tl.static_range(H_I):
            q_off = ((b * H_I + h) * S + s) * D_I
            q_vec = tl.load(q_ptr + q_off + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w_off = (b * H_I + h) * S + s
            w_val = tl.load(w_ptr + w_off).to(tl.float32)

            dots = tl.sum(k_mat * q_vec[None, :], axis=1)
            pos = valid_k & (dots > 0.0)
            relu_dots = tl.where(pos, dots, 0.0)

            dw_val = tl.sum(dsel * relu_dots, axis=0)
            tl.store(dw_ptr + w_off, dw_val)

            g = tl.where(pos, dsel * w_val, 0.0)
            dq_vec = tl.sum(g[:, None] * k_mat, axis=0)
            tl.store(dq_ptr + q_off + offs_d, dq_vec, mask=mask_d)
            dk_local += g[:, None] * q_vec[None, :]

        tl.atomic_add(
            dk_ptr + k_base + safe_idx[:, None] * D_I + offs_d[None, :],
            dk_local,
            mask=valid_k[:, None] & mask_d[None, :],
        )

    class _LightningIndexerTopkFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            q_i: torch.Tensor,
            k_i: torch.Tensor,
            w_i: torch.Tensor,
            softmax_scale: float,
            compress_ratio: int,
            index_topk: int,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            q_i = q_i.contiguous()
            k_i = k_i.contiguous()
            w_i = w_i.contiguous()

            B, H_I, S, D_I = q_i.shape
            N_C = k_i.shape[1]
            scores = torch.empty((B, S, N_C), device=q_i.device, dtype=torch.float32)

            D_PAD = max(16, triton.next_power_of_2(D_I))
            BLOCK_S = 32
            BLOCK_C = 32
            grid = (B, triton.cdiv(S, BLOCK_S), triton.cdiv(N_C, BLOCK_C))
            _lightning_indexer_fwd_kernel[grid](
                q_i, k_i, w_i, scores,
                softmax_scale, B, S, N_C, compress_ratio,
                H_I=H_I, D_I=D_I, D_PAD=D_PAD, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C,
            )

            k_sel = min(index_topk, N_C)
            topk_scores, topk_idx = torch.topk(scores, k=k_sel, dim=-1)
            topk_idx_i32 = topk_idx.to(torch.int32).contiguous()

            ctx.save_for_backward(q_i, k_i, w_i, topk_idx_i32)
            ctx.softmax_scale = softmax_scale
            ctx.mark_non_differentiable(topk_idx)
            return topk_scores, topk_idx

        @staticmethod
        def backward(ctx, d_topk_scores: torch.Tensor, _d_idx):
            q_i, k_i, w_i, topk_idx_i32 = ctx.saved_tensors
            d_topk_scores = d_topk_scores.float().contiguous()
            B, H_I, S, D_I = q_i.shape
            N_C = k_i.shape[1]
            K_SEL = topk_idx_i32.shape[-1]

            dq = torch.empty((B, H_I, S, D_I), device=q_i.device, dtype=torch.float32)
            dk = torch.zeros((B, N_C, D_I), device=q_i.device, dtype=torch.float32)
            dw = torch.empty((B, H_I, S), device=q_i.device, dtype=torch.float32)

            D_PAD = max(16, triton.next_power_of_2(D_I))
            K_PAD = max(16, triton.next_power_of_2(K_SEL))
            _lightning_indexer_bwd_sparse_kernel[(B * S,)](
                q_i, k_i, w_i, topk_idx_i32, d_topk_scores, dq, dk, dw,
                ctx.softmax_scale, B, S, N_C, K_SEL,
                H_I=H_I, D_I=D_I, D_PAD=D_PAD, K_PAD=K_PAD,
            )
            return dq.to(q_i.dtype), dk.to(k_i.dtype), dw.to(w_i.dtype), None, None, None


def _require_triton() -> None:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed. Install triton (or triton-windows on Windows) to use fused kernels.")


def triton_res_dyn_shift(x: torch.Tensor, c: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Fused NonDestructiveResDynShift mixing: y[s,b,g,d] = sum_k (c[k,g,d] + delta[s,b,g,k]) * x[s-k,b,g,d]."""
    _require_triton()
    return _ResDynShiftFn.apply(x, c, delta)


def triton_csa_sparse_attn(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    all_idxs: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    n_loc: int = 0,
    compute_comp_probs: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused MQA sparse gather + online-softmax + attention sink for decoupled K and V."""
    _require_triton()
    return _CSASparseAttnFn.apply(
        q, k_full, v_full, all_idxs, attn_sink, softmax_scale, n_loc, compute_comp_probs
    )


def triton_lightning_indexer_topk(
    q_i: torch.Tensor,
    k_i: torch.Tensor,
    w_i: torch.Tensor,
    softmax_scale: float,
    compress_ratio: int,
    index_topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Lightning Indexer returning (topk_scores, topk_idx) with O(S * k_sel) sparse backward."""
    _require_triton()
    return _LightningIndexerTopkFn.apply(q_i, k_i, w_i, softmax_scale, compress_ratio, index_topk)


def _fast_resdyn_shift_forward(self, x: torch.Tensor) -> torch.Tensor:
    sq, b, d = x.shape
    g, dg, k = self.n_groups, self.d_g, self.kernel_size
    z1 = F.pad(x[:-1], (0, 0, 0, 0, 1, 0)) if sq > 1 else torch.zeros_like(x)
    h = F.silu(self.dyn_cur(x) + self.dyn_prev(z1))
    delta = torch.tanh(self.dyn_up(h)).view(sq, b, k, g).permute(0, 1, 3, 2).contiguous()
    y = triton_res_dyn_shift(x.view(sq, b, g, dg), self.c, delta)
    return y.reshape(sq, b, d)


def _fast_resdyn_csa_attention_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    n_loc = local_idx.shape[-1]

    indexer_loss = x.new_zeros((), dtype=torch.float32)
    if n_compressed > 0:
        valid_counts = torch.arange(1, sq + 1, device=x.device).unsqueeze(1) // r
        idx_mod = self.indexer
        x_det = x.detach()
        q_i = idx_mod.rope(idx_mod.wq(x_det).view(sq, b, idx_mod.n_heads, idx_mod.head_dim))
        w_i = idx_mod.ww(x_det) * (idx_mod.n_heads ** -0.5)
        k_i = idx_mod.compressor(x_det)

        topk_scores, topk_comp = triton_lightning_indexer_topk(
            q_i.permute(1, 2, 0, 3),
            k_i.permute(1, 0, 2),
            w_i.permute(1, 2, 0),
            idx_mod.softmax_scale,
            r,
            idx_mod.index_topk,
        )
        valid = (topk_comp >= 0) & (topk_comp < valid_counts.unsqueeze(0))
        comp_idxs = torch.where(valid, topk_comp + sq, -1)
        all_idxs = torch.cat([local_idx, comp_idxs], dim=-1)
    else:
        all_idxs = local_idx
        topk_scores = valid = None

    q_bshd = q.permute(1, 0, 2, 3)
    k_bnd = k_full.permute(1, 0, 2)
    v_bnd = v_full.permute(1, 0, 2)
    need_comp = bool(self.training and n_compressed > 0 and topk_scores is not None)
    out_bshd, comp_probs = triton_csa_sparse_attn(
        q_bshd, k_bnd, v_bnd, all_idxs, self.attn_sink, self.softmax_scale,
        n_loc=n_loc, compute_comp_probs=need_comp,
    )
    out = out_bshd.permute(1, 0, 2, 3).contiguous().view(sq, b, self.num_heads * self.head_dim)
    out = self.wo(out)

    if need_comp:
        comp_probs = comp_probs.masked_fill(~valid, 0.0)
        row_sum = comp_probs.sum(dim=-1, keepdim=True)
        has_mass = (row_sum > 1e-12).squeeze(-1)
        if has_mass.any():
            target_p = comp_probs / row_sum.clamp_min(1e-30)
            sel_logits = topk_scores.masked_fill(~valid, -1e9)
            log_q = F.log_softmax(sel_logits, dim=-1)
            kl = (target_p * (target_p.clamp_min(1e-30).log() - log_q)).sum(dim=-1)
            indexer_loss = kl[has_mass].mean()

    return out, indexer_loss


def enable_triton_kernels(model: torch.nn.Module) -> torch.nn.Module:
    """Non-invasively accelerate NonDestructiveResDynShift and ResDynCSAAttention with fused Triton kernels."""
    _require_triton()
    from .modules import NonDestructiveResDynShift, ResDynCSAAttention

    for mod in model.modules():
        if isinstance(mod, NonDestructiveResDynShift):
            mod.forward = types.MethodType(_fast_resdyn_shift_forward, mod)
        elif isinstance(mod, ResDynCSAAttention):
            mod.forward = types.MethodType(_fast_resdyn_csa_attention_forward, mod)
    return model
