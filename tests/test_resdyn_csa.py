"""Unit tests for ResDyn-CSA modules, language model, strict causality, and Triton kernels."""

import copy
import unittest

import torch

from resdyn_csa import (
    NonDestructiveResDynShift,
    ResDynCSAAttention,
    ResDynCSAConfig,
    ResDynCSALM,
    TRITON_AVAILABLE,
    enable_triton_kernels,
)


class TestResDynCSA(unittest.TestCase):
    def test_shift_identity_init(self):
        mod = NonDestructiveResDynShift(d_model=64, n_groups=8, hid=16, lag_seed=0.0, kernel_size=4)
        self.assertTrue(torch.allclose(mod.c[0], torch.ones(64)))
        self.assertTrue(torch.allclose(mod.c[1:], torch.zeros(3, 64)))
        x = torch.randn(16, 2, 64)
        y = mod(x)
        self.assertEqual(y.shape, x.shape)
        self.assertLess((y - x).abs().mean().item(), 0.05)

    def test_lm_forward_backward_all_variants(self):
        for attn_type in ("resdyn_csa", "windowed_csa", "w64_resdyn_csa", "nowin_csa", "full_attn"):
            cfg = ResDynCSAConfig(
                vocab_size=128, hidden_size=64, num_layers=2, num_heads=4, head_dim=16,
                pos_dim=8, mlp_hidden_dim=128, attn_type=attn_type, compress_ratio=4,
                index_n_heads=2, index_head_dim=8, index_topk=4, max_seq_len=64,
            )
            model = ResDynCSALM(cfg)
            x = torch.randint(0, 128, (2, 32))
            logits, idx_loss = model(x)
            self.assertEqual(logits.shape, (2, 32, 128))
            (logits.square().mean() + 0.5 * idx_loss).backward()
            self.assertIsNotNone(model.embed.weight.grad)

    def test_strict_causality_eager(self):
        torch.manual_seed(0)
        cfg = ResDynCSAConfig(
            vocab_size=128, hidden_size=64, num_layers=2, num_heads=4, head_dim=16,
            pos_dim=8, mlp_hidden_dim=128, compress_ratio=4, index_n_heads=2,
            index_head_dim=8, index_topk=4, lag_seed=0.15, max_seq_len=64,
        )
        model = ResDynCSALM(cfg).eval()
        x1 = torch.randint(0, 128, (2, 32))
        x2 = x1.clone()
        x2[:, 16:] = torch.randint(0, 128, (2, 16))
        with torch.no_grad():
            o1, _ = model(x1)
            o2, _ = model(x2)
        self.assertEqual((o1[:, :16] - o2[:, :16]).abs().max().item(), 0.0)
        self.assertGreater((o1[:, 16:] - o2[:, 16:]).abs().max().item(), 0.01)

    @unittest.skipUnless(torch.cuda.is_available() and TRITON_AVAILABLE, "Requires CUDA + Triton")
    def test_triton_numerical_equivalence(self):
        torch.manual_seed(42)
        dev = torch.device("cuda")
        attn_ref = ResDynCSAAttention(
            hidden_size=128, num_heads=4, head_dim=32, pos_dim=16,
            compress_ratio=4, window_size=None, index_n_heads=4, index_head_dim=16,
            index_topk=8, use_res_dyn_shift=True, lag_seed=0.15, max_seq_len=128,
        ).to(dev)
        attn_tri = copy.deepcopy(attn_ref)
        enable_triton_kernels(attn_tri)

        x1 = torch.randn(64, 2, 128, device=dev, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        o1, il1 = attn_ref(x1)
        o2, il2 = attn_tri(x2)
        g = torch.randn_like(o1)
        (o1 * g).sum().add(0.5 * il1).backward()
        (o2 * g).sum().add(0.5 * il2).backward()
        self.assertLess((o1 - o2).abs().max().item(), 1e-5)
        self.assertLess((x1.grad - x2.grad).abs().max().item(), 1e-5)
        self.assertLess(abs(il1.item() - il2.item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
