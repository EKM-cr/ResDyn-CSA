"""ResDyn-CSA Transformer Language Model."""

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn

from .modules import FullMQAAttention, NonDestructiveResDynShift, RMSNorm, ResDynCSAAttention, SwiGLU


@dataclass
class ResDynCSAConfig:
    vocab_size: int = 50257
    hidden_size: int = 384
    num_layers: int = 6
    num_heads: int = 6
    head_dim: int = 64
    pos_dim: int = 32
    mlp_hidden_dim: int = 1024
    # The legacy 'windowed_csa' identifier selects the separate-K/V WCA control.
    attn_type: Literal["resdyn_csa", "windowed_csa", "nowin_csa", "w64_resdyn_csa", "full_attn"] = "resdyn_csa"
    compress_ratio: int = 4
    window_size: Optional[int] = None
    overlap: Optional[bool] = None
    indexer_overlap: Optional[bool] = None  # Defaults to (compress_ratio == 4) for the separate-K/V models.
    index_n_heads: int = 4
    index_head_dim: int = 32
    index_topk: int = 32
    shift_k: int = 4
    shift_groups: int = 8
    shift_hid: int = 16
    lag_seed: float = 0.0
    max_seq_len: int = 2048
    rope_base: float = 10000.0
    init_std: Optional[float] = 0.02


class ResDynCSABlock(nn.Module):
    """Pre-norm Transformer block with ResDyn-CSA (or baseline attention) and SwiGLU MLP."""

    def __init__(self, cfg: ResDynCSAConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_size)

        if cfg.attn_type == "full_attn":
            self.attn: nn.Module = FullMQAAttention(
                hidden_size=cfg.hidden_size,
                num_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                pos_dim=cfg.pos_dim,
                max_seq_len=cfg.max_seq_len,
                rope_base=cfg.rope_base,
            )
        else:
            if cfg.attn_type == "resdyn_csa":
                win = None
                ov = False if cfg.overlap is None else cfg.overlap
                use_shift = True
            elif cfg.attn_type == "windowed_csa":
                win = 64 if cfg.window_size is None else cfg.window_size
                ov = (cfg.compress_ratio == 4) if cfg.overlap is None else cfg.overlap
                use_shift = False
            elif cfg.attn_type == "w64_resdyn_csa":
                win = 64 if cfg.window_size is None else cfg.window_size
                ov = False if cfg.overlap is None else cfg.overlap
                use_shift = True
            elif cfg.attn_type == "nowin_csa":
                win = None
                ov = (cfg.compress_ratio == 4) if cfg.overlap is None else cfg.overlap
                use_shift = False
            else:
                raise ValueError(f"Unknown attn_type={cfg.attn_type}")

            self.attn = ResDynCSAAttention(
                hidden_size=cfg.hidden_size,
                num_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                pos_dim=cfg.pos_dim,
                compress_ratio=cfg.compress_ratio,
                window_size=win,
                index_n_heads=cfg.index_n_heads,
                index_head_dim=cfg.index_head_dim,
                index_topk=cfg.index_topk,
                use_res_dyn_shift=use_shift,
                shift_k=cfg.shift_k,
                shift_groups=cfg.shift_groups,
                shift_hid=cfg.shift_hid,
                lag_seed=cfg.lag_seed,
                overlap=ov,
                indexer_overlap=cfg.indexer_overlap,
                max_seq_len=cfg.max_seq_len,
                rope_base=cfg.rope_base,
            )

        self.norm2 = RMSNorm(cfg.hidden_size)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.mlp_hidden_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, idx_loss = self.attn(self.norm1(x))
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, idx_loss


class ResDynCSALM(nn.Module):
    """Autoregressive Language Model built from ResDyn-CSA blocks."""

    def __init__(self, cfg: ResDynCSAConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([ResDynCSABlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        if cfg.init_std is not None:
            self._init_weights(cfg.init_std)

    def _init_weights(self, std: float) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
        # Preserve NonDestructiveResDynShift special initialization
        for mod in self.modules():
            if isinstance(mod, NonDestructiveResDynShift):
                mod.reset_special_inits()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def build_optimizer_param_groups(self, weight_decay: float = 0.1) -> List[Dict]:
        """Standard decoupled weight decay: apply wd to 2D+ weights, 0.0 to norms/biases/embeddings."""
        decay, no_decay = [], []
        seen = set()
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim < 2 or "embed" in name or "lm_head" in name or "norm" in name or name.endswith(".c"):
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # input_ids: [B, S]
        x = self.embed(input_ids).transpose(0, 1).contiguous()  # [S, B, D]
        total_idx_loss = x.new_zeros((), dtype=torch.float32)
        for layer in self.layers:
            x, idx_loss = layer(x)
            total_idx_loss = total_idx_loss + idx_loss
        x = self.final_norm(x).transpose(0, 1).contiguous()  # [B, S, D]
        logits = self.lm_head(x)
        return logits, total_idx_loss / len(self.layers)
