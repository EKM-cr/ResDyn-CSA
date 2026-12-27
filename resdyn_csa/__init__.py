"""ResDyn-CSA: Window-Free Compressed Sparse Attention via Non-Destructive Residual Dynamic Shift."""

from .model import ResDynCSABlock, ResDynCSAConfig, ResDynCSALM
from .modules import (
    DecoupledSoftmaxCompressor,
    FullMQAAttention,
    LightningIndexer,
    NonDestructiveResDynShift,
    PartialRotaryEmbedding,
    RMSNorm,
    ResDynCSAAttention,
    SwiGLU,
)
from .triton_kernels import (
    TRITON_AVAILABLE,
    enable_triton_kernels,
    triton_csa_sparse_attn,
    triton_lightning_indexer_topk,
    triton_res_dyn_shift,
)

__all__ = [
    "RMSNorm",
    "PartialRotaryEmbedding",
    "SwiGLU",
    "NonDestructiveResDynShift",
    "DecoupledSoftmaxCompressor",
    "LightningIndexer",
    "ResDynCSAAttention",
    "FullMQAAttention",
    "ResDynCSAConfig",
    "ResDynCSABlock",
    "ResDynCSALM",
    "TRITON_AVAILABLE",
    "triton_res_dyn_shift",
    "triton_csa_sparse_attn",
    "triton_lightning_indexer_topk",
    "enable_triton_kernels",
]
