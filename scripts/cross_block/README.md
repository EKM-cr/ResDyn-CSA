# Appendix A: Cross-block slot probes and causal KV transplant

This directory accompanies Appendix A of the preprint ("Which slot carries a pair across a block boundary?").

## Check Table 4 and transplant numbers without a GPU

From the repository root, run:

```bash
python scripts/cross_block/summarize_cross_block.py
```

Add `--json` for per-seed values. The script checks the saved outputs in [results/cross_block/](../../results/cross_block/):

- `slots.csv`: Layer-1 ridge-probe accuracies after undoing positional rotation on the BF16 KV slot (2,048 training and 768 held-out sequences per offset).
- `trace_code.csv`: Layer-1 single-slot KV-transplant interventions on the 192 held-out first questions per offset and physical side.
- `counts/{pool,resdyn}_n4_{42,123,2026}.csv`: Model accuracies on the 290 by-name (`direct`) and 254 role-and-ID (`composed`) first questions per offset.

## Reproduce from scratch

Requires the same CUDA + PyTorch + Triton environment as the primary W128 experiment.

```bash
python scripts/cross_block/run_cross_block.py --output cross_block_run
python scripts/cross_block/summarize_cross_block.py cross_block_run
```

Both `pool` (No shift) and `resdyn` (ResDyn-CSA) use four layers, width 128, shared K=V, non-overlapping four-token compression blocks, and current-block prefix access, trained for 10,000 updates on matched batches of 24 length-256 sequences (seeds 42, 123, 2026).
