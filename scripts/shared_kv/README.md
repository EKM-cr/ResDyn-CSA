# Archived W64 control

This archived W64 copying experiment uses shared KV. The supplementary Gutenberg W64 experiment uses separate K/V. See the [current reproduction guide](../../README.md) for the Flash-aligned W128 copying comparison.

The four small models share K and V, use partial RoPE on the shared representation and rotate each attention output back by the query position before the output projection. The core compressor uses disjoint blocks of four. The routing Indexer overlaps adjacent blocks. This control does not reproduce a full DeepSeek-V4 model.

## Check the table without a GPU

From the repository root, run `python scripts/shared_kv/summarize.py`. Add `--json` for per-seed values. The script checks the [20 source files](../../results/shared_kv/), including pairing, settings and paired-probe denominators. It reports arithmetic means and sample standard deviations. Differences are computed within each seed before averaging, using the stored per-run percentages rounded to two decimal places.

## Run the experiment

The reference runs used Python 3.10.15, CUDA-enabled PyTorch 2.14.0.dev20260726+cu132, triton-windows 3.5.1.post24 and one RTX 5090. The scripts use BF16, Triton, fused AdamW and CUDA Graphs. Run the checks before training on another environment. CUDA reductions and library versions can change the optimization trajectory.

```bash
python scripts/shared_kv/verify_copy_paired.py
python scripts/shared_kv/run_copy_paired.py --seeds 42 1337 2026 3407 12345 --configs A B C D
python scripts/shared_kv/summarize.py copy_paired
```

The default output is a new run directory named `copy_paired` under the working directory. The trainer refuses to overwrite an existing run. To resume a partial sweep, select missing pairs explicitly with `--seeds` and `--configs`. Use `--output` for a separate directory. The options `--no-graph` and `--exclude-pad-kl` are diagnostic variants and are excluded from the default summary.

## Reading the files

- A and B use a window of 64 positions. C and D use only the current block prefix as raw local KV. B and D enable the input shift.
- We initialize the same model with the shift for all cells and remove the shift module from A and C. An independent training stream uses the seed plus 1,000,000. Within each seed, the hashes of the common initial parameters and of all training batches must agree.
- The model has four layers, width 128, four heads of width 32 and an MLP width of 384. The Indexer selects up to 32 compressed entries. We train for 4,000 steps with batch size 32 and padded length 176. The loss is target-only cross-entropy plus 0.5 times the Indexer KL. For the reported runs the KL includes padded query rows with nonzero compressed mass.
- The fixed probe uses 256 examples (seed 9999). The gradient split uses copy loss on its first 128 examples. The final evaluation uses 800 other sequences (seed 12345). The reported far bucket is lag greater than 64. With a 64-position window the direct single-layer span ends at lag 63, or 66 with a four-tap input shift.
- Each matched-lag probe uses the same 768 strings at lags 56, 60, 64 and 68 (seed 20260). There are 38,016 prediction targets per lag and no more than 32 eligible compressed blocks per prediction.
