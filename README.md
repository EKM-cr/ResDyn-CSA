# ResDyn-CSA

**ResDyn-CSA: Improving Recall and Language Modeling at Fixed Training Budgets**

Zhichen Liu · December 2026

[Preprint](paper/resdyn_csa_preprint.pdf) · [LaTeX source](paper/main.tex) · [Raw counts](results/w128/) · [Training code](scripts/shared_kv/run_w128.py) · [ResDyn Atlas · 研究手记（中文）](ResDyn-Atlas/README.md)

At a fixed compression ratio, can local context help compressed memory retain the information needed for exact retrieval and next-token prediction? ResDyn-CSA uses a bigram-conditioned gate to mix up to three preceding tokens into each input before compression. It compresses non-overlapping groups of four shifted inputs, so information can cross a block boundary even when the blocks do not overlap. Each query also reads its current block prefix directly. The primary copying experiment uses a reduced-width implementation of the DeepSeek-V4 Flash CSA prefill computation with its 128-token window and overlapping compression.

## Retrieval with shared KV (W128)

The models see identical training batches and start with identical common parameters within each of five seed pairs. Exact match requires every symbol of a string to be predicted correctly. Each evaluation uses 4,096 held-out strings of length 16–64, with lags 17–168. The same 671 strings fall outside the direct window in every run.

| Budget | Test set | CSA (%) | ResDyn-CSA (%) | Paired gain (pp) |
|---|---|---:|---:|---:|
| 4,000 updates | All strings | 65.64 ± 26.32 | 98.78 ± 0.72 | +33.14 ± 26.70 |
| 4,000 updates | Lag ≥ 128 | 32.01 ± 33.02 | 98.30 ± 1.27 | +66.29 ± 32.57 |
| 8,000 updates | All strings | 78.45 ± 17.37 | 99.16 ± 0.50 | +20.71 ± 17.55 |
| 8,000 updates | Lag ≥ 128 | 46.50 ± 37.45 | 98.63 ± 0.92 | +52.13 ± 37.40 |

Entries give means and sample standard deviations across seeds. The median paired gain at 4,000 updates is 17.99 percentage points. The baseline varies substantially across seeds. The 8,000-update experiment was added after inspecting initial runs. It replays the original schedule and continues at the learning-rate floor. Both budgets use the same evaluation data.

## Associative recall and language modeling with separate K/V

We use **WCA** (windowed compressed attention) as shorthand for our supplementary baselines with separate K and V projections, overlapping compression blocks on the main path and active block selection. W32 and W64 give its window width. The supplementary ResDyn-CSA variant also uses separate K and V projections and active selection. Only the copying comparison above uses the reduced-width Flash CSA baseline.

| Task and baseline window | Updates | WCA | ResDyn-CSA (separate K/V) |
|---|---:|---:|---:|
| Associative recall (W32), accuracy ↑ | 2,000 | 2.52 ± 0.71% | 97.98 ± 0.84% |
| Associative recall (W32), accuracy ↑ | 6,000 | 91.54 ± 9.35% | 98.84 ± 0.15% |
| Gutenberg (W64), validation PPL ↓ | 1,220 | 134.23 ± 1.82 | 131.95 ± 1.41 |
| Gutenberg (W64), validation PPL ↓ | 6,104 | 65.21 ± 0.30 | 64.56 ± 0.47 |

Each entry gives a mean and sample standard deviation across three seeds. In these settings ResDyn-CSA learns MQAR earlier and has lower mean validation PPL than WCA at all six recorded checkpoints. The MQAR models use the default PyTorch initialization of the tied embedding. The two designs differ in input mixing, block overlap and local access.

### What happens when we retain the window?

The Gutenberg follow-up keeps the shift and non-overlapping main compression blocks and extends local access from the current block prefix (up to four tokens) to a 64-token window. We observed 62.64 PPL on seed 42 first, then ran the same configuration for seeds 1337 and 2026. All columns below use separate K/V and 6,104 updates (50,003,968 training tokens).

| Seed | WCA (overlap, W64) | ResDyn-CSA (disjoint, prefix) | Shift + W64 (disjoint) |
|---|---:|---:|---:|
| 42 | 65.15 | 64.73 | 62.64 |
| 1337 | 65.54 | 64.02 | 61.81 |
| 2026 | 64.95 | 64.92 | 61.40 |
| Mean ± SD | 65.21 ± 0.30 | 64.56 ± 0.47 | 61.95 ± 0.63 |

Shift + W64 has the lowest PPL of these three models at each of six checkpoints for all three seeds. At the last checkpoint the within-seed reduction relative to prefix access is 2.61 ± 0.79 PPL (mean ± sample SD). This result concerns next-token prediction with separate K/V.

For **seed 42 only**, the following four runs all use non-overlapping compression blocks on the main path and overlapping blocks in the Indexer. The shifted entries are the same two runs as above. The no-shift W64 result happens to equal the rounded three-seed WCA mean. WCA itself scores 65.15 on seed 42.

| Input | Block prefix | W64 |
|---|---:|---:|
| No shift | 69.00 | 65.21 |
| Residual shift | 64.73 | 62.64 |

The shift lowers PPL under both access patterns on this seed. The historical training scripts differ, and common initial weights and batches were not verified by hash for these supplementary runs.

The [supplementary records](results/separate_kv/) include the six evaluation checkpoints for every Gutenberg run shown here. [Figure 3](paper/figures/budget_curves.pdf) separates the W128 copying and W32 associative recall experiments. The summary commands below read saved results. The training commands cover the primary copy experiment.

### Does a window help MQAR when all models use ResDynShift?

In [nine paired runs](results/mqar_window/) we change only local access. Every model applies one trainable shift per layer before the Q, K, V and Indexer projections, with separate K/V compression gates. Only the Indexer uses overlapping blocks. W0 keeps the current block prefix (one to four tokens). The shifted W32 here differs from WCA (W32) above, which omits the shift and uses overlapping blocks on both paths.

| Access | Training average | Step 2,000 | Step 3,000 | Step 6,000 |
|---|---:|---:|---:|---:|
| W0 | 74.20 ± 8.45 | 67.58 ± 53.80 | 98.95 ± 0.45 | 99.28 ± 0.26 |
| W32 | 64.41 ± 4.27 | 39.41 ± 51.49 | 98.55 ± 0.65 | 98.42 ± 0.86 |
| W64 | 64.42 ± 7.20 | 34.98 ± 54.73 | 98.78 ± 0.29 | 98.67 ± 0.54 |

Entries give accuracy (%) on the same 4,929 queries at lags above 264, as mean ± sample SD over three initializations. The training average is the trapezoidal integral over steps 0–6,000 divided by 6,000. [Figure 4](paper/figures/mqar_window.pdf) shows the first 3,000 steps by seed.

W0 leads W64 in training average for all three seeds and W32 for two. Seed 123 favors W32 by 4.02 points. Both mean gaps fall below one point by step 6,000. We also see earlier recall on average for W0 at shorter lags. In these separate-K/V tests, prefix access favors earlier MQAR recall while W64 improves Gutenberg perplexity. The shared-KV copying study changes several design choices together.

## Primary baseline verification

The baseline follows [Flash inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py) and its [configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/config.json) at revision `60d8d70`. Both models share K and V, have a learned attention sink, use partial RoPE with inverse output rotation, and include a query bottleneck and grouped output projection. The experiments train small four-layer dense models from scratch with BF16 autocast. They use neither Flash weights nor its quantized kernels, full dimensions, MoE or full layer schedule.

With sequence length 256 and stride four, at most 64 completed blocks compete for 512 slots. All are retained. The training code computes the same set with a causal mask, without an Indexer or auxiliary loss. The direct upstream check runs the Indexer explicitly. The comparison measures the combined design at matched update counts. Wall-clock performance and active selection in this shared-KV configuration remain open questions.

### Which KV implementation is being evaluated?

| Experiment | Key and value paths | Position handling |
|---|---|---|
| W128 copying | One shared vector per slot | Rotate queries and shared KV, undo the query rotation on the output |
| MQAR and Gutenberg, including the window controls | Separate K and V projections and compression weights | Rotate queries and keys, leave values unrotated |
| Early shared-KV prototype, excluded from the reported comparisons | One shared vector per slot | Rotated KV with no inverse output rotation |

The early prototype used a different readout. Its poor language modeling scores do not measure the Flash-aligned baseline. Tying the token embedding to the output vocabulary projection is independent of KV sharing. The general library retains historical configuration names such as `windowed_csa` for compatibility.

## Reproduce the paper

Run commands from the repository root. The summary commands require only Python 3.10+.

```bash
python scripts/shared_kv/summarize_w128.py
python scripts/shared_kv/summarize_budgets.py
python scripts/mqar_window/summarize.py
python scripts/cross_block/summarize_cross_block.py
```

The summary verifies pairing and denominators and reports each seed. In [the result files](results/w128/), `inside` and `outside` are lag < 128 and lag ≥ 128. The four integers give correct tokens, total tokens, entirely correct strings, total strings. The 512-example training probes use seed 9999. The independent test set with seed 12345 supplies the two copy tables. The `_8k.json` files also record the step-4,000 replay under `midpoint`.

Install a CUDA-enabled PyTorch build, Triton (`triton-windows` on Windows) and the project. Reference environment: Python 3.10.15, PyTorch 2.14.0.dev20260726+cu132, triton-windows 3.5.1.post24, RTX 5090. Training uses CUDA Graphs and fused AdamW. Minor numerical differences across environments may change individual trajectories.

```bash
pip install -e .
python scripts/shared_kv/verify_w128.py --cuda
python scripts/shared_kv/run_w128.py --output w128
python scripts/shared_kv/run_w128.py --extend --output w128
python scripts/shared_kv/summarize_w128.py w128
```

Use `--seeds` and `--models csa resdyn` to run selected pairs. Existing outputs are protected from overwriting. For a primary-only run, use `summarize_w128.py w128 --primary-only`. The CPU checks in `verify_w128.py` cover data generation, causal masking, initial pairing, outputs and gradients. The CUDA option also compares captured and eager updates.

For an optional cross-check, supply a local copy of the [pinned upstream source](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py). The script verifies its SHA-256 before loading selected definitions, replaces quantization and distributed kernels with float32 operations and compares prefill outputs at reduced dimensions.

```bash
python scripts/shared_kv/check_upstream.py /path/to/inference/model.py
```

## Build the PDF

All four vector figures are included. To regenerate them, install Matplotlib and run the following commands before compiling. The references are inline.

```bash
python scripts/shared_kv/plot_w128.py
python scripts/shared_kv/summarize_budgets.py --plot paper/figures/budget_curves.pdf
python scripts/mqar_window/summarize.py --plot paper/figures/mqar_window.pdf
```

```bash
cd paper
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
```

## Other code in this repository

The [cross-block slot-probe and KV-transplant scripts](scripts/cross_block/README.md) and [saved CSVs](results/cross_block/) accompany Appendix A. The general [library](resdyn_csa/) and [Triton kernels](resdyn_csa/triton_kernels.py) support earlier experiments with separate key and value projections. The [older four-cell control](scripts/shared_kv/README.md) uses a shorter window, a different lag distribution and a trained Indexer. The archived four-cell control is separate from the supplementary W64 language modeling experiment.

## Citation

```bibtex
@misc{liu2026resdyncsa,
  title  = {{ResDyn-CSA}: Improving Recall and Language Modeling at Fixed Training Budgets},
  author = {Liu, Zhichen},
  year   = {2026},
  note   = {Preprint}
}
```
