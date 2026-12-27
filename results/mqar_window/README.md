# Window width with ResDynShift on MQAR

Appendix B compares three local masks with the same separate-K/V architecture. Each JSON file corresponds to one initialization and one mask. The [earlier WCA study](../separate_kv/) in Figure 3 uses a different baseline, different prefix runs and fresh evaluation queries.

## Recompute from the recorded counts

Run from the repository root. Only the last command requires Matplotlib.

```bash
python scripts/mqar_window/summarize.py
python scripts/mqar_window/summarize.py --all-subsets
python scripts/mqar_window/summarize.py --plot paper/figures/mqar_window.pdf
```

The script checks agreement of the stored data and parameter hashes, local index hashes, denominators and counts at all 25 checkpoints. These files support reanalysis and plotting. They contain aggregate counts and training diagnostics. Model weights and training batches are outside this release.

| Initialization | W0 | W32 | W64 | W0 minus W32 | W0 minus W64 |
|---|---:|---:|---:|---:|---:|
| 42 | 76.87 | 64.26 | 72.73 | +12.61 | +4.13 |
| 123 | 64.73 | 68.75 | 60.49 | −4.02 | +4.24 |
| 2026 | 80.99 | 60.21 | 60.05 | +20.78 | +20.95 |
| Mean ± sample SD | 74.20 ± 8.45 | 64.41 ± 4.27 | 64.42 ± 7.20 | +9.79 ± 12.64 | +9.77 ± 9.68 |

The table reports accuracy (%) averaged over training for lags above 264. We divide each checkpoint's correct count by 4,929, integrate by the trapezoidal rule every 250 updates from 0 through 6,000 and divide by 6,000. Differences are paired percentage points computed before rounding. Figure 4 displays the first half of training to show the transition.

## What varies

- At zero-based position t, W0 reads positions 4 floor(t/4) through t. W32 and W64 read from max(0, t − width + 1) through t. The training runner explicitly set the mask on every layer and checked the resulting indices against these bounds.
- Each layer applies a single eight-group ResDynShift before Q, K, V and Indexer projections. The compressed key and value have separate projections and compression gates. The main compressor uses four-token blocks with stride four. Indexer blocks overlap, and routing selects up to 24 completed blocks. Local and compressed slots share the attention normalization.
- All models have 730,320 parameters, four layers, width 128, four query heads of dimension 32, four Indexer heads of dimension 16 and tied token input/output weights with default embedding initialization. The shift starts with static coefficients (0.85, 0.15, 0.045, 0.015).
- We use BF16 autocast, AdamW with betas (0.9, 0.999), weight decay 0.01, gradient clipping at norm 1 and an Indexer loss weight of 0.5. The learning rate rises linearly to 0.002 at update 200 and follows a cosine to 0.0001 at update 6,000.

## Pairing and evaluation

The three widths share the same initial parameters within each seed. All nine runs share a single training stream of 6,000 batches and a fixed evaluation set of 30 batches. Batches contain eight 1,024-token examples with 24 distinct two-symbol keys each. The training generator uses seed 42. Evaluation uses batches 33–62 from a separate stream seeded with 900042. Thus the variation across seeds measures initialization sensitivity conditional on these data.

Each record stores SHA-256 digests for the training and evaluation tensors (`train`, `test`), the ordered initial parameter names and bytes (`initial`) and the first layer's local indices (`local_indices`). The `counts` field gives denominators for the `snap[step].correct` entries.

Lag is the second query symbol's position minus the source value's position. The maximum span of a purely local path through four W64 layers with a three-position shift is 4 × (63 + 3) = 264. All source values lie beyond one layer's local reach. The fixed evaluation set has 831 queries at lags 121–264, 1,844 at 265–508 and 3,085 at 509–952. The last two groups form `far`.

The first 12 source keys start at offsets 32i and the other 12 at 387 + 32i for i = 0,…,11. Each value follows its two key symbols. The queries occur in random order with second symbols at 862 + 4j for j = 0,…,23. Thus aligned and boundary-crossing keys occupy different distance ranges. A `duplicate` shares its second symbol with another key in the example. Its full bigram is still unique.
