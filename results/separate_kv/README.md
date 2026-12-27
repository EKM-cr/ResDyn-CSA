# Supplementary experiments with separate K and V

These JSON files contain the records used for the supplementary tables and figure. Historical field names such as `orig_csa_untied` refer to the separate-K/V windowed compressed attention (WCA) baseline. The Flash-aligned shared-KV copying experiment lives in [w128](../w128/). W32 and W64 denote local window widths. The separate-K/V ResDyn-CSA variant uses the current block prefix. All these supplementary runs use compression stride four and active selection. The original keys, checkpoint metrics and seeds are preserved. Unrelated entries from the source files are omitted.

Run `python scripts/shared_kv/summarize_budgets.py` from the repository root. The script computes differences within seed before averaging. The stored percentages and perplexities are rounded to two decimal places. Unlike the primary W128 runs, these earlier records contain no hashes of common weights or training batches.

## Project Gutenberg

| Seed | WCA (W64) source | ResDyn-CSA source |
|---|---|---|
| 42 | `results_csa_cake1_seed42_w4.json` | `results_k_sweep_superres_seed42_s4.json` |
| 1337 | `results_resdyn_golden_gutenberg_s1337_g2_orig_s1337.json` | `results_resdyn_golden_gutenberg_s1337_g1_m4_s1337.json` |
| 2026 | `results_p2_gutenberg_s2026_orig_m4_w64_overlap.json` | `results_p2_gutenberg_s2026_resdyn_m4.json` |

WCA compresses overlapping blocks of tokens. The remaining models use non-overlapping compression blocks on the main path. The Indexer uses overlapping blocks in all cases. The following files provide the additional controls.

| Main compression blocks | Shift | Local access | Seed | Source |
|---|---|---|---:|---|
| Disjoint | Off | Prefix | 42 | [No shift, prefix](results_audit_gutenberg_s42_nowin_m4_nooverlap.json) |
| Disjoint | Off | W64 | 42 | [No shift, W64](results_p0_gutenberg_s42_orig_m4_w64_nooverlap.json) |
| Disjoint | On | W64 | 42 | [Initial observation](results_p0_gutenberg_s42_orig_m4_w64_nooverlap_resdyn.json) |
| Disjoint | On | W64 | 1337 | [Follow-up](results_p0_gutenberg_s1337_orig_m4_w64_nooverlap_resdyn.json) |
| Disjoint | On | W64 | 2026 | [Follow-up](results_p0_gutenberg_s2026_orig_m4_w64_nooverlap_resdyn.json) |

The disjoint prefix + shift cell comes from the ResDyn-CSA column of the first table. In the seed-42 exploration, all four combinations of shift and access are available. The follow-up extends only the shifted W64 condition. The two disjoint no-shift cells each have one seed. For the three-seed summaries we use one observation per model and seed, including the initial seed 42 exactly once.

These runs sampled subsequences from a 100M-token training stream of Common Pile Project Gutenberg books with GPT-2 tokenization. At each evaluation the runner selected 64 evenly spaced starts from the two-million-token validation split and exponentiated average next-token cross-entropy over 131,072 targets. The 6,100 and 6,104 checkpoints are distinct. Each model trained for 6,104 updates of 4 × 2,048 tokens with AdamW, 300 warm-up updates and cosine decay from 0.0006 to 0.00006. Selection retained up to 32 compressed blocks.

### Follow-up run details

The shifted W64 runs use a four-tap shift with eight groups, hidden dimension 16 and initial static coefficients (1, 0, 0, 0). Each of the six layers has width 384, six query heads, a 1,024-unit SwiGLU and an Indexer with four 32-dimensional heads. The shift acts before all attention and routing projections. Training uses BF16 autocast, tied embeddings, AdamW with betas (0.9, 0.95), decay 0.1 for tensors of rank two or higher, gradient norm clipping at 1 and an Indexer loss coefficient of 0.5. At each step a NumPy default generator seeded with the run seed samples four starts with replacement from the half-open range [0, 100000000 − 2048 − 1). Validation starts are multiples of floor((2000000 − 2048 − 1) / 64) from 0 through 63 times that stride.

SHA-256 of the little-endian uint16 token streams checked for the two follow-up runs:

| Split | SHA-256 |
|---|---|
| Training | `534fecb8967895bc41400fc9ceb7bfb140e8e4302a2bc27b5a50cad0088c7047` |
| Validation | `edb1997f7b64c6ba76065026243ea16df0cb564fcd2462157b2b3bb208a16114` |

## Multi-query associative recall

The W32 baseline here is the unshifted WCA model in Figure 3. The [separate window experiment](../mqar_window/) in Appendix B trains a shifted W32 model with non-overlapping compression blocks on the main path and a fixed evaluation set. Each comparison uses its own prefix runs.

The `s1024_orig_untied_m4_w32` group of `results_audit_mqar_orig_untied.json` and the `runs` group of `results_resdyn_mqar_m4_s1024_3seed.json` contain the three W32 and ResDyn-CSA runs, respectively. Both use seeds 42, 123 and 2026, sequences of length 1,024 and a top-24 block budget. The optimizer is AdamW with 200 warm-up updates and cosine decay from 0.002 to 0.0001 over a 6,000-update schedule.

Each example contains 24 distinct two-token keys, with 12 starting on a block boundary and 12 starting on the last position of a block. The query region starts at position 860. The target is the value associated with the queried key. Checkpoint accuracy uses 30 fresh batches of eight examples, or 5,760 targets. Figure 3 uses `acc_total`, including both aligned and boundary-crossing keys. Both models use PyTorch's default embedding initialization (`init_std: null`) with tied output weights. The ResDyn shift uses `lag_seed: 0.15`. The W32 baseline has no shift and uses overlapping compression blocks on the main path. This comparison changes three design choices at once.

The archived records support recomputation of the paper's summaries and plots. The original text corpus, training checkpoints and historical training environments are separate from this archive.
