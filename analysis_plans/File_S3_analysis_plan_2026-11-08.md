# Third analysis plan (v13): tuning of the collaborative baselines

Written on 8 November 2026, before any of the runs below. The pipeline records the SHA-256 of this file on the server before the first run.

## Why

The manuscript tunes the six trained or closed-form collaborative baselines on one objective (validation NDCG@10 under fixed-candidate ranking, averaged over the five retention ratios). Three choices were left untested: (a) the LightGCN embedding size (fixed at 64), (b) the number of training epochs of LightGCN, BPR-MF, and MultVAE (fixed at 80), and (c) tuning at each retention ratio separately, in particular at 10%. No convergence curves were recorded. This plan tests whether the conclusions of the paper depend on these choices. It adds no new method, metric, category, or protocol.

## Stage A: selection on validation users only (both categories)

Selection uses the same code path, validation users, seed (2026), and world (global truncation) as the paper's selection.

1. **Base grid.** The 120 settings evaluated on All Beauty in the paper (`scripts/v6_search_space.json`) and the configuration used in the paper for each baseline are re-evaluated at every ratio. On Handmade Products, GF-CF ranks larger than the number of pool items minus one are skipped, as in the paper.
2. **New grid.**
   - LightGCN: embedding size {32, 64, 128, 256} x epochs {80, 200, 400} x learning rate {0.001, 0.002, 0.005} x L2 weight {0.03, 0.1} (72 settings).
   - BPR-MF: around the paper's configuration, embedding size {d/2, d, 2d} x learning rate {lr/2, lr, 2lr} x epochs {80, 200, 400}; L2 weight unchanged.
   - MultVAE: latent size {d/2, d, 2d} x epochs {80, 200, 400}; other values as in the paper.
   - Sizes are capped at 512.
3. **Edge rule.** For each objective (the average over ratios, and each single ratio), if the best setting has the largest embedding/latent size or the largest epoch count that was tried, one step further out is evaluated (sizes x2 up to 512; epochs x2 up to 800). A step is accepted only if it gains at least 0.002 on that objective; extension stops otherwise.
4. **Convergence.** For LightGCN, BPR-MF, and MultVAE, the paper's configuration, the averaged-objective best, and the 10%-best are each trained for {10, 20, 40, 80, 160, 320} epochs, and validation NDCG@10 is recorded at every ratio.
5. **Selections.**
   - *Averaged*: best setting by the paper's averaged objective over everything evaluated.
   - *Per-ratio*: best setting at each ratio separately, by validation NDCG@10 at that ratio.

## Stage B: test evaluation (both categories)

- **B1, per-ratio tuning.** For each ratio r, one run under global truncation with every collaborative baseline set to its per-ratio best for r. The runs use the ratio list (100, r) (for r = 100: (100, 10)), and only column r is read. The text rankers and popularity are unchanged.
- **B2, averaged selection.** One run under global truncation at all five ratios with the averaged-best settings.
- **B3, RQ3 with tuned baselines.** Fold-wise target-only truncation (four folds, other users keep their full history, q = 1) at ratios (100, 10), with every baseline set to its 10%-best. The global counterpart is the B1 run for r = 10, which uses the same ratio list.

The analysis is the same as in the paper: paired differences over test users, 95% percentile bootstrap intervals (2,000 resamples, generator seeded 2026), and both ranking protocols.

## Hypotheses and decision rules

- **H5 (ends of the range).** With per-ratio tuning, SBERT-Text-Tower is significantly ahead of each of the six tuned collaborative models at 10% under fixed-candidate ranking in both categories. The collaborative model that is strongest at 100% is significantly ahead of SBERT-Text-Tower at 100% in both categories. *Supported* if every one of these intervals is on the stated side of zero; otherwise every failing cell is reported.
- **H6 (RQ3).** With LightGCN tuned for 10%, the paired change in SBERT-Text-Tower minus LightGCN at 10% (fixed-candidate), from global truncation (B1, r = 10) to fold-wise target-only truncation (B3, four folds pooled), is negative with an interval below zero in both categories. The same quantity for GF-CF is reported.
- **H7 (training length, descriptive).** For each of the three trained models and each configuration in A4, we report the gain in validation NDCG@10 from 80 to 320 epochs at every ratio. A model is described as converged at 80 epochs at a ratio if that gain is below 0.002.
- **Descriptive.** Switch locations (definitions A and B of the manuscript) against the per-ratio tuned models, compared with Table 6 of the manuscript.

## Reporting commitment

All results above will be reported in the manuscript or its Supplementary Materials, whatever their direction. If H5 or H6 is not supported, the claims of the manuscript that rest on them will be revised accordingly. Per-ratio tuning selects on validation users at each ratio and is therefore at least as favourable to the collaborative baselines as the paper's objective.
