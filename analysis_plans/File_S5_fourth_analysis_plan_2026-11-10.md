# Analysis plan v14 (fourth plan): the density series in five seeds, and tuning within the fold-wise design

Written on 10 November 2026, after the results of the second plan (v11) and of the third plan with its addendum
(v13, v13b) were known, and before any run below. The pipeline records the SHA-256 of this file on the server before
its first step. Data, splits, candidate sets, metrics, and the bootstrap are those of the main study.

## Why
Two points of the manuscript rest on less evidence than the rest.
1. The random density series (design D2 of the second plan) was run in one seed (2026). The fold-wise contrast (H1) was
   replicated in five seeds, but the graded series behind the density statement was not.
2. Under the third plan, MultVAE tuned for 10% under global truncation does not follow the RQ3 pattern. Every
   baseline in that contrast was tuned on a sparse log and then used in the fold-wise design as well, so the manuscript
   cannot tell whether the exception comes from the model or from settings chosen on a sparse log.

## Designs (both categories)
- **D5, density series and time cut in four more seeds.** For each seed in 2027, 2028, 2029, 2030: global truncation;
  fold-wise target-only truncation with every user outside the evaluated fold keeping a uniformly random subset of
  max(1, ceil(q * n_u)) of their training interactions, q in {0.1, 0.3, 0.5, 0.7, 1.0}, four folds each; and the time
  cut of design D3 (four time-ordered folds). Ratios 100/10. Hyperparameters of the main study (as in the second plan).
  Each run is the corresponding seed-2026 run of the second plan with only the seed changed. Seed 2026 is taken from
  the second plan.
- **D6, tuning within the fold-wise design (seed 2026).** Selection on validation users in a fold-wise world: the
  validation users keep the 10% of their history that global truncation keeps, and every other user keeps the full
  training history. For each of the six tuned baselines, every distinct setting evaluated under the third plan (the
  rows of `logs/v13/<category>_grid.csv`, convergence runs included) is trained on this log with seed 2026 and scored
  by fixed-candidate NDCG@10 of the validation users at 10%. The selected setting is the one with the highest score;
  ties go to the setting listed first in the grid file. No new setting is added. The selected settings are then used
  in the four fold-wise target-only runs (q = 1.0, ratios 100/10, seed 2026).

## Outcome
d = SBERT-Text-Tower minus a collaborative model in NDCG@10 at 10% retention, per test user; fixed-candidate ranking
primary, complete-pool secondary. Folds are pooled (each test user appears once). Intervals: 95% percentile bootstrap
over users, 2,000 resamples, generator seeded 2026; for pooled seeds, users are resampled within seeds (seed as
stratum). Log density: share of the training interactions kept and kept interactions per pool item, from
`v11_world_diagnostics.json`.

## Hypotheses and decision rules
- **H8 (density over seeds; LightGCN).** In each category: the paired change in mean d from q = 0.1 to q = 1.0 is
  negative in at least 4 of the 5 seeds (2026-2030); the pooled change over the five seeds has an interval below zero;
  and the Spearman correlation between the kept share and mean d over the five q values, computed on the means pooled
  over seeds, is negative. H8 is supported in a category if all three hold.
- **H9 (time cut over seeds; LightGCN).** In each category, the pooled d under the time cut (five seeds) is below the
  pooled d under global truncation, with an interval of the paired difference below zero. Reported per seed as well.
- **H10 (tuning within the fold-wise design).** The change from global truncation (baselines at their 10% settings
  under the third plan and its addendum, runs `v13b_*_pr10`) to fold-wise target-only truncation (baselines at their
  D6 settings) in mean d. Primary: LightGCN; supported if the change has an interval below zero in both categories.
  Secondary: GF-CF and MultVAE; the other three baselines are reported as well.
  For MultVAE the decision is fixed in advance: if the change has an interval below zero in a category, we state that
  the exception reported under the third plan came from settings selected on a sparse log in that category; if not,
  we state that the exception remains with settings selected in the fold-wise design.
- Descriptive, no decision rule: d at each q per seed; the q interval in which mean d changes sign, with the kept
  interactions per pool item at its ends, per seed; d at q = 0.1 against global truncation per seed (H3 of the second
  plan); the D6 settings against the third-plan settings.

## Reporting
All results are reported whatever their direction, with this plan as a separate file and its digest. If H8 fails in a
category, the manuscript states that the density statement for that category does not replicate over seeds and
removes it from the abstract and conclusions for that category. If H9 fails in a category, the manuscript states
that the result may depend on future interactions in that category. No design is added after the results are seen
without being labelled as added. Any deviation of the scripts from this plan is reported with its effect.
