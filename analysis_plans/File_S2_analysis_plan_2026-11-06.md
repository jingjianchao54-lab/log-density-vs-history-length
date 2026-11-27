# Analysis plan v11: what drives the advantage of text at short histories (RQ3 follow-up)

Written 6 November 2026, before any v11 run was started. Archived with the run package
(`24_v11_rq3_runs`) and in the repository. The hyper-parameters, candidate sets, metrics, and bootstrap
procedure are those of the main study; nothing below was chosen after seeing v11 results.

## Background
In the main study (seed 2026), the difference SBERT-Text-Tower minus LightGCN in fixed-candidate NDCG@10 at 10%
retention falls from +0.0851 / +0.1450 (All Beauty / Handmade Products, global truncation) to -0.0772 / -0.0082 when
only one fold of test users is truncated and the rest of the log (89-95%) is kept. Two confounds remain: the kept log
holds interactions written after the test users' held-out reviews (leave-last-out split), and it covers the other
users' full histories rather than a window of their most recent reviews. The result also rests on one seed.

## Designs (both categories)
- **D1, seeds.** Global truncation and fold-wise target-only truncation (4 folds by sorted user id) for seeds 2027-2030,
  ratios 100/30/10; seed 2026 is taken from the main study.
- **D2, random density series.** Fold-wise target-only truncation in which every user outside the evaluated fold keeps
  a uniformly random subset of max(1, ceil(q * n_u)) of their training interactions, q in {0.1, 0.3, 0.5, 0.7, 1.0};
  plus global truncation; seed 2026, ratios 100/10. At q = 0.1 every user keeps exactly as many interactions as under
  global truncation at 10%, but chosen at random rather than by recency.
- **D3, time cut.** Test users are ordered by the date of their held-out review and split into 4 contiguous folds;
  every user outside the fold keeps only interactions dated before the earliest held-out review of the fold. Fold
  users keep their recency-truncated histories (the number of their retained interactions dated on or after the cut
  is logged). Seed 2026, ratios 100/10.

## Outcome
The per-user difference d = SBERT-Text-Tower minus LightGCN in NDCG@10 at 10% retention, under fixed-candidate
ranking (primary) and complete-pool ranking (secondary); GF-CF as a second comparator (secondary). Folds are pooled
(each test user appears once). Intervals: 95% percentile bootstrap over users, 2,000 resamples, generator seeded 2026.
Log density is reported as the share of training interactions kept at 10% (from v11_world_diagnostics.json) and as
kept interactions per pool item.

## Hypotheses and decision rules
- **H1 (replication over seeds).** For each seed, the change in mean d from global to fold-wise truncation is negative.
  Supported if it is negative in at least 4 of 5 seeds in each category and the pooled change over the 5 seeds
  (users within seeds, seed as stratum) has an interval below zero in each category.
- **H2 (density).** Mean d decreases as q increases. Supported if, in each category, mean d at q = 1.0 is lower than at
  q = 0.1 with the interval of the paired difference (same users, same candidates) below zero, and the Spearman
  correlation between the kept share and mean d over the five q values is negative.
- **H3 (temporal composition; two-sided, no prediction).** Mean d at q = 0.1 (random choice) is compared with mean d
  under global truncation (recency choice), paired by user. A difference whose interval excludes zero indicates that
  which interactions are kept matters beyond how many.
- **H4 (future interactions).** In D3, mean d is reported per time fold against the kept share. The shift towards the
  collaborative models is judged not to depend on future interactions if, in each category, the pooled d in D3 is
  below the global-truncation d with an interval of the paired difference below zero.

## Reporting
All four results are reported whatever their outcome. If H1 or H2 fails in a category, the RQ3 statement for that
category stays exploratory. If H4 fails, the paper states that the result may depend on future interactions. No
further design is added after the results are seen without being labelled as added.
