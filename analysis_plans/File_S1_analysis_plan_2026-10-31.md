# Analysis Plan v7 — second-category replication (archived before any v7 run)

Written: 2026-10-31, before any candidate category was downloaded, probed, or run.
Purpose: answer the expected reviewer request for a second main dataset by repeating the full
matched-data benchmark of the manuscript on one more Amazon Reviews 2023 category, chosen by a
fixed rule. Nothing below may be changed after results are seen; any deviation is logged here
with its reason and date.

## 1. Category selection (fixed before probing)

Candidates, all read in full (no record cap): Handmade_Products, Appliances, Musical_Instruments.

Excluded in advance, with reasons:
- All_Beauty (main dataset), Clothing_Shoes_and_Jewelry (transfer study), Amazon_Fashion (adjacent to Clothing);
- Beauty_and_Personal_Care and Health_and_Personal_Care (adjacent to All Beauty);
- Gift_Cards, Magazine_Subscriptions, Subscription_Boxes (catalogues of a few hundred to a few thousand items);
- Digital_Music (130K ratings; expected to leave too few evaluation users);
- categories above ~5M ratings (run time of the full benchmark and of baseline tuning);
- Unknown.

Rule, applied by `scripts/probe_v7_categories.py` using the manuscript's exact reading, filtering,
temporal split and candidate-eligibility code, and only training-side counts:
1. A candidate is eligible if it has at least 1,400 evaluation users after exclusions (All Beauty: 1,421),
   at most 12,000 training-pool items, and at most 15,000 training users (run-time limits).
2. Among eligible candidates, the one whose number of training users is closest to All Beauty's 2,328 is
   selected (scale-matched replication: same sparsity regime, so a difference points to the domain).
3. The probe is first run on All_Beauty and must reproduce 2,328 training users, 3,275 pool items,
   426 validation users and 995 test users; otherwise nothing is selected.
4. If no candidate is eligible, stop and report; no further categories are tried without a new,
   dated entry in this file written before probing them.

## 2. Protocol (identical to the v6 All Beauty runs)

Positive reviews (4-5 stars, at least five words), iterative 3/2/3 core filter, leave-last-out split,
nested most-recent retention at 10/30/50/70/100%, matched-data protocol (world_mode = global_sparse),
fixed-candidate (1 + 99 negatives) and complete-pool ranking, 30%/70% validation/test split of
eligible users, main seed 2026, five-seed study 2026-2030 at 10/30/100%.

## 3. Tuning (validation users of the new category only)

- SAUIR-Hybrid weights and the SAUIR-SBERT-Fusion alpha: re-selected with the same 24-point grid and objective.
- Six collaborative baselines: all 120 settings evaluated on All Beauty, then the manuscript's edge rule
  (one step outward while the best is on an edge; accept only gains >= 0.002; stop after two steps without gain
  or at a natural bound). Objective: validation NDCG@10 (fixed-candidate) averaged over the five ratios.
- ItemCF, TF-IDF, the two text towers and SAUIR-Fusion have no tuned parameters. BLaIR is run as a reference
  point (pretrained on Amazon Reviews 2023).

## 4. Outcomes and tests

Primary: paired difference SBERT-Text-Tower minus LightGCN, fixed-candidate NDCG@10, with a 95% percentile
bootstrap interval over test users (2,000 resamples, seed 2026) at each ratio. Crossover = the pair of adjacent
ratios between which the interval changes from wholly above zero to containing zero or lying below it
(definition of analysis_plan_v5). Same for GF-CF, MultVAE, Turbo-CF, EASE^R and BLaIR-Text-Tower.

Secondary:
- within-model: semantic channel alone minus ItemCF channel alone (component ablation), same definition;
- SAUIR-Hybrid against every baseline at 10% and 100%, both protocols: Wilcoxon (NDCG@10) and exact McNemar
  (Hit@10), Holm over the 52 comparisons of this dataset (a separate family from All Beauty);
- seed direction counts (five seeds) and history-length groups, as for All Beauty.

## 5. Interpretation fixed in advance

- "Replicates" if the text-only ranker is significantly ahead of the strongest collaborative model at 10%
  and that model is significantly ahead at 100% under fixed-candidate ranking. The location of the switch is
  reported as found, whether or not it lies between 50% and 70%.
- "Does not replicate" otherwise. The manuscript then says so in the abstract and restricts the crossover
  claim to All Beauty. No metric, protocol, ratio set or category is changed after seeing the results.
- Results for the hybrid are reported in full, including where it trails a baseline.

## 6. Not part of v7 (stated in the manuscript)

Fusion-weight and heuristic sensitivity, text-degradation stress, the Clothing transfer, and the robustness
gate are not rerun on the new category. The gate's thresholds and evidence set were fixed for All Beauty;
re-scoring it on a new dataset after the fact would not be a pre-specified test.
