# Addendum to the third analysis plan (v13b)

Written on 10 November 2026, after the v13 runs and before any of the runs below. The pipeline records the SHA-256 of this file on the server before the first run.

## What went wrong

Section A of `analysis_plan_v13.md` lists the convergence runs (step 4) before the selections (step 5). It defines each selection as the best setting "over everything evaluated". The selection script made its selections *before* the convergence runs, so the settings trained for 10, 20, 40, 160, and 320 epochs could not be selected. In the v13 results, some of these settings score higher on validation users than the settings that were selected. The largest differences are at 10% retention:
- MultVAE trained for 20 epochs on All Beauty: 0.1238 against 0.1009.
- MultVAE trained for 40 epochs on Handmade Products: 0.1510 against 0.0990.
- LightGCN trained for 320 epochs on All Beauty: 0.0956 against 0.0858.

## What is done

1. Selections are recomputed exactly as the plan defines them: for each baseline and each objective, the best validation score over all settings evaluated in Stage A, convergence runs included. Ties go to the setting evaluated first. No new setting is evaluated.
2. Every Stage B run whose baseline settings change as a result is run again under a new identifier (prefix `v13b_`), with nothing else changed:
   - All Beauty: the per-ratio runs at 10%, 30%, and 50%, the averaged-selection run, and the four fold-wise runs.
   - Handmade Products: the per-ratio runs at 10%, 30%, and 50%, and the four fold-wise runs.
   - The runs at 70% and 100% are unaffected.
3. H5 and H6 are evaluated on the corrected runs with the decision rules of the plan, unchanged.

## Reporting

The corrected runs are the primary result. The v13 results, the deviation, and this addendum are reported as well, whatever the direction of the change.
