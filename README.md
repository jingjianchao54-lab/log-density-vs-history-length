# Log Density versus History Length under Matched-Data Truncation

Official code, configuration files, pre-specified analysis plans, and hyperparameter/category selection logs for the manuscript:

> **When Does Review Text Beat Collaborative Filtering? Log Density versus History Length under Matched-Data Truncation**  
> Jianzhao Jing\*, Muhammad Ehsan Rana, Baohong Liu, and Zhiquan Feng\*  
> Submitted to *Electronics* (MDPI). Correspondence: `TP079489@mail.apu.edu.my`, `fengzhiquan@sdxiehe.edu.cn`.

Full per-user output CSVs across both evaluation protocols (fixed-candidate and complete-pool), all seeds (2026–2030), both product categories (*All Beauty* and *Handmade Products*, plus *Clothing, Shoes and Jewelry* transfer), and the fusion/gate outputs named in the first analysis plan are archived on **Zenodo**: [10.5281/zenodo.24594434](https://doi.org/10.5281/zenodo.24594434).

## Repository Structure

| Directory | Contents |
|---|---|
| `src/` | Core experimental pipeline (`canonical_v2_pipeline.py`, `q2_common.py`, `q2_suite.py`). |
| `scripts/` | Experiment runner (`run_experiments.py`), category probe (`probe_v7_categories.py`), hyperparameter selectors (`select_*.py`), and config builders. |
| `patches/` | Incremental additive patches (`patch_v6_*` to `patch_v11c.py`) kept for provenance. |
| `configs/` | JSON configurations for all runs (`v5`–`v14`, matched-data and asymmetric variants). |
| `analysis_plans/` | Five pre-specified analysis plans (`File_S1`–`File_S5`) with verified SHA-256 checksums (`SHA256SUMS.txt`). |
| `logs/` | Category-selection logs (`probe_v7.*`) and hyperparameter selection grids/logs (`v6`, `v7`, `v13`, `v13b`, `v14`). |
| `data_stats/` | Cohort filtering flow and history diagnostics for *All Beauty*. |
| `analysis/` | Statistical aggregation and figure-generation scripts (`make_fig23.py`, `make_fig45.py`, `anaB.py`, etc.). |

## Prerequisites & Data

1. Install Python 3.12+ and dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Dataset (not redistributed):** Download the raw category JSONL files (`All_Beauty.jsonl`, `Handmade_Products.jsonl`, and `Clothing_Shoes_and_Jewelry.jsonl`) from the public [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) release (Hou et al., 2024) and place them under `data/raw/review_categories/`.
3. **Text Encoders:** Place or cache `sentence-transformers/all-MiniLM-L6-v2` and `blair-roberta-base` under `models/` (or enable Hugging Face caching).

## Reproducing Experiments

Validate the workspace and run any stage configuration via `scripts/run_experiments.py`:

```bash
python scripts/preflight.py --config configs/server_config_v6.json
python scripts/run_experiments.py --config configs/server_config_v6.json       # All Beauty (matched)
python scripts/run_experiments.py --config configs/server_config_v6_asym.json  # All Beauty (asymmetric)
python scripts/run_experiments.py --config configs/server_config_v7.json       # Handmade Products
```

Later stages (`v8`–`v14`) follow the same pattern using `configs/server_config_v*.json`. Each run writes `resolved_config.json`, `processed_metrics_manifest.json`, and `artifacts/*_per_user.csv`.

## Pre-Specified Analysis Plans (SHA-256 Verified)

Verify integrity of the five archived plans:

```bash
cd analysis_plans && sha256sum -c SHA256SUMS.txt
```

## Citation & Licence

- Code and scripts are released under the MIT License (`LICENSE`).
- See `CITATION.cff` for citation metadata.
