# Tree Model Baseline

This folder builds a flat table for CatBoost/XGBoost baselines using FWC FIM.

Workflow:

```bash
python tree_model/make_tree_manifest.py --fwc-csv /path/to/fwc_fim_2016_onward.csv
python tree_model/run_tree_feature_pipeline.py --limit-products 5 --overwrite
python tree_model/train_catboost_baseline.py --target-mode log_count
```

The feature table uses one row per FWC FIM reference event. Satellite features
are 5x5-window mean OLCI reflectances at the nearest satellite pixel to the
fish sample lat/lon. SST is intentionally ignored for this baseline.

Targets are the top three FWC FIM species by event count, with both abundance
and presence columns:

- `eucinostomus`
- `pinfish`
- `blue_crab`

Generated outputs are written under `tree_model/data/`:

- `tree_fwc_fim_olci_manifest.csv`
- `tree_training_table.csv`
- `tree_pipeline_completed_products.csv`
- `tree_pipeline_failed_products.csv`

Large downloaded OLCI products are saved temporarily under `tree_model/products/`
and deleted after each product by default.

The streaming runner is resumable. If a token expires or the process stops,
restart without `--overwrite`:

```bash
python tree_model/run_tree_feature_pipeline.py
```

Use `--retry-failed` to revisit products recorded in the failed-products log.

The CatBoost trainer prints progress plus a final summary table to the
terminal, and writes models, metrics, summary tables, and feature importances
under `tree_model/runs/`.

## Covariate Checks

To test fish models using only time and/or location, use the full manifest
instead of waiting for satellite extraction:

```bash
tree_model/run_catboost_fish_covariates_test.sh --include-time-features
tree_model/run_catboost_fish_covariates_test.sh --include-location-features
tree_model/run_catboost_fish_covariates_test.sh --include-time-features --include-location-features
```

These use `fish_year`/`fish_dayofyear` for time and `fish_lat`/`fish_lon` for
location. By default the target mode is `log_count`, which predicts the
existing `log1p(count)` abundance columns and prints R2/RMSE-style regression
metrics. Override with `TARGET_MODE=presence` for classification or
`TARGET_MODE=raw_count` for untransformed counts.

## Rescue Run

After the first feature table finishes, make a rescue manifest for events that
were not extracted or had low 5x5 valid fraction:

```bash
python tree_model/make_tree_rescue_manifest.py
```

By default, this marks rows for rescue when `valid_fraction_5x5 < 0.5` or the
fish event never appeared in `tree_training_table.csv`. It searches up to 14
days around the fish event and keeps up to four alternate OLCI products.

Run the rescue downloader/extractor separately:

```bash
tree_model/run_tree_rescue_feature_pipeline.sh
```

This writes separate rescue outputs:

- `tree_model/data/tree_fwc_fim_rescue_olci_manifest.csv`
- `tree_model/data/tree_rescue_training_table.csv`
- `tree_model/data/tree_rescue_completed_products.csv`
- `tree_model/data/tree_rescue_failed_products.csv`

The rescue runner skips later candidate products for an event once that event
has been rescued with `valid_fraction_5x5 >= 0.5`.

If the downloader fails with `CERTIFICATE_VERIFY_FAILED`, first try installing
certificates in the active Python environment:

```bash
python -m pip install certifi
```

If the environment still cannot find certificate authorities, use the CDSE-only
fallback:

```bash
export CDSE_SSL_NO_VERIFY=1
tree_model/run_tree_rescue_feature_pipeline.sh
```
