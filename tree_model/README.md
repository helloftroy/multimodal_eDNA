# Tree Model Baseline

This folder builds a flat table for CatBoost/XGBoost baselines using FWC FIM.

Workflow:

```bash
python tree_model/make_tree_manifest.py --fwc-csv /path/to/fwc_fim_2016_onward.csv
python tree_model/run_tree_feature_pipeline.py --limit-products 5 --overwrite
python tree_model/train_catboost_baseline.py --target-mode presence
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

The CatBoost trainer prints progress to the terminal and writes models,
metrics, and feature importances under `tree_model/runs/`.
