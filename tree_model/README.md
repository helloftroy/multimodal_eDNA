# Tree Model Baseline

This folder builds a flat table for CatBoost/XGBoost baselines.

Workflow:

```bash
python tree_model/make_tree_manifest.py
python tree_model/download_tree_products.py --limit 5
python tree_model/extract_tree_features.py --limit 20 --keep-products
```

The feature table uses one row per CRCP fish survey event. Satellite features
are 5x5-window mean OLCI reflectances at the nearest satellite pixel to the
fish sample lat/lon. SST is intentionally ignored for this baseline.

Targets are the top three CRCP species by summed `NUM`:

- `masked_goby`
- `bluehead`
- `bicolor_damselfish`

Large downloaded OLCI products are saved under `tree_model/products/` and are
ignored by git.
