# Physiochem Tree Baseline

This folder builds a CatBoost-ready table for SFER physiochemical measurements
matched to Sentinel-3 OLCI products.

The pipeline is intentionally separate from `tree_model/` so the fish baseline
can keep running without mixing outputs. It uses the same idea: download one
OLCI zip, extract 5x5 reflectance summaries around each sample location, append
to one CSV, then delete the product.

## Targets

The current targets are:

`temp`, `sal`, `o2_ctd`, `nh4`, `po4`, `no3_no2`, `no3`, `no2`, `si`, `chl`,
`pheo`

`o2_disc` is intentionally excluded because it is almost entirely missing.

## Typical Run

From the repo root:

```bash
python physiochem_model/make_physiochem_manifest.py \
  --physiochem-csv ../physiochem/SFER_physiochem_clean_wide.csv

python physiochem_model/run_physiochem_feature_pipeline.py
```

If the token expires or the job stops, resume with:

```bash
python physiochem_model/run_physiochem_feature_pipeline.py
```

Failed products are skipped on resume unless you ask to retry them:

```bash
python physiochem_model/run_physiochem_feature_pipeline.py --retry-failed
```

Train CatBoost regressors after the feature table exists:

```bash
python physiochem_model/make_combined_physiochem_training_table.py
python physiochem_model/train_catboost_physiochem.py
```

For a first 5x5 OLCI-only test run:

```bash
cd physiochem_model
./run_catboost_5x5_test.sh
```

This uses `data/physiochem_combined_surface_training_table.csv`, keeps rows with
`valid_fraction_5x5 >= 0.5`, uses only 5x5 OLCI reflectance/quality features,
uses a grouped random split by sample date, and keeps all rows from the same
date in the same train/validation/test partition. By default, exact-zero target
values are treated as missing for each target, and each target is z-scored using
the training split only. Reported metrics are inverse-transformed back to the
original target units.

The combined table builder reads the first-pass feature table plus the rescued
feature table, keeps the best satellite row per `sample_id`, and defaults to
Surface samples only.

The trainer defaults to the grouped random split now. To make the split explicit:

```bash
./run_catboost_5x5_test.sh \
  --split-mode grouped-random \
  --split-group-by sample_date \
  --val-fraction 0.15 \
  --test-fraction 0.15
```

Each run writes `split_info.json` into its run folder.

After training, the script prints a summary table and a top mean-absolute SHAP
feature table for each target. SHAP is computed on the validation split. Outputs
are also written to `shap_summary.csv` and `<target>_top_shap.csv` in the run
folder. For eDNA features, ASV hashes are labeled with the matching taxonomy
when available. Use `--top-shap-features 0` to skip SHAP reporting.

By default, the 5x5 satellite mode excludes `sample_year`,
`sample_dayofyear`, `lat`, and `lon`. Add those covariates explicitly:

```bash
./run_catboost_5x5_test.sh --include-time-features
./run_catboost_5x5_test.sh --include-location-features
./run_catboost_5x5_test.sh --include-time-features --include-location-features
```

To test those covariates without satellite features:

```bash
./run_catboost_5x5_test.sh --feature-mode covariates_only --include-time-features
./run_catboost_5x5_test.sh --feature-mode covariates_only --include-location-features
./run_catboost_5x5_test.sh --feature-mode covariates_only --include-time-features --include-location-features
```

Use `--split-mode year --val-year 2024 --test-year 2025` if you want the older
year-based split again.

By default, "best" means highest `valid_fraction_5x5`, then closest time. To
prioritize time matching instead, use:

```bash
python physiochem_model/make_combined_physiochem_training_table.py \
  --selection-strategy closest-valid
```

To compare spatial scales:

```bash
./run_catboost_1x1_test.sh
./run_catboost_3x3_test.sh
./run_catboost_5x5_test.sh
```

To repeat the 5x5 baseline with all depth classes instead of Surface only:

```bash
python physiochem_model/make_combined_physiochem_training_table.py \
  --depth-class all \
  --output-csv physiochem_model/data/physiochem_combined_all_depths_training_table.csv

cd physiochem_model
./run_catboost_5x5_all_depths_test.sh
```

To test the same all-depth setup while only considering products within three
days of the sample:

```bash
python physiochem_model/make_combined_physiochem_training_table.py \
  --selection-strategy closest-valid \
  --depth-class all \
  --max-product-gap-days 3 \
  --output-csv physiochem_model/data/physiochem_combined_all_depths_3day_training_table.csv

cd physiochem_model
./run_catboost_5x5_all_depths_3day_test.sh
```

For the Surface-only version of that three-day test:

```bash
python physiochem_model/make_combined_physiochem_training_table.py \
  --selection-strategy closest-valid \
  --depth-class Surface \
  --max-product-gap-days 3 \
  --output-csv physiochem_model/data/physiochem_combined_surface_3day_training_table.csv

cd physiochem_model
./run_catboost_5x5_3day_test.sh
```

## Satellite + eDNA Table

To test whether eDNA helps predict physiochemical targets, first join the
matched eDNA keyfield table to the satellite physiochem table:

```bash
python physiochem_model/make_satellite_edna_physiochem_table.py
```

By default this writes
`physiochem_model/data/physiochem_satellite_edna_surface_training_table.csv.gz`,
keeps surface physiochem rows with at least one matching eDNA assay, and
includes the top 1,000 16S and top 1,000 18S ASVs by prevalence among matched
rows. The builder reads both the original satellite feature table and the
rescued feature table, then keeps the best row per `sample_id` by highest 5x5
valid fraction and closest product time. It defaults to a maximum product/sample
gap of six days. Use `--depth-class all` to build an all-depth table.

Then run:

```bash
cd physiochem_model
./run_catboost_satellite_edna_5x5_test.sh
```

This runner uses the trainer's default grouped-random split by sample date.
For the all-depth eDNA table:

```bash
python physiochem_model/make_satellite_edna_physiochem_table.py \
  --depth-class all \
  --max-product-gap-days 6 \
  --output-csv physiochem_model/data/physiochem_satellite_edna_all_depths_training_table.csv.gz

cd physiochem_model
./run_catboost_satellite_edna_5x5_all_depths_test.sh
```
