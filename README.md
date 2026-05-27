# multimodal_granite

Utilities for building Sentinel-3 OLCI/SLSTR training tiles for IBM Granite Geospatial Ocean fine-tuning.

## Contents

- `satellite/search_products.py` searches Copernicus Data Space for regional Sentinel-3 products.
- `satellite/pair_products.py` pairs OLCI products with temporally overlapping SST products.
- `satellite/download_products.py` downloads paired products marked `download=yes`.
- `satellite/extract_tiles.py` converts downloaded products into Granite-style `42x42` `.npz` tiles.
- `satellite/granite_data/catalogue.csv` is the current paired product catalogue.
- `fish/make_crcp_fish_tile_manifest.py` links CRCP reef fish survey events to nearest satellite tiles.
- `fish/train_granite_fish_head.py` trains a first-pass top-3-species abundance head on Granite tile inputs.

Large downloaded products and generated tiles are intentionally ignored by git.

## First Fish Head

After satellite tiles exist, build the fish/tile manifest:

```bash
python fish/make_crcp_fish_tile_manifest.py \
  --crcp-csv /path/to/CRCP_Reef_Fish_Surveys_Florida_0941_6202_3050.csv \
  --tiles-dir satellite/granite_data/tiles
```

Then train the first frozen-backbone fish head:

```bash
python fish/train_granite_fish_head.py \
  --manifest-csv fish/crcp_top3_fish_tile_manifest.csv
```

The first target set is the top three CRCP species by summed `NUM`: masked goby,
bluehead, and bicolor damselfish. Targets are modeled in `log1p(NUM)` space.

## Authentication

Set Copernicus credentials or a token before downloading:

```bash
export CDSE_USERNAME="your-email@example.com"
export CDSE_PASSWORD="your-password"
```

or:

```bash
export CDSE_ACCESS_TOKEN="your-token"
```
