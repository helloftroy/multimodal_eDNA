# multimodal_granite

Utilities for building Sentinel-3 OLCI/SLSTR training tiles for IBM Granite Geospatial Ocean fine-tuning.

## Contents

- `satellite/search_products.py` searches Copernicus Data Space for regional Sentinel-3 products.
- `satellite/pair_products.py` pairs OLCI products with temporally overlapping SST products.
- `satellite/download_products.py` downloads paired products marked `download=yes`.
- `satellite/extract_tiles.py` converts downloaded products into Granite-style `42x42` `.npz` tiles.
- `satellite/granite_data/catalogue.csv` is the current paired product catalogue.

Large downloaded products and generated tiles are intentionally ignored by git.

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

