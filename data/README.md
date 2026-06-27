# Data directory

This folder contains lightweight sampled subsets of the original datasets for repository demonstration only.

## Included datasets
- GC10
- NEU
- Welding

## Excluded dataset
- PCB is intentionally omitted from this coursework package.

## Layout
Each dataset keeps the original split structure:
- `images/train`
- `images/val`
- `images/test`
- `labels/train`
- `labels/val`
- `labels/test`

## Important note
These are not the full datasets. Only a small number of image/XML pairs are copied so the project can be uploaded to GitHub.

To regenerate the demo subsets from the original local datasets, run:
```bash
python data/sample_data.py
```

If you want to train on the full datasets, replace the sample folders with the original data or update the YAML config paths accordingly.
