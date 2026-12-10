# Beyond mAP: Negative-Aware Evaluation of Data-Centric Pipelines for Wood Knot Detection

This repository contains code, dataset manifests, tables, and figures for the
wood-knot detection study. The main experiments hold YOLOv8s fixed and vary
preprocessing and augmentation on VNWoodKnot and VSB. A separate Faster R-CNN
experiment tests the threshold-selection findings on VNWoodKnot. Thresholds
are selected on validation data and applied unchanged to the held-out split.

## Results and reproduction

- [Manuscript-to-artifact map](docs/REVISION_MAP.md): figure scripts, table inputs,
  and row filters for the exact-threshold analysis.
- [Offline analysis results](results/revision_discoverai/README.md): primary
  exact-threshold results, including the Faster R-CNN comparison, source-level
  VSB alarms, and repartition and clean-set size analyses.
- [Standard detection tables](results/tables/README.md): per-seed and aggregate
  results. The same package also retains earlier 0.05-grid operating points
  for comparison; use the exact-threshold results above for the current paper.
- [Run inventory](docs/RUN_INVENTORY.csv): training settings, seeds, logs, and
  best-checkpoint SHA-256 digests for 69 runs.
- [Reproduction guide](REPRODUCE.md): dataset preparation, optional training,
  and replay from saved predictions.

Validate the checked-in tables, manifests, and provenance summaries locally:

```bash
python scripts/release_integrity_check.py
python -m pytest tests analysis/revision -q
```

The tests and offline analyses need no GPU. Use Python 3.10 or newer with
NumPy, SciPy, Pillow, Matplotlib, PyYAML, pytest, and Poppler (`pdftotext`).
For training and inference, use [requirements.txt](requirements.txt) and a
compatible CUDA build of PyTorch. The reported YOLOv8s runs used Python 3.12,
PyTorch 2.6.0 with CUDA 12.4, Ultralytics 8.4.60, and OpenCV 4.10.0.

## Datasets

Raw datasets are not redistributed. Download [VNWoodKnot from Mendeley Data](https://doi.org/10.17632/vnst548g5n.2)
and [VSB from Zenodo](https://doi.org/10.5281/zenodo.4694695), then use the
[released manifests](data/README.md). VNWoodKnot has 1,060/226/229
train/validation/test records; one explicit exclusion leaves 1,059 training
images. VSB strict-clean has 1,992 source boards with empty original
annotations, split into disjoint sets of 996 boards for threshold selection
and 996 for testing. Each board contributes three tiles.

## Replay the exact-threshold analysis

Use a separate checkout: the commands write reports, tables, and figures into
`results/revision_discoverai/`. Extract the companion input archive into that
checkout. Rebuild the canonical VNWoodKnot tree at
`revised/datasets_rebuilt/canonical/vnwoodknot/` for the near-duplicate audit
and the two figures that display VNWoodKnot images. The manuscript PDF is used
only for page references in the generated report.

```bash
python analysis/revision/run_offline_revision.py --manuscript /path/to/manuscript.pdf
python analysis/revision/step11_repartition_check.py --rng-seed 20261123
python analysis/revision/step12_clean_set_size.py
python analysis/revision/step13_fasterrcnn.py
python scripts/generate_revision_figures.py
python scripts/revision_fig1_dataset_samples.py
python scripts/revision_fig5_img4982.py
python scripts/revision_fig6_clean_set_size.py
```

On the reference Mac, the four analysis commands took about 37, 14, 34, and
2 seconds, respectively. Rendering the eight figures took about 18 seconds.
These times exclude downloading data and rebuilding datasets.

## External artifacts

Git contains the analysis code and lightweight tables, not the original
prediction exports, model weights, or raw images. The companion offline
input bundle contains prediction exports (primary YOLOv8s, train-plus-validation
audit, and Faster R-CNN), run metadata, and the two draw-level CSVs listed in
the [archive index](results/revision_discoverai/LARGE_FILES.md). It does not
contain model weights. The local bundle is prepared separately from the Git
repository; a public data DOI is not listed here.

## Citation

See [CITATION.cff](CITATION.cff).
