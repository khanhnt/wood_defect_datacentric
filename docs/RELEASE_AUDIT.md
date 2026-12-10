# Release Claims Audit

This inventory compares the accompanying manuscript's release claims with the tracked Git repository. `PRESENT` means the stated material is tracked. `PARTIAL` means a lightweight or detector-specific subset is tracked. `NOT IN GIT` means the item belongs in the external large-artifact archive. No claim below implies that raw source images are redistributed.

| Item | Path(s) | Status | Note |
|---|---|---|---|
| a. Source code and per-variant configurations | `configs/preprocessing/`, `configs/augmentation/`, `configs/experiments/`, `scripts/run_all_experiments.py`, `preprocessing/`, `augmentation/` | PRESENT | Baseline, P1, P2, P3, A1, A2, and P4+A4 definitions are tracked. |
| b. Materialization and train-only augmentation gate | `scripts/materialize_yolo_from_manifest.py`, `scripts/materialize_preprocessed_yolo.py`, `scripts/materialize_augmented_yolo.py`, `scripts/verify_rebuilt_datasets.py`, `tests/test_materialize_yolo_resolver.py` | PRESENT | Augmentation materialization defaults to `train`; preprocessing covers all splits. Verification checks image/label parity and split counts. |
| c. VSB rare-first split | `data/vsb_rarefirst_split/manifest.jsonl`, `data/vsb_rarefirst_split/source_manifest_sanitized.jsonl`, `data/vsb_rarefirst_split/split_summary.json`, `data/vsb_rarefirst_split/test_tile_manifest.csv` | PRESENT | The main manifest carries every tile's source ID and train/validation/test assignment. |
| d. VNWoodKnot image-level split | `data/vnwoodknot_split/manifest.jsonl`, `scripts/materialize_yolo_from_manifest.py`, `scripts/release_integrity_check.py` | PRESENT | Manifest counts are 1,060/226/229. `train/2/img_3671` is explicitly excluded during materialization, yielding 1,059 training images. |
| e. VSB clean tiling and fixed partition | `data/vsb_clean_manifest/clean_tile_manifest.csv`, `data/vsb_clean_manifest/tile_geometry_summary.json`, `data/vsb_clean_manifest/source_ids.txt`, `scripts/split_vsb_clean_sources.py`, `docs/runbook_test_evidence/vsb_clean_partition_report.json` | PRESENT | Actual tile origins/overlaps are recorded. The fixed seed-42 partition is source-disjoint: 996 boards and 2,988 tiles per half. |
| f. Per-seed metrics and calibration | `results/tables/yolov8s/fair_metrics_per_seed.csv`, `calibration_per_seed.csv`, `clean_max_confidence_per_seed.csv`; `results/tables/fasterrcnn/standard/per_seed_metrics.csv`, `negative_aware/test_operating_metrics_per_seed.csv` | PRESENT | YOLOv8s calibration includes D-ECE, signed gap, detection counts, and clean-image P90/P95 summaries for seeds 42/43/44. |
| g. Raw threshold sweeps, tau=0.05...0.95 | `results/tables/yolov8s/clean_fp_sweep_per_seed.csv`; `results/tables/fasterrcnn/negative_aware/validation_threshold_raw.csv`, `test_threshold_raw.csv` | PARTIAL | Full clean-FP sweeps are tracked for YOLOv8s; full detection-metric sweeps require the per-seed prediction exports in the external archive. Faster R-CNN validation/test raw sweeps are tracked. |
| h. Exact intervals and epsilon operating points | `results/tables/yolov8s/robustness_audits/T1_exact_binomial_intervals.csv`, `locked_test_operating_points_per_seed.csv`, `locked_test_operating_points_summary.csv`, `locked_test_sensitivity_summary.csv`; `results/tables/fasterrcnn/negative_aware/` | PRESENT | Both YOLOv8s datasets include exact Clopper-Pearson outputs and epsilon 0/0.01/0.02/0.05 operating points. Faster R-CNN provides the corresponding VNWoodKnot outputs. |
| i. Checkpoint provenance and 84-cell residual audit | `results/tables/yolov8s/base_ap_reproduction.csv`; `results/tables/fasterrcnn/standard/checkpoint_registry.csv`, `prediction_audit.csv`, `provenance/`; external YOLOv8s `provenance/` | PARTIAL / NOT IN GIT | The lightweight residual and Faster R-CNN provenance summaries are tracked. Complete YOLOv8s checkpoint/prediction hashes, runtime, code commit, and all 84 reproduction cells reside in the external generation archive. |
| j. Per-seed prediction exports | external generation archive | NOT IN GIT | The Git package contains aggregates only. The archive packager collects the JSON exports and SHA-256 hashes. |
| k. Training-only and train-plus-validation checkpoint sets | external YOLOv8s generation archive | NOT IN GIT | Both primary and deprecated 18-checkpoint sets are retained outside Git for the validation-leakage audit. |
| l. Faster R-CNN code, configuration, and results | `second_detector/`, `scripts/train_fasterrcnn.py`, `scripts/run_fasterrcnn_experiments.py`, `scripts/export_fasterrcnn_predictions.py`, `scripts/finalize_fasterrcnn_results.py`, `analysis/fasterrcnn_negative_aware.py`, `configs/second_detector/`, `results/tables/fasterrcnn/` | PRESENT | Checkpoints and raw prediction exports remain external. |
| m. Convergence curves | `results/tables/yolov8s/robustness_audits/T4_convergence_per_seed.csv`, `T4_convergence_summary.csv`, `figures/convergence_map50.pdf` | PARTIAL | Derived per-seed curve diagnostics and the figure are tracked; raw Ultralytics `results.csv` files are in the external archive. |
| n. VSB clean-set subsampling | `scripts/generate_manuscript_figures.py`, `figures/threshold_vs_cleanset_size.pdf`; separate fixed-N audit in `results/tables/yolov8s/robustness_audits/T5_source_subsample_*.csv` | PARTIAL | The figure code runs 200 repetitions at each of 25/50/75/150/300/600/996 sources, but its per-draw values are not exported. The tracked T5 CSVs are a different matched-N=75 analysis with 1,000 draws. Raw per-size draws are MISSING. |

## Earlier artifact map

- The current single-image example is [the img_4982 figure](../results/revision_discoverai/figures_v2/fig5_scenario_img4982.pdf).
  The binding statistics from the earlier analysis remain in
  `results/tables/yolov8s/robustness_audits/T0_binding_constraints.csv`.
- **VSB threshold-vs-clean-set-size raw draws:** the plotted analysis is reproducible from the external predictions and deterministic seed in `scripts/generate_manuscript_figures.py`, but the 200 per-size draws are not stored in Git.

## External Archive Readiness

The companion offline input bundle includes both detectors' prediction
exports and run metadata, not checkpoint binaries. See the
[archive index](../results/revision_discoverai/LARGE_FILES.md). To package full
training generations separately, `scripts/package_release_archive.py --strict`
requires the checkpoint and prediction payloads for both detectors.
