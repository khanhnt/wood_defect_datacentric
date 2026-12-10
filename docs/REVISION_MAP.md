# Manuscript-to-artifact map

This map uses the numbering in the split main manuscript and supplement.
The analysis report still uses the numbering of the earlier combined draft.
All step CSVs below are in [results/revision_discoverai](../results/revision_discoverai/).
Use [figures_final](../results/revision_discoverai/figures_final/) for main
Figs. 2 and 3 and supplementary Figs. S1, S3, and S6. The remaining four PDFs are
unchanged from [figures_v2](../results/revision_discoverai/figures_v2/).
The [run inventory](RUN_INVENTORY.csv) records settings, logs, epoch histories,
and checkpoint digests.

| Revised manuscript item | Entry point | Source and selection |
|---|---|---|
| Fig. S4: VNWoodKnot examples | `scripts/revision_fig1_dataset_samples.py` | Canonical VNWoodKnot `images/test/` and `labels/test/` under `revised/datasets_rebuilt/canonical/vnwoodknot/`; the six image stems are in `PANELS`. Output: `fig1_dataset_samples.pdf`. |
| Fig. S1: detection versus threshold | `scripts/generate_revision_figures.py` | G2 canonical VN test exports, all seven variants and seeds 42/43/44. The 0.01-spaced curve is descriptive, not the exact threshold rule. Output: `fig2_detection_vs_threshold.pdf`. |
| Fig. S2: clean-score CDF and detection reliability | `scripts/generate_revision_figures.py` | Same G2 VN test exports; clean image maxima for the CDF, detections from labelled defective test images for reliability. Output: `fig3_clean_cdf_reliability.pdf`. |
| Fig. 1: clean images flagged versus threshold | `scripts/generate_revision_figures.py` | Same G2 VN test exports, knot-free images only. The zero-count upper interval is for 75 images per seed. Output: `fig4_clean_flagged_vs_threshold.pdf`. |
| Fig. 2: `img_4982` | `scripts/revision_fig5_img4982.py` | Canonical test image `images/test/knot_free/img_4982.jpg` (original `test/0/img_4982.jpg`) and G2 VN test exports. Display cutoff 0.05, independent of the selected exact thresholds. Output: `fig5_scenario_img4982.pdf`. |
| Fig. 3: clean-set size | `analysis/revision/step12_clean_set_size.py`; reference plot with `scripts/revision_fig6_clean_set_size.py` | `step12_figure_ready.csv`: VSB, `scope=all_pairs`, per-model threshold, 2,000 balanced source re-partitions, selection subsamples and full 996-board holdouts. Distinguishes observed batch tail, beta-binomial prediction and latent-risk tail. The submission PDF uses revised labels and layout. |
| Fig. S3: retained recall and selected points | `scripts/generate_revision_figures.py` | G2 VN test exports and `step02_thresholds.csv`: VN, exact pooled, epsilon=0. Output: `figB1_operational_selection.pdf`. |
| Fig. S5: convergence | `scripts/generate_revision_figures.py` | G2 primary `multiseed/{dataset}/per_seed/runs/{variant}_seed{seed}/ultralytics/train/results.csv`, validation mAP50 averaged over the three seeds. Output: `figB2_convergence.pdf`. |
| Fig. S6: inspected images | Highest saved detection across 21 models; VSB box coordinates are translated by the recorded tile origins before cropping. | `step18_vsb_threshold_setters.csv`, `step18_vn_threshold_setters.csv`, and `step18_eps001_concentration.csv` record the threshold setters and alarm counts. Output: `figS_inspected_images.pdf`. |
| Table 1: dataset composition | `analysis/revision/run_offline_revision.py`, Step 05 | `step05_counts_confusion.csv`: `row_type=split_counts`; VN manifest and used training rows, VSB rare-first manifest rows, and VSB strict-clean val/test rows. Empty-label rare-first tiles are not strict-clean boards. |
| Table 2: standard detection metrics | `scripts/evaluate_corrected_common.py` | `results/tables/yolov8s/fair_metrics_summary.csv`, held-out test rows. |
| Table 3: strict pooled operating points | `analysis/revision/run_offline_revision.py`, Step 02 | `step02_thresholds.csv`: both datasets, `method=exact, rule=pooled, epsilon=0`; three-seed means and sample SD, VSB clean unit = source board. |
| Table S5: sensitivity | `analysis/revision/run_offline_revision.py`, Step 02; `analysis/revision/step11_repartition_check.py` (rank audit) | `step02_thresholds.csv`: exact pooled at epsilon=0.01/0.02/0.05. `step03_exact_permutation_pvalues.csv`: pooled exact Spearman contrasts over unrounded variant-level mean retained AP50. |
| Table 4: theory versus re-partition | `analysis/revision/step11_repartition_check.py`; `analysis/revision/step13_fasterrcnn.py` | `step11_repartition_summary.csv` and `step13_repartition_summary.csv`: epsilon=0, per-model and pooled pair aggregates, and pooled any-seed envelopes. Keep the pooled pair bounds distinct from the per-model/envelope references. |
| Table 5: augmentation and validation protocol | `analysis/revision/run_offline_revision.py`, Step 08; `scripts/compare_deprecated_checkpoints.py` | `step08_deprecated.csv`: exact pooled, epsilon=0, A1/A2/P4+A4, primary minus deprecated; `results/tables/yolov8s/deprecated_vs_corrected_summary.csv`: `split=test` for the standard mAP50 deltas. |
| Table S6: per-model strict selection | `analysis/revision/run_offline_revision.py`, Step 02 | `step02_thresholds.csv`: VN, `method=exact, rule=per_model, epsilon=0`; seed order 42/43/44. |
| Table S7: VSB per-model strict selection | Same entry point as Table S6 | `step02_thresholds.csv`: VSB, `method=exact, rule=per_model, epsilon=0`; seed order 42/43/44. |
| Table S8: per-seed held-out flag counts | `analysis/revision/run_offline_revision.py`, Step 02 | `step02_thresholds.csv`: VN, exact pooled, epsilon=0.01/0.02/0.05, `test_flagged` out of 75 per seed. |
| Table S9: strict Faster R-CNN operating points | `analysis/revision/step13_fasterrcnn.py` | `step13_operating.csv`: `row_type=per_seed, method=exact, epsilon=0`, pooled and per-model, Baseline/A1/A2. Compare AP within detector. |
| Table S10: per-class GT box counts | `analysis/revision/run_offline_revision.py`, Step 05 | `step05_counts_confusion.csv`: `row_type=class_counts`; VSB manifest rows; VN manifest val/test and `scope=used_training` for train. |
| Table S11: image/board-level confusion | `analysis/revision/run_offline_revision.py`, Steps 02 and 05 | `step05_counts_confusion.csv`: `row_type=confusion_sum_over_seeds`, VN `all_canonical_test_images`, VSB `strict_clean_test_sources`, epsilon=0/0.01. Thresholds from `step02_thresholds.csv`. Seed sums are repeated evaluations of the same units, not independent samples. |
| Table S12: VSB P2 retained metrics by class | `analysis/revision/run_offline_revision.py`, Steps 01 and 02 | `step01_metric_definitions.csv`: VSB, P2, exact pooled, epsilon=0; `row_type=class` for class rows and `row_type=run` for micro recall and macro AP/recall. Average over seeds 42/43/44. |
| Table S13: validation-chosen pipelines | `analysis/revision/run_offline_revision.py`, Step 06 | `step18_val_chosen_table.csv` summarizes `step06_validation_pipeline_selection.csv` for the exact pooled rule and the retained AP50 objective. |
| Table S14: VNWoodKnot box confusion | Class-agnostic IoU matching on the saved test detections, after applying each exact pooled threshold. | `step18_box_confusion.csv`, summed over seeds. These pairings are not the class-aware matches used for AP. |
| Section 4.7: Corollary 1 sample sizes | `analysis/revision/step12_clean_set_size.py` | `step12_pac_sample_sizes.csv`: strict k=1, delta=0.05, alpha=0.01/0.02/0.05. Latent: 299/149/59. Finite-batch: 347/160/60 (m=996) and 1425/259/82 (m=75). `step14_checks.md` independently audits the formulas. |
| Section 5.3: strict instability, transfer and sizing | `analysis/revision/run_offline_revision.py`, Steps 02/03; `analysis/revision/step11_repartition_check.py`; `analysis/revision/step12_clean_set_size.py`; `analysis/revision/step13_fasterrcnn.py` | `step02_thresholds.csv` for strict scores, held-out counts and operating metrics; G2 VN validation exports for the identified P4+A4/P1 binding image; `step11_repartition_summary.csv` and `step13_repartition_summary.csv` for silence, actual-split percentiles and dependence diagnostics; `step12_figure_ready.csv` and `step12_pac_sample_sizes.csv` for sizing. The archived Step 07 draw CSV is the fixed-half sensitivity audit, not the source for revised Fig. 6. |

G2 and G3 are the frozen primary YOLOv8s and Faster R-CNN generations,
respectively. G2 also carries a separate deprecated checkpoint-audit namespace.
See [the detailed report](../results/revision_discoverai/REPORT.md) and
[the historical manuscript ledger](../results/revision_discoverai/step16_ledger.csv)
for migration from the old 0.05-grid results to exact thresholds.

## Release verification

The offline workflow was rerun in a separate directory. Every regenerated
step CSV matched its frozen counterpart byte for byte except
`step10_fasterrcnn.csv`: that historical file recorded the then-missing G3
exports. The rerun has those exports and produces metric rows. `step13_*.csv`
is the authoritative revised Faster R-CNN result and reproduced byte for byte.

All eight `figures_v2` figures were regenerated in a separate directory. All
eight match the frozen PDFs pixel for pixel when rendered with Poppler at
144 dpi, but none has the same PDF bytes. The frozen files use Matplotlib
3.10.9; the verification used 3.10.6. The producer and creation-date metadata
differ. Fig. 1 and Fig. 5 also have different sizes (2,374,107 vs 2,258,378 bytes
and 178,303 vs 171,128 bytes, respectively); the other six differ by 6 bytes
each. The committed PDFs are the original frozen files, not the regenerated
copies.

For R1.8, the inventory covers 42 primary YOLOv8s runs (train-only
augmentation policy), 18 deprecated YOLOv8s runs (train+validation policy)
and 9 Faster R-CNN runs. All 69 have effective settings, a training log
and a recorded best-checkpoint digest. All 60 YOLOv8s runs also have their
original 50-row epoch CSV, and their local checkpoint bytes were verified.
For Faster R-CNN, the stored config hash matches the reconstructed config in
each case, and the restored 50-epoch logs substitute for the nine unavailable
original epoch CSVs. G3 checkpoint digests were checked against the frozen
manifest and both registries, not against a local copy of the weights.
The inventory's `zenodo` value denotes the prepared local deposit bundle,
not a published record.
