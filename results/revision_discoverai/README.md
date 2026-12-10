# Offline revision outputs

Generated only from saved detections, manifests and existing VN image pixels. No training or inference.

For the split manuscript and supplement, see the [artifact map](../../docs/REVISION_MAP.md).
The [final figure files](figures_final/) contain the three colour updates,
the final clean-set-size layout, and the inspected-image supplement.
The `step18_*.csv` files contain the added
validation-selection table, box confusion, threshold setters, and alarm counts.

The historical [manuscript ledger](step16_ledger.csv) refers to the earlier
submitted TeX (SHA-256
`b3d2c2ddf31c2e4592cbe53d9fad367432710dcd550815da64387872304607ae`), not
the current manuscript's line numbers.

- `step00_regression.csv`: Gate: original evaluator equivalence across all original grid points, Tables 7/8/9 regression, and tile-to-source threshold changes.
- `step01_metric_definitions.csv`: Run and class rows: micro/macro recall, macro/class AP, and per-class AP bound. Includes both rules and all grids plus legacy tile selections.
- `step02_thresholds.csv`: Every primary per-seed operating point: methods exact/grid01/grid05; pooled/per_model; eps=0/.01/.02/.05; CP intervals, micro/macro recall, macro AP, gaps and original binding counts.
- `step03_replacement_numbers.csv`: Ranges/ratios, silence counts, rank correlations and counts at tau<=.05, separately by method and rule.
- `step04_order_statistics.csv`: Per-model exact observed vs continuous/exchangeable order-statistic expectations; VN assumptions explicitly labelled.
- `step05_counts_confusion.csv`: Split/class counts and binary presence confusion matrices, per seed and summed; strict/eps=.01 pooled exact selections.
- `step06_validation_pipeline_selection.csv`: Validation-only candidates and winners by AP/micro recall, with locked held-out outcomes and test ranks.
- `step07_independent_batch.csv`: Draw and summary rows, all 7 VSB variants x 11 sizes x 200 draws x 4 epsilons x 2 rules x 3 seeds; held-out 996 sources independent of each draw. Includes per-model theory, not invalid pooled IID theory.
- `step08_deprecated.csv`: Corrected vs 18 deprecated runs on identical canonical test data; pooled strict, exact/grid01/grid05, source-level VSB clean selection.
- `step09_near_duplicates.csv`: Cross-split VN pHash candidates, clean-pair grouping, SHA256 equality and coverage; not a verified physical-board leakage claim.
- `step10_fasterrcnn.csv`: Conditional Faster R-CNN analysis, or explicit missing-artifact rows.

`REPORT.md` maps original manuscript claims to replacement values and describes assumptions and limitations.
Run: `python analysis/revision/run_offline_revision.py --manuscript /path/to/manuscript.pdf`. Portable requirements: Python >=3.10, NumPy, SciPy, Pillow and the pdftotext executable. No torch/GPU dependency is used in Steps 0-9.
Tests: `python -m unittest analysis.revision.test_offline_revision -v`.
All confidence intervals are two-sided 95% Clopper-Pearson. Across-seed SD is descriptive run variation, not a binomial CI. Step07 95% ranges are subsampling percentiles, not bootstrap or confidence intervals.
Exact thresholds use float32 nextafter above the (K+1)-th largest max. A threshold below the available export floor is displayed as <=0.001 (export floor), evaluated at 0.001, and marked censored. A zero image score means no detection at/above the export floor, not proven zero underlying model confidence.
VSB clean units are source IDs from vsb_strict_clean only. All three tiles of each source stay together. No rare-first empty tile is used as a strict-clean unit.
Row-type columns distinguish detail, summary, class-count and confusion records in the same per-step CSV. Filter them before aggregating to avoid double counting.
The binary confusion matrices classify presence of any defect, not localization/class correctness; object-level TP/FP remain in step02.
Training image img_3671 is explicitly excluded from the used VN training split; raw manifest and used split counts are distinguished in step05.
AP definitions preserve the imported YOLO estimator and canonical ranked image pool. Steps 0-9 do not alter existing tables or manuscript. Faster R-CNN uses its existing estimator only if all exports are restored.


<!-- STEP11 REPARTITION BEGIN -->
## Step 11 additions

- `step11_repartition_summary.csv`: per-model, per-variant envelope and aggregate outcomes, theory comparators, actual-split percentiles and simultaneous-failure frequencies.
- `step11_repartition_draws.csv`: all 32,000 draw/rule/epsilon rows, retaining the 21 FP counts and thresholds as JSON arrays and seven envelope counts. Unit partitions are shared across all models.
- `step03_exact_permutation_pvalues.csv`: all 24 Step 3 Spearman coefficients with exhaustive two-sided p-values over 5,040 index permutations, using average ranks.

Reproduce: `python analysis/revision/step11_repartition_check.py --rng-seed 20261123`. There are 2,000 balanced repartitions per dataset, in VSB-then-VN order, using one PCG64 stream.

Pooled rule means one threshold per variant shared by its three seeds, NOT one threshold shared across all 21 models. Original split percentiles use the same exact rule, not the historical 0.05 grid.

Individual-model k/(n+1) theory is not assigned to pooled pair-level rates. Strict pooled envelope outcomes have a separate valid n/(n+m) and 1/(n+1) comparison. No bootstrap is used. All intervals are Clopper-Pearson, including Monte Carlo frequency intervals.

Do not read a 21-model average as 21 independent Bernoulli trials. Percentiles are tie-aware empirical positions, not exact permutation p-values; only the rank p-values enumerate their entire null distribution.
<!-- STEP11 REPARTITION END -->


<!-- STEP12 CLEAN SET SIZE BEGIN -->
## Step 12 additions

- `step12_figure_ready.csv`: requested figure columns plus alpha, scope/variant, finite-batch predictive tail, threshold median/95% range, floor/tie fractions and Monte Carlo diagnostics. `scope=all_pairs` aggregates 21 pairs; `scope=per_variant` aggregates three seeds. Probabilities average individual model events, not the event that mean FP exceeds alpha.
- `step12_pac_sample_sizes.csv`: exact k=1 latent PAC sample sizes, distinct finite-test predictive sample sizes, feasibility/grid crossings and empirical tails.
- `step12_protocol_checks.csv`: all 20,000 Step11 partition/full-half checks.
- `step12_clean_set_size.pdf`: draft vector figure, two panels per dataset; the PNG preview is for visual QA.

Partition PCG64 seed 20261123 preserves Step11 exactly. A separate subsample PCG64 stream uses seed 20261212. One subset per size/partition is shared across models and epsilons; different sizes need not be nested.

`theory_p_exceed_alpha` concerns latent Q~Beta(k,n+1-k), equivalently the lower tail of Beta(n+1-k,k) at 1-alpha. `theory_realised_p_exceed_alpha` is the beta-binomial reference for the observed finite-batch event. They must not be conflated.

Run `python analysis/revision/step12_clean_set_size.py` after Step11. Use `--figure-only` for plotting-only updates, or `--refresh-own-section` when updating this marked block. No training/inference. Existing report sections are preserved.
<!-- STEP12 CLEAN SET SIZE END -->


<!-- STEP13 FASTERRCNN BEGIN -->
## Step 13 - Faster R-CNN

- `step13_thresholds.csv` records exact, 0.01-grid and original 0.05-grid thresholds, the per-model and shared three-seed rules, and the original strict binding checks.
- `step13_operating.csv` contains per-seed metrics and exact Clopper-Pearson intervals, paired deltas from Faster R-CNN Baseline, silence counts, and descriptive val-versus-test Spearman coefficients (three variants, six permutations).
- `step13_repartition_summary.csv` records 2,000 balanced VN re-partitions matching Step 11, with per-model and pooled outcomes, exact Monte Carlo intervals for individual silence probabilities, and actual-split percentiles. Aggregate rows average correlated model outcomes.

Faster R-CNN AP uses confidence-greedy matching on defective images and precision-envelope integration over recall increments, as in Step 10. This differs from the Ultralytics estimator. Interpret the AP deltas within the Faster R-CNN block.

Run `PYTHONDONTWRITEBYTECODE=1 python analysis/revision/step13_fasterrcnn.py` with the 18 G3 predictions restored and Step 11 outputs available.
<!-- STEP13 FASTERRCNN END -->
