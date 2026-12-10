# Step 15: Checkpoint fitness, replication, and exact-threshold LaTeX

Manuscript checked: `Negative_Aware_DAI.pdf`, pp. 24–25 and Appendix B.
The protocol contrast is in Section 5.4 of that draft. The
[run inventory](../../docs/RUN_INVENTORY.csv) identifies the archived settings,
logs, and checkpoint digests for each run below.

## 1. N2 — Version and fitness

**PASS — 60/60.** The 42 train-only protocol checkpoints (including 18 archived survivors) and the 18 deprecated train+validation checkpoints all report Ultralytics 8.4.60 in their own SHA-256-verified checkpoint metadata. The checkpoint fitness equals the embedded validation mAP50–95 and the logged maximum in all 60 runs. Training logs independently corroborate the version for 24/60; the remaining logs contain no version banner and the args files carry no version. The current G2 training environment record cites 8.4.60 (environment.yaml:7, runtime_preflight.json:7). This environment record is not used to infer the historical versions.

- Detection delegates fitness to the box metrics (metrics.py:1199). The P/R/mAP50/mAP50–95 weights are [0, 0, 0, 1] (metrics.py:1001). See also [tagged 8.3.198 source](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.198/ultralytics/utils/metrics.py#L895-L898) and [tagged 8.4.60 source](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.60/ultralytics/utils/metrics.py#L913-L916).
- The trainer records training metrics and version (trainer.py:668) and saves best.pt at best_fitness == fitness (trainer.py:689). Finalization replaces the embedded history with the full run (trainer.py:853). The stripped epoch field is −1, so we use the logged mAP50–95 maximum and cross-check it against both stored metrics. One rounded tie (VSB P1 seed 42: 45/46) resolves to epoch 46 by the embedded mAP50. The 36 matched protocol runs have no such ties.
- Checkpoint paths and role/SHA-256 records: checkpoint_registry.csv, deprecated_checkpoint_registry.csv. Each run’s args.yaml and results.csv are alongside weights/.

| Protocol | Dataset | Variant | Seed | Checkpoint version | Training log version | Best epoch | Fitness | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-only | VNWoodKnot | Baseline | 42 | 8.4.60 | no banner | 47 | 0.47431 | PASS |
| train-only | VNWoodKnot | Baseline | 43 | 8.4.60 | no banner | 49 | 0.46159 | PASS |
| train-only | VNWoodKnot | Baseline | 44 | 8.4.60 | no banner | 46 | 0.48976 | PASS |
| train-only | VNWoodKnot | P1 CLAHE | 42 | 8.4.60 | 8.4.60 | 49 | 0.48989 | PASS |
| train-only | VNWoodKnot | P1 CLAHE | 43 | 8.4.60 | 8.4.60 | 46 | 0.48960 | PASS |
| train-only | VNWoodKnot | P1 CLAHE | 44 | 8.4.60 | 8.4.60 | 49 | 0.46328 | PASS |
| train-only | VNWoodKnot | P2 illumination | 42 | 8.4.60 | no banner | 46 | 0.48042 | PASS |
| train-only | VNWoodKnot | P2 illumination | 43 | 8.4.60 | no banner | 43 | 0.48877 | PASS |
| train-only | VNWoodKnot | P2 illumination | 44 | 8.4.60 | no banner | 43 | 0.46876 | PASS |
| train-only | VNWoodKnot | P3 unsharp | 42 | 8.4.60 | 8.4.60 | 50 | 0.48024 | PASS |
| train-only | VNWoodKnot | P3 unsharp | 43 | 8.4.60 | 8.4.60 | 46 | 0.47444 | PASS |
| train-only | VNWoodKnot | P3 unsharp | 44 | 8.4.60 | 8.4.60 | 48 | 0.46077 | PASS |
| train-only | VNWoodKnot | A1 crop | 42 | 8.4.60 | 8.4.60 | 49 | 0.43643 | PASS |
| train-only | VNWoodKnot | A1 crop | 43 | 8.4.60 | 8.4.60 | 49 | 0.46190 | PASS |
| train-only | VNWoodKnot | A1 crop | 44 | 8.4.60 | 8.4.60 | 38 | 0.44317 | PASS |
| train-only | VNWoodKnot | A2 colour jitter | 42 | 8.4.60 | 8.4.60 | 44 | 0.47677 | PASS |
| train-only | VNWoodKnot | A2 colour jitter | 43 | 8.4.60 | 8.4.60 | 46 | 0.48191 | PASS |
| train-only | VNWoodKnot | A2 colour jitter | 44 | 8.4.60 | 8.4.60 | 46 | 0.46572 | PASS |
| train-only | VNWoodKnot | P4+A4 combined | 42 | 8.4.60 | 8.4.60 | 50 | 0.43130 | PASS |
| train-only | VNWoodKnot | P4+A4 combined | 43 | 8.4.60 | 8.4.60 | 46 | 0.44258 | PASS |
| train-only | VNWoodKnot | P4+A4 combined | 44 | 8.4.60 | 8.4.60 | 49 | 0.45923 | PASS |
| train-only | VSB | Baseline | 42 | 8.4.60 | no banner | 45 | 0.48537 | PASS |
| train-only | VSB | Baseline | 43 | 8.4.60 | no banner | 46 | 0.48733 | PASS |
| train-only | VSB | Baseline | 44 | 8.4.60 | no banner | 47 | 0.47787 | PASS |
| train-only | VSB | P1 CLAHE | 42 | 8.4.60 | no banner | 46 | 0.47786 | PASS |
| train-only | VSB | P1 CLAHE | 43 | 8.4.60 | no banner | 47 | 0.47576 | PASS |
| train-only | VSB | P1 CLAHE | 44 | 8.4.60 | no banner | 45 | 0.48333 | PASS |
| train-only | VSB | P2 illumination | 42 | 8.4.60 | no banner | 42 | 0.47905 | PASS |
| train-only | VSB | P2 illumination | 43 | 8.4.60 | no banner | 46 | 0.47474 | PASS |
| train-only | VSB | P2 illumination | 44 | 8.4.60 | no banner | 47 | 0.48026 | PASS |
| train-only | VSB | P3 unsharp | 42 | 8.4.60 | no banner | 50 | 0.48569 | PASS |
| train-only | VSB | P3 unsharp | 43 | 8.4.60 | no banner | 45 | 0.48256 | PASS |
| train-only | VSB | P3 unsharp | 44 | 8.4.60 | no banner | 46 | 0.48280 | PASS |
| train-only | VSB | A1 crop | 42 | 8.4.60 | 8.4.60 | 32 | 0.46344 | PASS |
| train-only | VSB | A1 crop | 43 | 8.4.60 | 8.4.60 | 50 | 0.47037 | PASS |
| train-only | VSB | A1 crop | 44 | 8.4.60 | 8.4.60 | 47 | 0.46577 | PASS |
| train-only | VSB | A2 colour jitter | 42 | 8.4.60 | 8.4.60 | 46 | 0.47909 | PASS |
| train-only | VSB | A2 colour jitter | 43 | 8.4.60 | 8.4.60 | 46 | 0.47793 | PASS |
| train-only | VSB | A2 colour jitter | 44 | 8.4.60 | 8.4.60 | 37 | 0.47582 | PASS |
| train-only | VSB | P4+A4 combined | 42 | 8.4.60 | 8.4.60 | 47 | 0.46353 | PASS |
| train-only | VSB | P4+A4 combined | 43 | 8.4.60 | 8.4.60 | 37 | 0.46472 | PASS |
| train-only | VSB | P4+A4 combined | 44 | 8.4.60 | 8.4.60 | 39 | 0.45989 | PASS |
| train+val | VNWoodKnot | A1 crop | 42 | 8.4.60 | no banner | 37 | 0.53092 | PASS |
| train+val | VNWoodKnot | A1 crop | 43 | 8.4.60 | no banner | 34 | 0.48434 | PASS |
| train+val | VNWoodKnot | A1 crop | 44 | 8.4.60 | no banner | 37 | 0.50404 | PASS |
| train+val | VNWoodKnot | A2 colour jitter | 42 | 8.4.60 | no banner | 44 | 0.46919 | PASS |
| train+val | VNWoodKnot | A2 colour jitter | 43 | 8.4.60 | no banner | 46 | 0.48628 | PASS |
| train+val | VNWoodKnot | A2 colour jitter | 44 | 8.4.60 | no banner | 50 | 0.46803 | PASS |
| train+val | VNWoodKnot | P4+A4 combined | 42 | 8.4.60 | no banner | 45 | 0.48879 | PASS |
| train+val | VNWoodKnot | P4+A4 combined | 43 | 8.4.60 | no banner | 45 | 0.48213 | PASS |
| train+val | VNWoodKnot | P4+A4 combined | 44 | 8.4.60 | no banner | 37 | 0.50168 | PASS |
| train+val | VSB | A1 crop | 42 | 8.4.60 | no banner | 45 | 0.48503 | PASS |
| train+val | VSB | A1 crop | 43 | 8.4.60 | no banner | 47 | 0.48457 | PASS |
| train+val | VSB | A1 crop | 44 | 8.4.60 | no banner | 45 | 0.48555 | PASS |
| train+val | VSB | A2 colour jitter | 42 | 8.4.60 | no banner | 48 | 0.47851 | PASS |
| train+val | VSB | A2 colour jitter | 43 | 8.4.60 | no banner | 46 | 0.47880 | PASS |
| train+val | VSB | A2 colour jitter | 44 | 8.4.60 | no banner | 46 | 0.47530 | PASS |
| train+val | VSB | P4+A4 combined | 42 | 8.4.60 | no banner | 50 | 0.47659 | PASS |
| train+val | VSB | P4+A4 combined | 43 | 8.4.60 | no banner | 47 | 0.47924 | PASS |
| train+val | VSB | P4+A4 combined | 44 | 8.4.60 | no banner | 45 | 0.47616 | PASS |

## 2. Manuscript checks

**FLAG — two epoch shifts use the wrong ranking metric.** Each of the 60 logs contains 50 epochs. Epoch shifts below are paired absolute differences across seeds. Validation inflation is the difference in peak logged validation mAP50 (train+val minus train-only). Held-out mAP50 change is train-only minus train+val at identical non-augmented test inputs. Training logs record validation only, so held-out differences use the frozen primary and deprecated fair_metrics.csv and fair_metrics.csv.

| Claim | Manuscript | Recomputed | Status | Basis |
| --- | --- | --- | --- | --- |
| VN A1 best-epoch shift, also in Abstract | 9.7 | 9.3 | FLAG | 9.7 when using mAP50 instead |
| VN A1 peak logged val mAP50 gap | 0.076 | 0.076 | PASS | +0.085 at selected checkpoints |
| VN A1 held-out mAP50 change | 0.094 | +0.094 | PASS |  |
| VN A1 change / pooled sample SD | 3.4 | 3.4 | PASS |  |
| VN A1 change / train-only sample SD | 6.7 | 6.8 | FLAG | 6.784 unrounded |
| VN A2 best-epoch shift | 2.3 | 1.3 | FLAG | 2.3 when using mAP50 instead |
| VN A2 peak logged val mAP50 gap | 0.005 | 0.005 | PASS | +0.010 at selected checkpoints |
| VN A2 held-out mAP50 change | -0.002 | -0.002 | PASS |  |
| VN P4+A4 held-out mAP50 change | +0.027 | +0.027 | PASS |  |
| VN P4+A4 change in seed SD units | Within 1 seed SD | 1.046× train-only SD, 1.238× pooled SD | FLAG | Use the numerical delta or name the paired-delta SD explicitly |
| VN P4+A4 train+val strict threshold | 0.40 | 0.40 | PASS | 0.05-grid only |
| VN P4+A4 train-only strict threshold | 0.70 | 0.70 | PASS | 0.05-grid only |
| VN P4+A4 retained recall change | -0.499 | -0.499 | PASS | 0.05-grid only. Exact: -0.443 |
| VSB range of held-out mAP50 changes | 0.000–0.002 | 0.000–0.002 | PASS | Rounded to three places |
| All YOLOv8s runs failing plateau | 12/42 | 12/42 | PASS | 42 train-only protocol runs |
| VNWoodKnot failing plateau | 11/21 | 11/21 | PASS | 21 train-only protocol runs |
| VSB failing plateau | 1/21 | 1/21 | PASS | 21 train-only protocol runs |

**For the exact revision.** VN P4+A4 moves from 0.385 to 0.670, with retained recall changing by -0.443. Keep 0.076 and 0.005 only when explicitly describing the peak logged validation mAP50 gaps. These paired comparisons do not isolate checkpoint selection from other differences between training runs.

**Per-variant audit.** Epochs are train+val → train-only in seed order 42/43/44. Both validation gaps use train+val minus train-only.

| Dataset | Variant | Best epochs by seed | Mean absolute shift | Peak val mAP50 gap | Selected-epoch val mAP50 gap | Held-out mAP50 delta ± SD |
| --- | --- | --- | --- | --- | --- | --- |
| VNWoodKnot | A1 crop | 37→49, 34→49, 37→38 | 9.333 | +0.076433 | +0.084993 | +0.093983 ± 0.022348 |
| VNWoodKnot | A2 colour jitter | 44→44, 46→46, 50→46 | 1.333 | +0.005117 | +0.010120 | -0.002097 ± 0.003632 |
| VNWoodKnot | P4+A4 combined | 45→50, 45→46, 37→49 | 6.000 | +0.056077 | +0.068687 | +0.027452 ± 0.034903 |
| VSB | A1 crop | 45→32, 47→50, 45→47 | 6.000 | +0.023127 | +0.024300 | +0.000091 ± 0.007499 |
| VSB | A2 colour jitter | 48→46, 46→46, 46→37 | 3.667 | -0.005763 | -0.005293 | +0.000485 ± 0.002203 |
| VSB | P4+A4 combined | 50→47, 47→37, 45→39 | 6.333 | +0.019430 | +0.024897 | +0.002278 ± 0.006955 |

**Plateau failures.** The late maximum (epochs 41–50) must exceed the early maximum (epochs 1–40) by more than 0.010 in validation mAP50 to fail (offline_audit_analysis.py:897, offline_audit_analysis.py:906).

| Dataset | Variant | Seed | Late minus early best val mAP50 |
| --- | --- | --- | --- |
| VNWoodKnot | Baseline | 42 | +0.03465 |
| VNWoodKnot | Baseline | 43 | +0.02217 |
| VNWoodKnot | Baseline | 44 | +0.01184 |
| VNWoodKnot | P1 CLAHE | 42 | +0.01021 |
| VNWoodKnot | P1 CLAHE | 43 | +0.04565 |
| VNWoodKnot | P2 illumination | 42 | +0.04141 |
| VNWoodKnot | P2 illumination | 44 | +0.02120 |
| VNWoodKnot | P3 unsharp | 42 | +0.02977 |
| VNWoodKnot | P3 unsharp | 44 | +0.02380 |
| VNWoodKnot | A1 crop | 43 | +0.01127 |
| VNWoodKnot | A2 colour jitter | 43 | +0.04281 |
| VSB | P1 CLAHE | 42 | +0.01385 |

## 3. Generated LaTeX

**PASS — CSV-only values and checked row/key counts.** Thresholds are rounded for display only. Table 7 omits the old grid-binding column. Table A2 carries distinct 0.010 and 0.020 columns. No per-model theory is assigned to pooled per-seed rates. The confusion counts sum repeat test evaluations and VSB strict-clean boards have no labelled positives.

| Body | Data rows | Status |
| --- | --- | --- |
| Table 7 | 14 | PASS |
| Table 8 | 14 | PASS |
| Table 9 | 6 | PASS |
| Table A1 | 7 | PASS |
| Table A2 | 7 | PASS |
| Faster R-CNN exact strict | 6 | PASS |
| Theory versus random re-partitions (strict) | 9 | PASS |
| Table 1 VSB counts | 7 | PASS |
| Table 1 VSB per-class boxes | 8 | PASS |
| Image/board-level test confusion at exact pooled operating points | 28 | PASS |

Artifact: step15_tables.tex.

**PASS — pdflatex syntax and 6.5-inch width check** with booktabs and amsmath.
