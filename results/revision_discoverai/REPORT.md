# Offline revision analysis

## Scope and regression

Source manuscript: `/Users/ntkhanh/Downloads/Negative_Aware_DAI.pdf` (SHA-256 `d7fefa51e667089200eb99c0c072cb7c8db143e5e79038a2f93aa537039f7701`).
Frozen generation: `/Users/ntkhanh/PycharmProjects/wood_defect_datacentric/revised/generations/access_r1_g2`. No training, inference, or source-result modification.
Step 0 passed all reference checks. New per-class accounting uses the imported AP estimator and is validated against the imported full evaluator over all 19 original grid thresholds, every primary/deprecated canonical val/test export.
The old Table 8 caption correlations reproduce when ranks are formed from the printed three-decimal AP values. In particular, the VSB .01 A1/P4 tie is created by rounding (rho .018); the unrounded old correlation is .035714. All NEW rank correlations use unrounded AP, with average ranks only for genuine ties.
The following replacement convention is pooled exact source/image-level selection. Grid01, original-grid05, and per-model results are explicitly separate in the CSVs.

## Table 7: all pooled strict cells (old grid05 -> exact)

Manuscript Table 7: PDF page(s) 20; source: `step02_thresholds.csv`.

| Dataset | Variant | tau | Mean test FP rate | Micro recall | Macro AP50 |
|---|---|---|---|---|---|
| vnwoodknot | baseline | 0.10 -> 0.06816092878580093 | 0.004444+/-0.007698 -> 0.017778+/-0.015396 | 0.939785+/-0.013430 -> 0.954839+/-0.006452 | 0.803297+/-0.030462 -> 0.809885+/-0.026685 |
| vnwoodknot | p1_clahe | 0.10 -> 0.0846613273024559 | 0.008889+/-0.007698 -> 0.013333+/-0.013333 | 0.922581+/-0.025806 -> 0.922581+/-0.025806 | 0.789250+/-0.024185 -> 0.789250+/-0.024185 |
| vnwoodknot | p2_illumination | 0.15 -> 0.14339317381381989 | 0.000000+/-0.000000 -> 0.000000+/-0.000000 | 0.913978+/-0.020739 -> 0.913978+/-0.020739 | 0.817832+/-0.036259 -> 0.817832+/-0.036259 |
| vnwoodknot | p3_unsharp | 0.05 -> 0.03645193576812744 | 0.013333+/-0.013333 -> 0.017778+/-0.007698 | 0.939785+/-0.007450 -> 0.946237+/-0.007450 | 0.819544+/-0.030817 -> 0.822063+/-0.030399 |
| vnwoodknot | a1_crop | 0.25 -> 0.20570838451385498 | 0.004444+/-0.007698 -> 0.004444+/-0.007698 | 0.845161+/-0.011175 -> 0.853763+/-0.009855 | 0.767402+/-0.012185 -> 0.775907+/-0.011778 |
| vnwoodknot | a2_colorjitter | 0.05 -> 0.011904013343155384 | 0.013333+/-0.000000 -> 0.040000+/-0.000000 | 0.948387+/-0.019355 -> 0.967742+/-0.012903 | 0.809048+/-0.022432 -> 0.816882+/-0.025261 |
| vnwoodknot | p4_a4_combined | 0.70 -> 0.6696609258651733 | 0.000000+/-0.000000 -> 0.000000+/-0.000000 | 0.294624+/-0.051747 -> 0.352688+/-0.059946 | 0.294871+/-0.052697 -> 0.352033+/-0.058672 |
| vsb_rarefirst | baseline | 0.85 -> 0.801190972328186 | 0.000000+/-0.000000 -> 0.000335+/-0.000580 | 0.091219+/-0.002256 -> 0.199773+/-0.010862 | 0.093332+/-0.004324 -> 0.223536+/-0.011071 |
| vsb_rarefirst | p1_clahe | 0.80 -> 0.7758553624153137 | 0.000335+/-0.000580 -> 0.001339+/-0.000580 | 0.212560+/-0.016317 -> 0.275078+/-0.018916 | 0.245446+/-0.025000 -> 0.315392+/-0.020063 |
| vsb_rarefirst | p2_illumination | 0.75 -> 0.743589460849762 | 0.003681+/-0.002319 -> 0.003681+/-0.002319 | 0.302359+/-0.038781 -> 0.319125+/-0.038357 | 0.340247+/-0.048250 -> 0.357278+/-0.048779 |
| vsb_rarefirst | p3_unsharp | 0.80 -> 0.7714301347732544 | 0.000669+/-0.001159 -> 0.001673+/-0.001159 | 0.222506+/-0.027873 -> 0.284456+/-0.029806 | 0.254829+/-0.031683 -> 0.326847+/-0.032156 |
| vsb_rarefirst | a1_crop | 0.80 -> 0.7844529151916504 | 0.000000+/-0.000000 -> 0.001673+/-0.001534 | 0.205172+/-0.078387 -> 0.241830+/-0.083951 | 0.234668+/-0.082679 -> 0.280387+/-0.084389 |
| vsb_rarefirst | a2_colorjitter | 0.80 -> 0.7652139067649841 | 0.000335+/-0.000580 -> 0.002008+/-0.001004 | 0.188690+/-0.043120 -> 0.262290+/-0.043448 | 0.216368+/-0.047520 -> 0.305707+/-0.032593 |
| vsb_rarefirst | p4_a4_combined | 0.80 -> 0.7794034481048584 | 0.000335+/-0.000580 -> 0.001673+/-0.001159 | 0.183575+/-0.044505 -> 0.234442+/-0.050168 | 0.218655+/-0.039051 -> 0.276651+/-0.041801 |

## Table 8: every nonzero pooled operating point

Manuscript Table 8: PDF page(s) 22; old values use the original tile-level criterion; new values use source-level VSB selection and exact thresholds. Source: `step02_thresholds.csv` and `step00_regression.csv`.

| Dataset | Variant | epsilon | Old tau / AP50 | Exact tau / AP50 | Grid01 tau / AP50 |
|---|---|---:|---|---|---|
| vnwoodknot | baseline | 0.01 | 0.05 / 0.809885 | 0.027152223512530327 / 0.812458 | 0.03 / 0.811106 |
| vnwoodknot | baseline | 0.02 | 0.05 / 0.809885 | 0.008825639262795448 / 0.818175 | 0.01 / 0.817259 |
| vnwoodknot | baseline | 0.05 | 0.05 / 0.809885 | 0.005183535628020763 / 0.819441 | 0.01 / 0.817259 |
| vnwoodknot | p1_clahe | 0.01 | 0.05 / 0.796254 | 0.015256105922162533 / 0.802024 | 0.02 / 0.799773 |
| vnwoodknot | p1_clahe | 0.02 | 0.05 / 0.796254 | 0.0074660866521298885 / 0.803030 | 0.01 / 0.802621 |
| vnwoodknot | p1_clahe | 0.05 | 0.05 / 0.796254 | 0.0022884143982082605 / 0.804497 | 0.01 / 0.802621 |
| vnwoodknot | p2_illumination | 0.01 | 0.05 / 0.833284 | 0.012273114174604416 / 0.841474 | 0.02 / 0.838838 |
| vnwoodknot | p2_illumination | 0.02 | 0.05 / 0.833284 | 0.0071691530756652355 / 0.843031 | 0.01 / 0.842280 |
| vnwoodknot | p2_illumination | 0.05 | 0.05 / 0.833284 | 0.0035057116765528917 / 0.843459 | 0.01 / 0.842280 |
| vnwoodknot | p3_unsharp | 0.01 | 0.05 / 0.819544 | 0.02737378515303135 / 0.824570 | 0.03 / 0.824019 |
| vnwoodknot | p3_unsharp | 0.02 | 0.05 / 0.819544 | 0.013769050128757954 / 0.827635 | 0.02 / 0.825864 |
| vnwoodknot | p3_unsharp | 0.05 | 0.05 / 0.819544 | 0.007005397230386734 / 0.830629 | 0.01 / 0.829623 |
| vnwoodknot | a1_crop | 0.01 | 0.10 / 0.789212 | 0.09625221788883209 / 0.789212 | 0.10 / 0.789212 |
| vnwoodknot | a1_crop | 0.02 | 0.10 / 0.789212 | 0.06273401528596878 / 0.794043 | 0.07 / 0.793046 |
| vnwoodknot | a1_crop | 0.05 | 0.05 / 0.795739 | 0.015304206870496273 / 0.805132 | 0.02 / 0.803786 |
| vnwoodknot | a2_colorjitter | 0.01 | 0.05 / 0.809048 | 0.010300973430275917 / 0.817416 | 0.02 / 0.815349 |
| vnwoodknot | a2_colorjitter | 0.02 | 0.05 / 0.809048 | 0.006801373790949583 / 0.819889 | 0.01 / 0.817416 |
| vnwoodknot | a2_colorjitter | 0.05 | 0.05 / 0.809048 | 0.0016445122892037034 / 0.821823 | 0.01 / 0.817416 |
| vnwoodknot | p4_a4_combined | 0.01 | 0.05 / 0.840747 | 0.046850573271512985 / 0.840747 | 0.05 / 0.840747 |
| vnwoodknot | p4_a4_combined | 0.02 | 0.05 / 0.840747 | 0.034392889589071274 / 0.843807 | 0.04 / 0.843101 |
| vnwoodknot | p4_a4_combined | 0.05 | 0.05 / 0.840747 | 0.006601647939532995 / 0.847679 | 0.01 / 0.846718 |
| vsb_rarefirst | baseline | 0.01 | 0.55 / 0.637920 | 0.6336063742637634 / 0.557201 | 0.64 / 0.547213 |
| vsb_rarefirst | baseline | 0.02 | 0.50 / 0.670757 | 0.5773138999938965 / 0.614940 | 0.58 / 0.612058 |
| vsb_rarefirst | baseline | 0.05 | 0.30 / 0.737144 | 0.47435203194618225 / 0.684652 | 0.48 / 0.681568 |
| vsb_rarefirst | p1_clahe | 0.01 | 0.60 / 0.605152 | 0.645932674407959 / 0.561359 | 0.65 / 0.556243 |
| vsb_rarefirst | p1_clahe | 0.02 | 0.50 / 0.666175 | 0.6113365888595581 / 0.595167 | 0.62 / 0.586790 |
| vsb_rarefirst | p1_clahe | 0.05 | 0.30 / 0.727704 | 0.5102553963661194 / 0.660216 | 0.52 / 0.655362 |
| vsb_rarefirst | p2_illumination | 0.01 | 0.60 / 0.599654 | 0.6489966511726379 / 0.541239 | 0.65 / 0.539947 |
| vsb_rarefirst | p2_illumination | 0.02 | 0.50 / 0.669913 | 0.593651533126831 / 0.603837 | 0.60 / 0.599654 |
| vsb_rarefirst | p2_illumination | 0.05 | 0.30 / 0.741454 | 0.49455583095550537 / 0.671921 | 0.50 / 0.669913 |
| vsb_rarefirst | p3_unsharp | 0.01 | 0.60 / 0.598094 | 0.6398664712905884 / 0.554779 | 0.64 / 0.554779 |
| vsb_rarefirst | p3_unsharp | 0.02 | 0.50 / 0.662414 | 0.5952112078666687 / 0.602335 | 0.60 / 0.598094 |
| vsb_rarefirst | p3_unsharp | 0.05 | 0.30 / 0.736143 | 0.4994903802871704 / 0.662789 | 0.50 / 0.662414 |
| vsb_rarefirst | a1_crop | 0.01 | 0.65 / 0.541623 | 0.6929629445075989 / 0.483071 | 0.70 / 0.468063 |
| vsb_rarefirst | a1_crop | 0.02 | 0.60 / 0.605932 | 0.6426610946655273 / 0.551416 | 0.65 / 0.541623 |
| vsb_rarefirst | a1_crop | 0.05 | 0.40 / 0.718530 | 0.5623040199279785 / 0.638836 | 0.57 / 0.633920 |
| vsb_rarefirst | a2_colorjitter | 0.01 | 0.60 / 0.575931 | 0.6325490474700928 / 0.544431 | 0.64 / 0.536707 |
| vsb_rarefirst | a2_colorjitter | 0.02 | 0.45 / 0.681035 | 0.5839686393737793 / 0.590524 | 0.59 / 0.584964 |
| vsb_rarefirst | a2_colorjitter | 0.05 | 0.30 / 0.732221 | 0.4669230282306671 / 0.673294 | 0.47 / 0.672534 |
| vsb_rarefirst | p4_a4_combined | 0.01 | 0.65 / 0.541527 | 0.6925330758094788 / 0.478467 | 0.70 / 0.461957 |
| vsb_rarefirst | p4_a4_combined | 0.02 | 0.60 / 0.594603 | 0.6551380753517151 / 0.535533 | 0.66 / 0.527399 |
| vsb_rarefirst | p4_a4_combined | 0.05 | 0.45 / 0.692906 | 0.5854367613792419 / 0.610732 | 0.59 / 0.604340 |

## Table 9: thresholds and delta retained recall

Manuscript Table 9: PDF page(s) 25; source: `step08_deprecated.csv`.

| Dataset | Variant | Old corrected/deprecated tau | Exact corrected/deprecated tau | Delta micro recall old -> exact |
|---|---|---|---|---|
| vnwoodknot | a1_crop | 0.25/0.40 | 0.20570838451385498/0.3972063660621643 | 0.133333+/-0.020739 -> 0.141935+/-0.017069 |
| vnwoodknot | a2_colorjitter | 0.05/0.05 | 0.011904013343155384/0.01817655935883522 | -0.004301+/-0.007450 -> 0.002151+/-0.009855 |
| vnwoodknot | p4_a4_combined | 0.70/0.40 | 0.6696609258651733/0.38519716262817383 | -0.498925+/-0.041977 -> -0.443011+/-0.058184 |
| vsb_rarefirst | a1_crop | 0.80/0.80 | 0.7844529151916504/0.7633475661277771 | -0.017050+/-0.063276 -> -0.073885+/-0.059611 |
| vsb_rarefirst | a2_colorjitter | 0.80/0.80 | 0.7652139067649841/0.7880426645278931 | -0.038647+/-0.040144 -> 0.006536+/-0.035493 |
| vsb_rarefirst | p4_a4_combined | 0.80/0.85 | 0.7794034481048584/0.8307458758354187 | 0.072464+/-0.015789 -> 0.066212+/-0.025179 |

## Appendix Table A1: every VN per-model strict entry

PDF page(s) 21, 30, 31; source: `step02_thresholds.csv`, rule=per_model, epsilon=0.

| Variant | Seed | Old tau / micro recall / macro AP50 | Exact tau / micro recall / macro AP50 |
|---|---:|---|---|
| baseline | 42 | 0.05 / 0.948387 / 0.785317 | 0.008825639262795448 / 0.980645 / 0.794765 |
| baseline | 43 | 0.10 / 0.954839 / 0.836136 | 0.06816092878580093 / 0.961290 / 0.838274 |
| baseline | 44 | 0.05 / 0.954839 / 0.806063 | 0.027152223512530327 / 0.961290 / 0.807752 |
| p1_clahe | 42 | 0.10 / 0.922581 / 0.790667 | 0.0846613273024559 / 0.922581 / 0.790667 |
| p1_clahe | 43 | 0.05 / 0.909677 / 0.770831 | 0.015256105922162533 / 0.929032 / 0.779272 |
| p1_clahe | 44 | 0.05 / 0.974194 / 0.821241 | 0.008633140474557877 / 0.980645 / 0.824443 |
| p2_illumination | 42 | 0.05 / 0.954839 / 0.862294 | 0.008940976113080978 / 0.987097 / 0.875184 |
| p2_illumination | 43 | 0.15 / 0.890323 / 0.776730 | 0.14339317381381989 / 0.890323 / 0.776730 |
| p2_illumination | 44 | 0.05 / 0.954839 / 0.841716 | 0.03593938797712326 / 0.961290 / 0.845772 |
| p3_unsharp | 42 | 0.05 / 0.935484 / 0.805333 | 0.013769050128757954 / 0.954839 / 0.812291 |
| p3_unsharp | 43 | 0.05 / 0.948387 / 0.854902 | 0.02737378515303135 / 0.967742 / 0.861238 |
| p3_unsharp | 44 | 0.05 / 0.935484 / 0.798396 | 0.03645193576812744 / 0.941935 / 0.802050 |
| a1_crop | 42 | 0.25 / 0.838710 / 0.762830 | 0.20570838451385498 / 0.851613 / 0.773644 |
| a1_crop | 43 | 0.05 / 0.896774 / 0.806431 | 0.0379430390894413 / 0.903226 / 0.811020 |
| a1_crop | 44 | 0.15 / 0.864516 / 0.779423 | 0.1169264018535614 / 0.870968 / 0.781977 |
| a2_colorjitter | 42 | 0.05 / 0.967742 / 0.789145 | 0.011904013343155384 / 0.980645 / 0.792197 |
| a2_colorjitter | 43 | 0.05 / 0.929032 / 0.804644 | 0.007230675779283047 / 0.967742 / 0.820422 |
| a2_colorjitter | 44 | 0.05 / 0.948387 / 0.833355 | 0.010689794085919857 / 0.967742 / 0.842682 |
| p4_a4_combined | 42 | 0.70 / 0.348387 / 0.350000 | 0.6696609258651733 / 0.419355 / 0.417737 |
| p4_a4_combined | 43 | 0.10 / 0.903226 / 0.809426 | 0.050679877400398254 / 0.909677 / 0.811944 |
| p4_a4_combined | 44 | 0.05 / 0.929032 / 0.857232 | 0.046850573271512985 / 0.929032 / 0.857232 |

## Appendix Table A2: every VN held-out FP count

PDF page(s) 32; source: `step02_thresholds.csv`. Counts are seed42/43/44 out of 75 each. The old combined .01/.02 column must be split because exact thresholds can differ.

| Variant | epsilon | Old counts | Exact counts |
|---|---:|---|---|
| baseline | 0.01 | 0/2/2 | 0/3/3 |
| baseline | 0.02 | 0/2/2 | 2/4/4 |
| baseline | 0.05 | 0/2/2 | 4/5/4 |
| p1_clahe | 0.01 | 2/0/1 | 3/3/3 |
| p1_clahe | 0.02 | 2/0/1 | 5/4/6 |
| p1_clahe | 0.05 | 2/0/1 | 9/7/12 |
| p2_illumination | 0.01 | 1/0/1 | 2/1/5 |
| p2_illumination | 0.02 | 1/0/1 | 2/2/6 |
| p2_illumination | 0.05 | 1/0/1 | 6/4/10 |
| p3_unsharp | 0.01 | 2/0/1 | 2/1/2 |
| p3_unsharp | 0.02 | 2/0/1 | 3/1/4 |
| p3_unsharp | 0.05 | 2/0/1 | 4/4/4 |
| a1_crop | 0.01 | 0/0/1 | 0/0/1 |
| a1_crop | 0.02 | 0/0/1 | 0/1/1 |
| a1_crop | 0.05 | 0/1/2 | 3/3/5 |
| a2_colorjitter | 0.01 | 1/1/1 | 3/3/3 |
| a2_colorjitter | 0.02 | 1/1/1 | 4/3/3 |
| a2_colorjitter | 0.05 | 1/1/1 | 7/9/10 |
| p4_a4_combined | 0.01 | 1/0/0 | 1/0/0 |
| p4_a4_combined | 0.02 | 1/0/0 | 3/0/0 |
| p4_a4_combined | 0.05 | 1/0/0 | 8/4/4 |

## Abstract, Results, Discussion and appendix replacement claims

Source: `step03_replacement_numbers.csv`. Report each rule/grid explicitly; do not mix its numbers with the old grid. Values below concern pooled exact selection.

- vnwoodknot strict_silent_variant_seed_pairs epsilon=strict: **12/21 -> 10**/21.
- vnwoodknot spearman_strict_vs_epsilon epsilon=0.01: **0.179 -> 0.392857143**.
- vnwoodknot spearman_strict_vs_epsilon epsilon=0.02: **additional statistic -> 0.214285714**.
- vnwoodknot nonzero_epsilon_test_FP_min epsilon=nonzero sweep: **additional statistic -> 0.000000%**.
- vnwoodknot nonzero_epsilon_test_FP_max epsilon=nonzero sweep: **2/75 = 2.67% -> 16.000000%**.
- vnwoodknot nonzero_epsilon_max_test_flagged epsilon=nonzero sweep: **2 -> 12**.
- vnwoodknot nonzero_epsilon_max_CP_upper epsilon=nonzero sweep: **0.093 -> 0.262812731**.
- vnwoodknot variants_tau_le_005 epsilon=0.0: **additional statistic -> 2**/7.
- vnwoodknot variants_tau_le_005 epsilon=0.01: **additional statistic -> 6**/7.
- vnwoodknot variants_tau_le_005 epsilon=0.02: **additional statistic -> 6**/7.
- vnwoodknot variants_tau_le_005 epsilon=0.05: **additional statistic -> 7**/7.
- vsb_rarefirst strict_silent_variant_seed_pairs epsilon=strict: **14/21 -> 3**/21.
- vsb_rarefirst spearman_strict_vs_epsilon epsilon=0.01: **0.018 -> 0.142857143**.
- vsb_rarefirst spearman_strict_vs_epsilon epsilon=0.02: **-0.286 -> 0.25**.
- vsb_rarefirst strict_AP50_min epsilon=strict: **0.093 -> 0.223536217**.
- vsb_rarefirst strict_AP50_max epsilon=strict: **0.340 -> 0.35727795**.
- vsb_rarefirst strict_AP50_max_min_ratio epsilon=strict: **3.7 -> 1.59830006**.
- vsb_rarefirst nonzero_epsilon_test_FP_min epsilon=nonzero sweep: **0.8% -> 0.502008%**.
- vsb_rarefirst nonzero_epsilon_test_FP_max epsilon=nonzero sweep: **18.7% -> 9.939759%**.
- both strict_silent_variant_seed_pairs epsilon=strict: **26/42 -> 13**/42.

### Grid01 sensitivity beside exact selection

| Dataset | Statistic | Grid01 | Exact |
|---|---|---|---|
| vnwoodknot | strict_silent_variant_seed_pairs epsilon=None | 10 | 10 |
| vnwoodknot | spearman_strict_vs_epsilon epsilon=0.01 | 0.214285714 | 0.392857143 |
| vnwoodknot | spearman_strict_vs_epsilon epsilon=0.02 | 0.214285714 | 0.214285714 |
| vsb_rarefirst | strict_silent_variant_seed_pairs epsilon=None | 5 | 3 |
| vsb_rarefirst | strict_AP50_max_min_ratio epsilon=None | 1.65791799 | 1.59830006 |
| vsb_rarefirst | spearman_strict_vs_epsilon epsilon=0.01 | 0.392857143 | 0.142857143 |
| vsb_rarefirst | spearman_strict_vs_epsilon epsilon=0.02 | 0.214285714 | 0.25 |
| both | strict_silent_variant_seed_pairs epsilon=None | 15 | 13 |

Locations: Abstract p.1; Sections 5.2-5.3, 6.2 and 6.4; Table 8 caption; Appendix A/Table A1 and its per-seed thresholds; Appendix B.1. Every affected individual threshold and mean+SD is in step02; per-class replacements are in step01.
The original 0.05-grid binding counts remain diagnostics of that grid, not counts newly attributed to the exact selection. Step02 records both the original binding count and exact maximum gaps.
The strict-silence counts change substantially with grid refinement, particularly on VSB. Coarse-grid rounding added conservatism. Keep empirical grid sensitivity separate from a claim of inherent detector performance.

## Metric definitions and AP bound

Retained recall is micro TP/GT; macro recall averages per-class recall; retained AP50 is the unweighted mean per-class AP using core.compute_ap_ultralytics_8460. Canonical ranked detection pools, including empty-label canonical images, are preserved for regression consistency. The additional VSB strict-clean collection is used ONLY for clean selection/test alarms. The 276 empty-label rare-first tiles NEVER enter the strict-clean denominator.
Per-class AP50 <= recall + 1/101 checks: 2646 checks, all passed.
At high precision, per-class AP approaches per-class recall; macro AP need not equal pooled micro recall. Replace the blanket Appendix B.1 AP/micro-recall explanation.

## Order statistics and independent batch

The strict per-model, continuous/exchangeable order-statistic prediction is P(all m test units silent)=n/(n+m), which is 0.5 at equal half sizes. E[test FP rate]=k/(n+1), k=floor(epsilon*n)+1. These are repeated-sampling expectations, not promises for one split. Floating-point ties and export-floor censoring can make the continuous-score equality inexact. VN is explicitly conditional on an unverified exchangeability assumption.
The pooled three-seed observations are dependent because the same boards recur across models. Do NOT replace n by 3n in the per-model theory. The pooled rows in step07 intentionally have no k/(n+1) prediction; corresponding per-model rows supply the valid theoretical comparator.
Step07 uses 200 draws per size, all seven variants and all four epsilons, with independent held-out test evaluation per draw. Its 95% threshold ranges are descriptive subsampling ranges, not confidence intervals. CP intervals concern held-out per-model board counts only.
Original random.Random(20260817) streams for baseline/P2/A1 at sizes 25,50,75,150,300,600,996 are generated first, exactly in the figure's original loop order. Additional sizes/variants continue the same stream. Epsilons and selection rules share each subset.

### Per-model exact theory versus this held-out split

| Dataset | epsilon | Expected FP rate | Observed mean FP rate | Strict silent pairs / 21 |
|---|---:|---:|---:|---|
| vnwoodknot | 0.0 | 0.013158 | 0.024127 | 5 |
| vnwoodknot | 0.01 | 0.013158 | 0.024127 | - |
| vnwoodknot | 0.02 | 0.026316 | 0.035556 | - |
| vnwoodknot | 0.05 | 0.052632 | 0.085714 | - |
| vsb_rarefirst | 0.0 | 0.001003 | 0.003729 | 1 |
| vsb_rarefirst | 0.01 | 0.010030 | 0.020893 | - |
| vsb_rarefirst | 0.02 | 0.020060 | 0.035332 | - |
| vsb_rarefirst | 0.05 | 0.050150 | 0.069229 | - |
These 21 models share test boards, so their silence indicators are not independent Bernoulli trials; 21-fold binomial significance calculations would be inappropriate.

### Clean-set size and independent batch (strict criterion)

| Selection rule | Validation sources | Mean held-out FP rate over variants/seeds/draws | Per-model theory |
|---|---:|---:|---|
| pooled | 25 | 0.034022 | not applicable to correlated pooled seeds |
| pooled | 75 | 0.012900 | not applicable to correlated pooled seeds |
| pooled | 300 | 0.004194 | not applicable to correlated pooled seeds |
| pooled | 996 | 0.001769 | not applicable to correlated pooled seeds |
| per_model | 25 | 0.054932 | 0.038462 |
| per_model | 75 | 0.023530 | 0.013158 |
| per_model | 300 | 0.008512 | 0.003322 |
| per_model | 996 | 0.003729 | 0.001003 |

## Validation-only pipeline selection

Step06 selects the variant and its own clean-validation threshold using mean validation AP50 or micro recall only. Test ranks are diagnostic comparisons computed after selection. Ties use the predeclared variant order, never test scores. This reuses the same validation data for checkpoint/pipeline selection; it is not an additional independent tuning validation set.

| Dataset | epsilon | Validation objective | Selected variant | Test AP50 | Test micro recall | Test rank for objective |
|---|---:|---|---|---:|---:|---:|
| vnwoodknot | 0.0 | retained_AP50_macro | a2_colorjitter | 0.816882 | 0.967742 | 3.0 |
| vnwoodknot | 0.0 | retained_recall_micro | a2_colorjitter | 0.816882 | 0.967742 | 1.0 |
| vnwoodknot | 0.01 | retained_AP50_macro | p2_illumination | 0.841474 | 0.969892 | 1.0 |
| vnwoodknot | 0.01 | retained_recall_micro | p2_illumination | 0.841474 | 0.969892 | 1.5 |
| vnwoodknot | 0.02 | retained_AP50_macro | p2_illumination | 0.843031 | 0.976344 | 2.0 |
| vnwoodknot | 0.02 | retained_recall_micro | p2_illumination | 0.843031 | 0.976344 | 3.0 |
| vnwoodknot | 0.05 | retained_AP50_macro | p2_illumination | 0.843459 | 0.978495 | 2.0 |
| vnwoodknot | 0.05 | retained_recall_micro | a2_colorjitter | 0.821823 | 0.989247 | 1.0 |
| vsb_rarefirst | 0.0 | retained_AP50_macro | p2_illumination | 0.357278 | 0.319125 | 1.0 |
| vsb_rarefirst | 0.0 | retained_recall_micro | p2_illumination | 0.357278 | 0.319125 | 1.0 |
| vsb_rarefirst | 0.01 | retained_AP50_macro | p1_clahe | 0.561359 | 0.526286 | 1.0 |
| vsb_rarefirst | 0.01 | retained_recall_micro | p1_clahe | 0.561359 | 0.526286 | 1.0 |
| vsb_rarefirst | 0.02 | retained_AP50_macro | baseline | 0.614940 | 0.588804 | 1.0 |
| vsb_rarefirst | 0.02 | retained_recall_micro | baseline | 0.614940 | 0.588804 | 1.0 |
| vsb_rarefirst | 0.05 | retained_AP50_macro | a2_colorjitter | 0.673294 | 0.675192 | 2.0 |
| vsb_rarefirst | 0.05 | retained_recall_micro | a2_colorjitter | 0.673294 | 0.675192 | 2.0 |

## Confusion matrices and dataset counts

Step05 matrices concern binary defect presence, not object-level localisation/class confusion. A unit is predicted positive if any detection survives. VSB strict-clean sources are all negative, so only FP/TN are defined there; defective rare-first tiles are all positive, so their subset has only TP/FN. A separately labelled full rare-first tile matrix includes its 276 empty tiles but is never called strict-clean. Sums over seeds repeat the same units and are not independent-sample binomial denominators.

## Near duplicates and remaining artifacts

VN pHash coverage: 1514/1514 used images; 1 cross-split candidates at Hamming<=8, including 0 clean-clean pairs; byte-identical pairs: 0. See step09. Similar wood texture can produce false candidate matches; visual/source-identity review is required before asserting physical-board leakage.
Faster R-CNN: not run: artifacts missing.
The existing manuscript epoch-shift and clean-image-ablation claims are outside this requested threshold analysis and were NOT silently certified or repaired by it.

## Reproduction

`PYTHONDONTWRITEBYTECODE=1 python analysis/revision/run_offline_revision.py --manuscript /path/to/Negative_Aware_DAI.pdf`
Runtime: Python 3.11.5, NumPy 1.26.3, SciPy 1.16.2; actual audit interpreter: `/opt/homebrew/opt/python@3.11/bin/python3.11`.
Imported source: analysis.analyze_generation.evaluate_detection_payload / compute_ap_ultralytics_8460; analysis.offline_audit_analysis.unit_maxima; optional scripts.threshold_analysis.evaluate_prediction_set for Faster R-CNN. No bootstrap computation is called.

## Input integrity

190 source files hashed before use and rechecked after computation; all unchanged.


<!-- STEP11 REPARTITION BEGIN -->
## Step 11 - Balanced re-partition check and exact rank permutations

RNG seed: **20261123**. Each dataset receives **2,000** random equal-size partitions using NumPy PCG64 in fixed order VSB then VN. One partition is shared by all 21 variant-seed pairs and all epsilons/rules in each draw. No predictions are regenerated.
VSB: 1,992 strict-clean source IDs, n=m=996. VN: 150 clean image IDs, n=m=75. Scores are imported per-unit maxima, with VSB's three tiles grouped before partitioning. The actual manuscript partition is re-scored using the SAME exact rule as the reference distribution, not compared using its old coarse-grid threshold.
Files: `step11_repartition_summary.csv` (all model/variant/aggregate summaries), `step11_repartition_draws.csv` (32,000 dataset/rule/epsilon/draw rows with all 21 outcomes), and `step03_exact_permutation_pvalues.csv` (every Step 3 coefficient). Pair order is variants in step02 order, then seeds 42/43/44; envelope order is that seven-variant order.

### Theory and interpretation

For a single model with distinct scores and an uncensored exact order statistic, strict P(all m held-out units silent)=n/(n+m)=0.5 and E[test FP rate]=k/(n+1), k=floor(epsilon*n)+1. Ties and export-floor censoring are counted, not silently treated as continuous observations.
For the pooled shared threshold, these formulas do NOT describe each seed's own outcomes. Under strict pooling, they DO describe the variant's max-over-three-seeds board envelope: all three seeds silent jointly has probability 0.5, and mean any-seed flagged-board rate is 1/(n+1). Nonzero pooled epsilon has no simple k/(n+1) formula because the three scores of the same board are dependent. Its theoretical columns are deliberately blank.
Re-partitions give a conditional finite-pool randomization reference. VSB's original source partition was randomized; interpreting the original VN split against this reference requires an exchangeability assumption, since its original assignment mechanism is unknown and its validation images also participated in checkpoint selection. The re-partition exercise is not a new independent experiment or new inference.
Percentiles use 100*(#draws below + 0.5*#ties)/2000; the CSV also gives the full tie interval [#below, #below+#ties]. A percentile is descriptive, not an exact permutation p-value. CP intervals for silence/cross-model frequencies measure Monte Carlo repartition probability; no CI pools the 21 dependent model outcomes as independent trials.

### Aggregate pair outcomes and location of the actual split

| Dataset | Rule | epsilon | Empirical P(silent) | Theory P(silent), strict only | Mean FP rate | Theory FP rate | Actual mean FP rate | Actual FP percentile |
|---|---|---:|---:|---|---:|---|---:|---:|
| vsb_rarefirst | per_model | 0.0 | 0.494786 | 0.500000 | 0.001033 | 0.001003 | 0.003729 | 98.25 |
| vsb_rarefirst | per_model | 0.01 | 0.001000 | - | 0.010084 | 0.010030 | 0.020893 | 99.85 |
| vsb_rarefirst | per_model | 0.02 | 0.000000 | - | 0.020080 | 0.020060 | 0.035332 | 99.80 |
| vsb_rarefirst | per_model | 0.05 | 0.000000 | - | 0.050074 | 0.050150 | 0.069229 | 99.35 |
| vsb_rarefirst | pooled | 0.0 | 0.724857 | - | 0.000441 | - | 0.001769 | 96.67 |
| vsb_rarefirst | pooled | 0.01 | 0.003024 | - | 0.010251 | - | 0.021084 | 99.90 |
| vsb_rarefirst | pooled | 0.02 | 0.000071 | - | 0.020252 | - | 0.033706 | 99.75 |
| vsb_rarefirst | pooled | 0.05 | 0.000000 | - | 0.050327 | - | 0.069229 | 99.20 |
| vnwoodknot | per_model | 0.0 | 0.497619 | 0.500000 | 0.013074 | 0.013158 | 0.024127 | 89.33 |
| vnwoodknot | per_model | 0.01 | 0.497619 | - | 0.013074 | 0.013158 | 0.024127 | 89.33 |
| vnwoodknot | per_model | 0.02 | 0.246238 | - | 0.026385 | 0.026316 | 0.035556 | 76.67 |
| vnwoodknot | per_model | 0.05 | 0.058024 | - | 0.052547 | 0.052632 | 0.085714 | 94.42 |
| vnwoodknot | pooled | 0.0 | 0.713262 | - | 0.005130 | - | 0.013333 | 95.00 |
| vnwoodknot | pooled | 0.01 | 0.405381 | - | 0.014328 | - | 0.024762 | 87.25 |
| vnwoodknot | pooled | 0.02 | 0.242381 | - | 0.023518 | - | 0.036825 | 85.65 |
| vnwoodknot | pooled | 0.05 | 0.033357 | - | 0.054278 | - | 0.080000 | 90.08 |

The silent probability above averages per-model indicators; it is NOT the probability that all 21 models are jointly silent.

### Per-variant/seed strict outcomes

Triples are seed42/43/44. All epsilon-specific rows, exact MC intervals, censor/tie counts and actual-threshold percentiles are in the summary CSV.

| Dataset | Rule | Variant | P(silent) | Mean realised FP rate | Actual FP percentile |
|---|---|---|---|---|---|
| vsb_rarefirst | per_model | baseline | 0.5045/0.5000/0.4960 | 0.001026/0.001034/0.001017 | 98.80/25.00/97.90 |
| vsb_rarefirst | per_model | p1_clahe | 0.5020/0.4830/0.4830 | 0.001017/0.001066/0.001048 | 80.97/60.83/89.75 |
| vsb_rarefirst | per_model | p2_illumination | 0.4880/0.4830/0.5020 | 0.001057/0.001061/0.001040 | 97.42/97.38/98.85 |
| vsb_rarefirst | per_model | p3_unsharp | 0.5020/0.4880/0.4830 | 0.001012/0.001032/0.001030 | 97.75/80.30/90.30 |
| vsb_rarefirst | per_model | a1_crop | 0.5020/0.5020/0.4880 | 0.001032/0.001024/0.001069 | 94.83/97.30/89.33 |
| vsb_rarefirst | per_model | a2_colorjitter | 0.4880/0.5020/0.5020 | 0.001051/0.000996/0.000988 | 89.67/99.75/63.52 |
| vsb_rarefirst | per_model | p4_a4_combined | 0.5070/0.5020/0.4830 | 0.001016/0.001028/0.001043 | 90.20/98.92/80.15 |
| vsb_rarefirst | pooled | baseline | 0.9680/0.7595/0.4960 | 0.000072/0.000442/0.000569 | 48.40/37.98/73.20 |
| vsb_rarefirst | pooled | p1_clahe | 0.5020/0.7435/0.7435 | 0.000858/0.000477/0.000291 | 84.03/80.53/85.53 |
| vsb_rarefirst | pooled | p2_illumination | 0.9835/0.4830/0.7435 | 0.000019/0.000942/0.000512 | 99.12/99.00/99.53 |
| vsb_rarefirst | pooled | p3_unsharp | 0.7435/0.8645/0.4830 | 0.000305/0.000153/0.000892 | 86.33/92.38/95.35 |
| vsb_rarefirst | pooled | a1_crop | 0.9645/0.7300/0.4880 | 0.000036/0.000415/0.001065 | 48.23/92.95/89.33 |
| vsb_rarefirst | pooled | a2_colorjitter | 0.4880/0.9280/0.9280 | 0.000952/0.000130/0.000072 | 92.40/97.55/96.40 |
| vsb_rarefirst | pooled | p4_a4_combined | 0.5070/0.9275/0.7475 | 0.000702/0.000073/0.000289 | 97.10/96.38/86.47 |
| vnwoodknot | per_model | baseline | 0.4910/0.4910/0.4910 | 0.013080/0.013033/0.012813 | 82.15/81.88/91.95 |
| vnwoodknot | per_model | p1_clahe | 0.4910/0.5045/0.5040 | 0.013167/0.012660/0.013047 | 81.25/91.58/98.80 |
| vnwoodknot | per_model | p2_illumination | 0.5010/0.5125/0.4975 | 0.013080/0.012813/0.013247 | 81.40/25.62/81.12 |
| vnwoodknot | per_model | p3_unsharp | 0.5010/0.4875/0.5110 | 0.012593/0.013727/0.012920 | 91.78/61.12/63.33 |
| vnwoodknot | per_model | a1_crop | 0.4830/0.4875/0.4910 | 0.013747/0.013540/0.013213 | 24.15/60.95/62.38 |
| vnwoodknot | per_model | a2_colorjitter | 0.4910/0.4910/0.5325 | 0.013147/0.012960/0.012540 | 91.30/91.10/91.17 |
| vnwoodknot | per_model | p4_a4_combined | 0.4990/0.4930/0.4990 | 0.012647/0.013133/0.013447 | 24.95/24.65/24.95 |
| vnwoodknot | pooled | baseline | 0.9940/0.4910/0.7540 | 0.000160/0.011373/0.005260 | 49.70/85.03/93.17 |
| vnwoodknot | pooled | p1_clahe | 0.4910/0.9710/0.7540 | 0.009393/0.000473/0.004093 | 91.00/48.55/84.83 |
| vnwoodknot | pooled | p2_illumination | 0.7595/0.5125/0.8750 | 0.003287/0.007373/0.003200 | 37.98/25.62/43.75 |
| vnwoodknot | pooled | p3_unsharp | 0.5010/0.9375/0.7530 | 0.008360/0.000867/0.004007 | 93.60/96.75/86.10 |
| vnwoodknot | pooled | a1_crop | 0.7295/0.9650/0.4910 | 0.004513/0.000480/0.009840 | 36.48/48.25/67.95 |
| vnwoodknot | pooled | a2_colorjitter | 0.4910/0.4910/0.7635 | 0.008867/0.007400/0.004227 | 98.08/99.28/99.12 |
| vnwoodknot | pooled | p4_a4_combined | 0.4990/0.8775/0.8775 | 0.010827/0.002087/0.001653 | 24.95/43.88/43.88 |

### Valid strict pooled-envelope comparison

| Dataset | Variant | P(all three seeds silent) | Theory | Mean any-seed source FP rate | Theory |
|---|---|---:|---:|---:|---:|
| vsb_rarefirst | baseline | 0.496000 | 0.5 | 0.001012 | 0.001003 |
| vsb_rarefirst | p1_clahe | 0.502000 | 0.5 | 0.001013 | 0.001003 |
| vsb_rarefirst | p2_illumination | 0.483000 | 0.5 | 0.001053 | 0.001003 |
| vsb_rarefirst | p3_unsharp | 0.483000 | 0.5 | 0.001034 | 0.001003 |
| vsb_rarefirst | a1_crop | 0.488000 | 0.5 | 0.001072 | 0.001003 |
| vsb_rarefirst | a2_colorjitter | 0.488000 | 0.5 | 0.001047 | 0.001003 |
| vsb_rarefirst | p4_a4_combined | 0.507000 | 0.5 | 0.001029 | 0.001003 |
| vnwoodknot | baseline | 0.491000 | 0.5 | 0.012907 | 0.013158 |
| vnwoodknot | p1_clahe | 0.491000 | 0.5 | 0.013153 | 0.013158 |
| vnwoodknot | p2_illumination | 0.512500 | 0.5 | 0.012940 | 0.013158 |
| vnwoodknot | p3_unsharp | 0.501000 | 0.5 | 0.013200 | 0.013158 |
| vnwoodknot | a1_crop | 0.491000 | 0.5 | 0.013927 | 0.013158 |
| vnwoodknot | a2_colorjitter | 0.491000 | 0.5 | 0.013087 | 0.013158 |
| vnwoodknot | p4_a4_combined | 0.499000 | 0.5 | 0.012887 | 0.013158 |

### Simultaneous non-silence across 21 pairs

The independence comparator is a Poisson-binomial tail built from each model's empirical marginal failure probability. It is a descriptive counterfactual, not an independence-test p-value.

| Dataset | Rule | epsilon | Draws with >=15 non-silent /2000 | Probability | CP95 Monte Carlo interval | Independent-marginal comparator | Actual non-silent /21 | Actual count percentile |
|---|---|---:|---:|---:|---|---:|---:|---:|
| vsb_rarefirst | per_model | 0.0 | 521 | 0.260500 | [0.241377, 0.280328] | 0.043372 | 20 | 97.20 |
| vsb_rarefirst | per_model | 0.01 | 2000 | 1.000000 | [0.998157, 1.000000] | 1.000000 | 21 | 50.90 |
| vsb_rarefirst | per_model | 0.02 | 2000 | 1.000000 | [0.998157, 1.000000] | 1.000000 | 21 | 50.00 |
| vsb_rarefirst | per_model | 0.05 | 2000 | 1.000000 | [0.998157, 1.000000] | 1.000000 | 21 | 50.00 |
| vsb_rarefirst | pooled | 0.0 | 140 | 0.070000 | [0.059205, 0.082075] | 0.000003 | 18 | 98.72 |
| vsb_rarefirst | pooled | 0.01 | 2000 | 1.000000 | [0.998157, 1.000000] | 1.000000 | 21 | 52.27 |
| vsb_rarefirst | pooled | 0.02 | 2000 | 1.000000 | [0.998157, 1.000000] | 1.000000 | 21 | 50.08 |
| vsb_rarefirst | pooled | 0.05 | 2000 | 1.000000 | [0.998157, 1.000000] | 1.000000 | 21 | 50.00 |
| vnwoodknot | per_model | 0.0 | 396 | 0.198000 | [0.180738, 0.216152] | 0.041023 | 16 | 90.92 |
| vnwoodknot | per_model | 0.01 | 396 | 0.198000 | [0.180738, 0.216152] | 0.041023 | 16 | 90.92 |
| vnwoodknot | per_model | 0.02 | 1321 | 0.660500 | [0.639273, 0.681255] | 0.756852 | 18 | 65.83 |
| vnwoodknot | per_model | 0.05 | 1978 | 0.989000 | [0.983393, 0.993094] | 0.999876 | 21 | 75.67 |
| vnwoodknot | pooled | 0.0 | 44 | 0.022000 | [0.016030, 0.029422] | 0.000006 | 11 | 86.67 |
| vnwoodknot | pooled | 0.01 | 727 | 0.363500 | [0.342382, 0.385019] | 0.166604 | 16 | 76.67 |
| vnwoodknot | pooled | 0.02 | 1351 | 0.675500 | [0.654485, 0.695999] | 0.783406 | 18 | 64.65 |
| vnwoodknot | pooled | 0.05 | 1991 | 0.995500 | [0.991475, 0.997940] | 0.999998 | 21 | 67.10 |

### Exact permutation p-values for every Step 3 Spearman coefficient

All 5,040 permutations of the seven variant labels are enumerated. Average ranks handle ties; integer half-rank dot products count |rho_perm| >= |rho_observed| exactly, without a floating tolerance or Monte Carlo plus-one correction. P-values are unadjusted across 24 correlated comparisons. This tests a label-alignment null, not a causal hypothesis about preprocessing; nested thresholds and unchanged per-model VN thresholds at epsilon=.01 can force high correlations by construction.

| Dataset | Rule | Method | epsilon | rho | Two-sided exact p | Extreme /5040 |
|---|---|---|---:|---:|---:|---:|
| vnwoodknot | pooled | grid05 | 0.01 | 0.178571429 | 0.713095238 | 3594 |
| vnwoodknot | pooled | grid05 | 0.02 | 0.178571429 | 0.713095238 | 3594 |
| vsb_rarefirst | pooled | grid05 | 0.01 | 0.535714286 | 0.235714286 | 1188 |
| vsb_rarefirst | pooled | grid05 | 0.02 | 0.428571429 | 0.353571429 | 1782 |
| vnwoodknot | per_model | grid05 | 0.01 | 1.000000000 | 0.000396825 | 2 |
| vnwoodknot | per_model | grid05 | 0.02 | 0.250000000 | 0.594841270 | 2998 |
| vsb_rarefirst | per_model | grid05 | 0.01 | 0.000000000 | 1.000000000 | 5040 |
| vsb_rarefirst | per_model | grid05 | 0.02 | 0.000000000 | 1.000000000 | 5040 |
| vnwoodknot | pooled | grid01 | 0.01 | 0.214285714 | 0.661507937 | 3334 |
| vnwoodknot | pooled | grid01 | 0.02 | 0.214285714 | 0.661507937 | 3334 |
| vsb_rarefirst | pooled | grid01 | 0.01 | 0.392857143 | 0.395634921 | 1994 |
| vsb_rarefirst | pooled | grid01 | 0.02 | 0.214285714 | 0.661507937 | 3334 |
| vnwoodknot | per_model | grid01 | 0.01 | 1.000000000 | 0.000396825 | 2 |
| vnwoodknot | per_model | grid01 | 0.02 | 0.250000000 | 0.594841270 | 2998 |
| vsb_rarefirst | per_model | grid01 | 0.01 | 0.142857143 | 0.782539683 | 3944 |
| vsb_rarefirst | per_model | grid01 | 0.02 | 0.357142857 | 0.444444444 | 2240 |
| vnwoodknot | pooled | exact | 0.01 | 0.392857143 | 0.395634921 | 1994 |
| vnwoodknot | pooled | exact | 0.02 | 0.214285714 | 0.661507937 | 3334 |
| vsb_rarefirst | pooled | exact | 0.01 | 0.142857143 | 0.782539683 | 3944 |
| vsb_rarefirst | pooled | exact | 0.02 | 0.250000000 | 0.594841270 | 2998 |
| vnwoodknot | per_model | exact | 0.01 | 1.000000000 | 0.000396825 | 2 |
| vnwoodknot | per_model | exact | 0.02 | 0.464285714 | 0.302380952 | 1524 |
| vsb_rarefirst | per_model | exact | 0.01 | 0.214285714 | 0.661507937 | 3334 |
| vsb_rarefirst | per_model | exact | 0.02 | 0.321428571 | 0.497619048 | 2508 |

### Reproduction and integrity

`PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 analysis/revision/step11_repartition_check.py --rng-seed 20261123`
Run this after Steps 0-10; rerunning the earlier report generator replaces REPORT.md, so rerun Step 11 afterward to append this section again. Existing report content before this section is preserved byte-for-byte.
90 input/code files were hashed before use and rechecked unchanged. No frozen export, existing Step 0-10 CSV, data, checkpoint, or provenance was modified.
<!-- STEP11 REPARTITION END -->


<!-- STEP12 CLEAN SET SIZE BEGIN -->
## Step 12 - Clean-set size under random re-partitions

Partition RNG: PCG64 seed **20261123**, exactly the same 2,000 balanced partitions and VSB-then-VN order as Step 11. Subsample RNG: a SEPARATE PCG64 stream, seed **20261212**. Subsampling never consumes the partition RNG.
One subset without replacement is drawn per size and partition, shared across all 21 model pairs and all four epsilons. Subsets at different sizes are not forced to be nested. At the full-half size the whole selection half is used, without a subsample RNG call. The complete complementary half is always the test batch: m=996 VSB sources or m=75 VN images.
Only VSB strict-clean source maxima enter this analysis; no rare-first empty tiles are used. Thresholds are obtained by IMPORTING the existing select_maxima(..., method='exact') function. No AP routine, model or inference path is changed.

### Required distinction: latent PAC risk versus realised batch rate

Let U=F(T). Under continuous exchangeable scores, U~Beta(n+1-k,k), but the true exceedance probability is Q=1-U~Beta(k,n+1-k), k=floor(epsilon*n)+1. Thus P(Q>alpha)=BetaSF(alpha;k,n+1-k)=BetaCDF(1-alpha;n+1-k,k). Taking the upper tail at alpha of Beta(n+1-k,k) would reverse the quantity.
The empirical event in this task is instead Y/m>alpha on a FINITE held-out batch. Its continuous-score random-rank predictive reference is Y~BetaBinomial(m,k,n+1-k), evaluated as P[Y>floor(alpha*m)]. Even with perfect order-statistic calibration these two tail probabilities need not be equal. The figure and CSV show BOTH, rather than treating their difference as a failed PAC guarantee.
Mean realised FP has the same reference k/(n+1). Floor censoring and tied cutoffs are recorded; the continuous-score equality can become conservative. Exact cutoffs below 0.001 remain labelled <=0.001 (export floor). For i.i.d. calibration units, the strict k=1 PAC bound remains distribution-free/conservative with atoms. A deployment-level interpretation also requires a fixed model and an appropriate exchangeable calibration sample; this is not established for the original VN split, which also served checkpoint selection.
The randomization results are conditional on the frozen score pools, not independent new datasets. Probabilities average model-specific events, not the event that the 21-model mean exceeds alpha. Models share partition/test units: they are not independent trials. Threshold median/95% ranges are descriptive mixtures across draws and models, NOT confidence intervals. Only per-model Monte Carlo CP intervals are used in the coverage diagnostic.

### Strict criterion: all-model means, 1% exceedance tails and thresholds

Source: `step12_figure_ready.csv`, scope=all_pairs, eps=0, alpha=.01. Threshold entries are median [2.5%,97.5%].

| Dataset | n | Mean FP | k/(n+1) | Empirical P(batch FP>1%) | Beta-binomial batch reference | Latent PAC tail | Threshold distribution | Censored fraction |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| vsb_rarefirst | 25 | 0.037575 | 0.038462 | 0.769929 | 0.779565 | 0.777821 | 0.6104 [0.3106,0.7771] | 0.0000 |
| vsb_rarefirst | 50 | 0.019090 | 0.019608 | 0.600500 | 0.611410 | 0.605006 | 0.6636 [0.4661,0.7869] | 0.0000 |
| vsb_rarefirst | 75 | 0.012964 | 0.013158 | 0.478929 | 0.482299 | 0.470587 | 0.6897 [0.5262,0.7903] | 0.0000 |
| vsb_rarefirst | 100 | 0.009737 | 0.009901 | 0.376548 | 0.382549 | 0.366032 | 0.7033 [0.5621,0.7926] | 0.0000 |
| vsb_rarefirst | 150 | 0.006671 | 0.006623 | 0.246095 | 0.244435 | 0.221452 | 0.7231 [0.5983,0.8012] | 0.0000 |
| vsb_rarefirst | 200 | 0.005072 | 0.004975 | 0.164452 | 0.159214 | 0.133980 | 0.7340 [0.6233,0.8084] | 0.0000 |
| vsb_rarefirst | 300 | 0.003361 | 0.003322 | 0.074571 | 0.071117 | 0.049041 | 0.7536 [0.6510,0.8154] | 0.0000 |
| vsb_rarefirst | 400 | 0.002579 | 0.002494 | 0.035262 | 0.033735 | 0.017951 | 0.7598 [0.6720,0.8164] | 0.0000 |
| vsb_rarefirst | 600 | 0.001690 | 0.001664 | 0.008095 | 0.008807 | 0.002405 | 0.7734 [0.6960,0.8175] | 0.0000 |
| vsb_rarefirst | 800 | 0.001261 | 0.001248 | 0.002405 | 0.002696 | 0.000322 | 0.7789 [0.7096,0.8175] | 0.0000 |
| vsb_rarefirst | 996 | 0.001033 | 0.001003 | 0.000857 | 0.000955 | 0.000045 | 0.7831 [0.7147,0.8175] | 0.0000 |
| vnwoodknot | 10 | 0.075367 | 0.090909 | 0.881095 | 0.882353 | 0.904382 | 0.0044 [<=0.001 (floor),0.1434] | 0.1850 |
| vnwoodknot | 25 | 0.038390 | 0.038462 | 0.754762 | 0.750000 | 0.777821 | 0.0138 [0.0012,0.2933] | 0.0175 |
| vnwoodknot | 50 | 0.019458 | 0.019608 | 0.599571 | 0.600000 | 0.605006 | 0.0396 [0.0042,0.4478] | 0.0003 |
| vnwoodknot | 75 | 0.013074 | 0.013158 | 0.502381 | 0.500000 | 0.470587 | 0.0507 [0.0074,0.4478] | 0.0000 |

### Nonzero tolerances at the full selection-half size

| Dataset | eps | n | Empirical mean FP | Theory mean | Empirical P(batch FP>1%) | Batch reference | Latent PAC tail |
|---|---:|---:|---:|---:|---:|---:|---:|
| vsb_rarefirst | 0.01 | 996 | 0.010084 | 0.010030 | 0.504310 | 0.500000 | 0.462338 |
| vsb_rarefirst | 0.02 | 996 | 0.020080 | 0.020060 | 0.969952 | 0.970221 | 0.996853 |
| vsb_rarefirst | 0.05 | 996 | 0.050074 | 0.050150 | 1.000000 | 1.000000 | 1.000000 |
| vnwoodknot | 0.01 | 75 | 0.013074 | 0.013158 | 0.502381 | 0.500000 | 0.470587 |
| vnwoodknot | 0.02 | 75 | 0.026385 | 0.026316 | 0.753762 | 0.751678 | 0.827092 |
| vnwoodknot | 0.05 | 75 | 0.052547 | 0.052632 | 0.941976 | 0.940008 | 0.993080 |

### Minimum clean sample sizes at strict k=1 and delta=.05

The latent true-rate guarantee requires n>=ceil(log(.05)/log(1-alpha)): **299,149,59** for alpha=.01,.02,.05 respectively. These are not finite-test-batch tail guarantees.

| Dataset | alpha | Minimum n: true-rate PAC | First tested n satisfying PAC | Minimum n: realised-batch tail | First tested n satisfying batch tail | Empirical batch tail at first PAC grid n | Correct batch reference there |
|---|---:|---:|---|---:|---|---|---|
| vsb_rarefirst | 0.01 | 299 | 300 | 347 | 400 | 0.074571 | 0.071117 |
| vsb_rarefirst | 0.02 | 149 | 150 | 160 | 200 | 0.063048 | 0.058954 |
| vsb_rarefirst | 0.05 | 59 | 75 | 60 | 75 | 0.023143 | 0.024258 |
| vnwoodknot | 0.01 | 299 | not available | 1425 | not available | not available | not available |
| vnwoodknot | 0.02 | 149 | not available | 259 | not available | not available | not available |
| vnwoodknot | 0.05 | 59 | 75 | 82 | not available | 0.057119 | 0.059992 |

VN has at most 75 selection images: the 1% and 2% true-risk PAC sample sizes are unavailable. A 5% true-risk guarantee is attainable in principle (n=59; first tested n=75), but m=75 gives a different realised-rate tail. In particular its strict realised P(batch FP>5%) reference at n=75 is about 6%, not the latent PAC tail near 2.1%. This is finite-batch variability, not a contradiction of the PAC statement.
All n/epsilon/alpha combinations and the seven separate variant aggregates are in the figure-ready CSV. The sample-size CSV also reports the empirical first grid crossing and the per-model CP coverage diagnostic; an empirical crossing is descriptive, not a guarantee. A particular model's CP interval can miss its reference by Monte Carlo chance, and the 21 coverage indicators are correlated.

### Draft vector figure and replacement interpretation

`step12_clean_set_size.pdf` has two panels per dataset: mean realised FP with k/(n+1), and P(realised FP>1%) with the finite-batch beta-binomial reference plus the latent PAC curve. Solid markers are empirical; dashed curves are the mean/predictive reference; dotted curves are latent PAC. Axes are logarithmic; thresholds' median and 95% ranges remain in CSV rather than being misrepresented as confidence bands.
This replaces the fixed-one-half analysis of Fig.6/Step7 for clean-set-size interpretation. It measures realised alarms on a disjoint batch for every random partition and every subset size. It supports sample-size statements only after specifying whether the target concerns the latent false-alarm probability or a noisy finite-batch rate. It does not certify a new deployment population or establish physical-board independence on VN.

### Reproduction and integrity

`PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 analysis/revision/step12_clean_set_size.py`
20000 protocol checks passed: partition hashes match Step11 at every draw; all full-half outcomes and thresholds match Step11 for every epsilon/model. 90 input/code files were rechecked unchanged. Existing Step0-11 CSVs and all frozen data/provenance are untouched.
A separate `--figure-only` mode regenerates the PDF/preview from the new CSV without re-running calculations or appending another report section.
<!-- STEP12 CLEAN SET SIZE END -->


<!-- STEP13 FASTERRCNN BEGIN -->
## Step 13 - Faster R-CNN operating points and re-partitions

All 18 restored G3 prediction files matched the frozen SHA-256 manifest. The 36 archived pooled grid05 operating points reproduced, including **3/9** strict test-FP pairs and **2/3** single-binding variants.

VNWoodKnot has 75 clean validation images and 75 clean test images. The threshold selector and Clopper-Pearson calculation come from the revision analysis. Faster R-CNN uses the evaluator already used in Step 10. It performs confidence-greedy class-aware matching at IoU 0.5 on defective images and integrates the precision envelope over observed recall increments. Its AP integration differs from Ultralytics. Interpret the AP deltas within the Faster R-CNN block.

### Strict validation-selected points on the original split

| Method | Rule | Silent on test | Test-FP pairs |
|---|---|---:|---:|
| grid05 | per_model | 6/9 | 3/9 |
| grid05 | pooled | 6/9 | 3/9 |
| grid01 | per_model | 5/9 | 4/9 |
| grid01 | pooled | 6/9 | 3/9 |
| exact | per_model | 5/9 | 4/9 |
| exact | pooled | 6/9 | 3/9 |

### Held-out strict exact differences from Faster R-CNN Baseline

| Rule | Variant | Delta micro recall | Delta macro AP50 | Delta clean FP rate |
|---|---|---:|---:|---:|
| per_model | baseline | +0.0000 | +0.0000 | +0.0000 |
| per_model | a1_crop | -0.1828 | -0.2149 | -0.0044 |
| per_model | a2_colorjitter | -0.0301 | -0.0157 | -0.0133 |
| pooled | baseline | +0.0000 | +0.0000 | +0.0000 |
| pooled | a1_crop | -0.1892 | -0.2208 | +0.0044 |
| pooled | a2_colorjitter | -0.0387 | -0.0270 | -0.0044 |

### Strict exact re-partition outcomes

| Rule and unit | Empirical P(silent) | Theory P(silent) | Mean test FP rate | Theory mean | Actual FP percentile |
|---|---:|---:|---:|---:|---:|
| per_model pair average | 0.5028 | 0.5000 | 0.012541 | 0.013158 | 32.30 |
| pooled pair average | 0.6549 |  | 0.006471 |  | 43.12 |
| Pooled any-seed image envelope | 0.5053 | 0.5000 | 0.013136 | 0.013158 | 42.02 |

All 2,000 balanced VN partitions match the Step 11 hashes in order (PCG64 seed 20261123). Each partition is shared across all nine pairs. Actual-split percentiles use midranks and the same exact rule as the simulations.

The per-model reference assumes exchangeable continuous scores and gives strict silence probability 0.5 and mean FP rate k/(n+1). For pooled strict selection, those references apply to the maximum over the three seeds for each image. The pooled per-seed rates and pooled relaxed rules have no simple independent-order-statistic reference. These results describe random partitions of the available clean image pool.

Val-versus-test Spearman coefficients for recall and AP50 appear in step13_operating.csv. Each uses three variants and is descriptive. Six possible permutations give a resolution of 1/6.
<!-- STEP13 FASTERRCNN END -->
