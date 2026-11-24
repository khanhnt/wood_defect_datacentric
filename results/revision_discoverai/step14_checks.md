# Step 14 — Threshold and order-statistic audit

Paths are relative to the repository root. The audit reads frozen exports and training records.

## 1. PASS — Inclusive flag convention

All four code paths flag a unit at **score >= tau**, including exact equality. The exact threshold uses the next float32 value above its controlling boundary, subject to the 0.001 export floor.

| Path | Evidence |
| --- | --- |
| analysis/revision/run_offline_revision.py:84–105,251,422 | Exact selector, validation counts and test flags use the inclusive comparison. |
| analysis/revision/step11_repartition_check.py:138–155 | Validation and test flags both use >=. |
| analysis/revision/step13_fasterrcnn.py:86–113 and scripts/threshold_analysis.py:154–157 | The imported evaluator and count reconciliation both use >=. |
| analysis/analyze_generation.py:406,415,512 | Sweep and locked-test flags use >=. Detection retention also uses >= at line 308. |

## 2. PASS — Censoring and strict equality (102 model/split records)

Found **0** exact unit equalities at the applied strict thresholds across both rules and both splits. **0** strict validation thresholds were censored at the floor, counting each rule and seed. **0** exported unit maxima equal the literal 0.001 floor.

The score loader stores 0 for a unit with no exported detection. This is the censored category. Literal 0.001 and exact tau equalities are counted separately with unrounded scores. Boundary equalities count the pre-nextafter controlling score, including the expected maximum on validation. VSB board maxima cover exactly three tiles per source (analysis/offline_audit_analysis.py:223–245). The stratified counts reconcile to the saved operating tables.

| Detector/dataset | Split | Censored/units | Censored fraction | =0.001 |
| --- | --- | --- | --- | --- |
| YOLO VN | val | 1346/1575 | 85.46% | 0 |
| YOLO VN | test | 1295/1575 | 82.22% | 0 |
| YOLO VSB | val | 4746/20916 | 22.69% | 0 |
| YOLO VSB | test | 5008/20916 | 23.94% | 0 |
| FRCNN VN | val | 583/675 | 86.37% | 0 |
| FRCNN VN | test | 599/675 | 88.74% | 0 |

| Detector/dataset | Variant | Seed | Split | N | Censored | Censored fraction | =0.001 | Individual exact tau | =individual tau | =individual boundary | Pooled exact tau | =pooled tau | =pooled boundary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO VN | baseline | 42 | val | 75 | 65 | 86.67% | 0 | 0.008825639262795448 | 0 | 1 | 0.06816092878580093 | 0 | 0 |
| YOLO VN | baseline | 42 | test | 75 | 66 | 88.00% | 0 | 0.008825639262795448 | 0 | 0 | 0.06816092878580093 | 0 | 0 |
| YOLO VN | baseline | 43 | val | 75 | 66 | 88.00% | 0 | 0.06816092878580093 | 0 | 1 | 0.06816092878580093 | 0 | 1 |
| YOLO VN | baseline | 43 | test | 75 | 62 | 82.67% | 0 | 0.06816092878580093 | 0 | 0 | 0.06816092878580093 | 0 | 0 |
| YOLO VN | baseline | 44 | val | 75 | 66 | 88.00% | 0 | 0.027152223512530327 | 0 | 1 | 0.06816092878580093 | 0 | 0 |
| YOLO VN | baseline | 44 | test | 75 | 67 | 89.33% | 0 | 0.027152223512530327 | 0 | 0 | 0.06816092878580093 | 0 | 0 |
| YOLO VN | p1_clahe | 42 | val | 75 | 68 | 90.67% | 0 | 0.0846613273024559 | 0 | 1 | 0.0846613273024559 | 0 | 1 |
| YOLO VN | p1_clahe | 42 | test | 75 | 60 | 80.00% | 0 | 0.0846613273024559 | 0 | 0 | 0.0846613273024559 | 0 | 0 |
| YOLO VN | p1_clahe | 43 | val | 75 | 69 | 92.00% | 0 | 0.015256105922162533 | 0 | 1 | 0.0846613273024559 | 0 | 0 |
| YOLO VN | p1_clahe | 43 | test | 75 | 65 | 86.67% | 0 | 0.015256105922162533 | 0 | 0 | 0.0846613273024559 | 0 | 0 |
| YOLO VN | p1_clahe | 44 | val | 75 | 66 | 88.00% | 0 | 0.008633140474557877 | 0 | 1 | 0.0846613273024559 | 0 | 0 |
| YOLO VN | p1_clahe | 44 | test | 75 | 62 | 82.67% | 0 | 0.008633140474557877 | 0 | 0 | 0.0846613273024559 | 0 | 0 |
| YOLO VN | p2_illumination | 42 | val | 75 | 67 | 89.33% | 0 | 0.008940976113080978 | 0 | 1 | 0.14339317381381989 | 0 | 0 |
| YOLO VN | p2_illumination | 42 | test | 75 | 65 | 86.67% | 0 | 0.008940976113080978 | 0 | 0 | 0.14339317381381989 | 0 | 0 |
| YOLO VN | p2_illumination | 43 | val | 75 | 69 | 92.00% | 0 | 0.14339317381381989 | 0 | 1 | 0.14339317381381989 | 0 | 1 |
| YOLO VN | p2_illumination | 43 | test | 75 | 64 | 85.33% | 0 | 0.14339317381381989 | 0 | 0 | 0.14339317381381989 | 0 | 0 |
| YOLO VN | p2_illumination | 44 | val | 75 | 60 | 80.00% | 0 | 0.03593938797712326 | 0 | 1 | 0.14339317381381989 | 0 | 0 |
| YOLO VN | p2_illumination | 44 | test | 75 | 61 | 81.33% | 0 | 0.03593938797712326 | 0 | 0 | 0.14339317381381989 | 0 | 0 |
| YOLO VN | p3_unsharp | 42 | val | 75 | 61 | 81.33% | 0 | 0.013769050128757954 | 0 | 1 | 0.03645193576812744 | 0 | 0 |
| YOLO VN | p3_unsharp | 42 | test | 75 | 58 | 77.33% | 0 | 0.013769050128757954 | 0 | 0 | 0.03645193576812744 | 0 | 0 |
| YOLO VN | p3_unsharp | 43 | val | 75 | 58 | 77.33% | 0 | 0.02737378515303135 | 0 | 1 | 0.03645193576812744 | 0 | 0 |
| YOLO VN | p3_unsharp | 43 | test | 75 | 63 | 84.00% | 0 | 0.02737378515303135 | 0 | 0 | 0.03645193576812744 | 0 | 0 |
| YOLO VN | p3_unsharp | 44 | val | 75 | 66 | 88.00% | 0 | 0.03645193576812744 | 0 | 1 | 0.03645193576812744 | 0 | 1 |
| YOLO VN | p3_unsharp | 44 | test | 75 | 62 | 82.67% | 0 | 0.03645193576812744 | 0 | 0 | 0.03645193576812744 | 0 | 0 |
| YOLO VN | a1_crop | 42 | val | 75 | 65 | 86.67% | 0 | 0.20570838451385498 | 0 | 1 | 0.20570838451385498 | 0 | 1 |
| YOLO VN | a1_crop | 42 | test | 75 | 57 | 76.00% | 0 | 0.20570838451385498 | 0 | 0 | 0.20570838451385498 | 0 | 0 |
| YOLO VN | a1_crop | 43 | val | 75 | 63 | 84.00% | 0 | 0.0379430390894413 | 0 | 1 | 0.20570838451385498 | 0 | 0 |
| YOLO VN | a1_crop | 43 | test | 75 | 66 | 88.00% | 0 | 0.0379430390894413 | 0 | 0 | 0.20570838451385498 | 0 | 0 |
| YOLO VN | a1_crop | 44 | val | 75 | 47 | 62.67% | 0 | 0.1169264018535614 | 0 | 1 | 0.20570838451385498 | 0 | 0 |
| YOLO VN | a1_crop | 44 | test | 75 | 48 | 64.00% | 0 | 0.1169264018535614 | 0 | 0 | 0.20570838451385498 | 0 | 0 |
| YOLO VN | a2_colorjitter | 42 | val | 75 | 68 | 90.67% | 0 | 0.011904013343155384 | 0 | 1 | 0.011904013343155384 | 0 | 1 |
| YOLO VN | a2_colorjitter | 42 | test | 75 | 64 | 85.33% | 0 | 0.011904013343155384 | 0 | 0 | 0.011904013343155384 | 0 | 0 |
| YOLO VN | a2_colorjitter | 43 | val | 75 | 67 | 89.33% | 0 | 0.007230675779283047 | 0 | 1 | 0.011904013343155384 | 0 | 0 |
| YOLO VN | a2_colorjitter | 43 | test | 75 | 65 | 86.67% | 0 | 0.007230675779283047 | 0 | 0 | 0.011904013343155384 | 0 | 0 |
| YOLO VN | a2_colorjitter | 44 | val | 75 | 69 | 92.00% | 0 | 0.010689794085919857 | 0 | 1 | 0.011904013343155384 | 0 | 0 |
| YOLO VN | a2_colorjitter | 44 | test | 75 | 61 | 81.33% | 0 | 0.010689794085919857 | 0 | 0 | 0.011904013343155384 | 0 | 0 |
| YOLO VN | p4_a4_combined | 42 | val | 75 | 58 | 77.33% | 0 | 0.6696609258651733 | 0 | 1 | 0.6696609258651733 | 0 | 1 |
| YOLO VN | p4_a4_combined | 42 | test | 75 | 56 | 74.67% | 0 | 0.6696609258651733 | 0 | 0 | 0.6696609258651733 | 0 | 0 |
| YOLO VN | p4_a4_combined | 43 | val | 75 | 70 | 93.33% | 0 | 0.050679877400398254 | 0 | 1 | 0.6696609258651733 | 0 | 0 |
| YOLO VN | p4_a4_combined | 43 | test | 75 | 61 | 81.33% | 0 | 0.050679877400398254 | 0 | 0 | 0.6696609258651733 | 0 | 0 |
| YOLO VN | p4_a4_combined | 44 | val | 75 | 58 | 77.33% | 0 | 0.046850573271512985 | 0 | 1 | 0.6696609258651733 | 0 | 0 |
| YOLO VN | p4_a4_combined | 44 | test | 75 | 62 | 82.67% | 0 | 0.046850573271512985 | 0 | 0 | 0.6696609258651733 | 0 | 0 |
| YOLO VSB | baseline | 42 | val | 996 | 263 | 26.41% | 0 | 0.7192882299423218 | 0 | 1 | 0.801190972328186 | 0 | 0 |
| YOLO VSB | baseline | 42 | test | 996 | 314 | 31.53% | 0 | 0.7192882299423218 | 0 | 0 | 0.801190972328186 | 0 | 0 |
| YOLO VSB | baseline | 43 | val | 996 | 297 | 29.82% | 0 | 0.801190972328186 | 0 | 1 | 0.801190972328186 | 0 | 1 |
| YOLO VSB | baseline | 43 | test | 996 | 324 | 32.53% | 0 | 0.801190972328186 | 0 | 0 | 0.801190972328186 | 0 | 0 |
| YOLO VSB | baseline | 44 | val | 996 | 240 | 24.10% | 0 | 0.7576128840446472 | 0 | 1 | 0.801190972328186 | 0 | 0 |
| YOLO VSB | baseline | 44 | test | 996 | 285 | 28.61% | 0 | 0.7576128840446472 | 0 | 0 | 0.801190972328186 | 0 | 0 |
| YOLO VSB | p1_clahe | 42 | val | 996 | 258 | 25.90% | 0 | 0.7643076777458191 | 0 | 1 | 0.7758553624153137 | 0 | 0 |
| YOLO VSB | p1_clahe | 42 | test | 996 | 280 | 28.11% | 0 | 0.7643076777458191 | 0 | 0 | 0.7758553624153137 | 0 | 0 |
| YOLO VSB | p1_clahe | 43 | val | 996 | 231 | 23.19% | 0 | 0.7758553624153137 | 0 | 1 | 0.7758553624153137 | 0 | 1 |
| YOLO VSB | p1_clahe | 43 | test | 996 | 259 | 26.00% | 0 | 0.7758553624153137 | 0 | 0 | 0.7758553624153137 | 0 | 0 |
| YOLO VSB | p1_clahe | 44 | val | 996 | 206 | 20.68% | 0 | 0.7406747937202454 | 0 | 1 | 0.7758553624153137 | 0 | 0 |
| YOLO VSB | p1_clahe | 44 | test | 996 | 201 | 20.18% | 0 | 0.7406747937202454 | 0 | 0 | 0.7758553624153137 | 0 | 0 |
| YOLO VSB | p2_illumination | 42 | val | 996 | 262 | 26.31% | 0 | 0.704470694065094 | 0 | 1 | 0.743589460849762 | 0 | 0 |
| YOLO VSB | p2_illumination | 42 | test | 996 | 256 | 25.70% | 0 | 0.704470694065094 | 0 | 0 | 0.743589460849762 | 0 | 0 |
| YOLO VSB | p2_illumination | 43 | val | 996 | 300 | 30.12% | 0 | 0.743589460849762 | 0 | 1 | 0.743589460849762 | 0 | 1 |
| YOLO VSB | p2_illumination | 43 | test | 996 | 328 | 32.93% | 0 | 0.743589460849762 | 0 | 0 | 0.743589460849762 | 0 | 0 |
| YOLO VSB | p2_illumination | 44 | val | 996 | 342 | 34.34% | 0 | 0.7382097244262695 | 0 | 1 | 0.743589460849762 | 0 | 0 |
| YOLO VSB | p2_illumination | 44 | test | 996 | 338 | 33.94% | 0 | 0.7382097244262695 | 0 | 0 | 0.743589460849762 | 0 | 0 |
| YOLO VSB | p3_unsharp | 42 | val | 996 | 292 | 29.32% | 0 | 0.7308170199394226 | 0 | 1 | 0.7714301347732544 | 0 | 0 |
| YOLO VSB | p3_unsharp | 42 | test | 996 | 309 | 31.02% | 0 | 0.7308170199394226 | 0 | 0 | 0.7714301347732544 | 0 | 0 |
| YOLO VSB | p3_unsharp | 43 | val | 996 | 249 | 25.00% | 0 | 0.724338710308075 | 0 | 1 | 0.7714301347732544 | 0 | 0 |
| YOLO VSB | p3_unsharp | 43 | test | 996 | 293 | 29.42% | 0 | 0.724338710308075 | 0 | 0 | 0.7714301347732544 | 0 | 0 |
| YOLO VSB | p3_unsharp | 44 | val | 996 | 273 | 27.41% | 0 | 0.7714301347732544 | 0 | 1 | 0.7714301347732544 | 0 | 1 |
| YOLO VSB | p3_unsharp | 44 | test | 996 | 261 | 26.20% | 0 | 0.7714301347732544 | 0 | 0 | 0.7714301347732544 | 0 | 0 |
| YOLO VSB | a1_crop | 42 | val | 996 | 52 | 5.22% | 0 | 0.7260427474975586 | 0 | 1 | 0.7844529151916504 | 0 | 0 |
| YOLO VSB | a1_crop | 42 | test | 996 | 56 | 5.62% | 0 | 0.7260427474975586 | 0 | 0 | 0.7844529151916504 | 0 | 0 |
| YOLO VSB | a1_crop | 43 | val | 996 | 206 | 20.68% | 0 | 0.7586827874183655 | 0 | 1 | 0.7844529151916504 | 0 | 0 |
| YOLO VSB | a1_crop | 43 | test | 996 | 217 | 21.79% | 0 | 0.7586827874183655 | 0 | 0 | 0.7844529151916504 | 0 | 0 |
| YOLO VSB | a1_crop | 44 | val | 996 | 136 | 13.65% | 0 | 0.7844529151916504 | 0 | 1 | 0.7844529151916504 | 0 | 1 |
| YOLO VSB | a1_crop | 44 | test | 996 | 147 | 14.76% | 0 | 0.7844529151916504 | 0 | 0 | 0.7844529151916504 | 0 | 0 |
| YOLO VSB | a2_colorjitter | 42 | val | 996 | 325 | 32.63% | 0 | 0.7652139067649841 | 0 | 1 | 0.7652139067649841 | 0 | 1 |
| YOLO VSB | a2_colorjitter | 42 | test | 996 | 339 | 34.04% | 0 | 0.7652139067649841 | 0 | 0 | 0.7652139067649841 | 0 | 0 |
| YOLO VSB | a2_colorjitter | 43 | val | 996 | 294 | 29.52% | 0 | 0.7128549814224243 | 0 | 1 | 0.7652139067649841 | 0 | 0 |
| YOLO VSB | a2_colorjitter | 43 | test | 996 | 286 | 28.71% | 0 | 0.7128549814224243 | 0 | 0 | 0.7652139067649841 | 0 | 0 |
| YOLO VSB | a2_colorjitter | 44 | val | 996 | 306 | 30.72% | 0 | 0.7147263884544373 | 0 | 1 | 0.7652139067649841 | 0 | 0 |
| YOLO VSB | a2_colorjitter | 44 | test | 996 | 302 | 30.32% | 0 | 0.7147263884544373 | 0 | 0 | 0.7652139067649841 | 0 | 0 |
| YOLO VSB | p4_a4_combined | 42 | val | 996 | 55 | 5.52% | 0 | 0.7794034481048584 | 0 | 1 | 0.7794034481048584 | 0 | 1 |
| YOLO VSB | p4_a4_combined | 42 | test | 996 | 62 | 6.22% | 0 | 0.7794034481048584 | 0 | 0 | 0.7794034481048584 | 0 | 0 |
| YOLO VSB | p4_a4_combined | 43 | val | 996 | 27 | 2.71% | 0 | 0.7390534281730652 | 0 | 1 | 0.7794034481048584 | 0 | 0 |
| YOLO VSB | p4_a4_combined | 43 | test | 996 | 32 | 3.21% | 0 | 0.7390534281730652 | 0 | 0 | 0.7794034481048584 | 0 | 0 |
| YOLO VSB | p4_a4_combined | 44 | val | 996 | 132 | 13.25% | 0 | 0.7759268283843994 | 0 | 1 | 0.7794034481048584 | 0 | 0 |
| YOLO VSB | p4_a4_combined | 44 | test | 996 | 119 | 11.95% | 0 | 0.7759268283843994 | 0 | 0 | 0.7794034481048584 | 0 | 0 |
| FRCNN VN | baseline | 42 | val | 75 | 68 | 90.67% | 0 | 0.6575629711151123 | 0 | 1 | 0.7109871506690979 | 0 | 0 |
| FRCNN VN | baseline | 42 | test | 75 | 70 | 93.33% | 0 | 0.6575629711151123 | 0 | 0 | 0.7109871506690979 | 0 | 0 |
| FRCNN VN | baseline | 43 | val | 75 | 43 | 57.33% | 0 | 0.7109871506690979 | 0 | 1 | 0.7109871506690979 | 0 | 1 |
| FRCNN VN | baseline | 43 | test | 75 | 48 | 64.00% | 0 | 0.7109871506690979 | 0 | 0 | 0.7109871506690979 | 0 | 0 |
| FRCNN VN | baseline | 44 | val | 75 | 74 | 98.67% | 0 | 0.014497905038297176 | 0 | 1 | 0.7109871506690979 | 0 | 0 |
| FRCNN VN | baseline | 44 | test | 75 | 74 | 98.67% | 0 | 0.014497905038297176 | 0 | 0 | 0.7109871506690979 | 0 | 0 |
| FRCNN VN | a1_crop | 42 | val | 75 | 67 | 89.33% | 0 | 0.887085497379303 | 0 | 1 | 0.887085497379303 | 0 | 1 |
| FRCNN VN | a1_crop | 42 | test | 75 | 71 | 94.67% | 0 | 0.887085497379303 | 0 | 0 | 0.887085497379303 | 0 | 0 |
| FRCNN VN | a1_crop | 43 | val | 75 | 49 | 65.33% | 0 | 0.88599693775177 | 0 | 1 | 0.887085497379303 | 0 | 0 |
| FRCNN VN | a1_crop | 43 | test | 75 | 52 | 69.33% | 0 | 0.88599693775177 | 0 | 0 | 0.887085497379303 | 0 | 0 |
| FRCNN VN | a1_crop | 44 | val | 75 | 68 | 90.67% | 0 | 0.1819201409816742 | 0 | 1 | 0.887085497379303 | 0 | 0 |
| FRCNN VN | a1_crop | 44 | test | 75 | 70 | 93.33% | 0 | 0.1819201409816742 | 0 | 0 | 0.887085497379303 | 0 | 0 |
| FRCNN VN | a2_colorjitter | 42 | val | 75 | 72 | 96.00% | 0 | 0.9209440350532532 | 0 | 1 | 0.9209440350532532 | 0 | 1 |
| FRCNN VN | a2_colorjitter | 42 | test | 75 | 73 | 97.33% | 0 | 0.9209440350532532 | 0 | 0 | 0.9209440350532532 | 0 | 0 |
| FRCNN VN | a2_colorjitter | 43 | val | 75 | 71 | 94.67% | 0 | 0.7689950466156006 | 0 | 1 | 0.9209440350532532 | 0 | 0 |
| FRCNN VN | a2_colorjitter | 43 | test | 75 | 69 | 92.00% | 0 | 0.7689950466156006 | 0 | 0 | 0.9209440350532532 | 0 | 0 |
| FRCNN VN | a2_colorjitter | 44 | val | 75 | 71 | 94.67% | 0 | 0.6992881298065186 | 0 | 1 | 0.9209440350532532 | 0 | 0 |
| FRCNN VN | a2_colorjitter | 44 | test | 75 | 72 | 96.00% | 0 | 0.6992881298065186 | 0 | 0 | 0.9209440350532532 | 0 | 0 |

## 3. FLAG — VN checkpoint selection used the threshold-selection images

| Detector/dataset | Checkpoint selection split | Overlap with threshold selection |
| --- | --- | --- |
| YOLO VN | 21 runs used val. Logs record 226 images, 75 backgrounds. | Same 75 clean validation image IDs in the canonical split used by the training variants. |
| YOLO VSB | 21 runs used rare-first val. Logs record 977 tiles, 276 backgrounds. | 0/996 strict-clean validation source IDs overlap the 360 rare-first validation source IDs. |
| FRCNN VN | 9 runs used val mAP50-95. The gate records 226 images, 75 background labels. | Same 75 clean validation IDs. The nine gate rows record zero image differences versus canonical validation. |

YOLO training args and logs below identify validation. For archived YOLO logs under results 2, the corresponding best.pt hashes match G2. The G2 frozen manifests vnwoodknot.jsonl, vsb_rarefirst.jsonl and vsb_strict_clean.csv under provenance/manifests supply split identities. The FRCNN job manifest and verification gate under G3 provenance confirm the training protocol and image counts. Validation overlap makes the VN model-selection and threshold-selection stages dependent. This concerns validation reuse.

| Detector/dataset | Run | Training data YAML on Vast | Args or engine code | Validation log or gate |
| --- | --- | --- | --- | --- |
| YOLO VN | baseline_seed42 | /workspace/data/vnwoodknot/benchmarks/vnwoodknot_live_dead_2class_yolo/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/baseline_seed42/ultralytics/train/args.yaml:38 | results 2/multiseed/vnwoodknot/per_seed/runs/baseline_seed42/training.log |
| YOLO VN | baseline_seed43 | /workspace/data/vnwoodknot/benchmarks/vnwoodknot_live_dead_2class_yolo/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/baseline_seed43/ultralytics/train/args.yaml:38 | results 2/multiseed/vnwoodknot/per_seed/runs/baseline_seed43/training.log |
| YOLO VN | baseline_seed44 | /workspace/data/vnwoodknot/benchmarks/vnwoodknot_live_dead_2class_yolo/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/baseline_seed44/ultralytics/train/args.yaml:38 | results 2/multiseed/vnwoodknot/per_seed/runs/baseline_seed44/training.log |
| YOLO VN | p1_clahe_seed42 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/preprocessing/P1_CLAHE_luminance/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p1_clahe_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p1_clahe_seed42/training.log |
| YOLO VN | p1_clahe_seed43 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/preprocessing/P1_CLAHE_luminance/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p1_clahe_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p1_clahe_seed43/training.log |
| YOLO VN | p1_clahe_seed44 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/preprocessing/P1_CLAHE_luminance/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p1_clahe_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p1_clahe_seed44/training.log |
| YOLO VN | p2_illumination_seed42 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vnwoodknot/shared/P2_illumination_normalization/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p2_illumination_seed42/ultralytics/train/args.yaml:38 | results 2/multiseed/vnwoodknot/per_seed/runs/p2_illumination_seed42/training.log |
| YOLO VN | p2_illumination_seed43 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vnwoodknot/shared/P2_illumination_normalization/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p2_illumination_seed43/ultralytics/train/args.yaml:38 | results 2/multiseed/vnwoodknot/per_seed/runs/p2_illumination_seed43/training.log |
| YOLO VN | p2_illumination_seed44 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vnwoodknot/shared/P2_illumination_normalization/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p2_illumination_seed44/ultralytics/train/args.yaml:38 | results 2/multiseed/vnwoodknot/per_seed/runs/p2_illumination_seed44/training.log |
| YOLO VN | p3_unsharp_seed42 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/preprocessing/P3_mild_unsharp/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p3_unsharp_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p3_unsharp_seed42/training.log |
| YOLO VN | p3_unsharp_seed43 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/preprocessing/P3_mild_unsharp/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p3_unsharp_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p3_unsharp_seed43/training.log |
| YOLO VN | p3_unsharp_seed44 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/preprocessing/P3_mild_unsharp/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p3_unsharp_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p3_unsharp_seed44/training.log |
| YOLO VN | a1_crop_seed42 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed42/A1_defect_preserving_crop/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a1_crop_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a1_crop_seed42/training.log |
| YOLO VN | a1_crop_seed43 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed43/A1_defect_preserving_crop/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a1_crop_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a1_crop_seed43/training.log |
| YOLO VN | a1_crop_seed44 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed44/A1_defect_preserving_crop/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a1_crop_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a1_crop_seed44/training.log |
| YOLO VN | a2_colorjitter_seed42 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed42/A2_texture_aware_color_jitter/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a2_colorjitter_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a2_colorjitter_seed42/training.log |
| YOLO VN | a2_colorjitter_seed43 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed43/A2_texture_aware_color_jitter/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a2_colorjitter_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a2_colorjitter_seed43/training.log |
| YOLO VN | a2_colorjitter_seed44 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed44/A2_texture_aware_color_jitter/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a2_colorjitter_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/a2_colorjitter_seed44/training.log |
| YOLO VN | p4_a4_combined_seed42 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed42/P4_combined_safe__A4_combined_best/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p4_a4_combined_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p4_a4_combined_seed42/training.log |
| YOLO VN | p4_a4_combined_seed43 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed43/P4_combined_safe__A4_combined_best/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p4_a4_combined_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p4_a4_combined_seed43/training.log |
| YOLO VN | p4_a4_combined_seed44 | /workspace/data/datasets_rebuilt/variants/vnwoodknot/augmentation/seed44/P4_combined_safe__A4_combined_best/dataset.yaml | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p4_a4_combined_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vnwoodknot/per_seed/runs/p4_a4_combined_seed44/training.log |
| YOLO VSB | baseline_seed42 | /workspace/data/main_dataset/benchmarks/vsb7_3600_rare_first_yolo/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/baseline_seed42/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/baseline_seed42/training.log |
| YOLO VSB | baseline_seed43 | /workspace/data/main_dataset/benchmarks/vsb7_3600_rare_first_yolo/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/baseline_seed43/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/baseline_seed43/training.log |
| YOLO VSB | baseline_seed44 | /workspace/data/main_dataset/benchmarks/vsb7_3600_rare_first_yolo/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/baseline_seed44/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/baseline_seed44/training.log |
| YOLO VSB | p1_clahe_seed42 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P1_CLAHE_luminance/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p1_clahe_seed42/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p1_clahe_seed42/training.log |
| YOLO VSB | p1_clahe_seed43 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P1_CLAHE_luminance/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p1_clahe_seed43/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p1_clahe_seed43/training.log |
| YOLO VSB | p1_clahe_seed44 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P1_CLAHE_luminance/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p1_clahe_seed44/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p1_clahe_seed44/training.log |
| YOLO VSB | p2_illumination_seed42 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P2_illumination_normalization/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p2_illumination_seed42/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p2_illumination_seed42/training.log |
| YOLO VSB | p2_illumination_seed43 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P2_illumination_normalization/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p2_illumination_seed43/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p2_illumination_seed43/training.log |
| YOLO VSB | p2_illumination_seed44 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P2_illumination_normalization/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p2_illumination_seed44/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p2_illumination_seed44/training.log |
| YOLO VSB | p3_unsharp_seed42 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P3_mild_unsharp/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p3_unsharp_seed42/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p3_unsharp_seed42/training.log |
| YOLO VSB | p3_unsharp_seed43 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P3_mild_unsharp/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p3_unsharp_seed43/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p3_unsharp_seed43/training.log |
| YOLO VSB | p3_unsharp_seed44 | /workspace/data/wood_defect_datacentric/generated_yolo/multiseed/vsb_rarefirst/shared/P3_mild_unsharp/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p3_unsharp_seed44/ultralytics/train/args.yaml:38 | results 2/multiseed/vsb_rarefirst/per_seed/runs/p3_unsharp_seed44/training.log |
| YOLO VSB | a1_crop_seed42 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed42/A1_defect_preserving_crop/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a1_crop_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a1_crop_seed42/training.log |
| YOLO VSB | a1_crop_seed43 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed43/A1_defect_preserving_crop/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a1_crop_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a1_crop_seed43/training.log |
| YOLO VSB | a1_crop_seed44 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed44/A1_defect_preserving_crop/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a1_crop_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a1_crop_seed44/training.log |
| YOLO VSB | a2_colorjitter_seed42 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed42/A2_texture_aware_color_jitter/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a2_colorjitter_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a2_colorjitter_seed42/training.log |
| YOLO VSB | a2_colorjitter_seed43 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed43/A2_texture_aware_color_jitter/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a2_colorjitter_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a2_colorjitter_seed43/training.log |
| YOLO VSB | a2_colorjitter_seed44 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed44/A2_texture_aware_color_jitter/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a2_colorjitter_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/a2_colorjitter_seed44/training.log |
| YOLO VSB | p4_a4_combined_seed42 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed42/P4_combined_safe__A4_combined_best/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p4_a4_combined_seed42/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p4_a4_combined_seed42/training.log |
| YOLO VSB | p4_a4_combined_seed43 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed43/P4_combined_safe__A4_combined_best/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p4_a4_combined_seed43/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p4_a4_combined_seed43/training.log |
| YOLO VSB | p4_a4_combined_seed44 | /workspace/data/datasets_rebuilt/variants/vsb_rarefirst/augmentation/seed44/P4_combined_safe__A4_combined_best/dataset.yaml | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p4_a4_combined_seed44/ultralytics/train/args.yaml:38 | revised/generations/access_r1_g2/multiseed/vsb_rarefirst/per_seed/runs/p4_a4_combined_seed44/training.log |
| FRCNN VN | vnwoodknot_baseline_seed42 | /workspace/data/datasets_frcnn_rebuilt/canonical/vnwoodknot/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_baseline_seed43 | /workspace/data/datasets_frcnn_rebuilt/canonical/vnwoodknot/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_baseline_seed44 | /workspace/data/datasets_frcnn_rebuilt/canonical/vnwoodknot/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_a1_crop_seed42 | /workspace/data/datasets_frcnn_rebuilt/variants/vnwoodknot/augmentation/seed42/A1_defect_preserving_crop/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_a1_crop_seed43 | /workspace/data/datasets_frcnn_rebuilt/variants/vnwoodknot/augmentation/seed43/A1_defect_preserving_crop/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_a1_crop_seed44 | /workspace/data/datasets_frcnn_rebuilt/variants/vnwoodknot/augmentation/seed44/A1_defect_preserving_crop/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_a2_colorjitter_seed42 | /workspace/data/datasets_frcnn_rebuilt/variants/vnwoodknot/augmentation/seed42/A2_texture_aware_color_jitter/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_a2_colorjitter_seed43 | /workspace/data/datasets_frcnn_rebuilt/variants/vnwoodknot/augmentation/seed43/A2_texture_aware_color_jitter/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |
| FRCNN VN | vnwoodknot_a2_colorjitter_seed44 | /workspace/data/datasets_frcnn_rebuilt/variants/vnwoodknot/augmentation/seed44/A2_texture_aware_color_jitter/dataset.yaml | second_detector/engine.py:185,222–223,237–246 | revised/generations/access_r1_g3_fasterrcnn/provenance/verification_gate.csv |

## 4. PASS — Closed-form sample sizes, finite batches and zero-count CP

Strict true-rate minimum uses ceil(log(0.05)/log(1−alpha)). The finite-batch criterion is P[Y > floor(alpha*m)] <= 0.05, where Y follows BetaBinomial(m, k, n+1−k) and k=floor(epsilon*n)+1. The six strict rows agree with step12_pac_sample_sizes.csv. Searching upward handles threshold budget jumps.

For “None”, the scan and an analytic bound cover all positive n. Choose q0 below epsilon with binomial tail at q0 above 0.05. The beta order-statistic identity and binomial Chernoff bound give P(Q >= q0) >= 1−exp(−n KL(epsilon || q0)). Multiplying by the binomial tail at q0 excludes all n at or above the reported scan limit.

| m | alpha | epsilon | Strict latent n_min | Finite-batch n_min | Tail at n_min | Large-n tail | Scan limit | Step 12 match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 996 | 1% | 0.0 | 299 | 347 | 0.04974337 | 0.00000000 | 512 | PASS |
| 996 | 1% | 0.01 | — | None | — | 0.53766229 | 740 | Additional |
| 996 | 1% | 0.02 | — | None | — | 0.99509325 | 37 | Additional |
| 996 | 1% | 0.05 | — | None | — | 1.00000000 | 8 | Additional |
| 996 | 2% | 0.0 | 149 | 160 | 0.04947913 | 0.00000000 | 256 | PASS |
| 996 | 2% | 0.01 | — | 596 | 0.04975962 | 0.00314696 | 1024 | Additional |
| 996 | 2% | 0.02 | — | None | — | 0.52345185 | 770 | Additional |
| 996 | 2% | 0.05 | — | None | — | 0.99999967 | 13 | Additional |
| 996 | 5% | 0.0 | 59 | 60 | 0.04993533 | 0.00000000 | 64 | PASS |
| 996 | 5% | 0.01 | — | 60 | 0.04993533 | 0.00000000 | 64 | Additional |
| 996 | 5% | 0.02 | — | 97 | 0.04842289 | 0.00000001 | 256 | Additional |
| 996 | 5% | 0.05 | — | None | — | 0.50868458 | 811 | Additional |
| 75 | 1% | 0.0 | 299 | 1425 | 0.05000000 | 0.00000000 | 2048 | PASS |
| 75 | 1% | 0.01 | — | None | — | 0.52941336 | 102 | Additional |
| 75 | 1% | 0.02 | — | None | — | 0.78023644 | 29 | Additional |
| 75 | 1% | 0.05 | — | None | — | 0.97865627 | 8 | Additional |
| 75 | 2% | 0.0 | 149 | 259 | 0.04990020 | 0.00000000 | 512 | PASS |
| 75 | 2% | 0.01 | — | None | — | 0.17290833 | 1508 | Additional |
| 75 | 2% | 0.02 | — | None | — | 0.44386365 | 119 | Additional |
| 75 | 2% | 0.05 | — | None | — | 0.89440469 | 12 | Additional |
| 75 | 5% | 0.0 | 59 | 82 | 0.04989668 | 0.00000000 | 128 | PASS |
| 75 | 5% | 0.01 | — | 82 | 0.04989668 | 0.00692003 | 256 | Additional |
| 75 | 5% | 0.02 | — | None | — | 0.06373391 | 131214 | Additional |
| 75 | 5% | 0.05 | — | None | — | 0.52021253 | 67 | Additional |

At m=75 and alpha=1%, the strict finite-batch tail at n=1425 is exactly 75/(1425+75)=0.05. The one-sided 95% CP upper at 0/n equals 1−0.05^(1/n). The two-sided CP95 upper used in the revision equals 1−0.025^(1/n) (analysis/revision/run_offline_revision.py:75–77).

| n | One-sided closed form | One-sided Beta(1,n) 95% quantile | Two-sided CP95 upper |
| --- | --- | --- | --- |
| 75 | 0.039155887472 | 0.039155887472 | 0.047995064055 |
| 996 | 0.003003244538 | 0.003003244538 | 0.003696844015 |
| 2000 | 0.001496744895 | 0.001496744895 | 0.001842739793 |

## 5. PASS — Pooled strict seed-level bounds

**0/51** seed rows violate a bound beyond Monte Carlo uncertainty. **11/51** cross a bound at the point estimate. Both datasets have n=m, so the silence lower bound is n/(n+m)=0.5. The mean FP upper bound 1/(n+1) is listed per row.

A shared strict threshold is at least each seed’s strict threshold on the same partition. Against the continuous exchangeable-rank reference, this gives a per-seed lower bound for silence and an upper bound for mean FP. Ties and floor censoring can make the rule conservative.

For silence, compare the upper endpoint of each two-sided exact Monte Carlo CP95 interval against 0.5. For mean FP, sum one-sided CP lower limits for P(flag count >= j), j=1,…,m, and divide by m. Bonferroni allocation 0.05/m gives a conservative one-sided 95% lower bound on the mean. Draws are the Monte Carlo replicates. This retains within-draw dependence among unit outcomes.

YOLO counts are from step11_repartition_draws.csv. The 2,000 Faster R-CNN VN draws were replayed with the archived Step 11 partition hashes and checked against step13_repartition_summary.csv. All rows reconcile to their corresponding archived summaries.

| Detector/dataset | Variant | Seed | P(silent) >=0.5 | MC CP95 | Mean FP | Mean FP upper bound | MC lower95 for mean FP | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO VN | baseline | 42 | 0.994000 | [0.989543, 0.996896] | 0.00016000 | 0.01315789 | 0.00005147 | PASS |
| YOLO VN | baseline | 43 | 0.491000 | [0.468867, 0.513159] | 0.01137333 | 0.01315789 | 0.01002534 | Within MC: silence |
| YOLO VN | baseline | 44 | 0.754000 | [0.734511, 0.772742] | 0.00526000 | 0.01315789 | 0.00432942 | PASS |
| YOLO VN | p1_clahe | 42 | 0.491000 | [0.468867, 0.513159] | 0.00939333 | 0.01315789 | 0.00828316 | Within MC: silence |
| YOLO VN | p1_clahe | 43 | 0.971000 | [0.962671, 0.977907] | 0.00047333 | 0.01315789 | 0.00025901 | PASS |
| YOLO VN | p1_clahe | 44 | 0.754000 | [0.734511, 0.772742] | 0.00409333 | 0.01315789 | 0.00344632 | PASS |
| YOLO VN | p2_illumination | 42 | 0.759500 | [0.740147, 0.778089] | 0.00328667 | 0.01315789 | 0.00282969 | PASS |
| YOLO VN | p2_illumination | 43 | 0.512500 | [0.490339, 0.534624] | 0.00737333 | 0.01315789 | 0.00665208 | PASS |
| YOLO VN | p2_illumination | 44 | 0.875000 | [0.859704, 0.889186] | 0.00320000 | 0.01315789 | 0.00236618 | PASS |
| YOLO VN | p3_unsharp | 42 | 0.501000 | [0.478849, 0.523148] | 0.00836000 | 0.01315789 | 0.00754837 | PASS |
| YOLO VN | p3_unsharp | 43 | 0.937500 | [0.925985, 0.947711] | 0.00086667 | 0.01315789 | 0.00062412 | PASS |
| YOLO VN | p3_unsharp | 44 | 0.753000 | [0.733487, 0.771769] | 0.00400667 | 0.01315789 | 0.00328030 | PASS |
| YOLO VN | a1_crop | 42 | 0.729500 | [0.709455, 0.748870] | 0.00451333 | 0.01315789 | 0.00384225 | PASS |
| YOLO VN | a1_crop | 43 | 0.965000 | [0.955985, 0.972616] | 0.00048000 | 0.01315789 | 0.00031009 | PASS |
| YOLO VN | a1_crop | 44 | 0.491000 | [0.468867, 0.513159] | 0.00984000 | 0.01315789 | 0.00857161 | Within MC: silence |
| YOLO VN | a2_colorjitter | 42 | 0.491000 | [0.468867, 0.513159] | 0.00886667 | 0.01315789 | 0.00787249 | Within MC: silence |
| YOLO VN | a2_colorjitter | 43 | 0.491000 | [0.468867, 0.513159] | 0.00740000 | 0.01315789 | 0.00667601 | Within MC: silence |
| YOLO VN | a2_colorjitter | 44 | 0.763500 | [0.744248, 0.781976] | 0.00422667 | 0.01315789 | 0.00348760 | PASS |
| YOLO VN | p4_a4_combined | 42 | 0.499000 | [0.476852, 0.521151] | 0.01082667 | 0.01315789 | 0.00954139 | Within MC: silence |
| YOLO VN | p4_a4_combined | 43 | 0.877500 | [0.862326, 0.891558] | 0.00208667 | 0.01315789 | 0.00158121 | PASS |
| YOLO VN | p4_a4_combined | 44 | 0.877500 | [0.862326, 0.891558] | 0.00165333 | 0.01315789 | 0.00133488 | PASS |
| YOLO VSB | baseline | 42 | 0.968000 | [0.959319, 0.975271] | 0.00007179 | 0.00100301 | 0.00003912 | PASS |
| YOLO VSB | baseline | 43 | 0.759500 | [0.740147, 0.778089] | 0.00044227 | 0.00100301 | 0.00035217 | PASS |
| YOLO VSB | baseline | 44 | 0.496000 | [0.473857, 0.518155] | 0.00056928 | 0.00100301 | 0.00049358 | Within MC: silence |
| YOLO VSB | p1_clahe | 42 | 0.502000 | [0.479848, 0.524146] | 0.00085843 | 0.00100301 | 0.00074053 | PASS |
| YOLO VSB | p1_clahe | 43 | 0.743500 | [0.723763, 0.762521] | 0.00047691 | 0.00100301 | 0.00037660 | PASS |
| YOLO VSB | p1_clahe | 44 | 0.743500 | [0.723763, 0.762521] | 0.00029116 | 0.00100301 | 0.00024019 | PASS |
| YOLO VSB | p2_illumination | 42 | 0.983500 | [0.976905, 0.988616] | 0.00001857 | 0.00100301 | 0.00000766 | PASS |
| YOLO VSB | p2_illumination | 43 | 0.483000 | [0.460888, 0.505162] | 0.00094177 | 0.00100301 | 0.00080563 | Within MC: silence |
| YOLO VSB | p2_illumination | 44 | 0.743500 | [0.723763, 0.762521] | 0.00051155 | 0.00100301 | 0.00040354 | PASS |
| YOLO VSB | p3_unsharp | 42 | 0.743500 | [0.723763, 0.762521] | 0.00030472 | 0.00100301 | 0.00023985 | PASS |
| YOLO VSB | p3_unsharp | 43 | 0.864500 | [0.848715, 0.879207] | 0.00015311 | 0.00100301 | 0.00011585 | PASS |
| YOLO VSB | p3_unsharp | 44 | 0.483000 | [0.460888, 0.505162] | 0.00089207 | 0.00100301 | 0.00076532 | Within MC: silence |
| YOLO VSB | a1_crop | 42 | 0.964500 | [0.955430, 0.972172] | 0.00003564 | 0.00100301 | 0.00002164 | PASS |
| YOLO VSB | a1_crop | 43 | 0.730000 | [0.709965, 0.749358] | 0.00041466 | 0.00100301 | 0.00034244 | PASS |
| YOLO VSB | a1_crop | 44 | 0.488000 | [0.465874, 0.510161] | 0.00106526 | 0.00100301 | 0.00090126 | Within MC: silence, mean FP |
| YOLO VSB | a2_colorjitter | 42 | 0.488000 | [0.465874, 0.510161] | 0.00095181 | 0.00100301 | 0.00082057 | Within MC: silence |
| YOLO VSB | a2_colorjitter | 43 | 0.928000 | [0.915782, 0.938945] | 0.00013002 | 0.00100301 | 0.00007975 | PASS |
| YOLO VSB | a2_colorjitter | 44 | 0.928000 | [0.915782, 0.938945] | 0.00007229 | 0.00100301 | 0.00005172 | PASS |
| YOLO VSB | p4_a4_combined | 42 | 0.507000 | [0.484842, 0.529137] | 0.00070231 | 0.00100301 | 0.00059361 | PASS |
| YOLO VSB | p4_a4_combined | 43 | 0.927500 | [0.915246, 0.938481] | 0.00007279 | 0.00100301 | 0.00005215 | PASS |
| YOLO VSB | p4_a4_combined | 44 | 0.747500 | [0.727856, 0.766416] | 0.00028916 | 0.00100301 | 0.00023013 | PASS |
| FRCNN VN | baseline | 42 | 0.889000 | [0.874409, 0.902439] | 0.00200000 | 0.01315789 | 0.00149745 | PASS |
| FRCNN VN | baseline | 43 | 0.509000 | [0.486841, 0.531133] | 0.01068667 | 0.01315789 | 0.00939894 | PASS |
| FRCNN VN | baseline | 44 | 1.000000 | [0.998157, 1.000000] | 0.00000000 | 0.01315789 | 0.00000000 | PASS |
| FRCNN VN | a1_crop | 42 | 0.751500 | [0.731951, 0.770309] | 0.00508667 | 0.01315789 | 0.00433644 | PASS |
| FRCNN VN | a1_crop | 43 | 0.504000 | [0.481845, 0.526143] | 0.01010000 | 0.01315789 | 0.00869732 | PASS |
| FRCNN VN | a1_crop | 44 | 0.504000 | [0.481845, 0.526143] | 0.00661333 | 0.01315789 | 0.00613257 | PASS |
| FRCNN VN | a2_colorjitter | 42 | 0.503000 | [0.480847, 0.525145] | 0.00813333 | 0.01315789 | 0.00722666 | PASS |
| FRCNN VN | a2_colorjitter | 43 | 0.503000 | [0.480847, 0.525145] | 0.00846000 | 0.01315789 | 0.00735783 | PASS |
| FRCNN VN | a2_colorjitter | 44 | 0.731000 | [0.710986, 0.750334] | 0.00716000 | 0.01315789 | 0.00590244 | PASS |

Verified 102 prediction-file hashes before and after the audit, 51 training runs and 51 pooled comparisons. Computation used exact binomial intervals.
