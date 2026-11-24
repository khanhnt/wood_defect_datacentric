#!/usr/bin/env python3
"""Read-only checks of generated revision CSVs against the original evaluator."""

import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis import analyze_generation as core


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    output = ROOT / "results/revision_discoverai"
    gate = read(output / "step00_regression.csv")
    assert not any(r["status"] == "FAIL" for r in gate)
    operations = read(output / "step02_thresholds.csv")
    assert len(operations) == 1008
    groups, cache = defaultdict(list), {}
    max_delta = 0.0
    for r in operations:
        ds, v, s, t = r["dataset"], r["variant"], int(r["seed"]), float(r["threshold"])
        key = ds, v, s, t
        if key not in cache:
            p = ROOT / "revised/generations/access_r1_g2/predictions" / ds / "test" / f"{v}_seed{s}_predictions.json"
            payload = json.loads(p.read_text())
            cache[key] = core.evaluate_detection_payload(payload, t, .5)
        original = cache[key]
        delta = max(abs(original["recall"] - float(r["retained_recall_micro"])),
                    abs(original["mAP50"] - float(r["retained_AP50_macro"])))
        max_delta = max(max_delta, delta)
        assert delta <= 1e-12, (key, delta)
        k, n = int(r["test_flagged"]), int(r["test_N"])
        assert 0 <= k <= n
        assert abs(k/n - float(r["test_FP_rate"])) <= 1e-15
        assert 0 <= float(r["CP95_lower"]) <= float(r["CP95_upper"]) <= 1
        assert int(r["validation_flags"]) <= int(r["allowed_validation_flags"])
        groups[ds,v,s,r["rule"],r["method"]].append(r)
    for key, rows in groups.items():
        thresholds = [float(r["threshold"]) for r in sorted(rows, key=lambda x: float(x["epsilon"]))]
        assert thresholds == sorted(thresholds, reverse=True), (key, thresholds)
    assert all(r["AP50_le_recall_plus_1over101"] == "True"
               for r in read(output / "step01_metric_definitions.csv") if r["row_type"] == "class")
    full_lookup = {(r["variant"],r["rule"],r["seed"],r["epsilon"]):r for r in operations
                   if r["dataset"] == "vsb_rarefirst" and r["method"] == "exact"}
    draws, summaries = defaultdict(list), []
    with (output / "step07_independent_batch.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = r["variant"],r["n_validation_sources"],r["rule"],r["seed"],r["epsilon"]
            if r["row_type"] == "summary":
                summaries.append(r)
                continue
            assert int(r["test_N"]) == 996
            assert int(r["validation_flagged"]) <= int(float(r["epsilon"])*int(r["validation_evaluations"])+1e-12)
            if r["n_validation_sources"] == "996":
                expected = full_lookup[r["variant"],r["rule"],r["seed"],r["epsilon"]]
                assert r["threshold"] == expected["threshold"]
                assert r["test_flagged"] == expected["test_flagged"]
            draws[key].append((float(r["threshold"]),float(r["test_FP_rate"])))
    assert len(summaries) == 1848
    for r in summaries:
        key = r["variant"],r["n_validation_sources"],r["rule"],r["seed"],r["epsilon"]
        a = np.array(draws[key])
        assert len(a) == 200
        expected = [np.median(a[:,0]),np.percentile(a[:,0],2.5),np.percentile(a[:,0],97.5),np.mean(a[:,1])]
        actual = [float(r[x]) for x in ["threshold_median","threshold_p025","threshold_p975","mean_test_FP_rate"]]
        assert np.allclose(expected,actual,atol=1e-15,rtol=0)
    print(f"PASS: {len(gate)} gate rows; all 1008 new metric rows match original evaluator; max residual={max_delta:.3g}")
    print("PASS: AP class bounds, count/CI bounds, threshold monotonicity, all 369600 draws and 1848 summaries")
    print("PASS: full-996-source subsamples reproduce full-split operating points exactly")


if __name__ == "__main__":
    main()
