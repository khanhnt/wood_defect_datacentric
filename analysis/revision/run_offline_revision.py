#!/usr/bin/env python3
"""Recompute operational analyses from frozen predictions; no inference or training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from PIL import Image, ImageOps
from scipy.fftpack import dct
from scipy.stats import beta, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis import analyze_generation as core
from analysis import offline_audit_analysis as legacy

VARIANTS, SEEDS, DATASETS, EPSILONS = core.VARIANTS, core.SEEDS, core.DATASETS, core.EPSILONS
FLOOR = 0.001
GRID01 = tuple(i / 100 for i in range(1, 96))
SIZES = (25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 996)
DRAW_SEED = 20260817
OUTPUT = ROOT / "results" / "revision_discoverai"
INPUT_HASHES: dict[Path, str] = {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    INPUT_HASHES[path.resolve()] = sha256(path)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name: str, rows: list[dict]) -> None:
    path = OUTPUT / name
    if path.resolve().parent != OUTPUT.resolve():
        raise ValueError("Writes are restricted to the new output directory")
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def avg(values) -> float:
    return statistics.mean(float(x) for x in values)


def sd(values) -> float:
    a = [float(x) for x in values]
    return statistics.stdev(a) if len(a) > 1 else 0.0


@lru_cache(maxsize=None)
def cp(k: int, n: int) -> tuple[float, float]:
    return (0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(.975, k + 1, n - k)))


def budget(epsilon: float, n: int) -> int:
    return math.floor(epsilon * n + 1e-12)


def select_maxima(maxima: np.ndarray, epsilon: float, method: str) -> dict:
    flat = np.asarray(maxima, dtype=np.float64).ravel()
    allowed = budget(epsilon, len(flat))
    descending = np.sort(flat)[::-1]
    boundary = float(descending[allowed])
    floor_censored = False
    if method == "exact":
        # Exported scores and the imported evaluator have float32 precision.
        raw = float(np.nextafter(np.float32(boundary), np.float32(np.inf)))
        floor_censored = raw < FLOOR
        threshold = max(FLOOR, raw)
    else:
        grid = GRID01 if method == "grid01" else core.THRESHOLDS
        valid = [t for t in grid if int(np.count_nonzero(flat >= t)) <= allowed]
        if not valid:
            raise ValueError(f"No qualifying {method} threshold; maximum={flat.max()}")
        threshold = float(valid[0])
    assert np.count_nonzero(flat >= threshold) <= allowed
    return {"threshold": threshold,
            "threshold_label": "<=0.001 (export floor)" if floor_censored else repr(threshold),
            "floor_censored": floor_censored, "allowed_validation_flags": allowed,
            "validation_flags": int(np.count_nonzero(flat >= threshold)),
            "selection_units_with_seed_repeats": len(flat), "boundary_confidence": boundary,
            "largest_validation_max": float(descending[0]),
            "second_largest_validation_max": float(descending[1]),
            "top_gap": float(descending[0] - descending[1])}


class DetectionMetrics:
    """Expose per-class accounting while importing the existing AP estimator."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.classes = tuple(payload["class_names"])
        gt = Counter(str(box[4]) for im in payload["images"] for box in im["gt_boxes"])
        self.groups = []
        for cid, name in enumerate(self.classes):
            predictions = [p for im in payload["images"] for p in im["predictions"]
                           if int(p["class_id"]) == cid]
            conf = np.array([p["conf"] for p in predictions], dtype=np.float32)
            tp = np.array([bool(int(p["validator_tp_mask"]) & 1) for p in predictions], dtype=float)
            order = np.argsort(-conf, kind="stable")
            conf, tp = conf[order], tp[order]
            self.groups.append((name, gt[name], conf, np.cumsum(tp)))
        self.cache = {}

    def at(self, threshold: float) -> tuple[dict, list[dict]]:
        key = float(threshold)
        if key in self.cache:
            return self.cache[key]
        rows = []
        for name, n_gt, conf, cumulative_tp in self.groups:
            n = int(np.count_nonzero(conf >= np.float32(threshold)))
            tp = int(cumulative_tp[n - 1]) if n else 0
            recall = tp / n_gt if n_gt else float("nan")
            ap = 0.0 if n_gt else float("nan")
            if n and n_gt:
                rec = cumulative_tp[:n] / n_gt
                prec = cumulative_tp[:n] / np.arange(1, n + 1)
                ap = core.compute_ap_ultralytics_8460(rec, prec)
            rows.append({"class": name, "n_GT": n_gt, "n_retained": n, "n_TP": tp,
                         "recall_class": recall, "AP50_class": ap,
                         "AP50_le_recall_plus_1over101": bool(not n_gt or ap <= recall + 1/101 + 1e-12)})
        active = [r for r in rows if r["n_GT"]]
        ngt = sum(r["n_GT"] for r in rows)
        ntp = sum(r["n_TP"] for r in rows)
        n = sum(r["n_retained"] for r in rows)
        summary = {"n_GT": ngt, "n_retained": n, "n_TP": ntp, "n_FP": n - ntp,
                   "precision": ntp / max(n, 1), "retained_recall_micro": ntp / max(ngt, 1),
                   "retained_recall_macro": avg(r["recall_class"] for r in active),
                   "retained_AP50_macro": avg(r["AP50_class"] for r in active)}
        self.cache[key] = summary, rows
        return summary, rows


class Frozen:
    def __init__(self, root: Path):
        self.root = root
        self.payloads = {}
        self.metric_cache = {}
        self.max_cache = {}
        for role, sub in [("primary", "predictions"), ("deprecated", "deprecated_audit/predictions")]:
            loaded = core.load_primary_payloads(root / ("deprecated_audit" if role == "deprecated" else ""))
            for key, payload in loaded.items():
                path = Path(payload["_path"])
                INPUT_HASHES[path.resolve()] = sha256(path)
                if payload["base_confidence_threshold"] != FLOOR:
                    raise ValueError(f"Unexpected export floor: {path}")
                if any(float(p["conf"]) < FLOOR for im in payload["images"] for p in im["predictions"]):
                    raise ValueError(f"Below-floor score: {path}")
                self.payloads[(role, *key)] = payload
            if role == "primary":
                core.verify_payload_inventory(loaded)
        if len([k for k in self.payloads if k[0] == "deprecated"]) != 54:
            raise ValueError("Expected all 54 deprecated exports including strict-clean")

    def payload(self, ds, v, seed, split, role="primary", clean=False):
        if clean and ds == "vsb_rarefirst":
            ds = "vsb_strict_clean"
        return self.payloads[(role, ds, v, seed, split)]

    def metrics(self, ds, v, seed, split, threshold, role="primary"):
        key = (role, ds, v, seed, split)
        if key not in self.metric_cache:
            self.metric_cache[key] = DetectionMetrics(self.payload(ds, v, seed, split, role))
        return self.metric_cache[key].at(threshold)

    def maxima(self, ds, v, seed, split, role="primary", level=None):
        level = level or ("source" if ds == "vsb_rarefirst" else "tile")
        key = (role, ds, v, seed, split, level)
        if key not in self.max_cache:
            payload = self.payload(ds, v, seed, split, role, clean=True)
            maxima = legacy.unit_maxima(payload, level=level)
            ids = sorted(maxima)
            self.max_cache[key] = ids, np.array([maxima[x] for x in ids], dtype=float)
        return self.max_cache[key]

    def validation(self, ds, v, role="primary", level=None):
        pieces = [self.maxima(ds, v, s, "val", role, level) for s in SEEDS]
        assert all(p[0] == pieces[0][0] for p in pieces)
        return pieces[0][0], np.stack([p[1] for p in pieces])


def step0(frozen: Frozen) -> tuple[list[dict], bool]:
    rows = []
    for (role, ds, v, seed, split), payload in frozen.payloads.items():
        if ds == "vsb_strict_clean":
            continue
        for threshold in core.THRESHOLDS:
            expected = core.evaluate_detection_payload(payload, threshold, .5)
            actual, _ = frozen.metrics(ds, v, seed, split, threshold, role)
            delta = max(abs(expected["recall"] - actual["retained_recall_micro"]),
                        abs(expected["mAP50"] - actual["retained_AP50_macro"]),
                        abs(expected["precision"] - actual["precision"]))
            rows.append({"check": "per_class_accounting_equivalence", "role": role, "dataset": ds,
                         "variant": v, "seed": seed, "split": split, "threshold": threshold,
                         "maximum_residual": delta, "status": "PASS" if delta <= 1e-12 else "FAIL"})
    references = read_csv(ROOT / "results/tables/yolov8s/robustness_audits/T3_tolerance_per_seed.csv")
    for r in references:
        ds, v, s, e = r["dataset"], r["variant"], int(r["seed"]), float(r["epsilon"])
        _, maxima = frozen.validation(ds, v, level="tile")
        sel = select_maxima(maxima, e, "grid05")
        actual, _ = frozen.metrics(ds, v, s, "test", sel["threshold"])
        delta = max(abs(float(r["selected_threshold"]) - sel["threshold"]),
                    abs(float(r["recall"]) - actual["retained_recall_micro"]),
                    abs(float(r["mAP50"]) - actual["retained_AP50_macro"]))
        rows.append({"check": "Table7_8_original_tile_selection", "dataset": ds, "variant": v,
                     "seed": s, "epsilon": e, "maximum_residual": delta,
                     "status": "PASS" if delta <= 1e-12 else "FAIL"})
    for ds, e, printed in [("vnwoodknot", .01, .179), ("vsb_rarefirst", .01, .018),
                           ("vsb_rarefirst", .02, -.286)]:
        values = []
        for epsilon in (0, e):
            means = []
            for v in VARIANTS:
                tau = select_maxima(frozen.validation(ds, v, level="tile")[1], epsilon, "grid05")["threshold"]
                means.append(avg(frozen.metrics(ds, v, s, "test", tau)[0]["retained_AP50_macro"] for s in SEEDS))
            values.append(means)
        rounded = float(spearmanr(np.round(values[0], 3), np.round(values[1], 3)).statistic)
        full = float(spearmanr(values[0], values[1]).statistic)
        rows.append({"check": "Table8_caption_printed_precision_ranks", "dataset": ds,
                     "epsilon": e, "reported_rho": printed, "reproduced_printed_precision_rho": rounded,
                     "full_precision_rho": full, "status": "PASS" if round(rounded, 3) == printed else "FAIL"})
    for r in read_csv(ROOT / "results/tables/yolov8s/robustness_audits/T5_source_locked_results_per_seed.csv"):
        ds, v, s = r["dataset"], r["variant"], int(r["seed"])
        sel = select_maxima(frozen.validation(ds, v)[1], 0, "grid05")
        maxima = frozen.maxima(ds, v, s, "test")[1]
        k = int(np.count_nonzero(maxima >= sel["threshold"]))
        ok = sel["threshold"] == float(r["selected_threshold"]) and k == int(r["test_fp_sources"])
        rows.append({"check": "Table7_source_FP", "dataset": ds, "variant": v, "seed": s,
                     "status": "PASS" if ok else "FAIL"})
    for r in read_csv(ROOT / "results/tables/yolov8s/robustness_audits/T8_deprecated_clean_impact_per_seed.csv"):
        ds, v = r["dataset"], r["variant"]
        new = select_maxima(frozen.validation(ds, v)[1], 0, "grid05")["threshold"]
        old = select_maxima(frozen.validation(ds, v, "deprecated")[1], 0, "grid05")["threshold"]
        ok = new == float(r["corrected_tau"]) and old == float(r["deprecated_tau"])
        rows.append({"check": "Table9_thresholds", "dataset": ds, "variant": v, "seed": r["seed"],
                     "corrected_tau": new, "deprecated_tau": old, "status": "PASS" if ok else "FAIL"})
    for ds in DATASETS:
        for v in VARIANTS:
            for e in EPSILONS:
                old = select_maxima(frozen.validation(ds, v, level="tile")[1], e, "grid05")
                new = select_maxima(frozen.validation(ds, v)[1], e, "grid05")
                rows.append({"check": "tile_to_source_selection", "dataset": ds, "variant": v,
                             "epsilon": e, "tile_tau": old["threshold"], "source_tau": new["threshold"],
                             "delta_tau": new["threshold"] - old["threshold"], "status": "INFO"})
    return rows, not any(r["status"] == "FAIL" for r in rows)


def operating_rows(frozen: Frozen, methods=("grid05", "grid01", "exact")) -> list[dict]:
    rows = []
    for ds in DATASETS:
        for v in VARIANTS:
            _, val = frozen.validation(ds, v)
            for method in methods:
                for rule in ("pooled", "per_model"):
                    for epsilon in EPSILONS:
                        pooled = select_maxima(val, epsilon, method)
                        for i, seed in enumerate(SEEDS):
                            sel = pooled if rule == "pooled" else select_maxima(val[i], epsilon, method)
                            t = sel["threshold"]
                            test = frozen.maxima(ds, v, seed, "test")[1]
                            k, n = int(np.count_nonzero(test >= t)), len(test)
                            low, high = cp(k, n)
                            metrics, _ = frozen.metrics(ds, v, seed, "test", t)
                            original = select_maxima(val if rule == "pooled" else val[i], 0, "grid05")["threshold"]
                            relevant = val if rule == "pooled" else val[i]
                            binding = int(np.count_nonzero(relevant >= round(original - .05, 2))) if original > .05 else "floor"
                            seed_top = np.sort(val[i])[::-1]
                            rows.append({"dataset": ds, "clean_unit": "source" if ds == "vsb_rarefirst" else "image",
                                         "variant": v, "seed": seed, "rule": rule, "method": method,
                                         "epsilon": epsilon, **sel,
                                         "validation_flags_this_seed": int(np.count_nonzero(val[i] >= t)),
                                         "validation_N_this_seed": len(val[i]), "test_flagged": k, "test_N": n,
                                         "test_FP_rate": k/n, "CP95_lower": low, "CP95_upper": high,
                                         **metrics, "seed_largest_validation_max": float(seed_top[0]),
                                         "seed_second_validation_max": float(seed_top[1]),
                                         "seed_top_gap": float(seed_top[0] - seed_top[1]),
                                         "original_grid05_strict_tau": original, "original_grid05_binding_count": binding})
    return rows


def step1(frozen: Frozen, operations: list[dict]) -> list[dict]:
    rows = []
    selections = [r for r in operations if r["epsilon"] in (0, .01)]
    for ds in DATASETS:
        for v in VARIANTS:
            for e in (0, .01):
                t = select_maxima(frozen.validation(ds, v, level="tile")[1], e, "grid05")["threshold"]
                selections.extend({"dataset": ds, "variant": v, "seed": s, "epsilon": e,
                                   "rule": "pooled", "method": "legacy_tile_grid05", "threshold": t}
                                  for s in SEEDS)
    for r in selections:
        ds, v, s = r["dataset"], r["variant"], r["seed"]
        common = {k: r[k] for k in ("dataset", "variant", "seed", "epsilon", "rule", "method", "threshold")}
        metrics, classes = frozen.metrics(ds, v, s, "test", r["threshold"])
        rows.append({"row_type": "run", **common, **metrics})
        for c in classes:
            if c["n_GT"] and not c["AP50_le_recall_plus_1over101"]:
                raise AssertionError(f"AP bound violated: {common}, {c}")
            rows.append({"row_type": "class", **common, **c})
    return rows


def group_operations(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["dataset"], r["rule"], r["method"], r["epsilon"], r["variant"]].append(r)
    return dict(grouped)


def step3(operations: list[dict]) -> list[dict]:
    rows = []
    groups = group_operations(operations)
    for method in ("grid05", "grid01", "exact"):
        for rule in ("pooled", "per_model"):
            silence = []
            for ds in DATASETS:
                strict = [r for r in operations if r["dataset"] == ds and r["method"] == method
                          and r["rule"] == rule and r["epsilon"] == 0]
                count = sum(r["test_flagged"] == 0 for r in strict)
                silence.append(count)
                rows.append({"quantity": "strict_silent_variant_seed_pairs", "dataset": ds,
                             "method": method, "rule": rule, "value": count, "denominator": 21})
                for e in (.01, .02):
                    a = [avg(r["retained_AP50_macro"] for r in groups[ds, rule, method, 0, v]) for v in VARIANTS]
                    b = [avg(r["retained_AP50_macro"] for r in groups[ds, rule, method, e, v]) for v in VARIANTS]
                    rho = float(spearmanr(a, b).statistic)
                    rows.append({"quantity": "spearman_strict_vs_epsilon", "dataset": ds, "method": method,
                                 "rule": rule, "epsilon": e, "value": rho, "tie_rule": "average ranks, full precision"})
                if ds == "vsb_rarefirst":
                    vals = [avg(r["retained_AP50_macro"] for r in groups[ds, rule, method, 0, v]) for v in VARIANTS]
                    rows.extend({"quantity": name, "dataset": ds, "method": method, "rule": rule, "value": value}
                                for name, value in [("strict_AP50_min", min(vals)), ("strict_AP50_max", max(vals)),
                                                    ("strict_AP50_max_min_ratio", max(vals)/min(vals))])
                    relaxed = [r["test_FP_rate"] for r in operations if r["dataset"] == ds
                               and r["method"] == method and r["rule"] == rule and r["epsilon"] > 0]
                    for name, value in [("nonzero_epsilon_test_FP_min", min(relaxed)),
                                        ("nonzero_epsilon_test_FP_max", max(relaxed))]:
                        rows.append({"quantity": name, "dataset": ds, "method": method, "rule": rule, "value": value})
                else:
                    relaxed = [r for r in operations if r["dataset"] == ds and r["method"] == method
                               and r["rule"] == rule and r["epsilon"] > 0]
                    for name, value in [("nonzero_epsilon_test_FP_min", min(r["test_FP_rate"] for r in relaxed)),
                                        ("nonzero_epsilon_test_FP_max", max(r["test_FP_rate"] for r in relaxed)),
                                        ("nonzero_epsilon_max_test_flagged", max(r["test_flagged"] for r in relaxed)),
                                        ("nonzero_epsilon_max_CP_upper", max(r["CP95_upper"] for r in relaxed))]:
                        rows.append({"quantity": name, "dataset": ds, "method": method, "rule": rule, "value": value})
                    for e in EPSILONS:
                        selected = [r for r in operations if r["dataset"] == ds and r["method"] == method
                                    and r["rule"] == rule and r["epsilon"] == e]
                        if rule == "pooled":
                            count = sum(groups[ds, rule, method, e, v][0]["threshold"] <= .05 for v in VARIANTS)
                            rows.append({"quantity": "variants_tau_le_005", "dataset": ds, "method": method,
                                         "rule": rule, "epsilon": e, "value": count, "denominator": 7})
                        else:
                            for seed in SEEDS:
                                count = sum(r["threshold"] <= .05 for r in selected if r["seed"] == seed)
                                rows.append({"quantity": "variants_tau_le_005", "dataset": ds, "method": method,
                                             "rule": rule, "epsilon": e, "seed": seed, "value": count, "denominator": 7})
            rows.append({"quantity": "strict_silent_variant_seed_pairs", "dataset": "both",
                         "method": method, "rule": rule, "value": sum(silence), "denominator": 42})
    return rows


def step4(operations: list[dict]) -> list[dict]:
    rows = []
    for r in operations:
        if r["method"] != "exact" or r["rule"] != "per_model":
            continue
        n, m = r["validation_N_this_seed"], r["test_N"]
        k = budget(r["epsilon"], n) + 1
        rows.append({k0: r[k0] for k0 in ("dataset", "variant", "seed", "epsilon", "threshold",
                     "floor_censored", "test_flagged", "test_N", "test_FP_rate", "CP95_lower", "CP95_upper")} |
                    {"n_validation": n, "order_statistic_k": k, "expected_test_FP_rate": k/(n+1),
                     "expected_test_flagged": m*k/(n+1), "observed_all_test_silent": r["test_flagged"] == 0,
                     "predicted_all_test_silent_strict": n/(n+m) if r["epsilon"] == 0 else "",
                     "observed_minus_expected_FP": r["test_FP_rate"] - k/(n+1),
                     "interpretation": "random source partition; continuous exchangeable scores assumed" if r["dataset"] == "vsb_rarefirst"
                     else "under an exchangeability assumption; original split mechanism unknown",
                     "theory_caveat": "continuous-score, uncensored order-statistic theory; ties/floor and dependence across models limit equality"})
    return rows


def normalized_split(value: str) -> str:
    return "val" if value == "validation" else value


def manifest_records(ds: str) -> list[dict]:
    path = ROOT / "data" / ("vnwoodknot_split" if ds == "vnwoodknot" else "vsb_rarefirst_split") / "manifest.jsonl"
    INPUT_HASHES[path.resolve()] = sha256(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def binary_confusion(images: list[dict], threshold: float) -> dict:
    counts = Counter()
    for image in images:
        positive = bool(image["gt_boxes"])
        prediction = any(float(p["conf"]) >= threshold for p in image["predictions"])
        counts[("T" if positive == prediction else "F") + ("P" if prediction else "N")] += 1
    return {k: counts[k] for k in ("TP", "FN", "FP", "TN")}


def step5(frozen: Frozen, operations: list[dict]) -> list[dict]:
    rows = []
    for ds in DATASETS:
        records = manifest_records(ds)
        for split in ("train", "val", "test"):
            subset = [r for r in records if normalized_split(r["split"]) == split]
            variants = [("manifest", subset)]
            if ds == "vnwoodknot" and split == "train":
                variants.append(("used_training", [r for r in subset if r["image_id"] != "train/2/img_3671"]))
            for scope, part in variants:
                sources = defaultdict(list)
                for r in part:
                    sources[r.get("source_image_id", r["image_id"])].append(r)
                boxes = Counter(a["class_name"] for r in part for a in r["annotations"])
                common = {"row_type": "split_counts", "dataset": ds, "split": split, "scope": scope,
                          "images_or_tiles": len(part), "source_images": len(sources),
                          "defective_images_or_tiles": sum(bool(r["annotations"]) for r in part),
                          "empty_images_or_tiles": sum(not r["annotations"] for r in part),
                          "defective_sources": sum(any(r["annotations"] for r in a) for a in sources.values()),
                          "GT_boxes": sum(boxes.values())}
                rows.append(common)
                rows.extend({**common, "row_type": "class_counts", "class": name, "GT_boxes": boxes[name]}
                            for name in frozen.payload(ds, "baseline", 42, "test")["class_names"])
    for split in ("val", "test"):
        sources, maxima = frozen.maxima("vsb_rarefirst", "baseline", 42, split)
        rows.append({"row_type": "split_counts", "dataset": "vsb_strict_clean", "split": split,
                     "scope": "strict_clean_only", "images_or_tiles": len(sources)*3, "source_images": len(sources),
                     "defective_images_or_tiles": 0, "empty_images_or_tiles": len(sources)*3,
                     "defective_sources": 0, "GT_boxes": 0})
    matrices = []
    for r in operations:
        if r["rule"] != "pooled" or r["method"] != "exact" or r["epsilon"] not in (0, .01):
            continue
        ds, v, s, threshold = r["dataset"], r["variant"], r["seed"], r["threshold"]
        common = {"row_type": "confusion", "dataset": ds, "variant": v, "seed": s,
                  "epsilon": r["epsilon"], "threshold": threshold,
                  "definition": "binary defect presence; predicted positive iff any retained detection, not IoU correctness"}
        images = frozen.payload(ds, v, s, "test")["images"]
        if ds == "vnwoodknot":
            matrices.append({**common, "scope": "all_canonical_test_images", **binary_confusion(images, threshold)})
        else:
            for scope, subset in [("all_rarefirst_test_tiles_NOT_strict_clean", images),
                                  ("defective_rarefirst_test_tiles_only", [x for x in images if x["gt_boxes"]])]:
                matrices.append({**common, "scope": scope, **binary_confusion(subset, threshold)})
            matrices.append({**common, "scope": "strict_clean_test_sources", "TP": 0, "FN": 0,
                             "FP": r["test_flagged"], "TN": r["test_N"] - r["test_flagged"]})
    rows.extend(matrices)
    grouped = defaultdict(list)
    for r in matrices:
        grouped[r["dataset"], r["variant"], r["epsilon"], r["scope"]].append(r)
    for key, items in grouped.items():
        rows.append({"row_type": "confusion_sum_over_seeds", "dataset": key[0], "variant": key[1],
                     "epsilon": key[2], "scope": key[3], "seed": "sum_42_43_44",
                     "threshold": items[0]["threshold"], **{k: sum(r[k] for r in items) for k in ("TP", "FN", "FP", "TN")},
                     "definition": "repeated evaluations of the same test units; not independent observations"})
    return rows


def step6(frozen: Frozen, operations: list[dict]) -> list[dict]:
    rows = []
    groups = group_operations(operations)
    for ds in DATASETS:
        for method in ("exact", "grid01"):
            for e in EPSILONS:
                candidates = {}
                for v in VARIANTS:
                    items = groups[ds, "pooled", method, e, v]
                    val = [frozen.metrics(ds, v, r["seed"], "val", r["threshold"])[0] for r in items]
                    candidates[v] = (items, val)
                for objective in ("retained_AP50_macro", "retained_recall_micro"):
                    scores = [avg(r[objective] for r in candidates[v][1]) for v in VARIANTS]
                    best = max(scores)
                    ties = [v for v, score in zip(VARIANTS, scores) if abs(score - best) <= 1e-12]
                    winner = ties[0]
                    test_scores = [avg(r[objective] for r in candidates[v][0]) for v in VARIANTS]
                    ranks = rankdata(-np.array(test_scores), method="average")
                    items, val = candidates[winner]
                    for v in VARIANTS:
                        rows.append({"row_type": "validation_candidate", "dataset": ds, "method": method,
                                     "epsilon": e, "objective": objective, "variant": v,
                                     "threshold": candidates[v][0][0]["threshold"],
                                     "validation_score": scores[VARIANTS.index(v)], "chosen": v == winner})
                    for r in items:
                        rows.append({"row_type": "chosen_test_seed", "objective": objective,
                                     "validation_selection_score": best, "validation_ties": ";".join(ties),
                                     "test_rank_among_seven": float(ranks[VARIANTS.index(winner)]), **r})
                    rows.append({"row_type": "chosen_summary", "dataset": ds, "method": method,
                                 "epsilon": e, "objective": objective, "variant": winner,
                                 "threshold": items[0]["threshold"], "validation_selection_score": best,
                                 "validation_ties": ";".join(ties), "tie_break": "fixed VARIANTS order; no test information",
                                 "test_rank_among_seven": float(ranks[VARIANTS.index(winner)]),
                                 "test_FP_rate_mean": avg(r["test_FP_rate"] for r in items),
                                 "test_recall_micro_mean": avg(r["retained_recall_micro"] for r in items),
                                 "test_recall_macro_mean": avg(r["retained_recall_macro"] for r in items),
                                 "test_AP50_mean": avg(r["retained_AP50_macro"] for r in items)})
    return rows


def sample_indices(draws: int) -> dict:
    rng = random.Random(DRAW_SEED)
    output = {}
    # Preserve the original figure's RNG stream before drawing additional cases.
    original_variants = ("baseline", "p2_illumination", "a1_crop")
    original_sizes = (25, 50, 75, 150, 300, 600, 996)
    for v in original_variants:
        for size in original_sizes:
            output[v, size] = [np.array(rng.sample(range(996), size), dtype=int) for _ in range(draws)]
    for v in VARIANTS:
        for size in SIZES:
            if (v, size) not in output:
                output[v, size] = [np.array(rng.sample(range(996), size), dtype=int) for _ in range(draws)]
    return output


def step7(frozen: Frozen, draws: int) -> tuple[int, list[dict]]:
    path = OUTPUT / "step07_independent_batch.csv"
    fields = ["row_type", "variant", "n_validation_sources", "draw", "rule", "seed", "epsilon",
              "threshold", "floor_censored", "validation_flagged", "validation_evaluations",
              "test_flagged", "test_N", "test_FP_rate", "CP95_lower", "CP95_upper",
              "theoretical_k", "theoretical_expected_FP_rate", "theory_applicability",
              "threshold_median", "threshold_p025", "threshold_p975", "mean_test_FP_rate",
              "draws", "RNG_seed", "independent_test_sources"]
    subsets = sample_indices(draws)
    summaries, total = [], 0
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for v in VARIANTS:
            ids, val = frozen.validation("vsb_rarefirst", v)
            tests = [frozen.maxima("vsb_rarefirst", v, s, "test")[1] for s in SEEDS]
            for size in SIZES:
                grouped = defaultdict(list)
                for draw, subset in enumerate(subsets[v, size]):
                    selected = val[:, subset]
                    for e in EPSILONS:
                        pooled = select_maxima(selected, e, "exact")
                        for rule in ("pooled", "per_model"):
                            for i, seed in enumerate(SEEDS):
                                sel = pooled if rule == "pooled" else select_maxima(selected[i], e, "exact")
                                t = sel["threshold"]
                                ktest = int(np.count_nonzero(tests[i] >= t))
                                lo, hi = cp(ktest, 996)
                                theory_k = budget(e, size) + 1
                                row = {"row_type": "draw", "variant": v, "n_validation_sources": size,
                                       "draw": draw, "rule": rule, "seed": seed, "epsilon": e,
                                       "threshold": t, "floor_censored": sel["floor_censored"],
                                       "validation_flagged": sel["validation_flags"],
                                       "validation_evaluations": sel["selection_units_with_seed_repeats"],
                                       "test_flagged": ktest, "test_N": 996, "test_FP_rate": ktest/996,
                                       "CP95_lower": lo, "CP95_upper": hi,
                                       "theoretical_k": theory_k if rule == "per_model" else "",
                                       "theoretical_expected_FP_rate": theory_k/(size+1) if rule == "per_model" else "",
                                       "theory_applicability": "per-model exchangeable continuous scores" if rule == "per_model"
                                       else "not k/(3n+1): seed scores on the same boards are dependent",
                                       "RNG_seed": DRAW_SEED, "independent_test_sources": 996}
                                writer.writerow(row)
                                grouped[rule, seed, e].append((t, ktest/996))
                                total += 1
                for (rule, seed, e), values in grouped.items():
                    t, fp = np.array(values).T
                    theory_k = budget(e, size) + 1
                    row = {"row_type": "summary", "variant": v, "n_validation_sources": size,
                           "rule": rule, "seed": seed, "epsilon": e,
                           "threshold_median": float(np.median(t)), "threshold_p025": float(np.percentile(t, 2.5)),
                           "threshold_p975": float(np.percentile(t, 97.5)), "mean_test_FP_rate": float(np.mean(fp)),
                           "theoretical_k": theory_k if rule == "per_model" else "",
                           "theoretical_expected_FP_rate": theory_k/(size+1) if rule == "per_model" else "",
                           "theory_applicability": "per-model exchangeable continuous scores" if rule == "per_model"
                           else "not applicable to pooled correlated seed observations",
                           "draws": draws, "RNG_seed": DRAW_SEED, "independent_test_sources": 996}
                    writer.writerow(row)
                    summaries.append(row)
                    total += 1
            print(f"Step 7: {v}, all 11 sizes complete", flush=True)
    return total, summaries


def step8(frozen: Frozen) -> list[dict]:
    rows = []
    for ds in DATASETS:
        for v in ("a1_crop", "a2_colorjitter", "p4_a4_combined"):
            for method in ("grid05", "grid01", "exact"):
                selections = {role: select_maxima(frozen.validation(ds, v, role)[1], 0, method)
                              for role in ("primary", "deprecated")}
                for seed in SEEDS:
                    new, _ = frozen.metrics(ds, v, seed, "test", selections["primary"]["threshold"])
                    old, _ = frozen.metrics(ds, v, seed, "test", selections["deprecated"]["threshold"], "deprecated")
                    rows.append({"dataset": ds, "variant": v, "seed": seed, "method": method,
                                 "rule": "pooled", "epsilon": 0, "clean_unit": "source" if ds == "vsb_rarefirst" else "image",
                                 "corrected_tau": selections["primary"]["threshold"],
                                 "deprecated_tau": selections["deprecated"]["threshold"],
                                 "corrected_tau_label": selections["primary"]["threshold_label"],
                                 "deprecated_tau_label": selections["deprecated"]["threshold_label"],
                                 **{"corrected_"+k: x for k, x in new.items()},
                                 **{"deprecated_"+k: x for k, x in old.items()},
                                 **{"delta_"+k: new[k]-old[k] for k in ("retained_recall_micro", "retained_recall_macro", "retained_AP50_macro")}})
    return rows


def phash(path: Path) -> int:
    with Image.open(path) as im:
        pixels = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    transformed = dct(dct(pixels, axis=0), axis=1)[:8, :8]
    bits = (transformed > np.median(transformed)).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def step9() -> list[dict]:
    path = ROOT / "revised/datasets_rebuilt/canonical/vnwoodknot/materialized_samples.csv"
    samples = read_csv(path)
    rows, images, missing = [], [], []
    for r in samples:
        source = Path(r["target_image"])
        if not source.is_file():
            source = Path(r["source_image"])
        if not source.is_file():
            missing.append(r["image_id"])
            continue
        images.append({"id": r["image_id"], "split": r["split"], "path": source,
                       "clean": int(r["num_labels"]) == 0, "hash": phash(source)})
    if missing:
        rows.extend({"row_type": "missing_image", "image_id": x, "status": "MISSING"} for x in missing)
    digests = {}
    counts = Counter()
    for i, a in enumerate(images):
        for b in images[i+1:]:
            if a["split"] == b["split"]:
                continue
            pair = "-".join(sorted([a["split"], b["split"]]))
            distance = (a["hash"] ^ b["hash"]).bit_count()
            if distance > 8:
                continue
            for x in (a, b):
                if x["path"] not in digests:
                    digests[x["path"]] = sha256(x["path"])
            group = "both_clean" if a["clean"] and b["clean"] else "mixed_clean_defective" if a["clean"] != b["clean"] else "both_defective"
            counts[pair, group] += 1
            rows.append({"row_type": "candidate_pair", "split_pair": pair, "pair_group": group,
                         "image_a": a["id"], "image_b": b["id"], "path_a": str(a["path"]), "path_b": str(b["path"]),
                         "clean_a": a["clean"], "clean_b": b["clean"], "phash_a": f"{a['hash']:016x}",
                         "phash_b": f"{b['hash']:016x}", "hamming_distance": distance,
                         "SHA256_equal": digests[a["path"]] == digests[b["path"]],
                         "interpretation": "candidate for visual inspection; pHash similarity alone is not proof of the same board"})
    rows.extend({"row_type": "summary", "split_pair": pair, "pair_group": group,
                 "candidate_count": counts[pair, group]}
                for pair in ("train-val", "test-train", "test-val")
                for group in ("both_clean", "mixed_clean_defective", "both_defective"))
    rows.append({"row_type": "coverage", "status": "PASS" if not missing and len(images) == 1514 else "INCOMPLETE",
                 "images_hashed": len(images), "missing_images": len(missing), "expected_used_images": 1514,
                 "clean_images_hashed": sum(r["clean"] for r in images),
                 "defective_images_hashed": sum(not r["clean"] for r in images),
                 "excluded_record": "train/2/img_3671", "algorithm": "64-bit pHash: EXIF transpose, grayscale 32x32 LANCZOS, unnormalised 2D DCT, 8x8 median including DC"})
    return rows


def step10(g3: Path) -> list[dict]:
    expected = [g3 / "predictions/vnwoodknot" / split / f"{v}_seed{s}_predictions.json"
                for split in ("val", "test") for v in ("baseline", "a1_crop", "a2_colorjitter") for s in SEEDS]
    missing = [p for p in expected if not p.is_file()]
    if missing:
        return [{"status": "not run: artifacts missing", "missing_path": str(p)} for p in missing]
    from scripts import threshold_analysis as ta
    output = []
    for v in ("baseline", "a1_crop", "a2_colorjitter"):
        val, test = [], []
        for s in SEEDS:
            pair = []
            for split in ("val", "test"):
                p = g3 / "predictions/vnwoodknot" / split / f"{v}_seed{s}_predictions.json"
                d = json.loads(p.read_text())
                INPUT_HASHES[p.resolve()] = sha256(p)
                pair.append(d)
            val.append(np.array([max((float(p["conf"]) for p in im["predictions"]), default=0)
                                 for im in pair[0]["images"] if im["is_knot_free"]]))
            test.append(pair[1])
        matrix = np.stack(val)
        for method in ("exact", "grid01"):
            for rule in ("pooled", "per_model"):
                for e in EPSILONS:
                    for i, seed in enumerate(SEEDS):
                        sel = select_maxima(matrix if rule == "pooled" else matrix[i], e, method)
                        m, clean = ta.evaluate_prediction_set(test[i], threshold=sel["threshold"], iou_threshold=.5)
                        k, n = int(clean.sum()), len(clean)
                        output.append({"row_type": "operating", "dataset": "vnwoodknot", "variant": v,
                                       "seed": seed, "method": method, "rule": rule, "epsilon": e, **sel,
                                       "test_flagged": k, "test_N": n, "test_FP_rate": k/n,
                                       "CP95_lower": cp(k,n)[0], "CP95_upper": cp(k,n)[1], **m})
        for method in ("exact", "grid01"):
            for rule in ("pooled", "per_model"):
                strict = [r for r in output if r.get("row_type") == "operating" and r["variant"] == v
                          and r["method"] == method and r["rule"] == rule and r["epsilon"] == 0]
                output.append({"row_type": "silent_pairs", "variant": v, "method": method, "rule": rule,
                               "silent": sum(r["test_flagged"] == 0 for r in strict), "denominator": 3})
    for method in ("exact", "grid01"):
        for rule in ("pooled", "per_model"):
            values = {}
            for e in EPSILONS:
                values[e] = [avg(float(r["ap50"]) for r in output if r.get("row_type") == "operating"
                                 and r["method"] == method and r["rule"] == rule and r["epsilon"] == e
                                 and r["variant"] == v) for v in ("baseline", "a1_crop", "a2_colorjitter")]
            for e in (.01, .02):
                output.append({"row_type": "spearman", "method": method, "rule": rule, "epsilon": e,
                               "rho": float(spearmanr(values[0], values[e]).statistic)})
    return output


def report(frozen: Frozen, tables: dict, steps7: list[dict], manuscript: Path) -> None:
    operations = tables[2]
    groups = group_operations(operations)
    text = subprocess.run(["pdftotext", "-layout", str(manuscript), "-"], check=True,
                          text=True, capture_output=True).stdout
    INPUT_HASHES[manuscript.resolve()] = sha256(manuscript)
    pages = text.split("\f")
    locate = lambda phrase: ", ".join(str(i+1) for i, p in enumerate(pages) if phrase in p) or "not located"
    lines = ["# Offline revision analysis", "", "## Scope and regression", "",
             f"Source manuscript: `{manuscript}` (SHA-256 `{INPUT_HASHES[manuscript.resolve()]}`).",
             f"Frozen generation: `{frozen.root}`. No training, inference, or source-result modification.",
             "Step 0 passed all reference checks. New per-class accounting uses the imported AP estimator and is validated against the imported full evaluator over all 19 original grid thresholds, every primary/deprecated canonical val/test export.",
             "The old Table 8 caption correlations reproduce when ranks are formed from the printed three-decimal AP values. In particular, the VSB .01 A1/P4 tie is created by rounding (rho .018); the unrounded old correlation is .035714. All NEW rank correlations use unrounded AP, with average ranks only for genuine ties.",
             "The following replacement convention is pooled exact source/image-level selection. Grid01, original-grid05, and per-model results are explicitly separate in the CSVs.",
             "", "## Table 7: all pooled strict cells (old grid05 -> exact)", "",
             f"Manuscript Table 7: PDF page(s) {locate('Table 7 Operational')}; source: `step02_thresholds.csv`.",
             "", "| Dataset | Variant | tau | Mean test FP rate | Micro recall | Macro AP50 |",
             "|---|---|---|---|---|---|"]
    fmt = lambda x: f"{x:.9g}"
    for ds in DATASETS:
        for v in VARIANTS:
            old, new = groups[ds,"pooled","grid05",0,v], groups[ds,"pooled","exact",0,v]
            cells = [f"{old[0]['threshold']:.2f} -> {new[0]['threshold_label']}"]
            for k in ("test_FP_rate", "retained_recall_micro", "retained_AP50_macro"):
                cells.append(f"{avg(r[k] for r in old):.6f}+/-{sd(r[k] for r in old):.6f} -> {avg(r[k] for r in new):.6f}+/-{sd(r[k] for r in new):.6f}")
            lines.append(f"| {ds} | {v} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Table 8: every nonzero pooled operating point", "",
                  f"Manuscript Table 8: PDF page(s) {locate('Table 8 Selected')}; old values use the original tile-level criterion; new values use source-level VSB selection and exact thresholds. Source: `step02_thresholds.csv` and `step00_regression.csv`.",
                  "", "| Dataset | Variant | epsilon | Old tau / AP50 | Exact tau / AP50 | Grid01 tau / AP50 |",
                  "|---|---|---:|---|---|---|"])
    for ds in DATASETS:
        for v in VARIANTS:
            for e in (.01,.02,.05):
                t = select_maxima(frozen.validation(ds,v,level="tile")[1],e,"grid05")["threshold"]
                oldap = avg(frozen.metrics(ds,v,s,"test",t)[0]["retained_AP50_macro"] for s in SEEDS)
                n, g = groups[ds,"pooled","exact",e,v], groups[ds,"pooled","grid01",e,v]
                lines.append(f"| {ds} | {v} | {e} | {t:.2f} / {oldap:.6f} | {n[0]['threshold_label']} / {avg(r['retained_AP50_macro'] for r in n):.6f} | {g[0]['threshold']:.2f} / {avg(r['retained_AP50_macro'] for r in g):.6f} |")
    lines.extend(["", "## Table 9: thresholds and delta retained recall", "",
                  f"Manuscript Table 9: PDF page(s) {locate('Table 9 Effect')}; source: `step08_deprecated.csv`.",
                  "", "| Dataset | Variant | Old corrected/deprecated tau | Exact corrected/deprecated tau | Delta micro recall old -> exact |",
                  "|---|---|---|---|---|"])
    for ds in DATASETS:
        for v in ("a1_crop","a2_colorjitter","p4_a4_combined"):
            a = [r for r in tables[8] if r["dataset"]==ds and r["variant"]==v and r["method"]=="grid05"]
            b = [r for r in tables[8] if r["dataset"]==ds and r["variant"]==v and r["method"]=="exact"]
            lines.append(f"| {ds} | {v} | {a[0]['corrected_tau']:.2f}/{a[0]['deprecated_tau']:.2f} | {b[0]['corrected_tau_label']}/{b[0]['deprecated_tau_label']} | {avg(r['delta_retained_recall_micro'] for r in a):.6f}+/-{sd(r['delta_retained_recall_micro'] for r in a):.6f} -> {avg(r['delta_retained_recall_micro'] for r in b):.6f}+/-{sd(r['delta_retained_recall_micro'] for r in b):.6f} |")
    lines.extend(["", "## Appendix Table A1: every VN per-model strict entry", "",
                  f"PDF page(s) {locate('Table A1')}; source: `step02_thresholds.csv`, rule=per_model, epsilon=0.",
                  "", "| Variant | Seed | Old tau / micro recall / macro AP50 | Exact tau / micro recall / macro AP50 |",
                  "|---|---:|---|---|"])
    for v in VARIANTS:
        old = groups["vnwoodknot", "per_model", "grid05", 0, v]
        new = groups["vnwoodknot", "per_model", "exact", 0, v]
        for a, b in zip(old, new):
            lines.append(f"| {v} | {a['seed']} | {a['threshold']:.2f} / {a['retained_recall_micro']:.6f} / {a['retained_AP50_macro']:.6f} | {b['threshold_label']} / {b['retained_recall_micro']:.6f} / {b['retained_AP50_macro']:.6f} |")
    lines.extend(["", "## Appendix Table A2: every VN held-out FP count", "",
                  f"PDF page(s) {locate('Table A2 VNWoodKnot')}; source: `step02_thresholds.csv`. Counts are seed42/43/44 out of 75 each. The old combined .01/.02 column must be split because exact thresholds can differ.",
                  "", "| Variant | epsilon | Old counts | Exact counts |", "|---|---:|---|---|"])
    for v in VARIANTS:
        for e in (.01, .02, .05):
            a = groups["vnwoodknot", "pooled", "grid05", e, v]
            b = groups["vnwoodknot", "pooled", "exact", e, v]
            lines.append(f"| {v} | {e} | {'/'.join(str(r['test_flagged']) for r in a)} | {'/'.join(str(r['test_flagged']) for r in b)} |")
    lines.extend(["", "## Abstract, Results, Discussion and appendix replacement claims", "",
                  "Source: `step03_replacement_numbers.csv`. Report each rule/grid explicitly; do not mix its numbers with the old grid. Values below concern pooled exact selection.", ""])
    old_quantities = {("vsb_rarefirst","strict_AP50_max_min_ratio",None):"3.7", ("vsb_rarefirst","strict_AP50_min",None):"0.093",
                      ("vsb_rarefirst","strict_AP50_max",None):"0.340", ("vnwoodknot","strict_silent_variant_seed_pairs",None):"12/21",
                      ("vsb_rarefirst","strict_silent_variant_seed_pairs",None):"14/21", ("both","strict_silent_variant_seed_pairs",None):"26/42",
                      ("vnwoodknot","spearman_strict_vs_epsilon",.01):"0.179", ("vsb_rarefirst","spearman_strict_vs_epsilon",.01):"0.018",
                      ("vsb_rarefirst","spearman_strict_vs_epsilon",.02):"-0.286", ("vsb_rarefirst","nonzero_epsilon_test_FP_min",None):"0.8%",
                      ("vsb_rarefirst","nonzero_epsilon_test_FP_max",None):"18.7%",
                      ("vnwoodknot","nonzero_epsilon_test_FP_max",None):"2/75 = 2.67%",
                      ("vnwoodknot","nonzero_epsilon_max_test_flagged",None):"2",
                      ("vnwoodknot","nonzero_epsilon_max_CP_upper",None):"0.093"}
    for r in tables[3]:
        if r["rule"] != "pooled" or r["method"] != "exact":continue
        key=(r["dataset"],r["quantity"],r.get("epsilon"))
        old=old_quantities.get(key,"additional statistic")
        new_value = f"{100*r['value']:.6f}%" if r['quantity'] in ('nonzero_epsilon_test_FP_min','nonzero_epsilon_test_FP_max') else fmt(r['value'])
        epsilon_label = r.get('epsilon', 'nonzero sweep' if r['quantity'].startswith('nonzero') else 'strict')
        lines.append(f"- {r['dataset']} {r['quantity']} epsilon={epsilon_label}: **{old} -> {new_value}**" + (f"/{r['denominator']}" if 'denominator' in r else "") + ".")
    lines.extend(["", "### Grid01 sensitivity beside exact selection", "",
                  "| Dataset | Statistic | Grid01 | Exact |", "|---|---|---|---|"])
    for ds in (*DATASETS, "both"):
        for name in ("strict_silent_variant_seed_pairs", "strict_AP50_max_min_ratio", "spearman_strict_vs_epsilon"):
            for e in ((.01,.02) if name == "spearman_strict_vs_epsilon" else (None,)):
                found = [r for r in tables[3] if r['dataset']==ds and r['rule']=='pooled' and r['quantity']==name and r.get('epsilon')==e]
                a = next((r for r in found if r['method']=='grid01'), None)
                b = next((r for r in found if r['method']=='exact'), None)
                if a and b:lines.append(f"| {ds} | {name} epsilon={e} | {fmt(a['value'])} | {fmt(b['value'])} |")
    lines.extend(["", "Locations: Abstract p.1; Sections 5.2-5.3, 6.2 and 6.4; Table 8 caption; Appendix A/Table A1 and its per-seed thresholds; Appendix B.1. Every affected individual threshold and mean+SD is in step02; per-class replacements are in step01.",
                  "The original 0.05-grid binding counts remain diagnostics of that grid, not counts newly attributed to the exact selection. Step02 records both the original binding count and exact maximum gaps.",
                  "The strict-silence counts change substantially with grid refinement, particularly on VSB. Coarse-grid rounding added conservatism. Keep empirical grid sensitivity separate from a claim of inherent detector performance.",
                  "", "## Metric definitions and AP bound", "",
                  "Retained recall is micro TP/GT; macro recall averages per-class recall; retained AP50 is the unweighted mean per-class AP using core.compute_ap_ultralytics_8460. Canonical ranked detection pools, including empty-label canonical images, are preserved for regression consistency. The additional VSB strict-clean collection is used ONLY for clean selection/test alarms. The 276 empty-label rare-first tiles NEVER enter the strict-clean denominator.",
                  f"Per-class AP50 <= recall + 1/101 checks: {sum(r.get('row_type')=='class' for r in tables[1])} checks, all passed.",
                  "At high precision, per-class AP approaches per-class recall; macro AP need not equal pooled micro recall. Replace the blanket Appendix B.1 AP/micro-recall explanation.",
                  "", "## Order statistics and independent batch", "",
                  "The strict per-model, continuous/exchangeable order-statistic prediction is P(all m test units silent)=n/(n+m), which is 0.5 at equal half sizes. E[test FP rate]=k/(n+1), k=floor(epsilon*n)+1. These are repeated-sampling expectations, not promises for one split. Floating-point ties and export-floor censoring can make the continuous-score equality inexact. VN is explicitly conditional on an unverified exchangeability assumption.",
                  "The pooled three-seed observations are dependent because the same boards recur across models. Do NOT replace n by 3n in the per-model theory. The pooled rows in step07 intentionally have no k/(n+1) prediction; corresponding per-model rows supply the valid theoretical comparator.",
                  "Step07 uses 200 draws per size, all seven variants and all four epsilons, with independent held-out test evaluation per draw. Its 95% threshold ranges are descriptive subsampling ranges, not confidence intervals. CP intervals concern held-out per-model board counts only.",
                  "Original random.Random(20260817) streams for baseline/P2/A1 at sizes 25,50,75,150,300,600,996 are generated first, exactly in the figure's original loop order. Additional sizes/variants continue the same stream. Epsilons and selection rules share each subset.",
                  "", "### Per-model exact theory versus this held-out split", "",
                  "| Dataset | epsilon | Expected FP rate | Observed mean FP rate | Strict silent pairs / 21 |", "|---|---:|---:|---:|---|"])
    for ds in DATASETS:
        for e in EPSILONS:
            a = [r for r in tables[4] if r['dataset']==ds and r['epsilon']==e]
            lines.append(f"| {ds} | {e} | {avg(r['expected_test_FP_rate'] for r in a):.6f} | {avg(r['test_FP_rate'] for r in a):.6f} | {sum(r['observed_all_test_silent'] for r in a) if e == 0 else '-'} |")
    lines.extend(["These 21 models share test boards, so their silence indicators are not independent Bernoulli trials; 21-fold binomial significance calculations would be inappropriate.",
                  "", "### Clean-set size and independent batch (strict criterion)", "",
                  "| Selection rule | Validation sources | Mean held-out FP rate over variants/seeds/draws | Per-model theory |",
                  "|---|---:|---:|---|"])
    for rule in ("pooled", "per_model"):
        for size in (25,75,300,996):
            a = [r for r in steps7 if r['rule']==rule and r['n_validation_sources']==size and r['epsilon']==0]
            theory = f"{1/(size+1):.6f}" if rule == 'per_model' else 'not applicable to correlated pooled seeds'
            lines.append(f"| {rule} | {size} | {avg(r['mean_test_FP_rate'] for r in a):.6f} | {theory} |")
    lines.extend([
                  "", "## Validation-only pipeline selection", "",
                  "Step06 selects the variant and its own clean-validation threshold using mean validation AP50 or micro recall only. Test ranks are diagnostic comparisons computed after selection. Ties use the predeclared variant order, never test scores. This reuses the same validation data for checkpoint/pipeline selection; it is not an additional independent tuning validation set.",
                  "", "| Dataset | epsilon | Validation objective | Selected variant | Test AP50 | Test micro recall | Test rank for objective |",
                  "|---|---:|---|---|---:|---:|---:|"])
    for r in tables[6]:
        if r['row_type']=='chosen_summary' and r['method']=='exact':
            lines.append(f"| {r['dataset']} | {r['epsilon']} | {r['objective']} | {r['variant']} | {r['test_AP50_mean']:.6f} | {r['test_recall_micro_mean']:.6f} | {r['test_rank_among_seven']:.1f} |")
    lines.extend([
                  "", "## Confusion matrices and dataset counts", "",
                  "Step05 matrices concern binary defect presence, not object-level localisation/class confusion. A unit is predicted positive if any detection survives. VSB strict-clean sources are all negative, so only FP/TN are defined there; defective rare-first tiles are all positive, so their subset has only TP/FN. A separately labelled full rare-first tile matrix includes its 276 empty tiles but is never called strict-clean. Sums over seeds repeat the same units and are not independent-sample binomial denominators.",
                  "", "## Near duplicates and remaining artifacts", ""])
    coverage=next(r for r in tables[9] if r["row_type"]=="coverage")
    pairs=[r for r in tables[9] if r["row_type"]=="candidate_pair"]
    lines.extend([f"VN pHash coverage: {coverage['images_hashed']}/1514 used images; {len(pairs)} cross-split candidates at Hamming<=8, including {sum(r['pair_group']=='both_clean' for r in pairs)} clean-clean pairs; byte-identical pairs: {sum(r['SHA256_equal'] for r in pairs)}. See step09. Similar wood texture can produce false candidate matches; visual/source-identity review is required before asserting physical-board leakage.",
                  "Faster R-CNN: " + ("not run: artifacts missing" if any(r.get('status')=='not run: artifacts missing' for r in tables[10]) else "Steps 2-3 repeated using the imported Faster R-CNN retained evaluator") + ".",
                  "The existing manuscript epoch-shift and clean-image-ablation claims are outside this requested threshold analysis and were NOT silently certified or repaired by it.",
                  "", "## Reproduction", "",
                  "`PYTHONDONTWRITEBYTECODE=1 python analysis/revision/run_offline_revision.py --manuscript /path/to/Negative_Aware_DAI.pdf`",
                  f"Runtime: Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}; actual audit interpreter: `{sys.executable}`.",
                  "Imported source: analysis.analyze_generation.evaluate_detection_payload / compute_ap_ultralytics_8460; analysis.offline_audit_analysis.unit_maxima; optional scripts.threshold_analysis.evaluate_prediction_set for Faster R-CNN. No bootstrap computation is called.",
                  "", "## Input integrity", "", f"{len(INPUT_HASHES)} source files hashed before use and rechecked after computation; all unchanged."])
    for path, digest in INPUT_HASHES.items():
        if sha256(path) != digest:raise RuntimeError(f"Input changed during analysis: {path}")
    (OUTPUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-root", type=Path, default=ROOT / "revised/generations/access_r1_g2")
    parser.add_argument("--fasterrcnn-root", type=Path, default=ROOT / "revised/generations/access_r1_g3_fasterrcnn")
    parser.add_argument("--manuscript", type=Path, default=Path.home() / "Downloads/Negative_Aware_DAI.pdf")
    parser.add_argument("--subsample-draws", type=int, default=200)
    args = parser.parse_args()
    if args.subsample_draws != 200:
        raise SystemExit("This analysis fixes 200 draws to preserve the requested protocol and original RNG stream")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in (Path(__file__), Path(core.__file__), Path(legacy.__file__)):
        INPUT_HASHES[path.resolve()] = sha256(path)
    print(f"Inputs read-only: {args.generation_root}; output: {OUTPUT}", flush=True)
    frozen = Frozen(args.generation_root)
    checks, passed = step0(frozen)
    write_csv("step00_regression.csv", checks)
    print(f"STEP 0: {'PASS' if passed else 'FAIL'}, {len(checks)} checks", flush=True)
    if not passed:
        (OUTPUT / "REPORT.md").write_text("# STOP\n\nStep 0 failed. No later analysis was run. Inspect step00_regression.csv.\n")
        raise SystemExit(2)
    operations = operating_rows(frozen)
    tables = {0: checks, 2: operations}
    tables[1] = step1(frozen, operations)
    tables[3] = step3(operations)
    tables[4] = step4(operations)
    tables[5] = step5(frozen, operations)
    tables[6] = step6(frozen, operations)
    tables[8] = step8(frozen)
    names = {1:"metric_definitions",2:"thresholds",3:"replacement_numbers",4:"order_statistics",
             5:"counts_confusion",6:"validation_pipeline_selection",8:"deprecated"}
    for i, name in names.items():
        write_csv(f"step{i:02d}_{name}.csv", tables[i])
        print(f"Step {i}: {len(tables[i])} rows", flush=True)
    print("Step 7: starting independent-batch subsampling", flush=True)
    count7, summaries7 = step7(frozen, args.subsample_draws)
    print(f"Step 7: {count7} rows", flush=True)
    print("Step 9: hashing canonical VN images (CPU)", flush=True)
    tables[9] = step9()
    write_csv("step09_near_duplicates.csv", tables[9])
    tables[10] = step10(args.fasterrcnn_root)
    write_csv("step10_fasterrcnn.csv", tables[10])
    report(frozen, tables, summaries7, args.manuscript)
    descriptions = {
        "step00_regression.csv":"Gate: original evaluator equivalence across all original grid points, Tables 7/8/9 regression, and tile-to-source threshold changes.",
        "step01_metric_definitions.csv":"Run and class rows: micro/macro recall, macro/class AP, and per-class AP bound. Includes both rules and all grids plus legacy tile selections.",
        "step02_thresholds.csv":"Every primary per-seed operating point: methods exact/grid01/grid05; pooled/per_model; eps=0/.01/.02/.05; CP intervals, micro/macro recall, macro AP, gaps and original binding counts.",
        "step03_replacement_numbers.csv":"Ranges/ratios, silence counts, rank correlations and counts at tau<=.05, separately by method and rule.",
        "step04_order_statistics.csv":"Per-model exact observed vs continuous/exchangeable order-statistic expectations; VN assumptions explicitly labelled.",
        "step05_counts_confusion.csv":"Split/class counts and binary presence confusion matrices, per seed and summed; strict/eps=.01 pooled exact selections.",
        "step06_validation_pipeline_selection.csv":"Validation-only candidates and winners by AP/micro recall, with locked held-out outcomes and test ranks.",
        "step07_independent_batch.csv":"Draw and summary rows, all 7 VSB variants x 11 sizes x 200 draws x 4 epsilons x 2 rules x 3 seeds; held-out 996 sources independent of each draw. Includes per-model theory, not invalid pooled IID theory.",
        "step08_deprecated.csv":"Corrected vs 18 deprecated runs on identical canonical test data; pooled strict, exact/grid01/grid05, source-level VSB clean selection.",
        "step09_near_duplicates.csv":"Cross-split VN pHash candidates, clean-pair grouping, SHA256 equality and coverage; not a verified physical-board leakage claim.",
        "step10_fasterrcnn.csv":"Conditional Faster R-CNN analysis, or explicit missing-artifact rows."}
    readme = ["# Offline revision outputs", "", "Generated only from saved detections, manifests and existing VN image pixels. No training or inference.", ""]
    readme.extend(f"- `{name}`: {description}" for name, description in descriptions.items())
    readme.extend(["", "`REPORT.md` maps original manuscript claims to replacement values and describes assumptions and limitations.",
                   "Run: `PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 analysis/revision/run_offline_revision.py --manuscript /Users/ntkhanh/Downloads/Negative_Aware_DAI.pdf`. Portable requirements: Python >=3.10, NumPy, SciPy, Pillow and the pdftotext executable. No torch/GPU dependency is used in Steps 0-9.",
                   "Tests: `PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 -m unittest analysis.revision.test_offline_revision -v`.",
                   "All confidence intervals are two-sided 95% Clopper-Pearson. Across-seed SD is descriptive run variation, not a binomial CI. Step07 95% ranges are subsampling percentiles, not bootstrap or confidence intervals.",
                   "Exact thresholds use float32 nextafter above the (K+1)-th largest max. A threshold below the available export floor is displayed as <=0.001 (export floor), evaluated at 0.001, and marked censored. A zero image score means no detection at/above the export floor, not proven zero underlying model confidence.",
                   "VSB clean units are source IDs from vsb_strict_clean only. All three tiles of each source stay together. No rare-first empty tile is used as a strict-clean unit.",
                   "Row-type columns distinguish detail, summary, class-count and confusion records in the same per-step CSV. Filter them before aggregating to avoid double counting.",
                   "The binary confusion matrices classify presence of any defect, not localization/class correctness; object-level TP/FP remain in step02.",
                   "Training image img_3671 is explicitly excluded from the used VN training split; raw manifest and used split counts are distinguished in step05.",
                   "AP definitions preserve the imported YOLO estimator and canonical ranked image pool. Steps 0-9 do not alter existing tables or manuscript. Faster R-CNN uses its existing estimator only if all exports are restored."])
    (OUTPUT / "README.md").write_text("\n".join(readme)+"\n", encoding="utf-8")
    print("ALL OFFLINE STEPS COMPLETE; source hashes unchanged", flush=True)


if __name__ == "__main__":
    main()
