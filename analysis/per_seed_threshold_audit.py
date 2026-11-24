#!/usr/bin/env python3
"""Per-seed (unpooled) operating-threshold selection and held-out reporting.

Audits the seed-averaged selection rule in Eq. (3): the paper selects a
single threshold by averaging the clean-image false-positive rate across the
three seeds, which bounds the *seed-averaged* rate but does not guarantee
that every individual seed satisfies the tolerance. This script selects the
operating threshold independently for EACH seed from that seed's own
validation clean-image behaviour, then reports held-out test performance at
that seed-specific threshold, alongside the existing seed-averaged ("shared
threshold") analysis already published in Tables 9/10 (tab:opsel /
tab:sensitivity) and Table 11 (tab:opsel-vsb).

This performs NO training or inference: it reads the same frozen,
already-exported prediction JSON payloads (saved DetectionValidator TP
masks) used by analysis/offline_audit_analysis.py, and reuses the exact
same AP/metric computation (core.evaluate_detection_payload) and the same
clean-unit counting logic (offline_audit_analysis.unit_counts), so the
numbers are directly comparable to every other table in the paper.
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis import analyze_generation as core
from analysis import offline_audit_analysis as roa

GENERATION_ROOT = PROJECT_ROOT / "rebuilt" / "generations" / "yolo_generation_v1"
OUTPUT_DIR = PROJECT_ROOT / "rebuilt" / "analysis" / "yolo_generation_v1" / "offline_audits"

THRESHOLDS = core.THRESHOLDS
EPSILONS = core.EPSILONS
VARIANTS = core.VARIANTS
VARIANT_LABELS = core.VARIANT_LABELS
SEEDS = core.SEEDS


def avg(values):
    values = list(values)
    return statistics.fmean(values) if values else float("nan")


def sd(values):
    values = list(values)
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def binomial_ci(k: int, n: int):
    return roa.binomial_intervals(k, n)


def select_threshold_single_seed(payload_val, epsilon: float, level: str):
    """Lowest grid threshold at which THIS SEED ALONE satisfies epsilon."""
    for threshold in THRESHOLDS:
        counts = roa.unit_counts(payload_val, threshold, level)
        if not counts:
            raise RuntimeError("empty clean validation unit set")
        rate = sum(v > 0 for v in counts.values()) / len(counts)
        qualifies = (rate == 0.0) if epsilon == 0.0 else (rate <= epsilon)
        if qualifies:
            return threshold, rate
    raise RuntimeError(f"no qualifying per-seed threshold at epsilon={epsilon}")


def run_dataset(dataset: str, level: str, payloads) -> list[dict[str, Any]]:
    rows = []
    for variant in VARIANTS:
        for epsilon in EPSILONS:
            per_seed_thresholds = []
            for seed in SEEDS:
                val_clean = payloads[roa.clean_payload_key(dataset, variant, seed, "val")]
                tau, val_rate = select_threshold_single_seed(val_clean, epsilon, level)
                per_seed_thresholds.append(tau)

                test_clean = payloads[roa.clean_payload_key(dataset, variant, seed, "test")]
                test_counts = roa.unit_counts(test_clean, tau, level)
                n_clean = len(test_counts)
                k_fp = sum(v > 0 for v in test_counts.values())
                cp_low, cp_high, w_low, w_high = binomial_ci(k_fp, n_clean)

                detection_test = payloads[(dataset, variant, seed, "test")]
                metrics = core.evaluate_detection_payload(detection_test, tau, 0.50)

                rows.append({
                    "dataset": dataset,
                    "variant": variant,
                    "variant_label": VARIANT_LABELS[variant],
                    "epsilon": epsilon,
                    "seed": seed,
                    "selection_mode": "per_seed",
                    "selected_threshold": tau,
                    "validation_fp_rate_this_seed": val_rate,
                    "test_n_clean": n_clean,
                    "test_fp_units": k_fp,
                    "test_fp_rate": k_fp / n_clean if n_clean else float("nan"),
                    "test_fp_rate_cp95_lower": cp_low,
                    "test_fp_rate_cp95_upper": cp_high,
                    "retained_recall": metrics["recall"],
                    "retained_mAP50": metrics["mAP50"],
                    "retained_precision": metrics["precision"],
                })
            # record the within-variant spread of the independently-chosen thresholds
            spread = max(per_seed_thresholds) - min(per_seed_thresholds)
            for row in rows[-3:]:
                row["per_seed_threshold_spread"] = round(spread, 2)
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    keyed: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        keyed.setdefault((row["dataset"], row["variant"], row["epsilon"]), []).append(row)
    for (dataset, variant, epsilon), group in keyed.items():
        out.append({
            "dataset": dataset,
            "variant": variant,
            "variant_label": VARIANT_LABELS[variant],
            "epsilon": epsilon,
            "threshold_min": min(r["selected_threshold"] for r in group),
            "threshold_max": max(r["selected_threshold"] for r in group),
            "threshold_spread": round(max(r["selected_threshold"] for r in group) - min(r["selected_threshold"] for r in group), 2),
            "test_fp_rate_mean": avg(r["test_fp_rate"] for r in group),
            "retained_recall_mean": avg(r["retained_recall"] for r in group),
            "retained_recall_sd": sd([r["retained_recall"] for r in group]),
            "retained_mAP50_mean": avg(r["retained_mAP50"] for r in group),
            "retained_mAP50_sd": sd([r["retained_mAP50"] for r in group]),
            "n_seeds_with_test_fp": sum(1 for r in group if r["test_fp_units"] > 0),
        })
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    payloads = core.load_primary_payloads(GENERATION_ROOT)
    core.verify_payload_inventory(payloads)

    vnwk_rows = run_dataset("vnwoodknot", "tile", payloads)
    vsb_rows = run_dataset("vsb_rarefirst", "source", payloads)
    all_rows = vnwk_rows + vsb_rows
    summary_rows = summarize(all_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "T9_per_seed_threshold_per_seed.csv", all_rows)
    write_csv(OUTPUT_DIR / "T9_per_seed_threshold_summary.csv", summary_rows)

    print(f"Wrote {len(all_rows)} per-seed rows and {len(summary_rows)} summary rows to {OUTPUT_DIR}")
    print("\n--- VNWoodKnot, epsilon=0.0 (strict), per seed ---")
    for r in vnwk_rows:
        if r["epsilon"] == 0.0:
            print(f"{r['variant_label']:18s} seed={r['seed']} tau={r['selected_threshold']:.2f} "
                  f"test_fp_rate={r['test_fp_rate']:.4f} retained_recall={r['retained_recall']:.3f} "
                  f"retained_mAP50={r['retained_mAP50']:.3f}")


if __name__ == "__main__":
    main()
