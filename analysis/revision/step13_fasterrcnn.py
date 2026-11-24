#!/usr/bin/env python3
"""Replay the restored Faster R-CNN exports under the exact selection rules."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis import fasterrcnn_negative_aware as frcnn
from analysis.revision import run_offline_revision as revision
from analysis.revision import step11_repartition_check as repartition
from scripts import threshold_analysis as detection

VARIANTS, SEEDS = frcnn.VARIANTS, revision.SEEDS
PAIRS = tuple((variant, seed) for variant in VARIANTS for seed in SEEDS)
METHODS = ("grid05", "grid01", "exact")
OUTPUT = revision.OUTPUT
GENERATION = ROOT / "revised/generations/access_r1_g3_fasterrcnn"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify_exports(g3):
    manifest = g3 / "fasterrcnn/analysis/SHA256SUMS"
    prefix = "/workspace/generations/access_r1_g3_fasterrcnn/"
    entries = {}
    expected = {f"predictions/vnwoodknot/{split}/{v}_seed{s}_predictions.json"
                for split in ("val", "test") for v, s in PAIRS}
    for line in manifest.read_text().splitlines():
        digest, _, remote = line.partition("  ")
        relative = remote.removeprefix(prefix)
        if relative.startswith("predictions/"):
            if relative in entries:
                raise ValueError(f"Duplicate prediction checksum: {relative}")
            entries[relative] = digest
    if entries.keys() != expected:
        raise ValueError("The G3 manifest must contain all 18 expected prediction checksums")
    protected = {manifest: revision.sha256(manifest)}
    for relative, digest in entries.items():
        path = g3 / relative
        if revision.sha256(path) != digest:
            raise ValueError(f"Checksum mismatch: {path}")
        protected[path] = digest
    return protected


def load_sets(g3, g2, protected):
    """Use the Step 11 clean-image ordering for paired re-partitions."""
    sets, maxima, split_ids = {}, {}, {}
    for split in ("val", "test"):
        reference = g2 / "predictions/vnwoodknot" / split / "baseline_seed42_predictions.json"
        protected[reference] = revision.sha256(reference)
        reference_scores = revision.legacy.unit_maxima(json.loads(reference.read_text()))
        split_ids[split] = sorted(reference_scores)
        if len(split_ids[split]) != 75:
            raise ValueError(f"Expected 75 Step 11 clean IDs for {split}")
        for payload in frcnn.load_split(g3 / "predictions/vnwoodknot" / split, split):
            pair = payload["variant"], payload["seed"]
            raw = frcnn.clean_image_maxima(payload)
            scores = {f"images/{split}/{image_id.casefold()}": score for image_id, score in raw.items()}
            if len(scores) != 75 or scores.keys() != set(split_ids[split]):
                raise ValueError(f"Clean-image membership mismatch for {split} {pair}")
            sets[(split, *pair)] = payload
            maxima[(split, *pair)] = scores
    ids = sorted(split_ids["val"] + split_ids["test"])
    first = np.array([i for i, image_id in enumerate(ids) if image_id.startswith("images/val/")])
    second = np.array([i for i, image_id in enumerate(ids) if image_id.startswith("images/test/")])
    scores = np.array([
        [maxima[(image_id.split("/")[1], *pair)][image_id] for image_id in ids]
        for pair in PAIRS
    ])
    return sets, scores, first, second


def evaluate_metrics(payload, threshold):
    metrics, flags = detection.evaluate_prediction_set(payload, threshold=threshold, iou_threshold=.5)
    targets = metrics["tp50"] + metrics["fn50"]
    return {
        "retained_recall_micro": metrics["tp50"] / targets,
        "retained_AP50_macro": float(metrics["ap50"]),
        "GT_boxes": targets,
        "TP50": metrics["tp50"],
        "FN50": metrics["fn50"],
    }, int(flags.sum())


def operating_points(sets, scores, first, second):
    thresholds, operating = [], []
    for method in METHODS:
        for rule in repartition.RULES:
            for epsilon in revision.EPSILONS:
                for i, (variant, seed) in enumerate(PAIRS):
                    start = i - i % len(SEEDS)
                    selection_scores = scores[start:start + len(SEEDS), first] if rule == "pooled" else scores[i, first]
                    selection = revision.select_maxima(selection_scores, epsilon, method)
                    threshold = selection["threshold"]
                    val_metrics, val_count = evaluate_metrics(sets["val", variant, seed], threshold)
                    test_metrics, count = evaluate_metrics(sets["test", variant, seed], threshold)
                    if count != np.count_nonzero(scores[i, second] >= threshold):
                        raise AssertionError("Clean test count disagrees with the detector evaluator")
                    if val_count != np.count_nonzero(scores[i, first] >= threshold):
                        raise AssertionError("Clean validation count disagrees with the detector evaluator")
                    common = {"dataset": "vnwoodknot", "variant": variant, "seed": seed,
                              "method": method, "rule": rule, "epsilon": epsilon}
                    thresholds.append({**common, **selection, "val_clean_flagged_this_seed": val_count,
                                       "val_clean_N_this_seed": len(first)})
                    low, high = revision.cp(count, len(second))
                    operating.append({"row_type": "per_seed", **common, **selection,
                                      **{"val_" + key: value for key, value in val_metrics.items()},
                                      **{"test_" + key: value for key, value in test_metrics.items()},
                                      "val_flagged": val_count, "val_N": len(first),
                                      "test_flagged": count, "test_N": len(second),
                                      "test_FP_rate": count / len(second), "CP95_lower": low, "CP95_upper": high,
                                      "silent_on_test": count == 0})
    return thresholds, operating


def verify_legacy(g3, sets, thresholds, operating, protected):
    previous_folder = g3 / "fasterrcnn/negative_aware"
    previous_metrics = previous_folder / "test_operating_metrics_per_seed.csv"
    previous_binding = previous_folder / "zero_fp_binding_audit.csv"
    for path in (previous_metrics, previous_binding):
        protected[path] = revision.sha256(path)
    pooled_grid = {(r["variant"], r["seed"], r["epsilon"]): r for r in operating
                   if r["method"] == "grid05" and r["rule"] == "pooled"}
    archived = read_csv(previous_metrics)
    if len(archived) != 36:
        raise ValueError("Expected 36 archived operating points")
    for old in archived:
        current = pooled_grid[old["variant"], int(old["seed"]), float(old["epsilon"])]
        assert current["threshold"] == float(old["validation_selected_threshold"])
        assert current["test_flagged"] == int(old["test_clean_FP_images"])
        assert abs(current["test_retained_recall_micro"] - float(old["retained_recall"])) <= 0.5e-6
        assert current["test_retained_AP50_macro"] == float(old["retained_AP50"])
    old_strict = [r for r in pooled_grid.values() if r["epsilon"] == 0]
    selected = [{"variant": r["variant"], "epsilon": "0.00",
                 "validation_selected_threshold": r["threshold"]} for r in old_strict if r["seed"] == SEEDS[0]]
    bindings = frcnn.audit_zero_fp_binding(
        val_sets=[sets[("val", *pair)] for pair in PAIRS], thresholds=list(revision.core.THRESHOLDS),
        selected_rows=selected,
    )
    archived_binding = {r["variant"]: r for r in read_csv(previous_binding)}
    by_variant = {r["variant"]: r for r in bindings}
    for row in bindings:
        old = archived_binding[row["variant"]]
        for key in ("selected_threshold", "previous_grid_threshold", "binding_seed_image_pairs",
                    "binding_unique_clean_images", "single_binding_pair", "binding_details"):
            assert str(row[key]) == old[key], (row["variant"], key)
    fp_pairs = sum(not r["silent_on_test"] for r in old_strict)
    single_binding = sum(r["single_binding_pair"] for r in bindings)
    if (fp_pairs, single_binding) != (3, 2):
        raise AssertionError(f"Historical sanity check failed: {fp_pairs}/9 and {single_binding}/3")
    for row in thresholds:
        binding = by_variant[row["variant"]]
        row["legacy_grid05_pooled_strict_binding_seed_image_pairs"] = binding["binding_seed_image_pairs"]
        row["legacy_grid05_pooled_strict_binding_unique_images"] = binding["binding_unique_clean_images"]
        row["legacy_grid05_pooled_strict_binding_details"] = binding["binding_details"]
    return fp_pairs, single_binding


def add_operating_summaries(rows):
    score_fields = ("val_retained_recall_micro", "val_retained_AP50_macro",
                    "test_retained_recall_micro", "test_retained_AP50_macro", "test_FP_rate")
    lookup = {(r["method"], r["rule"], r["epsilon"], r["variant"], r["seed"]): r for r in rows}
    summaries = []
    for (method, rule, epsilon, variant, seed), row in lookup.items():
        baseline = lookup[method, rule, epsilon, "baseline", seed]
        for field in score_fields:
            row["delta_" + field + "_vs_baseline"] = row[field] - baseline[field]
    for method in METHODS:
        for rule in repartition.RULES:
            for epsilon in revision.EPSILONS:
                common = {"dataset": "vnwoodknot", "method": method, "rule": rule, "epsilon": epsilon}
                variant_rows = []
                for variant in VARIANTS:
                    seeds = [lookup[method, rule, epsilon, variant, seed] for seed in SEEDS]
                    summary = {"row_type": "variant_summary", **common, "variant": variant,
                               "silent_pairs": sum(r["silent_on_test"] for r in seeds), "total_pairs": len(seeds)}
                    for field in score_fields:
                        summary[field] = revision.avg(r[field] for r in seeds)
                        delta = "delta_" + field + "_vs_baseline"
                        summary[delta] = revision.avg(r[delta] for r in seeds)
                    variant_rows.append(summary)
                summaries.extend(variant_rows)
                summaries.append({"row_type": "silent_summary", **common, "variant": "all",
                                  "silent_pairs": sum(r["silent_pairs"] for r in variant_rows), "total_pairs": len(PAIRS)})
                for metric in ("retained_recall_micro", "retained_AP50_macro"):
                    val = [r["val_" + metric] for r in variant_rows]
                    test = [r["test_" + metric] for r in variant_rows]
                    rho = (repartition.exact_spearman_permutation(val, test)["rho"]
                           if len(set(val)) > 1 and len(set(test)) > 1 else "undefined (constant ranks)")
                    summaries.append({"row_type": "val_vs_test_spearman", **common, "metric": metric,
                                      "rho": rho, "n_variants": 3, "rank_permutations": 6,
                                      "minimum_permutation_resolution": 1/6,
                                      "interpretation": "descriptive only"})
    rows.extend(summaries)


def repartition_summary(scores, first, second, operating, protected):
    reference = OUTPUT / "step11_repartition_draws.csv"
    protected[reference] = revision.sha256(reference)
    hashes = {int(r["draw"]): r["selection_index_SHA256"] for r in read_csv(reference)
              if r["dataset"] == "vnwoodknot" and r["rule"] == "per_model" and float(r["epsilon"]) == 0}
    if len(hashes) != repartition.DRAWS:
        raise ValueError("Expected 2,000 Step 11 VN partitions")
    rng = np.random.Generator(np.random.PCG64(repartition.RNG_SEED))
    for _ in range(repartition.DRAWS):
        rng.permutation(1992)  # Step 11 consumes the VSB partitions first.
    n, m = len(first), len(second)
    simulated = {(r, e): {key: [] for key in ("thresholds", "counts", "envelope", "censored", "tied")}
                 for r in repartition.RULES for e in revision.EPSILONS}
    for draw in range(repartition.DRAWS):
        ids = rng.permutation(n + m)
        digest = hashlib.sha256(np.sort(ids[:n]).astype("<u4").tobytes()).hexdigest()
        if digest != hashes[draw]:
            raise AssertionError(f"Step 11 partition mismatch at draw {draw}")
        results = repartition.evaluate_partition(scores, ids[:n], ids[n:])
        for rule_epsilon, storage in simulated.items():
            for field, values in storage.items():
                values.append(results[rule_epsilon][field])
    actual = repartition.evaluate_partition(scores, first, second)
    original = {(r["rule"], r["epsilon"], r["variant"], r["seed"]): r for r in operating
                if r["row_type"] == "per_seed" and r["method"] == "exact"}
    rows = []
    for (rule, epsilon), outcomes in simulated.items():
        storage = {field: np.asarray(values) for field, values in outcomes.items()}
        observed = actual[rule, epsilon]
        budget_k = revision.budget(epsilon, n) + 1
        common = {"dataset": "vnwoodknot", "rule": rule, "epsilon": epsilon, "n": n, "m": m,
                  "draws": repartition.DRAWS, "RNG_seed": repartition.RNG_SEED,
                  "actual_split_reference": "original validation/test halves at the exact threshold",
                  "design": "conditional on frozen clean images and checkpoints"}
        groups = [("variant_seed", v, s, i) for i, (v, s) in enumerate(PAIRS)]
        groups.append(("aggregate_pairs", "all", "all", slice(None)))
        for scope, variant, seed, index in groups:
            if scope == "variant_seed":
                row = original[rule, epsilon, variant, seed]
                assert row["test_flagged"] == observed["counts"][index]
                assert row["threshold"] == observed["thresholds"][index]
            rows.append({**common, "scope": scope, "variant": variant, "seed": seed,
                         **repartition.distribution_summary(
                             storage["counts"][:, index], storage["thresholds"][:, index],
                             observed["counts"][index], observed["thresholds"][index], n, m),
                         "theory_P_all_silent_strict": n/(n+m) if rule == "per_model" and epsilon == 0 else "",
                         "theory_expected_FP_rate": budget_k/(n+1) if rule == "per_model" else "",
                         "floor_censored_fraction": float(storage["censored"][:, index].mean()),
                         "boundary_tied_fraction": float(storage["tied"][:, index].mean())})
        if rule == "pooled":
            for i, variant in [*enumerate(VARIANTS), (slice(None), "all")]:
                rows.append({**common, "scope": "variant_envelope" if variant != "all" else "aggregate_envelopes",
                             "variant": variant, "seed": "any_of_three",
                             **repartition.distribution_summary(
                                 storage["envelope"][:, i], None, observed["envelope"][i], None, n, m),
                             "theory_P_all_silent_strict": n/(n+m) if epsilon == 0 else "",
                             "theory_expected_FP_rate": 1/(n+1) if epsilon == 0 else ""})
    return rows


def append_once(path, block):
    marker = "<!-- STEP13 FASTERRCNN BEGIN -->"
    end = "<!-- STEP13 FASTERRCNN END -->"
    text = path.read_text(encoding="utf-8")
    block = f"{marker}\n{block.rstrip()}\n{end}"
    if marker in text:
        if block not in text:
            raise ValueError(f"A different Step 13 block already exists in {path}")
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n\n{block}\n")


def report(operating, re_partitions, fp_pairs, single_binding):
    strict = [r for r in operating if r["row_type"] == "silent_summary" and r["epsilon"] == 0]
    lines = [
        "## Step 13 - Faster R-CNN operating points and re-partitions",
        "",
        f"All 18 restored G3 prediction files matched the frozen SHA-256 manifest. The 36 archived pooled grid05 operating points reproduced, including **{fp_pairs}/9** strict test-FP pairs and **{single_binding}/3** single-binding variants.",
        "",
        "VNWoodKnot has 75 clean validation images and 75 clean test images. The threshold selector and Clopper-Pearson calculation come from the revision analysis. Faster R-CNN uses the evaluator already used in Step 10. It performs confidence-greedy class-aware matching at IoU 0.5 on defective images and integrates the precision envelope over observed recall increments. Its AP integration differs from Ultralytics. Interpret the AP deltas within the Faster R-CNN block.",
        "",
        "### Strict validation-selected points on the original split",
        "",
        "| Method | Rule | Silent on test | Test-FP pairs |",
        "|---|---|---:|---:|",
    ]
    for row in strict:
        silent = row["silent_pairs"]
        lines.append(f"| {row['method']} | {row['rule']} | {silent}/9 | {9-silent}/9 |")
    lines.extend([
        "", "### Held-out strict exact differences from Faster R-CNN Baseline", "",
        "| Rule | Variant | Delta micro recall | Delta macro AP50 | Delta clean FP rate |",
        "|---|---|---:|---:|---:|",
    ])
    for row in operating:
        if row["row_type"] == "variant_summary" and row["method"] == "exact" and row["epsilon"] == 0:
            lines.append(f"| {row['rule']} | {row['variant']} | {row['delta_test_retained_recall_micro_vs_baseline']:+.4f} | "
                         f"{row['delta_test_retained_AP50_macro_vs_baseline']:+.4f} | {row['delta_test_FP_rate_vs_baseline']:+.4f} |")
    lines.extend([
        "", "### Strict exact re-partition outcomes", "",
        "| Rule and unit | Empirical P(silent) | Theory P(silent) | Mean test FP rate | Theory mean | Actual FP percentile |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in re_partitions:
        if row["scope"] not in ("aggregate_pairs", "aggregate_envelopes") or row["epsilon"] != 0:
            continue
        label = f"{row['rule']} pair average" if row["scope"] == "aggregate_pairs" else "Pooled any-seed image envelope"
        silence_theory = f"{row['theory_P_all_silent_strict']:.4f}" if row["theory_P_all_silent_strict"] != "" else ""
        fp_theory = f"{row['theory_expected_FP_rate']:.6f}" if row["theory_expected_FP_rate"] != "" else ""
        lines.append(f"| {label} | {row['empirical_P_all_second_half_silent']:.4f} | "
                     f"{silence_theory} | {row['mean_realised_FP_rate']:.6f} | {fp_theory} | "
                     f"{row['actual_FP_percentile_midrank']:.2f} |")
    lines.extend([
        "", "All 2,000 balanced VN partitions match the Step 11 hashes in order (PCG64 seed 20261123). Each partition is shared across all nine pairs. Actual-split percentiles use midranks and the same exact rule as the simulations.",
        "",
        "The per-model reference assumes exchangeable continuous scores and gives strict silence probability 0.5 and mean FP rate k/(n+1). For pooled strict selection, those references apply to the maximum over the three seeds for each image. The pooled per-seed rates and pooled relaxed rules have no simple independent-order-statistic reference. These results describe random partitions of the available clean image pool.",
        "",
        "Val-versus-test Spearman coefficients for recall and AP50 appear in step13_operating.csv. Each uses three variants and is descriptive. Six possible permutations give a resolution of 1/6.",
    ])
    return "\n".join(lines), strict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g3", type=Path, default=GENERATION)
    parser.add_argument("--g2", type=Path, default=ROOT / "revised/generations/access_r1_g2")
    args = parser.parse_args()
    protected = verify_exports(args.g3)
    print("G3 prediction checksums: 18/18 OK", flush=True)
    sets, scores, first, second = load_sets(args.g3, args.g2, protected)
    thresholds, operating = operating_points(sets, scores, first, second)
    fp_pairs, single_binding = verify_legacy(args.g3, sets, thresholds, operating, protected)
    print("Original grid reproduced: 36/36 operating points, 3/9 test-FP pairs, 2/3 single-binding", flush=True)
    add_operating_summaries(operating)
    re_partitions = repartition_summary(scores, first, second, operating, protected)
    assert (len(thresholds), len(operating), len(re_partitions)) == (216, 360, 96)
    for path, digest in protected.items():
        if revision.sha256(path) != digest:
            raise RuntimeError(f"Input changed during analysis: {path}")
    report_block, strict = report(operating, re_partitions, fp_pairs, single_binding)
    revision.write_csv("step13_thresholds.csv", thresholds)
    revision.write_csv("step13_operating.csv", operating)
    revision.write_csv("step13_repartition_summary.csv", re_partitions)
    append_once(OUTPUT / "REPORT.md", report_block)
    append_once(OUTPUT / "README.md", """## Step 13 - Faster R-CNN

- `step13_thresholds.csv` records exact, 0.01-grid and original 0.05-grid thresholds, the per-model and shared three-seed rules, and the original strict binding checks.
- `step13_operating.csv` contains per-seed metrics and exact Clopper-Pearson intervals, paired deltas from Faster R-CNN Baseline, silence counts, and descriptive val-versus-test Spearman coefficients (three variants, six permutations).
- `step13_repartition_summary.csv` records 2,000 balanced VN re-partitions matching Step 11, with per-model and pooled outcomes, exact Monte Carlo intervals for individual silence probabilities, and actual-split percentiles. Aggregate rows average correlated model outcomes.

Faster R-CNN AP uses confidence-greedy matching on defective images and precision-envelope integration over recall increments, as in Step 10. This differs from the Ultralytics estimator. Interpret the AP deltas within the Faster R-CNN block.

Run `PYTHONDONTWRITEBYTECODE=1 python analysis/revision/step13_fasterrcnn.py` with the 18 G3 predictions restored and Step 11 outputs available.
""")
    print("Method  Rule        Silent  Test-FP pairs")
    for row in strict:
        silent = row["silent_pairs"]
        print(f"{row['method']:7} {row['rule']:11} {silent}/9     {9-silent}/9")
    print(f"Verified {repartition.DRAWS:,} Step 11 partitions and {len(protected)} protected input files.")


if __name__ == "__main__":
    main()
