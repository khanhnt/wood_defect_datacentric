#!/usr/bin/env python3
"""Random balanced clean-set repartitions and exhaustive seven-variant rank tests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.revision import run_offline_revision as revision

OUTPUT = revision.OUTPUT
VARIANTS, SEEDS, EPSILONS = revision.VARIANTS, revision.SEEDS, revision.EPSILONS
PAIRS = tuple((v, s) for v in VARIANTS for s in SEEDS)
RULES = ("per_model", "pooled")
DATASET_ORDER = ("vsb_rarefirst", "vnwoodknot")
RNG_SEED = 20261123
DRAWS = 2000
BEGIN = "<!-- STEP11 REPARTITION BEGIN -->"
END = "<!-- STEP11 REPARTITION END -->"


def read_csv(path: Path, protected: dict) -> list[dict]:
    protected[path.resolve()] = revision.sha256(path)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def exact_spearman_permutation(x, y) -> dict:
    """Enumerate index permutations; integer half-ranks make tail comparisons exact."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Equal nontrivial rank vectors are required")
    n = len(x)
    center = (n + 1) / 2
    a = np.rint(2 * (rankdata(x, method="average") - center)).astype(np.int64)
    b = np.rint(2 * (rankdata(y, method="average") - center)).astype(np.int64)
    denominator = math.sqrt(int(a @ a) * int(b @ b))
    if not denominator:
        raise ValueError("A constant rank vector has no Spearman correlation")
    observed = int(a @ b)
    permutations = np.asarray(list(itertools.permutations(b.tolist())), dtype=np.int64)
    numerators = permutations @ a
    extreme = int(np.count_nonzero(np.abs(numerators) >= abs(observed)))
    return {"rho": observed / denominator, "p_two_sided_exact": extreme/len(permutations),
            "extreme_permutations": extreme, "total_permutations": len(permutations),
            "rank_x_json": json.dumps(rankdata(x).tolist()),
            "rank_y_json": json.dumps(rankdata(y).tolist()),
            "unique_x_values": len(np.unique(x)), "unique_y_values": len(np.unique(y)),
            "null": "all variant-label alignments equally likely, conditional on average ranks",
            "tail": "two-sided abs(rho_perm) >= abs(rho_observed), exhaustive index permutations; no plus-one correction"}


def step3_permutations(protected: dict) -> list[dict]:
    operations = read_csv(OUTPUT / "step02_thresholds.csv", protected)
    statistics = read_csv(OUTPUT / "step03_replacement_numbers.csv", protected)
    output = []
    for row in statistics:
        if row["quantity"] != "spearman_strict_vs_epsilon":
            continue
        ds, rule, method, epsilon = row["dataset"], row["rule"], row["method"], float(row["epsilon"])
        vectors = []
        for e in (0, epsilon):
            means = []
            for variant in VARIANTS:
                matches = [float(r["retained_AP50_macro"]) for r in operations
                           if r["dataset"] == ds and r["rule"] == rule and r["method"] == method
                           and float(r["epsilon"]) == e and r["variant"] == variant]
                if len(matches) != 3:
                    raise ValueError(f"Missing Step 2 seed rows for {ds}/{method}/{rule}/{e}/{variant}")
                means.append(revision.avg(matches))
            vectors.append(means)
        result = exact_spearman_permutation(*vectors)
        if abs(result["rho"] - float(row["value"])) > 1e-12:
            raise AssertionError(f"Step 3 rho mismatch: {row}, {result}")
        output.append({"dataset": ds, "method": method, "rule": rule, "epsilon": epsilon,
                       "n_variants": 7, "variant_order_json": json.dumps(VARIANTS),
                       "AP50_strict_json": json.dumps(vectors[0]), "AP50_relaxed_json": json.dumps(vectors[1]),
                       **result, "p_adjustment": "unadjusted; exploratory family contains 24 correlated comparisons"})
    if len(output) != 24 or any(r["total_permutations"] != 5040 for r in output):
        raise AssertionError("Expected all 24 Step 3 correlations, with 5040 permutations each")
    return output


def load_scores(generation: Path, ds: str, protected: dict) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    expected = 996 if ds == "vsb_rarefirst" else 75
    export_ds = "vsb_strict_clean" if ds == "vsb_rarefirst" else ds
    all_rows, first_val, first_test = [], None, None
    for variant, seed in PAIRS:
        pieces = {}
        for split in ("val", "test"):
            path = generation / "predictions" / export_ds / split / f"{variant}_seed{seed}_predictions.json"
            protected[path.resolve()] = revision.sha256(path)
            payload = json.loads(path.read_text())
            if payload["base_confidence_threshold"] != revision.FLOOR:
                raise ValueError(f"Unexpected confidence floor in {path}")
            pieces[split] = revision.legacy.unit_maxima(payload, "source" if ds == "vsb_rarefirst" else "tile")
            if len(pieces[split]) != expected:
                raise AssertionError((path, len(pieces[split]), expected))
        val, test = set(pieces["val"]), set(pieces["test"])
        if val & test:
            raise AssertionError(f"Overlapping clean units: {ds}/{variant}/seed{seed}")
        if first_val is None:
            first_val, first_test = val, test
            ids = sorted(val | test)
        if val != first_val or test != first_test:
            raise AssertionError("Models must share identical original unit memberships")
        merged = pieces["val"] | pieces["test"]
        all_rows.append([merged[i] for i in ids])
    scores = np.asarray(all_rows, dtype=float)
    val_indices = np.array([i for i, unit in enumerate(ids) if unit in first_val], dtype=int)
    test_indices = np.array([i for i, unit in enumerate(ids) if unit in first_test], dtype=int)
    assert scores.shape == (21, 2 * expected)
    return ids, scores, val_indices, test_indices


def evaluate_partition(scores: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict:
    """A common partition is used for every model; pooled thresholds share three seeds."""
    a, b = scores[:, first], scores[:, second]
    n_models, n = a.shape
    if n_models % 3:
        raise ValueError("Models must be ordered as three seeds per variant")
    result = {}
    for rule in RULES:
        for epsilon in EPSILONS:
            thresholds, censored, tied, allowed = [], [], [], []
            for start in range(0, n_models, 3):
                group = a[start:start+3]
                pooled = revision.select_maxima(group, epsilon, "exact") if rule == "pooled" else None
                for seed_index in range(3):
                    values = group if rule == "pooled" else group[seed_index]
                    selection = pooled if pooled is not None else revision.select_maxima(values, epsilon, "exact")
                    thresholds.append(selection["threshold"])
                    censored.append(selection["floor_censored"])
                    tied.append(np.count_nonzero(values == selection["boundary_confidence"]) > 1)
                    allowed.append(selection["allowed_validation_flags"])
            thresholds = np.array(thresholds)
            val_flags = np.count_nonzero(a >= thresholds[:, None], axis=1)
            if rule == "pooled":
                assert np.all(val_flags.reshape(-1, 3).sum(axis=1) <= revision.budget(epsilon, 3*n))
            else:
                assert np.all(val_flags <= revision.budget(epsilon, n))
            flags = b >= thresholds[:, None]
            counts = flags.sum(axis=1)
            envelope = flags.reshape(-1, 3, len(second)).any(axis=1).sum(axis=1)
            result[rule, epsilon] = {"thresholds": thresholds, "counts": counts,
                                      "censored": np.array(censored), "tied": np.array(tied),
                                      "envelope": envelope, "val_flags": val_flags}
    return result


def percentile(observed, simulated: np.ndarray) -> dict:
    """Tie-aware empirical percentile; no exact-randomization p-value is implied."""
    below = int(np.count_nonzero(simulated < observed))
    equal = int(np.count_nonzero(simulated == observed))
    n = len(simulated)
    return {"percentile_midrank": 100*(below + .5*equal)/n,
            "percentile_lower": 100*below/n, "percentile_upper": 100*(below+equal)/n,
            "draws_below": below, "draws_equal": equal, "draws_above": n-below-equal}


def distribution_summary(counts: np.ndarray, thresholds: np.ndarray | None, actual_counts,
                         actual_thresholds: np.ndarray | None, n: int, m: int) -> dict:
    """Aggregated rows average dependent models; CP is only used for one model/event."""
    a = np.asarray(counts)
    if a.ndim == 1:
        a = a[:, None]
    actual = np.atleast_1d(actual_counts)
    draws, units = a.shape
    silent = a == 0
    mean_rate_by_draw = a.sum(axis=1)/(m*units)
    out = {"models_or_envelopes": units, "empirical_P_all_second_half_silent": float(silent.mean()),
           "mean_realised_FP_rate": float(mean_rate_by_draw.mean()),
           "MC_SE_mean_FP_rate": float(mean_rate_by_draw.std(ddof=1)/math.sqrt(draws)),
           "actual_split_FP_count_total": int(actual.sum()),
           "actual_split_mean_FP_rate": float(actual.sum()/(m*units)),
           "actual_split_silent_count": int(np.count_nonzero(actual == 0)),
           "actual_split_silent_fraction": float(np.mean(actual == 0)),
           **{"actual_FP_"+k: v for k,v in percentile(int(actual.sum()), a.sum(axis=1)).items()},
           **{"actual_silent_count_"+k: v for k,v in percentile(np.count_nonzero(actual == 0), silent.sum(axis=1)).items()}}
    if units == 1:
        hits = int(silent.sum())
        out["silent_probability_MC_CP95_lower"], out["silent_probability_MC_CP95_upper"] = revision.cp(hits, draws)
        out["actual_split_FP_CP95_lower"], out["actual_split_FP_CP95_upper"] = revision.cp(int(actual[0]), m)
    if thresholds is not None:
        t = np.asarray(thresholds).reshape(draws, -1)
        actual_t = np.atleast_1d(actual_thresholds)
        out.update({"mean_selected_threshold": float(t.mean()),
                    "actual_split_mean_threshold": float(actual_t.mean()),
                    **{"actual_threshold_"+k:v for k,v in percentile(float(actual_t.mean()), t.mean(axis=1)).items()}})
    return out


def correlation_summary(counts: np.ndarray) -> dict:
    failure = (counts > 0).astype(float)
    marginals = failure.mean(axis=0)
    centered = failure - marginals
    products = centered.T @ centered
    norms = np.sqrt(np.diag(products))
    denominator = norms[:, None] * norms[None, :]
    valid = np.triu(denominator > 0, 1)
    values = products[valid]/denominator[valid]
    independent = np.array([1.0])
    for p in marginals:
        independent = np.convolve(independent, [1-p, p])
    return {"mean_pairwise_failure_correlation": float(np.mean(values)) if len(values) else "",
            "finite_pairwise_correlations": len(values),
            "independent_marginal_benchmark_P_ge15": float(independent[15:].sum()),
            "benchmark_note": "Poisson-binomial benchmark from empirical marginals, not a formal independence test"}


def append_section(path: Path, section: str) -> None:
    original = path.read_text(encoding="utf-8")
    wrapped = BEGIN + "\n" + section.rstrip() + "\n" + END
    if BEGIN in original:
        existing = original[original.index(BEGIN):original.index(END)+len(END)]
        if existing != wrapped:
            raise RuntimeError(f"An existing different Step 11 section will not be overwritten: {path}")
        return
    with path.open("a", encoding="utf-8") as f:
        f.write("\n\n" + wrapped + "\n")
    if not path.read_text(encoding="utf-8").startswith(original):
        raise AssertionError("Pre-existing report content changed")


def run_repartitions(ds: str, scores: np.ndarray, first: np.ndarray, second: np.ndarray,
                     rng, draws: int, seed: int, writer) -> list[dict]:
    n, m, total = len(first), len(second), scores.shape[1]
    actual = evaluate_partition(scores, first, second)
    simulations = {(rule, e): {"counts": np.zeros((draws,21), dtype=np.uint16),
                               "thresholds": np.zeros((draws,21)), "censored": np.zeros((draws,21), dtype=bool),
                               "tied": np.zeros((draws,21), dtype=bool),
                               "envelope": np.zeros((draws,7), dtype=np.uint16)}
                   for rule in RULES for e in EPSILONS}
    all_indices = np.arange(total)
    selection_hashes = set()
    for draw in range(draws):
        permutation = rng.permutation(total)
        selected, held_out = permutation[:n], permutation[n:]
        digest = hashlib.sha256(np.sort(selected).astype("<u4").tobytes()).hexdigest()
        selection_hashes.add(digest)
        values = evaluate_partition(scores, selected, held_out)
        for (rule, e), val in values.items():
            target = simulations[rule,e]
            for key in target:
                target[key][draw] = val[key]
            counts = val["counts"]
            writer.writerow({"dataset": ds, "rule": rule, "epsilon": e, "draw": draw,
                             "RNG_seed": seed, "n": n, "m": m, "selection_index_SHA256": digest,
                             "non_silent_pairs": int(np.count_nonzero(counts)),
                             "silent_pair_fraction": float(np.mean(counts==0)),
                             "mean_FP_rate": float(counts.mean()/m),
                             "fp_counts_pair_order_json": json.dumps(counts.tolist(), separators=(",",":")),
                             "thresholds_pair_order_json": json.dumps([
                                 "<=0.001 (export floor)" if c else float(t)
                                 for t,c in zip(val["thresholds"],val["censored"])], separators=(",",":")),
                             "validation_flags_pair_order_json": json.dumps(val["val_flags"].tolist(),separators=(",",":")),
                             "envelope_counts_variant_order_json": json.dumps(val["envelope"].tolist(),separators=(",",":")),
                             "censored_pair_count": int(val["censored"].sum()),
                             "boundary_tied_pair_count": int(val["tied"].sum())})
        if (draw+1) % 500 == 0:
            print(f"Step 11 {ds}: {draw+1}/{draws} shared repartitions", flush=True)
    rows = []
    for (rule,e), data in simulations.items():
        original = actual[rule,e]
        k = revision.budget(e,n)+1
        common = {"dataset": ds, "rule": rule, "epsilon": e, "n": n, "m": m, "draws": draws,
                  "RNG_seed": seed, "RNG_algorithm": "NumPy PCG64; VSB then VN, one continuous stream",
                  "distinct_first_halves": len(selection_hashes), "clean_unit": "source board" if ds=="vsb_rarefirst" else "image",
                  "interpretation": "random source partition reference" if ds=="vsb_rarefirst"
                  else "original split comparison under an exchangeability assumption; VN original randomization unverified"}
        for i,(variant,model_seed) in enumerate(PAIRS):
            row = {**common, "scope": "variant_seed", "variant": variant, "seed": model_seed,
                   **distribution_summary(data["counts"][:,i],data["thresholds"][:,i],original["counts"][i],
                                          original["thresholds"][i], n,m),
                   "floor_censored_draws": int(data["censored"][:,i].sum()),
                   "boundary_tied_draws": int(data["tied"][:,i].sum()),
                   "actual_threshold_label": "<=0.001 (export floor)" if original["censored"][i] else repr(float(original["thresholds"][i])),
                   "actual_floor_censored": bool(original["censored"][i]),
                   "per_model_k_reference": k,
                   "theory_P_all_silent_strict": n/(n+m) if rule=="per_model" and e==0 else "",
                   "theory_expected_FP_rate": k/(n+1) if rule=="per_model" else "",
                   "theory_applicability": "continuous uncensored per-model ranks; ties/floor recorded" if rule=="per_model"
                   else "per-model order-statistic formula not applicable to a shared three-seed threshold"}
            rows.append(row)
        aggregate = {**common, "scope": "aggregate_pairs", "variant": "all", "seed": "all",
                     **distribution_summary(data["counts"],data["thresholds"],original["counts"],original["thresholds"],n,m),
                     "theory_P_all_silent_strict": n/(n+m) if rule=="per_model" and e==0 else "",
                     "theory_expected_FP_rate": k/(n+1) if rule=="per_model" else "",
                     "theory_applicability": "average of per-model expectations; no 21-model independence assumption" if rule=="per_model"
                     else "pair-level theory not applicable; see the strict variant-envelope rows",
                     "floor_censored_pair_draws": int(data["censored"].sum()),
                     "boundary_tied_pair_draws": int(data["tied"].sum())}
        nonsilent = np.count_nonzero(data["counts"],axis=1)
        event = int(np.count_nonzero(nonsilent >= 15))
        aggregate.update({"draws_with_ge15_non_silent_pairs": event, "P_ge15_non_silent_pairs": event/draws,
                          "P_ge15_MC_CP95_lower": revision.cp(event,draws)[0],
                          "P_ge15_MC_CP95_upper": revision.cp(event,draws)[1],
                          "actual_non_silent_pairs": int(np.count_nonzero(original["counts"])),
                          **{"actual_non_silent_pairs_"+key:value for key,value in
                             percentile(int(np.count_nonzero(original["counts"])),nonsilent).items()},
                          **correlation_summary(data["counts"])})
        rows.append(aggregate)
        for i,variant in enumerate(VARIANTS):
            rows.append({**common,"scope":"variant_envelope","variant":variant,"seed":"any_of_three",
                         **distribution_summary(data["envelope"][:,i],None,original["envelope"][i],None,n,m),
                         "theory_P_all_silent_strict": n/(n+m) if rule=="pooled" and e==0 else "",
                         "theory_expected_FP_rate": 1/(n+1) if rule=="pooled" and e==0 else "",
                         "theory_applicability": "strict max-over-seeds source envelope; n, not 3n" if rule=="pooled" and e==0
                         else "no simple envelope formula for this rule/epsilon"})
        rows.append({**common,"scope":"aggregate_variant_envelopes","variant":"all","seed":"any_of_three",
                     **distribution_summary(data["envelope"],None,original["envelope"],None,n,m),
                     "theory_P_all_silent_strict": n/(n+m) if rule=="pooled" and e==0 else "",
                     "theory_expected_FP_rate": 1/(n+1) if rule=="pooled" and e==0 else "",
                     "theory_applicability": "mean strict source-envelope expectation, no independence between variants" if rule=="pooled" and e==0 else "not applicable"})
    return rows


def verify_original_split(rows: list[dict], protected: dict) -> None:
    old = read_csv(OUTPUT / "step02_thresholds.csv", protected)
    lookup = {(r["dataset"],r["rule"],float(r["epsilon"]),r["variant"],int(r["seed"])):r
              for r in old if r["method"]=="exact"}
    for r in rows:
        if r["scope"] != "variant_seed":continue
        reference = lookup[r["dataset"],r["rule"],r["epsilon"],r["variant"],r["seed"]]
        if r["actual_split_FP_count_total"] != int(reference["test_flagged"]):
            raise AssertionError((r,reference))
        if r["actual_split_mean_threshold"] != float(reference["threshold"]):
            raise AssertionError((r,reference))


def report_section(rows: list[dict], permutations: list[dict], seed: int, protected_count: int) -> str:
    lines = ["## Step 11 - Balanced re-partition check and exact rank permutations", "",
             f"RNG seed: **{seed}**. Each dataset receives **2,000** random equal-size partitions using NumPy PCG64 in fixed order VSB then VN. One partition is shared by all 21 variant-seed pairs and all epsilons/rules in each draw. No predictions are regenerated.",
             "VSB: 1,992 strict-clean source IDs, n=m=996. VN: 150 clean image IDs, n=m=75. Scores are imported per-unit maxima, with VSB's three tiles grouped before partitioning. The actual manuscript partition is re-scored using the SAME exact rule as the reference distribution, not compared using its old coarse-grid threshold.",
             "Files: `step11_repartition_summary.csv` (all model/variant/aggregate summaries), `step11_repartition_draws.csv` (32,000 dataset/rule/epsilon/draw rows with all 21 outcomes), and `step03_exact_permutation_pvalues.csv` (every Step 3 coefficient). Pair order is variants in step02 order, then seeds 42/43/44; envelope order is that seven-variant order.",
             "", "### Theory and interpretation", "",
             "For a single model with distinct scores and an uncensored exact order statistic, strict P(all m held-out units silent)=n/(n+m)=0.5 and E[test FP rate]=k/(n+1), k=floor(epsilon*n)+1. Ties and export-floor censoring are counted, not silently treated as continuous observations.",
             "For the pooled shared threshold, these formulas do NOT describe each seed's own outcomes. Under strict pooling, they DO describe the variant's max-over-three-seeds board envelope: all three seeds silent jointly has probability 0.5, and mean any-seed flagged-board rate is 1/(n+1). Nonzero pooled epsilon has no simple k/(n+1) formula because the three scores of the same board are dependent. Its theoretical columns are deliberately blank.",
             "Re-partitions give a conditional finite-pool randomization reference. VSB's original source partition was randomized; interpreting the original VN split against this reference requires an exchangeability assumption, since its original assignment mechanism is unknown and its validation images also participated in checkpoint selection. The re-partition exercise is not a new independent experiment or new inference.",
             "Percentiles use 100*(#draws below + 0.5*#ties)/2000; the CSV also gives the full tie interval [#below, #below+#ties]. A percentile is descriptive, not an exact permutation p-value. CP intervals for silence/cross-model frequencies measure Monte Carlo repartition probability; no CI pools the 21 dependent model outcomes as independent trials.",
             "", "### Aggregate pair outcomes and location of the actual split", "",
             "| Dataset | Rule | epsilon | Empirical P(silent) | Theory P(silent), strict only | Mean FP rate | Theory FP rate | Actual mean FP rate | Actual FP percentile |",
             "|---|---|---:|---:|---|---:|---|---:|---:|"]
    f = lambda x: "-" if x=="" else f"{x:.6f}"
    aggregate = [r for r in rows if r["scope"]=="aggregate_pairs"]
    for r in aggregate:
        lines.append(f"| {r['dataset']} | {r['rule']} | {r['epsilon']} | {r['empirical_P_all_second_half_silent']:.6f} | {f(r['theory_P_all_silent_strict'])} | {r['mean_realised_FP_rate']:.6f} | {f(r['theory_expected_FP_rate'])} | {r['actual_split_mean_FP_rate']:.6f} | {r['actual_FP_percentile_midrank']:.2f} |")
    lines.extend(["", "The silent probability above averages per-model indicators; it is NOT the probability that all 21 models are jointly silent.",
                  "", "### Per-variant/seed strict outcomes", "",
                  "Triples are seed42/43/44. All epsilon-specific rows, exact MC intervals, censor/tie counts and actual-threshold percentiles are in the summary CSV.",
                  "", "| Dataset | Rule | Variant | P(silent) | Mean realised FP rate | Actual FP percentile |",
                  "|---|---|---|---|---|---|"])
    for ds in DATASET_ORDER:
        for rule in RULES:
            for v in VARIANTS:
                a = [r for r in rows if r["scope"]=="variant_seed" and r["dataset"]==ds and r["rule"]==rule
                     and r["epsilon"]==0 and r["variant"]==v]
                triples = ["/".join(f"{r[k]:.{digits}f}" for r in a) for k,digits in
                           [("empirical_P_all_second_half_silent",4),("mean_realised_FP_rate",6),("actual_FP_percentile_midrank",2)]]
                lines.append(f"| {ds} | {rule} | {v} | " + " | ".join(triples) + " |")
    lines.extend(["", "### Valid strict pooled-envelope comparison", "",
                  "| Dataset | Variant | P(all three seeds silent) | Theory | Mean any-seed source FP rate | Theory |",
                  "|---|---|---:|---:|---:|---:|"])
    for r in rows:
        if r["scope"]=="variant_envelope" and r["rule"]=="pooled" and r["epsilon"]==0:
            lines.append(f"| {r['dataset']} | {r['variant']} | {r['empirical_P_all_second_half_silent']:.6f} | 0.5 | {r['mean_realised_FP_rate']:.6f} | {r['theory_expected_FP_rate']:.6f} |")
    lines.extend(["", "### Simultaneous non-silence across 21 pairs", "",
                  "The independence comparator is a Poisson-binomial tail built from each model's empirical marginal failure probability. It is a descriptive counterfactual, not an independence-test p-value.",
                  "", "| Dataset | Rule | epsilon | Draws with >=15 non-silent /2000 | Probability | CP95 Monte Carlo interval | Independent-marginal comparator | Actual non-silent /21 | Actual count percentile |",
                  "|---|---|---:|---:|---:|---|---:|---:|---:|"])
    for r in aggregate:
        lines.append(f"| {r['dataset']} | {r['rule']} | {r['epsilon']} | {r['draws_with_ge15_non_silent_pairs']} | {r['P_ge15_non_silent_pairs']:.6f} | [{r['P_ge15_MC_CP95_lower']:.6f}, {r['P_ge15_MC_CP95_upper']:.6f}] | {r['independent_marginal_benchmark_P_ge15']:.6f} | {r['actual_non_silent_pairs']} | {r['actual_non_silent_pairs_percentile_midrank']:.2f} |")
    lines.extend(["", "### Exact permutation p-values for every Step 3 Spearman coefficient", "",
                  "All 5,040 permutations of the seven variant labels are enumerated. Average ranks handle ties; integer half-rank dot products count |rho_perm| >= |rho_observed| exactly, without a floating tolerance or Monte Carlo plus-one correction. P-values are unadjusted across 24 correlated comparisons. This tests a label-alignment null, not a causal hypothesis about preprocessing; nested thresholds and unchanged per-model VN thresholds at epsilon=.01 can force high correlations by construction.",
                  "", "| Dataset | Rule | Method | epsilon | rho | Two-sided exact p | Extreme /5040 |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for r in permutations:
        lines.append(f"| {r['dataset']} | {r['rule']} | {r['method']} | {r['epsilon']} | {r['rho']:.9f} | {r['p_two_sided_exact']:.9f} | {r['extreme_permutations']} |")
    lines.extend(["", "### Reproduction and integrity", "",
                  f"`PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 analysis/revision/step11_repartition_check.py --rng-seed {seed}`",
                  "Run this after Steps 0-10; rerunning the earlier report generator replaces REPORT.md, so rerun Step 11 afterward to append this section again. Existing report content before this section is preserved byte-for-byte.",
                  f"{protected_count} input/code files were hashed before use and rechecked unchanged. No frozen export, existing Step 0-10 CSV, data, checkpoint, or provenance was modified."])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-root",type=Path,default=ROOT/"revised/generations/access_r1_g2")
    parser.add_argument("--rng-seed",type=int,default=RNG_SEED)
    parser.add_argument("--draws",type=int,choices=(DRAWS,),default=DRAWS)
    args = parser.parse_args()
    if not (OUTPUT/"REPORT.md").is_file():
        raise SystemExit("Run the existing offline revision analysis first")
    report_before = (OUTPUT/"REPORT.md").read_text()
    if BEGIN in report_before and f"RNG seed: **{args.rng_seed}**" not in report_before.split(BEGIN)[-1]:
        raise SystemExit("A different Step 11 run is already appended; existing outputs are preserved")
    protected = {}
    for path in (Path(__file__),Path(revision.__file__),Path(revision.core.__file__),Path(revision.legacy.__file__)):
        protected[path.resolve()] = revision.sha256(path)
    permutations = step3_permutations(protected)
    rng = np.random.Generator(np.random.PCG64(args.rng_seed))
    fields = ["dataset","rule","epsilon","draw","RNG_seed","n","m","selection_index_SHA256",
              "non_silent_pairs","silent_pair_fraction","mean_FP_rate","fp_counts_pair_order_json",
              "thresholds_pair_order_json","validation_flags_pair_order_json","envelope_counts_variant_order_json",
              "censored_pair_count","boundary_tied_pair_count"]
    summaries = []
    with (OUTPUT/"step11_repartition_draws.csv").open("w",newline="",encoding="utf-8") as handle:
        writer = csv.DictWriter(handle,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for ds in DATASET_ORDER:
            ids,scores,first,second = load_scores(args.generation_root,ds,protected)
            print(f"Step 11 {ds}: {scores.shape[1]} shared clean units, 21 model pairs",flush=True)
            new = run_repartitions(ds,scores,first,second,rng,args.draws,args.rng_seed,writer)
            digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
            for row in new:row["ordered_unit_ids_SHA256"] = digest
            summaries.extend(new)
    verify_original_split(summaries,protected)
    for path,digest in protected.items():
        if revision.sha256(path) != digest:raise RuntimeError(f"Protected input changed: {path}")
    revision.write_csv("step11_repartition_summary.csv",summaries)
    revision.write_csv("step03_exact_permutation_pvalues.csv",permutations)
    append_section(OUTPUT/"REPORT.md",report_section(summaries,permutations,args.rng_seed,len(protected)))
    append_section(OUTPUT/"README.md", "## Step 11 additions\n\n"
                   "- `step11_repartition_summary.csv`: per-model, per-variant envelope and aggregate outcomes, theory comparators, actual-split percentiles and simultaneous-failure frequencies.\n"
                   "- `step11_repartition_draws.csv`: all 32,000 draw/rule/epsilon rows, retaining the 21 FP counts and thresholds as JSON arrays and seven envelope counts. Unit partitions are shared across all models.\n"
                   "- `step03_exact_permutation_pvalues.csv`: all 24 Step 3 Spearman coefficients with exhaustive two-sided p-values over 5,040 index permutations, using average ranks.\n\n"
                   f"Reproduce: `PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 analysis/revision/step11_repartition_check.py --rng-seed {args.rng_seed}`. There are 2,000 balanced repartitions per dataset, in VSB-then-VN order, using one PCG64 stream.\n\n"
                   "Pooled rule means one threshold per variant shared by its three seeds, NOT one threshold shared across all 21 models. Original split percentiles use the same exact rule, not the historical 0.05 grid.\n\n"
                   "Individual-model k/(n+1) theory is not assigned to pooled pair-level rates. Strict pooled envelope outcomes have a separate valid n/(n+m) and 1/(n+1) comparison. No bootstrap is used. All intervals are Clopper-Pearson, including Monte Carlo frequency intervals.\n\n"
                   "Do not read a 21-model average as 21 independent Bernoulli trials. Percentiles are tie-aware empirical positions, not exact permutation p-values; only the rank p-values enumerate their entire null distribution.\n")
    print(f"STEP 11 COMPLETE: {len(summaries)} summary rows, {len(permutations)} exact rank tests; protected inputs unchanged",flush=True)


if __name__ == "__main__":
    main()
