#!/usr/bin/env python3
"""Revision figures (Discover AI major revision): vector PDF at final print size.

Reads only frozen artefacts (G2 prediction exports, training results.csv, Step 02 exact
thresholds) and writes new files to results/revision_discoverai/figures_v2/.
Nothing in revised/generations or results/revision_discoverai/step* is modified.
Figures are drawn at the width they are printed (sn-jnl text width = 372 pt = 5.17 in),
so fonts stay 7-9 pt in print (R1.8).
"""
import csv, glob, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.analyze_generation import evaluate_detection_payload

GEN = ROOT / "revised" / "generations" / "access_r1_g2"
STEP02 = ROOT / "results" / "revision_discoverai" / "step02_thresholds.csv"
OUT = ROOT / "results" / "revision_discoverai" / "figures_v2"
OUT.mkdir(parents=True, exist_ok=True)

TW = 372 / 72.27          # text width in inches
SEEDS = [42, 43, 44]
VARIANTS = ["baseline", "p1_clahe", "p2_illumination", "p3_unsharp",
            "a1_crop", "a2_colorjitter", "p4_a4_combined"]
LABEL = {"baseline": "Baseline", "p1_clahe": "P1 CLAHE", "p2_illumination": "P2 illumination",
         "p3_unsharp": "P3 unsharp", "a1_crop": "A1 crop", "a2_colorjitter": "A2 colour jitter",
         "p4_a4_combined": "P4+A4 combined"}
COLOR = {"baseline": "#000000", "p1_clahe": "#E69F00", "p2_illumination": "#56B4E9",
         "p3_unsharp": "#009E73", "a1_crop": "#D55E00", "a2_colorjitter": "#CC79A7",
         "p4_a4_combined": "#0072B2"}
MARKER = {"baseline": "o", "p1_clahe": "s", "p2_illumination": "^", "p3_unsharp": "v",
          "a1_crop": "D", "a2_colorjitter": "P", "p4_a4_combined": "X"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "legend.frameon": False,
})
FINE = [round(x, 3) for x in np.arange(0.05, 0.951, 0.01)]

_cache, _eval = {}, {}
def load(ds, split, v, s):
    k = (ds, split, v, s)
    if k not in _cache:
        hit = glob.glob(f"{GEN}/predictions/{ds}/{split}/{v}_seed{s}_*.json")
        _cache[k] = json.load(open(hit[0])) if hit else None
    return _cache[k]

def ev(ds, v, s, tau):
    k = (ds, v, s, round(float(tau), 7))
    if k not in _eval:
        _eval[k] = evaluate_detection_payload(load(ds, "test", v, s), threshold=float(tau), iou=0.5)
    return _eval[k]

def clean_flagged(d, tau):
    return sum(1 for im in d["images"] if im.get("is_knot_free")
               and any(p["conf"] >= tau for p in im.get("predictions", [])))

def clean_maxconf(d):
    return [max((p["conf"] for p in im.get("predictions", [])), default=0.0)
            for im in d["images"] if im.get("is_knot_free")]

def style(ax):
    ax.grid(alpha=0.25, lw=0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

def variant_legend(fig, y, ncol=4, markers=True):
    h = [Line2D([0], [0], color=COLOR[v], lw=1.3, marker=MARKER[v] if markers else None,
                ms=4, label=LABEL[v]) for v in VARIANTS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
               handlelength=1.8, columnspacing=1.2)

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")

# exact pooled strict thresholds (Step 02)
TAU = {}
for r in csv.DictReader(open(STEP02)):
    if (r["dataset"] == "vnwoodknot" and r["method"] == "exact" and r["rule"] == "pooled"
            and float(r["epsilon"]) == 0.0):
        TAU[r["variant"]] = float(r["threshold"])

# ---- Fig. 2: detection performance vs threshold (VNWoodKnot test) ----
fig, axes = plt.subplots(1, 3, figsize=(TW, 2.05), sharey=True)
for ax, (key, title) in zip(axes, [("mAP50", "AP50"), ("precision", "Precision"), ("recall", "Recall")]):
    for v in VARIANTS:
        ys = np.array([[(np.nan if (key == "precision" and float(ev("vnwoodknot", v, s, t)["recall"]) == 0.0)
                         else float(ev("vnwoodknot", v, s, t)[key])) for t in FINE] for s in SEEDS])
        m, sd = np.nanmean(ys, 0), np.nanstd(ys, 0, ddof=1)
        ax.plot(FINE, m, color=COLOR[v], lw=1.1)
        ax.fill_between(FINE, m - sd, m + sd, color=COLOR[v], alpha=0.10, lw=0)
    ax.set_title(title); ax.set_xlabel("Confidence threshold")
    ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 1); ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    style(ax)
axes[0].set_ylabel("Mean $\\pm$ SD (3 seeds)")
fig.tight_layout(w_pad=0.8, rect=(0, 0.12, 1, 1))
variant_legend(fig, -0.02, ncol=4, markers=False)
save(fig, "fig2_detection_vs_threshold")

# ---- Fig. 3: (a) clean max-confidence CDF, (b) reliability ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 2.35))
for v in VARIANTS:
    vals = np.sort([x for s in SEEDS for x in clean_maxconf(load("vnwoodknot", "test", v, s))])
    a1.step(vals, np.arange(1, len(vals) + 1) / len(vals), where="post", color=COLOR[v], lw=1.1)
a1.set_xlim(0, 0.10); a1.set_ylim(0, 1.005)
a1.set_xlabel("Per-clean-image maximum confidence"); a1.set_ylabel("Cumulative fraction")
a1.set_title("(a) Clean test images, 3 seeds pooled"); style(a1)
a2.plot([0, 1], [0, 1], ls="--", lw=0.7, color="0.5")
for v in VARIANTS:
    xs, ys = [], []
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        c, tp = [], []
        for s in SEEDS:
            for im in load("vnwoodknot", "test", v, s)["images"]:
                if im.get("is_knot_free"):
                    continue
                for p in im.get("predictions", []):
                    if lo <= p["conf"] < hi:
                        c.append(p["conf"]); tp.append(int(p.get("validator_tp_mask", 0)) & 1)
        if len(c) >= 10:
            xs.append(np.mean(c)); ys.append(np.mean(tp))
    a2.plot(xs, ys, color=COLOR[v], lw=1.0, marker=MARKER[v], ms=3)
a2.set_xlim(0, 1); a2.set_ylim(0, 1)
a2.set_xlabel("Mean confidence (bin)"); a2.set_ylabel("Empirical precision")
a2.set_title("(b) Reliability, defective test images"); style(a2)
fig.tight_layout(w_pad=1.5, rect=(0, 0.12, 1, 1))
variant_legend(fig, -0.02, ncol=4)
save(fig, "fig3_clean_cdf_reliability")

# ---- Fig. 4: clean images flagged vs threshold ----
from scipy.stats import beta as _beta
N = 75
up0 = float(_beta.ppf(0.975, 1, N)) * N
fig, ax = plt.subplots(figsize=(0.68 * TW, 2.8))
ax.axhspan(0, up0, color="0.6", alpha=0.18, lw=0, zorder=0)
ax.axhline(up0, color="0.45", lw=0.7, ls=":", zorder=1)
ax.text(0.94, up0 + 0.08, "95% upper bound for 0/75", ha="right", va="bottom", fontsize=7.5, color="0.35")
for v in VARIANTS:
    cnt = np.array([[clean_flagged(load("vnwoodknot", "test", v, s), t) for t in FINE] for s in SEEDS]).mean(0)
    ax.plot(FINE, cnt, color=COLOR[v], lw=1.1, marker=MARKER[v], ms=3, markevery=10)
ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 4.4)
ax.set_xlabel("Confidence threshold"); ax.set_ylabel("Flagged clean images (of 75)")
style(ax)
fig.tight_layout(rect=(0, 0.2, 1, 1))
variant_legend(fig, -0.02, ncol=3)
save(fig, "fig4_clean_flagged_vs_threshold")

# ---- Fig. B1: retained recall with exact strict operating points ----
GRID_B = sorted(set([round(x, 3) for x in np.arange(0.005, 0.951, 0.005)]))
fig, ax = plt.subplots(figsize=(0.72 * TW, 2.5))
for v in VARIANTS:
    r = np.array([[float(ev("vnwoodknot", v, s, t)["recall"]) for t in GRID_B] for s in SEEDS]).mean(0)
    ax.plot(GRID_B, r, color=COLOR[v], lw=1.0, zorder=2)
    rv = np.mean([float(ev("vnwoodknot", v, s, TAU[v])["recall"]) for s in SEEDS])
    ax.plot(TAU[v], rv, marker=MARKER[v], ms=7, color=COLOR[v], mec="k", mew=0.8, zorder=5, clip_on=False)
    print(f"B1 marker {v}: tau={TAU[v]:.4f} recall={rv:.4f}")
ax.set_xscale("log"); ax.set_xlim(0.005, 0.95); ax.set_ylim(0, 1)
ax.set_xticks([0.01, 0.03, 0.1, 0.3, 0.9]); ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "0.9"])
ax.set_xlabel("Confidence threshold (log scale)"); ax.set_ylabel("Retained recall")
style(ax)
fig.tight_layout(rect=(0, 0.2, 1, 1))
variant_legend(fig, -0.02, ncol=3)
save(fig, "figB1_operational_selection")

# ---- Fig. B2: convergence ----
fig, axes = plt.subplots(1, 2, figsize=(TW, 2.3), sharey=True)
for ax, ds, title in zip(axes, ["vnwoodknot", "vsb_rarefirst"], ["VNWoodKnot", "VSB rare-first"]):
    for v in VARIANTS:
        cur = []
        for s in SEEDS:
            hit = glob.glob(f"{GEN}/multiseed/{ds}/per_seed/runs/{v}_seed{s}/**/results.csv", recursive=True)
            if not hit:
                continue
            rows = list(csv.DictReader(open(hit[0])))
            col = next((c for c in rows[0] if "mAP50" in c and "50-95" not in c), None)
            if col:
                cur.append([float(r[col]) for r in rows if r.get(col, "").strip()])
        if cur:
            n = min(len(c) for c in cur)
            ax.plot(range(1, n + 1), np.array([c[:n] for c in cur]).mean(0), color=COLOR[v], lw=1.0)
    ax.axvline(40, color="0.5", ls=":", lw=0.7)
    ax.text(40.6, 0.04, "mosaic off", fontsize=7.5, color="0.4", rotation=90, va="bottom")
    ax.set_xlim(1, 50); ax.set_ylim(0, 0.9); ax.set_title(title); ax.set_xlabel("Epoch")
    style(ax)
axes[0].set_ylabel("Validation mAP50")
fig.tight_layout(w_pad=1.2, rect=(0, 0.13, 1, 1))
variant_legend(fig, -0.02, ncol=4, markers=False)
save(fig, "figB2_convergence")
print("done")
