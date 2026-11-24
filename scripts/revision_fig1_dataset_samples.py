#!/usr/bin/env python3
"""Fig. 1 (revision): six VNWoodKnot test images with ground-truth boxes, drawn at print size.

Same six images as the submitted figure (selection logged in
results/qualitative*/dataset_samples_selection.txt by scripts/fig_dataset_samples.py);
only the rendering changes: figure width = journal text width (372 pt), all text >= 8 pt, vector PDF.
Images and labels are read from the canonical dataset (revised/datasets_rebuilt/canonical/vnwoodknot).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "revised" / "datasets_rebuilt" / "canonical" / "vnwoodknot"
OUT = ROOT / "results" / "revision_discoverai" / "figures_v2"
TW = 372 / 72.27  # text width in inches
PANELS = [
    ("live_knot/img_3997", "(a) Live knot"),
    ("live_knot/img_3527", "(b) Live knot"),
    ("dead_knot/IMG_3677", "(c) Dead knot"),
    ("dead_knot/img_4598", "(d) Dead knot"),
    ("knot_free/IMG_4405", "(e) Knot-free"),
    ("knot_free/img_4856", "(f) Knot-free"),
]
NAMES = {0: "live knot", 1: "dead knot"}
COLORS = {0: "#0072B2", 1: "#D55E00"}

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(TW, 3.72))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.005, wspace=0.04, hspace=0.12)
    for ax, (stem, title) in zip(axes.flat, PANELS):
        img = Image.open(DATA / "images" / "test" / f"{stem}.jpg").convert("RGB")
        img.thumbnail((600, 600))  # keep the PDF small; panels print at ~1.7 in
        w, h = img.size
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8, pad=2)
        lab = DATA / "labels" / "test" / f"{stem}.txt"
        for line in lab.read_text().split("\n"):
            if not line.strip():
                continue
            c, xc, yc, bw, bh = line.split()
            c = int(c)
            x0, y0 = (float(xc) - float(bw) / 2) * w, (float(yc) - float(bh) / 2) * h
            ax.add_patch(patches.Rectangle((x0, y0), float(bw) * w, float(bh) * h,
                                           fill=False, edgecolor=COLORS[c], linewidth=1.4))
            ax.text(x0, max(y0 - 4, 0), NAMES[c], color="white", fontsize=8, va="bottom", ha="left",
                    bbox={"facecolor": COLORS[c], "alpha": 0.9, "edgecolor": "none", "pad": 1.0})
    fig.savefig(OUT / "fig1_dataset_samples.pdf", dpi=300)
    fig.savefig(OUT / "fig1_dataset_samples.png", dpi=200)
    print("wrote", OUT / "fig1_dataset_samples.pdf")


if __name__ == "__main__":
    main()
