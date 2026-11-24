#!/usr/bin/env python3
"""Fig. 5 (revision): knot-free test board img_4982 and its dark non-wood corner.

Boxes are read from the frozen G2 VNWoodKnot test prediction exports (bbox = x, y, w, h).
Output: results/revision_discoverai/figures_v2/fig5_scenario_img4982.pdf at text width (372 pt).
"""
import glob, json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "revised" / "generations" / "access_r1_g2" / "predictions" / "vnwoodknot" / "test"
OUT = ROOT / "results" / "revision_discoverai" / "figures_v2"
OUT.mkdir(parents=True, exist_ok=True)
IMG = ROOT / "revised" / "datasets_rebuilt" / "canonical" / "vnwoodknot" / "images" / "test" / "knot_free" / "img_4982.jpg"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42})
TW = 372 / 72.27
COLOR = {"baseline": "#000000", "p1_clahe": "#E69F00", "p2_illumination": "#56B4E9", "p3_unsharp": "#009E73",
         "a1_crop": "#D55E00", "a2_colorjitter": "#CC79A7", "p4_a4_combined": "#0072B2"}
LBL = {"baseline": "Baseline", "p1_clahe": "P1 CLAHE", "p2_illumination": "P2 illumination", "p3_unsharp": "P3 unsharp",
       "a1_crop": "A1 crop", "a2_colorjitter": "A2 colour jitter", "p4_a4_combined": "P4+A4 combined"}
X0, Y0, X1, Y1 = 1040, 1040, 1500, 1500   # corner crop shown in panel (b)

boxes, maxc = [], {}
for f in sorted(glob.glob(str(GEN / "*_predictions.json"))):
    d = json.load(open(f))
    v, s = d["variant"], int(d["seed"])
    for im in d["images"]:
        if os.path.basename(str(im.get("image", ""))).lower() != "img_4982.jpg":
            continue
        maxc[(v, s)] = max((p["conf"] for p in im["predictions"]), default=0.0)
        for p in im["predictions"]:
            x, y, w, h = p["bbox"]
            if p["conf"] >= 0.05 and x > X0 and y > Y0:
                boxes.append((v, s, float(p["conf"]), (x, y, w, h)))
best = {}
for v, s, c, b in boxes:
    if (v, s) not in best or c > best[(v, s)][0]:
        best[(v, s)] = (c, b)
print("runs scoring the corner >= 0.05:", len(best), sorted(best))
print("A1 crop maxima:", {s: round(maxc[("a1_crop", s)], 3) for s in (42, 43, 44)})

img = Image.open(IMG).convert("RGB")
fig = plt.figure(figsize=(TW, 3.25))
a = fig.add_axes([0.0, 0.29, 0.49, 0.64])
b = fig.add_axes([0.51, 0.29, 0.49, 0.64])
a.imshow(img); a.set_axis_off()
for v, s, c, (x, y, w, h) in boxes:
    if v == "a1_crop":
        a.add_patch(Rectangle((x, y), w, h, fill=False, ec=COLOR[v], lw=1.6 if c > 0.3 else 1.1,
                              ls="-" if c > 0.3 else "--"))
a.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec="white", lw=1.0, ls=":"))
a.text(X0 - 15, Y0 + 15, "(b)", color="white", fontsize=8, va="top", ha="right", fontweight="bold")
a.set_title("(a) A1 crop, seed 44", fontsize=8, pad=3)
b.imshow(img.crop((X0, Y0, X1, Y1)), extent=(X0, X1, Y1, Y0))
b.set_xlim(X0, X1); b.set_ylim(Y1, Y0); b.set_axis_off()
order = sorted(best.items(), key=lambda z: -z[1][0])
for k, ((v, s), (c, (x, y, w, h))) in enumerate(order):
    inset = 3 + 4 * k
    b.add_patch(Rectangle((x + inset, y + inset), w - 2 * inset, h - 2 * inset, fill=False, ec=COLOR[v], lw=1.6))
b.set_title(f"(b) Corner, {len(order)} of 21 runs $\\geq$ 0.05", fontsize=8, pad=3)
hs = [Line2D([0], [0], color=COLOR[v], lw=2.0, label=f"{LBL[v]}, seed {s}: {c:.3f}") for (v, s), (c, _) in order]
fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8, frameon=False,
           handlelength=1.6, columnspacing=1.2)
fig.savefig(OUT / "fig5_scenario_img4982.pdf", pad_inches=0.02)
print("wrote", OUT / "fig5_scenario_img4982.pdf")
