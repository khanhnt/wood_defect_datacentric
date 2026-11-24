#!/usr/bin/env python3
"""Clean-set size under the frozen Step 11 re-partitions; no new inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta, betabinom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.revision import step11_repartition_check as previous

revision = previous.revision
OUTPUT = revision.OUTPUT
EPSILONS, VARIANTS, SEEDS = revision.EPSILONS, revision.VARIANTS, revision.SEEDS
SIZES = {"vsb_rarefirst": (25,50,75,100,150,200,300,400,600,800,996),
         "vnwoodknot": (10,25,50,75)}
ALPHAS = (.01,.02,.05)
PARTITION_SEED = 20261123
SUBSAMPLE_SEED = 20261212
DRAWS = 2000
BEGIN, END = "<!-- STEP12 CLEAN SET SIZE BEGIN -->", "<!-- STEP12 CLEAN SET SIZE END -->"


@lru_cache(maxsize=None)
def theory(n: int, m: int, epsilon: float, alpha: float) -> dict:
    k = revision.budget(epsilon,n)+1
    cutoff = math.floor(alpha*m+1e-12)
    # U=F(T) has Beta(n+1-k,k); Q=1-U has Beta(k,n+1-k).
    latent = float(beta.sf(alpha,k,n+1-k))
    predictive = float(betabinom.sf(cutoff,m,k,n+1-k))
    return {"order_statistic_k": k, "theory_mean": k/(n+1),
            "theory_p_exceed_alpha": latent,
            "theory_realised_p_exceed_alpha": max(0.0,min(1.0,predictive)),
            "heldout_count_cutoff": cutoff,
            "theory_definition": "latent Q~Beta(k,n+1-k); realised Y~BetaBinomial(m,k,n+1-k)",
            "latent_equivalent_cdf": "P[Beta(n+1-k,k)<1-alpha]",
            "theory_conditions": "continuous uncensored reference; ties/floor can make strict-cutoff bounds conservative"}


def strict_predictive_tail(n: int, m: int, alpha: float) -> float:
    cutoff = math.floor(alpha*m+1e-12)
    return math.exp(sum(math.log(m-j)-math.log(n+m-j) for j in range(cutoff+1)))


def pac_minimum_n(alpha: float, delta: float=.05) -> int:
    n = math.ceil(math.log(delta)/math.log1p(-alpha))
    while (1-alpha)**n > delta:
        n += 1
    while n > 1 and (1-alpha)**(n-1) <= delta:
        n -= 1
    return n


def finite_batch_minimum_n(m: int, alpha: float, delta: float=.05) -> int:
    lo, hi = 0, 1
    while strict_predictive_tail(hi,m,alpha) > delta:
        hi *= 2
    while hi-lo > 1:
        middle = (lo+hi)//2
        if strict_predictive_tail(middle,m,alpha) <= delta:
            hi = middle
        else:
            lo = middle
    return hi


def step11_reference(protected: dict) -> dict:
    path = OUTPUT/"step11_repartition_draws.csv"
    protected[path.resolve()] = revision.sha256(path)
    lookup = {}
    with path.open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rule"] != "per_model":
                continue
            if int(r["RNG_seed"]) != PARTITION_SEED:
                raise ValueError("Step 11 uses a different partition seed")
            lookup[r["dataset"],int(r["draw"]),float(r["epsilon"])] = r
    if len(lookup) != 16000:
        raise ValueError("Expected every Step 11 per-model draw")
    return lookup


def simulate_dataset(ds, scores, n_selection, partition_rng, subsample_rng, reference):
    sizes, m = SIZES[ds], n_selection
    counts = np.zeros((len(sizes),4,DRAWS,21),dtype=np.uint16)
    thresholds = np.zeros(counts.shape,dtype=np.float64)
    censored = np.zeros(counts.shape,dtype=bool)
    tied = np.zeros(counts.shape,dtype=bool)
    checks = []
    for draw in range(DRAWS):
        permutation = partition_rng.permutation(scores.shape[1])
        selection, heldout = permutation[:n_selection],permutation[n_selection:]
        digest = hashlib.sha256(np.sort(selection).astype("<u4").tobytes()).hexdigest()
        assert digest == reference[ds,draw,0.0]["selection_index_SHA256"]
        checks.append({"check":"Step11_partition_SHA256","dataset":ds,"draw":draw,"status":"PASS"})
        test_scores = scores[:,heldout]
        for i,n in enumerate(sizes):
            # Separate RNG stream; full-half case is deterministic and consumes no subsample draw.
            indices = selection if n == n_selection else subsample_rng.choice(selection,size=n,replace=False)
            assert len(set(indices)) == n and not set(indices) & set(heldout)
            calibration = scores[:,indices]
            for e,epsilon in enumerate(EPSILONS):
                selections = [revision.select_maxima(row,epsilon,"exact") for row in calibration]
                cutoffs = np.array([r["threshold"] for r in selections])
                outcome = np.count_nonzero(test_scores >= cutoffs[:,None],axis=1)
                assert np.all(np.count_nonzero(calibration>=cutoffs[:,None],axis=1) <= revision.budget(epsilon,n))
                counts[i,e,draw] = outcome
                thresholds[i,e,draw] = cutoffs
                censored[i,e,draw] = [r["floor_censored"] for r in selections]
                tied[i,e,draw] = [np.count_nonzero(row==r["boundary_confidence"])>1 for row,r in zip(calibration,selections)]
                if n == n_selection:
                    old = reference[ds,draw,epsilon]
                    assert outcome.tolist() == json.loads(old["fp_counts_pair_order_json"])
                    old_cutoffs = np.array([revision.FLOOR if isinstance(x,str) else x
                                            for x in json.loads(old["thresholds_pair_order_json"])])
                    assert np.array_equal(cutoffs,old_cutoffs)
                    checks.append({"check":"Step11_full_size_outcomes","dataset":ds,"draw":draw,
                                   "eps":epsilon,"status":"PASS","model_pairs":21})
        if (draw+1)%250 == 0:
            print(f"Step 12 {ds}: {draw+1}/{DRAWS} partitions, {len(sizes)} sizes each",flush=True)
    rows = []
    groups = [("all_pairs","all",np.arange(21))]
    groups.extend(("per_variant",v,np.arange(i*3,i*3+3)) for i,v in enumerate(VARIANTS))
    label = lambda x: "<=0.001 (export floor)" if x==revision.FLOOR else repr(float(x))
    for i,n in enumerate(sizes):
        for e,epsilon in enumerate(EPSILONS):
            for scope,variant,models in groups:
                c = counts[i,e][:,models]
                t = thresholds[i,e][:,models]
                p025,median,p975 = np.percentile(t,[2.5,50,97.5])
                common = {"dataset":ds,"clean_prediction_dataset":"vsb_strict_clean" if ds=="vsb_rarefirst" else ds,
                          "scope":scope,"variant":variant,"eps":epsilon,"n":n,"m":m,
                          "draws":DRAWS,"model_pairs":len(models),"partition_RNG_seed":PARTITION_SEED,
                          "subsample_RNG_seed":SUBSAMPLE_SEED,"empirical_mean":float(c.mean()/m),
                          "mean_FP_MC_SE":float((c.mean(axis=1)/m).std(ddof=1)/math.sqrt(DRAWS)),
                          "threshold_median":float(median),"threshold_p025":float(p025),"threshold_p975":float(p975),
                          "threshold_median_label":label(median),"threshold_p025_label":label(p025),
                          "threshold_p975_label":label(p975),
                          "floor_censored_fraction":float(censored[i,e][:,models].mean()),
                          "boundary_tied_fraction":float(tied[i,e][:,models].mean())}
                for alpha in ALPHAS:
                    theo = theory(n,m,epsilon,alpha)
                    flags = c > theo["heldout_count_cutoff"]
                    per_model_hits = flags.sum(axis=0)
                    intervals = [revision.cp(int(k),DRAWS) for k in per_model_hits]
                    coverage = sum(lo<=theo["theory_realised_p_exceed_alpha"]<=hi for lo,hi in intervals)
                    empirical = float(flags.mean())
                    rows.append({**common,"alpha":alpha,**theo,"empirical_p_exceed_alpha":empirical,
                                 "tail_MC_SE":float(flags.mean(axis=1).std(ddof=1)/math.sqrt(DRAWS)),
                                 "empirical_minus_latent_tail":empirical-theo["theory_p_exceed_alpha"],
                                 "empirical_minus_predictive_tail":empirical-theo["theory_realised_p_exceed_alpha"],
                                 "models_CP95_containing_predictive_reference":coverage,
                                 "MC_CP95_note":"coverage of separate per-model Monte Carlo CP intervals; no CI pools dependent models",
                                 "threshold_range_note":"descriptive 95% range across model pairs and repartitions, not a confidence interval"})
    return rows,checks


def sample_size_rows(figure_rows):
    output = []
    for ds in previous.DATASET_ORDER:
        m = 996 if ds=="vsb_rarefirst" else 75
        for alpha in ALPHAS:
            n_pac = pac_minimum_n(alpha)
            n_predictive = finite_batch_minimum_n(m,alpha)
            available = sorted([r for r in figure_rows if r["dataset"]==ds and r["scope"]=="all_pairs"
                                and r["eps"]==0 and r["alpha"]==alpha],key=lambda x:x["n"])
            feasible = [r for r in available if r["theory_p_exceed_alpha"]<=.05]
            predictive = [r for r in available if r["theory_realised_p_exceed_alpha"]<=.05]
            empirical = [r for r in available if r["empirical_p_exceed_alpha"]<=.05]
            first = feasible[0] if feasible else None
            largest = available[-1]
            output.append({"dataset":ds,"alpha":alpha,"delta":.05,"k":1,"m":m,
                           "PAC_minimum_n_true_rate":n_pac,"PAC_tail_at_minimum":(1-alpha)**n_pac,
                           "PAC_tail_at_n_minus_one":(1-alpha)**(n_pac-1),
                           "PAC_n_fits_selection_half":n_pac<=m,
                           "minimum_n_realised_batch_tail":n_predictive,
                           "realised_n_fits_selection_half":n_predictive<=m,
                           "smallest_available_grid_n_PAC":first["n"] if first else "not available",
                           "smallest_available_grid_n_predictive":predictive[0]["n"] if predictive else "not available",
                           "smallest_grid_n_empirical_tail_le005":empirical[0]["n"] if empirical else "not observed",
                           "empirical_realised_tail_at_first_PAC_grid_n":first["empirical_p_exceed_alpha"] if first else "not available",
                           "latent_tail_at_first_PAC_grid_n":first["theory_p_exceed_alpha"] if first else "not available",
                           "predictive_tail_at_first_PAC_grid_n":first["theory_realised_p_exceed_alpha"] if first else "not available",
                           "CP95_reference_coverage_at_first_PAC_grid_n":first["models_CP95_containing_predictive_reference"] if first else "not available",
                           "largest_available_n":largest["n"],
                           "empirical_realised_tail_at_largest_n":largest["empirical_p_exceed_alpha"],
                           "predictive_tail_at_largest_n":largest["theory_realised_p_exceed_alpha"],
                           "latent_tail_at_largest_n":largest["theory_p_exceed_alpha"],
                           "interpretation":"PAC concerns true Q, not the finite-batch realised fraction; empirical is a conditional randomization result, not a deployment guarantee"})
    return output


def make_figure(rows):
    os.environ["MPLCONFIGDIR"]=str(OUTPUT/".matplotlib_step12")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":9,
                         "axes.labelsize":8.5,"legend.fontsize":8,"pdf.fonttype":42,
                         "ps.fonttype":42,"axes.linewidth":.7})
    fig,axes = plt.subplots(2,2,figsize=(7.6,6.1))
    colors = ("#0072B2","#D55E00","#009E73","#CC79A7")
    markers = ("o","s","^","D")
    for row,ds in enumerate(previous.DATASET_ORDER):
        title = "VSB: 996 held-out sources" if ds=="vsb_rarefirst" else "VNWoodKnot: 75 held-out images"
        for i,e in enumerate(EPSILONS):
            points = sorted([r for r in rows if r["dataset"]==ds and r["scope"]=="all_pairs"
                             and float(r["eps"])==e and float(r["alpha"])==.01],key=lambda r:int(r["n"]))
            x = [int(r["n"]) for r in points]
            axes[row,0].plot(x,[float(r["empirical_mean"]) for r in points],color=colors[i],marker=markers[i],ms=3.2,lw=1.1)
            axes[row,0].plot(x,[float(r["theory_mean"]) for r in points],color=colors[i],ls="--",lw=1)
            axes[row,1].plot(x,[float(r["empirical_p_exceed_alpha"]) for r in points],color=colors[i],marker=markers[i],ms=3.2,lw=1.1)
            axes[row,1].plot(x,[float(r["theory_realised_p_exceed_alpha"]) for r in points],color=colors[i],ls="--",lw=1)
            axes[row,1].plot(x,[float(r["theory_p_exceed_alpha"]) for r in points],color=colors[i],ls=":",lw=1.2,alpha=.85)
        for col in (0,1):
            ax=axes[row,col]
            ax.set_xscale("log")
            ticks=[25,75,150,300,600,996] if ds=="vsb_rarefirst" else [10,25,50,75]
            ax.set_xticks(ticks,[str(x) for x in ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{100*v:g}%"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim((.0007,.13) if col==0 else (.00002,1.2))
            ax.set_yticks([.001,.01,.1] if col==0 else [.0001,.001,.01,.1,1])
            ax.grid(axis="both",which="major",alpha=.2,lw=.5)
            ax.set_xlabel("Clean units used for selection (n)")
            ax.set_title(f"({'abcd'[2*row+col]}) {title}",pad=8)
        axes[row,0].set_ylabel("Mean held-out FP rate")
        axes[row,1].set_ylabel("P(FP rate > 1%)")
        axes[row,1].axhline(.05,color="0.6",lw=.7,ls="-.",zorder=0)
    eps_handles=[Line2D([],[],color=c,marker=m,lw=1.2,ms=4,label=rf"$\epsilon={e:g}$")
                 for c,m,e in zip(colors,markers,EPSILONS)]
    style_handles=[Line2D([],[],color="black",marker="o",lw=1,ms=3,label="Empirical"),
                   Line2D([],[],color="black",ls="--",lw=1,label="Theory: mean / finite batch"),
                   Line2D([],[],color="black",ls=":",lw=1.2,label="Theory: latent-rate PAC")]
    fig.suptitle("Clean-set size under random re-partitions",fontsize=11,y=.985)
    fig.legend(handles=eps_handles,loc="lower center",bbox_to_anchor=(.5,.105),ncol=4,frameon=False)
    fig.legend(handles=style_handles,loc="lower center",bbox_to_anchor=(.5,.055),ncol=3,frameon=False,
               handlelength=2.3,columnspacing=1.4)
    fig.text(.5,.025,"2,000 shared re-partitions per dataset; 21 model pairs; no new inference",ha="center",fontsize=7.5)
    fig.subplots_adjust(left=.10,right=.98,top=.91,bottom=.23,hspace=.64,wspace=.35)
    fig.savefig(OUTPUT/"step12_clean_set_size.pdf",bbox_inches="tight",metadata={"Title":"Clean-set size under random re-partitions"})
    fig.savefig(OUTPUT/"step12_clean_set_size_preview.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def append_section(path,section,refresh=False):
    original=path.read_text(encoding="utf-8")
    wrapped=BEGIN+"\n"+section.rstrip()+"\n"+END
    if BEGIN in original:
        start,stop=original.index(BEGIN),original.index(END)+len(END)
        old=original[start:stop]
        if old!=wrapped:
            if not refresh:raise RuntimeError(f"Use --refresh-own-section to update only the existing Step 12 block: {path}")
            prefix,suffix=original[:start],original[stop:]
            path.write_text(prefix+wrapped+suffix,encoding="utf-8")
            updated=path.read_text(encoding="utf-8")
            assert updated.startswith(prefix) and updated.endswith(suffix)
        return
    with path.open("a",encoding="utf-8") as f:f.write("\n\n"+wrapped+"\n")
    assert path.read_text(encoding="utf-8").startswith(original)


def report_section(rows,pac,protected_count,checks_count):
    lines=["## Step 12 - Clean-set size under random re-partitions", "",
           f"Partition RNG: PCG64 seed **{PARTITION_SEED}**, exactly the same 2,000 balanced partitions and VSB-then-VN order as Step 11. Subsample RNG: a SEPARATE PCG64 stream, seed **{SUBSAMPLE_SEED}**. Subsampling never consumes the partition RNG.",
           "One subset without replacement is drawn per size and partition, shared across all 21 model pairs and all four epsilons. Subsets at different sizes are not forced to be nested. At the full-half size the whole selection half is used, without a subsample RNG call. The complete complementary half is always the test batch: m=996 VSB sources or m=75 VN images.",
           "Only VSB strict-clean source maxima enter this analysis; no rare-first empty tiles are used. Thresholds are obtained by IMPORTING the existing select_maxima(..., method='exact') function. No AP routine, model or inference path is changed.",
           "", "### Required distinction: latent PAC risk versus realised batch rate", "",
           "Let U=F(T). Under continuous exchangeable scores, U~Beta(n+1-k,k), but the true exceedance probability is Q=1-U~Beta(k,n+1-k), k=floor(epsilon*n)+1. Thus P(Q>alpha)=BetaSF(alpha;k,n+1-k)=BetaCDF(1-alpha;n+1-k,k). Taking the upper tail at alpha of Beta(n+1-k,k) would reverse the quantity.",
           "The empirical event in this task is instead Y/m>alpha on a FINITE held-out batch. Its continuous-score random-rank predictive reference is Y~BetaBinomial(m,k,n+1-k), evaluated as P[Y>floor(alpha*m)]. Even with perfect order-statistic calibration these two tail probabilities need not be equal. The figure and CSV show BOTH, rather than treating their difference as a failed PAC guarantee.",
           "Mean realised FP has the same reference k/(n+1). Floor censoring and tied cutoffs are recorded; the continuous-score equality can become conservative. Exact cutoffs below 0.001 remain labelled <=0.001 (export floor). For i.i.d. calibration units, the strict k=1 PAC bound remains distribution-free/conservative with atoms. A deployment-level interpretation also requires a fixed model and an appropriate exchangeable calibration sample; this is not established for the original VN split, which also served checkpoint selection.",
           "The randomization results are conditional on the frozen score pools, not independent new datasets. Probabilities average model-specific events, not the event that the 21-model mean exceeds alpha. Models share partition/test units: they are not independent trials. Threshold median/95% ranges are descriptive mixtures across draws and models, NOT confidence intervals. Only per-model Monte Carlo CP intervals are used in the coverage diagnostic.",
           "", "### Strict criterion: all-model means, 1% exceedance tails and thresholds", "",
           "Source: `step12_figure_ready.csv`, scope=all_pairs, eps=0, alpha=.01. Threshold entries are median [2.5%,97.5%].", "",
           "| Dataset | n | Mean FP | k/(n+1) | Empirical P(batch FP>1%) | Beta-binomial batch reference | Latent PAC tail | Threshold distribution | Censored fraction |",
           "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in rows:
        if r["scope"]=="all_pairs" and r["eps"]==0 and r["alpha"]==.01:
            q=lambda key: "<=0.001 (floor)" if r[key+"_label"]=="<=0.001 (export floor)" else f"{r[key]:.4f}"
            t=f"{q('threshold_median')} [{q('threshold_p025')},{q('threshold_p975')}]"
            lines.append(f"| {r['dataset']} | {r['n']} | {r['empirical_mean']:.6f} | {r['theory_mean']:.6f} | {r['empirical_p_exceed_alpha']:.6f} | {r['theory_realised_p_exceed_alpha']:.6f} | {r['theory_p_exceed_alpha']:.6f} | {t} | {r['floor_censored_fraction']:.4f} |")
    lines.extend(["", "### Nonzero tolerances at the full selection-half size", "",
                  "| Dataset | eps | n | Empirical mean FP | Theory mean | Empirical P(batch FP>1%) | Batch reference | Latent PAC tail |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        if r["scope"]=="all_pairs" and r["eps"]>0 and r["alpha"]==.01 and r["n"]==r["m"]:
            lines.append(f"| {r['dataset']} | {r['eps']} | {r['n']} | {r['empirical_mean']:.6f} | {r['theory_mean']:.6f} | {r['empirical_p_exceed_alpha']:.6f} | {r['theory_realised_p_exceed_alpha']:.6f} | {r['theory_p_exceed_alpha']:.6f} |")
    lines.extend(["", "### Minimum clean sample sizes at strict k=1 and delta=.05", "",
                  "The latent true-rate guarantee requires n>=ceil(log(.05)/log(1-alpha)): **299,149,59** for alpha=.01,.02,.05 respectively. These are not finite-test-batch tail guarantees.", "",
                  "| Dataset | alpha | Minimum n: true-rate PAC | First tested n satisfying PAC | Minimum n: realised-batch tail | First tested n satisfying batch tail | Empirical batch tail at first PAC grid n | Correct batch reference there |",
                  "|---|---:|---:|---|---:|---|---|---|"])
    fmt=lambda x:f"{x:.6f}" if isinstance(x,(int,float)) else x
    for r in pac:
        lines.append(f"| {r['dataset']} | {r['alpha']} | {r['PAC_minimum_n_true_rate']} | {r['smallest_available_grid_n_PAC']} | {r['minimum_n_realised_batch_tail']} | {r['smallest_available_grid_n_predictive']} | {fmt(r['empirical_realised_tail_at_first_PAC_grid_n'])} | {fmt(r['predictive_tail_at_first_PAC_grid_n'])} |")
    lines.extend(["", "VN has at most 75 selection images: the 1% and 2% true-risk PAC sample sizes are unavailable. A 5% true-risk guarantee is attainable in principle (n=59; first tested n=75), but m=75 gives a different realised-rate tail. In particular its strict realised P(batch FP>5%) reference at n=75 is about 6%, not the latent PAC tail near 2.1%. This is finite-batch variability, not a contradiction of the PAC statement.",
                  "All n/epsilon/alpha combinations and the seven separate variant aggregates are in the figure-ready CSV. The sample-size CSV also reports the empirical first grid crossing and the per-model CP coverage diagnostic; an empirical crossing is descriptive, not a guarantee. A particular model's CP interval can miss its reference by Monte Carlo chance, and the 21 coverage indicators are correlated.",
                  "", "### Draft vector figure and replacement interpretation", "",
                  "`step12_clean_set_size.pdf` has two panels per dataset: mean realised FP with k/(n+1), and P(realised FP>1%) with the finite-batch beta-binomial reference plus the latent PAC curve. Solid markers are empirical; dashed curves are the mean/predictive reference; dotted curves are latent PAC. Axes are logarithmic; thresholds' median and 95% ranges remain in CSV rather than being misrepresented as confidence bands.",
                  "This replaces the fixed-one-half analysis of Fig.6/Step7 for clean-set-size interpretation. It measures realised alarms on a disjoint batch for every random partition and every subset size. It supports sample-size statements only after specifying whether the target concerns the latent false-alarm probability or a noisy finite-batch rate. It does not certify a new deployment population or establish physical-board independence on VN.",
                  "", "### Reproduction and integrity", "",
                  f"`PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 analysis/revision/step12_clean_set_size.py`",
                  f"{checks_count} protocol checks passed: partition hashes match Step11 at every draw; all full-half outcomes and thresholds match Step11 for every epsilon/model. {protected_count} input/code files were rechecked unchanged. Existing Step0-11 CSVs and all frozen data/provenance are untouched.",
                  "A separate `--figure-only` mode regenerates the PDF/preview from the new CSV without re-running calculations or appending another report section."])
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-root",type=Path,default=ROOT/"revised/generations/access_r1_g2")
    parser.add_argument("--figure-only",action="store_true")
    parser.add_argument("--refresh-own-section",action="store_true",help="Update only this script's marked report/README block; preserve all earlier content")
    args=parser.parse_args()
    if args.figure_only:
        with (OUTPUT/"step12_figure_ready.csv").open(newline="") as f:rows=list(csv.DictReader(f))
        make_figure(rows)
        print("Step12 figure regenerated from existing CSV",flush=True)
        return
    if not (OUTPUT/"REPORT.md").is_file():raise SystemExit("Existing revision report is required")
    protected={}
    for path in (Path(__file__),Path(previous.__file__),Path(revision.__file__),Path(revision.core.__file__),Path(revision.legacy.__file__)):
        protected[path.resolve()]=revision.sha256(path)
    reference=step11_reference(protected)
    partition_rng=np.random.Generator(np.random.PCG64(PARTITION_SEED))
    subsample_rng=np.random.Generator(np.random.PCG64(SUBSAMPLE_SEED))
    rows,checks=[],[]
    for ds in previous.DATASET_ORDER:
        ids,scores,first,second=previous.load_scores(args.generation_root,ds,protected)
        new,proof=simulate_dataset(ds,scores,len(first),partition_rng,subsample_rng,reference)
        rows.extend(new);checks.extend(proof)
    assert len(rows)==1440 and len(checks)==20000
    pac=sample_size_rows(rows)
    revision.write_csv("step12_figure_ready.csv",rows)
    revision.write_csv("step12_pac_sample_sizes.csv",pac)
    revision.write_csv("step12_protocol_checks.csv",checks)
    make_figure(rows)
    for path,digest in protected.items():
        if revision.sha256(path)!=digest:raise RuntimeError(f"Protected input changed: {path}")
    append_section(OUTPUT/"REPORT.md",report_section(rows,pac,len(protected),len(checks)),refresh=args.refresh_own_section)
    append_section(OUTPUT/"README.md", "## Step 12 additions\n\n"
                   "- `step12_figure_ready.csv`: requested figure columns plus alpha, scope/variant, finite-batch predictive tail, threshold median/95% range, floor/tie fractions and Monte Carlo diagnostics. `scope=all_pairs` aggregates 21 pairs; `scope=per_variant` aggregates three seeds. Probabilities average individual model events, not the event that mean FP exceeds alpha.\n"
                   "- `step12_pac_sample_sizes.csv`: exact k=1 latent PAC sample sizes, distinct finite-test predictive sample sizes, feasibility/grid crossings and empirical tails.\n"
                   "- `step12_protocol_checks.csv`: all 20,000 Step11 partition/full-half checks.\n"
                   "- `step12_clean_set_size.pdf`: draft vector figure, two panels per dataset; the PNG preview is for visual QA.\n\n"
                   "Partition PCG64 seed 20261123 preserves Step11 exactly. A separate subsample PCG64 stream uses seed 20261212. One subset per size/partition is shared across models and epsilons; different sizes need not be nested.\n\n"
                   "`theory_p_exceed_alpha` concerns latent Q~Beta(k,n+1-k), equivalently the lower tail of Beta(n+1-k,k) at 1-alpha. `theory_realised_p_exceed_alpha` is the beta-binomial reference for the ACTUALLY OBSERVED finite-batch event. They must not be conflated.\n\n"
                   "Run `PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 analysis/revision/step12_clean_set_size.py` after Step11. Use `--figure-only` for plotting-only updates, or `--refresh-own-section` when updating this marked block. No training/inference. Existing report sections are preserved.\n",refresh=args.refresh_own_section)
    print(f"STEP12 COMPLETE: {len(rows)} figure rows, {len(pac)} PAC rows, {len(checks)} checks; inputs unchanged",flush=True)


if __name__=="__main__":
    main()
