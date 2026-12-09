#!/usr/bin/env python
"""Reliability diagrams (calibration transfer): one panel per class + one panel with all classes.

Needs score_histograms.npz. Same 15 equal-width bins as the ECE in script 30, so the
ECE printed on each panel matches h1_2d_transfer.json. Bin: x = mean predicted probability, y = observed positive fraction.
usage: python plot_reliability.py --npz score_histograms.npz [--split all] [--individual]
"""
import argparse
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt

CLASSES = ["crack", "spalling", "corrosion", "moisture", "surface"]
COLORS = dict(crack="#d62728", spalling="#ff7f0e", corrosion="#8c564b", moisture="#1f77b4", surface="#2ca02c")
BINS, NB = 1000, 15

def reliability(hpos, hneg):
    n = (hpos + hneg).astype(float)
    centers = (np.arange(BINS) + .5) / BINS
    edges = np.linspace(0, BINS, NB + 1).astype(int)
    conf, acc, cnt = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        nb = n[a:b].sum()
        if nb == 0: continue
        conf.append((centers[a:b] * n[a:b]).sum() / nb); acc.append(hpos[a:b].sum() / nb); cnt.append(nb)
    conf, acc, cnt = map(np.array, (conf, acc, cnt))
    ece = float(np.sum(np.abs(acc - conf) * cnt) / n.sum())     # == script 30 ECE
    return conf, acc, cnt, ece

def draw(ax, c, hp, hn, bubble=True):
    conf, acc, cnt, ece = reliability(hp, hn)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(conf, acc, "-", color=COLORS[c], lw=1.8, label=f"{c} (ECE {ece:.3f})")
    s = 12 + 95 * np.log10(cnt) / np.log10(cnt.max())
    ax.scatter(conf, acc, s=s if bubble else 18, color=COLORS[c], edgecolor="k", zorder=4, alpha=.9, clip_on=False)
    return ece

def setup(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.grid(alpha=.25)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True); ap.add_argument("--split", default="all")
    ap.add_argument("--outdir", type=Path, default=Path("output")); ap.add_argument("--individual", action="store_true")
    a = ap.parse_args(); a.outdir.mkdir(exist_ok=True, parents=True)
    H = np.load(a.npz); g = lambda c: (H[f"{a.split}__{c}__hpos"], H[f"{a.split}__{c}__hneg"])
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
    for ax, c in zip(axs.flat, CLASSES):
        e = draw(ax, c, *g(c)); setup(ax)
        ax.set_title(f"{c.capitalize()}  -  ECE {e:.3f}", fontweight="bold", color=COLORS[c])
    ax = axs.flat[5]
    for c in CLASSES: draw(ax, c, *g(c), bubble=False)
    setup(ax); ax.set_title("All classes", fontweight="bold"); #ax.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axs[1]: ax.set_xlabel("Mean predicted probability")
    for ax in axs[:, 0]: ax.set_ylabel("Observed positive fraction")
    fig.suptitle(f"Reliability of Platt-calibrated probabilities on bridge views ({a.split}); bubble area ~ log pixel count",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(a.outdir / f"slide5_reliability_{a.split}.png", dpi=300); fig.savefig(a.outdir / f"slide5_reliability_{a.split}.svg")
    if a.individual:
        for c in CLASSES + ["all_classes"]:
            f2, ax = plt.subplots(figsize=(4.8, 4.8))
            for k in ([c] if c != "all_classes" else CLASSES): draw(ax, k, *g(k), bubble=c != "all_classes")
            setup(ax); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed positive fraction")
            #ax.legend(frameon=False, fontsize=9, loc="upper left"); f2.tight_layout()
            f2.savefig(a.outdir / f"slide5_reliability_{c}_{a.split}.png", dpi=300); plt.close(f2)
    for c in CLASSES:
        _, _, _, ece = reliability(*g(c))
        print(f"{c:<10} | ECE: {ece:.4f}")

if __name__ == "__main__":
    main()
