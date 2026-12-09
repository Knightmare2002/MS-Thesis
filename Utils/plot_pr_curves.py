#!/usr/bin/env python
"""Precision-Recall curves with AP: one panel per class + one panel with all classes.

Needs score_histograms.npz and h1_2d_transfer.json (frozen thresholds).
usage: python plot_pr_curves.py --npz score_histograms.npz --json h1_2d_transfer.json [--split all] [--individual]
Curve + AP are computed exactly as in script 30 (descending-threshold cumsum of 1000-bin histograms).
"""
import argparse, json
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt

CLASSES = ["crack", "spalling", "corrosion", "moisture", "surface"]
COLORS = dict(crack="#d62728", spalling="#ff7f0e", corrosion="#8c564b", moisture="#1f77b4", surface="#2ca02c")
BINS = 1000

def curve(hpos, hneg):
    hp, hn = hpos[::-1].cumsum().astype(float), hneg[::-1].cumsum().astype(float)
    rec = hp / hp[-1]
    prec = hp / np.maximum(hp + hn, 1)
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    prev = hpos.sum() / (hpos.sum() + hneg.sum())
    return rec, prec, ap, float(prev)

def op_point(hpos, hneg, thr):
    k = int(np.clip(round(thr * BINS), 0, BINS))           # pixels with prob > thr  (bins >= k)
    tp, fp = hpos[k:].sum(), hneg[k:].sum()
    return tp / hpos.sum(), tp / max(tp + fp, 1)

def draw(ax, c, hp, hn, thr, full=True):
    rec, prec, ap, prev = curve(hp, hn)
    ax.plot(rec, prec, color=COLORS[c], lw=2.2, label=f"{c} (AP {ap:.2f})")
    if full:
        ax.fill_between(rec, prec, alpha=.12, color=COLORS[c])
        ax.axhline(prev, color="gray", ls=":", lw=1)
        ax.text(0.99, prev + .015, f"prevalence {prev:.3f}", ha="right", fontsize=8, color="gray")
    r0, p0 = op_point(hp, hn, thr)
    ax.plot(r0, p0, "o", color=COLORS[c], mec="k", ms=8, zorder=5)
    return ap

def setup(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.25)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--npz", type=Path, required=True) 
    ap_.add_argument("--json", type=Path, required=True)
    ap_.add_argument("--split", default="all") 
    ap_.add_argument("--outdir", type=Path, default=Path("output"))
    ap_.add_argument("--individual", action="store_true")
    a = ap_.parse_args(); a.outdir.mkdir(exist_ok=True, parents=True)
    H = np.load(a.npz); thr = json.loads(a.json.read_text())["thresholds"]
    g = lambda c: (H[f"{a.split}__{c}__hpos"], H[f"{a.split}__{c}__hneg"])

    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True, sharey=True)
    for ax, c in zip(axs.flat, CLASSES):
        ap = draw(ax, c, *g(c), thr[c]); setup(ax)
        ax.set_title(f"{c.capitalize()}  -  AP {ap:.2f}", fontweight="bold", color=COLORS[c])
    ax = axs.flat[5]
    for c in CLASSES: draw(ax, c, *g(c), thr[c], full=False)
    setup(ax); ax.set_title("All classes", fontweight="bold"); #ax.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in axs[1]: ax.set_xlabel("Recall")
    for ax in axs[:, 0]: ax.set_ylabel("Precision")
    fig.suptitle(f"PR curves, 2D transfer ({a.split} images); dot = frozen operating threshold", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(a.outdir / f"slide5_pr_curves_{a.split}.png", dpi=300); fig.savefig(a.outdir / f"slide5_pr_curves_{a.split}.svg")
    if a.individual:
        for c in CLASSES + ["all_classes"]:
            f2, ax = plt.subplots(figsize=(5, 4.4))
            for k in ([c] if c != "all_classes" else CLASSES): draw(ax, k, *g(k), thr[k], full=c != "all_classes")
            setup(ax); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); #ax.legend(frameon=False, fontsize=9, loc="upper right")
            f2.tight_layout(); f2.savefig(a.outdir / f"slide5_pr_{c}_{a.split}.png", dpi=300); plt.close(f2)
    for c in CLASSES:
        hp, hn = g(c)
        _, _, ap, _ = curve(hp, hn)
        r0, p0 = op_point(hp, hn, thr[c])
        print(f"{c:<10} | AP: {ap:.4f} | thr: {thr[c]:.4f} | Recall: {r0:.4f} | Precision: {p0:.4f}")

if __name__ == "__main__":
    main()
