#!/usr/bin/env python
"""Sony DSC* effective-GSD quantiles from roi_views_all.csv + box plot (per split if --splits given).

usage: python gsd_quartiles_from_csv.py --csv roi_views_all.csv --splits splits.csv --outdir output
Method: each image ~ log-normal, median = gsd_eff_map_median_mm, sigma from (p10, p90) of gsd_eff,
weight = n_visible (= number of point-view records). Mixture quantiles on a log grid.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

QS = [0.05, 0.25, 0.50, 0.75, 0.90,0.95]
COARSE = 4.0
Z90 = 1.2816

def mixture(g):
    med = g["gsd_eff_map_median_mm"].to_numpy()
    sig = np.log(g["gsd_eff_p90_mm"].to_numpy() / (g["gsd_eff_p10"].to_numpy() * 1000)) / (2 * Z90)
    w = g["n_visible"].to_numpy(float); w /= w.sum()
    grid = np.geomspace(0.05, 60, 8000)
    cdf = np.zeros_like(grid)
    for m, s, wi in zip(med, sig, w):
        cdf += wi * norm.cdf((np.log(grid) - np.log(m)) / max(s, 1e-6))
    q = {f"p{int(x*100)}": float(np.interp(x, cdf, grid)) for x in QS}
    q["frac_ge_4mm"] = float(1 - np.interp(COARSE, grid, cdf))
    q["n_records"] = int(g["n_visible"].sum()); q["n_images"] = int(len(g))
    return q

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--splits", type=Path)
    ap.add_argument("--outdir", type=Path, default=Path("output"))
    a = ap.parse_args(); a.outdir.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(a.csv)
    df = df[df["stem"].str.startswith("DSC")]
    if a.splits:
        sp = pd.read_csv(a.splits, encoding="utf-8-sig")[["block_id", "split"]]
        df = df.merge(sp, on="block_id", how="inner")
        order = [s for s in ("C_fit", "C_cal", "T") if s in set(df["split"])]
        stats = {s: mixture(df[df["split"] == s]) for s in order}
    else:
        stats = {"All blocks": mixture(df)}
    (a.outdir / "gsd_quantiles_sony.json").write_text(json.dumps(stats, indent=2))

    pal = {"C_fit": "#1f77b4", "C_cal": "#ff7f0e", "T": "#2ca02c", "All blocks": "#4c4c4c"}
    fig, ax = plt.subplots(figsize=(10, 1.9 + 0.9 * len(stats)))
    xmax = 8
    ax.axvspan(COARSE, xmax, color="#d62728", alpha=0.12, zorder=0)
    ax.axvline(COARSE, color="#d62728", ls="--", lw=1.3)
    for i, (k, s) in enumerate(stats.items()):
        y = len(stats) - 1 - i; c = pal[k]
        ax.plot([s["p5"], s["p95"]], [y, y], color=c, lw=2, zorder=2)
        for v in (s["p5"], s["p95"]):
            ax.plot([v, v], [y - 0.12, y + 0.12], color=c, lw=2)
        ax.add_patch(plt.Rectangle((s["p25"], y - 0.25), s["p75"] - s["p25"], 0.5,
                     fc=c, alpha=0.35, ec=c, lw=1.8, zorder=3))
        ax.plot([s["p50"]] * 2, [y - 0.25, y + 0.25], color=c, lw=3.5, zorder=4)
        ax.text(s["p50"], y + 0.32, f'{s["p50"]:.2f}', ha="center", fontsize=10, color=c, fontweight="bold")
        ax.text(s["p95"] + 0.08, y, f'{s["p95"]:.2f}',
                va="center", fontsize=9, color=c)
        ax.text(s["p5"] - 0.08, y, f'{s["p5"]:.2f}', ha="right", va="center", fontsize=9, color=c)
    ax.text(COARSE + 0.12, len(stats) - 0.35, "Coarse GSD (> 4 mm)\nbarely sampled",
            color="#a31515", va="top", fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(stats))); ax.set_yticklabels(list(stats)[::-1])
    ax.set_ylim(-0.6, len(stats) - 0.1); ax.set_xlim(0, xmax)
    ax.set_xlabel("Effective GSD g (mm/px)")
    #ax.set_title("Sony DSC*: effective GSD (box p25-p75, whiskers p5-p95, bar = median)",
                 #loc="left", fontweight="bold", fontsize=12)
    for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(a.outdir / "slide3_gsd_sony_boxplot_quartiles.png", dpi=300)
    #fig.savefig(a.outdir / "slide3_gsd_sony_boxplot_quartiles.svg")
    for k, s in stats.items():
        print(k, {x: round(s[x], 3) for x in ("p5", "p25", "p50", "p75", "p90", "p95", "frac_ge_4mm")}, s["n_records"], s["n_images"])

if __name__ == "__main__":
    main()
