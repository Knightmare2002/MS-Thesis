#!/usr/bin/env python
"""Panel A - 'GSD Dependence Gives No Gain': out-of-fold NLL, constant vs effective pi(g), forest plot per class.

Reads direction_a_results/cv_oof.json (fields per class: delta_nll, ci95, p_holm, p_raw, positive_units, units,
effective.nll, constant.nll). delta_nll = NLL(constant) - NLL(effective): > 0 favours GSD-dependent pi(g), < 0 favours constant.

  python Utils/plot_panel_a_forest.py --oof direction_a_results/cv_oof.json --out out
  python Utils/plot_panel_a_forest.py --oof direction_a_results/cv_oof.json --out out --absolute      # raw units
Default is RELATIVE: delta / NLL(effective) in %, so classes with very different NLL (0.025 ... 0.19) are comparable and
crack stays visible; the absolute delta is printed in the table on the right. CI = the bootstrap interval of the
file (rescaled with the same factor); the test of record is the Holm-corrected sign-flip p-value.
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ORDER = ["crack", "spalling", "corrosion", "moisture", "surface"]
C_EFF, C_CONST, C_GRAY = "#1f5fa8", "#d9822b", "#555555"

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", type=Path, required=True); 
    ap.add_argument("--out", type=Path, default=Path("output"))
    ap.add_argument("--absolute", action="store_true", help="plot raw delta NLL instead of % of NLL(effective)")
    ap.add_argument("--transparent", action="store_true", help="transparent background (for slides)")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    cls = json.loads(a.oof.read_text())["classes"]; names = [c for c in ORDER if c in cls]
    d = {c: cls[c] for c in names}
    sc = {c: (1.0 if a.absolute else 100.0 / d[c]["effective"]["nll"]) for c in names}
    est = np.array([d[c]["delta_nll"] * sc[c] for c in names])
    lo = np.array([d[c]["ci95"][0] * sc[c] for c in names]); hi = np.array([d[c]["ci95"][1] * sc[c] for c in names])
    y = np.arange(len(names))[::-1]

    fig, ax = plt.subplots(figsize=(11.0, 4.9))
    span = max(abs(lo).max(), abs(hi).max()) * 1.12
    ax.axvspan(0, span, color=C_EFF, alpha=.06, zorder=0); ax.axvspan(-span, 0, color=C_CONST, alpha=.07, zorder=0)
    ax.axvline(0, color="k", lw=1.3, zorder=1)
    for yi, c, e, l, h in zip(y, names, est, lo, hi):
        col = C_EFF if e > 0 else C_CONST
        ax.plot([l, h], [yi, yi], color=col, lw=3.2, solid_capstyle="butt", zorder=3)
        ax.plot([l, l], [yi - .12, yi + .12], color=col, lw=2.2, zorder=3); ax.plot([h, h], [yi - .12, yi + .12], color=col, lw=2.2, zorder=3)
        ax.plot([e], [yi], "s", color=col, mec="k", ms=10, zorder=4)
    ax.set_xlim(-span, span); ax.set_ylim(-0.7, len(names) - 0.2)
    ax.set_yticks(y); ax.set_yticklabels([c.capitalize() for c in names], fontsize=13, fontweight="bold")
    unit = "absolute  $\\Delta$NLL" if a.absolute else "relative  $\\Delta$NLL  [% of NLL$_{effective}$]"
    ax.set_xlabel(f"$\\Delta$NLL = NLL(constant) $-$ NLL(effective)   ({unit})", fontsize=11)
    ax.text(span * .97, len(names) - 0.32, "favours effective  $\\pi(g)$  \u2192", ha="right", va="center", color=C_EFF, fontsize=11, fontweight="bold")
    ax.text(-span * .97, len(names) - 0.32, "\u2190  favours constant  $\\pi$", ha="left", va="center", color=C_CONST, fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=.3)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # right-hand table (axes coordinates beyond the plot)
    heads = [("\u0394NLL (abs)", 1.03), ("NLL const \u2192 eff", 1.25), ("units > 0", 1.47), ("p$_{Holm}$", 1.62)]
    for t, x in heads: ax.text(x, len(names) - 0.32, t, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9.5, fontweight="bold", color=C_GRAY)
    for yi, c in zip(y, names):
        r = d[c]; ph = r["p_holm"]
        row = [(f"{r['delta_nll']:+.4f}", 1.03), (f"{r['constant']['nll']:.4f} \u2192 {r['effective']['nll']:.4f}", 1.25),
               (f"{r['positive_units']}/{r['units']}", 1.47), (f"{ph:.2f}" + ("  *" if ph < .05 else ""), 1.62)]
        for t, x in row: ax.text(x, yi, t, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=10, color="k")
    pmin = min(d[c]["p_holm"] for c in names)
    ax.set_title("No class benefits from GSD-dependent  $\\pi(g)$:  " + (f"all $p_{{Holm}}$ \u2265 {pmin:.2f}" if pmin >= .05 else "see p-values"),
                 loc="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.01, "Out-of-fold, area-weighted NLL, censored fusion, no view removal. Bars: 95% CI (bootstrap); "
             "test: two-sided paired sign-flip over 24 spatial units, Holm across 5 classes.", fontsize=8, color=C_GRAY)
    fig.subplots_adjust(left=.10, right=.60, bottom=.17, top=.88)
    tag = "abs" if a.absolute else "rel"
    for ext in ("png", "svg"):
        fig.savefig(a.out / f"panelA_forest_nll_{tag}.{ext}", dpi=300, transparent=a.transparent, bbox_inches="tight")
    print("saved", a.out / f"panelA_forest_nll_{tag}.png")
    for c, e, l, h in zip(names, est, lo, hi): print(f"{c:10s} {e:+8.2f}  [{l:+8.2f}, {h:+8.2f}]  {'%' if not a.absolute else ''}")

if __name__ == "__main__":
    main()
