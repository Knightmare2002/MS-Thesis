#!/usr/bin/env python
"""2D transfer summary: forest-style panels (Dice, Precision, Recall, damage-free FAR) + confusion matrices.

Inputs (from script 30, run from the H1 output folder):
  h1_2d_transfer.json   -> results.<split>.classes.<class>.{dice,precision,recall,ci95.*,false_alarm_rate_damage_free_images}
  per_image_counts.csv  -> tp/fp/fn/tn per image and class (summed per split for the confusion matrices)
One PNG (+SVG) per requested split.

usage:
  python plot_dice.py --json h1_2d_transfer.json --counts per_image_counts.csv --split T
  python plot_dice.py --json ... --counts ... --split fit cal T all      # several images
  python plot_dice.py --json ... --counts ... --split every              # fit, cal, T, all
"""
#!/usr/bin/env python
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

CLASSES = ["crack", "spalling", "corrosion", "moisture", "surface"]
ALIAS = {"fit": "C_fit", "c_fit": "C_fit", "cal": "C_cal", "c_cal": "C_cal", "t": "T", "test": "T", "all": "all"}
LABEL = {"C_fit": "C_fit", "C_cal": "C_cal", "T": "T (test)", "all": "All Views"}
PANELS = [("dice", "Dice Score", "#1f77b4"), ("precision", "Precision", "#2ca02c"), ("recall", "Recall", "#ff7f0e")]
FAR_COL = "#d62728"

def resolve(sel):
    out = []
    for s in sel:
        if s.lower() == "every": out += ["C_fit", "C_cal", "T", "all"]
        elif s.lower() in ALIAS: out.append(ALIAS[s.lower()])
        else: raise SystemExit(f"split sconosciuto: {s} (usa fit, cal, T, all, every)")
    return list(dict.fromkeys(out))

def draw_metrics(R, split, outdir):
    res = R[split]; cl = res["classes"]
    n_img, n_grp = res["n_images"], len(res["groups"])

    fig = plt.figure(figsize=(16, 5.2))
    gs = fig.add_gridspec(1, 5, wspace=0.25)
    y = np.arange(len(CLASSES))[::-1]
    axes = []
    spans = [(0, 1), (1, 2), (2, 3), (3, 5)]
    for a, b in spans:
        axes.append(fig.add_subplot(gs[0, a:b], sharey=axes[0] if axes else None))

    for ax, (key, title, col) in zip(axes[:3], PANELS):
        for yi, c in zip(y, CLASSES):
            m = cl[c]; v = m.get(key)
            if v is None:
                ax.text(0.02, yi, "n/a", va="center", color="gray"); continue
            ci = m.get("ci95", {}).get(key)
            if ci:
                ax.errorbar(v, yi, xerr=[[max(v - ci[0], 0)], [max(ci[1] - v, 0)]], fmt="o", color=col,
                            ms=8, capsize=5, lw=2.4, capthick=2)
            else:
                ax.plot(v, yi, "o", color=col, ms=8)
            ax.text(v, yi + 0.28, f"{v:.2f}", ha="center", fontweight="bold", fontsize=10)
        ax.set_xlim(-0.02, 1.05); ax.set_title(title, fontweight="bold", fontsize=13)

    axf = axes[3]
    for yi, c in zip(y, CLASSES):
        far = cl[c].get("false_alarm_rate_damage_free_images")
        if far is None:
            axf.text(0.1, yi, "n/a", va="center", color="gray"); continue
        axf.barh(yi, far * 100, height=0.35, color=FAR_COL, alpha=.85)
        axf.text(far * 100 + 0.15, yi, f"{far*100:.2f}%", va="center", fontweight="bold", fontsize=10)
    axf.set_xlim(0, max(10.5, 1.25 * 100 * max([cl[c].get("false_alarm_rate_damage_free_images") or 0 for c in CLASSES])))
    axf.set_title("Damage-Free FAR (%)", fontweight="bold", fontsize=13)

    axes[0].set_yticks(y); axes[0].set_yticklabels([c.capitalize() for c in CLASSES], fontsize=11)
    axes[0].set_ylim(-0.6, len(CLASSES) - 0.35)
    for ax in axes:
        ax.grid(axis="x", ls="--", alpha=.35)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        if ax is not axes[0]: ax.tick_params(labelleft=False)

    #fig.suptitle(f"Overall 2D Transfer Performance ({LABEL[split]}: n = {n_img} images, {n_grp} groups) "
     #            f"- Point Estimate & 95% Group Bootstrap CI", fontweight="bold", fontsize=13.5, y=0.98)
    fig.savefig(outdir / f"slide5_2d_transfer_{split}_metrics.png", dpi=250, bbox_inches="tight")
    fig.savefig(outdir / f"slide5_2d_transfer_{split}_metrics.svg", bbox_inches="tight")
    plt.close(fig)

def sanity(R, counts, split):
    df = counts if split == "all" else counts[counts["split"] == split]
    g = df.groupby("class")[["tp", "fp", "fn", "tn"]].sum()
    for c in CLASSES:
        if c not in g.index: continue
        r = g.loc[c]
        d = 2 * r.tp / max(2 * r.tp + r.fp + r.fn, 1); j = R[split]["classes"][c].get("dice")
        if j is not None and abs(d - j) > 1e-6:
            print(f"[WARN] {split}/{c}: Dice da counts {d:.4f} != JSON {j:.4f} (file counts/JSON non allineati?)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--counts", type=Path, required=False)
    ap.add_argument("--split", nargs="+", default=["all"])
    ap.add_argument("--outdir", type=Path, default=Path("output"))
    a = ap.parse_args(); a.outdir.mkdir(exist_ok=True, parents=True)
    R = json.loads(a.json.read_text())["results"]
    counts = pd.read_csv(a.counts) if a.counts else None
    for s in resolve(a.split):
        if counts is not None:
            sanity(R, counts, s)
        draw_metrics(R, s, a.outdir)
        print("saved", s)

if __name__ == "__main__":
    main()

'''
JSON="/media/sam/SSSD/Thesis/MS-Thesis/outputs/runs/p1ml_t13_upernet_convnext_base_512_ade20k_reg/h1_2d_transfer_v2/H1_2d_transfer.json"
PER_IMAGE_COUNTS="/media/sam/SSSD/Thesis/MS-Thesis/outputs/runs/p1ml_t13_upernet_convnext_base_512_ade20k_reg/h1_2d_transfer_v2/per_image_counts.csv"
OUTDIR="/media/sam/SSSD/bridge_26112026/final_results_ppt_plots/"
'''