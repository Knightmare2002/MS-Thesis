#!/usr/bin/env python
"""F1-vs-threshold curves, one per class, on ONE plot, with the frozen threshold of each class projected on its curve.

What it reproduces: freeze() in damage3d/supervised_direction_a.py picks, for every class and method, the threshold of
q['threshold_grid'] that maximises the AREA-WEIGHTED F1 on C_cal (ties -> first). The curves are not stored in the
frozen JSON (only the chosen thresholds), so this script re-scores the split with the SAME code (score_split, f1_grid)
and plots F1(threshold). It checks that the argmax of each curve equals frozen['thresholds'][class][method].

Run from the repo root (needs damage3d + the observation log; same inputs as `freeze`):
  python Utils/plot_f1_threshold.py --run "$RUN" --regions "$REGIONS" --params direction_a_results/base_params.json \
      --config configs/supervised_a_v2.json --splits splits.csv --buffer 0.5 \
      --frozen direction_a_results/frozen_v2.json --method censored --split cal --out out
  # curves are cached in out/f1_curves_*.json; re-plot (other method / style) without re-scoring:
  python Utils/plot_f1_threshold.py --frozen direction_a_results/frozen_v2.json --reuse --method llr --split cal --out out
  --split cal  : curve on C_cal (where the thresholds were chosen)
  --split test : curve on T with the C_cal thresholds projected (shows how well the threshold transfers)
  --split both : both figures
Cross-fitting folds: add  --cv-plan direction_a_results/cv_plan.json --fold K --variant effective|constant
(with the matching --frozen cv_K_<variant>_frozen.json).
"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

CLASSES = ["crack", "spalling", "corrosion", "moisture", "surface"]
COLORS = {"crack": "#d62728", "spalling": "#ff7f0e", "corrosion": "#8c564b", "moisture": "#1f77b4", "surface": "#2ca02c"}
SPLIT_NAME = {"cal": "C_cal", "test": "T"}

def compute(a, split):
    sys.path.insert(0, str(Path.cwd()))
    import damage3d.supervised_direction_a as sda
    ns = SimpleNamespace(run=a.run, regions=a.regions, params=a.params, config=a.config, splits=a.splits,
                         buffer=a.buffer, cv_plan=a.cv_plan, fold=a.fold, variant=a.variant,
                         min_view_gsd=None, preflight=None, fit=None, frozen=a.frozen, out=None)
    q, d, p, model, prov = sda.context(ns)
    artifact = sda.read_json(a.frozen); sda.check_artifact(artifact, prov, q, p)
    if artifact.get("kind") != "frozen": raise SystemExit("--frozen deve essere un file frozen*.json")
    pair = sda.annotated_pairs(ns, d)
    rows, counts, scores, geo = sda.score_split(ns, d, model, q, artifact, SPLIT_NAME[split], pair, artifact.get("degradation"))
    w = d["area"][rows]; grid = list(q["threshold_grid"]); out = {}
    for c in q["classes"]:
        j = list(sda.DAMAGE_CLASSES).index(c); y = d["labels"][rows, j]
        use = (y >= 0) & (counts[c] >= q["min_views"]); out[c] = {}
        for m in sda.ALL_METHODS:
            ok = use & np.isfinite(scores[c][m])
            if len(np.unique(y[ok])) != 2: out[c][m] = None; continue
            v = sda.f1_grid(y[ok], scores[c][m][ok], w[ok], grid)
            out[c][m] = [None if x is None else float(x) for x in v]
    return dict(split=SPLIT_NAME[split], grid=grid, curves=out, thresholds=artifact["thresholds"],
                threshold_split=artifact.get("threshold_split"), config=str(a.config), tie_policy=artifact.get("tie_policy"))

def plot(res, method, out_png):
    import matplotlib.pyplot as plt
    grid = np.asarray(res["grid"]); fig, ax = plt.subplots(figsize=(10.5, 5.8)); notes = []
    for c in CLASSES:
        cur = res["curves"].get(c, {}).get(method); thr = res["thresholds"].get(c, {}).get(method)
        if cur is None: continue
        f = np.array([np.nan if x is None else x for x in cur]); col = COLORS[c]
        ax.plot(grid, f, color=col, lw=2.2, label=None)
        if thr is None: continue
        k = int(np.argmin(np.abs(grid - thr))); fy = f[k]
        ax.plot([thr, thr], [0, fy], color=col, ls=":", lw=1.4)
        ax.plot([thr], [fy], "o", color=col, mec="k", ms=9, zorder=5,
                label=f"{c}:  threshold {thr:g}  ->  F1 {fy:.3f}   (curve max {np.nanmax(f):.3f} @ {grid[int(np.nanargmax(f))]:g})")
        if res["split"] == "C_cal" and abs(grid[int(np.nanargmax(f))] - thr) > 1e-9:
            notes.append(f"{c}: argmax {grid[int(np.nanargmax(f))]:g} != frozen {thr:g}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel("Decision threshold"); ax.set_ylabel("Area-weighted F1")
    where = "chosen here" if res["split"] == "C_cal" else "thresholds chosen on C_cal, projected on T"
    #ax.set_title(f"F1 vs threshold - method '{method}' - {res['split']} ({where})", loc="left", fontweight="bold", fontsize=12)
    ax.grid(alpha=.3)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    #ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.text(0.01, 0.005, f"Frozen thresholds from {res['threshold_split']} (argmax F1 over the config grid, ties -> first). Config: {Path(res['config']).name}."
             + ("  WARNING: " + "; ".join(notes) if notes else ""), fontsize=8, color="#a31515" if notes else "gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out_png, dpi=250); fig.savefig(out_png.with_suffix(".svg")); plt.close(fig)
    return notes

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path); 
    ap.add_argument("--regions", type=Path); 
    ap.add_argument("--params", type=Path)
    ap.add_argument("--config", type=Path); 
    ap.add_argument("--splits", type=Path); 
    ap.add_argument("--buffer", type=float)
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--cv-plan", dest="cv_plan", type=Path, default=None); 
    ap.add_argument("--fold", type=int, choices=range(4))
    ap.add_argument("--variant", choices=("effective", "constant"))
    ap.add_argument("--method", default="censored", help="mean max llr pi_mean pi_llr censored best_view annotated_view")
    ap.add_argument("--split", choices=("cal", "test", "both"), default="cal")
    ap.add_argument("--reuse", action="store_true"); 
    ap.add_argument("--out", type=Path, default=Path("output"))
    a = ap.parse_args(argv); a.out.mkdir(parents=True, exist_ok=True)
    tag = a.frozen.stem
    for split in (["cal", "test"] if a.split == "both" else [a.split]):
        cache = a.out / f"f1_curves_{tag}_{split}.json"
        if a.reuse and cache.exists(): res = json.loads(cache.read_text())
        else:
            need = [k for k in ("run", "regions", "params", "config", "splits", "buffer") if getattr(a, k) is None]
            if need: ap.error("mancano: " + ", ".join("--" + n for n in need) + " (oppure --reuse con cache esistente)")
            res = compute(a, split); cache.write_text(json.dumps(res))
        png = a.out / f"f1_threshold_{tag}_{a.method}_{split}.png"; notes = plot(res, a.method, png)
        print("saved", png, "| mismatches:", notes or "none")

if __name__ == "__main__":
    main()

'''
RUN="/media/sam/SSSD/bridge_26112026/damage3d_runs/t13_full_150M_surface"
REGIONS="/media/sam/SSSD/bridge_26112026/direction_a/regions.npz"
OUT="/media/sam/SSSD/bridge_26112026/final_results_ppt_plots"
PARAMS="/media/sam/SSSD/bridge_26112026/direction_a/base_params.json"
CONFIG="/media/sam/SSSD/Thesis/MS-Thesis/configs/supervised_a_v1.json"
SPLITS="/media/sam/SSSD/bridge_26112026/splits.csv"
FROZEN="/media/sam/SSSD/bridge_26112026/direction_a/frozen_v1.json"
'''