#!/usr/bin/env python
"""5x5 class activation matrix of the frozen 2D detector on the bridge views.

A[i, j] = P(model class j is active | GT class i is present)   (pixels in `valid`, calibrated frozen thresholds)
  * diagonal A[i, i] = pixel recall of class i (same value as in h1_2d_transfer.json);
  * off-diagonal = how often class j fires on class-i ground truth. Because the task is multi-label,
    part of it is legitimate co-occurrence (GT_i and GT_j on the same pixel); the right panel therefore also
    shows X[i, j] = P(pred j | GT i present AND GT j absent) = genuine cross-class activation.

Pass 1 (needs damage3d + maps + GT, run from the repo root, same inputs as script 30) writes activation_counts.npz;
plotting can then be repeated with --reuse without re-running inference.

usage:
  python activation_matrix_2d.py --maps-dir M --gt-dir G --splits splits.csv --calibration probability_calibration.json \
         --out out_dir --split every
  python activation_matrix_2d.py --out out_dir --reuse --split T
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

CLASSES = ["crack", "spalling", "corrosion", "moisture", "surface"]
ALIAS = {"fit": "C_fit", "c_fit": "C_fit", "cal": "C_cal", "c_cal": "C_cal", "t": "T", "test": "T", "all": "all"}
LABEL = {"C_fit": "C_fit", "C_cal": "C_cal", "T": "T (test)", "all": "All Views"}
K = len(CLASSES)

def image_matrices(pred, gt, valid):
    """pred, gt: (K,H,W) bool; valid: (H,W) bool. Returns counts (all, excl) and denominators (n, n_excl)."""
    pv, gv = pred[:, valid], gt[:, valid]
    hit, xhit = np.zeros((K, K), np.int64), np.zeros((K, K), np.int64)
    n, nx = np.zeros(K, np.int64), np.zeros((K, K), np.int64)
    for i in range(K):
        gi = gv[i]; n[i] = gi.sum()
        for j in range(K):
            hit[i, j] = np.count_nonzero(gi & pv[j])
            if i == j:
                xhit[i, j], nx[i, j] = hit[i, j], n[i]
            else:
                m = gi & ~gv[j]
                nx[i, j] = np.count_nonzero(m); xhit[i, j] = np.count_nonzero(m & pv[j])
    return hit, xhit, n, nx

def read_splits(path):
    images = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for stem in (r["view1"], r["view2"]):
                e = images.setdefault(stem, {"group": r["group"], "split": r["split"]})
                if (e["group"], e["split"]) != (r["group"], r["split"]):
                    raise ValueError(f"{stem}: annotated for different groups/splits (leakage)")
    return images

def compute(a):
    import cv2
    sys.path.insert(0, str(Path.cwd()))
    from damage3d.classes import DAMAGE_CLASSES, MODEL_CLASSES
    from damage3d.providers import FileProvider
    from src.eval.probability_calibration import apply_platt, load_platt, thresholds_from_json
    assert list(DAMAGE_CLASSES) == CLASSES, f"class order differs: {DAMAGE_CLASSES}"
    thr = np.asarray(thresholds_from_json(a.calibration, DAMAGE_CLASSES), np.float32)
    platt = load_platt(a.calibration, DAMAGE_CLASSES)[:2]
    images = read_splits(a.splits); provider = FileProvider(a.maps_dir)
    acc = {s: dict(hit=np.zeros((K, K), np.int64), xhit=np.zeros((K, K), np.int64), n=np.zeros(K, np.int64),
                   nx=np.zeros((K, K), np.int64), n_images=0, groups=set()) for s in ("C_fit", "C_cal", "T", "all")}
    for t, (stem, e) in enumerate(sorted(images.items()), 1):
        with np.load(a.gt_dir / f"{stem}_gt.npz", allow_pickle=False) as g:
            target, valid = g["target"], g["valid"].astype(bool)
        h, w = valid.shape
        probs = apply_platt(provider.get(stem, w, h).probs, *platt)
        pred = np.stack([cv2.resize(probs[c].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > thr[c]
                         for c in range(K)])
        gt = np.stack([target[MODEL_CLASSES.index(c)].astype(bool) for c in CLASSES])
        res = image_matrices(pred, gt, valid)
        for s in (e["split"], "all"):
            for key, v in zip(("hit", "xhit", "n", "nx"), res): acc[s][key] += v
            acc[s]["n_images"] += 1; acc[s]["groups"].add(e["group"])
        print(f"[{t}/{len(images)}] {stem} ({e['split']})")
    flat = {}
    for s, d in acc.items():
        for key in ("hit", "xhit", "n", "nx"): flat[f"{s}__{key}"] = d[key]
        flat[f"{s}__n_images"] = np.array(d["n_images"]); flat[f"{s}__n_groups"] = np.array(len(d["groups"]))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "activation_counts.npz", **flat)
    return flat

def matrices(flat, s):
    A = flat[f"{s}__hit"] / np.maximum(flat[f"{s}__n"][:, None], 1)
    X = flat[f"{s}__xhit"] / np.maximum(flat[f"{s}__nx"], 1)
    A[flat[f"{s}__n"] == 0] = np.nan; X[flat[f"{s}__n"] == 0] = np.nan
    return A, X

def plot(flat, s, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    A, X = matrices(flat, s)
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4))
    ttl = ["P(pred j active | GT i present)", "Cross-activation only: GT j absent (diag = recall)"]
    for ax, M, t in zip(axs, (A, X), ttl):
        im = ax.imshow(np.ma.masked_invalid(M), cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(M):
            if np.isnan(v): ax.text(j, i, "n/a", ha="center", va="center", color="gray"); continue
            ax.text(j, i, f"{100*v:.1f}%", ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if v > .55 else "black")
        for i in range(K): ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fill=False, ec="#d62728", lw=2.2))
        ax.set_xticks(range(K)); ax.set_xticklabels([c.capitalize() for c in CLASSES], rotation=30, ha="right")
        ax.set_yticks(range(K)); ax.set_yticklabels([f"GT {c}" for c in CLASSES])
        ax.set_xlabel("Model class activated (frozen threshold)"); ax.set_title(t, fontweight="bold", fontsize=12)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02, label="fraction of GT pixels")
    n_img, n_grp = int(flat[f"{s}__n_images"]), int(flat[f"{s}__n_groups"])
    fig.suptitle(f"2D class activation matrix ({LABEL[s]}: n = {n_img} images, {n_grp} groups)", fontweight="bold", fontsize=14)
    fig.savefig(out / f"slide5_activation_matrix_{s}.png", dpi=250, bbox_inches="tight")
    fig.savefig(out / f"slide5_activation_matrix_{s}.svg", bbox_inches="tight"); plt.close(fig)

def resolve(sel):
    out = []
    for s in sel:
        if s.lower() == "every": out += ["C_fit", "C_cal", "T", "all"]
        elif s.lower() in ALIAS: out.append(ALIAS[s.lower()])
        else: raise SystemExit(f"unknown split: {s} (fit, cal, T, all, every)")
    return list(dict.fromkeys(out))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-dir", type=Path); 
    ap.add_argument("--gt-dir", type=Path)
    ap.add_argument("--splits", type=Path); 
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--out", type=Path, default=Path("output")); 
    ap.add_argument("--split", nargs="+", default=["all"])
    ap.add_argument("--reuse", action="store_true", help="read out/activation_counts.npz instead of running inference")
    a = ap.parse_args(); a.out.mkdir(exist_ok=True, parents=True)
    if a.reuse:
        flat = dict(np.load(a.out / "activation_counts.npz"))
    else:
        if not all((a.maps_dir, a.gt_dir, a.splits, a.calibration)):
            ap.error("serve --maps-dir --gt-dir --splits --calibration (oppure --reuse)")
        flat = compute(a)
    summary = {}
    for s in resolve(a.split):
        plot(flat, s, a.out); A, X = matrices(flat, s)
        summary[s] = {"A_P(pred_j|GT_i)": np.round(A, 4).tolist(), "X_cross_only": np.round(X, 4).tolist(), "classes": CLASSES}
        print("saved", s)
    (a.out / "activation_matrix.json").write_text(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

'''
MAPS="/media/sam/SSSD/bridge_26112026/damage3d_maps/p1ml_t13_upernet_convnext_base_512_ade20k_reg"
GT="/media/sam/SSSD/bridge_26112026/gt_2d/"
SPLITS="/media/sam/SSSD/bridge_26112026/splits.csv"
CAL="/media/sam/SSSD/Thesis/MS-Thesis/outputs/runs/p1ml_t13_upernet_convnext_base_512_ade20k_reg/eval_curves/probability_calibration.json"

'''
