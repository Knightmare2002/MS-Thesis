#!/usr/bin/env python
"""Step 30 (T6 / H1) - 2D transfer of frozen P1ML maps to the annotated Lincoln Street views.

Inputs (nothing is fitted here):
  * maps     <maps-dir>/<stem>.npz written by scripts/23 (raw probs, 6 channels, downsampled);
  * GT       <gt-dir>/<stem>_gt.npz written by labelme_to_gt.py (target [6,H,W], valid [H,W]);
  * splits   splits.csv (block_id, group, split, view1, view2): defines images, groups, splits;
  * roi csv  optional roi_views_all.csv (block_id or block, stem, gsd_eff_median_mm), for --tol-mm.

Protocol:
  * every annotated image is evaluated ONCE at full GT resolution (probabilities are
    bilinearly upsampled); an image shared by several blocks must belong to one group;
  * pixels outside ``valid`` (roi AND NOT ignore) are excluded;
  * thresholds are FROZEN on DACL10K validation: from --calibration (calibrated scale, Platt
    applied) or from --run-dir / --thresholds (raw scale). Bridge data never choose them;
  * metrics are pooled over pixels (micro) per split; 95% CIs by bootstrap over GROUPS;
  * threshold-free AP and ECE from 1000-bin score histograms; false-alarm rate on
    damage-free images.

Additional, descriptive metrics (they never change the pixel metrics above):
  * tolerance (--tol-px / --tol-mm, --crack-tol-px kept): a predicted pixel within r of a GT
    pixel is not a false positive (tol_precision, tol_fp_px), a GT pixel within r of a
    prediction is found (tol_recall); r in pixels or in mm through the per-image GSD;
  * connected components of the prediction inside ``valid`` (8-connectivity): a component
    is a hit if it overlaps the GT. comp_precision_count = hits / components (detection
    view, every blob counts 1); comp_precision_area = hit-component pixels / predicted pixels
    (each component weighted by its area, as the sigma_j weights of the GlaS object Dice).
    FP pixels split into isolated (components with no GT) and attached (over-extension
    of hit components); isolated FP components binned by area (--fp-size-edges-px);
  * per-image metrics in per_image_metrics.csv (one row per image and class).

Run from the repository root (imports damage3d and src).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from damage3d.classes import DAMAGE_CLASSES, MODEL_CLASSES
from damage3d.fusion import parse_thresholds
from damage3d.providers import FileProvider
from src.eval.probability_calibration import apply_platt, load_platt, sha256_file, thresholds_from_json

BINS = 1000
RUN_THRESHOLDS = Path("eval_multilabel_sliding_calibrated") / "thresholds_per_class_validation_calibrated.json"
COUNT_KEYS = ("tp", "fp", "fn", "tn")


def read_splits(path: Path) -> dict[str, dict]:
    """stem -> {group, split, blocks}; error if an image would span two groups."""
    images: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for stem in (r["view1"].strip(), r["view2"].strip()):
                e = images.setdefault(stem, {"group": r["group"], "split": r["split"], "blocks": []})
                if (e["group"], e["split"]) != (r["group"], r["split"]):
                    raise ValueError(f"{stem} is annotated for different groups/splits: leakage.")
                e["blocks"].append(int(r["block_id"]))
    return images


def frozen_thresholds(args) -> tuple[np.ndarray, str]:
    if args.calibration:
        return thresholds_from_json(args.calibration, DAMAGE_CLASSES), f"calibrated:{args.calibration}"
    if args.thresholds:
        return np.asarray(parse_thresholds(args.thresholds), np.float32), "cli"
    path = args.run_dir / RUN_THRESHOLDS
    thr = json.loads(path.read_text(encoding="utf-8"))["thresholds"]
    return np.array([thr[f"threshold_{c}"] for c in DAMAGE_CLASSES], np.float32), f"raw:{path}"


def parse_class_values(text: str, flag: str) -> dict[str, float]:
    """'crack=4,spalling=2' -> {class: value}; unknown classes or negative values are errors."""
    out = {}
    for item in filter(None, (s.strip() for s in text.split(","))):
        name, _, value = item.partition("=")
        name = name.strip()
        if name not in DAMAGE_CLASSES or not value:
            raise SystemExit(f"{flag}: '{item}' (classes {DAMAGE_CLASSES}, format class=value).")
        out[name] = float(value)
        if out[name] < 0:
            raise SystemExit(f"{flag}: negative tolerance for {name}.")
    return out


def read_gsd(path: Path, images: dict[str, dict]) -> dict[str, float]:
    """stem -> gsd_eff_median_mm of its own annotated block (mm per full-resolution pixel)."""
    gsd: dict[str, list[float]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = r["stem"].strip()
            if s in images and int(r.get("block_id") or r["block"]) in images[s]["blocks"]:
                v = float(r["gsd_eff_median_mm"])
                if np.isfinite(v) and v > 0:
                    gsd[s].append(v)
    missing = sorted(set(images) - gsd.keys())
    if missing:
        raise SystemExit(f"--tol-mm: no finite gsd_eff_median_mm in {path} for {missing}")
    return {s: float(np.median(v)) for s, v in gsd.items()}


def image_counts(prob: np.ndarray, gt: np.ndarray, valid: np.ndarray, thr: float, tol: int,
                 fp_edges: list[int]) -> dict:
    pred, y = prob > thr, gt.astype(bool)
    pv, yv = pred[valid], y[valid]
    out = {"tp": int((pv & yv).sum()), "fp": int((pv & ~yv).sum()),
           "fn": int((~pv & yv).sum()), "tn": int((~pv & ~yv).sum()),
           "hpos": np.histogram(prob[valid][yv], BINS, (0, 1))[0],
           "hneg": np.histogram(prob[valid][~yv], BINS, (0, 1))[0]}
    if tol > 0:  # tolerant precision/recall (annotation width, boundary granularity)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        y_d = cv2.dilate(y.astype(np.uint8), k).astype(bool)
        p_d = cv2.dilate(pred.astype(np.uint8), k).astype(bool)
        out.update(tol_pred=int(pv.sum()), tol_pred_hit=int((pv & y_d[valid]).sum()),
                   tol_gt=int(yv.sum()), tol_gt_hit=int((yv & p_d[valid]).sum()))
        del y_d, p_d

    # Connected components of the prediction restricted to valid (GT outside valid ignored).
    pred_v = pred & valid
    n, lab = cv2.connectedComponents(pred_v.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    area = np.bincount(lab[pred_v], minlength=n)[1:]
    hit = np.bincount(lab[pred_v & y], minlength=n)[1:] > 0
    iso = area[~hit]
    out.update(comp_n=int(n - 1), comp_hit_n=int(hit.sum()), comp_hit_px=int(area[hit].sum()),
               fp_isolated_px=int(iso.sum()))
    edges = [0, *fp_edges, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (iso >= lo) & (iso < hi)
        key = f"{int(lo)}_{'inf' if hi == np.inf else int(hi)}"
        out[f"fpc_n_{key}"] = int(m.sum())
        out[f"fpc_px_{key}"] = int(iso[m].sum())
    return out


def summarize(c: dict) -> dict:
    tp, fp, fn, tn = (float(c[k]) for k in COUNT_KEYS)
    s = {"dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
         "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
         "precision": tp / (tp + fp) if tp + fp else None,
         "recall": tp / (tp + fn) if tp + fn else None,
         "fpr": fp / (fp + tn) if fp + tn else None,
         "prevalence": (tp + fn) / (tp + fp + fn + tn) if tp + fp + fn + tn else None}
    hp, hn = c["hpos"][::-1].cumsum(), c["hneg"][::-1].cumsum()   # descending thresholds
    if hp[-1] > 0:
        prec = hp / np.maximum(hp + hn, 1)
        s["ap"] = float(np.sum(np.diff(np.r_[0, hp / hp[-1]]) * prec))
        centers = (np.arange(BINS) + .5) / BINS
        n = c["hpos"] + c["hneg"]
        edges = np.linspace(0, BINS, 16).astype(int)   # 15 equal-width bins
        err = [abs((c["hpos"][a:b].sum() - (centers[a:b] * n[a:b]).sum())) for a, b in zip(edges[:-1], edges[1:])]
        s["ece"] = float(np.sum(err) / max(n.sum(), 1))
    else:
        s["ap"] = s["ece"] = None
    if "tol_pred" in c:
        p = c["tol_pred_hit"] / c["tol_pred"] if c["tol_pred"] else None
        r = c["tol_gt_hit"] / c["tol_gt"] if c["tol_gt"] else None
        s.update(tol_precision=p, tol_recall=r, tol_f1=2 * p * r / (p + r) if p and r else None,
                 tol_fp_px=int(c["tol_pred"] - c["tol_pred_hit"]), tol_fn_px=int(c["tol_gt"] - c["tol_gt_hit"]))
    pred_px = tp + fp
    s.update(comp_n=int(c["comp_n"]), comp_hit_n=int(c["comp_hit_n"]),
             comp_precision_count=c["comp_hit_n"] / c["comp_n"] if c["comp_n"] else None,
             comp_precision_area=c["comp_hit_px"] / pred_px if pred_px else None,
             fp_isolated_px=int(c["fp_isolated_px"]), fp_attached_px=int(fp - c["fp_isolated_px"]),
             fp_isolated_fraction=c["fp_isolated_px"] / fp if fp else None)
    s["fp_components_by_area_px"] = {k[6:]: {"n": int(c[k]), "px": int(c["fpc_px_" + k[6:]])}
                                     for k in c if k.startswith("fpc_n_")}
    return s


def add(acc: dict, c: dict) -> None:
    for k, v in c.items():
        acc[k] = acc[k] + v if k in acc else (v.copy() if isinstance(v, np.ndarray) else v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps-dir", type=Path, required=True)
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    t = ap.add_mutually_exclusive_group(required=True)
    t.add_argument("--calibration", type=Path, help="scripts/27 probability_calibration.json (Platt + frozen thr)")
    t.add_argument("--run-dir", type=Path, help="P1ML run: raw frozen validation thresholds (scripts/17)")
    t.add_argument("--thresholds", help="explicit frozen thresholds, e.g. 'crack=0.6,...'")
    tol = ap.add_mutually_exclusive_group()
    tol.add_argument("--crack-tol-px", type=int, default=0, help="crack tolerance radius, full-resolution px (0 = off)")
    tol.add_argument("--tol-px", default="", help="per-class radius in px, e.g. 'crack=4,spalling=2'")
    tol.add_argument("--tol-mm", default="", help="per-class radius in mm, e.g. 'crack=1.0' (needs --roi-csv)")
    ap.add_argument("--roi-csv", type=Path, help="roi_views_all.csv: per-image gsd_eff_median_mm for --tol-mm")
    ap.add_argument("--fp-size-edges-px", default="100,1000,10000",
                    help="area bin edges (px) for isolated FP components")
    ap.add_argument("--exclude-blocks", default="", help="sensitivity: comma list of block_id, e.g. '15,20'")
    ap.add_argument("--exclude-groups", default="", help="sensitivity: comma list of groups, e.g. 'G03'")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    images = read_splits(a.splits)
    all_blocks = {b for e in images.values() for b in e["blocks"]}
    all_groups = {e["group"] for e in images.values()}
    excl = {int(b) for b in a.exclude_blocks.split(",") if b.strip()}
    excl_g = {g.strip() for g in a.exclude_groups.split(",") if g.strip()}
    if excl - all_blocks or excl_g - all_groups:
        raise SystemExit(f"Unknown exclusions: blocks {sorted(excl - all_blocks)}, groups {sorted(excl_g - all_groups)}")
    images = {s: e for s, e in images.items() if not set(e["blocks"]) <= excl and e["group"] not in excl_g}
    if not images:
        raise SystemExit("Every image is excluded.")

    if a.crack_tol_px:
        tol_px, tol_mm = {"crack": float(a.crack_tol_px)}, {}
    else:
        tol_px, tol_mm = parse_class_values(a.tol_px, "--tol-px"), parse_class_values(a.tol_mm, "--tol-mm")
    if tol_mm and not a.roi_csv:
        raise SystemExit("--tol-mm needs --roi-csv (per-image GSD).")
    gsd = read_gsd(a.roi_csv, images) if a.roi_csv else {}
    fp_edges = sorted({int(x) for x in a.fp_size_edges_px.split(",") if x.strip()})
    if any(e <= 0 for e in fp_edges):
        raise SystemExit("--fp-size-edges-px must be positive integers.")

    def radius(stem: str, name: str) -> int:
        if name in tol_mm:
            return max(1, int(round(tol_mm[name] / gsd[stem]))) if tol_mm[name] > 0 else 0
        return int(round(tol_px.get(name, 0)))

    thr, thr_source = frozen_thresholds(a)
    platt = load_platt(a.calibration, DAMAGE_CLASSES)[:2] if a.calibration else None
    missing = [s for s in images if not (a.gt_dir / f"{s}_gt.npz").is_file()
               or not (a.maps_dir / f"{s}.npz").is_file()]
    if missing:
        raise SystemExit(f"Missing GT or map for: {missing}")

    provider, rows, metric_rows = FileProvider(a.maps_dir), [], []
    per_img: dict[str, dict] = {}
    for i, (stem, e) in enumerate(sorted(images.items()), 1):
        with np.load(a.gt_dir / f"{stem}_gt.npz", allow_pickle=False) as g:
            target, valid = g["target"], g["valid"].astype(bool)
        h, w = valid.shape
        probs = provider.get(stem, w, h).probs            # (5, h', w'), DAMAGE_CLASSES order
        if platt is not None:
            probs = apply_platt(probs, *platt)
        per_img[stem] = {}
        base = {"stem": stem, "blocks": "+".join(map(str, e["blocks"])), "group": e["group"], "split": e["split"]}
        for c, name in enumerate(DAMAGE_CLASSES):
            p = cv2.resize(probs[c].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            gt = target[MODEL_CLASSES.index(name)]
            r = radius(stem, name)
            cnt = image_counts(p, gt, valid, float(thr[c]), r, fp_edges)
            per_img[stem][name] = cnt
            rows.append({**base, "class": name, "threshold": float(thr[c]), **{k: cnt[k] for k in COUNT_KEYS}})
            m = summarize(cnt)
            bins = m.pop("fp_components_by_area_px")
            metric_rows.append({**base, "class": name, "threshold": float(thr[c]), "tol_radius_px": r,
                                "gsd_mm": gsd.get(stem), "valid_px": int(valid.sum()),
                                "gt_px": cnt["tp"] + cnt["fn"], "pred_px": cnt["tp"] + cnt["fp"],
                                **{k: cnt[k] for k in COUNT_KEYS}, **m,
                                **{f"fpc_{k}_{q}": v[q] for k, v in bins.items() for q in ("n", "px")}})
        print(f"[{i}/{len(images)}] {stem} ({e['split']}, {e['group']}) valid={valid.mean():.3f}")

    rng = np.random.default_rng(a.seed)
    report = {"thresholds": dict(zip(DAMAGE_CLASSES, map(float, thr))), "threshold_source": thr_source,
              "splits_sha256": sha256_file(a.splits), "excluded_blocks": sorted(excl),
              "excluded_groups": sorted(excl_g), "crack_tol_px": a.crack_tol_px,
              "tolerance": {"px": tol_px, "mm": tol_mm, "gsd_source": str(a.roi_csv) if a.roi_csv else None},
              "fp_size_edges_px": fp_edges, "n_images": len(images), "results": {}}
    hist_out = {}
    for split in ("C_fit", "C_cal", "T", "all"):
        stems = [s for s, e in images.items() if split == "all" or e["split"] == split]
        groups = sorted({images[s]["group"] for s in stems})
        res = {"n_images": len(stems), "groups": groups, "classes": {}}
        for name in DAMAGE_CLASSES:
            by_group = defaultdict(dict)
            for s in stems:
                add(by_group[images[s]["group"]], per_img[s][name])
            pooled: dict = {}
            for gacc in by_group.values():
                add(pooled, gacc)
            m = summarize(pooled) if pooled else {}
            hist_out[f"{split}__{name}__hpos"] = pooled["hpos"]
            hist_out[f"{split}__{name}__hneg"] = pooled["hneg"]
            boot = defaultdict(list)
            for _ in range(a.bootstrap if len(groups) > 1 else 0):
                acc: dict = {}
                for gname in rng.choice(groups, len(groups), replace=True):
                    add(acc, by_group[gname])
                for k, v in summarize(acc).items():
                    if isinstance(v, float):
                        boot[k].append(v)
            m["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                         for k, v in boot.items() if len(v) >= .9 * a.bootstrap}
            m["n_positive_groups"] = sum(1 for g in by_group.values() if g["tp"] + g["fn"] > 0)
            clean = [s for s in stems if all(per_img[s][c]["tp"] + per_img[s][c]["fn"] == 0
                                             for c in DAMAGE_CLASSES)]
            fp_c = sum(per_img[s][name]["fp"] for s in clean)
            n_c = sum(per_img[s][name]["fp"] + per_img[s][name]["tn"] for s in clean)
            m["false_alarm_rate_damage_free_images"] = fp_c / n_c if n_c else None
            res["classes"][name] = m
        report["results"][split] = res

    a.out.mkdir(parents=True, exist_ok=True)
    for fname, data in (("per_image_counts.csv", rows), ("per_image_metrics.csv", metric_rows)):
        with open(a.out / fname, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    (a.out / "h1_2d_transfer.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(a.out / "h1_2d_transfer_histograms.npz", **hist_out)
    fmt = lambda v: "  n/a" if v is None else f"{v:.3f}"
    for split, res in report["results"].items():
        print(f"\n{split}: {res['n_images']} images, groups {res['groups']}")
        for name, m in res["classes"].items():
            if not m.get("dice") and m.get("dice") != 0:
                print(f"  {name:10s} n/a")
                continue
            tol_txt = f" tolP {fmt(m.get('tol_precision'))} tolR {fmt(m.get('tol_recall'))}" if "tol_precision" in m else ""
            print(f"  {name:10s} dice {fmt(m['dice'])} P {fmt(m['precision'])} R {fmt(m['recall'])} "
                  f"AP {fmt(m['ap'])} FPR {fmt(m['fpr'])} compP {fmt(m['comp_precision_count'])}/"
                  f"{fmt(m['comp_precision_area'])} isoFP {fmt(m['fp_isolated_fraction'])}{tol_txt} "
                  f"pos.groups {m['n_positive_groups']}")
    print(f"\nWritten {a.out / 'h1_2d_transfer.json'}, per_image_counts.csv and per_image_metrics.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
