"""T8: lift the 2D Labelme GT of the two annotated views of each block to the ROI points.

For a point of block b the labels come ONLY from the two annotated views of b (splits.csv
view1/view2), sampled at the nearest GT pixel of its logged (u, v). Per view and class:
1/0 if the pixel is valid, -1 if the point is not observed by that view or the pixel is
outside ``valid``. Two-view combination (``--combine``):
  agree (primary): both known and equal -> value; disagree -> -1; one known -> value; none -> -1
  or    (sensitivity): any 1 -> 1, else any 0 -> 0, else -1
Output: regions NPZ accepted by experiment_data.regions (region = group, split from splits.csv,
area = block ROI area / n points used) + per-block report JSON (view agreement, -1 fraction).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damage3d.classes import DAMAGE_CLASSES, NUM_CLASSES  # noqa: E402
from damage3d.experiment_data import regions as check_regions  # noqa: E402
from damage3d.observations import iter_observations  # noqa: E402
from damage3d.ply_io import PlyPointSource  # noqa: E402


def _rss_gib() -> float:
    try:  # Linux: resident set size of this process
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, ValueError, AttributeError):
        return float("nan")


def _hms(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "?"
    seconds = int(round(seconds))
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def log(msg: str, t0: float) -> None:
    now = time.time()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    print(f"[{stamp} | +{_hms(now - t0)} | RSS {_rss_gib():.1f} GiB] {msg}", flush=True)


def eta(done: float, total: float, start: float) -> str:
    """'x%, ETA h:mm:ss (end ~HH:MM:SS)' from the progress since ``start``."""
    dt = time.time() - start
    if done <= 0 or total <= 0:
        return "ETA ?"
    left = dt * (total - done) / done
    end = time.strftime("%H:%M:%S", time.localtime(time.time() + left))
    return f"{100 * done / total:.1f}%, ETA {_hms(left)} (end ~{end})"


def log_records(run: Path) -> tuple[int, int, float]:
    """Shards, records and GiB of the observation log, from the .npy headers only."""
    files = sorted((run / "observations").glob("chunk_*_batch_*.npy"))
    total = 0
    for path in files:
        total += len(np.load(path, mmap_mode="r", allow_pickle=False))
    return len(files), total, sum(p.stat().st_size for p in files) / 2**30


def combine(v1, v2, mode):
    if mode == "agree":
        out = np.where(v1 < 0, v2, np.where(v2 < 0, v1, np.where(v1 == v2, v1, -1)))
    else:
        out = np.where((v1 == 1) | (v2 == 1), 1, np.where((v1 == 0) | (v2 == 0), 0, -1))
    return out.astype(np.int8)


def agreement(v1, v2):
    """Per class on points known in both views: Dice of positives, Cohen kappa, n."""
    res = {}
    for c, name in enumerate(DAMAGE_CLASSES):
        ok = (v1[:, c] >= 0) & (v2[:, c] >= 0)
        a, b = v1[ok, c] == 1, v2[ok, c] == 1
        n = int(ok.sum())
        if not n:
            res[name] = {"n_both": 0}
            continue
        po = float(np.mean(a == b))
        pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
        s = int(a.sum() + b.sum())
        res[name] = {"n_both": n, "pos_view1": float(a.mean()), "pos_view2": float(b.mean()),
                     "dice": float(2 * np.sum(a & b) / s) if s else None,
                     "kappa": float((po - pe) / (1 - pe)) if pe < 1 else None}
    return res


def main(argv=None):
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="T7 damage3d run (observation log)")
    ap.add_argument("--roi-blocks", type=Path, required=True, help="roi_blocks.npz from t7_roi_log prepare")
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True, help="roi_views summary_all.json (ROI areas)")
    ap.add_argument("--gt-dir", type=Path, required=True, help="<stem>_gt.npz from labelme_to_gt.py")
    ap.add_argument("--ply", type=Path, required=True, help="source PLY used by the run (xyz)")
    ap.add_argument("--buffer", type=float, required=True, help="split buffer, source units (m")
    ap.add_argument("--mm-per-unit", type=float, default=1000, help="report only")
    ap.add_argument("--combine", choices=("agree", "or"), default="agree")
    ap.add_argument("--out", type=Path, required=True, help="regions .npz (report: same name .json)")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(f"{a.out}: choose a new output.")

    log("Loading splits, summary, run metadata, and ROI blocks...", t0)
    with open(a.splits, newline="", encoding="utf-8-sig") as f:
        rows = {int(r["block_id"]): r for r in csv.DictReader(f)}
    summary = json.loads(a.summary.read_text(encoding="utf-8"))
    meta = json.loads((a.run / "observations/meta.json").read_text(encoding="utf-8"))
    cams = {int(c["camera"]): c for c in meta["cameras"]}
    cam_of = {c["stem"]: k for k, c in cams.items()}
    rb = np.load(a.roi_blocks)
    ids, blocks = rb["source_index"].astype(np.int64), rb["block"].astype(int)
    n = len(ids)
    unique_blocks = np.unique(blocks)
    if set(unique_blocks) - rows.keys():
        raise ValueError("Blocks in roi_blocks.npz missing from splits.csv.")
    log(f"Loaded {n:,} ROI points across {len(unique_blocks)} blocks, {len(cams)} run cameras, "
        f"{len(set(r['group'] for b, r in rows.items() if b in set(unique_blocks)))} groups.", t0)
    if len(ids) > 1 and np.any(ids[1:] <= ids[:-1]):
        raise ValueError("roi_blocks source_index must be sorted and unique.")
    for b in unique_blocks:
        if f"block{b}" not in summary:
            raise ValueError(f"Block {b} missing from {a.summary}.")

    # Pass 1: keep only (point, annotated view of its own block) records.
    view_cam = np.full((n, 2), -1, np.int64)
    for b in unique_blocks:
        for j, key in enumerate(("view1", "view2")):
            s = rows[b][key].strip()
            if s not in cam_of:
                raise ValueError(f"Block {b}: annotated view {s} not in run cameras.")
            view_cam[blocks == b, j] = cam_of[s]

    n_files, n_total, gib = log_records(a.run)
    log(f"Pass 1: streaming observation log ({n_files} shards, {n_total:,} records, {gib:.1f} GiB) "
        "to collect annotated view projections...", t0)
    hits = {0: [], 1: []}
    n_chunks, n_read, n_hit, t1 = 0, 0, [0, 0], time.time()
    for rec in iter_observations(a.run, ids):
        n_chunks += 1
        n_read += len(rec)
        pos = np.searchsorted(ids, rec["source_index"])
        for j in (0, 1):
            m = rec["camera"] == view_cam[pos, j]
            n_hit[j] += int(m.sum())
            hits[j].append((pos[m], rec["camera"][m].astype(int), rec["u"][m], rec["v"][m]))
        if n_chunks % 25 == 0:
            log(f"  ...{n_chunks} blocks, {n_read:,}/{n_total:,} ROI records "
                f"({n_read / max(time.time() - t1, 1e-9) / 1e6:.1f} M/s), {eta(n_read, n_total, t1)}", t0)
    log(f"Pass 1 complete: {n_chunks} blocks, {n_read:,} ROI records "
        f"({n_total - n_read:,} records outside roi_blocks), annotated-view projections: "
        f"view1 {n_hit[0]:,}, view2 {n_hit[1]:,}.", t0)

    # Pass 2: one GT image in memory at a time.
    log("Pass 2: sampling 2D ground-truth masks onto 3D points...", t0)
    lab = np.full((2, n, NUM_CLASSES), -1, np.int8)
    t2, n_img, done_img = time.time(), 2 * len(unique_blocks), 0
    for j in (0, 1):
        if not hits[j]:
            continue
        pos, cam, u, v = (np.concatenate(x) for x in zip(*hits[j]))
        unique_cams = np.unique(cam)
        log(f"  View {j + 1}: sampling {len(pos):,} projections across {len(unique_cams)} GT images...", t0)
        for idx_c, k in enumerate(unique_cams, 1):
            stem = cams[k]["stem"]
            with np.load(a.gt_dir / f"{stem}_gt.npz", allow_pickle=False) as g:
                target, valid, names = g["target"], g["valid"], g["classes"].tolist()
            h, w = valid.shape
            sel = cam == k
            # Metashape corner convention: pixel (i, j) covers [j, j+1) x [i, i+1); rescale if GT size differs.
            col = np.floor(u[sel] * w / cams[k]["width"]).astype(np.int64)
            row = np.floor(v[sel] * h / cams[k]["height"]).astype(np.int64)
            inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
            p, col, row = pos[sel][inside], col[inside], row[inside]
            ok = valid[row, col]
            done_img += 1
            for c, name in enumerate(DAMAGE_CLASSES):
                val = target[names.index(name), row, col].astype(np.int8)
                lab[j, p[ok], c] = val[ok]
            if idx_c % 5 == 0 or idx_c == len(unique_cams):
                log(f"    [{idx_c}/{len(unique_cams)}] sampled {stem}: {int(sel.sum()):,} projections, "
                    f"{int(inside.sum()):,} inside image, {int(ok.sum()):,} valid; {eta(done_img, n_img, t2)}", t0)

    log(f"Combining two-view labels with mode='{a.combine}'...", t0)
    labels = combine(lab[0], lab[1], a.combine)
    known = labels >= 0
    log("Labels: " + ", ".join(f"{nm} known {known[:, c].mean():.3f} pos {np.mean(labels[:, c] == 1):.4f}"
                               for c, nm in enumerate(DAMAGE_CLASSES)), t0)
    none = ~known.any(1)
    if none.any():
        log("Points without any known label per block: " + ", ".join(
            f"{int(b)}:{int(none[blocks == b].sum()):,}" for b in unique_blocks if none[blocks == b].any()), t0)

    log("Computing per-point areas and reading XYZ coordinates from PLY...", t0)
    area = np.empty(n)
    for b in unique_blocks:
        m = blocks == b
        area[m] = summary[f"block{b}"]["roi"]["area_source_units2"] / m.sum()
    xyz = PlyPointSource(a.ply).xyz(ids)
    log(f"XYZ read: bbox min {np.round(xyz.min(0), 3).tolist()} max {np.round(xyz.max(0), 3).tolist()} "
        f"(source units).", t0)

    log(f"Saving compressed regions NPZ to {a.out}...", t0)
    out = {"source_index": ids, "region": np.array([rows[b]["group"] for b in blocks]),
           "split": np.array([rows[b]["split"] for b in blocks]), "xyz": xyz, "area": area,
           "labels": labels, "classes": np.array(DAMAGE_CLASSES), "block": blocks.astype(np.int16),
           "view_labels": np.moveaxis(lab, 0, 1)}  # (N,2,C) for audits
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    log(f"Saved {a.out.stat().st_size / 2**20:.0f} MiB.", t0)

    log(f"Running contract check (buffer={a.buffer})...", t0)
    check_regions(a.out, a.buffer, log=lambda m: log("  " + m, t0))  # unique ids, no region across splits, buffer

    log("Generating per-block agreement & coverage report JSON...", t0)
    report = {"combine": a.combine, "buffer": a.buffer, "n_points": n, "blocks": {}}
    for b in unique_blocks:
        m = blocks == b
        report["blocks"][int(b)] = {
            "group": rows[b]["group"], "split": rows[b]["split"], "n_points": int(m.sum()),
            "observed_view1": float(np.mean(lab[0, m, 0] >= 0)), "observed_view2": float(np.mean(lab[1, m, 0] >= 0)),
            "unknown_fraction": {nm: float(np.mean(labels[m, c] < 0)) for c, nm in enumerate(DAMAGE_CLASSES)},
            "positive_area_fraction": {nm: float(np.mean(labels[m, c] == 1)) for c, nm in enumerate(DAMAGE_CLASSES)},
            "view_agreement": agreement(lab[0, m], lab[1, m]),
            "point_spacing_mm_est": float(np.sqrt(area[m][0]) * a.mm_per_unit)}
    report_path = a.out.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log(f"Done. Written {a.out} and {report_path}", t0)
    print(json.dumps({b: {k: r[k] for k in ("split", "n_points", "observed_view1", "observed_view2")}
                      for b, r in report["blocks"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())