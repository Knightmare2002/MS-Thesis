#!/usr/bin/env python3
"""Build roi_union.npy / roi_blocks.npz from roi_views/roi_N/roi_points_index.npy.

Same point sampling as `damage3d.t7_roi_log prepare` (one rng with --seed, blocks in
ascending id order, at most --max-points-per-block points per block), but it needs
neither roi_views_all.csv nor the splits file, so it can run before the annotation ends.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roi-root", type=Path, required=True, help="folder containing roi_N/ subfolders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-points-per-block", type=int, default=300_000, help="0 = all points")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    folders = {}
    for p in a.roi_root.iterdir():
        m = re.fullmatch(r"(?:roi_|block)(\d+)", p.name)
        if p.is_dir() and m and (p / "roi_points_index.npy").is_file():
            folders[int(m.group(1))] = p
    if not folders:
        raise FileNotFoundError(f"No roi_N/roi_points_index.npy in {a.roi_root}")

    rng = np.random.default_rng(a.seed)
    ids, blocks, report = [], [], {}
    for b in sorted(folders):
        idx = np.unique(np.load(folders[b] / "roi_points_index.npy").astype(np.int64))
        n_all = len(idx)
        if a.max_points_per_block and n_all > a.max_points_per_block:
            idx = np.sort(rng.choice(idx, a.max_points_per_block, replace=False))
        ids.append(idx)
        blocks.append(np.full(len(idx), b, np.int16))
        report[b] = {"folder": folders[b].name, "n_in_polygon": n_all, "n_used": len(idx),
                     "sampling_fraction": len(idx) / n_all}
    ids, blocks = np.concatenate(ids), np.concatenate(blocks)
    order = np.argsort(ids, kind="stable")
    ids, blocks = ids[order], blocks[order]
    dup = ids[1:] == ids[:-1]
    if dup.any():
        raise ValueError(f"{int(dup.sum())} points belong to two blocks: polygons overlap.")

    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "roi_union.npy", ids)
    np.savez(a.out / "roi_blocks.npz", source_index=ids, block=blocks)
    summary = {"n_blocks": len(folders), "n_points": int(len(ids)), "min_index": int(ids[0]),
               "max_index": int(ids[-1]), "seed": a.seed, "max_points_per_block": a.max_points_per_block,
               "blocks": report}
    (a.out / "roi_union.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "blocks"}, indent=2))
    print(f"Written: {a.out / 'roi_union.npy'} and {a.out / 'roi_blocks.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
