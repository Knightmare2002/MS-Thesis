"""Aggregate roi_views/roi_N/{roi_views.csv, summary.json} into roi_views_all.csv and summary_all.json.

Output files are written inside --roi-root (no new folders). With --splits only the blocks listed
in splits.csv are kept, so blocks deleted from Metashape (old roi_N folders still on disk) are
excluded. summary_all.json keys are "block<N>" (read by damage3d.lift_gt); the CSV column
block_folder is the folder name (read by damage3d.t7_roi_log prepare).
"""
from pathlib import Path
import argparse
import csv
import json
import math
import re

PROJECT_ROOT = Path("/media/sam/SSSD/bridge_26112026")


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roi-root", type=Path, default=PROJECT_ROOT / "roi_views")
    ap.add_argument("--splits", type=Path, help="keep only the block_id listed here")
    a = ap.parse_args(argv)

    folders = {}
    for p in a.roi_root.iterdir():
        m = re.fullmatch(r"(?:roi_|block)(\d+)", p.name)
        if p.is_dir() and m:
            b = int(m.group(1))
            if b in folders:
                raise ValueError(f"Block {b} found twice: {folders[b].name} and {p.name}")
            folders[b] = p
    if not folders:
        raise RuntimeError(f"No roi_N folder in {a.roi_root}")

    if a.splits:
        with a.splits.open(newline="", encoding="utf-8-sig") as f:
            wanted = {int(r["block_id"]) for r in csv.DictReader(f)}
        missing = sorted(wanted - folders.keys())
        if missing:
            raise FileNotFoundError(f"Blocks in splits.csv without a roi folder: {missing}")
        skipped = sorted(folders.keys() - wanted)
        folders = {b: folders[b] for b in wanted}
        if skipped:
            print(f"Skipped (not in splits.csv): {skipped}")

    rows, summaries, columns = [], {}, ["block_id", "block_folder"]
    for b in sorted(folders):
        folder = folders[b]
        csv_path, json_path = folder / "roi_views.csv", folder / "summary.json"
        if not csv_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"roi_views.csv or summary.json missing in {folder}")
        with json_path.open(encoding="utf-8-sig") as f:
            summaries[f"block{b}"] = json.load(f)
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"CSV without header: {csv_path}")
            if {"block_id", "block_folder"} & set(reader.fieldnames):
                raise ValueError(f"Provenance columns already present: {csv_path}")
            for name in reader.fieldnames:
                if name not in columns:
                    columns.append(name)
            for row in reader:
                if None in row:
                    raise ValueError(f"Invalid CSV row: {csv_path}")
                rows.append({"block_id": b, "block_folder": folder.name, **row})

    with (a.roi_root / "roi_views_all.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (a.roi_root / "summary_all.json").open("w", encoding="utf-8") as f:
        json.dump(clean(summaries), f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"Merged {len(folders)} blocks, {len(rows)} CSV rows: {sorted(folders)}")
    print(f"Written: {a.roi_root / 'roi_views_all.csv'} and {a.roi_root / 'summary_all.json'}")


if __name__ == "__main__":
    main()
