#!/usr/bin/env python3
"""Replace the auto ROI shapes of one or more blocks in already annotated Labelme JSONs.

Use after regenerating roi_views into a TEMPORARY labelme folder (e.g. with --surface-depth):
for every JSON in --annotated that also exists in --new, the shapes whose description is
``auto:roi_views:roi_<N>`` (label ``roi`` and, with --with-ignore, ``ignore``) are replaced by
the new ones. Damage polygons, other blocks' shapes and manual shapes are never touched.
A ``.bak`` copy of every modified JSON is written first.

Example:
    python Utils/transplant_roi_shapes.py \
        --new /media/sam/SSSD/bridge_26112026/labelme_json_surface \
        --annotated /media/sam/SSSD/bridge_26112026/labelme_json_selected_annotated \
        --blocks 17 --dry-run
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

AUTO_TAG = "auto:roi_views"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True, help="labelme folder written by the new roi_views run")
    ap.add_argument("--annotated", type=Path, required=True, help="folder with the annotated JSONs to update")
    ap.add_argument("--blocks", required=True, help="comma-separated block ids, e.g. 17 or 3,17,21")
    ap.add_argument("--with-ignore", action="store_true",
                    help="also replace the auto ignore shapes (default: keep your current ignore shapes)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    a = ap.parse_args(argv)

    labels = {"roi", "ignore"} if a.with_ignore else {"roi"}
    tags = {f"{AUTO_TAG}:roi_{b.strip()}" for b in a.blocks.split(",") if b.strip()}
    n_files = 0
    for path in sorted(a.annotated.glob("*.json")):
        new_path = a.new / path.name
        if not new_path.is_file():
            continue
        new_shapes = [s for s in json.loads(new_path.read_text(encoding="utf-8")).get("shapes", [])
                      if s.get("description") in tags and s.get("label") in labels]
        if not new_shapes:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        old = data.get("shapes", [])
        is_old = [s.get("description") in tags and s.get("label") in labels for s in old]
        kept = [s for s, drop in zip(old, is_old) if not drop]
        new_holes = sum(s["label"] == "ignore" for s in new_shapes)
        print(f"{path.name}: {sum(is_old)} old -> {len(new_shapes)} new shapes "
              f"({', '.join(sorted({s['description'] for s in new_shapes}))}"
              f"{f', {new_holes} ignore' if new_holes else ''})")
        n_files += 1
        if a.dry_run:
            continue
        shutil.copy2(path, path.with_suffix(".json.bak"))
        data["shapes"] = new_shapes + kept
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)
    print(f"{n_files} JSON {'would be ' if a.dry_run else ''}updated in {a.annotated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())