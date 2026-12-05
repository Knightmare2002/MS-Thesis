#!/usr/bin/env python3
"""Batch runner for damage3d.roi_views with in-memory reuse of MeshOcclusion. -> source ~/venv/thesis/bin/activate"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Project paths configuration
REPO = Path("/media/sam/SSSD/Thesis/MS-Thesis")
PROJECT_ROOT = Path("/media/sam/SSSD/bridge_26112026")
'''
REPO = Path("D:\\Thesis")
PROJECT_ROOT = Path("D:\\bridge_26112026")
'''

for p in (REPO / "patch", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from damage3d.mesh_visibility import MeshOcclusion
from damage3d.roi_views import build_parser, read_polygons, run


def parse_target_ids(target: str, available_ids: list[str]) -> list[str]:
    if target == "all":
        return available_ids
    if "-" in target:
        start_s, end_s = target.split("-", 1)
        start, end = int(start_s), int(end_s)
        return [str(i) for i in range(start, end + 1) if str(i) in available_ids]
    return [t.strip() for t in target.split(",") if t.strip()]


def main() -> int:
    cli = argparse.ArgumentParser(description="Run roi_views on a single ROI, a range, or all ROIs.")
    cli.add_argument(
        "target",
        nargs="?",
        default="all",
        help="Single ID (e.g., 5), range (e.g., 10-20), comma-separated list (e.g., 1,4,9), or 'all' (default).",
    )
    cli.add_argument("--replace-roi", action="store_true", help="Overwrite existing auto ROI shapes in Labelme JSONs.")
    cli.add_argument("--continue-on-error", action="store_true", help="Continue processing remaining ROIs if one fails.")
    cli.add_argument("--min-image-coverage", type=float, default=0.05, help="Eligibility: min ROI fraction of the image.")
    cli.add_argument("--surface-depth", type=float, default=None,
                     help="Extend the ROI into recesses down to this plane distance (source units, m).")
    cli.add_argument("--surface-voxel", type=float, default=None, help="Voxel of the connectivity test (default 0.03).")
    cli.add_argument("--labelme-dir", type=Path, default=None, help="Labelme output folder (default <root>/labelme_json).")
    cli.add_argument("--roi-root", type=Path, default=None, help="roi_N output root (default <root>/roi_views).")
    user_args = cli.parse_args()

    cameras_xml = PROJECT_ROOT / "cameras_local.xml"
    mesh_path = PROJECT_ROOT / "mesh" / "model_medium_quality.obj"
    images_dir = PROJECT_ROOT / "150_Lincoln_St_26112026_mixed"
    polygons_path = PROJECT_ROOT / "blocks_coordinates.txt"
    labelme_dir = user_args.labelme_dir or PROJECT_ROOT / "labelme_json"
    roi_root = user_args.roi_root or PROJECT_ROOT / "roi_views"

    # Read polygon IDs directly from blocks_coordinates.txt (sorted numerically when integers)
    polys = read_polygons(polygons_path)
    available_ids = sorted(polys.keys(), key=lambda k: (0, int(k)) if k.isdigit() else (1, k))
    target_ids = parse_target_ids(user_args.target, available_ids)

    if not target_ids:
        print(f"No valid polygon ID found for '{user_args.target}'. Available IDs: {available_ids}")
        return 1

    n_total = len(target_ids)
    print("=" * 64)
    print(f" Starting batch roi_views | Target: {user_args.target} ({n_total} ROIs)")
    print(f" Loading mesh (one-time): {mesh_path}")
    print("=" * 64)

    t_mesh = time.time()
    occ = MeshOcclusion(mesh_path)
    print(f" Mesh loaded in {time.time() - t_mesh:.1f}s\n")

    parser = build_parser()
    t_start_all = time.time()
    failed: list[tuple[str, str]] = []

    for idx, poly_id in enumerate(target_ids, 1):
        roi_name = f"roi_{poly_id}"
        out_dir = roi_root / roi_name
        cam_list_path = PROJECT_ROOT / "roi_cameras" / f"roi_{poly_id}.txt"
        t0 = time.time()

        print(f">>> [{idx}/{n_total}] Processing ROI ID={poly_id} ({roi_name}) | Time: {time.strftime('%H:%M:%S')}")

        argv = [
            "--project-root", str(PROJECT_ROOT),
            "--polygons", str(polygons_path),
            "--polygon-id", str(poly_id),
            "--name", roi_name,
            "--cameras-xml", str(cameras_xml),
            "--camera-list", str(cam_list_path),
            "--mesh", str(mesh_path),
            "--images-dir", str(images_dir),
            "--out", str(out_dir),
            "--labelme-dir", str(labelme_dir),
            "--labelme-cameras", "eligible",
            "--point-frame", "transformed",
            "--polygon-frame", "auto",
            "--mm-per-unit", "1000",
            "--map-downsample", "2",
            "--min-image-coverage", str(user_args.min_image_coverage),
            "--min-visible-points", "500",
            "--sample-per-stratum", "1",
            "--seed", "0",
            "--save-masks",
        ]
        if user_args.replace_roi:
            argv.append("--replace-roi")
        if user_args.surface_depth is not None:
            argv.extend(["--surface-depth", str(user_args.surface_depth)])
        if user_args.surface_voxel is not None:
            argv.extend(["--surface-voxel", str(user_args.surface_voxel)])

        try:
            roi_args = parser.parse_args(argv)
            summary = run(roi_args, occ=occ)
            elapsed = time.time() - t0
            avg_per_roi = (time.time() - t_start_all) / idx
            eta = avg_per_roi * (n_total - idx)
            strata = summary.get("strata", {})
            print(
                f"<<< [{idx}/{n_total}] Completed ROI ID={poly_id} in {elapsed:.1f}s "
                f"(visible: {summary.get('n_cameras_seeing_roi', 0)}, "
                f"eligible: {strata.get('n_eligible', 0)}, "
                f"sampled: {strata.get('n_sampled', 0)}) | ETA: {eta / 60:.1f} min\n"
            )
        except Exception as exc:
            elapsed = time.time() - t0
            print(f"!!! [{idx}/{n_total}] ERROR on ROI ID={poly_id} after {elapsed:.1f}s: {exc}\n")
            failed.append((poly_id, str(exc)))
            if not user_args.continue_on_error:
                raise

    total_time = time.time() - t_start_all
    print("=" * 64)
    print(f" Finished! {n_total - len(failed)}/{n_total} ROIs completed in {total_time:.1f}s")
    if failed:
        print(" Failed ROIs:")
        for pid, err in failed:
            print(f"   - ID {pid}: {err}")
    print("=" * 64)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

'''
/home/sam/venv/thesis/bin/python run_scripts/run_roi_views.py 14,15,17,21,24,27,34,35 --surface-depth 0.10 --min-image-coverage 0.02 --replace-roi
'''