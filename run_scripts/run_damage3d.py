#!/usr/bin/env python3
"""Lancia la fusione 2D -> 3D (python -m damage3d) per la run T13."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

'''
REPO = Path("F:\\Thesis\\MS-Thesis")
PROJECT_ROOT = Path("F:\\bridge_26112026")
'''
REPO = Path("/media/sam/SSSD/Thesis/MS-Thesis")
PROJECT_ROOT = Path("/media/sam/SSSD/bridge_26112026/")

RUN_DIR = REPO / "outputs/runs/p1ml_t13_upernet_convnext_base_512_ade20k_reg"
MAPS_DIR = PROJECT_ROOT / "damage3d_maps/p1ml_t13_upernet_convnext_base_512_ade20k_reg"
CAL_PATH = RUN_DIR / "eval_curves/probability_calibration.json"
DEFAULT_OUT = PROJECT_ROOT / "damage3d_runs/t13"


def main() -> int:
    ap = argparse.ArgumentParser(description="Esegue damage3d con i parametri congelati T13.")
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--export-scope", default="observed")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cameras-xml", type=Path, default=PROJECT_ROOT / "cameras_local.xml")
    ap.add_argument("--camera-batch-size", type=int, default=32)
    ap.add_argument("--max-points", type=int, default=None)
    ap.add_argument("--sample-mode", choices=("random", "stride"), default="stride")
    ap.add_argument("--camera-list", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Verifica i percorsi e i parametri senza esportare")
    ap.add_argument("--resume", action="store_true", help="Riprende una run interrotta in --output-dir")
    args, extra_args = ap.parse_known_args()

    env = os.environ.copy()
    py_paths = [str(REPO / "patch"), str(REPO)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = [
        sys.executable, "-m", "damage3d",
        "--project-root", str(PROJECT_ROOT),
        "--probability-source", "files",
        "--probabilities-dir", str(MAPS_DIR),
        "--calibration", str(CAL_PATH),
        "--min-views", str(args.min_views),
        "--export-scope", args.export_scope,
        "--output-dir", str(args.output_dir),
        "--mesh", str(PROJECT_ROOT / "mesh" / "model_medium_quality.ply"),
        "--point-frame", "transformed",
        "--camera-batch-size", str(args.camera_batch_size),
    ]
    if args.max_points is not None:
        cmd.extend(["--max-points", str(args.max_points), "--sample-mode", args.sample_mode])
    if args.camera_list is not None:
        cmd.extend(["--camera-list", str(args.camera_list)])
    if args.cameras_xml.is_file():
        cmd.extend(["--cameras-xml", str(args.cameras_xml)])
    if args.resume:
        cmd.append("--resume")
    if args.dry_run:
        cmd.append("--dry-run")
    if extra_args:
        cmd.extend(extra_args)

    print("Esecuzione:\n ", " ".join(cmd))
    return subprocess.run(cmd, cwd=REPO, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())