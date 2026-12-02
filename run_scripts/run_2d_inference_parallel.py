#!/usr/bin/env python3
"""Parallel multi-GPU launcher for scripts/23_infer_probability_maps.py.

Features:
- Resumes automatically by checking existing <stem>.npz files (and overlays if requested)
  so already-processed photos are excluded upfront without linear scanning inside workers.
- Writes .npz and overlay files directly to output-dir (atomic per-image writes),
  so zero work is lost if interrupted mid-run.
- Prints a live progress line every time ANY active GPU finishes an image.
- Rebuilds a complete, valid maps_manifest.json from all .npz files on disk upon completion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path("/media/sam/SSSD/Thesis/MS-Thesis")
PROJECT_ROOT = Path("/media/sam/SSSD/bridge_26112026")
DEFAULT_PYTHON = "/home/sam/venv/thesis/bin/python"

for p in (REPO / "patch", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from damage3d.classes import MODEL_CLASSES
from damage3d.metashape_xml import parse_cameras_xml, read_camera_list, select_cameras, selectable_cameras
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.utils import load_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
IMAGE_DONE_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+(\S+):\s+(.+)$")


def detect_available_gpus() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
        )
        gpus = [line.strip() for line in out.splitlines() if line.strip()]
        if gpus:
            return gpus
    except Exception:
        pass
    try:
        import torch
        return [str(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return ["0"]


def resolve_gpu_ids(gpus_arg: str) -> list[str]:
    available = detect_available_gpus()
    arg = gpus_arg.strip().lower()
    if arg == "all":
        if not available:
            raise RuntimeError("No CUDA GPUs detected.")
        return available
    if "," in arg:
        chosen = [g.strip() for g in arg.split(",") if g.strip()]
        for g in chosen:
            if available and g not in available:
                raise ValueError(f"Requested GPU '{g}' not in available GPUs {available}.")
        return chosen
    if arg.isdigit():
        count = int(arg)
        if count < 1:
            raise ValueError("--gpus count must be >= 1.")
        if count > len(available):
            raise ValueError(f"Requested {count} GPUs, but only {len(available)} available: {available}.")
        return available[:count]
    raise ValueError(f"Invalid --gpus specification '{gpus_arg}'. Use an integer (1, 2), IDs (0,1), or 'all'.")


def is_photo_complete(stem: str, out_dir: Path, check_overlay: bool) -> bool:
    npz_path = out_dir / f"{stem}.npz"
    if not (npz_path.is_file() and npz_path.stat().st_size > 0):
        return False
    if check_overlay:
        ov_path = out_dir / "overlays" / f"{stem}_overlay.jpg"
        return ov_path.is_file() and ov_path.stat().st_size > 0
    return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def rebuild_manifest_from_disk(
    out_dir: Path,
    selected: list,
    project,
    images_dir: Path,
    run_dir: Path,
    checkpoint_name: str,
    downsample: int,
    dtype: str,
) -> None:
    """Rebuild a clean, complete maps_manifest.json from all .npz files currently on disk."""
    manifest_path = out_dir / "maps_manifest.json"
    existing_maps: dict = {}
    settings = None

    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            settings = prev.get("settings")
            existing_maps = prev.get("maps", {})
        except Exception:
            pass

    if settings is None:
        cfg = load_config(run_dir / "config.yaml")
        patch = cfg.data.p1ml_patch
        ckpt_path = run_dir / checkpoint_name
        settings = {
            "run_dir": str(run_dir),
            "checkpoint": checkpoint_name,
            "checkpoint_sha256": sha256_file(ckpt_path) if ckpt_path.is_file() else "",
            "model": {k: cfg.model.get(k) for k in ("arch", "encoder", "classes", "decoder_attention_type")},
            "patch_size": int(patch.patch_size),
            "stride": int(patch.eval_stride),
            "blend_mode": str(patch.blend_mode),
            "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            "downsample": downsample,
            "dtype": dtype,
            "classes": list(MODEL_CLASSES),
            "exif_orientation": "ignored (raw sensor frame)",
            "tta": dict(patch.get("tta") or {}) or None,
        }

    img_index = {}
    if images_dir.is_dir():
        for entry in images_dir.iterdir():
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
                img_index.setdefault(entry.stem, entry.name)

    rebuilt_maps: dict = {}
    for position, cam in selected:
        npz_path = out_dir / f"{cam.stem}.npz"
        if not (npz_path.is_file() and npz_path.stat().st_size > 0):
            continue
        if cam.stem in existing_maps:
            rebuilt_maps[cam.stem] = existing_maps[cam.stem]
            continue

        calib = project.calibration_for(cam)
        with np.load(npz_path) as data:
            probs = data["probs"]
            if probs.dtype == np.uint8:
                probs_f = probs.astype(np.float32) / 255.0
            else:
                probs_f = probs.astype(np.float32)
            max_prob = [round(float(m), 4) for m in probs_f.reshape(len(MODEL_CLASSES), -1).max(1)]
            map_h, map_w = int(probs.shape[1]), int(probs.shape[2])

        rebuilt_maps[cam.stem] = {
            "position": position,
            "label": cam.label,
            "image": img_index.get(cam.stem, cam.label),
            "image_size": [calib.width, calib.height],
            "map_size": [map_w, map_h],
            "max_prob": max_prob,
            "seconds": 0.0,
        }

    payload = {
        "settings": settings,
        "maps": rebuilt_maps,
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, manifest_path)


def _stream_worker_output(
    gpu_id: str,
    proc: subprocess.Popen,
    log_path: Path,
    event_queue: queue.Queue,
) -> None:
    """Read stdout lines from a worker, tee to log file, and push per-image completions to event_queue."""
    with log_path.open("w", encoding="utf-8") as lf:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            lf.write(raw_line)
            lf.flush()
            line = raw_line.strip()
            m = IMAGE_DONE_RE.match(line)
            if m:
                stem, status = m.group(3), m.group(4)
                event_queue.put(("image", gpu_id, stem, status))
    proc.wait()
    event_queue.put(("exit", gpu_id, proc.returncode, ""))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run scripts/23_infer_probability_maps.py in parallel across GPUs.")
    parser.add_argument(
        "--gpus",
        default="all",
        help="GPUs to use: 'all' (default), number of GPUs (e.g. 1, 2), or explicit IDs (e.g. 0,1).",
    )
    parser.add_argument("--python", default=DEFAULT_PYTHON, help="Python interpreter path.")
    parser.add_argument(
        "--run-dir",
        default=str(REPO / "outputs/runs/p1ml_t13_upernet_convnext_base_512_ade20k_reg"),
    )
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--cameras-xml", default=str(PROJECT_ROOT / "cameras.xml"))
    parser.add_argument("--images-dir", default=str(PROJECT_ROOT / "150_Lincoln_St_26112026_mixed"))
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "damage3d_maps/p1ml_t13_upernet_convnext_base_512_ade20k_reg"),
    )
    parser.add_argument("--camera-list", help="Optional base camera list to restrict inference.")
    parser.add_argument("--start-image", type=int)
    parser.add_argument("--end-image", type=int)
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--dtype", choices=("float16", "uint8"), default="float16")
    parser.add_argument("--calibration", default="auto")
    parser.add_argument("--save-overlays", action="store_true", default=True)
    parser.add_argument("--no-overlays", dest="save_overlays", action="store_false")
    parser.add_argument("--overwrite", action="store_true", help="Recompute even if .npz already exists.")
    args = parser.parse_args()

    gpu_ids = resolve_gpu_ids(args.gpus)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlays:
        (out_dir / "overlays").mkdir(exist_ok=True)

    # Clean up any leftover .tmp files from a previous interrupted run
    for stale_tmp in out_dir.glob("*.tmp*"):
        stale_tmp.unlink(missing_ok=True)
    if args.save_overlays:
        for stale_ov in (out_dir / "overlays").glob("*.tmp*"):
            stale_ov.unlink(missing_ok=True)

    # 1. Load camera ordering exactly as script 23 / damage3d does
    project = parse_cameras_xml(Path(args.cameras_xml))
    selected = select_cameras(
        selectable_cameras(project),
        project.cameras,
        camera_list=read_camera_list(Path(args.camera_list)) if args.camera_list else None,
        start_image=args.start_image,
        end_image=args.end_image,
    )
    all_stems = [cam.stem for _, cam in selected]

    # 2. Fast resume check directly on disk
    if args.overwrite:
        remaining_stems = all_stems
    else:
        remaining_stems = [s for s in all_stems if not is_photo_complete(s, out_dir, args.save_overlays)]

    already_done = len(all_stems) - len(remaining_stems)
    total_target = len(all_stems)
    print("=" * 78)
    print(f" Parallel Inference Step 23 | GPUs selected: {gpu_ids}")
    print(f" Total cameras in scope : {total_target}")
    print(f" Already completed      : {already_done} (skipped upfront)")
    print(f" Remaining to process   : {len(remaining_stems)}")
    print("=" * 78)

    if not remaining_stems:
        rebuild_manifest_from_disk(
            out_dir, selected, project, Path(args.images_dir),
            Path(args.run_dir), args.checkpoint, args.downsample, args.dtype,
        )
        print("Nothing left to process. Manifest verified and up to date!")
        return 0

    active_gpus = gpu_ids[: len(remaining_stems)]
    n_workers = len(active_gpus)
    chunk_size = math.ceil(len(remaining_stems) / n_workers)
    chunks = [remaining_stems[i * chunk_size : (i + 1) * chunk_size] for i in range(n_workers)]

    tmp_root = Path(tempfile.mkdtemp(prefix="_tmp_step23_lists_", dir=str(out_dir.parent)))
    procs: list[tuple[str, subprocess.Popen]] = []
    threads: list[threading.Thread] = []
    event_queue: queue.Queue = queue.Queue()

    base_env = os.environ.copy()
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{REPO / 'patch'}:{REPO}:{existing_pp}".rstrip(":")
    base_env["PYTHONUNBUFFERED"] = "1"

    t_start = time.time()
    try:
        for idx, (gpu_id, subset) in enumerate(zip(active_gpus, chunks)):
            cam_list_file = tmp_root / f"camera_list_gpu_{gpu_id}.txt"
            cam_list_file.write_text("\n".join(subset) + "\n", encoding="utf-8")

            cmd = [
                args.python,
                "-u",
                str(REPO / "scripts/23_infer_probability_maps.py"),
                "--run-dir", args.run_dir,
                "--checkpoint", args.checkpoint,
                "--project-root", args.project_root,
                "--cameras-xml", args.cameras_xml,
                "--images-dir", args.images_dir,
                "--output-dir", str(out_dir),
                "--camera-list", str(cam_list_file),
                "--downsample", str(args.downsample),
                "--dtype", args.dtype,
            ]
            if args.calibration:
                cmd.extend(["--calibration", args.calibration])
            if args.save_overlays:
                cmd.append("--save-overlays")
            if args.overwrite:
                cmd.append("--overwrite")

            env = base_env.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

            log_file = out_dir / f"infer_gpu_{gpu_id}.log"
            print(f"[Worker {idx + 1}/{n_workers}] GPU {gpu_id}: assigned {len(subset)} photos -> log: {log_file.name}")
            p = subprocess.Popen(
                cmd,
                cwd=str(REPO),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            procs.append((gpu_id, p))
            t = threading.Thread(target=_stream_worker_output, args=(gpu_id, p, log_file, event_queue), daemon=True)
            t.start()
            threads.append(t)

        print("-" * 78)
        newly_done = 0
        finished_workers = 0
        failed_gpus: list[str] = []

        while finished_workers < n_workers:
            kind, gpu_id, field1, field2 = event_queue.get()
            if kind == "image":
                newly_done += 1
                current_total = already_done + newly_done
                elapsed = time.time() - t_start
                rate = newly_done / elapsed if elapsed > 0 else 0.0
                eta_min = ((len(remaining_stems) - newly_done) / rate / 60.0) if rate > 0 else 0.0
                print(
                    f"[{time.strftime('%H:%M:%S')}] [GPU {gpu_id}] "
                    f"{current_total}/{total_target} (+{newly_done}/{len(remaining_stems)}) | "
                    f"{field1}: {field2} | {rate:.2f} img/s | ETA: {eta_min:.1f} min",
                    flush=True,
                )
            elif kind == "exit":
                finished_workers += 1
                if field1 != 0:
                    failed_gpus.append(gpu_id)
                    print(f"[{time.strftime('%H:%M:%S')}] [GPU {gpu_id}] ERROR: worker exited with code {field1}", flush=True)

        for t in threads:
            t.join()

        # Rebuild a clean, unified maps_manifest.json from all .npz files on disk (including prior runs)
        rebuild_manifest_from_disk(
            out_dir, selected, project, Path(args.images_dir),
            Path(args.run_dir), args.checkpoint, args.downsample, args.dtype,
        )

        if failed_gpus:
            print(f"\nERROR: Workers on GPUs {failed_gpus} exited with errors. Check infer_gpu_<id>.log in {out_dir}.")
            return 1

        total_elapsed = time.time() - t_start
        print("=" * 78)
        print(f" Completed all {len(remaining_stems)} remaining photos in {total_elapsed / 60:.1f} min!")
        print(f" Output directory: {out_dir}")
        print("=" * 78)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())