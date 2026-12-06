"""Orchestration: selection -> projection -> visibility -> sampling -> fusion -> export."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .camera_model import CameraProjector
from .classes import DAMAGE_CLASSES, NUM_CLASSES
from .detectability import load_fusion
from .export import export_run, ply_dtype
from .frames import resolve_frame
from .fusion import CAMERA_STAT_FIELDS, ChunkAccumulator, parse_thresholds
from .observations import ObservationLog, cos_incidence, make_records
from .metashape_xml import parse_cameras_xml, read_camera_list, select_cameras, selectable_cameras
from .ply_io import PlyPointSource, PointSelection, make_selection
from .providers import CalibratedProvider, EnsembleProvider, FileProvider, SyntheticProvider
from .run_state import RunDirectory, file_identity, normalise, short_hash, write_json_atomic
from .sampling import sample_probabilities

log = logging.getLogger("damage3d")


class SimulatedInterruption(RuntimeError):
    """Raised by the test hook to emulate a crash between two chunk commits."""


@dataclass
class RunConfig:
    project_root: Path
    images_dir: Path | None
    cameras_xml: Path
    point_cloud: Path
    mesh: Path | None
    marker_reference: Path | None
    output_dir: Path | None
    runs_dir: Path
    probability_source: str = "synthetic"
    probabilities_dir: Path | None = None
    calibration: Path | None = None          # scripts/27 JSON (files source): Platt + calibrated thresholds
    ensemble: Path | None = None             # scripts/28 JSON (ensemble source): members, weights, thresholds
    member_maps: dict | None = None          # {member name: maps dir} overrides for the ensemble source
    synthetic_pattern: str = "regions"
    synthetic_downsample: int = 8
    synthetic_mask_pattern: str = "{stem}_mask_test.png"
    synthetic_mask_classes: tuple[str, ...] = ("crack",)
    camera: list[str] | None = None
    camera_list: Path | None = None
    start_image: int | None = None
    end_image: int | None = None
    limit_images: int | None = None
    max_points: int | None = None
    sample_mode: str = "random"
    seed: int = 0
    point_chunk_size: int = 2_000_000
    camera_batch_size: int = 4
    point_frame: str = "auto"
    occlusion: str = "mesh"
    occlusion_tolerance: float | None = None
    occlusion_rel_tolerance: float = 0.0
    occlusion_surface_depth: float | None = None   # extra tolerance min(point-to-mesh distance, D)
    tolerance_sample_size: int = 20_000
    interpolation: str = "bilinear"
    border_margin_px: float = 0.0
    min_depth: float = 0.0
    vote_threshold: float = 0.5
    thresholds: str | None = None
    min_views: int = 1
    fusion: str = "mean"                     # mean | llr | censored_llr (damage3d/detectability.py)
    fusion_params: Path | None = None        # JSON: class rho (+ g50, beta for censored_llr; alpha)
    observation_log: bool = False            # write <run>/observations (damage3d/observations.py)
    observation_subset: Path | None = None   # .npy of source indices to log (default: all points)
    roi_only: bool = False                   # process ONLY the observation-subset points (T7 ROI log)
    inference_scale: float = 1.0            # additional resize not already captured by W/W_m
    export_scope: str = "all"
    normals: str = "auto"  # auto | source | none
    csv_max_points: int = 200_000
    dry_run: bool = False
    resume: bool = False
    test_interrupt_after_writes: int | None = None
    flush_every: int = 8                     # commit accumulators to disk every K camera batches
    flush_seconds: float = 1200.0            # ... or when this much time passed since the last commit
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
def _build_provider(cfg: RunConfig):
    if cfg.probability_source == "synthetic":
        return SyntheticProvider(pattern=cfg.synthetic_pattern, downsample=cfg.synthetic_downsample,
                                 mask_dir=cfg.project_root, mask_pattern=cfg.synthetic_mask_pattern,
                                 mask_classes=tuple(cfg.synthetic_mask_classes))
    if cfg.probability_source == "files":
        if cfg.probabilities_dir is None:
            raise RuntimeError("--probability-source files requires --probabilities-dir.")
        if not cfg.probabilities_dir.is_dir():
            raise FileNotFoundError(f"Probabilities directory not found: {cfg.probabilities_dir}")
        if cfg.ensemble is not None:
            raise RuntimeError("--ensemble requires --probability-source ensemble.")
        base = FileProvider(cfg.probabilities_dir)
        return CalibratedProvider(base, cfg.calibration) if cfg.calibration is not None else base
    if cfg.probability_source == "ensemble":
        if cfg.ensemble is None:
            raise RuntimeError("--probability-source ensemble requires --ensemble <scripts/28 ensemble.json>.")
        if cfg.calibration is not None:
            raise RuntimeError("--calibration is for one model; the ensemble JSON already holds each member's Platt map.")
        return EnsembleProvider(cfg.ensemble, cfg.project_root, cfg.member_maps)
    raise ValueError(f"Unknown probability source '{cfg.probability_source}'.")


def _resolve_thresholds(cfg: RunConfig) -> tuple[np.ndarray, str]:
    """Explicit --thresholds win; otherwise the frozen thresholds of the calibration/ensemble JSON; else 0.5."""
    if cfg.thresholds is not None:
        return parse_thresholds(cfg.thresholds), "--thresholds"
    if cfg.fusion != "mean":
        return parse_thresholds(None), "posterior 0.5 (not detector-calibrated thresholds)"
    json_path = cfg.ensemble if cfg.probability_source == "ensemble" else cfg.calibration
    if json_path is not None:
        from src.eval.probability_calibration import thresholds_from_json
        return thresholds_from_json(json_path, DAMAGE_CLASSES), str(json_path)
    return parse_thresholds(None), "default 0.5"


def _find_images(images_dir: Path | None, stems: list[str]) -> dict[str, Path | None]:
    if images_dir is None or not images_dir.is_dir():
        return {s: None for s in stems}
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    index: dict[str, Path] = {}
    for entry in images_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in exts:
            index.setdefault(entry.stem, entry)
    return {s: index.get(s) for s in stems}


def _check_images(cfg: RunConfig, selected, project) -> list[dict]:
    """Size/EXIF check of the photos (not needed by synthetic/file providers)."""
    from PIL import Image
    rows = []
    found = _find_images(cfg.images_dir, [c.stem for _, c in selected])
    for _, cam in selected:
        calib = project.calibration_for(cam)
        path = found[cam.stem]
        row = {"stem": cam.stem, "image": str(path) if path else None}
        if path is not None:
            with Image.open(path) as im:
                row["size"] = im.size
                orientation = im.getexif().get(274, 1)
            row["exif_orientation"] = orientation
            if im.size != (calib.width, calib.height):
                raise RuntimeError(f"{path.name}: size {im.size} != calibration {(calib.width, calib.height)}.")
            if orientation not in (None, 1):
                cfg.warnings.append(f"{path.name}: EXIF orientation {orientation}; maps must use the raw pixel frame.")
        rows.append(row)
    missing = [r["stem"] for r in rows if r["image"] is None]
    if missing:
        cfg.warnings.append(f"{len(missing)} selected photos not found in {cfg.images_dir} "
                            f"(not needed by this provider): {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    return rows


def _chunk_ranges(n: int, size: int) -> np.ndarray:
    starts = np.arange(0, n, size, dtype=np.int64)
    return np.column_stack((starts, np.minimum(starts + size, n)))


def _compute_chunk_bounds(ply, selection, ranges, frame) -> tuple[np.ndarray, np.ndarray]:
    centers = np.zeros((len(ranges), 3))
    radii = np.zeros(len(ranges))
    t0 = time.time()
    for j, (s, e) in enumerate(ranges):
        xyz = ply.xyz(selection.source_index(int(s), int(e)))
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        centers[j] = frame.to_chunk(((lo + hi) / 2)[None, :])[0]
        radii[j] = frame.radius_to_chunk(float(np.linalg.norm(hi - lo) / 2)) * (1 + 1e-6) + 1e-9
        if (j + 1) % 50 == 0:
            log.info("Bounds pass: %d/%d chunks (%.0f s)", j + 1, len(ranges), time.time() - t0)
    return centers, radii


def _roi_selection(cfg, ply) -> PointSelection:
    """--roi-only: the point selection IS the observation subset (sorted, unique)."""
    if not cfg.observation_log or cfg.observation_subset is None:
        raise RuntimeError("--roi-only requires --observation-log and --observation-subset.")
    if cfg.max_points is not None:
        raise RuntimeError("--roi-only and --max-points are mutually exclusive.")
    idx = np.unique(np.load(cfg.observation_subset).astype(np.int64))
    if idx.size == 0 or idx[0] < 0 or idx[-1] >= ply.n_points:
        raise RuntimeError(f"{cfg.observation_subset}: source indices outside [0, {ply.n_points}).")
    return PointSelection(ply.n_points, idx, "observation_subset", None)


def _estimate_tolerance(cfg, occ, ply, selection) -> dict:
    n = min(cfg.tolerance_sample_size, selection.size)
    positions = (np.arange(n, dtype=np.int64) * selection.size) // n
    if selection.indices is None:
        src = positions
    else:
        src = selection.indices[positions]
    stats = occ.surface_deviation_stats(ply.xyz(src))
    floor = 1e-4 * occ.diagonal
    stats["floor_1e-4_mesh_diagonal"] = floor
    stats["auto_tolerance"] = max(stats.get("p95", 0.0), floor)
    return stats


# --------------------------------------------------------------------------- #
def plan(cfg: RunConfig) -> dict:
    """Everything that can be checked without the mesh and without writing."""
    for name, path in (("cameras XML", cfg.cameras_xml), ("point cloud", cfg.point_cloud)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input - {name}: {path}")
    if cfg.occlusion == "mesh" and (cfg.mesh is None or not cfg.mesh.is_file()):
        raise FileNotFoundError(f"Missing input - mesh for occlusion: {cfg.mesh} (or pass --occlusion none).")

    project = parse_cameras_xml(cfg.cameras_xml)
    cfg.warnings.extend(project.warnings)
    ordered = selectable_cameras(project)
    listed = read_camera_list(cfg.camera_list) if cfg.camera_list else None
    selected = select_cameras(ordered, project.cameras, camera=cfg.camera, camera_list=listed,
                              start_image=cfg.start_image, end_image=cfg.end_image,
                              limit_images=cfg.limit_images)
    for _, cam in selected:
        calib = project.calibration_for(cam)
        if calib.unsupported_nonzero:
            raise RuntimeError(f"Camera {cam.label}: non-zero {list(calib.unsupported_nonzero)} not supported.")

    ply = PlyPointSource(cfg.point_cloud)
    if cfg.roi_only:
        selection = _roi_selection(cfg, ply)
    else:
        selection = make_selection(ply.n_points, cfg.max_points, cfg.sample_mode, cfg.seed)
        if cfg.observation_log and cfg.observation_subset is not None and selection.indices is not None:
            # A logged ROI point that the sample skips would never be observed: process sample UNION subset.
            roi_idx = np.unique(np.load(cfg.observation_subset).astype(np.int64))
            if roi_idx.size and (roi_idx[0] < 0 or roi_idx[-1] >= ply.n_points):
                raise RuntimeError(f"{cfg.observation_subset}: source indices outside [0, {ply.n_points}).")
            merged = np.union1d(selection.indices, roi_idx)
            log.info("Point selection: %d sampled + %d ROI points -> %d (union)",
                     selection.size, roi_idx.size, merged.size)
            selection = PointSelection(ply.n_points, merged, selection.mode + "+roi", selection.seed)
    provider = _build_provider(cfg)
    missing_maps = provider.check_available([c.stem for _, c in selected])
    if missing_maps:
        raise FileNotFoundError(
            f"Missing probability maps for {len(missing_maps)} cameras, e.g. {missing_maps[:5]} "
            f"(expected {getattr(provider, 'dir', cfg.project_root)})."
        )
    images = _check_images(cfg, selected, project)
    ranges = _chunk_ranges(selection.size, cfg.point_chunk_size)
    n_sel = selection.size
    acc_bytes = n_sel * (NUM_CLASSES * (4 + 2 + 2) + 2)
    ply_bytes = n_sel * ply_dtype("<u4", cfg.normals != "none" and ply.has_normals).itemsize
    chunk_ram = cfg.point_chunk_size * (24 * 3 + 8 * 6 + NUM_CLASSES * 8 * 2 + 64)
    return {
        "project": project, "ordered": ordered, "selected": selected, "ply": ply,
        "selection": selection, "provider": provider, "ranges": ranges, "images": images,
        "estimates": {
            "accumulator_disk_GB": acc_bytes / 1e9,
            "output_ply_GB_if_scope_all": ply_bytes / 1e9,
            "peak_RAM_per_chunk_GB_approx": chunk_ram / 1e9,
            "n_chunks": int(len(ranges)),
            "n_camera_batches": int(math.ceil(len(selected) / cfg.camera_batch_size)),
        },
    }


def _print_plan(cfg: RunConfig, p: dict) -> None:
    project, ply, selection, selected = p["project"], p["ply"], p["selection"], p["selected"]
    ct = project.chunk_transform
    log.info("DRY RUN - nothing is written.")
    log.info("Project root: %s", cfg.project_root)
    log.info("Cameras XML: %s (%d cameras, %d aligned+enabled, %d calibrated sensors)",
             cfg.cameras_xml, len(project.cameras), len(p["ordered"]), len(project.calibrations))
    log.info("Chunk transform: %s, identity=%s, scale=%.9g", ct.source, ct.is_identity, ct.scale)
    if project.reference_crs:
        log.info("Chunk reference CRS: %s", project.reference_crs[:120])
    log.info("Point cloud: %s (%d points, %s, record %d B, trailing bytes %d)", cfg.point_cloud,
             ply.n_points, [n for n, _ in ply.header.properties], ply.header.dtype.itemsize, ply.trailing_bytes)
    log.info("Point selection: %s", selection.describe())
    log.info("Mesh: %s (occlusion=%s)", cfg.mesh, cfg.occlusion)
    log.info("Selected cameras: %d -> first %s, last %s", len(selected), selected[0][1].label, selected[-1][1].label)
    log.info("Provider: %s", p["provider"].describe() if cfg.probability_source == "synthetic"
             else {k: v for k, v in p["provider"].describe().items() if k in ("type", "name", "run_name")})
    thr, thr_source = _resolve_thresholds(cfg)
    log.info("Thresholds (%s): %s", thr_source, ", ".join(f"{c}={t:.3f}" for c, t in zip(DAMAGE_CLASSES, thr)))
    log.info("Estimates: %s", p["estimates"])
    if not ct.is_identity and cfg.point_frame == "auto":
        log.info("Frame: will be decided with the marker-to-mesh test (%s).", cfg.marker_reference)
    for w in cfg.warnings:
        log.warning(w)


# --------------------------------------------------------------------------- #
def run(cfg: RunConfig) -> dict:
    p = plan(cfg)
    if cfg.dry_run:
        _print_plan(cfg, p)
        p["ply"].close()
        return {"dry_run": True, "n_selected_cameras": len(p["selected"]),
                "n_selected_points": p["selection"].size, "estimates": p["estimates"]}

    project, selected, ply, selection, provider, ranges = (
        p["project"], p["selected"], p["ply"], p["selection"], p["provider"], p["ranges"])
    if hasattr(provider, "register"):
        provider.register([c.stem for _, c in selected])

    occ = None
    if cfg.occlusion == "mesh":
        from .mesh_visibility import MeshOcclusion
        t0 = time.time()
        occ = MeshOcclusion(cfg.mesh)
        log.info("Mesh loaded: %d vertices, %d triangles (%.1f s)", occ.n_vertices, occ.n_triangles, time.time() - t0)
    elif cfg.occlusion == "none":
        cfg.warnings.append("Occlusion test DISABLED: hidden points can receive probabilities.")
    else:
        raise ValueError(f"Unknown occlusion mode '{cfg.occlusion}'.")

    frame, frame_record = resolve_frame(cfg.point_frame, project.chunk_transform, cfg.marker_reference,
                                        occ.distance if occ else None)
    log.info("Source frame: %s (%s)", frame_record["resolved"], frame_record["method"])

    tolerance_record = {"mode": cfg.occlusion}
    abs_tol = 0.0
    if occ is not None:
        if cfg.occlusion_tolerance is None:
            # Full cloud even with --roi-only: same occlusion tolerance as a full run.
            tol_sel = make_selection(ply.n_points, None) if cfg.roi_only else selection
            tolerance_record.update(_estimate_tolerance(cfg, occ, ply, tol_sel))
            abs_tol = float(tolerance_record["auto_tolerance"])
            tolerance_record["source"] = "auto: max(P95 point-to-mesh distance, 1e-4 * mesh diagonal)"
        else:
            abs_tol = float(cfg.occlusion_tolerance)
            tolerance_record["source"] = "CLI"
        tolerance_record.update({"abs_tolerance": abs_tol, "rel_tolerance": cfg.occlusion_rel_tolerance,
                                 "units": "source-frame units (PLY/OBJ)"})
        log.info("Occlusion tolerance: %.6g source units (%s)", abs_tol, tolerance_record["source"])
    if cfg.occlusion_surface_depth is not None:
        if occ is None or cfg.occlusion_surface_depth <= 0:
            raise ValueError("--occlusion-surface-depth needs --occlusion mesh and a positive depth.")
        log.info("Occlusion surface depth: +min(point-to-mesh distance, %.6g) source units",
                 cfg.occlusion_surface_depth)

    model = load_fusion(cfg.fusion, cfg.fusion_params)
    if model is not None:
        if cfg.probability_source != "synthetic":
            if cfg.probability_source != "files" or cfg.calibration is None:
                raise ValueError("Likelihood fusion requires a single Platt-calibrated model; "
                                 "an ensemble of calibrated scores is not necessarily calibrated.")
            from .fusion_params import calibration_priors
            expected = np.array([calibration_priors(cfg.calibration)[c] for c in DAMAGE_CLASSES])
            if not np.allclose(model.rho, expected, rtol=1e-8, atol=1e-10):
                raise ValueError("rho differs from the provider's calibration prevalence.")
        if cfg.thresholds is None:
            cfg.warnings.append("Likelihood posterior uses decision threshold 0.5; detector thresholds "
                                "are not transferred to a different score. Freeze 3D thresholds on C.")
        if model.needs_normals and not ply.has_normals:
            raise RuntimeError(f"--fusion censored_llr with gsd 'effective' needs nx/ny/nz in {ply.path.name} "
                               "(or set \"gsd\": \"frontal\" in the fusion params).")
        for name in model.uncensored_classes():
            cfg.warnings.append(f"Fusion params: no g50/beta for '{name}': pi = 1 (plain llr) for this class.")
        log.info("Fusion: %s (alpha %s, gsd %s)", model.mode, np.round(model.alpha, 3).tolist(), model.gsd)
    obs_log = None
    if cfg.observation_log:
        subset = None
        if cfg.observation_subset is not None:
            subset = np.load(cfg.observation_subset)
            if (subset.ndim != 1 or subset.dtype.kind not in "ui" or subset.size == 0 or
                    subset.min() < 0 or subset.max() >= ply.n_points):
                raise RuntimeError(f"{cfg.observation_subset}: expected a 1-D array of source indices "
                                   f"in [0, {ply.n_points}).")
        if ply.n_points > np.iinfo(np.uint32).max:
            raise RuntimeError("Observation log stores uint32 source indices: the cloud is too large.")
        if not ply.has_normals:
            cfg.warnings.append("Observation log: the PLY has no normals, cos_theta is NaN.")
    elif cfg.observation_subset is not None:
        raise RuntimeError("--observation-subset requires --observation-log.")
    if not np.isfinite(cfg.inference_scale) or cfg.inference_scale < 1:
        raise ValueError("inference_scale must be finite and >= 1.")

    camera_rows = [{"position": pos, "label": cam.label, "camera_id": cam.camera_id, "sensor_id": cam.sensor_id}
                   for pos, cam in selected]
    inputs = {"cameras_xml": file_identity(cfg.cameras_xml, full_hash=True),
              "point_cloud": {**file_identity(cfg.point_cloud), "header": list(ply.header.lines)}}
    if occ is not None:
        inputs["mesh"] = file_identity(cfg.mesh)
    if frame_record.get("method") == "marker-to-mesh distance test":
        inputs["marker_reference"] = file_identity(cfg.marker_reference, full_hash=True)
    fingerprint = {
        "inputs": inputs,
        "cameras": {"selected": camera_rows},
        "points": selection.describe(),
        "accumulation": {"frame": frame_record, "source_to_chunk": frame.source_to_chunk,
                         "occlusion": tolerance_record, "interpolation": cfg.interpolation,
                         "border_margin_px": cfg.border_margin_px, "min_depth": cfg.min_depth,
                         "vote_threshold": cfg.vote_threshold, "classes": list(DAMAGE_CLASSES)},
        "layout": {"point_chunk_size": cfg.point_chunk_size, "camera_batch_size": cfg.camera_batch_size},
        "provider": provider.describe(),
    }
    # Added only when used, so that the fingerprints (and resume) of plain mean runs are unchanged.
    if cfg.occlusion_surface_depth is not None:
        fingerprint["accumulation"]["occlusion_surface_depth"] = {
            "depth": cfg.occlusion_surface_depth,
            "rule": "tol_i = abs + rel * d + min(point-to-mesh distance, depth)"}
    if model is not None:
        fingerprint["accumulation"]["fusion"] = model.describe()
        fingerprint["accumulation"]["inference_scale"] = cfg.inference_scale
    if cfg.observation_log:
        fingerprint["accumulation"]["observation_log"] = {
            "schema": 3, "inference_scale": cfg.inference_scale,
            "subset": file_identity(cfg.observation_subset, full_hash=True) if cfg.observation_subset else "all"}

    run_path = cfg.output_dir
    if run_path is None:
        tag = selected[0][1].stem if len(selected) == 1 else f"{selected[0][1].stem}-{selected[-1][1].stem}_n{len(selected)}"
        tag += f"_pts{selection.size}"
        run_path = cfg.runs_dir / f"{tag}_{short_hash({k: fingerprint[k] for k in ('cameras', 'points', 'accumulation', 'layout', 'provider')})}"
    rd = RunDirectory(run_path)
    for name, path in (("cameras XML", cfg.cameras_xml), ("point cloud", cfg.point_cloud), ("mesh", cfg.mesh)):
        if path is not None and rd.path.resolve() in Path(path).resolve().parents:
            raise RuntimeError(f"The {name} ({path}) is inside the run directory; choose another --output-dir "
                               "so that original exports can never be touched.")
    rd.prepare(fingerprint, {"project_root": str(cfg.project_root), "created": time.strftime("%Y-%m-%dT%H:%M:%S")},
               cfg.resume)
    _attach_file_log(rd.path / "run.log")
    log.info("Run directory: %s", rd.path)
    if selection.indices is not None:
        t_cache = time.time()
        ply.enable_cache(selection.indices, with_normals=True)
        log.info("Point cache: %d points in RAM (%.0f s)", selection.size, time.time() - t_cache)
    if selection.indices is not None and not rd.selection_path.is_file():
        np.save(rd.selection_path, selection.indices)
    _write_selected_cameras(rd.path / "selected_cameras.csv", camera_rows)

    if rd.chunks_path.is_file():
        with np.load(rd.chunks_path) as d:
            centers, radii = d["centers"], d["radii"]
    else:
        centers, radii = _compute_chunk_bounds(ply, selection, ranges, frame)
        tmp = rd.chunks_path.with_name("chunks.npz.tmp")
        with tmp.open("wb") as f:
            np.savez(f, ranges=ranges, centers=centers, radii=radii)
        import os
        os.replace(tmp, rd.chunks_path)

    if cfg.observation_log:
        obs_log = ObservationLog(rd.path, subset)
        _write_observation_meta(obs_log, selected, project, provider, frame)
    _accumulate(cfg, rd, project, selected, ply, selection, provider, ranges, centers, radii, frame, occ, abs_tol,
                model, obs_log)
    if obs_log is not None:
        obs_log.seal()

    thresholds, thresholds_source = _resolve_thresholds(cfg)
    log.info("Thresholds (%s): %s", thresholds_source,
             ", ".join(f"{c}={t:.3f}" for c, t in zip(DAMAGE_CLASSES, thresholds)))
    meta = {"provider_type": provider.describe()["type"], "synthetic": provider.is_synthetic,
            "note": ("SYNTHETIC probabilities - NOT an AI prediction; thresholds are test values."
                     if provider.is_synthetic else "Probabilities read from files."),
            "thresholds_source": thresholds_source,
            "frame": frame_record, "occlusion": tolerance_record, "warnings": cfg.warnings,
            "interpolation": cfg.interpolation, "n_cameras": len(selected), "run_dir": str(rd.path)}
    export_normals = _resolve_normals(cfg.normals, ply)
    summary = export_run(rd, ranges, selection, ply, thresholds, cfg.min_views, cfg.export_scope,
                         cfg.csv_max_points, len(selected), camera_rows, meta, normals=export_normals,
                         fusion_model=model)
    ply.close()
    log.info("States: %s", summary["state_counts"])
    log.info("Labels: %s", summary["label_counts"])
    log.info("Outputs: %s", rd.out_dir)
    for w in cfg.warnings:
        log.warning(w)
    return summary


def _accumulate(cfg, rd, project, selected, ply, selection, provider, ranges, centers, radii, frame, occ, abs_tol,
                model=None, obs_log=None):
    n_cams = len(selected)
    B = cfg.camera_batch_size
    n_batches = int(math.ceil(n_cams / B))
    done = rd.completed_batches()
    if done:
        log.info("Resuming: %d/%d camera batches already committed.", done, n_batches)
    projectors = []
    for _, cam in selected:
        calib = project.calibration_for(cam)
        projectors.append(CameraProjector(cam.camera_to_chunk, calib, cfg.min_depth, cfg.border_margin_px))
    centers_src = [frame.to_source(pr.center_chunk[None, :])[0] for pr in projectors]
    geo = _ViewGeometry(frame.length_to_source(1.0), model, obs_log)
    need_normals = ply.has_normals and ((model is not None and model.needs_normals) or obs_log is not None)

    # Accumulators live in RAM and are committed every cfg.flush_every batches (or cfg.flush_seconds).
    # progress.json advances only AFTER every modified chunk is on disk, so --resume stays exact:
    # chunks with last_batch >= b skip batch b, the others replay it.
    accs: dict[int, ChunkAccumulator] = {}
    dirty: set[int] = set()
    mesh_dist: dict[int, np.ndarray] = {}   # --occlusion-surface-depth: min(point-to-mesh distance, D)

    def extra_tol(j: int, xyz_src: np.ndarray):
        if cfg.occlusion_surface_depth is None:
            return None
        if j not in mesh_dist:
            mesh_dist[j] = np.minimum(occ.distance(xyz_src), cfg.occlusion_surface_depth).astype(np.float32)
        return mesh_dist[j]

    def get_acc(j: int, n: int) -> ChunkAccumulator:
        acc = accs.get(j)
        if acc is None:
            path = rd.acc_path(j)
            acc = (ChunkAccumulator.load(path) if path.is_file()
                   else ChunkAccumulator.zeros(n, n_cams, llr=model is not None))
            accs[j] = acc
        return acc

    def flush(last_batch: int) -> None:
        t = time.time()
        n_saved = len(dirty)
        for j in sorted(dirty):
            accs[j].save_atomic(rd.acc_path(j))
        dirty.clear()
        rd.mark_batch_done(last_batch, n_batches)
        log.info("Flush: %d chunks saved, frontier = batch %d/%d (%.1f s)",
                 n_saved, last_batch + 1, n_batches, time.time() - t)

    writes = 0
    last_done, t_flush = done - 1, time.time()
    try:
        for b in range(done, n_batches):
            t0 = time.time()
            cams = list(range(b * B, min((b + 1) * B, n_cams)))
            maps: dict[int, object] = {}
            touched = 0
            for j, (s, e) in enumerate(ranges):
                touching = [k for k in cams if projectors[k].sphere_may_be_visible(centers[j], radii[j])]
                if not touching:
                    continue
                acc = get_acc(j, int(e - s))
                if acc.last_batch >= b:
                    continue  # committed before the interruption
                src_sel = selection.source_index(int(s), int(e))
                xyz_src = ply.xyz(src_sel)
                xyz_chunk = frame.to_chunk(xyz_src)
                geo.start_chunk(ply.normals(src_sel) if need_normals else None,
                                selection.source_index_array(int(s), int(e)) if obs_log is not None else None)
                m_tol = extra_tol(j, xyz_src)
                for k in touching:
                    _observe(k, selected[k][1], projectors[k], centers_src[k], xyz_src, xyz_chunk, acc, maps,
                             provider, occ, abs_tol, cfg, geo, m_tol)
                if obs_log is not None and geo.records:
                    obs_log.write(j, b, geo.records)  # before the commit: a replayed batch rewrites the same file
                acc.last_batch = b
                dirty.add(j)
                touched += 1
                writes += 1
                if cfg.test_interrupt_after_writes is not None and writes >= cfg.test_interrupt_after_writes:
                    raise SimulatedInterruption(f"Simulated interruption after {writes} chunk commits.")
            last_done = b
            log.info("Batch %d/%d applied: cameras %s..%s, %d chunks updated (%.1f s)", b + 1, n_batches,
                     selected[cams[0]][1].stem, selected[cams[-1]][1].stem, touched, time.time() - t0)
            if ((b + 1 - done) % max(cfg.flush_every, 1) == 0 or b == n_batches - 1
                    or time.time() - t_flush >= cfg.flush_seconds):
                flush(b)
                t_flush = time.time()
    except BaseException:
        if dirty and last_done >= done:   # Ctrl+C / error: keep the fully applied batches
            try:
                flush(last_done)
            except Exception as exc:      # e.g. disk disconnected
                log.error("Emergency flush failed: %s", exc)
        raise


class _ViewGeometry:
    """Per-view GSD / incidence for the llr fusions and the observation log (unused by the plain mean)."""

    def __init__(self, scale_to_source: float, model, obs_log):
        self.scale = scale_to_source
        self.model = model
        self.obs_log = obs_log
        self.normals = None
        self.source_index = None
        self.keep = None
        self.records: list[np.ndarray] = []

    @property
    def active(self) -> bool:
        return self.model is not None or self.obs_log is not None

    def start_chunk(self, normals_src, source_index) -> None:
        self.normals = normals_src
        self.source_index = source_index
        self.keep = self.obs_log.keep_mask(source_index) if self.obs_log is not None else None
        self.records = []

    def observe(self, k, calib, proj, idx, xyz_src, center_src, probs, map_scale: float):
        """Return the per-view evidence (or None) and log the records."""
        depth = proj.depth[idx]
        gsd_frontal = depth * self.scale / calib.f
        cos = cos_incidence(xyz_src[idx], self.normals[idx], center_src) if self.normals is not None else None
        llr = None
        if self.model is not None:
            g = self.model.view_gsd(gsd_frontal, cos, map_scale) if self.model.mode == "censored_llr" else None
            llr = self.model.view_llr(probs, g)
        if self.obs_log is not None:
            sel = slice(None) if self.keep is None else self.keep[idx]
            rec = make_records(self.source_index[idx][sel], k, proj.u[idx][sel], proj.v[idx][sel], depth[sel],
                               gsd_frontal[sel], None if cos is None else cos[sel], map_scale, probs[sel],
                               np.linalg.norm(xyz_src[idx][sel] - center_src, axis=1))
            if len(rec):
                self.records.append(rec)
        return llr


def _observe(k, cam, projector, center_src, xyz_src, xyz_chunk, acc, maps, provider, occ, abs_tol, cfg, geo=None,
             m_tol=None):
    calib = projector.calib
    proj = projector.project(xyz_chunk)
    inside = np.nonzero(proj.in_image)[0]
    stats = acc.camera_stats[k]
    stats[0] += len(xyz_chunk)
    stats[1] += int(proj.in_front.sum())
    stats[2] += len(inside)
    if occ is not None and inside.size:
        vis = occ.visible(xyz_src[inside], center_src, abs_tol, cfg.occlusion_rel_tolerance,
                          None if m_tol is None else m_tol[inside])
        stats[3] += int((~vis).sum())
        inside = inside[vis]
    if inside.size == 0:
        return
    if k not in maps:
        maps[k] = provider.get(cam.stem, calib.width, calib.height)
        maps[k].validate(calib.width, calib.height, cam.stem)
    probs, valid = sample_probabilities(maps[k], proj.u[inside], proj.v[inside], calib.width, calib.height,
                                        cfg.interpolation)
    idx = inside[valid]
    probs = probs[valid]
    llr = None
    if geo is not None and geo.active:
        map_scale = calib.width / maps[k].probs.shape[2] * cfg.inference_scale
        llr = geo.observe(k, calib, proj, idx, xyz_src, center_src, probs, map_scale)
    acc.add_view(idx, probs, cfg.vote_threshold, llr)
    stats[4] += len(idx)
    stats[len(CAMERA_STAT_FIELDS):] += (np.nan_to_num(probs, nan=-1.0) >= cfg.vote_threshold).sum(axis=0)


def _write_observation_meta(obs_log, selected, project, provider, frame) -> None:
    cams = []
    for k, (pos, cam) in enumerate(selected):
        calib = project.calibration_for(cam)
        cams.append({"camera": k, "position": pos, "label": cam.label, "stem": cam.stem, "f_px": calib.f,
                     "width": calib.width, "height": calib.height})
    obs_log.dir.mkdir(parents=True, exist_ok=True)
    calibration_prevalence = None
    if isinstance(provider, CalibratedProvider):
        from .fusion_params import calibration_priors
        calibration_prevalence = calibration_priors(provider.calibration_path)
    write_json_atomic(obs_log.dir / "meta.json", {
        "schema": 3, "cameras": cams, "classes": list(DAMAGE_CLASSES), "provider": provider.describe(),
        "calibration_prevalence": calibration_prevalence,
        "units": {"u_v": "full-image px, Metashape corner convention", "depth": "chunk units (camera Z)",
                  "gsd_frontal": "source units per full-image px = depth * scale / f",
                  "scale_chunk_to_source": frame.length_to_source(1.0),
                  "cos_theta": "|cos| between source normal and viewing ray",
                  "range_source": "Euclidean camera-to-point distance in source units",
                  "map_scale": "(full-image width / probability-map width) * inference_scale",
                  "g": "gsd_frontal * map_scale / sqrt(max(cos_theta,min_cos)); source units per effective map px"},
        "subset": "all" if obs_log.subset is None else int(obs_log.subset.size)})


def _write_selected_cameras(path: Path, rows: list[dict]) -> None:
    import csv
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["order", "position", "label", "camera_id", "sensor_id"])
        w.writeheader()
        for k, row in enumerate(rows):
            w.writerow({"order": k, **row})


def _attach_file_log(path: Path) -> None:
    for h in log.handlers:
        if isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path.resolve():
            return
    for h in [h for h in log.handlers if isinstance(h, logging.FileHandler)]:
        log.removeHandler(h)
        h.close()
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)


def _resolve_normals(mode: str, ply) -> bool:
    """Decide whether nx/ny/nz of the source PLY are copied into fused_points.ply."""
    if mode == "none":
        return False
    if ply.has_normals:
        log.info("Normals: copying nx, ny, nz from %s", ply.path.name)
        return True
    if mode == "source":
        raise RuntimeError(f"--normals source requested but {ply.path} has no nx/ny/nz vertex properties "
                           f"(header: {[p[0] for p in ply.header.properties]}).")
    log.warning("Normals: %s has no nx/ny/nz; fused_points.ply is written without normals "
                "(viewers will estimate them with arbitrary orientation).", ply.path.name)
    return False