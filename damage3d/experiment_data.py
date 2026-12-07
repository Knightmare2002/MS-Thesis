"""Strict ROI contract and provenance for Direction A experiments (no inference dependencies)."""
from __future__ import annotations

import json
import hashlib
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from .classes import DAMAGE_CLASSES, NUM_CLASSES
from .run_state import sha256_file, write_json_atomic


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    """Refuse accidental replacement of frozen experiment results."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path}: choose a new experiment output.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Do not export non-standard JSON NaN as an apparent measurement.
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        return None if isinstance(x, float) and not np.isfinite(x) else x
    write_json_atomic(path, clean(data))


def _check_buffer(xyz, reg_i, n_reg, reg_split, reg_names, buffer, log=None):
    """Exact min-distance check between ALL pairs of regions in different splits.

    The bounding-box gap of two regions is a lower bound of their point distance, so only pairs
    with gap < buffer are tested, and only the points of the second region inside the first
    region's box grown by the buffer, with a KD-tree query bounded by the buffer.
    """
    order = np.argsort(reg_i, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(reg_i, minlength=n_reg))[:-1])
    lo = np.array([xyz[m].min(0) for m in members])
    hi = np.array([xyz[m].max(0) for m in members])
    say = log or (lambda m: None)
    gaps = []
    for i in range(n_reg):
        for j in range(i + 1, n_reg):
            if reg_split[i] != reg_split[j]:
                gap = np.maximum(0.0, np.maximum(lo[j] - hi[i], lo[i] - hi[j]))
                gaps.append((float(np.sqrt(np.sum(gap ** 2))), i, j))
    near = [g for g in gaps if g[0] < buffer]
    if gaps:
        g, i, j = min(gaps)
        say(f"buffer: {len(gaps)} cross-split region pairs, {len(near)} with box gap < {buffer} need a KD check; "
            f"smallest box gap {g:.4g} ({reg_names[i]} {reg_split[i]} / {reg_names[j]} {reg_split[j]})")
    trees = {}
    for k, (_, i, j) in enumerate(near, 1):
        t = time.time()
        a, b = (i, j) if len(members[i]) >= len(members[j]) else (j, i)
        y = xyz[members[b]]
        y = y[np.all((y >= lo[a] - buffer) & (y <= hi[a] + buffer), axis=1)]
        if not len(y):
            continue
        if a not in trees:
            trees[a] = cKDTree(xyz[members[a]])
        dist = trees[a].query(y, distance_upper_bound=buffer, workers=-1)[0]
        say(f"buffer KD [{k}/{len(near)}] {reg_names[i]} {reg_split[i]} ({len(members[i]):,} pts) / "
            f"{reg_names[j]} {reg_split[j]} ({len(members[j]):,} pts): {len(y):,} candidate points, "
            f"min distance {'>= buffer' if not np.isfinite(dist.min()) else f'{dist.min():.4g}'}, "
            f"{time.time() - t:.1f} s")
        if dist.min() < buffer:
            s1, s2 = sorted((str(reg_split[i]), str(reg_split[j])), key=("C_fit", "C_cal", "T").index)
            raise ValueError(f"Spatial buffer violation: {s1} / {s2} (regions {reg_names[i]} and {reg_names[j]}, "
                             f"min distance {dist.min():.4g} < {buffer}).")


def regions(path, buffer, log=None):
    """NPZ: source_index, region, split, xyz, area, labels, classes.

    source_index is the original PLY row, never a sampled/reordered row number.
    splits are C_fit / C_cal / T. labels is N,C with -1 unknown, 0 absent, 1 present.
    Buffer applies between ALL pairs of different splits in source units.
    """
    say = log or (lambda m: None)
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    say(f"contract: loaded {path} ({len(d.get('source_index', ())):,} points)")
    required = {"source_index", "region", "split", "xyz", "area", "labels", "classes"}
    if not required <= d.keys():
        raise ValueError(f"Region NPZ missing {sorted(required - d.keys())}")
    n = len(d["source_index"])
    if (n == 0 or d["source_index"].ndim != 1 or d["source_index"].dtype.kind not in "ui"
            or np.any(d["source_index"] < 0) or len(np.unique(d["source_index"])) != n):
        raise ValueError("source_index must be a nonempty unique nonnegative integer vector.")
    if d["classes"].tolist() != list(DAMAGE_CLASSES):
        raise ValueError("Wrong class order.")
    for k in ("region", "split", "area"):
        if d[k].shape != (n,):
            raise ValueError(f"Wrong shape for {k}.")
    if d["xyz"].shape != (n, 3) or not np.isfinite(d["xyz"]).all():
        raise ValueError("xyz must be finite N,3 source-frame coordinates.")
    if d["labels"].shape != (n, NUM_CLASSES) or not np.isin(d["labels"], [-1, 0, 1]).all():
        raise ValueError("labels must be N,C in {-1,0,1}.")
    if not np.isfinite(d["area"]).all() or np.any(d["area"] <= 0):
        raise ValueError("area must be finite, positive surface support per point.")
    if not np.isin(d["split"], ["C_fit", "C_cal", "T"]).all():
        raise ValueError("split must be C_fit, C_cal or T.")
    say("contract: field checks passed (ids, classes, shapes, xyz, labels, area, split names)")
    reg_u, reg_i = np.unique(d["region"], return_inverse=True)
    spl_u, spl_i = np.unique(d["split"], return_inverse=True)
    reg_i, spl_i = reg_i.ravel(), spl_i.ravel()
    pair = np.unique(reg_i * len(spl_u) + spl_i)
    cross = np.bincount(pair // len(spl_u), minlength=len(reg_u)) > 1
    if cross.any():
        raise ValueError(f"Region {reg_u[np.argmax(cross)]} crosses splits.")
    say(f"contract: {len(reg_u)} regions, each in one split")
    if not np.isfinite(buffer) or buffer <= 0:
        raise ValueError("Declare a positive spatial buffer in source units.")
    _check_buffer(np.asarray(d["xyz"], np.float64), reg_i, len(reg_u), spl_u[spl_i[np.unique(reg_i, return_index=True)[1]]],
                  reg_u, buffer, log)
    say(f"contract: spatial buffer {buffer} respected between all splits")
    order = np.argsort(d["source_index"])
    return {k: (v[order] if k != "classes" else v) for k, v in d.items() if k in required}


def _verified_inventory(run, log=None):
    """Same contract as ObservationLog(run).seal(verify_only=True), with a hash cache.

    A shard is re-hashed only if its (size, mtime_ns) differs from the last full verification
    stored in observations/inventory_verified.json; the result is always compared with the
    sealed inventory.json written at the end of the run.
    """
    say = log or (lambda m: None)
    obs = Path(run) / "observations"
    inv_path = obs / "inventory.json"
    if not inv_path.is_file():
        raise ValueError("Unsealed observation log: complete/resume projection first.")
    sealed = read_json(inv_path)
    files = sorted(obs.glob("chunk_*_batch_*.npy"))
    if set(sealed) != {p.name for p in files}:
        raise ValueError("Observation inventory changed: missing, extra or corrupted shard.")
    cache_path = obs / "inventory_verified.json"
    cache = read_json(cache_path) if cache_path.is_file() else {}
    stat = {p.name: p.stat() for p in files}
    todo = [p for p in files if cache.get(p.name) != [stat[p.name].st_size, stat[p.name].st_mtime_ns, sealed[p.name]]]
    gib = sum(stat[p.name].st_size for p in todo) / 2**30
    say(f"inventory: {len(files)} shards sealed, {len(files) - len(todo)} unchanged since last verification, "
        f"hashing {len(todo)} ({gib:.1f} GiB)")
    start, done = time.time(), 0
    for k, path in enumerate(todo, 1):
        if sha256_file(path) != sealed[path.name]:
            raise ValueError("Observation inventory changed: missing, extra or corrupted shard.")
        done += stat[path.name].st_size
        cache[path.name] = [stat[path.name].st_size, stat[path.name].st_mtime_ns, sealed[path.name]]
        if k % 100 == 0 or k == len(todo):
            dt = time.time() - start
            left = dt * (gib * 2**30 - done) / max(done, 1)
            say(f"inventory: hashed {k}/{len(todo)} shards, {done / 2**30:.1f}/{gib:.1f} GiB, "
                f"{done / 2**20 / max(dt, 1e-9):.0f} MiB/s, ETA {left / 60:.1f} min")
    if todo:
        write_json_atomic(cache_path, {name: cache[name] for name in sealed})
    return sealed


def provenance(run, region_path, config_path=None, log=None):
    run = Path(run)
    manifest = run / "manifest.json"
    meta = read_json(run / "observations/meta.json")
    if meta.get("schema") != 3:
        raise ValueError("Observation schema 3 required; regenerate the log.")
    if not (run / "outputs/summary.json").is_file():
        raise ValueError("Run has no completed export; resume projection before fitting.")
    # Culling legitimately leaves absent chunks/old per-chunk last_batch values.
    # Completion is the global commit frontier plus the sealed observation inventory.
    m = read_json(manifest)
    fp = m["fingerprint"]
    nc = len(fp["cameras"]["selected"])
    last = (nc - 1) // fp["layout"]["camera_batch_size"]
    progress = read_json(run / "progress.json")
    if progress["completed_batches"] != last+1:
        raise ValueError("Incomplete camera batches: resume projection.")
    chunks = sorted((run / "acc").glob("chunk_*.npz"))
    for p in chunks:
        with np.load(p, allow_pickle=False) as a:
            if not -1 <= int(a["last_batch"]) <= last:
                raise ValueError(f"Invalid accumulator commit {p}.")
    inventory = _verified_inventory(run, log)
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode())
    return {"run_manifest_sha256": sha256_file(manifest), "regions_sha256": sha256_file(region_path),
            "config_sha256": sha256_file(config_path) if config_path else None,
            "observation_meta_sha256": sha256_file(run / "observations/meta.json"),
            "observation_records_sha256": digest.hexdigest()}


def validate_fit_provenance(params, prov):
    fit = params.get("fit_provenance")
    if fit:
        for key in ("run_manifest_sha256", "regions_sha256", "observation_meta_sha256", "observation_records_sha256"):
            if fit[key] != prov[key]:
                raise ValueError(f"Fitted params use different {key}. Explicit transfer experiment required.")


def validate_detector(run, params):
    meta = read_json(Path(run) / "observations/meta.json")
    provider = meta["provider"]
    if provider["type"] == "synthetic":
        return
    if provider["type"] != "files+platt":
        raise ValueError("Likelihood experiments require single-model Platt-calibrated observations.")
    if params.get("calibration_sha256") != provider["calibration"]["sha256"]:
        raise ValueError("Likelihood parameters must reference the observation provider's calibration hash.")
    rho = meta.get("calibration_prevalence")
    if not rho or not np.allclose([params["classes"][c]["rho"] for c in DAMAGE_CLASSES],
                                  [rho[c] for c in DAMAGE_CLASSES], rtol=1e-8, atol=1e-10):
        raise ValueError("rho must match the stored calibration prevalence; regenerate legacy logs.")


def match_rows(source_ids, d):
    pos = np.searchsorted(d["source_index"], source_ids)
    if np.any(pos >= len(d["source_index"])) or not np.array_equal(d["source_index"][pos], source_ids):
        raise ValueError("Observations are not in the declared ROI.")
    return pos
