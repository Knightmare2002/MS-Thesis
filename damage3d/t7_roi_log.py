"""T7: ROI observation-log preparation (``prepare``) and post-run check (``verify``).

prepare  roi_union.npy  (sorted union of the per-block ROI points, optional per-block subsample)
         roi_blocks.npz (source_index, block): point -> block, used by lift_gt
         cams_roi.txt   (cameras with n_visible>0 for at least one block + all annotated views)
         and prints the damage3d command.
verify   on the finished run: sealed inventory, schema 3, files+platt provider, annotated
         cameras present, ROI points without records, per annotated view observed fraction
         vs frac_roi_visible of roi_views (sampled estimate, so only approximately equal).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damage3d.observations import OBS_DTYPE  # noqa: E402



def _shards(run):
    """Inventory check (same contract as ObservationLog.seal(verify_only=True)) -> {chunk: [paths]}."""
    from itertools import groupby

    obs = Path(run) / "observations"
    files = sorted(obs.glob("chunk_*_batch_*.npy"))
    if not files:
        raise FileNotFoundError(f"No observation log in {run}")
    inv_path = obs / "inventory.json"
    if not inv_path.is_file():
        raise ValueError("Unsealed observation log: complete/resume projection first.")
    inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    if set(inventory) != {p.name for p in files}:
        raise ValueError("Observation inventory changed: missing, extra or corrupted shard.")
    return inventory, {c: list(g) for c, g in groupby(files, key=lambda p: p.name.split("_batch_")[0])}


def _header(f, path):
    version = np.lib.format.read_magic(f)
    read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = read(f)
    if dtype != OBS_DTYPE or len(shape) != 1 or fortran:
        raise ValueError(f"{path}: incompatible observation schema")
    return int(shape[0])


def _read_shard(path, digest, block_records):
    """One sequential read per shard: sha256 of the whole file + record blocks (views of one buffer)."""
    import hashlib

    h = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        n = _header(f, path)
        offset = f.tell()
        f.seek(0)
        h.update(f.read(offset))
        size = OBS_DTYPE.itemsize
        buf = bytearray(min(n, block_records) * size)
        view = memoryview(buf)
        left = n
        while left:
            k = min(left, block_records)
            got = f.readinto(view[:k * size])
            if got != k * size:
                raise ValueError(f"{path}: truncated shard")
            h.update(view[:k * size])
            yield np.frombuffer(buf, dtype=OBS_DTYPE, count=k)
            left -= k
        while True:
            rest = f.read(1 << 20)
            if not rest:
                break
            h.update(rest)
    if h.hexdigest() != digest:
        raise ValueError("Observation inventory changed: missing, extra or corrupted shard.")


def _check_duplicates(keys, used, block_records):
    view = keys[:used]
    view.sort(kind="quicksort")
    previous = None
    for start in range(0, used, block_records):
        block = view[start:start + block_records]
        if (previous is not None and previous == int(block[0])) or np.any(block[1:] == block[:-1]):
            raise ValueError("Duplicate point-camera observations.")
        previous = int(block[-1])


class _Progress:
    """Timestamped phase lines; at the end of each chunk: bytes read, rate, elapsed, ETA, end time."""

    def __init__(self, total_bytes):
        import time
        self.time, self.total = time, max(int(total_bytes), 1)
        self.t0 = time.time()
        self.done = 0

    @staticmethod
    def _hms(seconds):
        seconds = int(round(seconds))
        return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"

    def log(self, msg):
        now = self.time.time()
        stamp = self.time.strftime("%Y-%m-%d %H:%M:%S", self.time.localtime(now))
        print(f"[{stamp}] {msg}", flush=True)

    def update(self, nbytes):
        self.done += nbytes

    def report(self, label):
        now = self.time.time()
        dt = now - self.t0
        rate = self.done / max(dt, 1e-9)
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        end = self.time.strftime("%H:%M:%S", self.time.localtime(now + eta)) if eta == eta else "?"
        self.log(f"{label}: {self.done / 2**30:.1f}/{self.total / 2**30:.1f} GiB "
                 f"({100 * self.done / self.total:.1f}%), {rate / 2**20:.0f} MiB/s, "
                 f"elapsed {self._hms(dt)}, ETA {self._hms(eta) if eta == eta else '?'} (end ~{end})")


def scan_log(run, ids, blocks, pair_keys, block_records=2_000_000):
    """Single pass over the log: inventory hash, per-chunk duplicate check on disk, records per ROI
    point, records per (block, camera) pair. Exact distinct counts because (point, camera) is unique
    inside a chunk and every point is checked to belong to one chunk only."""
    import tempfile

    if block_records <= 0:
        raise ValueError("block_records must be positive")
    inventory, chunks = _shards(run)
    n = len(ids)
    n_rec = np.zeros(n, np.int64)
    owner = np.full(n, -1, np.int32)
    pair_count = np.zeros(len(pair_keys), np.int64)
    outside = 0
    prog = _Progress(sum(p.stat().st_size for paths in chunks.values() for p in paths))
    prog.log(f"Verify: {len(chunks)} chunks, {sum(map(len, chunks.values()))} shards, "
             f"{prog.total / 2**30:.1f} GiB, {n:,} ROI points")
    for ci, (chunk, paths) in enumerate(chunks.items()):
        total = 0
        for path in paths:
            with path.open("rb") as f:
                total += _header(f, path)
        if not total:
            for path in paths:  # empty shards: hash only
                for _ in _read_shard(path, inventory[path.name], block_records):
                    pass
                prog.update(path.stat().st_size)
            continue
        prog.log(f"{chunk} ({ci + 1}/{len(chunks)}): reading {len(paths)} shards, {total:,} records")
        with tempfile.TemporaryDirectory(prefix="t7_verify_keys_") as tmp:
            keys = np.memmap(Path(tmp) / "keys.dat", mode="w+", dtype=np.uint64, shape=(total,))
            try:
                used = 0
                for path in paths:
                    for rec in _read_shard(path, inventory[path.name], block_records):
                        prog.update(rec.nbytes)
                        si = rec["source_index"].astype(np.int64)
                        pos = np.minimum(np.searchsorted(ids, si), n - 1)
                        inside = ids[pos] == si
                        outside += int(len(si) - inside.sum())
                        p, cam = pos[inside], rec["camera"][inside].astype(np.int64)
                        if not len(p):
                            continue
                        o = owner[p]
                        if np.any((o >= 0) & (o != ci)):
                            raise ValueError("ROI point logged in more than one point chunk.")
                        owner[p] = ci
                        n_rec += np.bincount(p, minlength=n)
                        keys[used:used + len(p)] = (p.astype(np.uint64) << np.uint64(16)) | cam.astype(np.uint64)
                        used += len(p)
                        if len(pair_keys):
                            pk = blocks[p].astype(np.int64) * 65536 + cam
                            j = np.minimum(np.searchsorted(pair_keys, pk), len(pair_keys) - 1)
                            hit = pair_keys[j] == pk
                            pair_count += np.bincount(j[hit], minlength=len(pair_keys))
                prog.update(sum(p.stat().st_size for p in paths) - total * OBS_DTYPE.itemsize)  # headers
                if used:
                    prog.log(f"{chunk}: sorting {used:,} point-camera keys for the duplicate check")
                    _check_duplicates(keys, used, block_records)
            finally:
                keys._mmap.close()
        prog.report(f"{chunk} ({ci + 1}/{len(chunks)}) done, {total:,} records")
    return n_rec, pair_count, outside


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def annotated_views(splits):
    return {int(r["block_id"]): (r["view1"].strip(), r["view2"].strip()) for r in read_csv(splits)}


def prepare(a):
    rng = np.random.default_rng(a.seed)
    rows = read_csv(a.roi_csv)
    folders = {int(r["block_id"]): r["block_folder"] for r in rows}
    views = annotated_views(a.splits)
    if set(views) != set(folders):
        raise ValueError(f"Blocks differ: splits {sorted(views)} vs roi csv {sorted(folders)}")
    ids, blocks, report = [], [], {}
    for b in sorted(folders):
        idx = np.unique(np.load(a.roi_root / folders[b] / "roi_points_index.npy").astype(np.int64))
        n_all = len(idx)
        if a.max_points_per_block and n_all > a.max_points_per_block:
            idx = np.sort(rng.choice(idx, a.max_points_per_block, replace=False))
        ids.append(idx)
        blocks.append(np.full(len(idx), b, np.int16))
        report[b] = {"n_in_polygon": n_all, "n_used": len(idx), "sampling_fraction": len(idx) / n_all}
    ids, blocks = np.concatenate(ids), np.concatenate(blocks)
    order = np.argsort(ids, kind="stable")
    ids, blocks = ids[order], blocks[order]
    dup = ids[1:] == ids[:-1]
    if dup.any():
        raise ValueError(f"{int(dup.sum())} points belong to two blocks: polygons overlap.")
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "roi_union.npy", ids)
    np.savez(a.out / "roi_blocks.npz", source_index=ids, block=blocks)
    stems = {r["stem"] for r in rows if int(r["n_visible"]) > 0}
    ann = {s for v in views.values() for s in v}
    missing_ann = sorted(ann - stems)
    stems = sorted(stems | ann)
    (a.out / "cams_roi.txt").write_text(
        "# cameras with n_visible>0 in roi_views_all.csv + annotated views\n" + "\n".join(stems) + "\n",
        encoding="utf-8")
    no_map = []
    if a.probabilities_dir:
        no_map = [s for s in stems if not (a.probabilities_dir / f"{s}.npz").is_file()]
    summary = {"n_points": int(len(ids)), "n_cameras": len(stems), "seed": a.seed,
               "max_points_per_block": a.max_points_per_block, "blocks": report,
               "annotated_not_visible_in_roi_csv": missing_ann, "cameras_without_probability_map": no_map}
    (a.out / "t7_prepare.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "blocks"}, indent=2))
    if no_map:
        print(f"WARNING: {len(no_map)} cameras without a probability map: run inference first.")
    print("\nCommand (one line):\n"
          f'python -m damage3d --probability-source files --probabilities-dir "<maps>" '
          f'--calibration "<T13 run>\\eval_curves\\probability_calibration.json" '
          f'--camera-list "{a.out / "cams_roi.txt"}" --observation-log '
          f'--observation-subset "{a.out / "roi_union.npy"}" --output-dir damage3d_runs\\t7_roi_obslog')
    return 0


def verify(a):
    run = a.run
    meta = json.loads((run / "observations/meta.json").read_text(encoding="utf-8"))
    problems = []
    if meta.get("schema") != 3:
        problems.append("meta schema != 3")
    provider = meta.get("provider", {})
    if provider.get("type") != "files+platt":
        problems.append(f"provider type {provider.get('type')!r} != 'files+platt'")
    if not (run / "outputs/summary.json").is_file():
        problems.append("outputs/summary.json missing (run not completed)")
    cam = {c["stem"]: int(c["camera"]) for c in meta["cameras"]}
    views = annotated_views(a.splits)
    absent = sorted({s for v in views.values() for s in v} - cam.keys())
    if absent:
        problems.append(f"annotated cameras not in run: {absent}")
    rb = np.load(a.roi_blocks)
    ids, blocks = rb["source_index"].astype(np.int64), rb["block"].astype(np.int64)
    if len(ids) == 0 or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("roi_blocks source_index must be non-empty, sorted and unique")
    pairs = [(b, s) for b, v in views.items() for s in v]
    wanted = {(b, s): b * 65536 + cam[s] for b, s in pairs if s in cam}
    pair_keys = np.unique(np.fromiter(wanted.values(), np.int64, len(wanted)))
    n_rec, pair_count, outside = scan_log(run, ids, blocks, pair_keys)  # also checks the sealed inventory
    frac_csv = {(int(r["block_id"]), r["stem"]): float(r["frac_roi_visible"]) for r in read_csv(a.roi_csv)}
    n_block = dict(zip(*np.unique(blocks, return_counts=True)))
    per_view = []
    for b, s in pairs:
        hits = int(pair_count[np.searchsorted(pair_keys, wanted[(b, s)])]) if (b, s) in wanted else 0
        nb = int(n_block.get(b, 0))
        per_view.append({"block": b, "stem": s, "frac_observed_log": float(hits / nb) if nb else float("nan"),
                         "frac_roi_visible_roi_views": frac_csv.get((b, s))})
    out = {"problems": problems, "n_points": int(len(ids)),
           "points_without_records": int((n_rec == 0).sum()),
           "records_per_point_median": float(np.median(n_rec)),
           "records_outside_roi_blocks": int(outside),
           "per_block_without_records": {int(b): int(((blocks == b) & (n_rec == 0)).sum())
                                         for b in np.unique(blocks)},
           "annotated_views": per_view}
    (run / "t7_verify.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 1 if problems else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--roi-root", type=Path, required=True, help="roi_views output dir containing blockN/")
    p.add_argument("--roi-csv", type=Path, required=True, help="roi_views_all.csv")
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-points-per-block", type=int, default=300000, help="0 = all points")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probabilities-dir", type=Path)
    v = sub.add_parser("verify")
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--roi-blocks", type=Path, required=True)
    v.add_argument("--roi-csv", type=Path, required=True)
    v.add_argument("--splits", type=Path, required=True)
    a = ap.parse_args(argv)
    return prepare(a) if a.cmd == "prepare" else verify(a)


if __name__ == "__main__":
    raise SystemExit(main())