#!/usr/bin/env python3
"""Pre-popola i JSON Labelme con predizioni calibrate dentro le ROI.

Usa CalibratedProvider + eval_curves/probability_calibration.json (come scripts/23 e damage3d)
cosi' i poligoni generati coincidono 1:1 con gli overlay 2D e con la fusione 3D.

Le predizioni vengono scritte in --output-dir (creata se non esiste); la GT in --labelme-dir
non viene modificata. Per il vecchio comportamento (sovrascrittura) usare --in-place.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


REPO = Path(os.environ.get("THESIS_REPO", "/media/sam/SSSD/Thesis/MS-Thesis"))
for p in (REPO / "patch", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
        

#REPO = Path("D:\\Thesis\\MS-Thesis")

from damage3d.classes import DAMAGE_CLASSES
from damage3d.providers import CalibratedProvider, FileProvider
from src.eval.probability_calibration import load_platt

RUN = REPO / "outputs/runs/p1ml_t13_upernet_convnext_base_512_ade20k_reg"
DEFAULT_CAL = RUN / "eval_curves/probability_calibration.json"
DEFAULT_MAPS = Path("/media/sam/SSSD/bridge_26112026/damage3d_maps/p1ml_t13_upernet_convnext_base_512_ade20k_reg")
DEFAULT_LABELME = Path("/media/sam/SSSD/bridge_26112026/labelme_json_selected_annotated")
#DEFAULT_MAPS = Path("D:\\bridge_26112026\\damage3d_maps\\p1ml_t13_upernet_convnext_base_512_ade20k_reg")
#DEFAULT_LABELME = Path("D:\\bridge_26112026\\labelme_json_selected_annotated")

TAG = "auto:labeling_v2"


def load_calibrated_thresholds(cal_path: Path) -> dict[str, float]:
    _, _, payload = load_platt(cal_path, DAMAGE_CLASSES)
    raw_thrs = payload["thresholds_calibrated"]
    missing = [c for c in DAMAGE_CLASSES if c not in raw_thrs]
    if missing:
        raise KeyError(f"{cal_path}: classi senza threshold calibrata: {missing}")
    thrs = {c: float(raw_thrs[c]) for c in DAMAGE_CLASSES}
    print(f"[INFO] {cal_path.name} (run {payload.get('run_name')}): {thrs}")
    return thrs


def roi_and_ignore_masks(shapes: list[dict], h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    roi = np.zeros((h, w), np.uint8)
    ign = np.zeros((h, w), np.uint8)
    for s in shapes:
        if s.get("shape_type") != "polygon" or len(s.get("points", [])) < 3:
            continue
        lbl = str(s.get("label", ""))
        pts = np.round(np.asarray(s["points"], np.float32)).astype(np.int32)
        if lbl == "roi" or lbl.startswith("roi_"):
            cv2.fillPoly(roi, [pts], 1)
        elif lbl == "ignore" or lbl.startswith("ignore_"):
            cv2.fillPoly(ign, [pts], 1)
    return roi, ign


def mask_to_polygons(mask: np.ndarray, sx: float, sy: float, epsilon_px: float) -> list[list[list[float]]]:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        approx = cv2.approxPolyDP(c, epsilon_px, True)
        if len(approx) >= 3:
            pts = (approx.reshape(-1, 2).astype(float) + 0.5) * np.array([sx, sy])
            polys.append(pts.round(1).tolist())
    return polys


def write_atomic(path: Path, data: dict, backup: bool) -> None:
    if backup and path.exists() and not path.with_suffix(".json.bak").exists():
        path.with_suffix(".json.bak").write_bytes(path.read_bytes())
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CAL, help="File probability_calibration.json della run")
    ap.add_argument("--maps-dir", type=Path, default=DEFAULT_MAPS)
    ap.add_argument("--labelme-dir", type=Path, default=DEFAULT_LABELME,
                    help="Cartella dei JSON di input (la GT: in modalita' --output-dir non viene modificata)")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="Cartella dove scrivere i JSON con le predizioni (creata se non esiste)")
    ap.add_argument("--keep-gt-shapes", action="store_true",
                    help="Con --output-dir: copia anche le shape non-auto (GT manuale); "
                         "default: solo roi/ignore + predizioni")
    ap.add_argument("--in-place", action="store_true",
                    help="Riscrive i JSON in --labelme-dir (comportamento originale, sovrascrive la GT)")
    ap.add_argument("--epsilon", type=float, default=1.0, help="approxPolyDP, in pixel della mappa")
    ap.add_argument("--camera", action="append", default=[], help="Opzionale: elabora solo specifici stem")
    ap.add_argument("--replace-preds", action="store_true", help="Sostituisce predizioni auto gia' presenti")
    ap.add_argument("--no-backup", action="store_true")
    a = ap.parse_args()

    if a.output_dir is None and not a.in_place:
        ap.error("specifica --output-dir (o --in-place per sovrascrivere i JSON di --labelme-dir)")
    if a.output_dir is not None and a.in_place:
        ap.error("--output-dir e --in-place sono incompatibili")

    for pth in (a.calibration, a.maps_dir, a.labelme_dir):
        if not pth.exists():
            raise FileNotFoundError(pth)

    out_dir = a.output_dir
    if out_dir is not None:
        if out_dir.resolve() == a.labelme_dir.resolve():
            raise ValueError("--output-dir coincide con --labelme-dir: la GT verrebbe sovrascritta")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] output in {out_dir} (GT in {a.labelme_dir} non modificata)")

    thrs = load_calibrated_thresholds(a.calibration)
    provider = CalibratedProvider(FileProvider(a.maps_dir), a.calibration)

    files = ([a.labelme_dir / f"{c}.json" for c in a.camera] if a.camera
             else sorted(a.labelme_dir.glob("*.json")))
    files = [f for f in files if f.is_file()]
    print(f"{len(files)} JSON in {a.labelme_dir}")

    updated = 0
    for jp in files:
        stem = jp.stem
        if not provider.base.path_for(stem).is_file():
            print(f"[SKIP] {stem}: mappa mancante")
            continue

        data = json.loads(jp.read_text(encoding="utf-8"))
        w, h = int(data["imageWidth"]), int(data["imageHeight"])
        shapes = data.get("shapes", [])

        dest = (out_dir / jp.name) if out_dir is not None else jp
        if out_dir is None:
            check = shapes
        else:
            check = (json.loads(dest.read_text(encoding="utf-8")).get("shapes", [])
                     if dest.is_file() else [])
        has_auto = any(s.get("flags", {}).get("auto_pred") for s in check)
        if has_auto and not a.replace_preds:
            print(f"[SKIP] {stem}: predizioni auto gia' presenti (--replace-preds)")
            continue

        kept = [s for s in shapes if not s.get("flags", {}).get("auto_pred")]
        roi, ign = roi_and_ignore_masks(kept, h, w)
        if not roi.any():
            print(f"[SKIP] {stem}: nessun poligono roi/roi_* valido")
            continue

        pmap = provider.get(stem, w, h)
        hm, wm = pmap.probs.shape[1:]
        sx, sy = w / wm, h / hm
        allowed = cv2.resize(roi & (1 - ign), (wm, hm), interpolation=cv2.INTER_NEAREST).astype(bool)
        if pmap.valid is not None:
            allowed &= pmap.valid

        new = []
        for d_idx, cls in enumerate(DAMAGE_CLASSES):
            p = np.nan_to_num(pmap.probs[d_idx], nan=0.0)
            m = (p >= thrs[cls]) & allowed
            for pts in mask_to_polygons(m, sx, sy, a.epsilon):
                new.append({
                    "label": cls,
                    "points": pts,
                    "group_id": None,
                    "description": TAG,
                    "shape_type": "polygon",
                    "flags": {"auto_pred": True},
                    "mask": None,
                })

        base = kept
        if out_dir is not None and not a.keep_gt_shapes:
            base = [s for s in kept if str(s.get("label", "")).startswith(("roi", "ignore"))]
        data["shapes"] = base + new
        write_atomic(dest, data, backup=(out_dir is None and not a.no_backup))
        updated += 1
        print(f"[OK] {dest.name}: {len(new)} poligoni")

    print(f"Aggiornati {updated}/{len(files)} file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

'''
/home/sam/venv/thesis/bin/python Utils/labeling_v2.py \
    --labelme-dir /media/sam/SSSD/bridge_26112026/labelme_json_selected_annotated \
    --output-dir  /media/sam/SSSD/bridge_26112026/labelme_json_model_preds \
    --camera DSC06181


OUT="/media/sam/SSSD/bridge_26112026/labelme_json_selected_annotated"
OUT="/media/sam/SSSD/bridge_26112026/labelme_json_model_preds"
REPO="/media/sam/SSSD/Thesis/MS-Thesis"
/home/sam/venv/thesis/bin/labelme "$OUT/DSC06181.json" \
  --labels "$REPO/damage3d/labels.txt" \
  --output "$OUT" \
'''