#!/usr/bin/env bash
set -e

REPO="/media/sam/SSSD/Thesis/MS-Thesis"
PROJECT_ROOT="/media/sam/SSSD/bridge_26112026"
PYTHON="python"

export PYTHONPATH="$REPO/patch:$PYTHONPATH"

RUN_DIR="$REPO/outputs/runs/p1ml_t13_upernet_convnext_base_512_ade20k_reg"
CAMERAS_XML="$PROJECT_ROOT/cameras.xml"
IMAGES_DIR="$PROJECT_ROOT/150_Lincoln_St_26112026_mixed/"
OUT_DIR="$PROJECT_ROOT/damage3d_maps/p1ml_t13_upernet_convnext_base_512_ade20k_reg"

cd "$REPO"

"$PYTHON" scripts/23_infer_probability_maps.py \
    --run-dir "$RUN_DIR" \
    --project-root "$PROJECT_ROOT" \
    --cameras-xml "$CAMERAS_XML" \
    --images-dir "$IMAGES_DIR" \
    --output-dir "$OUT_DIR" \
    --downsample 2 \
    --calibration auto \
    --save-overlays