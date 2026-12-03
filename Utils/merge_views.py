#!/usr/bin/env python3
"""Unisce tutte le viste dai file roi_*.txt in un unico file all_views.txt senza duplicati."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

DEFAULT_ROI_DIR = Path("F:/bridge_26112026/roi_cameras")
DEFAULT_OUT = Path("F:/bridge_26112026/all_views.txt")


def natural_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", path.name)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roi-dir", type=Path, default=DEFAULT_ROI_DIR, help="Cartella con i file roi_*.txt")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="File di output (default: all_views.txt)")
    ap.add_argument("--sort", action="store_true", help="Ordina alfabeticamente le viste uniche in output")
    args = ap.parse_args()

    if not args.roi_dir.is_dir():
        raise FileNotFoundError(f"Cartella non trovata: {args.roi_dir}")

    roi_files = sorted(args.roi_dir.glob("roi_*.txt"), key=natural_key)
    if not roi_files:
        raise FileNotFoundError(f"Nessun file roi_*.txt trovato in {args.roi_dir}")

    unique_views: dict[str, None] = {}
    total_entries = 0

    for rf in roi_files:
        for raw_line in rf.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            total_entries += 1
            unique_views[line] = None

    views = sorted(unique_views) if args.sort else list(unique_views)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(views) + ("\n" if views else ""), encoding="utf-8")

    print(f"File ROI letti: {len(roi_files)}")
    print(f"Viste totali (con duplicati): {total_entries}")
    print(f"Viste uniche salvate in {args.out}: {len(views)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())