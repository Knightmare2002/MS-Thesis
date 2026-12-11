#!/usr/bin/env python
"""GSD distribution of the 3D observations (point-view records) per split, with median / min / max highlighted.

Run from the repo root (needs damage3d). Streams the observation log once and keeps, per split x sensor, a
log-spaced histogram of THREE GSD definitions in gsd_hist.npz; plots then read the cache (--reuse skips the 46 GiB scan).

--gsd (which GSD is plotted):
  frontal      (default) gsd_frontal * map_scale   = the quantity behind the preflight reference GSD (1.763 mm)
  frontal-raw  gsd_frontal                         = per image pixel, without the map_scale factor
  effective    gsd_frontal * map_scale / sqrt(max(|cos theta|, min_cos))   (angle-corrected; used by pi(g) in the fusion)
Source unit = metre -> x1000 = mm.

--split: each token is one curve
  fit | cal | test | all          one split (all = fit + cal + test)
  fit+cal, fit + cal, fit+test    UNION of splits as ONE curve: all records pooled; median / percentiles / min / max on the pool
  --union                         merge every listed split into ONE curve

  python Utils/plot_gsd_distribution.py --run "$RUN" --regions "$REGIONS" --out out --split fit cal --union
  python Utils/plot_gsd_distribution.py --out out --reuse --split fit cal test --gsd effective
  python Utils/plot_gsd_distribution.py --out out --reuse --split fit+cal test --sensor sony
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

LO_MM, HI_MM, NBINS = 0.01, 200.0, 100_000
EDGES = np.geomspace(LO_MM, HI_MM, NBINS + 1)
SPLITS = ["C_fit", "C_cal", "T"]
ALIAS = {"fit": "C_fit", "c_fit": "C_fit", "cal": "C_cal", "c_cal": "C_cal", "test": "T", "t": "T"}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]
SENSOR_IDX = {"sony": [0], "oppo": [1], "all": [0, 1]}
MODES = ["frontal", "frontal-raw", "effective"]
MODE_LABEL = {"frontal": "Frontal GSD (gsd_frontal x map_scale)", "frontal-raw": "Frontal GSD per image pixel (gsd_frontal)",
              "effective": "Effective GSD (angle-corrected)"}

def normalize_tokens(tokens, union):
    s = " ".join(tokens)
    while " +" in s or "+ " in s:
        s = s.replace(" +", "+").replace("+ ", "+")        # "fit + cal" -> "fit+cal"
    toks = s.split()
    if union and len(toks) > 1:
        toks = ["+".join(toks)]
    return toks

def parse_token(tok):
    parts = [p.strip().lower() for p in tok.split("+") if p.strip()]
    if "all" in parts: return SPLITS, "all"
    try: sel = [ALIAS[p] for p in parts]
    except KeyError: raise SystemExit(f"split sconosciuto in '{tok}' (usa fit, cal, test, all, oppure combo come fit+cal)")
    sel = [s for s in SPLITS if s in sel]
    return sel, "+".join({"C_fit": "fit", "C_cal": "cal", "T": "test"}[s] for s in sel)

def gsd_modes_mm(rec, mm_per_unit, min_cos):
    """[frontal, frontal-raw, effective] in mm; NaN cos_theta only affects 'effective'."""
    raw = rec["gsd_frontal"].astype(np.float64) * mm_per_unit
    fm = raw * rec["map_scale"].astype(np.float64)
    cos = np.maximum(rec["cos_theta"].astype(np.float64), min_cos)
    return [fm, raw, fm / np.sqrt(cos)]

def accumulate(obs_iter, ids_sorted, split_code, cam_sensor, mm_per_unit, min_cos):
    H = np.zeros((3, 3, 2, NBINS), np.int64)                       # mode x split x sensor x bin
    vmin = np.full((3, 3, 2), np.inf); vmax = np.full((3, 3, 2), -np.inf); skipped = np.zeros(3, np.int64)
    for rec in obs_iter:
        sp = split_code[np.searchsorted(ids_sorted, rec["source_index"].astype(np.int64))]
        se = cam_sensor[rec["camera"].astype(np.int64)]
        for mi, g in enumerate(gsd_modes_mm(rec, mm_per_unit, min_cos)):
            ok = np.isfinite(g) & (g > 0); skipped[mi] += int((~ok).sum())
            for s in range(3):
                for e in range(2):
                    m = ok & (sp == s) & (se == e)
                    if not m.any(): continue
                    gm = g[m]
                    H[mi, s, e] += np.bincount(np.clip(np.searchsorted(EDGES, gm, side="right") - 1, 0, NBINS - 1), minlength=NBINS)
                    vmin[mi, s, e] = min(vmin[mi, s, e], gm.min()); vmax[mi, s, e] = max(vmax[mi, s, e], gm.max())
    return H, vmin, vmax, skipped

def scan(a):
    sys.path.insert(0, str(Path.cwd()))
    from damage3d.observations import iter_observations
    for p, nm in ((a.run, "--run"), (a.regions, "--regions")):
        if not Path(p).exists(): raise SystemExit(f"{nm}: percorso inesistente: {p}")
    meta = json.loads((a.run / "observations/meta.json").read_text(encoding="utf-8"))
    cams = {int(c["camera"]): c for c in meta["cameras"]}
    cam_sensor = np.full(max(cams) + 1, -1, np.int8)
    for k, c in cams.items():
        cam_sensor[k] = 0 if max(int(c["width"]), int(c["height"])) == a.sony_max_side else 1
    print("cameras: Sony", int((cam_sensor == 0).sum()), "OPPO", int((cam_sensor == 1).sum()))
    with np.load(a.regions, allow_pickle=False) as d:
        ids, split = d["source_index"].astype(np.int64), d["split"]
    o = np.argsort(ids); ids_s, split_s = ids[o], split[o]
    code = np.full(len(ids_s), -1, np.int8)
    for i, s in enumerate(SPLITS): code[split_s == s] = i
    assert (code >= 0).all(), "unknown split label in regions.npz"
    H, vmin, vmax, skipped = accumulate(iter_observations(a.run, ids_s, max_records=a.max_records),
                                        ids_s, code, cam_sensor, a.mm_per_unit, a.min_cos)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "gsd_hist.npz", H=H, vmin=vmin, vmax=vmax, skipped=skipped)
    print(f"records skipped (non-finite GSD) per mode {dict(zip(MODES, skipped.tolist()))}; histogram saved to {a.out / 'gsd_hist.npz'}")
    return H, vmin, vmax

def pool(H, vmin, vmax, splits, sensor, mode):
    """Union of splits: histograms are SUMMED, min/max are taken over all pooled records."""
    mi = MODES.index(mode); si = [SPLITS.index(s) for s in splits]; ei = SENSOR_IDX[sensor]
    h = H[mi][np.ix_(si, ei)].sum(axis=(0, 1))
    return h, float(vmin[mi][np.ix_(si, ei)].min()), float(vmax[mi][np.ix_(si, ei)].max())

def quantile(h, q):
    c = np.cumsum(h).astype(float); k = min(int(np.searchsorted(c, q * c[-1])), NBINS - 1)
    prev = c[k - 1] if k else 0.0; fr = (q * c[-1] - prev) / max(h[k], 1)
    return float(np.exp(np.log(EDGES[k]) + fr * (np.log(EDGES[k + 1]) - np.log(EDGES[k]))))

def density(h, nplot=700, sigma=2.0):
    from scipy.ndimage import gaussian_filter1d
    k = NBINS // nplot; hh = h[: k * nplot].reshape(nplot, k).sum(1).astype(float)
    x = np.sqrt(EDGES[:-1][::k][:nplot] * EDGES[1:][k - 1::k][:nplot])
    dl = np.log(EDGES[k] / EDGES[0])
    y = gaussian_filter1d(hh, sigma) / max(hh.sum(), 1) / dl
    return x, y

def plot(series, sensor, coarse, out, mode, ref=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11.5, 5.6)); stats = {}; ymax = 0
    for (name, h, lo, hi), col in zip(series, COLORS):
        x, y = density(h); ymax = max(ymax, y.max())
    for (name, h, lo, hi), col in zip(series, COLORS):
        x, y = density(h); med = quantile(h, .5); n = int(h.sum())
        stats[name] = dict(n_records=n, min=lo, p5=quantile(h, .05), p25=quantile(h, .25), median=med,
                           p75=quantile(h, .75), p95=quantile(h, .95), max=hi)
        ax.fill_between(x, y, color=col, alpha=.18); ax.plot(x, y, color=col, lw=2.2,
            label=f"{name}  (n = {n/1e6:.1f} M)  median {med:.2f}  |  min {lo:.2f}  |  max {hi:.2f} mm")
        ax.axvline(med, color=col, ls="--", lw=1.6)
        ax.plot([med], [np.interp(med, x, y)], "o", color=col, mec="k", ms=8, zorder=5)
        ax.plot([lo, hi], [0, 0], "v", color=col, mec="k", ms=9, clip_on=False, zorder=6)
        ax.annotate(f"{lo:.2f}", (lo, 0), xytext=(0, -22), textcoords="offset points", ha="center", fontsize=8, color=col)
        ax.annotate(f"{hi:.1f}", (hi, 0), xytext=(0, -22), textcoords="offset points", ha="center", fontsize=8, color=col)
    if coarse > 0:
        ax.axvspan(coarse, EDGES[-1], color="#d62728", alpha=.08, zorder=0)
        ax.axvline(coarse, color="#d62728", ls=":", lw=1.2)
        ax.text(coarse * 1.04, ymax * 0.97, f"coarse GSD (> {coarse:g} mm)", color="#a31515", fontsize=10, va="top")
    if ref is not None:
        ax.axvline(ref, color="gray", ls="-.", lw=1.3)
        #ax.text(ref * 1.03, ymax * 0.55, f"reference GSD {ref:.3f} mm\n(median of fit+cal, as in preflight)", color="gray", fontsize=9, va="top")
    lo_all = min(s[2] for s in series); hi_all = max(s[3] for s in series)
    ax.set_xscale("log"); ax.set_xlim(lo_all / 1.4, hi_all * 1.4); ax.set_ylim(0, ymax * 1.08)
    ax.set_xlabel(MODE_LABEL[mode] + " [mm/px, log scale]"); ax.set_ylabel("Density of observations per unit ln g")
    ax.set_title(f"{mode.capitalize()} GSD distribution of 3D observations ({sensor} sensor{'s' if sensor == 'all' else ''}); "
                 f"dashed = median, triangles = min / max", loc="left", fontweight="bold", fontsize=12)
    ax.grid(alpha=.25, which="both")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    #ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.93 if coarse > 0 else 1.0))
    fig.tight_layout()
    tag = "_".join(n.replace("+", "-") for n, *_ in series) + f"_{mode}"
    fig.savefig(out / f"gsd_distribution_{tag}_{sensor}.png", dpi=250); fig.savefig(out / f"gsd_distribution_{tag}_{sensor}.svg")
    (out / f"gsd_distribution_{tag}_{sensor}.json").write_text(json.dumps(stats, indent=2))
    return stats

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path); ap.add_argument("--regions", type=Path)
    ap.add_argument("--out", type=Path, default=Path("output"))
    ap.add_argument("--split", nargs="+", default=["all"])
    ap.add_argument("--union", action="store_true", help="merge all listed splits into ONE pooled curve")
    ap.add_argument("--gsd", choices=MODES, default="frontal", help="which GSD to plot (default: frontal = gsd_frontal x map_scale)")
    ap.add_argument("--sensor", choices=list(SENSOR_IDX), default="all", help="sony = DSC*, oppo = IMG*")
    ap.add_argument("--reuse", action="store_true", help="read out/gsd_hist.npz instead of scanning the log")
    ap.add_argument("--coarse", type=float, default=None, help="mm; shade coarse-GSD zone (default: 4 for effective, off otherwise; 0 = off)")
    ap.add_argument("--no-ref", action="store_true", help="hide the preflight-style reference line (frontal mode)")
    ap.add_argument("--mm-per-unit", type=float, default=1000.0); ap.add_argument("--min-cos", type=float, default=0.0872)
    ap.add_argument("--sony-max-side", type=int, default=9504); ap.add_argument("--max-records", type=int, default=5_000_000)
    a = ap.parse_args(argv); a.out.mkdir(parents=True, exist_ok=True)
    if a.reuse:
        z = np.load(a.out / "gsd_hist.npz"); H, vmin, vmax = z["H"], z["vmin"], z["vmax"]
        if H.ndim != 4:
            raise SystemExit("gsd_hist.npz e' di una versione precedente (solo GSD effettivo): rilancia la scansione senza --reuse")
    else:
        if not (a.run and a.regions): ap.error("serve --run e --regions (oppure --reuse)")
        H, vmin, vmax = scan(a)
    series = []
    for tok in normalize_tokens(a.split, a.union):
        splits, name = parse_token(tok); h, lo, hi = pool(H, vmin, vmax, splits, a.sensor, a.gsd)
        if h.sum() == 0: raise SystemExit(f"nessuna osservazione per '{name}' / sensore {a.sensor}")
        series.append((name, h, lo, hi))
    coarse = a.coarse if a.coarse is not None else 4.0
    ref = None
    if a.gsd == "frontal":       # same definition as preflight: median over C_fit + C_cal records, all sensors
        hr, _, _ = pool(H, vmin, vmax, ["C_fit", "C_cal"], "all", "frontal"); ref = quantile(hr, .5)
        print(f"reference GSD check (median frontal GSD of fit+cal, all sensors): {ref:.4f} mm  (preflight_v2.json: 1.7628 mm)")
        if a.no_ref: ref = None
    stats = plot(series, a.sensor, coarse, a.out, a.gsd, ref)
    for k, v in stats.items(): print(k, {x: round(y, 3) for x, y in v.items() if x != "n_records"}, v["n_records"])

if __name__ == "__main__":
    main()

'''
RUN="/media/sam/SSSD/bridge_26112026/damage3d_runs/t13_full_150M_surface"
REGIONS="/media/sam/SSSD/bridge_26112026/direction_a/regions.npz"
OUT="/media/sam/SSSD/bridge_26112026/final_results_ppt_plots"
'''