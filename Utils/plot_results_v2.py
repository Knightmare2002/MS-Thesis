import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("/media/sam/SSSD/bridge_26112026/direction_a/")
OUT_DIR = Path("figures_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
})

CLASSES = ["corrosion", "crack", "moisture", "spalling", "surface"]
CLASS_LABELS = {
    "corrosion": "Corrosion",
    "crack": "Crack",
    "moisture": "Moisture",
    "spalling": "Spalling",
    "surface": "Surface",
}

REGIMES = [
    ("full", "frozen_v2.json", "strata_all_v2.json", "Full (no drop)"),
    ("g1mm", "frozen_v2_g1mm.json", "strata_all_v2_g1mm.json", "≥ 1 mm"),
    ("g2mm", "frozen_v2_g2mm.json", "strata_all_v2_g2mm.json", "≥ 2 mm"),
    ("g4mm", "frozen_v2_g4mm.json", "strata_all_v2_g4mm.json", "≥ 4 mm"),
]

METHOD_STYLE = {
    "censored": {"label": "v2 (Censored + Deff)", "color": "#1f77b4", "marker": "o", "lw": 2.3, "zorder": 5},
    "pi_llr":   {"label": "PI-LLR",               "color": "#ff7f0e", "marker": "s", "lw": 1.6, "zorder": 4},
    "llr":      {"label": "LLR",                  "color": "#2ca02c", "marker": "^", "lw": 1.5, "zorder": 3},
    "mean":     {"label": "Mean",                 "color": "#9467bd", "marker": "d", "lw": 1.4, "zorder": 2},
    "best_view":{"label": "Best View",            "color": "#8c564b", "marker": "v", "lw": 1.4, "zorder": 2},
    "max":      {"label": "Max",                  "color": "#7f7f7f", "marker": "x", "lw": 1.3, "zorder": 1},
    "pi_mean":  {"label": "PI-Mean",              "color": "#e377c2", "marker": "P", "lw": 1.3, "zorder": 1},
}

COLORS = {
    "crack": "#d62728",
    "spalling": "#ff7f0e",
    "corrosion": "#8c564b",
    "moisture": "#1f77b4",
    "surface": "#2ca02c",
}

CLASS_ORDER = ["crack", "spalling", "corrosion", "moisture", "surface"]


def load_all():
  frozen_map, strata_map = {}, {}
  for tag, f_name, s_name, _ in REGIMES:
    fp = DATA_DIR / f_name
    sp = DATA_DIR / s_name
    if fp.exists():
      frozen_map[tag] = json.loads(fp.read_text())
    if sp.exists():
      strata_map[tag] = json.loads(sp.read_text())
  return frozen_map, strata_map


def fig1_weight_curves(frozen_full):
  """Figura 1: Curve di decadimento w(g_eff) con palette classi ufficiale."""
  g_mm = np.linspace(0.25, 8.0, 500)
  g_m = g_mm * 1e-3

  fig, ax = plt.subplots(figsize=(7.6, 4.4))
  results = frozen_full["results"]

  for cls in CLASS_ORDER:
    m = results[cls]["methods"]["censored"]
    g50, alpha, beta = m["g50"], m["alpha"], m.get("beta", 1.0)
    w = 1.0 / (1.0 + (g_m / g50) ** alpha)
    # Tratteggio su surface per evitare che copra completamente moisture (entrambi g50=64mm, alpha=0.5)
    ls = "--" if cls == "surface" else "-"
    ax.plot(
        g_mm,
        w,
        lw=2.3,
        ls=ls,
        color=COLORS[cls],
        label=(
            f"{CLASS_LABELS[cls]} ($g_{{50}}$={g50*1e3:.2f} mm,"
            f" $\\alpha$={alpha:.2f}, $\\beta$={beta:.2f})"
        ),
    )

  for thresh, lbl in [(1.0, "1 mm"), (2.0, "2 mm"), (4.0, "4 mm")]:
    ax.axvline(thresh, color="dimgray", ls=":", lw=1.0, alpha=0.8)
    ax.text(thresh + 0.08, 0.94, lbl, color="dimgray", fontsize=8.5)

  ax.set_xlabel("Effective GSD $g_{\\mathrm{eff}}$ [mm]")
  ax.set_ylabel("Peso informativo relativo $w(g_{\\mathrm{eff}})$")
  ax.set_title("v2 – Curve di decadimento per risoluzione (Area-Weighted Newton Fit)")
  ax.set_ylim(-0.02, 1.04)
  ax.legend(loc="lower left", frameon=True)
  fig.tight_layout()
  out = OUT_DIR / "fig1_v2_weight_curves.png"
  fig.savefig(out)
  plt.close(fig)


def fig2_fit_nll(frozen_full):
  """Figura 2: NLL di fit per classe tra tutti i modelli di fusione."""
  methods = ["censored", "pi_llr", "llr", "mean", "pi_mean", "max"]
  results = frozen_full["results"]

  x = np.arange(len(CLASSES))
  width = 0.13
  fig, ax = plt.subplots(figsize=(8.6, 4.4))

  for i, m_name in enumerate(methods):
    vals = [
        results[c]["methods"].get(m_name, {}).get("nll", np.nan)
        for c in CLASSES
    ]
    st = METHOD_STYLE[m_name]
    offset = (i - (len(methods) - 1) / 2) * width
    ax.bar(x + offset, vals, width=width, label=st["label"], color=st["color"])

  ax.set_xticks(x)
  ax.set_xticklabels([CLASS_LABELS[c] for c in CLASSES])
  ax.set_ylabel("Area-Weighted NLL (Fit) ↓")
  ax.set_title("v2 – Confronto NLL sul set di fit tra metodi di fusione")
  ax.legend(ncol=3, loc="upper left", frameon=True)
  fig.tight_layout()
  out = OUT_DIR / "fig2_v2_fit_nll_comparison.png"
  fig.savefig(out)
  plt.close(fig)
  print(f"[OK] {out}")


def fig3_degradation_ap_and_area(strata_map):
  """Figura 3: Average Precision across degradazioni + area superficiale valutata."""
  available = [(tag, lbl) for tag, _, _, lbl in REGIMES if tag in strata_map]
  x = np.arange(len(available))

  fig = plt.figure(figsize=(11.5, 6.4))
  gs = fig.add_gridspec(2, 5, height_ratios=[3.2, 1.2], hspace=0.35, wspace=0.28)

  baselines = ["best_view", "mean", "max", "llr", "pi_llr"]

  for idx, cls in enumerate(CLASSES):
    ax = fig.add_subplot(gs[0, idx])

    # Curva candidato v2 (censored)
    cand_ap = [
        strata_map[tag]["classes"][cls]["ALL"]["best_view"]["ap_per_bin"]["censored"][0]
        for tag, _ in available
    ]
    st_c = METHOD_STYLE["censored"]
    ax.plot(
        x, cand_ap, label=st_c["label"], color=st_c["color"],
        marker=st_c["marker"], lw=st_c["lw"], zorder=5
    )

    # Curve baseline
    for b in baselines:
      b_ap = [
          strata_map[tag]["classes"][cls]["ALL"][b]["ap_per_bin"][b][0]
          for tag, _ in available
      ]
      st = METHOD_STYLE[b]
      ax.plot(
          x, b_ap, label=st["label"], color=st["color"],
          marker=st["marker"], lw=st["lw"], ls="--", alpha=0.85
      )

    ax.set_title(CLASS_LABELS[cls], color=COLORS[cls], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in available], rotation=25, ha="right")
    ax.set_ylim(0.0, 1.02)
    if idx == 0:
      ax.set_ylabel("Average Precision (AP) ↑")
    if idx == 2:
      ax.legend(
          loc="upper center", bbox_to_anchor=(0.5, 1.32),
          ncol=6, frameon=True
      )

  # Pannello inferiore: Area superficiale valutabile (m^2)
  ax_area = fig.add_subplot(gs[1, :])
  areas = [
      strata_map[tag]["classes"]["corrosion"]["ALL"]["best_view"]["bin_area"][0]
      for tag, _ in available
  ]
  bars = ax_area.bar(x, areas, width=0.42, color="#4c72b0", alpha=0.85)
  for bar, val in zip(bars, areas):
    ax_area.text(
        bar.get_x() + bar.get_width() / 2, val + 0.08,
        f"{val:.2f} m²", ha="center", va="bottom", fontsize=8.5
    )
  ax_area.set_xticks(x)
  ax_area.set_xticklabels([lbl for _, lbl in available])
  ax_area.set_ylabel("Area valutata [m²]")
  ax_area.set_ylim(0, max(areas) * 1.25)
  ax_area.set_title("Copertura superficiale 3D residua dopo view dropout (min_view_gsd)")

  out = OUT_DIR / "fig3_v2_degradation_ap_and_area.png"
  fig.savefig(out, bbox_inches="tight")
  plt.close(fig)
  print(f"[OK] {out}")


def fig4_bootstrap_gains(strata_map, baseline="best_view"):
  """Figura 4: Guadagno bootstrap (CI 95%) di v2 rispetto a una baseline su tutte le metriche."""
  available = [(tag, lbl) for tag, _, _, lbl in REGIMES if tag in strata_map]
  metrics = [
      ("nll", "Riduzione NLL (gain > 0 = meglio)"),
      ("brier", "Riduzione Brier (gain > 0 = meglio)"),
      ("f1", "Guadagno F1 (gain > 0 = meglio)"),
      ("iou", "Guadagno IoU (gain > 0 = meglio)"),
  ]

  fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
  axes = axes.ravel()
  x = np.arange(len(available))
  width = 0.15

  for ax, (m_key, m_title) in zip(axes, metrics):
    ax.axhline(0.0, color="black", lw=1.0, ls="-", alpha=0.6)
    for idx, cls in enumerate(CLASSES):
      gains, err_low, err_high = [], [], []
      for tag, _ in available:
        m_block = strata_map[tag]["classes"][cls]["ALL"][baseline]["metrics"][m_key]
        g = m_block["gain_overall"]
        ci_low, ci_high = m_block["ci95_per_bin"][0]
        gains.append(g)
        err_low.append(max(0.0, g - ci_low))
        err_high.append(max(0.0, ci_high - g))

      offset = (idx - (len(CLASSES) - 1) / 2) * width
      ax.bar(
          x + offset, gains, width=width, label=CLASS_LABELS[cls],
          yerr=[err_low, err_high], capsize=2.5, error_kw={"lw": 0.9}
      )

    ax.set_title(m_title)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in available])
    ax.set_ylabel("Gain ± 95% CI")

  axes[0].legend(ncol=5, loc="upper left", frameon=True)
  fig.suptitle(
      f"v2 (Censored + Deff) vs {METHOD_STYLE[baseline]['label']} — Guadagno"
      " Bootstrap (1000 iterazioni)",
      fontsize=11.5,
      y=0.99,
  )
  fig.tight_layout()
  out = OUT_DIR / f"fig4_v2_bootstrap_gains_vs_{baseline}.png"
  fig.savefig(out)
  plt.close(fig)
  print(f"[OK] {out}")


if __name__ == "__main__":
  frozen_map, strata_map = load_all()
  if "full" in frozen_map:
    fig1_weight_curves(frozen_map["full"])
    fig2_fit_nll(frozen_map["full"])
  if strata_map:
    fig3_degradation_ap_and_area(strata_map)
    for base in ["best_view", "mean", "llr", "pi_llr"]:
      fig4_bootstrap_gains(strata_map, baseline=base)