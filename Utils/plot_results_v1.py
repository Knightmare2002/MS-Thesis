import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# 1. STYLE CONFIGURATION (Matched to the PowerPoint deck palette)
# ==============================================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.transparent": True,
})

# Color palette matching the presentation slides
C_DARK_BLUE = "#0B5394"  # Institutional blue (censored / proposed method)
C_MID_BLUE = "#3D85C6"  # Medium blue (mean / secondary series)
C_ORANGE = "#E69138"  # Orange (vs LLR / diagnostic highlight)
C_RED = "#CC0000"  # Red (failure mode / crack drop)
C_GRAY_DARK = "#666666"  # Dark gray (best_view)
C_GRAY_LIGHT = "#B7B7B7"  # Light gray (max)
C_GREEN = "#38761D"  # Dark green (corrosion gain)

# ==============================================================================
# 2. LOAD V1 EVALUATION & STRATIFICATION JSON FILES
# ==============================================================================
DATA_DIR = Path("/media/sam/SSSD/bridge_26112026/direction_a/")  # Update if JSON files are located in a subdirectory
OUT_DIR = Path("/media/sam/SSSD/bridge_26112026/final_results_ppt_plots/")

with open(DATA_DIR / "eval_T.json", "r", encoding="utf-8") as f:
  eval_T = json.load(f)

with open(DATA_DIR / "strata_all.json", "r", encoding="utf-8") as f:
  strata_all = json.load(f)

with open(
    DATA_DIR / "strata_censored_share.json", "r", encoding="utf-8"
) as f:
  strata_cens = json.load(f)

CLASSES = ["surface", "spalling", "moisture", "corrosion", "crack"]
CLASS_LABELS = ["Surface", "Spalling", "Moisture", "Corrosion", "Crack"]


# ==============================================================================
# CHART 1: AREA-WEIGHTED NLL ON TEST SPLIT T (Grouped Horizontal Bars)
# ==============================================================================
def plot_chart_1_nll_comparison():
  methods = ["max", "best_view", "mean", "censored"]
  labels = [
      "Max (uncalibrated)",
      "Best View (single)",
      "Mean (uncalibrated)",
      "Censored Fusion (v1)",
  ]
  colors = [C_GRAY_LIGHT, C_GRAY_DARK, C_MID_BLUE, C_DARK_BLUE]

  # Reverse class order so Surface appears at the top
  cls_order = CLASSES[::-1]
  cls_labels = CLASS_LABELS[::-1]

  y = np.arange(len(cls_order))
  height = 0.19

  fig, ax = plt.subplots(figsize=(7.5, 4.8))

  for idx, (m, lbl, col) in enumerate(zip(methods, labels, colors)):
    vals = [eval_T["results"][c]["methods"][m]["nll"] for c in cls_order]
    offset = (idx - 1.5) * height
    bars = ax.barh(
        y + offset,
        vals,
        height=height,
        label=lbl,
        color=col,
        edgecolor="white",
        linewidth=0.6,
    )

    # Add value labels for censored fusion and major baseline errors
    for bar, v in zip(bars, vals):
      if m == "censored" or v > 0.20:
        ax.text(
            v + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if m == "censored" else "normal",
            color=C_DARK_BLUE if m == "censored" else "#333333",
        )

  # Direct callout on Surface (-83% NLL reduction)
  surf_idx = cls_order.index("surface")
  '''
  ax.annotate(
      "-83% NLL vs. Best View\n(0.618 → 0.107)",
      xy=(0.145, surf_idx + 1.5 * height),
      xytext=(0.33, surf_idx + 1.35 * height),
      arrowprops=dict(arrowstyle="->", color=C_DARK_BLUE, lw=1.3),
      fontsize=9.5,
      fontweight="bold",
      color=C_DARK_BLUE,
      bbox=dict(
          boxstyle="round,pad=0.3",
          facecolor="#E8F1FA",
          edgecolor=C_DARK_BLUE,
          lw=1,
      ),
  )'''

  ax.set_yticks(y)
  ax.set_yticklabels(cls_labels, fontweight="bold")
  ax.set_xlabel("Area-Weighted NLL on Test Split T (Lower is Better ↓)")
  ax.set_title(
      "Probabilistic Calibration: Tempered Fusion vs. Baselines (v1)",
      color=C_DARK_BLUE,
      pad=12,
  )
  ax.set_xlim(0, 0.72)
  ax.grid(axis="x", linestyle="--", alpha=0.35)
  ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

  plt.tight_layout()
  plt.savefig(OUT_DIR / "chart1_v1_nll_comparison.png")
  plt.close()


# ==============================================================================
# CHART 2: BOOTSTRAP 95% CONFIDENCE INTERVALS FOR ΔNLL (Forest Plot)
# ==============================================================================
def plot_chart_2_forest_delta_nll():
  cls_order = CLASSES[::-1]
  cls_labels = CLASS_LABELS[::-1]
  y = np.arange(len(cls_order))

  fig, ax = plt.subplots(figsize=(7.5, 4.8))

  # Zero reference line (no gain over baseline)
  ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.2, zorder=1)
  ax.axvspan(-0.08, 0.0, color="#F4F4F4", alpha=0.6, zorder=0)

  baselines = [
      ("best_view", "Censored vs. Best View", C_DARK_BLUE, 0.14, "o"),
      ("llr", "Censored vs. LLR (unaware)", C_ORANGE, -0.14, "s"),
  ]

  for b_key, lbl, col, dy, marker in baselines:
    gains, err_low, err_high = [], [], []
    for c in cls_order:
      m_data = strata_all["classes"][c]["ALL"][b_key]["metrics"]["nll"]
      g = m_data["gain_overall"]
      ci_lo, ci_hi = m_data["ci95_per_bin"][0]
      gains.append(g)
      err_low.append(max(0.0, g - ci_lo))
      err_high.append(max(0.0, ci_hi - g))

    ax.errorbar(
        gains,
        y + dy,
        xerr=[err_low, err_high],
        fmt=marker,
        color=col,
        ecolor=col,
        elinewidth=2.0,
        capsize=4,
        markersize=7,
        label=lbl,
        zorder=3,
    )

    # Print point estimate next to the upper confidence bound
    for yi, g, hi in zip(y + dy, gains, err_high):
      ax.text(
          g + hi + 0.015,
          yi,
          f"{g:+.3f}",
          va="center",
          ha="left",
          fontsize=8.5,
          fontweight="bold",
          color=col,
      )

  # Diagnostic callout box explaining π(g) non-identifiability
  '''
  ax.text(
      0.34,
      0.55,
      "All 95% CIs vs. LLR cross 0:\n"
      "• Global tempering α drives gains\n"
      "• π(g) is non-identifiable in v1",
      fontsize=9.5,
      color="#7F4F00",
      bbox=dict(
          boxstyle="round,pad=0.4", facecolor="#FFF6E5", edgecolor=C_ORANGE, lw=1
      ),
  )
  '''

  ax.set_yticks(y)
  ax.set_yticklabels(cls_labels, fontweight="bold")
  ax.set_xlabel("NLL Gain ΔNLL = NLL(Baseline) − NLL(Censored)  [+95% CI]")
  ax.set_title(
      "Paired Region Bootstrap (1,000 resamples): Gain & Identifiability",
      color=C_DARK_BLUE,
      pad=12,
  )
  ax.set_xlim(-0.08, 1.08)
  ax.grid(axis="x", linestyle="--", alpha=0.35)
  ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

  plt.tight_layout()
  plt.savefig(OUT_DIR / "chart2_v1_forest_delta_nll.png")
  plt.close()


# ==============================================================================
# CHART 3: STRATIFIED F1 GAIN ACROSS CENSORED-VIEW SHARE BINS
# ==============================================================================
def plot_chart_3_stratified_censoring():
  fig, ax = plt.subplots(figsize=(7.5, 4.6))

  ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.1, zorder=1)

  # 1. CORROSION (3 populated bins: indices 1, 2, 3)
  corr_f1 = strata_cens["classes"]["corrosion"]["ALL"]["best_view"]["metrics"][
      "f1"
  ]
  corr_gains = corr_f1["gain_per_bin"][1:]
  corr_cis = corr_f1["ci95_per_bin"][1:]
  x_corr = np.arange(len(corr_gains))
  corr_lo = [c[0] for c in corr_cis]
  corr_hi = [c[1] for c in corr_cis]

  ax.plot(
      x_corr,
      corr_gains,
      marker="o",
      linewidth=2.4,
      markersize=7,
      color=C_GREEN,
      label="Corrosion (large-area damage)",
      zorder=3,
  )
  ax.fill_between(x_corr, corr_lo, corr_hi, color=C_GREEN, alpha=0.14, zorder=2)

  for xi, gi in zip(x_corr, corr_gains):
    ax.text(
        xi,
        gi + 0.04,
        f"{gi:+.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=C_GREEN,
    )

  # 2. CRACK (4 populated bins: indices 1, 2, 3, 4)
  crack_f1 = strata_cens["classes"]["crack"]["ALL"]["best_view"]["metrics"][
      "f1"
  ]
  crack_gains = crack_f1["gain_per_bin"][1:]
  crack_cis = crack_f1["ci95_per_bin"][1:]
  x_crack = np.arange(len(crack_gains))
  crack_lo = [c[0] for c in crack_cis]
  crack_hi = [c[1] for c in crack_cis]

  ax.plot(
      x_crack,
      crack_gains,
      marker="s",
      linewidth=2.4,
      markersize=7,
      color=C_RED,
      label="Crack (thin / rare damage)",
      zorder=3,
  )
  ax.fill_between(
      x_crack, crack_lo, crack_hi, color=C_RED, alpha=0.12, zorder=2
  )

  for xi, gi in zip(x_crack, crack_gains):
    offset_y = -0.06 if gi < 0 else 0.04
    ax.text(
        xi,
        gi + offset_y,
        f"{gi:+.2f}",
        ha="center",
        va="top" if gi < 0 else "bottom",
        fontsize=9,
        fontweight="bold",
        color=C_RED,
    )

  # Annotation highlighting the v1 failure mode on far-range cracks
  '''
  ax.annotate(
      "v1 Failure Mode (-0.21 F1):\n"
      "Over-censoring on far-range cracks\n"
      "→ Motivates v2 view-dropout",
      xy=(3, crack_gains[-1]),
      xytext=(1.55, -0.36),
      arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
      fontsize=9,
      fontweight="bold",
      color=C_RED,
      bbox=dict(
          boxstyle="round,pad=0.35", facecolor="#FDECEC", edgecolor=C_RED, lw=1
      ),
  )
  '''

  ax.set_xticks([0, 1, 2, 3])
  ax.set_xticklabels([
      "Bin 1\n(Low Censoring /\nNear Views)",
      "Bin 2\n(Moderate\nCensoring)",
      "Bin 3\n(High\nCensoring)",
      "Bin 4\n(Extreme Censoring /\nFar Views)",
  ])
  ax.set_ylabel("F1 Gain ΔF1 = F1(Censored) − F1(Best View)")
  ax.set_title(
      "Stratified Diagnostics by Censored-View Share (g > g50)",
      color=C_DARK_BLUE,
      pad=12,
  )
  ax.set_ylim(-0.48, 1.02)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

  plt.tight_layout()
  plt.savefig(OUT_DIR / "chart3_v1_stratified_censoring.png")
  plt.close()


if __name__ == "__main__":
  plot_chart_1_nll_comparison()
  plot_chart_2_forest_delta_nll()
  plot_chart_3_stratified_censoring()
  print(f"Charts successfully saved to: {OUT_DIR.resolve()}")