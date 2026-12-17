#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Supplementary Fig. 1 (Strictly Zero-Overlap After Upgrading Main Figs. 2, 3, 5 to 3x3 9-Panel Grids):
  - SuppFig1_cross_hospital_pd_bidirectional (180 x 74 mm, 2 panels):
      a: Forward cross-hospital PD transfer (Site A EC n=136 -> Site B EO n=149), full 6-arm Brier & AUROC
      b: Reverse cross-hospital PD transfer (Site B EO n=149 -> Site A EC n=136), full 6-arm Brier & AUROC

All other high-density details (5-feature 5-yr ICC, 5-set predictability, 5-FM alignment, Sex AUROC,
10x6 brain-age matrix, 5-FM breakdown, native-EC dilution, drift-vs-ICC, sleep deprivation, 6x5 router
matrix, 9,282-visit hospital exclusion/ICC/|ΔAge|, and 6-module pure-CPU latency) are now directly
presented inside full-page 3x3 Main Figs. 2, 3, and 5 with zero duplication.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme_v7 import RES_DIR, apply_nature_style, save_and_audit

TXT_BLK = "#111827"
FS_L = 7.4
FS_M = 5.9
FS_S = 5.1

C_BLUE = "#0072B2"
C_BLUE_DK = "#004C78"
C_CORAL = "#C44536"
C_PURP = "#8B6BAF"
C_SLATE = "#94A3B8"


def _axes_mm(fig: plt.Figure, x: float, y_top: float, w: float, h: float, W: float, H: float) -> plt.Axes:
    return fig.add_axes([x / W, 1.0 - (y_top + h) / H, w / W, h / H])


def _style_open_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TXT_BLK); ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_color(TXT_BLK); ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(colors=TXT_BLK, width=0.60, length=2.2, labelsize=FS_S, pad=1.8)


def build_supp_fig1() -> None:
    s52 = json.loads((RES_DIR / "step52_q1_q7_q8_q10_audit.json").read_text(encoding="utf-8"))
    b2b = s52["b2b_t14c_bidirectional_285_pd"]

    W, H = 180.0, 74.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    p_rows = [
        ("1-pt EA",      "TierA_SingleSubj_EA",                    "#E2E8F0"),
        ("Cohort EA",    "TierB_Cohort_EA",                        C_CORAL),
        ("Unedited",     "TierA_Raw",                              C_SLATE),
        ("Cohort AdaBN", "TierB_Cohort_Recenter_AdaBN",            C_PURP),
        ("WaveEdit",     "TierA_WaveEdit_v4_ZS",                   C_BLUE),
        ("WE + AdaBN",   "TierB_WaveEdit_v4_plus_Recenter_AdaBN",  C_BLUE_DK),
    ]
    y = np.arange(len(p_rows))[::-1]

    panels = [
        ("a", "Forward PD transfer: Site A EC (n=136) → Site B EO (n=149)", 2.5,  b2b["Train_ds007526_EC__Test_ds004584_EO"]["arms"]),
        ("b", "Reverse PD transfer: Site B EO (n=149) → Site A EC (n=136)", 92.5, b2b["Train_ds004584_EO__Test_ds007526_EC"]["arms"]),
    ]

    for letter, title, x0, arms in panels:
        ax_t = _axes_mm(fig, x0, 2.0, 85.0, 6.0, W, H)
        ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1); ax_t.axis("off")
        ax_t.text(0.0, 0.85, letter, fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top")
        ax_t.text(0.036, 0.85, title, fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top")

        ax1 = _axes_mm(fig, x0 + 21.0, 10.5, 29.0, 54.0, W, H)
        ax1.barh(y, [arms[k]["mean10_brier"] for _, k, _ in p_rows], height=0.56,
                 color=[c for _, _, c in p_rows], edgecolor=TXT_BLK, lw=0.48, zorder=3)
        for i, (_, k, _) in enumerate(p_rows):
            v = arms[k]["mean10_brier"]
            ax1.text(v + 0.006, y[i], f"{v:.3f}", fontsize=FS_S, fontweight="bold" if i >= 4 else "normal", color=TXT_BLK, va="center")
        ax1.set_yticks(y); ax1.set_yticklabels([r[0] for r in p_rows], fontsize=FS_S, color=TXT_BLK); ax1.tick_params(axis="y", length=0, pad=2.0)
        ax1.set_xlim(0.0, 0.34); ax1.set_xticks([0.0, 0.1, 0.2, 0.3]); ax1.set_xlabel("Brier error (↓)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
        _style_open_ax(ax1)

        ax2 = _axes_mm(fig, x0 + 54.0, 10.5, 29.5, 54.0, W, H)
        ax2.barh(y, [arms[k]["mean10_auroc"] - 0.50 for _, k, _ in p_rows], left=0.50, height=0.56,
                 color=[c for _, _, c in p_rows], edgecolor=TXT_BLK, lw=0.48, zorder=3)
        for i, (_, k, _) in enumerate(p_rows):
            v = arms[k]["mean10_auroc"]
            ax2.text(v + 0.008, y[i], f"{v:.3f}", fontsize=FS_S, fontweight="bold" if i >= 4 else "normal", color=TXT_BLK, va="center")
        ax2.set_yticks(y); ax2.set_yticklabels([]); ax2.tick_params(axis="y", length=0)
        ax2.set_xlim(0.50, 0.81); ax2.set_xticks([0.5, 0.6, 0.7, 0.8]); ax2.set_xlabel("10-model AUROC (↑)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
        _style_open_ax(ax2)

    save_and_audit(fig, "SuppFig1_cross_hospital_pd_bidirectional", dpi=600)


if __name__ == "__main__":
    apply_nature_style()
    build_supp_fig1()
