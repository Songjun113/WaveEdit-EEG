#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 2 (Scheme A — 100% Preserved User-Approved Core Panels + 3x3 High-Density npjDM Grid):
  180.0 x 184.0 mm full-page 9-panel layout (a-i), ~76% active data area.

  Row 1 [Five-year trait stability & out-of-sample single-state predictability]:
    a: Preserved 5-yr test-retest scatter of occipital α shift (n = 208; ICC = 0.76, r = 0.77)
    b: Preserved 5-yr test-retest ICC(A,1) across all 5 periodic & aperiodic spectral features
    c: Out-of-sample single-EO shift MSE reduction vs group average across 5 held-out cohorts (10.2%-25.1%)
  Row 2 [Unified 4-state spectral & foundation-model representation alignment]:
    d: Preserved real 1-40 Hz occipital PSD match (n = 260; WaveEdit lifts EO α peak onto Real EC)
    e: Preserved whole-scalp 16-ch spectral error cut across all 4 states (1 unified vs 4 separate)
    f: Preserved 5-FM embedding L2 distance cut across all 4 states (1 unified vs 4 separate)
  Row 3 [Non-additive 2x2 eye x fatigue interaction & zero-shot sequential compound repair]:
    g: Preserved 79 frequency-bin (δ, θ, α, β/γ) paired scatter (eye cos = 0.96 vs fatigue cos = 0.38)
    h: Preserved compound-shift brain-age drift change (10/10 models improved, P = 0.001)
    i: Compound-shift 10-model Sex AUROC (0.671 -> 0.707, +0.005 vs Eye-only, P = 0.0025)

Design discipline (locked with Figs. 1, 3, 4, 5):
  - 100% pure black text (#111827) across every text span
  - Strictly 3 base font sizes: FS_L = 7.4, FS_M = 5.9, FS_S = 5.1 pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme_v7 import RES_DIR, apply_nature_style, save_and_audit

SD_DIR = Path(__file__).resolve().parent.parent / "source_data"

TXT_BLK = "#111827"
FS_L = 7.4
FS_M = 5.9
FS_S = 5.1

C_BLUE = "#0072B2"
C_BLUE_LT = "#B8D8EB"
C_TEAL = "#4EA693"
C_CORAL = "#C44536"
C_SLATE = "#94A3B8"


def _axes_mm(fig: plt.Figure, x: float, y_top: float, w: float, h: float, W: float, H: float) -> plt.Axes:
    return fig.add_axes([x / W, 1.0 - (y_top + h) / H, w / W, h / H])


def _header_bar(fig: plt.Figure, x: float, y_top: float, w: float, letter: str, title: str, bg: str, W: float, H: float) -> None:
    ax = _axes_mm(fig, x, y_top, w, 4.3, W, H)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=bg, edgecolor="none", zorder=1))
    ax.text(0.014, 0.50, letter, fontsize=FS_L, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)
    off_x = 0.048 if w >= 70 else (0.065 if w >= 52 else 0.090)
    ax.text(0.014 + off_x, 0.50, title, fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)


def _style_open_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TXT_BLK); ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_color(TXT_BLK); ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(colors=TXT_BLK, width=0.60, length=2.2, labelsize=FS_S, pad=1.6)


def build_fig2() -> None:
    apply_nature_style()

    s48 = json.loads((RES_DIR / "step48_mechanistic_predictability_audit.json").read_text(encoding="utf-8"))
    s52 = json.loads((RES_DIR / "step52_q1_q7_q8_q10_audit.json").read_text(encoding="utf-8"))
    s54m = json.loads((RES_DIR / "step54a_multistate_upgrade.json").read_text(encoding="utf-8"))["multistate_upgrade"]
    z5y = np.load(SD_DIR / "fig2a_dortmund_5yr_208_real.npz")
    zpsd = np.load(SD_DIR / "fig2b_ext5_260_psd_real.npz")
    z2x2 = np.load(SD_DIR / "fig2c_dortmund_592_2x2_psd_real.npz")
    zwav = np.load(RES_DIR / "fig1_real_ext5_sample_v3.npz", allow_pickle=True)

    W, H = 180.0, 184.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    # =========================================================================
    # ROW 1 (y = 1.5 .. 60.5 mm): 5-yr Stability & Single-EO Predictability
    # =========================================================================
    _header_bar(fig, 2.0,   1.5, 56.5, "a", "Five-year occipital α shift",       "#E9EFF5", W, H)
    _header_bar(fig, 61.0,  1.5, 57.5, "b", "Five-year feature repeatability",   "#E9EFF5", W, H)
    _header_bar(fig, 121.0, 1.5, 57.0, "c", "Single-EO shift predictability",    "#E9EFF5", W, H)

    # --- Panel a (Preserved Year 0 vs Year 5 scatter, n = 208) ---
    ax_a = _axes_mm(fig, 11.5, 8.2, 46.0, 45.0, W, H)
    x5 = z5y["y0_ec_minus_eo_alpha"].astype(float)
    y5 = z5y["y5_ec_minus_eo_alpha"].astype(float)
    d5_icc = s52["b4_t23_longitudinal_icc_and_variance_decomp"]["dortmund_5yr_longitudinal"]["features_5yr_icc"]
    icc_a = d5_icc["occ_alpha_log"]["Reactivity_EO_minus_EC_5yr_retest"]["icc_a1"]
    r_a = d5_icc["occ_alpha_log"]["Reactivity_EO_minus_EC_5yr_retest"]["r"]

    lo, hi = -0.78, 1.30
    ax_a.axhline(0.0, color="#E2E8F0", lw=0.55, zorder=1); ax_a.axvline(0.0, color="#E2E8F0", lw=0.55, zorder=1)
    ax_a.plot([lo, hi], [lo, hi], color="#64748B", lw=0.80, ls="--", zorder=2)
    slope, intercept = np.polyfit(x5, y5, 1)
    xf = np.linspace(float(x5.min()), float(x5.max()), 50)
    ax_a.plot(xf, slope * xf + intercept, color=TXT_BLK, lw=1.00, zorder=4)
    ax_a.scatter(x5, y5, s=10.5, color=C_BLUE, alpha=0.58, edgecolors="white", linewidths=0.20, zorder=3)
    ax_a.annotate(
        "Year 5 = Year 0", xy=(-0.48, -0.48), xytext=(-0.12, -0.60),
        fontsize=FS_S, style="italic", color=TXT_BLK, ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55, shrinkA=1, shrinkB=1), zorder=5,
    )
    ax_a.text(-0.70, 1.21, f"ICC = {icc_a:.2f}\n" + r"$\mathit{r}$" + f" = {r_a:.2f}", fontsize=FS_S, fontweight="bold",
              color=TXT_BLK, ha="left", va="top", linespacing=1.18,
              bbox=dict(boxstyle="square,pad=0.14", fc="#FFFFFF", ec=TXT_BLK, lw=0.45), zorder=6)
    ax_a.set_xlim(lo, hi); ax_a.set_ylim(lo, hi)
    ax_a.set_xticks([-0.5, 0.0, 0.5, 1.0]); ax_a.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_a.set_xlabel("Year 0 α shift (EC − EO)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    ax_a.set_ylabel("Year 5 shift", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_a)

    # --- Panel b (Preserved 5-feature 5-yr ICC) ---
    feats = [
        ("Occ. α log",  "occ_alpha_log"),
        ("Spec. PC1",   "spec_pc1"),
        ("Per. α peak", "periodic_alpha_peak"),
        ("Aper. slope", "aper_exp"),
        ("Aper. offset","aper_off"),
    ]
    ax_b = _axes_mm(fig, 76.5, 8.2, 41.0, 45.0, W, H)
    yb = np.arange(len(feats))[::-1]
    for gx in (0.2, 0.4, 0.6, 0.8):
        ax_b.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ec_icc = [d5_icc[k]["EC_5yr_retest"]["icc_a1"] for _, k in feats]
    re_icc = [d5_icc[k]["Reactivity_EO_minus_EC_5yr_retest"]["icc_a1"] for _, k in feats]
    ax_b.barh(yb + 0.17, ec_icc, height=0.30, color=C_BLUE_LT, edgecolor=TXT_BLK, lw=0.42, zorder=3, label="EC base")
    ax_b.barh(yb - 0.17, re_icc, height=0.30, color=C_BLUE,    edgecolor=TXT_BLK, lw=0.42, zorder=3, label="EO−EC")
    for i, (ve, vr) in enumerate(zip(ec_icc, re_icc)):
        ax_b.text(ve + 0.02, yb[i] + 0.17, f"{ve:.2f}", fontsize=FS_S, color=TXT_BLK, va="center")
        ax_b.text(vr + 0.02, yb[i] - 0.17, f"{vr:.2f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
    leg_b = ax_b.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                        fontsize=FS_S, handlelength=0.9, borderpad=0.10, labelspacing=0.10)
    leg_b.get_frame().set_linewidth(0.40); leg_b.get_frame().set_boxstyle("square,pad=0.08")
    ax_b.set_yticks(yb); ax_b.set_yticklabels([f[0] for f in feats], fontsize=FS_S, color=TXT_BLK)
    ax_b.tick_params(axis="y", length=0, pad=2.0)
    ax_b.set_xlim(0.0, 1.08); ax_b.set_ylim(-0.55, 4.60); ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("5-yr test-retest ICC (A,1)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_b)

    # --- Panel c (5 held-out cohorts: single-EO shift predictability vs group average) ---
    ds_rows = [("ADHD", "ADHD"), ("MDD", "MDD"), ("External", "EXT5"), ("PD", "PD"), ("SCZ", "SCZ")]
    ax_c = _axes_mm(fig, 136.5, 8.2, 40.5, 45.0, W, H)
    yc = np.arange(len(ds_rows))[::-1]
    for gx in (5, 10, 15, 20, 25):
        ax_c.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    r_lin = [100.0 * s48["datasets"][k]["directions"]["EO_to_EC"]["zero_shot_external_shape720"]["M5_ScaleInv_LinearRidge_720D"]["r2_change"] for _, k in ds_rows]
    r_bio = [100.0 * s48["datasets"][k]["directions"]["EO_to_EC"]["zero_shot_external_shape720"]["M4b_Biophysical_14D_Response"]["r2_change"] for _, k in ds_rows]
    ax_c.barh(yc + 0.17, r_lin, height=0.30, color=C_BLUE, edgecolor=TXT_BLK, lw=0.42, zorder=3, label="Ridge 720D")
    ax_c.barh(yc - 0.17, r_bio, height=0.30, color=C_TEAL, edgecolor=TXT_BLK, lw=0.42, zorder=3, label="Biophys 14D")
    for i, (vl, vb) in enumerate(zip(r_lin, r_bio)):
        ax_c.text(vl + 0.5, yc[i] + 0.17, f"{vl:.1f}%", fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
        ax_c.text(vb + 0.5, yc[i] - 0.17, f"{vb:.1f}%", fontsize=FS_S, color=TXT_BLK, va="center")
    leg_c = ax_c.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                        fontsize=FS_S, handlelength=0.9, borderpad=0.10, labelspacing=0.10)
    leg_c.get_frame().set_linewidth(0.40); leg_c.get_frame().set_boxstyle("square,pad=0.08")
    ax_c.set_yticks(yc); ax_c.set_yticklabels([r[0] for r in ds_rows], fontsize=FS_S, color=TXT_BLK)
    ax_c.tick_params(axis="y", length=0, pad=2.0)
    ax_c.set_xlim(0.0, 32.0); ax_c.set_ylim(-0.55, 4.60); ax_c.set_xticks([0, 10, 20, 30])
    ax_c.set_xlabel("MSE cut vs group shift (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_c)

    # =========================================================================
    # ROW 2 (y = 62.5 .. 121.0 mm): Real Waveform + Stage-2 Realism, PSD Match & Unified 4-State Alignment
    # =========================================================================
    _header_bar(fig, 2.0,   62.5, 63.0, "d", "Edited waveform & temporal realism",  "#EAF3F0", W, H)
    _header_bar(fig, 67.0,  62.5, 47.0, "e", "Occipital PSD alignment",             "#EAF3F0", W, H)
    _header_bar(fig, 116.0, 62.5, 62.0, "f", "Unified four-state alignment",        "#EAF3F0", W, H)

    # --- Panel d (NEW: Real external human EEG before/after WaveEdit + Stage-1 FIR vs Stage-2 Flow realism) ---
    ax_dw = _axes_mm(fig, 10.0, 68.5, 54.0, 24.5, W, H)
    fs_w = float(zwav["fs"])
    t_w = np.arange(400) / fs_w  # 2.0 s unseen external patient trace
    eo_fp = zwav["eo_fp1"][:400].astype(float)
    we_fp = zwav["we_fp1"][:400].astype(float)
    eo_o1 = zwav["eo_o1"][:400].astype(float)
    we_o1 = zwav["we_o1"][:400].astype(float)
    # Normalize each channel to visual track offset while preserving relative raw-vs-edited microvolt scaling
    sc_fp = max(float(np.abs(eo_fp).max()), 1.0)
    sc_o1 = max(float(np.abs(eo_o1).max()), float(np.abs(we_o1).max()), 1.0)
    ax_dw.axhline(1.05, color="#F1F5F9", lw=0.6, zorder=1)
    ax_dw.axhline(-0.85, color="#F1F5F9", lw=0.6, zorder=1)
    ax_dw.plot(t_w, 1.05 + 0.82 * (eo_fp / sc_fp), color=C_CORAL, lw=0.72, alpha=0.85, label="Raw EO", zorder=3)
    ax_dw.plot(t_w, 1.05 + 0.82 * (we_fp / sc_fp), color=C_BLUE, lw=0.95, label="WaveEdit", zorder=4)
    ax_dw.plot(t_w, -0.85 + 0.62 * (eo_o1 / sc_o1), color=C_CORAL, lw=0.68, alpha=0.75, zorder=3)
    ax_dw.plot(t_w, -0.85 + 0.62 * (we_o1 / sc_o1), color=C_BLUE, lw=0.95, zorder=4)
    ax_dw.text(0.03, 2.15, "Fp1: blink suppressed", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="top")
    ax_dw.text(0.03, -0.05, "O1: α rhythm shaped", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="top")
    # Crisp 50 uV physical scale bar in clean white space between Fp1 & O1 on right margin
    sb_h = 0.82 * (50.0 / sc_fp)
    ax_dw.plot([1.96, 1.96], [0.15, 0.15 + sb_h], color=TXT_BLK, lw=0.9, zorder=5)
    ax_dw.text(1.92, 0.15 + sb_h * 0.5, "50 μV", fontsize=FS_S, color=TXT_BLK, ha="right", va="center")
    leg_dw = ax_dw.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                          fontsize=FS_S, handlelength=1.0, handletextpad=0.25, columnspacing=0.5, borderpad=0.08)
    leg_dw.get_frame().set_linewidth(0.40); leg_dw.get_frame().set_boxstyle("square,pad=0.06")
    ax_dw.set_xlim(0.0, 2.02); ax_dw.set_ylim(-1.62, 2.28)
    ax_dw.set_xticks([0.0, 1.0, 2.0]); ax_dw.set_xticklabels(["0", "1", "2 s"], fontsize=FS_S, color=TXT_BLK)
    ax_dw.set_yticks([-0.85, 1.05]); ax_dw.set_yticklabels(["O1", "Fp1"], fontsize=FS_S, fontweight="bold", color=TXT_BLK)
    ax_dw.tick_params(axis="y", length=0, pad=2.0)
    _style_open_ax(ax_dw)

    # Bottom sub-panels of d: Linear FIR vs WaveEdit temporal realism (Envelope CV & Kurtosis)
    pmc = s52["b1_t14a_2x2_spectral_envelope_ablation"]["physical_manipulation_check"]
    m_keys = [("Raw\nEO", "Raw_EO", C_CORAL), ("Linear\nFIR", "M4b_ZeroFIR_Orig", C_SLATE), ("WaveEdit", "v4_Spec_v4Env", C_BLUE)]
    ax_d1 = _axes_mm(fig, 10.0, 99.0, 24.0, 15.2, W, H)
    ax_d2 = _axes_mm(fig, 40.0, 99.0, 24.0, 15.2, W, H)
    x_pm = np.arange(3)
    # Left: Envelope CV (target Real EC = 0.253)
    cv_vals = [float(pmc[k]["cv64_mean"]) for _, k, _ in m_keys]
    cv_ec = float(pmc["Oracle_EC"]["cv64_mean"])
    ax_d1.axhline(cv_ec, color=C_TEAL, lw=1.0, ls="--", zorder=4)
    ax_d1.bar(x_pm, cv_vals, width=0.58, color=[c for _, _, c in m_keys], edgecolor=TXT_BLK, lw=0.45, zorder=3)
    for i, v in enumerate(cv_vals):
        ax_d1.text(x_pm[i], v + 0.015, f"{v:.2f}", fontsize=FS_S, fontweight="bold" if i == 2 else "normal", color=TXT_BLK, ha="center", va="bottom")
    ax_d1.text(2.45, 0.435, f"Real EC {cv_ec:.2f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="top")
    ax_d1.set_xticks(x_pm); ax_d1.set_xticklabels([m[0] for m in m_keys], fontsize=FS_S, color=TXT_BLK)
    ax_d1.set_xlim(-0.55, 2.55); ax_d1.set_ylim(0.0, 0.46); ax_d1.set_yticks([0.0, 0.2, 0.4])
    ax_d1.set_ylabel("Env. CV", fontsize=FS_S, color=TXT_BLK, labelpad=1.0)
    _style_open_ax(ax_d1)

    # Right: Temporal kurtosis (target Real EC = 0.042; FIR over-smooths to -0.124)
    ku_vals = [float(pmc[k]["kurt_median"]) for _, k, _ in m_keys]
    ku_ec = float(pmc["Oracle_EC"]["kurt_median"])
    ax_d2.axhline(0.0, color="#CBD5E1", lw=0.5, zorder=1)
    ax_d2.axhline(ku_ec, color=C_TEAL, lw=1.0, ls="--", zorder=4)
    ax_d2.bar(x_pm, ku_vals, width=0.58, color=[c for _, _, c in m_keys], edgecolor=TXT_BLK, lw=0.45, zorder=3)
    for i, v in enumerate(ku_vals):
        va_s = "bottom" if v >= 0 else "top"
        dy = 0.025 if v >= 0 else -0.025
        ax_d2.text(x_pm[i], v + dy, f"{v:+.2f}".replace("-", "−"), fontsize=FS_S, fontweight="bold" if i == 2 else "normal",
                   color=TXT_BLK, ha="center", va=va_s)
    ax_d2.text(2.45, 0.50, f"Real EC {ku_ec:.2f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="top")
    ax_d2.set_xticks(x_pm); ax_d2.set_xticklabels([m[0] for m in m_keys], fontsize=FS_S, color=TXT_BLK)
    ax_d2.set_xlim(-0.55, 2.55); ax_d2.set_ylim(-0.26, 0.55); ax_d2.set_yticks([-0.2, 0.0, 0.2, 0.4])
    ax_d2.set_ylabel("Kurtosis", fontsize=FS_S, color=TXT_BLK, labelpad=0.8)
    _style_open_ax(ax_d2)

    # --- Panel e (Preserved real 1-40 Hz occipital PSD match, n = 260) ---
    ax_e = _axes_mm(fig, 76.0, 69.2, 37.5, 45.0, W, H)
    freqs = zpsd["freqs"].astype(float)
    eo_m, eo_s = zpsd["eo_mean"].astype(float), zpsd["eo_sem"].astype(float)
    ed_m, ed_s = zpsd["ed_mean"].astype(float), zpsd["ed_sem"].astype(float)
    ec_m, ec_s = zpsd["ec_mean"].astype(float), zpsd["ec_sem"].astype(float)
    ax_e.axvspan(8.0, 12.0, color="#EEF2F6", zorder=1)
    ax_e.text(10.0, 15.8, "α", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="top", zorder=5)
    for gy in (-10, 0, 10):
        ax_e.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_e.fill_between(freqs, eo_m - eo_s, eo_m + eo_s, color="#94A3B8", alpha=0.22, lw=0, zorder=2)
    ax_e.fill_between(freqs, ec_m - ec_s, ec_m + ec_s, color=C_TEAL, alpha=0.20, lw=0, zorder=2)
    ax_e.fill_between(freqs, ed_m - ed_s, ed_m + ed_s, color=C_BLUE, alpha=0.18, lw=0, zorder=2)
    ax_e.plot(freqs, eo_m, color="#64748B", lw=1.10, ls="--", label="Unedited EO", zorder=3)
    ax_e.plot(freqs, ec_m, color=C_TEAL, lw=1.65, label="Real EC", zorder=4)
    ax_e.plot(freqs, ed_m, color=C_BLUE, lw=1.25, label="WaveEdit", zorder=5)
    leg_e = ax_e.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                        fontsize=FS_S, handlelength=1.2, handletextpad=0.25, borderpad=0.12, labelspacing=0.12)
    leg_e.get_frame().set_linewidth(0.40); leg_e.get_frame().set_boxstyle("square,pad=0.06")
    ax_e.set_xlim(1.0, 40.0); ax_e.set_ylim(-11.5, 16.5)
    ax_e.set_xticks([1, 10, 20, 30, 40]); ax_e.set_yticks([-10, 0, 10])
    ax_e.set_xlabel("Frequency (Hz)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    ax_e.set_ylabel("Occipital PSD (dB)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_e)

    # --- Panel f (Shared-y paired 4-state alignment: Whole-scalp spectral cut | 5-FM L2 cut) ---
    rep_eye = s54m["partA_ext5_external_eye_no4902"]["representation_ext5"]["arms"]
    rep_fat = s54m["partB_dortmund_fatigue_ec_vs_separate"]["representation"]["arms"]
    rep_sd_ec = s54m["partB_sleep_ds004902_vs_separate"]["fixed_EC_representation"]["arms"]
    rep_task = s54m["partB_task_mumtaz_vs_separate"]["representation"]["arms"]

    def _spec_red(arms: dict, arm_key: str) -> float:
        return 100.0 * (float(arms["Raw_Src"]["z720_mae"]) - float(arms[arm_key]["z720_mae"])) / float(arms["Raw_Src"]["z720_mae"])

    rows_4s = [
        ("Eye → EC",     _spec_red(rep_eye, "WaveEdit_v4_Locked"),       _spec_red(rep_eye, "WaveEdit_MultiState_Full"),
         rep_eye["WaveEdit_v4_Locked"]["fm5_l2_red_pct_vs_raw"],         rep_eye["WaveEdit_MultiState_Full"]["fm5_l2_red_pct_vs_raw"]),
        ("Sleep → EC",   _spec_red(rep_sd_ec, "Separate_WaveEdit_Full"), _spec_red(rep_sd_ec, "WaveEdit_MultiState_Full"),
         rep_sd_ec["Separate_WaveEdit_Full"]["fm5_l2_red_pct_vs_raw"],   rep_sd_ec["WaveEdit_MultiState_Full"]["fm5_l2_red_pct_vs_raw"]),
        ("Fatigue → EC", _spec_red(rep_fat, "Separate_WaveEdit_Full"),   _spec_red(rep_fat, "WaveEdit_MultiState_Full"),
         rep_fat["Separate_WaveEdit_Full"]["fm5_l2_red_pct_vs_raw"],     rep_fat["WaveEdit_MultiState_Full"]["fm5_l2_red_pct_vs_raw"]),
        ("Task → EO",    _spec_red(rep_task, "Separate_WaveEdit_Full"),  _spec_red(rep_task, "WaveEdit_MultiState_Full"),
         rep_task["Separate_WaveEdit_Full"]["fm5_l2_red_pct_vs_raw"],    rep_task["WaveEdit_MultiState_Full"]["fm5_l2_red_pct_vs_raw"]),
    ]
    yf = np.arange(len(rows_4s))[::-1]
    ax_f1 = _axes_mm(fig, 130.5, 72.2, 22.0, 42.0, W, H)
    ax_f2 = _axes_mm(fig, 155.5, 72.2, 22.0, 42.0, W, H)

    # Shared compact top legend above f1 & f2 (consistent grouped-bar grammar in both subpanels)
    ax_f1.add_patch(Rectangle((0.02, 1.035), 0.14, 0.055, transform=ax_f1.transAxes, facecolor=C_BLUE, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
    ax_f1.text(0.20, 1.062, "1 unified", transform=ax_f1.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_f1.add_patch(Rectangle((0.92, 1.035), 0.14, 0.055, transform=ax_f1.transAxes, facecolor="#E2E8F0", edgecolor=TXT_BLK, lw=0.45, clip_on=False))
    ax_f1.text(1.10, 1.062, "4 separate", transform=ax_f1.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)

    # f1: Whole-scalp spectral error cut (%) — paired bars matching f2 (positive cut %, zero sign mismatch)
    for gx in (10, 20):
        ax_f1.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_f1.barh(yf + 0.17, [r[1] for r in rows_4s], height=0.30, color="#E2E8F0", edgecolor=TXT_BLK, lw=0.42, zorder=3)
    ax_f1.barh(yf - 0.17, [r[2] for r in rows_4s], height=0.30, color=C_BLUE,    edgecolor=TXT_BLK, lw=0.42, zorder=3)
    for i, (_, sep_v, uni_v, _, _) in enumerate(rows_4s):
        ax_f1.text(sep_v + 0.6, yf[i] + 0.17, f"{sep_v:.1f}%", fontsize=FS_S, color=TXT_BLK, va="center")
        ax_f1.text(uni_v + 0.6, yf[i] - 0.17, f"{uni_v:.1f}%", fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
    ax_f1.set_yticks(yf); ax_f1.set_yticklabels([r[0] for r in rows_4s], fontsize=FS_S, color=TXT_BLK)
    ax_f1.tick_params(axis="y", length=0, pad=1.8)
    ax_f1.set_xlim(0.0, 31.5); ax_f1.set_ylim(-0.55, 3.55); ax_f1.set_xticks([0, 10, 20])
    ax_f1.set_xlabel("Spectral cut (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_f1)

    # f2: 5-FM embedding L2 cut (%) sharing identical y-order
    for gx in (4, 8):
        ax_f2.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_f2.barh(yf + 0.17, [r[3] for r in rows_4s], height=0.30, color="#E2E8F0", edgecolor=TXT_BLK, lw=0.42, zorder=3)
    ax_f2.barh(yf - 0.17, [r[4] for r in rows_4s], height=0.30, color=C_BLUE,    edgecolor=TXT_BLK, lw=0.42, zorder=3)
    for i, (_, _, _, sv, uv) in enumerate(rows_4s):
        # Conventional round-half-up (6.55 -> 6.6% matching manuscript text)
        ax_f2.text(sv + 0.25, yf[i] + 0.17, f"{sv + 1e-6:.1f}%", fontsize=FS_S, color=TXT_BLK, va="center")
        ax_f2.text(uv + 0.25, yf[i] - 0.17, f"{uv + 1e-6:.1f}%", fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
    ax_f2.set_yticks(yf); ax_f2.set_yticklabels([])
    ax_f2.tick_params(axis="y", length=0)
    ax_f2.set_xlim(0.0, 12.2); ax_f2.set_ylim(-0.55, 3.55); ax_f2.set_xticks([0, 4, 8])
    ax_f2.set_xlabel("5-FM L2 cut (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_f2)

    # =========================================================================
    # ROW 3 (y = 123.0 .. 182.5 mm): Non-Additive 2x2 Interaction & Zero-Shot Sequential Repair
    # =========================================================================
    _header_bar(fig, 2.0,   123.0, 79.0, "g", "Eye-state dependence of fatigue shifts", "#F1EEF6", W, H)
    _header_bar(fig, 83.5,  123.0, 53.5, "h", "Compound brain-age drift",               "#F1EEF6", W, H)
    _header_bar(fig, 139.5, 123.0, 38.5, "i", "Compound sex AUROC",                     "#F1EEF6", W, H)

    # --- Panel g (Preserved user-approved 79 frequency-bin paired scatter, δ/θ/α/βγ) ---
    inter = s54m["partB_dortmund_2x2_spectral_interaction"]
    f2c = z2x2["freqs"].astype(float)
    ep_a = z2x2["eye_pre_all_m"].astype(float); ep_a = ep_a - ep_a.mean()
    epo_a = z2x2["eye_post_all_m"].astype(float); epo_a = epo_a - epo_a.mean()
    feo_a = z2x2["fat_eo_all_m"].astype(float); feo_a = feo_a - feo_a.mean()
    fec_a = z2x2["fat_ec_all_m"].astype(float); fec_a = fec_a - fec_a.mean()

    m_bg = f2c > 12.0; m_de = (f2c >= 1.0) & (f2c <= 4.0); m_th = (f2c > 4.0) & (f2c < 8.0); m_al = (f2c >= 8.0) & (f2c <= 12.0)
    C_DE, C_TH, C_AL, C_BG = "#B44C3E", "#C98A2E", "#3D9985", "#94ADC2"

    ax_g_leg = _axes_mm(fig, 2.0, 128.0, 79.0, 4.0, W, H)
    ax_g_leg.set_xlim(0, 1); ax_g_leg.set_ylim(0, 1); ax_g_leg.axis("off")
    for lx, lcol, ltxt in [(0.05, C_DE, "δ (1–4 Hz)"), (0.27, C_TH, "θ (4–8 Hz)"), (0.50, C_AL, "α (8–12 Hz)"), (0.74, C_BG, "β/γ (13–40 Hz)")]:
        ax_g_leg.scatter([lx], [0.5], s=13, facecolor=lcol, edgecolor=TXT_BLK if lcol != C_BG else "white", lw=0.32)
        ax_g_leg.text(lx + 0.022, 0.5, ltxt, fontsize=FS_S, color=TXT_BLK, ha="left", va="center")

    ax_g1 = _axes_mm(fig, 11.5, 136.5, 29.0, 38.5, W, H)
    ax_g1.set_title("Closing eyes (EC − EO)", fontsize=FS_S, fontweight="bold", color=TXT_BLK, pad=2.5)
    lo1, hi1 = -4.9, 5.5
    ax_g1.axhline(0.0, color="#E2E8F0", lw=0.45, zorder=1); ax_g1.axvline(0.0, color="#E2E8F0", lw=0.45, zorder=1)
    ax_g1.plot([lo1, hi1], [lo1, hi1], color="#64748B", lw=0.75, ls="--", zorder=2)
    s1, b1_i = np.polyfit(ep_a, epo_a, 1)
    x1f = np.linspace(float(ep_a.min()), float(ep_a.max()), 40)
    ax_g1.plot(x1f, s1 * x1f + b1_i, color=TXT_BLK, lw=0.95, zorder=3)
    ax_g1.scatter(ep_a[m_bg], epo_a[m_bg], s=9, color=C_BG, alpha=0.65, edgecolors="white", linewidths=0.18, zorder=4)
    ax_g1.scatter(ep_a[m_de], epo_a[m_de], s=13, color=C_DE, alpha=0.92, edgecolors=TXT_BLK, linewidths=0.28, zorder=5)
    ax_g1.scatter(ep_a[m_th], epo_a[m_th], s=13, color=C_TH, alpha=0.92, edgecolors=TXT_BLK, linewidths=0.28, zorder=5)
    ax_g1.scatter(ep_a[m_al], epo_a[m_al], s=14, color=C_AL, alpha=0.95, edgecolors=TXT_BLK, linewidths=0.30, zorder=6)
    ax_g1.text(3.6, 2.0, "α", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    ax_g1.text(-2.7, -4.3, "δ", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    ax_g1.text(4.8, -4.4, "slope = 1.1", fontsize=FS_S, style="italic", color=TXT_BLK, ha="right", va="bottom")
    ax_g1.text(-4.15, 4.90, f"cos = {inter['cos_eye_pre_vs_post']:.2f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK,
               ha="left", va="top", bbox=dict(boxstyle="square,pad=0.14", fc="#FFFFFF", ec=TXT_BLK, lw=0.40), zorder=7)
    ax_g1.set_xlim(lo1, hi1); ax_g1.set_ylim(lo1, hi1); ax_g1.set_xticks([-4, 0, 4]); ax_g1.set_yticks([-4, 0, 4])
    ax_g1.set_xlabel("Rested (dB)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    ax_g1.set_ylabel("Fatigued (dB)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_g1)

    ax_g2 = _axes_mm(fig, 50.0, 136.5, 29.0, 38.5, W, H)
    ax_g2.set_title("2-h fatigue (Post − Pre)", fontsize=FS_S, fontweight="bold", color=TXT_BLK, pad=2.5)
    lo2, hi2 = -0.82, 1.15
    ax_g2.axhline(0.0, color="#E2E8F0", lw=0.45, zorder=1); ax_g2.axvline(0.0, color="#E2E8F0", lw=0.45, zorder=1)
    ax_g2.plot([lo2, hi2], [lo2, hi2], color="#64748B", lw=0.75, ls="--", zorder=2)
    s2, b2_i = np.polyfit(feo_a, fec_a, 1)
    x2f = np.linspace(float(feo_a.min()), float(feo_a.max()), 40)
    ax_g2.plot(x2f, s2 * x2f + b2_i, color=TXT_BLK, lw=0.95, zorder=3)
    ax_g2.scatter(feo_a[m_bg], fec_a[m_bg], s=9, color=C_BG, alpha=0.65, edgecolors="white", linewidths=0.18, zorder=4)
    ax_g2.scatter(feo_a[m_de], fec_a[m_de], s=13, color=C_DE, alpha=0.92, edgecolors=TXT_BLK, linewidths=0.28, zorder=5)
    ax_g2.scatter(feo_a[m_th], fec_a[m_th], s=13, color=C_TH, alpha=0.92, edgecolors=TXT_BLK, linewidths=0.28, zorder=5)
    ax_g2.scatter(feo_a[m_al], fec_a[m_al], s=14, color=C_AL, alpha=0.95, edgecolors=TXT_BLK, linewidths=0.30, zorder=6)
    ax_g2.text(-0.74, 0.62, "θ/α\n↑ EC", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", linespacing=1.05)
    ax_g2.text(0.78, -0.22, "δ ↑ EO", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center")
    ax_g2.text(1.06, -0.74, "slope = 0.15", fontsize=FS_S, style="italic", color=TXT_BLK, ha="right", va="bottom")
    ax_g2.text(-0.69, 1.04, f"cos = {inter['cos_fatigue_ec_vs_eo']:.2f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK,
               ha="left", va="top", bbox=dict(boxstyle="square,pad=0.14", fc="#FFFFFF", ec=TXT_BLK, lw=0.40), zorder=7)
    ax_g2.set_xlim(lo2, hi2); ax_g2.set_ylim(lo2, hi2); ax_g2.set_xticks([-0.5, 0.0, 0.5, 1.0]); ax_g2.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_g2.set_xlabel("In EO (dB)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    ax_g2.set_ylabel("In EC (dB)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_g2)

    # --- Panel h (Preserved compound-shift brain-age drift grouped bars) ---
    comp = s54m["partB_compound_PostEO_to_PreEC_zeroshot_composition"]
    ba_arms = comp["ldo3_brain_age_10dec"]["arms"]
    ba_c = comp["ldo3_brain_age_10dec"]["contrasts"]["Seq_Eye_then_Fatigue_minus_Eye_Only"]["all10_drift_vs_oracle"]
    fam_specs = [("5 FMs", "mean5_fm_drift_vs_oracle"), ("2 CNNs", "mean2_cnn_drift_vs_oracle"),
                 ("3 Spec", "mean3_trad_drift_vs_oracle"), ("All 10", "mean10_drift_vs_oracle")]
    d_add = [ba_arms["Unified_Compound_Full"][k] - ba_arms["Eye_Only"][k] for _, k in fam_specs]
    d_seq = [ba_arms["Seq_Eye_then_Fatigue"][k] - ba_arms["Eye_Only"][k] for _, k in fam_specs]

    ax_h = _axes_mm(fig, 92.5, 130.5, 43.5, 44.5, W, H)
    for gy in (-0.4, -0.2, 0.2, 0.4):
        ax_h.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_h.axhline(0.0, color=TXT_BLK, lw=0.75, zorder=3)
    xh = np.array([0.0, 1.0, 2.0, 3.05]); bw = 0.36
    ax_h.bar(xh - bw * 0.52, d_add, width=bw, color=C_CORAL, edgecolor=TXT_BLK, lw=0.48, zorder=4, label="Additive")
    ax_h.bar(xh + bw * 0.52, d_seq, width=bw, color=C_BLUE,  edgecolor=TXT_BLK, lw=0.48, zorder=4, label="Sequential")
    for i, (va, vs) in enumerate(zip(d_add, d_seq)):
        ax_h.text(xh[i] - bw * 0.52, va + (0.018 if va >= 0 else -0.018),
                  f"+{va:.2f}" if va >= 0 else f"−{abs(va):.2f}", fontsize=FS_S, color=TXT_BLK,
                  ha="center", va="bottom" if va >= 0 else "top")
        ax_h.text(xh[i] + bw * 0.52, vs - 0.018, f"−{abs(vs):.2f}" + ("**" if i == 3 else ""), fontsize=FS_S, fontweight="bold",
                  color=TXT_BLK, ha="center", va="top")
    leg_h = ax_h.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                        fontsize=FS_S, handlelength=0.9, borderpad=0.10, labelspacing=0.10)
    leg_h.get_frame().set_linewidth(0.40); leg_h.get_frame().set_boxstyle("square,pad=0.08")
    ax_h.set_xlim(-0.55, 3.60); ax_h.set_ylim(-0.45, 0.52)
    ax_h.set_xticks(xh); ax_h.set_xticklabels([f[0] for f in fam_specs], fontsize=FS_S, color=TXT_BLK)
    ax_h.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4]); ax_h.set_yticklabels(["−0.4", "−0.2", "0", "+0.2", "+0.4"], fontsize=FS_S, color=TXT_BLK)
    ax_h.set_ylabel("Drift change vs Eye-only (yr)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_h)

    # --- Panel i (Compound-shift 10-model Sex AUROC, n = 592) ---
    sx = comp["ldo3_sex_10dec"]
    sx_arms = sx["arms"]
    sx_c = sx["contrasts"]["Seq_Eye_then_Fatigue_minus_Eye_Only"]["all10_auroc"]
    s_rows = [
        ("Raw\nEO",   "Raw_Src",               C_SLATE),
        ("Eye\nonly", "Eye_Only",              C_BLUE_LT),
        ("Add.\nedit","Unified_Compound_Full", C_CORAL),
        ("Seq.\nedit","Seq_Eye_then_Fatigue",  C_BLUE),
    ]
    ax_i = _axes_mm(fig, 148.0, 130.5, 29.0, 44.5, W, H)
    xi = np.arange(len(s_rows))
    vals = [sx_arms[k]["mean10_auroc"] for _, k, _ in s_rows]
    real_ec = sx_arms["Oracle_Tgt"]["mean10_auroc"]
    for gy in (0.66, 0.68, 0.70, 0.72, 0.74):
        ax_i.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_i.axhline(real_ec, color=C_TEAL, lw=0.95, ls="--", zorder=2)
    ax_i.text(0.0, real_ec + 0.002, f"Real EC {real_ec:.3f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="bottom")
    ax_i.bar(xi, [v - 0.64 for v in vals], bottom=0.64, width=0.56, color=[r[2] for r in s_rows], edgecolor=TXT_BLK, lw=0.48, zorder=3)
    for j, v in enumerate(vals):
        ax_i.text(xi[j], v + 0.002, f"{v:.3f}", fontsize=FS_S, fontweight="bold" if j == 3 else "normal", color=TXT_BLK, ha="center", va="bottom")
    ax_i.plot([1, 1, 3, 3], [0.715, 0.719, 0.719, 0.715], color=TXT_BLK, lw=0.55, zorder=5)
    ax_i.text(2.0, 0.7195, "**", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="bottom")
    ax_i.set_xticks(xi); ax_i.set_xticklabels([r[0] for r in s_rows], fontsize=FS_S, color=TXT_BLK)
    ax_i.set_ylim(0.64, 0.752); ax_i.set_yticks([0.66, 0.70, 0.74])
    ax_i.set_ylabel("Sex AUROC (↑)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_i)

    save_and_audit(fig, "Fig2_learnability_multistate", dpi=600)


if __name__ == "__main__":
    build_fig2()
