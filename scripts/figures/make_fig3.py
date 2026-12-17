#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 3 (Scheme A — 100% Preserved User-Approved Core Panels + 3x3 High-Density npjDM Grid):
  180.0 x 184.0 mm full-page 9-panel layout (a-i), ~76% active data area.

  Row 1 [External 5-site brain-age transfer (n = 260, 10 decoders)]:
    a: Preserved 10-decoder ΔMAE horizontal bars (WaveEdit blue, Real EC diamond, 1-pt EA circle)
    b: Preserved zero-based MAE reduction vs 3 multi-state retraining budgets (+1.92 vs max +1.12 yr)
    c: 5 frozen foundation models vs all-10 external EO MAE breakdown
  Row 2 [Full 60-cell audit matrix, native-EC dilution check & within-subject stability]:
    d: Full 10-decoder x 6-method signed ΔMAE heatmap matrix (66 cells incl. Mean row)
    e: Native EC zero-dilution check (4 arms x 10 decoders boxplots + colored family dots, P >= 0.21)
    f: Within-subject EO-EC drift vs test-retest ICC dual-metric error-bar scatter
  Row 3 [Cross-hospital Parkinson's transfer & out-of-state generalization (fatigue & sleep loss)]:
    g: Preserved cross-hospital PD transfer (Site A EC -> Site B EO; Brier -0.019, P = 0.0025 + AUROC)
    h: Preserved unseen 2-h cognitive fatigue forest plot (n = 592; WaveEdit P <= 0.002 vs retraining)
    i: External sleep-deprivation closed-eyes false-EO mimicry cut (n = 36, -14.4 pp)

Design discipline (locked with Figs. 1, 2, 4, 5):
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

TXT_BLK = "#111827"
FS_L = 7.4
FS_M = 5.9
FS_S = 5.1

C_BLUE = "#0072B2"
C_BLUE_DK = "#004C78"
C_BLUE_LT = "#B8D8EB"
C_TEAL = "#4EA693"
C_TEAL_LT = "#CBE8E0"
C_CORAL = "#C44536"
C_PURP = "#8B6BAF"
C_PURP_LT = "#D2C4E3"
C_AMB = "#C9923B"
C_SLATE = "#94A3B8"


def _axes_mm(fig: plt.Figure, x: float, y_top: float, w: float, h: float, W: float, H: float) -> plt.Axes:
    return fig.add_axes([x / W, 1.0 - (y_top + h) / H, w / W, h / H])


def _header_bar(fig: plt.Figure, x: float, y_top: float, w: float, letter: str, title: str, bg: str, W: float, H: float) -> None:
    ax = _axes_mm(fig, x, y_top, w, 4.3, W, H)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=bg, edgecolor="none", zorder=1))
    ax.text(0.014, 0.50, letter, fontsize=FS_L, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)
    off_x = 0.045 if w >= 75 else (0.062 if w >= 55 else 0.080)
    ax.text(0.014 + off_x, 0.50, title, fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)


def _style_open_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TXT_BLK); ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_color(TXT_BLK); ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(colors=TXT_BLK, width=0.60, length=2.2, labelsize=FS_S, pad=1.6)


def _fam_color(m: str) -> str:
    if m.startswith("frozen_"):
        return C_BLUE
    if m in ("EEGNet", "ShallowConvNet"):
        return C_TEAL
    return C_AMB


def build_fig3() -> None:
    apply_nature_style()

    s52 = json.loads((RES_DIR / "step52_q1_q7_q8_q10_audit.json").read_text(encoding="utf-8"))
    s56 = json.loads((RES_DIR / "step56_unified_single_truth_alignment.json").read_text(encoding="utf-8"))
    s57 = json.loads((RES_DIR / "step57_sol_remediation_and_protgate.json").read_text(encoding="utf-8"))
    arms_u = s56["unified_ext5_panel"]["arms"]
    arms_57_all = s57["ext5_sol_remediation"]["all10_by_stratum"]["all_n260"]
    arms_57_nfm = s57["ext5_sol_remediation"]["nonfm5_by_stratum"]["all_n260"]
    s54b3 = json.loads((RES_DIR / "step54b_b3_unseen_fatigue.json").read_text(encoding="utf-8"))["b3_unseen_fatigue"]
    s54m = json.loads((RES_DIR / "step54a_multistate_upgrade.json").read_text(encoding="utf-8"))["multistate_upgrade"]

    W, H = 180.0, 184.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    order_m = [
        ("EEGPT", "frozen_eegpt"), ("LaBraM", "frozen_labram"), ("BIOT", "frozen_biot"),
        ("CBraMod", "frozen_cbramod"), ("NeuroRVQ", "frozen_neurorvq"),
        ("EEGNet", "EEGNet"), ("ShallowConvNet", "ShallowConvNet"),
        ("Broadband PSD", "welch_165d"), ("Scale-inv. PSD", "welch_si85d"), ("Riemannian SPD", "riemannian_spd"),
    ]
    m_keys = [k for _, k in order_m]

    # =========================================================================
    # ROW 1 (y = 1.5 .. 62.5 mm): Preserved 3a | Preserved 3b | 5-FM vs All-10 Breakdown
    # =========================================================================
    _header_bar(fig, 2.0,   1.5, 63.0, "a", "Brain-age ΔMAE by decoder (n = 260)", "#E9EFF5", W, H)
    _header_bar(fig, 67.5,  1.5, 56.5, "b", "WaveEdit-EEG vs pooled retraining", "#E9EFF5", W, H)
    _header_bar(fig, 126.5, 1.5, 51.5, "c", "EO MAE: All 10 vs 5 non-FM",         "#E9EFF5", W, H)

    # --- Panel a (Unified single-truth 10-decoder bars + Real EC diamonds + 1-pt EA circles) ---
    raw_mae = arms_u["Raw_EO"]["per_model_mae"]
    we_mae = arms_u["Full_WaveEdit_v4_EO"]["per_model_mae"]
    ea_mae = arms_u["SingleSubj_EA_EO"]["per_model_mae"]
    ec_mae = arms_u["Oracle_SingleEC_on_EC"]["per_model_mae"]

    ya = np.arange(len(order_m))[::-1]
    d_we = [we_mae[m] - raw_mae[m] for m in m_keys]
    d_ea = [ea_mae[m] - raw_mae[m] for m in m_keys]
    d_ec = [ec_mae[m] - raw_mae[m] for m in m_keys]

    ax_a = _axes_mm(fig, 20.5, 10.2, 43.5, 45.5, W, H)
    for gx in (-4, -3, -2, -1, 1, 2):
        ax_a.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_a.axvline(0.0, color=TXT_BLK, lw=0.75, ls="--", zorder=2)
    ax_a.barh(ya, d_we, height=0.52, color=C_BLUE, edgecolor=TXT_BLK, lw=0.45, zorder=3)
    ax_a.scatter(d_ec, ya, marker="D", s=13, facecolor=C_TEAL, edgecolor=TXT_BLK, lw=0.40, zorder=5)
    ax_a.scatter(d_ea, ya, marker="o", s=12, facecolor="white", edgecolor=TXT_BLK, lw=0.65, zorder=4)
    # Compact legend just above ax_a
    ax_a.scatter([-0.22], [1.06], transform=ax_a.transAxes, s=13, facecolor="white", edgecolor=TXT_BLK, lw=0.65, clip_on=False)
    ax_a.text(-0.17, 1.06, "1-subj. EA", transform=ax_a.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_a.add_patch(Rectangle((0.18, 1.032), 0.06, 0.055, transform=ax_a.transAxes, facecolor=C_BLUE, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
    ax_a.text(0.26, 1.06, "WaveEdit", transform=ax_a.transAxes, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_a.scatter([0.70], [1.06], transform=ax_a.transAxes, s=14, marker="D", facecolor=C_TEAL, edgecolor=TXT_BLK, lw=0.45, clip_on=False)
    ax_a.text(0.75, 1.06, "Real EC", transform=ax_a.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)

    ax_a.set_yticks(ya); ax_a.set_yticklabels([r[0] for r in order_m], fontsize=FS_S, color=TXT_BLK)
    ax_a.tick_params(axis="y", length=0, pad=2.0)
    ax_a.set_xlim(-4.55, 2.42); ax_a.set_ylim(-0.62, 9.85)
    ax_a.set_xticks([-4, -2, 0, 2]); ax_a.set_xticklabels(["−4", "−2", "0", "+2"], fontsize=FS_S, color=TXT_BLK)
    ax_a.set_xlabel("Brain-age ΔMAE vs EO (yr, ↓)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_a)

    # --- Panel b (Leakage-free unified zero-based MAE reduction bars: auto-routed + pooled + known-state) ---
    raw_b1 = float(arms_57_all["Raw_EO"]["mean_mae"])
    ec_cut = raw_b1 - float(arms_57_all["Native_EC"]["mean_mae"])
    rows_b = [
        ("1× pooled",          float(arms_u["Pooled_1N_50_50_RawEO"]["mean10_mae"]), C_PURP_LT, False),
        ("Auto-routed",        float(arms_57_all["Auto_M4Orig_EO"]["mean_mae"]),       C_BLUE_LT, False),
        ("2× pooled full",     float(arms_57_all["Pooled2N_RawEO"]["mean_mae"]),       C_PURP,    False),
        ("2× + Auto edit",     float(arms_57_all["Pooled2N_AutoM4Orig_EO"]["mean_mae"]), C_TEAL,  True),
        ("Frozen + Edit",      float(arms_57_all["Full_WaveEdit_v4_EO"]["mean_mae"]),  C_BLUE,    True),
        ("2× + Full edit",     float(arms_57_all["Pooled2N_FullV4_EO"]["mean_mae"]),   C_BLUE_DK, True),
    ]
    yb = np.arange(len(rows_b))[::-1]
    cuts_b = [raw_b1 - val for _, val, _, _ in rows_b]

    ax_b = _axes_mm(fig, 88.5, 10.2, 34.5, 45.5, W, H)
    for gx in (0.5, 1.0, 1.5, 2.0, 2.5):
        ax_b.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_b.axvline(ec_cut, color=C_TEAL, lw=1.05, ls="--", zorder=2)
    ax_b.text(ec_cut - 0.12, 5.42, f"Real EC\n+{ec_cut:.2f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK,
              ha="right", va="top", bbox=dict(boxstyle="square,pad=0.08", fc="#FFFFFF", ec=TXT_BLK, lw=0.40), zorder=5)
    ax_b.barh(yb, cuts_b, height=0.56, color=[r[2] for r in rows_b], edgecolor=TXT_BLK, lw=0.48, zorder=3)
    for i, (_, _, _, sig_vs_2x) in enumerate(rows_b):
        cv = cuts_b[i]
        star = "**" if sig_vs_2x else ""
        ax_b.text(cv + 0.05, yb[i], f"+{cv:.2f}{star}", fontsize=FS_S, fontweight="bold" if sig_vs_2x else "normal",
                  color=TXT_BLK, va="center", ha="left", zorder=5)
    ax_b.set_yticks(yb); ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=FS_S, color=TXT_BLK)
    ax_b.tick_params(axis="y", length=0, pad=2.0)
    ax_b.set_xlim(0.0, 3.05); ax_b.set_ylim(-0.58, 5.62); ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xlabel("MAE reduction vs EO (yr, ↑)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_b)

    # --- Panel c (All-10 vs 5 non-FM zero-overlap sensitivity MAE breakdown) ---
    rows_c = [
        ("Raw EO",        "Raw_EO"),
        ("Auto edit",     "Auto_M4Orig_EO"),
        ("2× pooled",     "Pooled2N_RawEO"),
        ("Frozen + Edit", "Full_WaveEdit_v4_EO"),
        ("2× + Edit",     "Pooled2N_FullV4_EO"),
        ("Real EC",       "Native_EC"),
    ]
    ax_c = _axes_mm(fig, 141.0, 10.2, 36.0, 45.5, W, H)
    yc = np.arange(len(rows_c))[::-1]
    for gx in (13, 15, 17):
        ax_c.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    m10 = [float(arms_57_all[k]["mean_mae"]) for _, k in rows_c]
    m5n = [float(arms_57_nfm[k]["mean_mae"]) for _, k in rows_c]
    ax_c.barh(yc + 0.16, m10, height=0.28, color=C_BLUE, edgecolor=TXT_BLK, lw=0.42, zorder=3, label="All 10")
    ax_c.barh(yc - 0.16, m5n, height=0.28, color=C_TEAL_LT, edgecolor=TXT_BLK, lw=0.42, zorder=3, label="5 non-FM")
    for i, (v10, v5) in enumerate(zip(m10, m5n)):
        ax_c.text(v10 + 0.08, yc[i] + 0.16, f"{v10:.1f}", fontsize=FS_S, fontweight="bold" if i in (1, 3, 4) else "normal", color=TXT_BLK, va="center")
        ax_c.text(v5 + 0.08,  yc[i] - 0.16, f"{v5:.1f}",  fontsize=FS_S, color=TXT_BLK, va="center")
    leg_c = ax_c.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                        fontsize=FS_S, handlelength=1.0, borderpad=0.12, labelspacing=0.12)
    leg_c.get_frame().set_linewidth(0.40); leg_c.get_frame().set_boxstyle("square,pad=0.08")
    ax_c.set_yticks(yc); ax_c.set_yticklabels([r[0] for r in rows_c], fontsize=FS_S, color=TXT_BLK)
    ax_c.tick_params(axis="y", length=0, pad=2.0)
    ax_c.set_xlim(11.5, 17.6); ax_c.set_ylim(-0.55, 5.55); ax_c.set_xticks([12, 14, 16])
    ax_c.set_xlabel("External EO MAE (yr, ↓)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_c)

    # =========================================================================
    # ROW 2 (y = 64.5 .. 127.0 mm): d: 66-cell Matrix | e: Native EC Boxplots | f: Paired 10-Decoder Trajectories
    # =========================================================================
    _header_bar(fig, 2.0,   64.5, 86.0, "d", "Decoder-by-method ΔMAE matrix (n = 260)", "#EAF3F0", W, H)
    _header_bar(fig, 90.5,  64.5, 41.5, "e", "Native EC check",                       "#EAF3F0", W, H)
    _header_bar(fig, 134.5, 64.5, 43.5, "f", "Paired EO trajectories",                "#EAF3F0", W, H)

    # --- Panel d: Full 10 x 6 signed ΔMAE heatmap matrix (unified step56 panel) ---
    meths = [
        ("1-subj.\nEA", "SingleSubj_EA_EO"), ("Cohort\nEA", "Cohort_EA_EO"), ("Cohort\nAdaBN", "Cohort_AdaBN_EO"),
        ("Biophys.\nFIR", "Biophys14D_Despiked_FIR_EO"), ("Wave\nEdit", "Full_WaveEdit_v4_EO"), ("Real\nEC", "Oracle_SingleEC_on_EC"),
    ]
    ax_d = _axes_mm(fig, 23.0, 74.0, 64.0, 52.0, W, H)
    ax_d.set_xlim(0, 6); ax_d.set_ylim(0, 11); ax_d.axis("off")
    for c, (ml, _) in enumerate(meths):
        ax_d.text(c + 0.5, 11.12, ml, fontsize=FS_S, fontweight="bold" if c == 4 else "normal",
                  color=TXT_BLK, ha="center", va="bottom", linespacing=1.00, clip_on=False)
    for r, (dl, mk) in enumerate(order_m):
        ry = 10 - r
        ax_d.text(-0.10, ry + 0.5, dl, fontsize=FS_S, color=TXT_BLK, ha="right", va="center", clip_on=False)
        for c, (_, ak) in enumerate(meths):
            v = arms_u[ak]["per_model_mae"][mk] - raw_mae[mk]
            fc = "#A9D0EB" if v <= -2.5 else ("#C9E2F3" if v <= -1.5 else ("#E7F2FA" if v <= -0.5 else ("#F2C6C1" if v >= 1.0 else ("#FBEAE8" if v >= 0.3 else "#F8FAFC"))))
            ax_d.add_patch(Rectangle((c + 0.03, ry + 0.05), 0.94, 0.90, fc=fc,
                                     ec=TXT_BLK if c != 4 else C_BLUE_DK, lw=0.35 if c != 4 else 0.70, zorder=2))
            ax_d.text(c + 0.5, ry + 0.5, f"{v:+.1f}".replace("-", "−"), fontsize=FS_S,
                      fontweight="bold" if c == 4 else "normal", color=TXT_BLK, ha="center", va="center", zorder=3)
    ax_d.text(-0.10, 0.5, "Mean ΔMAE", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="center", clip_on=False)
    for c, (_, ak) in enumerate(meths):
        v = arms_u[ak]["mean10_mae"] - arms_u["Raw_EO"]["mean10_mae"]
        fc = "#A9D0EB" if v <= -1.8 else ("#E7F2FA" if v <= -0.3 else "#F7D9D5")
        ax_d.add_patch(Rectangle((c + 0.03, 0.05), 0.94, 0.90, fc=fc, ec=TXT_BLK, lw=0.70, zorder=2))
        ax_d.text(c + 0.5, 0.5, f"{v:+.2f}".replace("-", "−"), fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=3)

    # --- Panel e: Native EC check boxplots + 10 colored family dots ---
    e_specs = [
        ("Single\nEC",   "Oracle_SingleEC_on_EC",     C_TEAL_LT),
        ("1×\npooled",   "Pooled_1N_50_50_on_EC",     C_PURP_LT),
        ("2× pool\nmatch","Pooled_2N_MatchedUpd_on_EC",C_PURP_LT),
        ("2× pool\nfull", "Pooled_2N_Full_on_EC",      C_PURP_LT),
    ]
    ax_e = _axes_mm(fig, 98.0, 74.5, 34.0, 44.0, W, H)
    rng = np.random.default_rng(7)
    xe = np.arange(len(e_specs))
    for gy in (12, 14, 16):
        ax_e.axhline(gy, color="#EEF2F6", lw=0.45, zorder=1)
    data_e = [[float(arms_u[k]["per_model_mae"][m]) for m in m_keys] for _, k, _ in e_specs]
    bp_e = ax_e.boxplot(
        data_e, positions=xe, widths=0.52, patch_artist=True, showfliers=False, zorder=3,
        boxprops=dict(linewidth=0.50, color=TXT_BLK), whiskerprops=dict(linewidth=0.50, color=TXT_BLK),
        capprops=dict(linewidth=0.50, color=TXT_BLK), medianprops=dict(linewidth=0.95, color=TXT_BLK),
    )
    for patch, (_, _, fc) in zip(bp_e["boxes"], e_specs):
        patch.set_facecolor(fc)
    for i, vals in enumerate(data_e):
        jit = rng.uniform(-0.12, 0.12, size=len(vals))
        for j, (v, mk) in enumerate(zip(vals, m_keys)):
            mk_shape = "o" if mk.startswith("frozen_") else ("s" if mk in ("EEGNet", "ShallowConvNet") else "^")
            ax_e.scatter([xe[i] + jit[j]], [v], s=9.0, marker=mk_shape, facecolor=_fam_color(mk), edgecolor="white", lw=0.22, zorder=5)
        ax_e.text(xe[i], 10.65, f"{np.mean(vals):.2f}", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom")
    ax_e.text(-0.68, 10.65, "Mean", fontsize=FS_S, color=TXT_BLK, ha="right", va="bottom", clip_on=False)
    # Explicit 3-family legend directly above Panel e (Rule 5: every colored panel has its own legend)
    for lx, lcol, lmk, ltxt in [(-0.14, C_BLUE, "o", "5 FM"), (0.24, C_TEAL, "s", "2 CNN"), (0.66, C_AMB, "^", "3 Spec")]:
        ax_e.scatter([lx], [1.07], transform=ax_e.transAxes, s=11, marker=lmk, facecolor=lcol, edgecolor="white", lw=0.22, clip_on=False)
        ax_e.text(lx + 0.06, 1.07, ltxt, transform=ax_e.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    # Non-significant contrasts left blank per Rule 3 (exact P = 0.2079 and 0.4508 reported in caption/text)
    ax_e.set_xlim(-0.55, 3.55); ax_e.set_ylim(10.4, 17.2)
    ax_e.set_xticks(xe); ax_e.set_xticklabels([r[0] for r in e_specs], fontsize=FS_S, color=TXT_BLK)
    ax_e.set_yticks([12, 14, 16]); ax_e.set_ylabel("Native EC MAE (yr)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_e)

    # --- Panel f: Clean paired 10-decoder EO MAE trajectories (slope chart across 4 key arms) ---
    # Shared 3-family color encoding with Panel e (dual encoding: color + marker shape per figure-designer)
    f_arms = [
        ("Raw\nEO",    "Raw_EO"),
        ("2×\npooled", "Pooled2N_RawEO"),
        ("Frozen\n+Edit","Full_WaveEdit_v4_EO"),
        ("2×\n+Edit",  "Pooled2N_FullV4_EO"),
    ]
    ax_f = _axes_mm(fig, 142.5, 74.5, 34.5, 44.0, W, H)
    xf = np.arange(len(f_arms))
    for gy in (12, 14, 16, 18):
        ax_f.axhline(gy, color="#EEF2F6", lw=0.45, zorder=1)
    for mk in m_keys:
        ys = [float(arms_57_all[k]["per_model_mae"][mk]) for _, k in f_arms]
        col = _fam_color(mk)
        mk_shape = "o" if mk.startswith("frozen_") else ("s" if mk in ("EEGNet", "ShallowConvNet") else "^")
        ax_f.plot(xf, ys, color=col, lw=0.80, alpha=0.68, zorder=3)
        ax_f.scatter(xf, ys, s=10.5, marker=mk_shape, facecolor=col, edgecolor="white", lw=0.22, zorder=4)
    mean_f = [float(arms_57_all[k]["mean_mae"]) for _, k in f_arms]
    ax_f.plot(xf, mean_f, color=TXT_BLK, lw=1.40, ls="--", marker="o", ms=2.8, zorder=5)
    ax_f.text(3.08, mean_f[-1] - 0.10, f"{mean_f[-1]:.1f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=6)

    # Compact shared 3-family dual-encoded legend right above ax_f (explains both e & f!)
    for lx, lcol, lmk, ltxt in [(-0.12, C_BLUE, "o", "5 FM"), (0.24, C_TEAL, "s", "2 CNN"), (0.64, C_AMB, "^", "3 Spec")]:
        ax_f.scatter([lx], [1.07], transform=ax_f.transAxes, s=11, marker=lmk, facecolor=lcol, edgecolor="white", lw=0.22, clip_on=False)
        ax_f.text(lx + 0.06, 1.07, ltxt, transform=ax_f.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)

    ax_f.set_xlim(-0.28, 3.55); ax_f.set_ylim(10.8, 19.2)
    ax_f.set_xticks(xf); ax_f.set_xticklabels([r[0] for r in f_arms], fontsize=FS_S, color=TXT_BLK)
    ax_f.set_yticks([12, 14, 16, 18]); ax_f.set_ylabel("EO MAE (yr, ↓)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_f)

    # =========================================================================
    # ROW 3 (y = 129.0 .. 182.5 mm): Preserved 3g (PD) | Preserved 3h (Fatigue) | 3i (Sleep Loss)
    # =========================================================================
    _header_bar(fig, 2.0,   129.0, 67.0, "g", "Cross-hospital Parkinson's transfer", "#F1EEF6", W, H)
    _header_bar(fig, 71.5,  129.0, 58.0, "h", "Unseen cognitive fatigue",            "#F1EEF6", W, H)
    _header_bar(fig, 132.0, 129.0, 46.0, "i", "Sleep-loss false-EO mimicry",         "#F1EEF6", W, H)

    # --- Panel g (Cross-Hospital PD Brier + AUROC bars including Cohort AdaBN transparently) ---
    b2b = s52["b2b_t14c_bidirectional_285_pd"]["Train_ds007526_EC__Test_ds004584_EO"]
    arms_pd = b2b["arms"]
    con_pd = b2b["contrasts"]["TierA_WaveEdit_v4_ZS_minus_TierA_Raw"]
    cb_we, ca_we = con_pd["all10_brier"], con_pd["all10_auroc"]
    pd_arms = [
        ("1-subj.\nEA", "TierA_SingleSubj_EA", "#E2E8F0"),
        ("Raw\nEO", "TierA_Raw", C_SLATE),
        ("Cohort\nAdaBN", "TierB_Cohort_Recenter_AdaBN", C_PURP_LT),
        ("Wave\nEdit", "TierA_WaveEdit_v4_ZS", C_BLUE),
    ]
    xg = np.array([0.0, 1.0, 2.0, 3.0])
    brier_v = [float(arms_pd[k]["mean10_brier"]) for _, k, _ in pd_arms]
    auroc_v = [float(arms_pd[k]["mean10_auroc"]) for _, k, _ in pd_arms]
    c_fills = [c for _, _, c in pd_arms]

    ax_g1 = _axes_mm(fig, 10.0, 136.0, 26.5, 39.5, W, H)
    for gy in (0.10, 0.20):
        ax_g1.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_g1.bar(xg, brier_v, width=0.58, color=c_fills, edgecolor=TXT_BLK, lw=0.48, zorder=3)
    for i, bv in enumerate(brier_v):
        ax_g1.text(xg[i], bv + 0.006, f"{bv:.3f}", fontsize=FS_S - 0.3, fontweight="bold" if i == 3 else "normal", color=TXT_BLK, ha="center", va="bottom")
    yb_br = 0.276
    ax_g1.plot([1.0, 1.0, 3.0, 3.0], [yb_br - 0.008, yb_br, yb_br, yb_br - 0.008], color=TXT_BLK, lw=0.65, zorder=5)
    ax_g1.text(2.0, yb_br + 0.003, "**", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="bottom")
    ax_g1.set_xlim(-0.55, 3.55); ax_g1.set_ylim(0.0, 0.340)
    ax_g1.set_xticks(xg); ax_g1.set_xticklabels([r[0] for r in pd_arms], fontsize=FS_S - 0.4, color=TXT_BLK)
    ax_g1.set_yticks([0.0, 0.1, 0.2, 0.3]); ax_g1.set_ylabel("Brier (↓)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_g1)

    ax_g2 = _axes_mm(fig, 44.0, 136.0, 24.5, 39.5, W, H)
    for gy in (0.60, 0.70, 0.80):
        ax_g2.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_g2.axhline(0.50, color=TXT_BLK, lw=0.65, ls="--", zorder=2)
    ax_g2.bar(xg, [v - 0.50 for v in auroc_v], bottom=0.50, width=0.58, color=c_fills, edgecolor=TXT_BLK, lw=0.48, zorder=3)
    for i, av in enumerate(auroc_v):
        ax_g2.text(xg[i], av + 0.008, f"{av:.3f}", fontsize=FS_S - 0.3, fontweight="bold" if i == 3 else "normal", color=TXT_BLK, ha="center", va="bottom")
    # Non-significant AUROC difference (P = 0.129) left blank per Rule 3
    ax_g2.set_xlim(-0.55, 3.55); ax_g2.set_ylim(0.50, 0.840)
    ax_g2.set_xticks(xg); ax_g2.set_xticklabels([r[0] for r in pd_arms], fontsize=FS_S - 0.4, color=TXT_BLK)
    ax_g2.set_yticks([0.5, 0.6, 0.7, 0.8]); ax_g2.set_ylabel("AUROC (↑)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_g2)

    # --- Panel h (Preserved user-approved Unseen cognitive fatigue forest plot) ---
    eo_mae_p = s54b3["fixed_EO"]["contrasts"]["Pooled_EC_EO_2N_on_RawPostFatigue_minus_SingleEC_on_RawPostFatigue"]["all10_mae"]
    eo_mae_w = s54b3["fixed_EO"]["contrasts"]["SingleEC_on_FatigueWaveEdit_minus_SingleEC_on_RawPostFatigue"]["all10_mae"]
    eo_drf_p = s54b3["fixed_EO"]["contrasts"]["Pooled_EC_EO_2N_on_RawPostFatigue_minus_SingleEC_on_RawPostFatigue"]["all10_drift_vs_oracle"]
    eo_drf_w = s54b3["fixed_EO"]["contrasts"]["SingleEC_on_FatigueWaveEdit_minus_SingleEC_on_RawPostFatigue"]["all10_drift_vs_oracle"]
    ec_drf_p = s54b3["fixed_EC"]["contrasts"]["Pooled_EC_EO_2N_on_RawPostFatigue_minus_SingleEC_on_RawPostFatigue"]["fm5_drift_vs_oracle"]
    ec_drf_w = s54b3["fixed_EC"]["contrasts"]["SingleEC_on_FatigueWaveEdit_minus_SingleEC_on_RawPostFatigue"]["fm5_drift_vs_oracle"]
    fat_rows = [("EO MAE", eo_mae_p, eo_mae_w), ("EO drift", eo_drf_p, eo_drf_w), ("EC FM drift", ec_drf_p, ec_drf_w)]
    yh = np.arange(len(fat_rows))[::-1]

    ax_h = _axes_mm(fig, 86.0, 138.8, 42.5, 36.7, W, H)
    ax_h.axvline(0.0, color=TXT_BLK, lw=0.75, ls="--", zorder=2)
    for i, (_, cp, cw) in enumerate(fat_rows):
        ax_h.errorbar(cp["delta"], yh[i] + 0.16, xerr=[[cp["delta"] - cp["ci95"][0]], [cp["ci95"][1] - cp["delta"]]],
                      fmt="s", ms=3.8, mfc=C_PURP, mec=TXT_BLK, mew=0.45, ecolor=C_PURP, elinewidth=1.1, capsize=1.8, zorder=4)
        ax_h.errorbar(cw["delta"], yh[i] - 0.16, xerr=[[cw["delta"] - cw["ci95"][0]], [cw["ci95"][1] - cw["delta"]]],
                      fmt="o", ms=4.0, mfc=C_BLUE, mec=TXT_BLK, mew=0.45, ecolor=C_BLUE, elinewidth=1.25, capsize=1.8, zorder=5)
        # Rule 3: mark only significant contrasts with stars (** P < 0.01); leave non-significant blank
        if cw["p"] < 0.05:
            st = "***" if cw["p"] < 0.001 else ("**" if cw["p"] < 0.01 else "*")
            ax_h.text(cw["ci95"][0] - 0.018, yh[i] - 0.16, st, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="center")
    ax_h.plot([-0.04], [1.07], transform=ax_h.transAxes, marker="s", ms=3.6, mfc=C_PURP, mec=TXT_BLK, mew=0.45, clip_on=False)
    ax_h.text(0.02, 1.07, "2× pooled", transform=ax_h.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_h.plot([0.42], [1.07], transform=ax_h.transAxes, marker="o", ms=3.8, mfc=C_BLUE, mec=TXT_BLK, mew=0.45, clip_on=False)
    ax_h.text(0.48, 1.07, "WaveEdit", transform=ax_h.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_h.set_yticks(yh); ax_h.set_yticklabels([r[0] for r in fat_rows], fontsize=FS_S, color=TXT_BLK)
    ax_h.tick_params(axis="y", length=0, pad=2.0)
    ax_h.set_xlim(-0.45, 0.28); ax_h.set_ylim(-0.58, 2.55)
    ax_h.set_xticks([-0.4, -0.2, 0.0, 0.2]); ax_h.set_xticklabels(["−0.4", "−0.2", "0", "+0.2"], fontsize=FS_S, color=TXT_BLK)
    ax_h.set_xlabel("Error change vs fatigue (yr)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_h)

    # --- Panel i (Sleep deprivation false-EO mimicry cut) ---
    ax_i = _axes_mm(fig, 140.0, 136.0, 37.0, 39.5, W, H)
    sd_m = s54m["partB_sleep_ds004902_vs_separate"]["fixed_EC_false_EO_mimicry_pspec_ge050"]
    sd_rows = [
        ("Raw\nSD",     100.0 * sd_m["Raw_Src"],                  C_CORAL),
        ("Separate",    100.0 * sd_m["Separate_WaveEdit_Full"],   C_BLUE_LT),
        ("Unified",     100.0 * sd_m["WaveEdit_MultiState_Full"], C_BLUE),
        ("Rest\nEC",    100.0 * sd_m["Oracle_Tgt"],               C_TEAL),
    ]
    xi = np.arange(len(sd_rows))
    for gy in (10, 20, 30, 40):
        ax_i.axhline(gy, color="#EEF2F6", lw=0.45, zorder=1)
    ax_i.axhline(100.0 * sd_m["Oracle_Tgt"], color=C_TEAL, lw=0.80, ls="--", zorder=2)
    ax_i.bar(xi, [r[1] for r in sd_rows], width=0.56, color=[r[2] for r in sd_rows], edgecolor=TXT_BLK, lw=0.50, zorder=3)
    for j, (_, v, _) in enumerate(sd_rows):
        ax_i.text(xi[j], v + 1.0, f"{v:.1f}", fontsize=FS_S, fontweight="bold" if j in (1, 2) else "normal", color=TXT_BLK, ha="center", va="bottom")
    ax_i.plot([0, 0, 1, 1], [40.2, 41.8, 41.8, 40.2], color=TXT_BLK, lw=0.60, zorder=5)
    ax_i.text(0.5, 41.9, "**", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="bottom")
    ax_i.set_xticks(xi); ax_i.set_xticklabels([r[0] for r in sd_rows], fontsize=FS_S, color=TXT_BLK)
    ax_i.set_ylim(0, 48.0); ax_i.set_yticks([0, 10, 20, 30, 40])
    ax_i.set_ylabel("False EO rate (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_i)

    save_and_audit(fig, "Fig3_external_transfer_pooled", dpi=600)


if __name__ == "__main__":
    build_fig3()
