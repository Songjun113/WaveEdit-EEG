#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 4 (Scheme A — 100% Preserved User-Approved Panels + Full-Page 6-Panel npjDM Grid):
  180.0 x 184.0 mm full-page layout (a-f) matching Figs. 2, 3, and 5 exact dimensions,
  3-row pastel section headers, and global harmonized Nature palette.

  Row 1 [Continuous alignment vs discrimination & target-state attribution]:
    a: Preserved 5-cohort P(EC) vs ΔAUROC trade-off trajectories (harmonized global palette)
    b: Preserved 3-arm target-state value vs recovery gap grouped bars (SCZ, MDD, PD)
  Row 2 [Duration-matched allocation & per-decoder frozen-editing distributions]:
    c: Preserved ~32-s equal-duration state allocation boxplots + 10 paired decoder lines
    d: Per-decoder (10 models, dual-encoded 5 FM / 2 CNN / 3 Spec) frozen WaveEdit ΔAUROC
       boxplots for EO->EC and EC->EO across all 4 disorders (highlighting bidirectional ADHD gain)
  Row 3 [Frozen editing vs 2x retraining & clinical deployment decision matrix]:
    e: Preserved 4-disorder 10-model AUROC 3-bar comparison on EO input & EC input
    f: Clinical deployment decision matrix (4 disorders x 4 paired ΔAUROC contrasts + 3 regime tags)

Design discipline (locked across Figs. 1-5):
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

# Global harmonized palette locked across Figs. 1-5
C_BLUE = "#0072B2"
C_BLUE_DK = "#004C78"
C_BLUE_LT = "#B8D8EB"
C_TEAL = "#4EA693"
C_TEAL_LT = "#D6EFE8"
C_CORAL = "#C44536"
C_PURP = "#8B6BAF"
C_AMB = "#C9923B"
C_SLATE = "#94A3B8"


def _axes_mm(fig: plt.Figure, x: float, y_top: float, w: float, h: float, W: float, H: float) -> plt.Axes:
    return fig.add_axes([x / W, 1.0 - (y_top + h) / H, w / W, h / H])


def _header_bar(fig: plt.Figure, x: float, y_top: float, w: float, letter: str, title: str, bg: str, W: float, H: float) -> None:
    ax = _axes_mm(fig, x, y_top, w, 4.3, W, H)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=bg, edgecolor="none", zorder=1))
    ax.text(0.012, 0.50, letter, fontsize=FS_L, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)
    off_x = 0.042 if w >= 80 else 0.052
    ax.text(0.012 + off_x, 0.50, title, fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)


def _style_open_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TXT_BLK); ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_color(TXT_BLK); ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(colors=TXT_BLK, width=0.60, length=2.2, labelsize=FS_S, pad=1.6)


def _fmt_signed(v: float, nd: int = 3) -> str:
    return f"−{abs(v):.{nd}f}" if v < 0 else f"+{v:.{nd}f}"


def _fam_color(m: str) -> str:
    if m.startswith("frozen_"):
        return C_BLUE
    if m in ("EEGNet", "ShallowConvNet"):
        return C_TEAL
    return C_AMB


def build_fig4() -> None:
    apply_nature_style()

    s43 = json.loads((RES_DIR / "step43_equal_duration_10dec_and_oos_electrophys.json").read_text(encoding="utf-8"))["part1_equal_duration_10dec_tasks"]
    s51 = json.loads((RES_DIR / "step51_q4_q6_q8_q9_audit.json").read_text(encoding="utf-8"))["b3_t13_frontier_and_3way_attribution"]
    s53_mum = json.loads((RES_DIR / "step53_non_eyestate_waveform_editing_audit.json").read_text(encoding="utf-8"))["s3_mumtaz_cognitive_task"]["TASK_to_EO"]["retrain_10dec_pathology_audit"]
    b2 = json.loads((RES_DIR / "step54b_b2_diseases.json").read_text(encoding="utf-8"))["b2_four_diseases"]

    W, H = 180.0, 184.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    ms10 = [
        "welch_165d", "welch_si85d", "riemannian_spd", "EEGNet", "ShallowConvNet",
        "frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq",
    ]

    # =========================================================================
    # ROW 1 (y = 1.5 .. 62.0 mm): Preserved 4a (5-cohort Pareto) | Preserved 4b (3-arm Attribution)
    # =========================================================================
    _header_bar(fig, 2.0,  1.5, 86.0, "a", "State alignment vs disease AUROC",     "#E9EFF5", W, H)
    _header_bar(fig, 91.0, 1.5, 87.0, "b", "Reference-state value vs recovery gap", "#E9EFF5", W, H)

    # --- Panel a (Preserved 5-cohort P(EC) vs ΔAUROC, harmonized to global C_BLUE / C_CORAL / C_TEAL) ---
    pf = s51["pareto_frontier"]
    ax_a = _axes_mm(fig, 14.5, 10.2, 72.5, 45.0, W, H)
    for gy in (-0.05, 0.05, 0.10):
        ax_a.axhline(gy, color="#E8EEF4", lw=0.45, zorder=1)
    for gx in (0.4, 0.6, 0.8):
        ax_a.axvline(gx, color="#F1F5F9", lw=0.45, zorder=1)
    ax_a.axhline(0.0, color=TXT_BLK, lw=0.70, ls="--", zorder=2)

    bg_cohorts = [
        ("ds003478_Paired_MDD",       "MDD-Ext", 0.002),
        ("MDD_AgeMatched_1to1",       "MDD",     0.003),
        ("ADHD_AdultAgeMatched_1to1", "ADHD",   -0.005),
    ]
    for key, lbl, y_off in bg_cohorts:
        pts = pf[key]["directions"]["EO_to_EC"]["WaveEdit_v4"]
        xs = np.array([p["zs_target_state_prob"] for p in pts])
        ys = np.array([p["retrain_disease_auroc"] - pts[0]["retrain_disease_auroc"] for p in pts])
        ax_a.plot(xs, ys, color=C_TEAL, lw=1.00, alpha=0.72, zorder=3)
        ax_a.scatter(xs[-1:], ys[-1:], s=14, facecolor=C_TEAL, edgecolor="#FFFFFF", lw=0.55, zorder=4)
        ax_a.text(xs[-1] + 0.018, ys[-1] + y_off, lbl, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", zorder=5)

    pd_pts = pf["PD_ds003490"]["directions"]["EO_to_EC"]["WaveEdit_v4"]
    pd_x = np.array([p["zs_target_state_prob"] for p in pd_pts])
    pd_y = np.array([p["retrain_disease_auroc"] - pd_pts[0]["retrain_disease_auroc"] for p in pd_pts])
    ax_a.plot(pd_x, pd_y, color=C_BLUE, lw=1.60, zorder=5)
    ax_a.scatter(pd_x, pd_y, s=24, marker="o", facecolor=C_BLUE, edgecolor="#FFFFFF", lw=0.75, zorder=6)
    ax_a.text(pd_x[-1] + 0.018, pd_y[-1], "PD", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=7)

    scz_pts = pf["SCZ_ASEEG"]["directions"]["EO_to_EC"]["WaveEdit_v4"]
    scz_x = np.array([p["zs_target_state_prob"] for p in scz_pts])
    scz_y = np.array([p["retrain_disease_auroc"] - scz_pts[0]["retrain_disease_auroc"] for p in scz_pts])
    ax_a.plot(scz_x, scz_y, color=C_CORAL, lw=1.60, zorder=5)
    ax_a.scatter(scz_x, scz_y, s=20, marker="D", facecolor=C_CORAL, edgecolor="#FFFFFF", lw=0.75, zorder=6)
    ax_a.text(scz_x[-1] + 0.018, scz_y[-1], "SCZ", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=7)

    # Compact top legend strip aligned with 4b (Rule 1: concise, no parenthetical counts)
    ax_a.plot([0.00, 0.06], [1.06, 1.06], transform=ax_a.transAxes, color=C_BLUE, lw=1.40, clip_on=False)
    ax_a.scatter([0.03], [1.06], transform=ax_a.transAxes, s=16, facecolor=C_BLUE, edgecolor="#FFFFFF", lw=0.55, clip_on=False)
    ax_a.text(0.08, 1.06, "PD", transform=ax_a.transAxes, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_a.plot([0.26, 0.32], [1.06, 1.06], transform=ax_a.transAxes, color=C_TEAL, lw=1.00, clip_on=False)
    ax_a.scatter([0.29], [1.06], transform=ax_a.transAxes, s=12, facecolor=C_TEAL, edgecolor="#FFFFFF", lw=0.45, clip_on=False)
    ax_a.text(0.34, 1.06, "MDD / ADHD", transform=ax_a.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_a.plot([0.74, 0.80], [1.06, 1.06], transform=ax_a.transAxes, color=C_CORAL, lw=1.40, clip_on=False)
    ax_a.scatter([0.77], [1.06], transform=ax_a.transAxes, s=16, marker="D", facecolor=C_CORAL, edgecolor="#FFFFFF", lw=0.55, clip_on=False)
    ax_a.text(0.82, 1.06, "SCZ", transform=ax_a.transAxes, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", clip_on=False)

    ax_a.set_xlim(0.16, 1.02); ax_a.set_ylim(-0.072, 0.125)
    ax_a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax_a.set_yticks([-0.05, 0.00, 0.05, 0.10])
    ax_a.set_yticklabels(["−0.05", "0.00", "+0.05", "+0.10"], fontsize=FS_S, color=TXT_BLK)
    ax_a.set_xlabel("Target-state alignment, P(EC)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    ax_a.set_ylabel("AUROC change vs raw EO", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_a)

    # --- Panel b (Preserved 3-arm target-state value & recovery gap bars) ---
    scz_r = s51["three_way_attribution"]["SCZ_ASEEG"]["eo2ec_10model_locked_vs_retrain"]
    pd_r = s51["three_way_attribution"]["PD_ds003490"]["eo2ec_10model_locked_vs_retrain"]
    pd_gap = pd_r["contrasts"]["retrain"]["Real_Target_minus_WaveEdit_v4_ZS"]["all10"]
    facets_b = [
        ("SCZ\nEO → EC", scz_r["retrained_probe"]["Raw_Source"]["mean10_auroc"], scz_r["retrained_probe"]["WaveEdit_v4_ZS"]["mean10_auroc"], scz_r["retrained_probe"]["Real_Target"]["mean10_auroc"]),
        ("MDD\nTask → EO", s53_mum["arms"]["Raw_Src"]["mean10_auroc"], s53_mum["arms"]["WaveEdit_Full"]["mean10_auroc"], s53_mum["arms"]["Oracle_Tgt"]["mean10_auroc"]),
        ("PD\nEO → EC", pd_r["retrained_probe"]["Raw_Source"]["mean10_auroc"], pd_r["retrained_probe"]["WaveEdit_v4_ZS"]["mean10_auroc"], pd_r["retrained_probe"]["Real_Target"]["mean10_auroc"]),
    ]
    ax_b = _axes_mm(fig, 102.5, 10.2, 74.5, 45.0, W, H)
    for gy in (0.6, 0.7, 0.8, 0.9):
        ax_b.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_b.text(0.55, 0.985, "Less informative target state", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="top")
    ax_b.text(2.15, 0.985, "Recovery gap", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="top")

    xb = np.array([0.0, 1.05, 2.15]); bw = 0.24
    for i, (_, rv, ev, tv) in enumerate(facets_b):
        for j, (vv, cc) in enumerate(zip([rv, ev, tv], [C_SLATE, C_BLUE, C_TEAL])):
            xp = xb[i] + (j - 1) * (bw + 0.02)
            ax_b.bar(xp, vv - 0.50, bottom=0.50, width=bw, color=cc, edgecolor=TXT_BLK, lw=0.48, zorder=3)
            ax_b.text(xp, vv + 0.008, f"{vv:.2f}", fontsize=FS_S, fontweight="bold" if j == 1 else "normal", color=TXT_BLK, ha="center", va="bottom", zorder=5)
    x_ed, x_ec = xb[2], xb[2] + bw + 0.02
    ax_b.plot([x_ed, x_ed, x_ec, x_ec], [0.858, 0.872, 0.872, 0.858], color=TXT_BLK, lw=0.70, zorder=5)
    ax_b.text(0.5 * (x_ed + x_ec), 0.875, "**", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="bottom", zorder=6)

    for lx, lfc, ltxt in [(0.06, C_SLATE, "Unedited"), (0.35, C_BLUE, "WaveEdit-EEG"), (0.69, C_TEAL, "Recorded target")]:
        ax_b.add_patch(Rectangle((lx - 0.04, 1.032), 0.032, 0.055, transform=ax_b.transAxes, facecolor=lfc, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
        ax_b.text(lx, 1.06, ltxt, transform=ax_b.transAxes, fontsize=FS_S, fontweight="bold" if lfc == C_BLUE else "normal",
                  color=TXT_BLK, ha="left", va="center", clip_on=False)

    ax_b.set_xticks(xb); ax_b.set_xticklabels([f[0] for f in facets_b], fontsize=FS_S, color=TXT_BLK)
    ax_b.set_xlim(-0.50, 2.68); ax_b.set_ylim(0.50, 1.00); ax_b.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b.set_ylabel("10-model retrained AUROC (↑)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_b)

    # =========================================================================
    # ROW 2 (y = 64.0 .. 123.5 mm): Preserved 4c (32-s Allocation) | New 4d (10-Decoder Bidirectional ΔAUROC)
    # =========================================================================
    _header_bar(fig, 2.0,  64.0, 86.0, "c", "Equal-duration state allocation",     "#EAF3F0", W, H)
    _header_bar(fig, 91.0, 64.0, 87.0, "d", "Per-decoder frozen editing gain",     "#EAF3F0", W, H)

    # --- Panel c (Preserved ~32-s boxplots + 10 paired decoder trajectories) ---
    s43_rows = [
        ("MDD",  "TDBRAIN_MDD_vs_HC",     "SameState_TwoBranch_EO", "TrueDual_minus_SameState_TwoBranch_EO"),
        ("ADHD", "TDBRAIN_ADHD_vs_HC",    "SameState_TwoBranch_EO", "TrueDual_minus_SameState_TwoBranch_EO"),
        ("SCZ",  "ASEEG_SCZ_vs_HC",       "SameState_TwoBranch_EO", "TrueDual_minus_SameState_TwoBranch_EO"),
        ("PD",   "EXT5_ds003490_PD_vs_HC","SameState_TwoBranch_EC", "TrueDual_minus_SameState_TwoBranch_EC"),
    ]
    ax_c = _axes_mm(fig, 14.5, 72.5, 72.5, 44.0, W, H)
    for gy in (0.6, 0.7, 0.8, 0.9):
        ax_c.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    xc = np.arange(len(s43_rows)); bw = 0.30
    for i, (_, tk, best_k, ck) in enumerate(s43_rows):
        pm = s43[tk]["per_model"]
        con = s43[tk]["contrasts_mean10_boot"][ck]
        arr_best = np.array([float(pm[m][best_k]["auroc"]) for m in ms10])
        arr_dual = np.array([float(pm[m]["TrueDual_HalfEC_HalfEO"]["auroc"]) for m in ms10])
        pv = float(con["p_two_sided"])
        x_l, x_r = xc[i] - bw * 0.58, xc[i] + bw * 0.58
        bp = ax_c.boxplot(
            [arr_best, arr_dual], positions=[x_l, x_r], widths=bw * 0.90,
            patch_artist=True, showfliers=False, zorder=3,
            boxprops=dict(linewidth=0.50, color=TXT_BLK), whiskerprops=dict(linewidth=0.50, color=TXT_BLK),
            capprops=dict(linewidth=0.50, color=TXT_BLK), medianprops=dict(linewidth=1.00, color=TXT_BLK),
        )
        bp["boxes"][0].set_facecolor(C_TEAL_LT); bp["boxes"][1].set_facecolor(C_BLUE_LT)
        for yb_v, yd_v in zip(arr_best, arr_dual):
            ax_c.plot([x_l, x_r], [yb_v, yd_v], color="#94A3B8", lw=0.42, alpha=0.42, zorder=4)
        ax_c.scatter(np.full(10, x_l), arr_best, s=8.0, facecolor=C_TEAL, edgecolor=TXT_BLK, lw=0.22, zorder=5)
        ax_c.scatter(np.full(10, x_r), arr_dual, s=8.0, facecolor=C_BLUE, edgecolor=TXT_BLK, lw=0.22, zorder=5)
        hi_top = max(float(arr_best.max()), float(arr_dual.max()))
        # Rule 3: stars only for significant contrasts (*P<0.05, **P<0.01, ***P<0.001); leave n.s. blank
        if pv < 0.05:
            y_br = hi_top + 0.024
            st = "***" if pv < 0.001 else ("**" if pv < 0.01 else "*")
            ax_c.plot([x_l, x_l, x_r, x_r], [y_br - 0.008, y_br, y_br, y_br - 0.008], color=TXT_BLK, lw=0.65, zorder=5)
            ax_c.text(xc[i], y_br + 0.003, st, fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="bottom", zorder=6)

    ax_c.add_patch(Rectangle((0.02, 1.032), 0.032, 0.055, transform=ax_c.transAxes, facecolor=C_TEAL, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
    ax_c.text(0.06, 1.06, "Best same-state", transform=ax_c.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_c.add_patch(Rectangle((0.52, 1.032), 0.032, 0.055, transform=ax_c.transAxes, facecolor=C_BLUE, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
    ax_c.text(0.56, 1.06, "Half EC + Half EO", transform=ax_c.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)

    ax_c.set_xticks(xc); ax_c.set_xticklabels([r[0] for r in s43_rows], fontsize=FS_S, color=TXT_BLK)
    ax_c.set_xlim(-0.55, 3.55); ax_c.set_ylim(0.50, 0.96); ax_c.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax_c.set_ylabel("AUROC across 10 decoders (↑)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_c)

    # --- Panel d (10-decoder frozen WaveEdit ΔAUROC distributions, EO->EC & EC->EO) ---
    dis_order = [("ADHD", "TDBRAIN_ADHD_vs_HC"), ("MDD", "TDBRAIN_MDD_vs_HC"), ("SCZ", "ASEEG_SCZ_vs_HC"), ("PD", "EXT5_ds003490_PD_vs_HC")]
    ax_d = _axes_mm(fig, 102.5, 72.5, 74.5, 44.0, W, H)
    for gy in (-0.10, -0.05, 0.05, 0.10):
        ax_d.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_d.axhline(0.0, color=TXT_BLK, lw=0.75, ls="--", zorder=2)

    xd = np.arange(len(dis_order)); bw_d = 0.30
    rng = np.random.default_rng(11)
    for i, (_, dk) in enumerate(dis_order):
        eo_raw = b2[dk]["test_on_EO"]["arms"]["SingleEC_on_RawEO"]["per_model_auroc"]
        eo_we = b2[dk]["test_on_EO"]["arms"]["SingleEC_on_WaveEdit_EO2EC"]["per_model_auroc"]
        ec_raw = b2[dk]["test_on_EC"]["arms"]["SingleEO_on_RawEC"]["per_model_auroc"]
        ec_we = b2[dk]["test_on_EC"]["arms"]["SingleEO_on_WaveEdit_EC2EO"]["per_model_auroc"]
        d_eo = np.array([float(eo_we[m]) - float(eo_raw[m]) for m in ms10])
        d_ec = np.array([float(ec_we[m]) - float(ec_raw[m]) for m in ms10])
        x_l, x_r = xd[i] - bw_d * 0.56, xd[i] + bw_d * 0.56
        bp_d = ax_d.boxplot(
            [d_eo, d_ec], positions=[x_l, x_r], widths=bw_d * 0.88,
            patch_artist=True, showfliers=False, zorder=3,
            boxprops=dict(linewidth=0.50, color=TXT_BLK), whiskerprops=dict(linewidth=0.50, color=TXT_BLK),
            capprops=dict(linewidth=0.50, color=TXT_BLK), medianprops=dict(linewidth=1.00, color=TXT_BLK),
        )
        bp_d["boxes"][0].set_facecolor(C_BLUE_LT); bp_d["boxes"][1].set_facecolor(C_TEAL_LT)
        for arr, xp in [(d_eo, x_l), (d_ec, x_r)]:
            jit = rng.uniform(-0.06, 0.06, size=len(arr))
            for j, (v, mk) in enumerate(zip(arr, ms10)):
                mk_shape = "o" if mk.startswith("frozen_") else ("s" if mk in ("EEGNet", "ShallowConvNet") else "^")
                ax_d.scatter([xp + jit[j]], [v], s=8.0, marker=mk_shape, facecolor=_fam_color(mk), edgecolor="white", lw=0.20, zorder=5)
        p_eo = float(b2[dk]["test_on_EO"]["contrasts"]["SingleEC_on_WaveEdit_EO2EC_minus_SingleEC_on_RawEO"]["all10_auroc"]["p"])
        p_ec = float(b2[dk]["test_on_EC"]["contrasts"]["SingleEO_on_WaveEdit_EC2EO_minus_SingleEO_on_RawEC"]["all10_auroc"]["p"])
        if p_eo < 0.05:
            st = "***" if p_eo < 0.001 else ("**" if p_eo < 0.01 else "*")
            ax_d.text(x_l, float(d_eo.max()) + 0.008, st, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="bottom")
        if p_ec < 0.05:
            st = "***" if p_ec < 0.001 else ("**" if p_ec < 0.01 else "*")
            ax_d.text(x_r, float(d_ec.max()) + 0.008, st, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="bottom")

    # Shared compact legend above ax_d (box colors + 3 family shapes; uniform regular weight)
    ax_d.add_patch(Rectangle((0.00, 1.032), 0.030, 0.055, transform=ax_d.transAxes, facecolor=C_BLUE_LT, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
    ax_d.text(0.04, 1.06, "EO→EC", transform=ax_d.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_d.add_patch(Rectangle((0.22, 1.032), 0.030, 0.055, transform=ax_d.transAxes, facecolor=C_TEAL_LT, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
    ax_d.text(0.26, 1.06, "EC→EO", transform=ax_d.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    for lx, lcol, lmk, ltxt in [(0.48, C_BLUE, "o", "5 FM"), (0.65, C_TEAL, "s", "2 CNN"), (0.84, C_AMB, "^", "3 Spec")]:
        ax_d.scatter([lx], [1.06], transform=ax_d.transAxes, s=11, marker=lmk, facecolor=lcol, edgecolor="white", lw=0.22, clip_on=False)
        ax_d.text(lx + 0.03, 1.06, ltxt, transform=ax_d.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)

    ax_d.set_xticks(xd); ax_d.set_xticklabels([d[0] for d in dis_order], fontsize=FS_S, color=TXT_BLK)
    ax_d.set_xlim(-0.55, 3.55); ax_d.set_ylim(-0.155, 0.145)
    ax_d.set_yticks([-0.10, -0.05, 0.00, 0.05, 0.10]); ax_d.set_yticklabels(["−0.10", "−0.05", "0.00", "+0.05", "+0.10"], fontsize=FS_S, color=TXT_BLK)
    ax_d.set_ylabel("Frozen editing AUROC gain", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_d)

    # =========================================================================
    # ROW 3 (y = 125.5 .. 182.5 mm): Preserved 4e (Frozen vs Retraining) | New 4f (Clinical Decision Matrix)
    # =========================================================================
    _header_bar(fig, 2.0,  125.5, 86.0, "e", "Frozen editing vs multi-state retraining", "#F1EEF6", W, H)
    _header_bar(fig, 91.0, 125.5, 87.0, "f", "Clinical deployment decision matrix",      "#F1EEF6", W, H)

    # --- Panel e (Preserved 4-disorder 3-bar direct AUROC comparison on EO & EC inputs) ---
    ye = np.arange(len(dis_order))[::-1]; bh = 0.22
    ax_e1 = _axes_mm(fig, 12.5, 134.5, 34.5, 41.0, W, H)
    ax_e2 = _axes_mm(fig, 52.0, 134.5, 34.5, 41.0, W, H)
    for ax_sub, side_title, side_k, raw_k, we_k, pl_k, c_we_k, c_pl_k, show_y in [
        (ax_e1, "Test on EO input", "test_on_EO", "SingleEC_on_RawEO", "SingleEC_on_WaveEdit_EO2EC", "Pooled_2N_on_EO",
         "SingleEC_on_WaveEdit_EO2EC_minus_SingleEC_on_RawEO", "Pooled_2N_on_EO_minus_SingleEC_on_WaveEdit_EO2EC", True),
        (ax_e2, "Test on EC input", "test_on_EC", "SingleEO_on_RawEC", "SingleEO_on_WaveEdit_EC2EO", "Pooled_2N_on_EC",
         "SingleEO_on_WaveEdit_EC2EO_minus_SingleEO_on_RawEC", "Pooled_2N_on_EC_minus_SingleEO_on_WaveEdit_EC2EO", False),
    ]:
        for gx in (0.6, 0.7, 0.8):
            ax_sub.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
        for gy in (0.5, 1.5, 2.5):
            ax_sub.axhline(gy, color="#F1F5F9", lw=0.60, zorder=1)
        ax_sub.text(0.67, 3.75, side_title, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="top")
        for i, (_, dk) in enumerate(dis_order):
            arms = b2[dk][side_k]["arms"]
            v_raw, v_we, v_pl = float(arms[raw_k]["mean10_auroc"]), float(arms[we_k]["mean10_auroc"]), float(arms[pl_k]["mean10_auroc"])
            ax_sub.barh(ye[i] + bh, v_raw - 0.50, left=0.50, height=bh * 0.86, color=C_SLATE, edgecolor=TXT_BLK, lw=0.38, zorder=3)
            ax_sub.barh(ye[i],      v_we  - 0.50, left=0.50, height=bh * 0.86, color=C_BLUE,  edgecolor=TXT_BLK, lw=0.38, zorder=3)
            ax_sub.barh(ye[i] - bh, v_pl  - 0.50, left=0.50, height=bh * 0.86, color=C_PURP,  edgecolor=TXT_BLK, lw=0.38, zorder=3)
            p_we = float(b2[dk][side_k]["contrasts"][c_we_k]["all10_auroc"]["p"])
            p_pl = float(b2[dk][side_k]["contrasts"][c_pl_k]["all10_auroc"]["p"])
            if i == 0:
                ax_sub.text(v_raw + 0.006, ye[i] + bh, f"{v_raw:.3f}", fontsize=FS_S, color=TXT_BLK, va="center")
                st_we = "***" if p_we < 0.001 else ("**" if p_we < 0.01 else ("*" if p_we < 0.05 else ""))
                ax_sub.text(v_we + 0.006, ye[i], f"{v_we:.3f}{st_we}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
                st_pl = "***" if p_pl < 0.001 else ("**" if p_pl < 0.01 else ("*" if p_pl < 0.05 else ""))
                ax_sub.text(v_pl + 0.006, ye[i] - bh, f"{v_pl:.3f}{st_pl}", fontsize=FS_S, color=TXT_BLK, va="center")
            else:
                if p_we < 0.05:
                    st_we = "***" if p_we < 0.001 else ("**" if p_we < 0.01 else "*")
                    ax_sub.text(v_we + 0.008, ye[i], st_we, fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
                if p_pl < 0.05:
                    st_pl = "***" if p_pl < 0.001 else ("**" if p_pl < 0.01 else "*")
                    ax_sub.text(v_pl + 0.008, ye[i] - bh, st_pl, fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
        ax_sub.set_yticks(ye)
        ax_sub.set_yticklabels([d[0] for d in dis_order] if show_y else [], fontsize=FS_S, color=TXT_BLK)
        ax_sub.tick_params(axis="y", length=0, pad=2.0)
        ax_sub.set_xlim(0.50, 0.89); ax_sub.set_ylim(-0.55, 3.88); ax_sub.set_xticks([0.5, 0.6, 0.7, 0.8])
        ax_sub.set_xlabel("10-model AUROC (↑)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
        _style_open_ax(ax_sub)

    for lx, lfc, ltxt in [(0.02, C_SLATE, "Unedited"), (0.52, C_BLUE, "Frozen + WaveEdit"), (1.35, C_PURP, "Retrained 2×")]:
        ax_e1.add_patch(Rectangle((lx - 0.07, 1.032), 0.055, 0.058, transform=ax_e1.transAxes, facecolor=lfc, edgecolor=TXT_BLK, lw=0.45, clip_on=False))
        ax_e1.text(lx, 1.06, ltxt, transform=ax_e1.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)

    # --- Panel f (New high-density clinical deployment decision matrix: 4 disorders x 4 contrasts + regime) ---
    ax_f = _axes_mm(fig, 102.5, 136.5, 74.5, 39.0, W, H)
    ax_f.set_xlim(0, 5.45); ax_f.set_ylim(0, 4); ax_f.axis("off")
    col_headers = ["Edit vs Raw\nEO input", "Edit vs Raw\nEC input", "2× pool vs Edit\nEO input", "2× pool vs Edit\nEC input", "Clinical\nregime"]
    col_xs = [0.0, 1.0, 2.0, 3.0, 4.0]
    col_ws = [0.94, 0.94, 0.94, 0.94, 1.42]
    for c, (ch, cx, cw) in enumerate(zip(col_headers, col_xs, col_ws)):
        ax_f.text(cx + cw * 0.5, 4.14, ch, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="bottom", linespacing=1.04, clip_on=False)

    regime_info = {
        "ADHD": ("State-shared\nUse editing", "#D6ECF8"),
        "MDD":  ("Complementary\nRetrain / dual", "#E6DDF0"),
        "SCZ":  ("EO-selective\nPrefer EO", "#FCECE9"),
        "PD":   ("EC-selective\nPrefer EC", "#FCECE9"),
    }
    for r, (dl, dk) in enumerate(dis_order):
        ry = 3 - r
        ax_f.text(-0.10, ry + 0.5, dl, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="center", clip_on=False)
        c_eo_we = b2[dk]["test_on_EO"]["contrasts"]["SingleEC_on_WaveEdit_EO2EC_minus_SingleEC_on_RawEO"]["all10_auroc"]
        c_ec_we = b2[dk]["test_on_EC"]["contrasts"]["SingleEO_on_WaveEdit_EC2EO_minus_SingleEO_on_RawEC"]["all10_auroc"]
        c_eo_pl = b2[dk]["test_on_EO"]["contrasts"]["Pooled_2N_on_EO_minus_SingleEC_on_WaveEdit_EO2EC"]["all10_auroc"]
        c_ec_pl = b2[dk]["test_on_EC"]["contrasts"]["Pooled_2N_on_EC_minus_SingleEO_on_WaveEdit_EC2EO"]["all10_auroc"]
        cells = [
            (float(c_eo_we["delta"]), float(c_eo_we["p"]), "we"),
            (float(c_ec_we["delta"]), float(c_ec_we["p"]), "we"),
            (float(c_eo_pl["delta"]), float(c_eo_pl["p"]), "pl"),
            (float(c_ec_pl["delta"]), float(c_ec_pl["p"]), "pl"),
        ]
        for c, (val, pv, kind) in enumerate(cells):
            if pv >= 0.05:
                fc = "#F8FAFC"
            elif val < 0:
                fc = "#F9D6D2" if abs(val) >= 0.04 else "#FCECE9"
            elif kind == "we":
                fc = "#C8E2F2" if val >= 0.03 else "#E2F0FA"
            else:
                fc = "#DDD2EC" if val >= 0.06 else "#EFEAF7"
            ax_f.add_patch(Rectangle((col_xs[c] + 0.02, ry + 0.07), col_ws[c], 0.86, fc=fc, ec=TXT_BLK, lw=0.40, zorder=2))
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            ax_f.text(col_xs[c] + col_ws[c] * 0.5, ry + 0.5, f"{_fmt_signed(val)}{star}", fontsize=FS_S,
                      fontweight="bold" if pv < 0.05 else "normal", color=TXT_BLK, ha="center", va="center", zorder=3)
        reg_txt, reg_fc = regime_info[dl]
        ax_f.add_patch(Rectangle((col_xs[4] + 0.02, ry + 0.07), col_ws[4], 0.86, fc=reg_fc, ec=TXT_BLK, lw=0.45, zorder=2))
        ax_f.text(col_xs[4] + col_ws[4] * 0.5, ry + 0.5, reg_txt, fontsize=FS_S, fontweight="bold", color=TXT_BLK,
                  ha="center", va="center", linespacing=1.08, zorder=3)
    ax_f.text(2.72, -0.25, r"10-model AUROC contrast (*$\mathit{P}$ < 0.05, **$\mathit{P}$ < 0.01, ***$\mathit{P}$ < 0.001)",
              fontsize=FS_S, color=TXT_BLK, ha="center", va="top", clip_on=False)

    save_and_audit(fig, "Fig4_disease_boundaries", dpi=600)


if __name__ == "__main__":
    build_fig4()
