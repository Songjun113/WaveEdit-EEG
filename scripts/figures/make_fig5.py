#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 5 (Scheme A — 100% Preserved User-Approved Core Panels + 3x3 High-Density npjDM Grid):
  180.0 x 184.0 mm full-page 9-panel layout (a-i), ~76% active data area.

  Row 1 [Safety governance: blind automatic eye gating, 6x5 matrix & dementia protection]:
    a: Preserved 4-s blind detection AUROC (top) + 6-cohort EC off-target dumbbells (bottom)
    b: Full 6-cohort x 5-detector clinical alert EC off-target activation matrix (30 cells, %)
    c: Preserved dementia false-EO reduction arrows (top) + 0%-100% unlabeled EO titration (bottom)
  Row 2 [Real-world psychiatric outpatient archive (9,282 first visits & 1,065 repeat pairs)]:
    d: Preserved 16-s & 32-s short-record outpatient exclusion (n = 999: 15.3% -> 3.7% -> 0%)
    e: Preserved 1,065-pair hospital repeat-visit brain-age ICC(A,1) & pair retention across 6 pipelines
    f: 1,065-pair inter-visit absolute brain-age difference |ΔAge| (16.92 -> 7.91 yr, -53.2%)
  Row 3 [Edge pure-CPU deployment & parameter footprint (4 threads, batch = 1)]:
    g: Preserved pure-CPU clinical latency bars (0.22 s 32-s E2E, 0.64 s 5-min unified, 1.30 s 5-min E2E)
    h: Module-by-module pure-CPU 4-thread latency breakdown (32-s vs 5-min, log ms)
    i: Preserved log-scale parameter footprint vs frozen EEG foundation models (router = 112 params, 6.6 KiB)

Design discipline (locked with Figs. 1-4):
  - 100% pure black text (#111827) across every text span
  - Strictly 3 base font sizes: FS_L = 7.4, FS_M = 5.9, FS_S = 5.1 pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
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
C_CORAL = "#C44536"
C_PURP = "#8B6BAF"
C_SLATE = "#94A3B8"


def _axes_mm(fig: plt.Figure, x: float, y_top: float, w: float, h: float, W: float, H: float) -> plt.Axes:
    return fig.add_axes([x / W, 1.0 - (y_top + h) / H, w / W, h / H])


def _header_bar(fig: plt.Figure, x: float, y_top: float, w: float, letter: str, title: str, bg: str, W: float, H: float) -> None:
    ax = _axes_mm(fig, x, y_top, w, 4.3, W, H)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=bg, edgecolor="none", zorder=1))
    ax.text(0.014, 0.50, letter, fontsize=FS_L, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)
    off_x = 0.055 if w >= 62 else (0.068 if w >= 52 else 0.075)
    ax.text(0.014 + off_x, 0.50, title, fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=2)


def _style_open_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TXT_BLK); ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_color(TXT_BLK); ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(colors=TXT_BLK, width=0.60, length=2.2, labelsize=FS_S, pad=1.6)


def build_fig5() -> None:
    apply_nature_style()

    r54 = json.loads((RES_DIR / "step54a_router_audit.json").read_text(encoding="utf-8"))["router_audit"]
    s44 = json.loads((RES_DIR / "step44_pathology_safe_router_and_v4_crosscenter.json").read_text(encoding="utf-8"))
    s51_ex = json.loads((RES_DIR / "step51_q4_q6_q8_q9_audit.json").read_text(encoding="utf-8"))["b4_t21_t22_damping_and_duration"]["t21_psyeeg_duration_exclusion_curves"]
    s52_out = json.loads((RES_DIR / "step52_q1_q7_q8_q10_audit.json").read_text(encoding="utf-8"))["b4_t23_longitudinal_icc_and_variance_decomp"]["psyeeg_multi_visit_variance_decomp"]
    s17_pan = json.loads((RES_DIR / "step17_psyeeg_9284_hospital_deployment.json").read_text(encoding="utf-8"))["eo_prevalence_panorama"]
    c54 = json.loads((RES_DIR / "step54c_cpu_deployment_benchmark.json").read_text(encoding="utf-8"))
    s55_td = json.loads((RES_DIR / "step55_reviewer_remediation_audit.json").read_text(encoding="utf-8"))["e3_pd_calibration_and_router3src"]["zero_exposure_3src_router_tdbrain"]["TDBRAIN_MDD"]
    s57 = json.loads((RES_DIR / "step57_sol_remediation_and_protgate.json").read_text(encoding="utf-8"))
    s58b = json.loads((RES_DIR / "step58b_huaxi_external_ec_audit.json").read_text(encoding="utf-8"))

    W, H = 180.0, 184.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    # =========================================================================
    # ROW 1 (y = 1.5 .. 71.0 mm): a (Blind gating) | b (6x5 Matrix) | c (Dementia & Titration)
    # =========================================================================
    _header_bar(fig, 2.0,   1.5, 54.0, "a", "Blind automatic eye gating",         "#E9EFF5", W, H)
    _header_bar(fig, 58.5,  1.5, 65.5, "b", "Clinical closed-eyes off-target rate","#E9EFF5", W, H)
    _header_bar(fig, 126.5, 1.5, 51.5, "c", "Safety modes & mixed titration",     "#E9EFF5", W, H)

    # --- Panel a (Preserved 4-s AUROC top + 6-cohort off-target dumbbells bottom) ---
    wsd = r54["within_state_detection"]
    auroc_rows = [
        ("Eye",         wsd["eye_EXT5_zeroshot"]["m4_conjoint_window_auroc"], C_BLUE),
        ("Fatigue",     wsd["fatigue_Dortmund_EC_joint"]["oof_window_auroc"], C_CORAL),
        ("Sleep loss",  wsd["sleep_ds004902_EC_joint"]["oof_window_auroc"],   C_CORAL),
        ("Active task", wsd["task_Mumtaz_joint"]["oof_window_auroc"],         C_CORAL),
    ]
    ax_a1 = _axes_mm(fig, 16.5, 7.5, 38.5, 20.5, W, H)
    ya1 = np.arange(len(auroc_rows))[::-1]
    for gx in (0.6, 0.7, 0.8, 0.9):
        ax_a1.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_a1.axvline(0.50, color=TXT_BLK, lw=0.65, ls="--", zorder=2)
    ax_a1.barh(ya1, [r[1] - 0.50 for r in auroc_rows], left=0.50, height=0.58,
               color=[r[2] for r in auroc_rows], edgecolor=TXT_BLK, lw=0.48, zorder=3)
    for i, (_, val, _) in enumerate(auroc_rows):
        ax_a1.text(val + 0.012, ya1[i], f"{val:.3f}", fontsize=FS_S, fontweight="bold" if i == 0 else "normal", color=TXT_BLK, va="center")
    ax_a1.set_yticks(ya1); ax_a1.set_yticklabels([r[0] for r in auroc_rows], fontsize=FS_S, color=TXT_BLK)
    ax_a1.tick_params(axis="y", length=0, pad=2.0)
    ax_a1.set_xlim(0.50, 1.01); ax_a1.set_ylim(-0.55, 3.55); ax_a1.set_xticks([0.5, 0.7, 0.9])
    ax_a1.set_xlabel("4-s detection AUROC", fontsize=FS_S, color=TXT_BLK, labelpad=1.0)
    _style_open_ax(ax_a1)

    off = r54["clinical_ec_off_target_activation"]
    # Replace TDBRAIN MDD eye-router cells with strictly zero-exposure 3-cohort router (Step 55 E3: 2.55% conjoint, 15.38% spec)
    off["TDBRAIN_MDD_vs_HC_MDD"] = dict(off["TDBRAIN_MDD_vs_HC_MDD"])
    off["TDBRAIN_MDD_vs_HC_MDD"]["eye_m4_conjoint_ge050"] = float(s55_td["zero_exposure_3src_conjoint_ge050"])
    off["TDBRAIN_MDD_vs_HC_MDD"]["eye_spec_only_ge050"] = float(s55_td["zero_exposure_3src_spec_only_ge050"])
    off_rows = [
        ("CN",  "ds004504_CN"),
        ("AD",  "ds004504_AD"),
        ("FTD", "ds004504_FTD"),
        ("SCZ", "ASEEG_SCZ_vs_HC_SCZ"),
        ("PD",  "EXT5_ds003490_PD_vs_HC_PD"),
        ("MDD*", "TDBRAIN_MDD_vs_HC_MDD"),
    ]
    ax_a2 = _axes_mm(fig, 14.5, 38.0, 40.5, 25.5, W, H)
    ya2 = np.arange(len(off_rows))[::-1]
    for gx in (20, 40, 60, 80):
        ax_a2.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    eye_v = [100.0 * off[k]["eye_m4_conjoint_ge050"] for _, k in off_rows]
    non_v = [100.0 * off[k]["any_noneye_blind_alarm_at_sens80_thr"] for _, k in off_rows]
    for i, (ev, nv) in enumerate(zip(eye_v, non_v)):
        ax_a2.plot([ev, nv], [ya2[i], ya2[i]], color="#CBD5E1", lw=1.1, zorder=2)
    ax_a2.scatter(eye_v, ya2, s=16, facecolor=C_BLUE, edgecolor=TXT_BLK, lw=0.45, zorder=4)
    ax_a2.scatter(non_v, ya2, s=16, facecolor=C_CORAL, edgecolor=TXT_BLK, lw=0.45, zorder=4)
    # Rule 5: explicit dot color legend directly above ax_a2 (replacing Auto/Ctx summary text)
    ax_a2.scatter([0.04], [1.08], transform=ax_a2.transAxes, s=14, facecolor=C_BLUE, edgecolor=TXT_BLK, lw=0.45, clip_on=False)
    ax_a2.text(0.10, 1.08, "Eye gate", transform=ax_a2.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_a2.scatter([0.48], [1.08], transform=ax_a2.transAxes, s=14, facecolor=C_CORAL, edgecolor=TXT_BLK, lw=0.45, clip_on=False)
    ax_a2.text(0.54, 1.08, "Non-eye blind", transform=ax_a2.transAxes, fontsize=FS_S, color=TXT_BLK, ha="left", va="center", clip_on=False)
    ax_a2.set_yticks(ya2); ax_a2.set_yticklabels([r[0] for r in off_rows], fontsize=FS_S, color=TXT_BLK)
    ax_a2.tick_params(axis="y", length=0, pad=2.0)
    ax_a2.set_xlim(-5, 104); ax_a2.set_ylim(-0.60, 5.55); ax_a2.set_xticks([0, 25, 50, 75, 100])
    ax_a2.set_xlabel("Off-target EC alarm (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.0)
    _style_open_ax(ax_a2)

    # --- Panel b: Full 6-cohort x 5-detector clinical EC off-target heatmap matrix (30 cells) ---
    off_cols = [
        ("Eye\ngate", "eye_m4_conjoint_ge050"),
        ("Eye\nspec.", "eye_spec_only_ge050"),
        ("Sleep\nblind", "sd_ec_joint_ge050"),
        ("Fat.\nblind", "fatigue_ec_joint_ge050"),
        ("Any\nnon-eye", "any_noneye_blind_alarm_at_sens80_thr"),
    ]
    ax_b = _axes_mm(fig, 73.5, 13.5, 49.5, 51.0, W, H)
    ax_b.set_xlim(0, 5); ax_b.set_ylim(0, 6); ax_b.axis("off")
    for c, (cl, _) in enumerate(off_cols):
        ax_b.text(c + 0.5, 6.14, cl, fontsize=FS_S, fontweight="bold" if c in (0, 4) else "normal",
                  color=TXT_BLK, ha="center", va="bottom", linespacing=1.02, clip_on=False)
    for r, (rl, rk) in enumerate(off_rows):
        ry = 5 - r
        ax_b.text(-0.10, ry + 0.5, rl, fontsize=FS_S, color=TXT_BLK, ha="right", va="center", clip_on=False)
        for c, (_, ck) in enumerate(off_cols):
            v = 100.0 * off[rk][ck]
            fc = "#F5B7B1" if v >= 70 else ("#FCE4D6" if v >= 35 else ("#E6F2FA" if v <= 15 else "#F8FAFC"))
            ax_b.add_patch(Rectangle((c + 0.03, ry + 0.06), 0.94, 0.88, fc=fc,
                                     ec=C_BLUE_DK if c == 0 else TXT_BLK, lw=0.70 if c == 0 else 0.35, zorder=2))
            ax_b.text(c + 0.5, ry + 0.5, f"{v + 1e-6:.1f}", fontsize=FS_S, fontweight="bold" if c in (0, 4) else "normal",
                      color=TXT_BLK, ha="center", va="center", zorder=3)
    ax_b.text(2.5, -0.35, "Alert clinical EC off-target rate (%)", fontsize=FS_S, color=TXT_BLK, ha="center", va="top", clip_on=False)

    # --- Panel c (Top: Dementia + External Hospital B [WCH, n=2,711] Spec -> Gate -> Prot. safety modes) ---
    dem57 = s57["dementia_protgate_and_flips"]["window_stats_by_group"]
    hx_all = s58b["router_audit_on_raw_ec"]["all_ec"]["flag_ge050"]
    dem_rows = [
        ("AD",     100.0 * dem57["AD"]["flag_ge050"]["Spec_Only"],  100.0 * dem57["AD"]["flag_ge050"]["M4_Orig"],  100.0 * dem57["AD"]["flag_ge050"]["M4_Prot"]),
        ("FTD",    100.0 * dem57["FTD"]["flag_ge050"]["Spec_Only"], 100.0 * dem57["FTD"]["flag_ge050"]["M4_Orig"], 100.0 * dem57["FTD"]["flag_ge050"]["M4_Prot"]),
        ("CN",     100.0 * dem57["CN"]["flag_ge050"]["Spec_Only"],  100.0 * dem57["CN"]["flag_ge050"]["M4_Orig"],  100.0 * dem57["CN"]["flag_ge050"]["M4_Prot"]),
        ("Hosp.B", 100.0 * hx_all["Spec_Only"],                     100.0 * hx_all["M4_Orig"],                     100.0 * hx_all["M4_Prot"]),
    ]
    ax_c1 = _axes_mm(fig, 137.0, 7.5, 40.0, 22.5, W, H)
    yc1 = np.arange(len(dem_rows))[::-1]
    for gx in (20, 40, 60):
        ax_c1.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    for i, (_, sp_v, m4_v, pr_v) in enumerate(dem_rows):
        ax_c1.plot([pr_v, sp_v], [yc1[i], yc1[i]], color="#CBD5E1", lw=1.05, zorder=2)
        ax_c1.plot([pr_v, m4_v], [yc1[i], yc1[i]], color=C_TEAL, lw=1.25, zorder=3)
        ax_c1.scatter([sp_v], [yc1[i]], s=16, facecolor="white", edgecolor=TXT_BLK, lw=0.65, zorder=4, label="Spec." if i == 0 else None)
        ax_c1.scatter([m4_v], [yc1[i]], s=17, facecolor=C_BLUE,  edgecolor=TXT_BLK, lw=0.45, zorder=5, label="Gate" if i == 0 else None)
        ax_c1.scatter([pr_v], [yc1[i]], s=18, marker="D", facecolor=C_TEAL, edgecolor=TXT_BLK, lw=0.42, zorder=6, label="Safe" if i == 0 else None)
        ax_c1.text(sp_v + 2.0, yc1[i], f"{sp_v:.1f}", fontsize=FS_S - 0.2, color=TXT_BLK, va="center", ha="left")
        ax_c1.text(pr_v - 2.0, yc1[i], f"{pr_v:.1f}", fontsize=FS_S - 0.2, fontweight="bold", color=TXT_BLK, va="center", ha="right")
    leg_c1 = ax_c1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                          fontsize=FS_S - 0.3, handletextpad=0.18, borderpad=0.08, labelspacing=0.08)
    leg_c1.get_frame().set_linewidth(0.40); leg_c1.get_frame().set_boxstyle("square,pad=0.06")
    ax_c1.set_yticks(yc1); ax_c1.set_yticklabels([r[0] for r in dem_rows], fontsize=FS_S, color=TXT_BLK)
    ax_c1.tick_params(axis="y", length=0, pad=2.0)
    ax_c1.set_xlim(-12.0, 72.0); ax_c1.set_ylim(-0.60, 3.60); ax_c1.set_xticks([0, 20, 40, 60])
    ax_c1.set_xlabel("False EO on true EC (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.0)
    _style_open_ax(ax_c1)

    titr = s44["part1b_eo_titration_m4"]["ext5_brain_age_mean10_mae"]
    eo_pcts = [0, 25, 50, 75, 100]
    y_raw = [titr[f"eo_{p}pct"]["Raw"] for p in eo_pcts]
    y_m4 = [titr[f"eo_{p}pct"]["Pathology_Safe_M4"] for p in eo_pcts]
    ax_c2 = _axes_mm(fig, 138.0, 38.5, 39.0, 25.0, W, H)
    for gy in (13, 14, 15, 16):
        ax_c2.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    ax_c2.plot(eo_pcts, y_raw, color=C_SLATE, marker="o", ms=3.0, lw=1.25, ls="--", label="Unedited", zorder=3)
    ax_c2.plot(eo_pcts, y_m4, color=C_BLUE, marker="s", ms=3.2, lw=1.40, label="Gate", zorder=4)
    ax_c2.text(103, y_raw[-1], f"{y_raw[-1]:.2f}", fontsize=FS_S, color=TXT_BLK, ha="left", va="center")
    ax_c2.text(103, y_m4[-1], f"{y_m4[-1]:.2f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    leg_c2 = ax_c2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                          fontsize=FS_S, handlelength=1.2, handletextpad=0.30, borderpad=0.10, labelspacing=0.10)
    leg_c2.get_frame().set_linewidth(0.40); leg_c2.get_frame().set_boxstyle("square,pad=0.08")
    ax_c2.set_xlim(-5, 124); ax_c2.set_ylim(12.3, 16.3)
    ax_c2.set_xticks([0, 50, 100]); ax_c2.set_xticklabels(["0%", "50%", "100%"], fontsize=FS_S, color=TXT_BLK)
    ax_c2.set_yticks([13, 14, 15, 16]); ax_c2.set_ylabel("MAE (yr)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    ax_c2.set_xlabel("Unlabeled EO fraction", fontsize=FS_S, color=TXT_BLK, labelpad=1.0)
    _style_open_ax(ax_c2)

    # =========================================================================
    # ROW 2 (y = 72.5 .. 127.0 mm): Real-World Outpatient Archive (9,282 visits & 1,065 repeat pairs)
    # =========================================================================
    _header_bar(fig, 2.0,   72.5, 58.0, "d", "Outpatient mixed eye state",          "#EAF3F0", W, H)
    _header_bar(fig, 62.0,  72.5, 48.0, "e", "Short-record exclusion",              "#EAF3F0", W, H)
    _header_bar(fig, 112.0, 72.5, 66.0, "f", "Repeat-visit reliability & drift",    "#EAF3F0", W, H)

    # --- Panel d (9,282 psychiatric outpatient archive non-compliance panorama by diagnosis) ---
    by_dx = s17_pan["by_diagnosis_en"]
    dx_rows = [
        ("Bipolar", float(by_dx["Bipolar"]["pct_ge30_eo"]),       C_CORAL),
        ("SCZ",     float(by_dx["Schizophrenia"]["pct_ge30_eo"]), C_CORAL),
        ("Anxiety", float(by_dx["Anxiety"]["pct_ge30_eo"]),       C_BLUE_LT),
        ("MDD",     float(by_dx["Depression"]["pct_ge30_eo"]),    C_BLUE_LT),
        ("OCD",     float(by_dx["OCD"]["pct_ge30_eo"]),           C_SLATE),
        ("HC",      float(by_dx["HC"]["pct_ge30_eo"]),            C_TEAL),
    ]
    yd = np.arange(len(dx_rows))[::-1]
    ax_d = _axes_mm(fig, 14.5, 79.5, 44.5, 40.5, W, H)
    for gx in (10, 20, 30, 40):
        ax_d.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    overall_ge30 = float(s17_pan["pct_patients_ge30_eo"])
    ax_d.axvline(overall_ge30, color=TXT_BLK, lw=0.75, ls="--", zorder=2)
    ax_d.barh(yd, [r[1] for r in dx_rows], height=0.56, color=[r[2] for r in dx_rows], edgecolor=TXT_BLK, lw=0.45, zorder=3)
    for i, (_, val, _) in enumerate(dx_rows):
        ax_d.text(val + 1.0, yd[i], f"{val:.1f}%", fontsize=FS_S, fontweight="bold" if i < 2 else "normal",
                  color=TXT_BLK, va="center",
                  bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none"), zorder=4)
    ax_d.text(overall_ge30 + 1.2, 0.05, f"All {overall_ge30:.1f}%", fontsize=FS_S, fontweight="bold",
              color=TXT_BLK, ha="left", va="center",
              bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none"), zorder=5)
    ax_d.set_yticks(yd); ax_d.set_yticklabels([r[0] for r in dx_rows], fontsize=FS_S, color=TXT_BLK)
    ax_d.tick_params(axis="y", length=0, pad=2.0)
    ax_d.set_xlim(0.0, 50.5); ax_d.set_ylim(-0.55, 5.55); ax_d.set_xticks([0, 10, 20, 30, 40, 50])
    ax_d.set_xlabel("Visits with ≥30% EO epochs (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_d)

    # --- Panel e (Preserved short-record outpatient exclusion 16s & 32s) ---
    ex16, ex32 = s51_ex["16s"], s51_ex["32s"]
    ax_e = _axes_mm(fig, 70.5, 79.5, 38.5, 40.5, W, H)
    for gy in (5, 10, 15):
        ax_e.axhline(gy, color="#E2E8F0", lw=0.45, zorder=1)
    xe = np.array([0.0, 1.30]); bw = 0.28
    v_sp = [100.0 * ex16["pspec_zero_win_excl_rate"], 100.0 * ex32["pspec_zero_win_excl_rate"]]
    v_m4 = [100.0 * ex16["m4_zero_win_excl_rate"], 100.0 * ex32["m4_zero_win_excl_rate"]]
    ax_e.bar(xe - bw, v_sp, width=bw, color=C_CORAL, edgecolor=TXT_BLK, lw=0.48, zorder=3, label="Spec. disc.")
    ax_e.bar(xe,      v_m4, width=bw, color=C_BLUE_LT, edgecolor=TXT_BLK, lw=0.48, zorder=3, label="Gate disc.")
    ax_e.bar(xe + bw, [0.0, 0.0], width=bw, color=C_BLUE, edgecolor=TXT_BLK, lw=0.48, zorder=3, label="Soft editing")
    for i in range(2):
        ax_e.plot([xe[i] + bw * 0.52, xe[i] + bw * 1.48], [0.16, 0.16], color=C_BLUE, lw=1.6, zorder=4)
        ax_e.text(xe[i] - bw, v_sp[i] + 0.45, f"{v_sp[i]:.1f}%", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom")
        ax_e.text(xe[i],      v_m4[i] + 0.45, f"{v_m4[i]:.1f}%", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom")
        ax_e.text(xe[i] + bw, 0.55, "0%", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="bottom")
    leg_e = ax_e.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                        fontsize=FS_S, handlelength=0.85, borderpad=0.08, labelspacing=0.10)
    leg_e.get_frame().set_linewidth(0.40); leg_e.get_frame().set_boxstyle("square,pad=0.06")
    ax_e.set_xlim(-0.55, 1.85); ax_e.set_ylim(0.0, 19.0)
    ax_e.set_xticks(xe); ax_e.set_xticklabels(["16-s clip", "32-s clip"], fontsize=FS_S, color=TXT_BLK)
    ax_e.set_yticks([0, 5, 10, 15]); ax_e.set_ylabel("Excluded (%)", fontsize=FS_S, color=TXT_BLK, labelpad=1.2)
    _style_open_ax(ax_e)

    # --- Panel f (Shared-y dual-subplot: True 2-stage cascade ablation on 1,065 repeat pairs from step57) ---
    cas = s57["hospital_1065_cascade"]["arms"]
    out_rows = [
        ("Raw",            "Raw",                         C_CORAL),
        ("Unfiltered soft","Joint_SoftEdit_NoPreDespike", C_PURP),
        ("Hybrid soft",    "Step52_Hybrid_M4Soft",        C_BLUE_LT),
        ("Spike only",     "Despike_Only",                C_SLATE),
        ("Spike → Gate",   "Despike_Then_M4Orig_SoftEdit",C_BLUE),
        ("Spike → Safe",   "Despike_Then_M4Prot_SoftEdit",C_TEAL),
    ]
    yf = np.arange(len(out_rows))[::-1]
    ax_f1 = _axes_mm(fig, 127.5, 79.5, 22.0, 40.5, W, H)
    ax_f2 = _axes_mm(fig, 153.5, 79.5, 24.0, 40.5, W, H)

    # f1: Brain-age ICC(A,1)
    for gx in (0.2, 0.4, 0.6):
        ax_f1.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_f1.barh(yf, [cas[k]["icc_a1"] for _, k, _ in out_rows], height=0.56,
               color=[c for _, _, c in out_rows], edgecolor=TXT_BLK, lw=0.45, zorder=3)
    for i, (_, k, _) in enumerate(out_rows):
        v = cas[k]["icc_a1"]
        ax_f1.text(v + 0.02, yf[i], f"{v:.3f}", fontsize=FS_S, fontweight="bold" if i >= 4 else "normal", color=TXT_BLK, va="center")
    ax_f1.set_yticks(yf); ax_f1.set_yticklabels([r[0] for r in out_rows], fontsize=FS_S, color=TXT_BLK)
    ax_f1.tick_params(axis="y", length=0, pad=1.8)
    ax_f1.set_xlim(0.0, 0.78); ax_f1.set_ylim(-0.55, 5.55); ax_f1.set_xticks([0.0, 0.3, 0.6])
    ax_f1.set_xlabel("Brain-age ICC", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_f1)

    # f2: Inter-visit |ΔAge| (yr, ↓) sharing identical y-order
    for gx in (5, 10, 15):
        ax_f2.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_f2.barh(yf, [cas[k]["mean_abs_diff_yr"] for _, k, _ in out_rows], height=0.56,
               color=[c for _, _, c in out_rows], edgecolor=TXT_BLK, lw=0.45, zorder=3)
    for i, (_, k, _) in enumerate(out_rows):
        v = cas[k]["mean_abs_diff_yr"]
        ax_f2.text(v + 0.45, yf[i], f"{v:.2f}", fontsize=FS_S, fontweight="bold" if i >= 4 else "normal", color=TXT_BLK, va="center")
    ax_f2.set_yticks(yf); ax_f2.set_yticklabels([])
    ax_f2.tick_params(axis="y", length=0)
    ax_f2.set_xlim(0.0, 22.5); ax_f2.set_ylim(-0.55, 5.55); ax_f2.set_xticks([0, 8, 16])
    ax_f2.set_xlabel("Mean |ΔAge| (yr, ↓)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_f2)

    # =========================================================================
    # ROW 3 (y = 129.0 .. 182.5 mm): Pure-CPU Clinical Latency, Module Breakdown & Footprint
    # =========================================================================
    _header_bar(fig, 2.0,   129.0, 52.0, "g", "Pure-CPU clinical latency",    "#F1EEF6", W, H)
    _header_bar(fig, 56.5,  129.0, 63.5, "h", "Module latency breakdown",     "#F1EEF6", W, H)
    _header_bar(fig, 122.5, 129.0, 55.5, "i", "Model parameter footprint",    "#F1EEF6", W, H)

    # --- Panel g (Preserved 3 key CPU latencies) ---
    t32 = c54["benchmarks"]["cpu_4thread"]["timings"]["32s_8ep"]
    t5m = c54["benchmarks"]["cpu_4thread"]["timings"]["5min_75ep"]
    lat_bars = [
        ("32-s full",    t32["E2E_M4_plus_WaveEdit_v4_Full"]["median_ms"] / 1000.0,       C_TEAL),
        ("5-min unified",t5m["WaveEdit_MultiState_4Axis_OracleCond"]["median_ms"] / 1000.0, C_BLUE),
        ("5-min full",   t5m["E2E_M4_plus_WaveEdit_v4_Full"]["median_ms"] / 1000.0,       C_BLUE_DK),
    ]
    ax_g = _axes_mm(fig, 16.5, 136.0, 36.5, 39.5, W, H)
    yg = np.arange(len(lat_bars))[::-1]
    for gx in (0.4, 0.8, 1.2):
        ax_g.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_g.barh(yg, [r[1] for r in lat_bars], height=0.52, color=[r[2] for r in lat_bars], edgecolor=TXT_BLK, lw=0.50, zorder=3)
    for i, (_, sec, _) in enumerate(lat_bars):
        ax_g.text(sec + 0.04, yg[i], f"{sec:.2f} s", fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
    ax_g.set_yticks(yg); ax_g.set_yticklabels([r[0] for r in lat_bars], fontsize=FS_S, color=TXT_BLK)
    ax_g.tick_params(axis="y", length=0, pad=2.0)
    ax_g.set_xlim(0.0, 1.72); ax_g.set_ylim(-0.55, 2.55); ax_g.set_xticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax_g.set_xlabel("Median latency (s)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_g)

    # --- Panel h (Full 6-module pure-CPU log-ms breakdown: 32-s vs 5-min) ---
    lat_rows = [
        ("Gate router",  "M4_Router_Only"),
        ("Linear FIR",   "WaveEdit_v4_PhysOnly_ZeroFIR"),
        ("Unified 4-st", "WaveEdit_MultiState_4Axis_OracleCond"),
        ("Fast edit",    "WaveEdit_v4_NoFlow_Fast"),
        ("Full edit",    "WaveEdit_v4_Full"),
        ("End-to-end",   "E2E_M4_plus_WaveEdit_v4_Full"),
    ]
    ax_h = _axes_mm(fig, 73.5, 136.0, 45.5, 39.5, W, H)
    yh = np.arange(len(lat_rows))[::-1]
    for gx in (30, 100, 300, 1000):
        ax_h.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    v32 = [t32[k]["median_ms"] for _, k in lat_rows]
    v5m = [t5m[k]["median_ms"] for _, k in lat_rows]
    ax_h.barh(yh + 0.16, v32, height=0.28, color=C_BLUE_LT, edgecolor=TXT_BLK, lw=0.42, zorder=3, label="32-s")
    ax_h.barh(yh - 0.16, v5m, height=0.28, color=C_BLUE,    edgecolor=TXT_BLK, lw=0.42, zorder=3, label="5-min")
    for i, (a, b) in enumerate(zip(v32, v5m)):
        ax_h.text(a * 1.12, yh[i] + 0.16, f"{a:.0f}", fontsize=FS_S, color=TXT_BLK, va="center")
        ax_h.text(b * 1.12, yh[i] - 0.16, f"{b/1000:.2f} s" if b >= 1000 else f"{b:.0f}", fontsize=FS_S, fontweight="bold", color=TXT_BLK, va="center")
    leg_h = ax_h.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=TXT_BLK, framealpha=1.0,
                        fontsize=FS_S, handlelength=1.0, borderpad=0.10, labelspacing=0.10)
    leg_h.get_frame().set_linewidth(0.40); leg_h.get_frame().set_boxstyle("square,pad=0.08")
    ax_h.set_xscale("log")
    ax_h.set_yticks(yh); ax_h.set_yticklabels([r[0] for r in lat_rows], fontsize=FS_S, color=TXT_BLK)
    ax_h.tick_params(axis="y", length=0, pad=2.0)
    ax_h.set_xlim(20, 4200); ax_h.set_xticks([30, 100, 300, 1000]); ax_h.set_xticklabels(["30", "100", "300", "1 s"], fontsize=FS_S, color=TXT_BLK)
    ax_h.set_xlabel("Latency (ms, log scale)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_h)

    # --- Panel i (Preserved log-scale parameter footprint vs FMs) ---
    dep = c54["footprint"]["deploy_only_bundles"]
    fms = c54["footprint"]["reference_frozen_foundation_models_params"]
    param_rows = [
        ("Unified 4-st", dep["WaveEdit_MultiState_4Axis_Unified"]["params_total"], C_TEAL),
        ("WaveEdit",     dep["WaveEdit_v4_SingleDir_Full"]["params"],              C_BLUE),
        ("BIOT",         fms["BIOT"],                                               C_SLATE),
        ("LaBraM",       fms["LaBraM"],                                             C_SLATE),
        ("EEGPT",        fms["EEGPT"],                                              C_SLATE),
        ("NeuroRVQ",     fms["NeuroRVQ"],                                           C_SLATE),
    ]
    ax_i = _axes_mm(fig, 138.0, 136.0, 39.0, 39.5, W, H)
    yi = np.arange(len(param_rows))[::-1]
    for gx in (1e5, 1e6, 1e7, 1e8):
        ax_i.axvline(gx, color="#E2E8F0", lw=0.45, zorder=1)
    ax_i.barh(yi, [r[1] for r in param_rows], height=0.56, color=[r[2] for r in param_rows], edgecolor=TXT_BLK, lw=0.48, zorder=3)
    for j, (_, pcnt, _) in enumerate(param_rows):
        pstr = f"{pcnt/1e6:.1f}M" if pcnt >= 1e6 else f"{pcnt/1e3:.0f}K"
        ax_i.text(pcnt * 1.24, yi[j], pstr, fontsize=FS_S, fontweight="bold" if j < 2 else "normal", color=TXT_BLK, va="center")
    ax_i.set_xscale("log")
    ax_i.set_yticks(yi); ax_i.set_yticklabels([r[0] for r in param_rows], fontsize=FS_S, color=TXT_BLK)
    ax_i.tick_params(axis="y", length=0, pad=2.0)
    ax_i.set_xlim(1e5, 5e8); ax_i.set_ylim(-0.55, 5.55)
    ax_i.set_xticks([1e5, 1e6, 1e7, 1e8]); ax_i.set_xticklabels(["100K", "1M", "10M", "100M"], fontsize=FS_S, color=TXT_BLK)
    ax_i.set_xlabel("Parameters (log scale)", fontsize=FS_S, color=TXT_BLK, labelpad=1.5)
    _style_open_ax(ax_i)

    save_and_audit(fig, "Fig5_safety_outpatient_cpu", dpi=600)


if __name__ == "__main__":
    build_fig5()
