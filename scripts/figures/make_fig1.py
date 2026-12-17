#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 1 (Message-First Redesign): Clinical problem, pre-inference architecture,
validation scope, and deployment simplicity (180 mm double-column width).

Narrative arc (exact 4-beat match to finalized Abstract):
  a) Why editing is needed: prescribed model states vs routine clinic mismatch -> 2 failure modes
  b) How WaveEdit-EEG works: continuous EEG trace through 3 pre-inference steps, model- & label-agnostic
  c) Validation breadth: 20 cohorts (3,218 public + 9,282 outpatient), 8 disorders, 10 decoders
  d) Deployment simplicity: 1 state-conditioned model for 4 states + 1.30 s per 5-min EEG on CPU
"""
from __future__ import annotations

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc, Polygon, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

from theme_v7 import (
    DOUBLE_COL_IN, FIG_DIR, PALETTE, RES_DIR,
    apply_nature_style, save_and_audit,
)

DARK_SUB = "#334155"
SLATE_BG = "#F1F5F9"
SLATE_EC = "#94A3B8"
GREEN_BG = "#E4F4F0"
GREEN_DK = "#1B6B5B"
ORANGE_BG = "#FCECE9"
HARM_C = "#C44536"
HARM_LT = "#FCECE9"
HARM_BD = "#E28378"
TGT_C = "#4EA693"
TGT_LT = "#E4F4F0"
TGT_SW = "#D6EFE8"

# Strict publication monochrome typography + 3-size hierarchy across the entire Figure 1
TXT_BLK = "#111827"  # 100% pure crisp black text across all panels (zero grey / rainbow fonts)
FS_L = 7.8   # Tier 1: panel letters (a-d), panel titles
FS_M = 6.2   # Tier 2: header bars, primary operator / section titles, math operator glyphs
FS_S = 5.4   # Tier 3: subtitles, parameter/variable labels, ticks, annotations


def _axes_mm(
    fig: plt.Figure, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float,
    fig_w_mm: float, fig_h_mm: float,
) -> plt.Axes:
    """Place an Axes at exact physical millimeter coordinates (top-down y, zero letterboxing)."""
    return fig.add_axes([
        x_mm / fig_w_mm,
        1.0 - (y_top_mm + h_mm) / fig_h_mm,
        w_mm / fig_w_mm,
        h_mm / fig_h_mm,
    ])


def _crop_clean_rgba(img: Image.Image, box_frac: tuple[float, float, float, float], bg_thr: int = 247) -> np.ndarray:
    W, H = img.size
    crop = img.crop((int(W * box_frac[0]), int(H * box_frac[1]), int(W * box_frac[2]), int(H * box_frac[3]))).convert("RGBA")
    arr = np.array(crop)
    is_bg = (arr[:, :, 0] >= bg_thr) & (arr[:, :, 1] >= bg_thr) & (arr[:, :, 2] >= bg_thr)
    arr[is_bg, 3] = 0
    ys, xs = np.where(arr[:, :, 3] > 0)
    if len(ys) > 0:
        pad = 6
        y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
        arr = arr[y0:y1, x0:x1]
    return arr


def _place_icon(ax: plt.Axes, arr: np.ndarray, xy: tuple[float, float], zoom: float, z: int = 4) -> None:
    oi = OffsetImage(arr, zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(oi, xy, frameon=False, pad=0.0, xycoords="data", box_alignment=(0.5, 0.5), zorder=z)
    ax.add_artist(ab)


def _box(ax, x, y, w, h, fc="white", ec=PALETTE["border"], lw=0.72, rad=0.012, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def _arrow(
    ax, x0, y0, x1, y1,
    color=PALETTE["ink"], lw=0.95, rad=0.0, ls="-", z=5, hl=3.4, hw=2.0,
    shrinkA: float = 2.0, shrinkB: float = 2.0,
):
    ar = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=shrinkA, shrinkB=shrinkB,
    )
    ax.add_patch(ar)


def _draw_panel_a_icon(ax_parent: plt.Axes, rect: list[float], kind: str) -> None:
    """Draw crisp, aspect-locked minimal vector icons for Panel a visual schematic."""
    ax_ic = ax_parent.inset_axes(rect, zorder=6)
    ax_ic.set_aspect("equal")
    ax_ic.set_xlim(-1.18, 1.18)
    ax_ic.set_ylim(-1.18, 1.18)
    ax_ic.axis("off")

    if kind == "eye_open":
        ax_ic.add_patch(Circle((0, 0), 1.05, facecolor=HARM_LT, edgecolor=HARM_BD, linewidth=0.65))
        ax_ic.add_patch(Arc((0, -0.35), 1.55, 1.35, theta1=38, theta2=142, color=HARM_C, linewidth=1.15))
        ax_ic.add_patch(Arc((0, 0.35), 1.55, 1.35, theta1=218, theta2=322, color=HARM_C, linewidth=1.15))
        ax_ic.add_patch(Circle((0, 0), 0.28, facecolor=HARM_C, edgecolor="none"))
    elif kind == "fatigue_clock":
        ax_ic.add_patch(Circle((0, 0), 1.05, facecolor="#F1EEF6", edgecolor="#C4B5D9", linewidth=0.65))
        ax_ic.add_patch(Circle((0, 0), 0.66, facecolor="white", edgecolor="#6B4F8E", linewidth=1.05))
        ax_ic.plot([0, 0], [0, 0.42], color="#6B4F8E", lw=1.1, solid_capstyle="round")
        ax_ic.plot([0, 0.34], [0, -0.16], color="#6B4F8E", lw=1.1, solid_capstyle="round")
    elif kind == "sleep_moon":
        ax_ic.add_patch(Circle((0, 0), 1.05, facecolor="#FDF6DC", edgecolor="#DFB34B", linewidth=0.65))
        th = np.linspace(np.deg2rad(42), np.deg2rad(318), 50)
        outer = np.column_stack([0.64 * np.cos(th), 0.64 * np.sin(th)])
        th2 = np.linspace(np.deg2rad(298), np.deg2rad(62), 40)
        inner = np.column_stack([0.28 + 0.50 * np.cos(th2), 0.50 * np.sin(th2)])
        pts = np.vstack([outer, inner])
        ax_ic.add_patch(Polygon(pts, closed=True, facecolor="#A67422", edgecolor="none"))
    elif kind == "task_target":
        ax_ic.add_patch(Circle((0, 0), 1.05, facecolor="#D9ECF7", edgecolor="#7FB3D5", linewidth=0.65))
        ax_ic.add_patch(Circle((0, 0), 0.66, facecolor="none", edgecolor="#004C78", linewidth=0.95))
        ax_ic.add_patch(Circle((0, 0), 0.35, facecolor="none", edgecolor="#004C78", linewidth=0.95))
        ax_ic.add_patch(Circle((0, 0), 0.13, facecolor="#004C78", edgecolor="none"))
    elif kind == "lock_model":
        ax_ic.add_patch(Circle((0, 0), 1.06, facecolor="white", edgecolor=SLATE_EC, linewidth=0.72))
        ax_ic.add_patch(Arc((0, 0.12), 0.72, 0.88, theta1=0, theta2=180, color=PALETTE["raw_soft"], linewidth=1.35))
        ax_ic.add_patch(FancyBboxPatch((-0.52, -0.62), 1.04, 0.74, boxstyle="round,pad=0.02,rounding_size=0.14",
                                       facecolor=PALETTE["raw_soft"], edgecolor="none"))
        ax_ic.add_patch(Circle((0, -0.22), 0.12, facecolor="white", edgecolor="none"))
        ax_ic.plot([0, 0], [-0.26, -0.45], color="white", lw=1.1, solid_capstyle="round")
    elif kind == "filter_drop":
        ax_ic.add_patch(Circle((0, 0), 1.06, facecolor="white", edgecolor=HARM_BD, linewidth=0.72))
        # Funnel / strict filter icon
        pts = [(-0.64, 0.52), (0.64, 0.52), (0.16, -0.04), (0.16, -0.60), (-0.16, -0.42), (-0.16, -0.04)]
        ax_ic.add_patch(Polygon(pts, closed=True, facecolor=HARM_LT, edgecolor=HARM_C, linewidth=1.15))
        ax_ic.plot([-0.64, 0.64], [0.52, 0.52], color=HARM_C, lw=1.25, solid_capstyle="round")


def _hdr_panel_mm(
    ax: plt.Axes, x: float, y: float, w: float, h: float, hdr_h: float,
    title: str, hdr_fc: str, hdr_tc: str = "#1E242B", ec: str = "#1E242B", lw: float = 0.90, z: int = 1,
) -> None:
    """Sharp 0-radius publication module container with colored header strip & pure white interior."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=ec, linewidth=lw, zorder=z))
    ax.add_patch(Rectangle((x, y), w, hdr_h, facecolor=hdr_fc, edgecolor=ec, linewidth=lw, zorder=z + 1))
    ax.text(x + 2.0, y + hdr_h * 0.52, title, fontsize=FS_M, fontweight="bold", style="italic",
            color=hdr_tc, ha="left", va="center", zorder=z + 2)


def _rect_op_mm(
    ax: plt.Axes, x: float, y: float, w: float, h: float,
    fc: str = "#FFFFFF", ec: str = "#1E242B", lw: float = 0.68, ls: str = "-",
    stacked: bool = False, stack_fc: str | None = None, z: int = 3,
) -> None:
    """Sharp 0-radius DL operator rectangle (optional offset back-card for layered nets)."""
    if stacked:
        ax.add_patch(Rectangle((x + 0.9, y - 0.9), w, h, facecolor=stack_fc or fc,
                               edgecolor=ec, linewidth=lw * 0.85, zorder=z - 1))
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _mini_doc_icon_mm(ax: plt.Axes, x: float, y: float, w: float = 4.6, h: float = 5.8, color: str = "#1E242B", z: int = 5) -> None:
    """Crisp folded-corner document icon (matching reference's Clinical report icon)."""
    f = 1.4
    pts = [(x, y), (x + w - f, y), (x + w, y + f), (x + w, y + h), (x, y + h)]
    ax.add_patch(Polygon(pts, closed=True, facecolor="#FFFFFF", edgecolor=color, lw=0.72, zorder=z))
    ax.plot([x + w - f, x + w - f, x + w], [y, y + f, y + f], color=color, lw=0.62, zorder=z + 1)
    for dy in (2.2, 3.4, 4.6):
        ax.plot([x + 0.9, x + w - 1.0], [y + dy, y + dy], color="#64748B", lw=0.58, zorder=z + 1)


def _mini_padlock_mm(ax: plt.Axes, cx: float, cy: float, s: float = 1.0, color: str = "#1E242B", z: int = 7) -> None:
    """Crisp miniature solid black padlock icon (top-right corner of frozen blocks)."""
    # Shackle arch (top-down y: arch goes UP -> smaller y!)
    th = np.linspace(0, np.pi, 24)
    ax.plot(cx + 0.62 * s * np.cos(th), cy - 0.15 * s - 0.72 * s * np.sin(th),
            color=color, lw=0.72 * s, solid_capstyle="round", zorder=z)
    ax.add_patch(Rectangle((cx - 0.95 * s, cy - 0.22 * s), 1.90 * s, 1.48 * s,
                           facecolor=color, edgecolor="none", zorder=z))
    ax.add_patch(Circle((cx, cy + 0.48 * s), 0.24 * s, facecolor="#FFFFFF", edgecolor="none", zorder=z + 1))


def _tensor_grid_mm(
    ax: plt.Axes, x: float, y: float, w: float, h: float,
    nrows: int, ncols: int, colors: list[str], pattern: list[int],
    ec: str = "#1E242B", lw: float = 0.50, stacked: bool = False, z: int = 4,
) -> None:
    """Crisp miniature tensor / time-frequency feature grid (with optional 2-sheet complex stack)."""
    if stacked:
        # Back imaginary-part slab offset cleanly
        ox, oy = 1.15, -1.15
        ax.add_patch(Rectangle((x + ox, y + oy), w, h, facecolor=colors[0], edgecolor=ec, linewidth=lw, zorder=z - 1))
        cw, ch = w / ncols, h / nrows
        for r in range(nrows):
            for c in range(ncols):
                ci = pattern[(r * ncols + c + 2) % len(pattern)]
                ax.add_patch(Rectangle((x + ox + c * cw, y + oy + r * ch), cw, ch,
                                       facecolor=colors[ci], edgecolor="#FFFFFF", linewidth=0.28, zorder=z - 1))
        ax.add_patch(Rectangle((x + ox, y + oy), w, h, facecolor="none", edgecolor=ec, linewidth=lw, zorder=z))

    cw, ch = w / ncols, h / nrows
    for r in range(nrows):
        for c in range(ncols):
            ci = pattern[(r * ncols + c) % len(pattern)]
            ax.add_patch(Rectangle((x + c * cw, y + r * ch), cw, ch,
                                   facecolor=colors[ci], edgecolor="#FFFFFF", linewidth=0.28, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=lw, zorder=z + 1))


def _diamond_op_mm(
    ax: plt.Axes, cx: float, cy: float, r: float = 2.0, sym: str = "×",
    fc: str = "#FDF3D7", ec: str = "#1E242B", color: str = "#1E242B", fs: float = FS_M, z: int = 5,
) -> None:
    """Crisp diamond gating/modulation operator matching top DL architecture diagrams."""
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=0.72, zorder=z))
    ax.text(cx, cy + 0.08, sym, fontsize=fs, fontweight="bold", color=color, ha="center", va="center", zorder=z + 1)


def _math_circle_mm(
    ax: plt.Axes, cx: float, cy: float, sym: str, r: float = 1.85,
    fc: str = "#FFFFFF", ec: str = "#1E242B", color: str = "#1E242B", fs: float = FS_M, z: int = 5,
) -> None:
    """True mathematical operator circle (plus / times / divide) in exact mm coordinates."""
    ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=0.72, zorder=z))
    ax.text(cx, cy + 0.08, sym, fontsize=fs, fontweight="bold", color=color,
            ha="center", va="center", zorder=z + 1)


def _arrow_mm(
    ax: plt.Axes, x0: float, y0: float, x1: float, y1: float,
    color: str = "#1E242B", lw: float = 0.78, ls: str = "-", z: int = 4, hl: float = 2.8, hw: float = 1.7,
) -> None:
    ar = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.0, shrinkB=0.0,
    )
    ax.add_patch(ar)


def _schematic_eeg_traces() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate unmistakable, physiological EO -> EC schematic EEG traces (0.8 s window)."""
    t = np.linspace(0.0, 0.80, 320)
    t_rel = t - 0.34
    blink = np.where(
        t_rel < 0,
        np.exp(-0.5 * (t_rel / 0.055) ** 2),
        np.exp(-0.5 * (t_rel / 0.095) ** 2),
    ) - 0.14 * np.exp(-0.5 * ((t - 0.56) / 0.075) ** 2)
    bg_f = 0.055 * np.sin(2 * np.pi * 6.5 * t + 0.4) + 0.038 * np.sin(2 * np.pi * 15.0 * t + 1.2) + 0.025 * np.sin(2 * np.pi * 23.0 * t + 2.1)
    in_frontal = blink + bg_f

    out_frontal = 0.075 * np.sin(2 * np.pi * 6.5 * t + 0.4) + 0.050 * np.sin(2 * np.pi * 13.0 * t + 1.1) + 0.032 * np.sin(2 * np.pi * 21.0 * t + 2.0)

    in_occ = (
        0.16 * np.sin(2 * np.pi * 5.2 * t + 0.3)
        + 0.14 * np.sin(2 * np.pi * 14.3 * t + 1.7)
        + 0.11 * np.sin(2 * np.pi * 19.8 * t + 0.9)
        + 0.08 * np.sin(2 * np.pi * 27.0 * t + 2.4)
    )

    env = 0.72 + 0.28 * np.sin(np.pi * t / 0.80)
    out_occ = env * np.sin(2 * np.pi * 10.0 * t + 0.25) + 0.09 * np.sin(2 * np.pi * 19.5 * t + 1.1)
    return t, in_frontal, in_occ, out_frontal, out_occ


def build_fig1() -> None:
    apply_nature_style()

    sheet = Image.open(FIG_DIR / "fig1_astra_illustrations_r3.png")
    ic_patient = _crop_clean_rgba(sheet, (0.00, 0.00, 0.315, 0.46))  # strictly head + EEG cap, zero adjacent icon bleed
    ic_clinician = _crop_clean_rgba(sheet, (0.00, 0.50, 0.52, 1.00))

    z_eeg = np.load(RES_DIR / "fig1_real_ext5_sample_v3.npz", allow_pickle=True)
    t_s = np.arange(400) / 200.0
    eo_o1 = z_eeg["eo_o1"][:400]
    we_o1 = z_eeg["we_o1"][:400]
    freqs = z_eeg["freqs"]
    m_f = (freqs >= 1.5) & (freqs <= 28.0)

    # Real external human EEG segments for Panel a (matching frontal + occipital contrast)
    ec_o1_a = z_eeg["ec_o1"][500:700].astype(float)
    eo_o1_a = z_eeg["eo_o1"][400:600].astype(float)
    eo_o1_b = z_eeg["eo_o1"][350:550].astype(float)
    ec_o1_b = z_eeg["ec_o1"][540:740].astype(float)
    o1_scale = max(np.max(np.abs(ec_o1_a)), np.max(np.abs(ec_o1_b))) * 1.15

    ec_fp1_a = z_eeg["ec_fp1"][500:700].astype(float)
    eo_fp1_a = z_eeg["eo_fp1"][110:310].astype(float)
    eo_fp1_b = z_eeg["eo_fp1"][560:760].astype(float)
    ec_fp1_b = z_eeg["ec_fp1"][540:740].astype(float)
    fp1_scale = max(np.max(np.abs(eo_fp1_a)), np.max(np.abs(eo_fp1_b))) * 1.12

    # Exact millimeter canvas (180.0 x 169.0 mm): ZERO letterboxing & balanced panel density
    FIG_W_MM, FIG_H_MM = 180.0, 169.0
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))

    C_INK     = TXT_BLK
    C_RAW     = "#C44536"   # terracotta-red stroke/fill for mismatched input / training
    C_BLUE    = "#0072B2"   # Okabe-Ito deep blue stroke/fill for edited output / external
    C_AMB_HDR = "#DFB34B"   # amber header bar (Eye-state router)
    C_AMB_LT  = "#FDF6DC"   # soft amber fill
    C_GLD_HDR = "#F2DF96"   # pale-gold header bar (State controls)
    C_COR_HDR = "#E28378"   # coral header bar (Stage 1)
    C_COR_LT  = "#FCECE9"   # soft blush fill
    C_COR_DK  = "#9B2C2C"   # coral accent border/arrow
    C_TEL_HDR = "#4EA693"   # teal header bar (Stage 2 / Unified)
    C_TEL_LT  = "#E4F4F0"   # soft mint-teal fill
    C_TEL_DK  = "#1B6B5B"   # teal accent stroke/marker
    C_FRZ_FC  = "#ECEFF2"   # neutral grey fill for frozen components

    # =========================================================================
    # PANEL a (175.0 x 41.5 mm): Visual signal-flow schematic of the clinical dilemma
    # =========================================================================
    ax_a = _axes_mm(fig, 2.5, 2.0, 175.0, 41.5, FIG_W_MM, FIG_H_MM)
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    ax_a.text(0.000, 0.995, "a", fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top")
    ax_a.text(
        0.022, 0.995,
        "Routine clinical EEG deviates from prescribed model states, creating a deployment dilemma",
        fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top",
    )

    # --- Act 1 (Left): Routine clinic patient + real mixed/mismatched 2-channel EEG ---
    _place_icon(ax_a, ic_patient, (0.041, 0.560), zoom=0.064, z=4)
    ax_a.text(0.041, 0.210, "Clinic\npatient", fontsize=FS_S, fontweight="bold",
              color=TXT_BLK, ha="center", va="center", linespacing=1.18)
    _arrow(ax_a, 0.077, 0.560, 0.095, 0.560, color=TXT_BLK, lw=0.88, hl=2.6, hw=1.5, shrinkA=0.0, shrinkB=0.0)

    # Main mixed-state EEG frame
    _box(ax_a, 0.098, 0.180, 0.320, 0.705, fc="white", ec=TXT_BLK, lw=0.78, rad=0.010, z=2)
    ax_a.text(0.110, 0.830, "Routine clinic EEG", fontsize=FS_M, fontweight="bold",
              color=TXT_BLK, ha="left", va="center", zorder=4)
    # Compact inline legend swatches (color in swatch, pure black text)
    ax_a.add_patch(Rectangle((0.260, 0.810), 0.013, 0.038, facecolor=TGT_SW, edgecolor=TGT_C, lw=0.6, zorder=4))
    ax_a.text(0.277, 0.830, "Target", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=4)
    ax_a.add_patch(Rectangle((0.326, 0.810), 0.013, 0.038, facecolor=HARM_LT, edgecolor=HARM_C, lw=0.6, zorder=4))
    ax_a.text(0.343, 0.830, "Mismatched", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=4)

    # Channel labels to the left of real waveform inset
    ax_a.text(0.148, 0.640, "Frontal", fontsize=FS_S, color=TXT_BLK, ha="right", va="center", zorder=4)
    ax_a.text(0.148, 0.400, "Occipital", fontsize=FS_S, color=TXT_BLK, ha="right", va="center", zorder=4)

    # Real 4-segment continuous EEG trace (Target -> Mismatched -> Mismatched -> Target)
    ax_sig = ax_a.inset_axes([0.153, 0.280, 0.254, 0.495], zorder=3)
    ax_sig.set_xlim(0.0, 4.0)
    ax_sig.set_ylim(-1.18, 1.25)
    ax_sig.axis("off")

    seg_specs = [
        (0.0, 1.0, True,  ec_fp1_a, ec_o1_a),
        (1.0, 2.0, False, eo_fp1_a, eo_o1_a),
        (2.0, 3.0, False, eo_fp1_b, eo_o1_b),
        (3.0, 4.0, True,  ec_fp1_b, ec_o1_b),
    ]
    for x0, x1, is_tgt, fp_seg, o1_seg in seg_specs:
        bg_c = TGT_LT if is_tgt else HARM_LT
        top_c = TGT_C if is_tgt else HARM_C
        wv_c = GREEN_DK if is_tgt else HARM_C
        ax_sig.axvspan(x0, x1, facecolor=bg_c, edgecolor="none", zorder=1)
        ax_sig.plot([x0 + 0.03, x1 - 0.03], [1.18, 1.18], color=top_c, lw=1.8, solid_capstyle="butt", zorder=3)
        tt = np.linspace(x0, x1, len(o1_seg))
        ax_sig.plot(tt, 0.54 + 0.46 * (fp_seg / fp1_scale), color=wv_c, lw=0.62, zorder=4)
        ax_sig.plot(tt, -0.58 + 0.48 * (o1_seg / o1_scale), color=wv_c, lw=0.68, zorder=4)
        if x0 > 0:
            ax_sig.axvline(x0, color="#CBD5E1", lw=0.55, ls=":", zorder=2)

    # Bottom bar inside EEG box (pure conceptual schematic — no premature cohort statistics)
    ax_a.text(0.155, 0.224, "Time →", fontsize=FS_S, color=TXT_BLK, ha="left", va="center", zorder=4)

    # Compact 4-state mismatch source strip directly below EEG box
    ax_a.text(0.098, 0.072, "Mismatch:", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    src_items = [
        (0.168, "eye_open",      "Eye"),
        (0.228, "fatigue_clock", "Fatigue"),
        (0.304, "sleep_moon",    "Sleep"),
        (0.371, "task_target",   "Task"),
    ]
    for sx, skind, slabel in src_items:
        _draw_panel_a_icon(ax_a, [sx, 0.008, 0.024, 0.128], skind)
        ax_a.text(sx + 0.026, 0.072, slabel, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")

    # --- Act 2 (Center): Clinical deployment dilemma fork ---
    y_top, y_bot = 0.678, 0.220
    y_mid = 0.520
    x_fork = 0.436
    ax_a.plot([0.420, x_fork], [y_mid, y_mid], color=TXT_BLK, lw=0.95, solid_capstyle="butt", zorder=5)
    ax_a.plot([x_fork], [y_mid], marker="o", ms=2.6, mfc=TXT_BLK, mec="none", zorder=6)
    ax_a.plot([x_fork, x_fork], [y_bot, y_top], color=TXT_BLK, lw=0.95, solid_capstyle="round", zorder=5)
    _arrow(ax_a, x_fork, y_top, 0.460, y_top, color=TXT_BLK, lw=0.95, hl=2.8, hw=1.6, shrinkA=0.0, shrinkB=0.5)
    _arrow(ax_a, x_fork, y_bot, 0.460, y_bot, color=TXT_BLK, lw=0.95, hl=2.8, hw=1.6, shrinkA=0.0, shrinkB=0.5)

    # Top choice: Keep all -> Frozen model
    _box(ax_a, 0.462, 0.505, 0.148, 0.346, fc=SLATE_BG, ec=TXT_BLK, lw=0.75, rad=0.010, z=3)
    _draw_panel_a_icon(ax_a, [0.468, 0.590, 0.036, 0.175], "lock_model")
    ax_a.text(0.509, 0.742, "Frozen model", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=4)
    ax_a.text(0.509, 0.648, "Direct inference", fontsize=FS_S, color=TXT_BLK, ha="left", va="center", zorder=4)
    _box(ax_a, 0.509, 0.532, 0.094, 0.076, fc=GREEN_BG, ec=TGT_C, lw=0.60, rad=0.008, z=4)
    ax_a.text(0.556, 0.570, "Expects target", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=5)

    # Bottom choice: Strict filtering -> Drop mismatch
    _box(ax_a, 0.462, 0.047, 0.148, 0.346, fc="#FDF7F6", ec=TXT_BLK, lw=0.75, rad=0.010, z=3)
    _draw_panel_a_icon(ax_a, [0.468, 0.132, 0.036, 0.175], "filter_drop")
    ax_a.text(0.509, 0.284, "Strict filtering", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=4)
    ax_a.text(0.509, 0.190, "Quality gating", fontsize=FS_S, color=TXT_BLK, ha="left", va="center", zorder=4)
    _box(ax_a, 0.509, 0.074, 0.094, 0.076, fc=HARM_LT, ec=HARM_C, lw=0.60, rad=0.008, z=4)
    ax_a.text(0.556, 0.112, "Drop mismatch", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=5)

    # Arrows from choices to visual consequences
    _arrow(ax_a, 0.612, y_top, 0.638, y_top, color=HARM_C, lw=1.05, hl=3.0, hw=1.8, shrinkA=0.0, shrinkB=0.5)
    _arrow(ax_a, 0.612, y_bot, 0.638, y_bot, color=HARM_C, lw=1.05, hl=3.0, hw=1.8, shrinkA=0.0, shrinkB=0.5)

    # --- Act 3 (Right): Two visual consequence mini-plots ---
    _box(ax_a, 0.640, 0.468, 0.356, 0.418, fc="white", ec=HARM_C, lw=0.80, rad=0.010, z=2)
    ax_a.text(0.653, 0.835, "1. Degraded predictions", fontsize=FS_M, fontweight="bold",
              color=TXT_BLK, ha="left", va="center", zorder=4)

    ax_dr = ax_a.inset_axes([0.652, 0.538, 0.332, 0.258], zorder=3)
    xd = np.linspace(-2.55, 4.95, 260)
    y_tgt = np.exp(-0.5 * ((xd - 0.0) / 0.56) ** 2)
    y_mis = 0.72 * np.exp(-0.5 * ((xd - 1.95) / 0.86) ** 2)
    ax_dr.fill_between(xd, 0, y_tgt, color=TGT_C, alpha=0.22)
    ax_dr.plot(xd, y_tgt, color=GREEN_DK, lw=1.15)
    ax_dr.fill_between(xd, 0, y_mis, color=HARM_C, alpha=0.20)
    ax_dr.plot(xd, y_mis, color=HARM_C, lw=1.15)
    ax_dr.plot([0.0, 0.0], [0.0, 1.12], color=TXT_BLK, lw=0.80, ls="--")
    ax_dr.plot([1.95, 1.95], [0.72, 1.12], color=HARM_C, lw=0.65, ls=":")
    ax_dr.text(-0.14, 1.07, "True", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="center")
    ax_dr.text(-0.96, 0.56, "Target", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="center")
    ax_dr.text(2.96, 0.56, "Mismatched", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    ax_dr.annotate(
        "", xy=(1.95, 1.09), xytext=(0.04, 1.09),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=HARM_C, lw=1.1, shrinkA=0, shrinkB=0),
    )
    ax_dr.text(1.00, 1.20, "Drift & error ↑", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="bottom")
    ax_dr.set_xlim(-2.55, 4.95)
    ax_dr.set_ylim(0.0, 1.56)
    ax_dr.set_xticks([])
    ax_dr.set_yticks([])
    ax_dr.spines["left"].set_visible(False)
    ax_dr.spines["bottom"].set_color(TXT_BLK)
    ax_dr.spines["bottom"].set_linewidth(0.68)
    ax_a.text(0.818, 0.500, "Model prediction", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=4)

    # Bottom-right visual: Fragmented & excluded waveforms
    _box(ax_a, 0.640, 0.015, 0.356, 0.418, fc="white", ec=HARM_C, lw=0.80, rad=0.010, z=2)
    ax_a.text(0.653, 0.382, "2. Excluded recordings", fontsize=FS_M, fontweight="bold",
              color=TXT_BLK, ha="left", va="center", zorder=4)

    ax_ex = ax_a.inset_axes([0.692, 0.045, 0.294, 0.292], zorder=3)
    ax_ex.set_xlim(-0.10, 6.20)
    ax_ex.set_ylim(-1.12, 1.15)
    ax_ex.axis("off")

    ax_a.text(0.688, 0.272, "Long", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="center", zorder=4)
    for idx, (x0, x1, is_tgt, o1_seg) in enumerate([
        (0.0, 0.92, True,  ec_o1_a),
        (0.98, 1.90, False, None),
        (1.96, 2.88, False, None),
        (2.94, 3.86, True,  ec_o1_b),
    ]):
        if is_tgt:
            ax_ex.add_patch(FancyBboxPatch((x0, 0.16), x1 - x0, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06",
                                           facecolor=TGT_LT, edgecolor=TGT_C, lw=0.65))
            tt = np.linspace(x0 + 0.04, x1 - 0.04, len(o1_seg))
            ax_ex.plot(tt, 0.58 + 0.34 * (o1_seg / o1_scale), color=GREEN_DK, lw=0.65)
        else:
            ax_ex.add_patch(FancyBboxPatch((x0, 0.16), x1 - x0, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06",
                                           facecolor="#F8FAFC", edgecolor=HARM_BD, lw=0.65, ls="--"))
            cx, cy = 0.5 * (x0 + x1), 0.58
            ax_ex.plot([cx - 0.14, cx + 0.14], [cy - 0.20, cy + 0.20], color=HARM_C, lw=1.05, solid_capstyle="round")
            ax_ex.plot([cx - 0.14, cx + 0.14], [cy + 0.20, cy - 0.20], color=HARM_C, lw=1.05, solid_capstyle="round")
    ax_ex.text(4.06, 0.58, "Lost epochs", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")

    ax_a.text(0.688, 0.120, "Brief", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="right", va="center", zorder=4)
    for x0, x1 in [(0.0, 0.92), (0.98, 1.90)]:
        ax_ex.add_patch(FancyBboxPatch((x0, -0.96), x1 - x0, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06",
                                       facecolor="#F8FAFC", edgecolor=HARM_BD, lw=0.65, ls="--"))
        cx, cy = 0.5 * (x0 + x1), -0.54
        ax_ex.plot([cx - 0.14, cx + 0.14], [cy - 0.20, cy + 0.20], color=HARM_C, lw=1.05, solid_capstyle="round")
        ax_ex.plot([cx - 0.14, cx + 0.14], [cy + 0.20, cy - 0.20], color=HARM_C, lw=1.05, solid_capstyle="round")
    ax_ex.add_patch(FancyBboxPatch((2.15, -0.88), 1.66, 0.68, boxstyle="round,pad=0.02,rounding_size=0.14",
                                   facecolor=HARM_LT, edgecolor=HARM_C, lw=0.68))
    ax_ex.text(2.98, -0.54, "Excluded", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center")
    ax_ex.text(4.06, -0.54, "0 target epochs", fontsize=FS_S, color=TXT_BLK, ha="left", va="center")

    # =========================================================================
    # PANEL b (175.0 x 71.2 mm exact 1:1 mm): Tight 2-row architectural grid, ZERO letterboxing
    # =========================================================================
    ax_b = _axes_mm(fig, 2.5, 48.0, 175.0, 71.2, FIG_W_MM, FIG_H_MM)
    ax_b.set_xlim(0.0, 175.0)
    ax_b.set_ylim(71.2, 0.0)   # exact 1:1 mm top-down coordinates
    ax_b.set_aspect("equal")
    ax_b.axis("off")

    # Unified panel title
    ax_b.text(0.0, 2.2, "b", fontsize=FS_L, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    ax_b.text(4.2, 2.2, "WaveEdit-EEG pre-inference architecture", fontsize=FS_L,
              fontweight="bold", color=TXT_BLK, ha="left", va="center")

    # =========================================================================
    # TOP ROW (y = 5.4 .. 26.8 mm, height 21.4 mm): 3 flush-aligned blocks
    # Strict typography inside Panel b:
    #   - Operator / module titles (all lines): FS_M bold, TXT_BLK
    #   - Subtitles / waveform labels / variables: FS_S regular, TXT_BLK
    #   - All arrows & operator borders: crisp uniform C_INK
    # =========================================================================
    _mini_doc_icon_mm(ax_b, 0.8, 11.8, w=5.0, h=6.4, color=C_INK, z=5)
    ax_b.text(3.3, 9.8, "Clinic", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom")
    ax_b.text(3.3, 20.6, "EEG", fontsize=FS_S, color=TXT_BLK, ha="center", va="top")

    ax_b.plot([6.2, 7.8], [15.0, 15.0], color=C_INK, lw=0.72, zorder=3)
    ax_b.plot([7.8, 7.8], [10.4, 21.2], color=C_INK, lw=0.72, zorder=3)
    _arrow_mm(ax_b, 7.8, 10.4, 9.6, 10.4, color=C_INK, lw=0.72, hl=2.1, hw=1.25, z=4)
    _arrow_mm(ax_b, 7.8, 21.2, 9.6, 21.2, color=C_INK, lw=0.72, hl=2.1, hw=1.25, z=4)

    _rect_op_mm(ax_b, 9.8, 5.6, 26.2, 9.4, fc=C_FRZ_FC, ec=C_INK, lw=0.72)
    _mini_padlock_mm(ax_b, 34.2, 7.4, s=0.85, color=C_INK, z=7)
    ax_b.text(21.6, 9.0, "Clinician archive", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
    ax_b.text(22.9, 12.6, "Raw μV intact", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=4)

    _rect_op_mm(ax_b, 9.8, 16.8, 26.2, 9.8, fc=C_COR_LT, ec=C_INK, lw=0.72)
    ax_b.text(22.9, 20.2, "Inference copy", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
    ax_b.text(22.9, 23.9, "16-ch EEG", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=4)

    _arrow_mm(ax_b, 36.0, 21.2, 39.4, 21.2, color=C_INK, lw=0.80, hl=2.4, hw=1.4, z=4)
    _arrow_mm(ax_b, 22.9, 26.6, 22.9, 29.6, color=C_INK, lw=0.82, hl=2.4, hw=1.4, z=4)

    # --- T2 (x = 39.5 .. 124.5 mm): Amber Header Box ---
    _hdr_panel_mm(ax_b, 39.5, 5.4, 85.0, 21.4, 4.8,
                  "Conjoint eye-state router", C_AMB_HDR, hdr_tc=TXT_BLK, ec=C_INK, lw=0.90)

    ax_b.plot([39.5, 41.2], [21.2, 21.2], color=C_INK, lw=0.72, zorder=3)
    ax_b.plot([41.2, 41.2], [14.8, 21.8], color=C_INK, lw=0.72, zorder=3)
    _arrow_mm(ax_b, 41.2, 14.8, 42.6, 14.8, color=C_INK, lw=0.72, hl=2.1, hw=1.25, z=4)
    _arrow_mm(ax_b, 41.2, 21.8, 42.6, 21.8, color=C_INK, lw=0.72, hl=2.1, hw=1.25, z=4)

    _rect_op_mm(ax_b, 42.8, 12.0, 25.0, 5.6, fc=C_AMB_LT, ec=C_INK, lw=0.68)
    ax_b.text(55.3, 14.8, "Multiband PSD", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)

    _rect_op_mm(ax_b, 42.8, 19.0, 25.0, 5.6, fc=C_AMB_LT, ec=C_INK, lw=0.68)
    ax_b.text(55.3, 21.8, "Frontal EOG + EMG", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)

    cx_p, cy_p = 78.2, 18.3
    ax_b.plot([67.8, cx_p, cx_p], [14.8, 14.8, cy_p - 2.0], color=C_INK, lw=0.72, zorder=3)
    ax_b.plot([67.8, cx_p, cx_p], [21.8, 21.8, cy_p + 2.0], color=C_INK, lw=0.72, zorder=3)
    ax_b.text(72.8, 13.8, r"$p_{\mathrm{spec}}$", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom", zorder=4)
    ax_b.text(72.8, 20.8, r"$p_{\mathrm{ocular}}$", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom", zorder=4)
    _diamond_op_mm(ax_b, cx_p, cy_p, r=1.95, sym="×", fc=C_AMB_LT, ec=C_INK, color=TXT_BLK, fs=FS_M)

    _arrow_mm(ax_b, cx_p + 1.95, cy_p, 87.2, cy_p, color=C_INK, lw=0.72, hl=2.3, hw=1.35, z=4)
    ax_b.text(83.4, 17.0, r"$p_{\mathrm{eff}}$", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom", zorder=4)

    _rect_op_mm(ax_b, 87.4, 11.8, 26.2, 13.6, fc="#FFFFFF", ec=C_INK, lw=0.68)
    ax_b.text(100.5, 13.8, "Dead-zone gate", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
    gx0, gx1, gy_bot, gy_top = 91.2, 109.8, 22.0, 16.2
    ax_b.plot([gx0, gx1], [gy_bot, gy_bot], color=C_INK, lw=0.58, zorder=4)
    ax_b.plot([gx0, gx0], [gy_bot, gy_top], color=C_INK, lw=0.58, zorder=4)
    ps = np.linspace(0.0, 1.0, 60)
    ws = np.clip((ps - 0.15) / 0.85, 0.0, 1.0) ** 1.5
    gpx = gx0 + ps * (gx1 - gx0)
    gpy = gy_bot - ws * (gy_bot - gy_top)
    ax_b.plot(gpx[ps <= 0.15], gpy[ps <= 0.15], color=C_TEL_DK, lw=1.55, solid_capstyle="round", zorder=5)
    ax_b.plot(gpx[ps >= 0.15], gpy[ps >= 0.15], color=C_INK, lw=1.20, solid_capstyle="round", zorder=5)
    xk = gx0 + 0.15 * (gx1 - gx0)
    ax_b.plot([xk, xk], [gy_bot + 0.4, gy_top + 0.8], color=C_TEL_DK, lw=0.50, ls=":", zorder=4)
    ax_b.text(xk + 0.3, gy_bot + 0.7, "0.15", fontsize=FS_S, color=TXT_BLK, ha="center", va="top", zorder=5)

    _arrow_mm(ax_b, 113.6, 18.3, 127.8, 18.3, color=C_INK, lw=0.80, hl=2.4, hw=1.4, z=4)
    ax_b.text(119.0, 16.8, r"$w$", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom", zorder=4)

    # --- T3 (x = 128.0 .. 175.0 mm): Pale-Gold Header Box ---
    _hdr_panel_mm(ax_b, 128.0, 5.4, 47.0, 21.4, 4.8,
                  "Gating & context controls", C_GLD_HDR, hdr_tc=TXT_BLK, ec=C_INK, lw=0.90)

    _rect_op_mm(ax_b, 129.6, 11.8, 21.6, 13.6, fc="#FFFFFF", ec=C_INK, lw=0.68)
    ax_b.text(140.4, 15.6, "Soft gate", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
    ax_b.text(140.4, 20.6, r"$(1-w)X + wX_{\mathrm{edit}}$", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=4)

    _rect_op_mm(ax_b, 152.6, 11.8, 21.0, 13.6, fc=C_AMB_LT, ec=C_INK, lw=0.68, ls="--")
    ax_b.text(163.1, 15.6, r"Clinical context $d$", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
    ax_b.text(163.1, 20.6, "Fatigue · sleep · task", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=4)

    _arrow_mm(ax_b, 140.4, 26.8, 140.4, 29.6, color=C_INK, lw=0.82, ls="--", hl=2.3, hw=1.35, z=5)
    ax_b.text(141.8, 28.2, r"$w$", fontsize=FS_S, color=TXT_BLK, ha="left", va="center", zorder=5)

    # =========================================================================
    # BOTTOM ROW (y = 29.8 .. 70.6 mm, height 40.8 mm): Clean, consolidated blocks
    # =========================================================================
    _hdr_panel_mm(ax_b, 0.0, 29.8, 76.0, 40.8, 5.0,
                  "Stage 1: Individualized spectral shift", C_COR_HDR, hdr_tc=TXT_BLK, ec=C_INK, lw=0.90)
    _hdr_panel_mm(ax_b, 80.8, 29.8, 94.2, 40.8, 5.0,
                  "Stage 2: Scale-equivariant refinement & output", C_TEL_HDR, hdr_tc=TXT_BLK, ec=C_INK, lw=0.90)

    t_sch, in_fr, in_oc, out_fr, out_oc = _schematic_eeg_traces()
    x_in_t  = 2.2 + (t_sch / 0.80) * 15.6
    x_out_t = 146.7 + (t_sch / 0.80) * 13.0

    # --- B1 LEFT: Clean Schematic Input EEG ---
    ax_b.text(10.1, 38.6, "Input EEG", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center")
    ax_b.text(10.1, 43.2, "Frontal", fontsize=FS_S, color=TXT_BLK, ha="center", va="center")
    ax_b.plot(x_in_t, 50.0 - 4.6 * in_fr, color=C_RAW, lw=0.95, solid_capstyle="round", zorder=4)
    ax_b.plot(x_in_t, 59.6 - 1.5 * in_oc, color=C_RAW, lw=0.92, solid_capstyle="round", zorder=4)
    ax_b.text(10.1, 64.2, "Occipital", fontsize=FS_S, color=TXT_BLK, ha="center", va="center")

    y_b1_top, y_b_sp = 45.0, 60.8
    ax_b.plot([18.4, 20.4], [53.6, 53.6], color=C_INK, lw=0.78, zorder=3)
    ax_b.add_patch(Circle((20.4, 53.6), 0.45, facecolor=C_INK, edgecolor="none", zorder=6))
    ax_b.plot([20.4, 20.4], [y_b1_top, y_b_sp], color=C_INK, lw=0.78, zorder=3)
    _arrow_mm(ax_b, 20.4, y_b1_top, 23.0, y_b1_top, color=C_INK, lw=0.78, hl=2.3, hw=1.35, z=4)
    _arrow_mm(ax_b, 20.4, y_b_sp, 23.0, y_b_sp, color=C_INK, lw=0.82, hl=2.4, hw=1.4, z=4)

    # B1 Upper: 1-Hz PSD -> Ridge + Residual net -> (+) -> Delta_S_hat
    ax_b.text(27.0, 39.2, "1-Hz PSD", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom", zorder=5)
    _tensor_grid_mm(
        ax_b, 23.2, 40.6, 7.6, 8.8, 4, 4,
        colors=["#FFF5F5", "#FECACA", "#F87171", "#C44536"],
        pattern=[0, 1, 2, 1, 1, 3, 2, 0, 0, 2, 3, 1, 1, 0, 1, 2],
        ec=C_INK, lw=0.55, stacked=False, z=4,
    )

    ax_b.plot([30.8, 33.2], [y_b1_top, y_b1_top], color=C_INK, lw=0.72, zorder=3)
    ax_b.add_patch(Circle((33.2, y_b1_top), 0.42, facecolor=C_INK, edgecolor="none", zorder=6))
    ax_b.plot([33.2, 33.2], [41.2, 49.0], color=C_INK, lw=0.72, zorder=3)
    _arrow_mm(ax_b, 33.2, 41.2, 35.6, 41.2, color=C_INK, lw=0.72, hl=2.2, hw=1.3, z=4)
    _arrow_mm(ax_b, 33.2, 49.0, 35.6, 49.0, color=C_INK, lw=0.72, hl=2.2, hw=1.3, z=4)

    _rect_op_mm(ax_b, 35.8, 38.4, 20.0, 5.6, fc=C_FRZ_FC, ec=C_INK, lw=0.68)
    _mini_padlock_mm(ax_b, 54.0, 40.1, s=0.88, color=C_INK, z=7)
    ax_b.text(44.2, 41.2, "Ridge / basis", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)

    _rect_op_mm(ax_b, 35.8, 46.2, 20.0, 5.6, fc=C_COR_LT, ec=C_INK, lw=0.68, stacked=True, stack_fc="#F7CAC4")
    ax_b.text(45.8, 49.0, "Residual net", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)

    _arrow_mm(ax_b, 41.0, 54.8, 41.0, 52.0, color=C_INK, lw=0.68, ls="--", hl=2.0, hw=1.2, z=5)
    ax_b.text(39.6, 54.0, r"$d$", fontsize=FS_S, color=TXT_BLK, ha="right", va="center", zorder=5)

    cx_s1, cy_s1 = 64.4, 45.0
    ax_b.plot([55.8, cx_s1, cx_s1], [41.2, 41.2, cy_s1 - 1.9], color=C_INK, lw=0.72, zorder=3)
    ax_b.plot([55.8, cx_s1, cx_s1], [49.0, 49.0, cy_s1 + 1.9], color=C_INK, lw=0.72, zorder=3)
    _math_circle_mm(ax_b, cx_s1, cy_s1, "+", r=1.85, fc="#FFFFFF", ec=C_INK, color=TXT_BLK, fs=FS_M)

    _arrow_mm(ax_b, cx_s1, cy_s1 + 1.85, cx_s1, 56.6, color=C_INK, lw=0.80, hl=2.3, hw=1.35, z=5)
    ax_b.text(66.4, 51.6, r"$\widehat{\Delta S}$", fontsize=FS_S, color=TXT_BLK, ha="left", va="center", zorder=5)

    # B1 Lower waveform spine: consolidated into 2 balanced boxes with uniform FS_M bold
    _rect_op_mm(ax_b, 23.2, 56.8, 25.0, 8.0, fc="#FFFFFF", ec=C_INK, lw=0.68)
    ax_b.text(35.7, 60.8, "Ocular clip\n+ CAR", fontsize=FS_M, fontweight="bold", color=TXT_BLK,
              ha="center", va="center", linespacing=1.18, zorder=4)
    _arrow_mm(ax_b, 48.2, y_b_sp, 54.2, y_b_sp, color=C_INK, lw=0.82, hl=2.4, hw=1.4, z=4)

    _rect_op_mm(ax_b, 54.4, 56.8, 19.6, 8.0, fc=C_COR_LT, ec=C_INK, lw=0.72)
    ax_b.text(64.2, 60.8, "Zero-phase\nFIR filter", fontsize=FS_M, fontweight="bold", color=TXT_BLK,
              ha="center", va="center", linespacing=1.18, zorder=4)

    _arrow_mm(ax_b, 74.0, y_b_sp, 83.6, y_b_sp, color=C_INK, lw=0.88, hl=2.6, hw=1.5, z=5)
    ax_b.text(78.4, 58.6, r"$X^{(1)}$", fontsize=FS_S, color=TXT_BLK, ha="center", va="bottom", zorder=6)

    # =========================================================================
    # B2 INTERIOR (x = 80.8 .. 175.0 mm): Scale-equivariant refinement & output
    # =========================================================================
    x_tap = 82.4
    ax_b.add_patch(Circle((x_tap, y_b_sp), 0.48, facecolor=C_INK, edgecolor="none", zorder=6))
    ax_b.plot([x_tap, x_tap], [y_b_sp, 40.4], color=C_INK, lw=0.72, zorder=3)
    _arrow_mm(ax_b, x_tap, 40.4, 97.6, 40.4, color=C_INK, lw=0.72, hl=2.3, hw=1.35, z=4)

    _rect_op_mm(ax_b, 97.8, 37.6, 22.0, 5.6, fc="#FFFFFF", ec=C_INK, lw=0.68)
    ax_b.text(108.8, 40.4, r"RMS scale $s$", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)

    cx_div, cx_mul = 85.4, 132.8
    ax_b.plot([108.8, 108.8], [43.2, 45.6], color=C_INK, lw=0.72, zorder=3)
    ax_b.add_patch(Circle((108.8, 45.6), 0.40, facecolor=C_INK, edgecolor="none", zorder=6))
    ax_b.plot([cx_div, cx_mul], [45.6, 45.6], color=C_INK, lw=0.72, zorder=3)
    _arrow_mm(ax_b, cx_div, 45.6, cx_div, y_b_sp - 1.9, color=C_INK, lw=0.72, hl=2.3, hw=1.35, z=4)
    _arrow_mm(ax_b, cx_mul, 45.6, cx_mul, y_b_sp - 1.9, color=C_INK, lw=0.72, hl=2.3, hw=1.35, z=4)

    # Optional band-split flow (dashed border already conveys optionality)
    _rect_op_mm(ax_b, 97.8, 47.2, 22.0, 4.4, fc="#FFFFFF", ec=C_INK, lw=0.62, ls="--")
    ax_b.text(108.8, 49.4, "Band-split flow", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=4)
    _arrow_mm(ax_b, 100.4, 56.2, 100.4, 51.8, color=C_INK, lw=0.65, ls="--", hl=1.8, hw=1.1, z=5)
    _arrow_mm(ax_b, 113.2, 51.6, 113.2, 54.2, color=C_INK, lw=0.65, ls="--", hl=1.8, hw=1.1, z=5)

    _math_circle_mm(ax_b, cx_div, y_b_sp, "÷", r=1.75, fc="#FFFFFF", ec=C_INK, color=TXT_BLK, fs=FS_M)
    _arrow_mm(ax_b, cx_div + 1.75, y_b_sp, 88.6, y_b_sp, color=C_INK, lw=0.80, hl=2.0, hw=1.25, z=4)

    _rect_op_mm(ax_b, 88.8, 57.0, 7.4, 7.6, fc="#FFFFFF", ec=C_INK, lw=0.68)
    ax_b.text(92.5, 60.8, "STFT", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
    _arrow_mm(ax_b, 96.2, y_b_sp, 97.6, y_b_sp, color=C_INK, lw=0.78, hl=1.9, hw=1.20, z=4)

    _tensor_grid_mm(
        ax_b, 97.8, 57.6, 5.2, 6.4, 4, 4,
        colors=["#F0FDF4", "#A7F3D0", "#5EEAD4", "#2E8B7A"],
        pattern=[0, 1, 2, 1, 2, 3, 2, 1, 1, 2, 3, 2, 0, 1, 1, 0],
        ec=C_INK, lw=0.52, stacked=True, z=4,
    )
    _arrow_mm(ax_b, 104.2, y_b_sp, 105.8, y_b_sp, color=C_INK, lw=0.78, hl=1.9, hw=1.20, z=4)

    _rect_op_mm(ax_b, 106.0, 54.4, 14.4, 11.4, fc=C_TEL_LT, ec=C_INK, lw=0.72, stacked=True, stack_fc="#BCE3DA")
    ax_b.text(113.2, 57.5, "Complex TF\nfilter", fontsize=FS_M, fontweight="bold", color=TXT_BLK,
              ha="center", va="center", linespacing=1.08, zorder=4)
    _rect_op_mm(ax_b, 107.6, 61.8, 11.2, 3.5, fc="#FFFFFF", ec=C_INK, lw=0.65, z=5)
    ax_b.text(113.2, 63.55, r"$\mathrm{FiLM}(d)$", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=6)
    _arrow_mm(ax_b, 113.2, 68.0, 113.2, 66.0, color=C_INK, lw=0.68, ls="--", hl=1.9, hw=1.2, z=5)
    ax_b.text(113.2, 69.2, r"$d$", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=5)

    _arrow_mm(ax_b, 120.4, y_b_sp, 121.8, y_b_sp, color=C_INK, lw=0.78, hl=1.9, hw=1.20, z=4)

    _rect_op_mm(ax_b, 122.0, 57.0, 7.4, 7.6, fc="#FFFFFF", ec=C_INK, lw=0.68)
    ax_b.text(125.7, 60.8, "iSTFT", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
    _arrow_mm(ax_b, 129.4, y_b_sp, cx_mul - 1.8, y_b_sp, color=C_INK, lw=0.78, hl=1.9, hw=1.20, z=4)

    _math_circle_mm(ax_b, cx_mul, y_b_sp, "×", r=1.75, fc="#FFFFFF", ec=C_INK, color=TXT_BLK, fs=FS_M)

    cx_bl = 140.4
    _arrow_mm(ax_b, cx_mul + 1.75, y_b_sp, cx_bl - 2.6, y_b_sp, color=C_INK, lw=0.82, hl=2.2, hw=1.35, z=4)
    _diamond_op_mm(ax_b, cx_bl, y_b_sp, r=2.55, sym="w", fc=C_GLD_HDR, ec=C_INK, color=TXT_BLK, fs=FS_M)
    _arrow_mm(ax_b, cx_bl, 34.8, cx_bl, y_b_sp - 2.65, color=C_INK, lw=0.72, ls="--", hl=2.3, hw=1.35, z=4)
    _arrow_mm(ax_b, cx_bl, 67.4, cx_bl, y_b_sp + 2.65, color=C_INK, lw=0.75, hl=2.0, hw=1.25, z=4)
    ax_b.text(cx_bl, 69.2, r"Raw $X$", fontsize=FS_S, color=TXT_BLK, ha="center", va="center", zorder=5)

    # --- B2 RIGHT: Clean Edited EEG schematic + Frozen Decoder ---
    ax_b.plot([cx_bl + 2.55, 144.4, 144.4], [y_b_sp, y_b_sp, 53.6], color=C_INK, lw=0.82, zorder=4)
    _arrow_mm(ax_b, 144.4, 53.6, 146.3, 53.6, color=C_INK, lw=0.82, hl=2.0, hw=1.25, z=4)

    ax_b.text(153.2, 38.6, "Edited EEG", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="center", va="center")
    ax_b.text(153.2, 43.2, "Frontal", fontsize=FS_S, color=TXT_BLK, ha="center", va="center")
    ax_b.plot(x_out_t, 50.0 - 4.6 * out_fr, color=C_BLUE, lw=0.95, solid_capstyle="round", zorder=4)
    ax_b.plot(x_out_t, 59.6 - 2.0 * out_oc, color=C_BLUE, lw=0.98, solid_capstyle="round", zorder=4)
    ax_b.text(153.2, 64.2, "Occipital", fontsize=FS_S, color=TXT_BLK, ha="center", va="center")

    _arrow_mm(ax_b, 160.8, 53.6, 163.4, 53.6, color=C_INK, lw=0.82, hl=2.0, hw=1.25, z=4)
    _rect_op_mm(ax_b, 163.6, 44.2, 10.0, 18.8, fc=C_FRZ_FC, ec=C_INK, lw=0.72)
    _mini_padlock_mm(ax_b, 171.8, 46.2, s=0.88, color=C_INK, z=7)
    ax_b.text(168.6, 54.6, "Frozen\ndecoder", fontsize=FS_M, fontweight="bold", color=TXT_BLK,
              ha="center", va="center", linespacing=1.22, zorder=4)

    # =========================================================================
    # PANEL c (85.5 x 42.5 mm): Quantitative cohort isolation, 10-decoder mix & 8-disorder scope
    # =========================================================================
    ax_c = _axes_mm(fig, 2.5, 124.2, 85.5, 42.5, FIG_W_MM, FIG_H_MM)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.axis("off")
    ax_c.text(0.000, 0.995, "c", fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top")
    ax_c.text(
        0.042, 0.995,
        "Multi-center evaluation scope",
        fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top",
    )

    # Compact top color key: colored dots, 100% pure black labels
    ax_c.plot([0.012], [0.878], marker="o", ms=3.8, mfc=C_RAW, mec=C_INK, mew=0.45, zorder=4)
    ax_c.text(0.028, 0.878, "Development", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    ax_c.plot([0.320], [0.878], marker="o", ms=3.8, mfc=C_BLUE, mec=C_INK, mew=0.45, zorder=4)
    ax_c.text(0.336, 0.878, "Public test", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    ax_c.plot([0.620], [0.878], marker="o", ms=3.8, mfc=C_TEL_DK, mec=C_INK, mew=0.45, zorder=4)
    ax_c.text(0.636, 0.878, "Hospital clinics", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")

    # Top data plot: Log-scale horizontal dot-and-stem chart of the 5 isolated blocks (21 cohorts, 15,211 entries)
    ax_cb = ax_c.inset_axes([0.330, 0.448, 0.658, 0.386], zorder=3)
    ax_cb.set_xscale("log")
    ax_cb.set_xlim(100, 32000)
    ax_cb.set_ylim(-0.55, 4.55)
    ax_cb.invert_yaxis()
    ax_cb.set_facecolor("white")

    ax_cb.axhline(0.50, color="#94A3B8", lw=0.65, ls="--", zorder=2)
    ax_cb.text(28500, 1.55, "Held-out external\n85.9% of sample", fontsize=FS_S, fontweight="bold",
               color=TXT_BLK, ha="right", va="center", linespacing=1.18,
               bbox=dict(boxstyle="square,pad=0.12", fc="#FFFFFF", ec="none"), zorder=4)

    for gx in (100, 1000, 10000):
        ax_cb.axvline(gx, color="#E2E8F0", lw=0.55, zorder=1)

    blocks_c = [
        (0, "Development",        2142, C_RAW,    "2,142"),
        (1, "Unseen brain age",    260, C_BLUE,   "260"),
        (2, "Clinical & task",     816, C_BLUE,   "816"),
        (3, "Hospital A",         9282, C_TEL_DK, "9,282"),
        (4, "Hospital B",         2711, C_TEL_DK, "2,711"),
    ]
    for yi, blab, bval, bcol, btxt in blocks_c:
        ax_cb.plot([100, bval], [yi, yi], color=bcol, lw=1.55, solid_capstyle="butt", zorder=3)
        ax_cb.plot([bval], [yi], marker="o", ms=4.2, mfc=bcol, mec="white", mew=0.60, zorder=4)
        ax_cb.text(bval * 1.18, yi, btxt, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center", zorder=5)

    ax_cb.set_yticks([0, 1, 2, 3, 4])
    ax_cb.set_yticklabels([b[1] for b in blocks_c], fontsize=FS_S, color=TXT_BLK)
    ax_cb.tick_params(axis="y", length=0, pad=3.5)
    ax_cb.set_xticks([100, 1000, 10000])
    ax_cb.set_xticklabels(["100", "1,000", "10,000"], fontsize=FS_S, color=TXT_BLK)
    ax_cb.xaxis.set_minor_locator(plt.NullLocator())
    ax_cb.tick_params(axis="x", length=2.4, width=0.6, pad=1.6, color=C_INK)
    ax_cb.spines["top"].set_visible(False)
    ax_cb.spines["right"].set_visible(False)
    ax_cb.spines["left"].set_color(C_INK)
    ax_cb.spines["left"].set_linewidth(0.68)
    ax_cb.spines["bottom"].set_color(C_INK)
    ax_cb.spines["bottom"].set_linewidth(0.68)
    ax_c.text(0.659, 0.338, "Participants / first visits (log scale)", fontsize=FS_S,
              color=TXT_BLK, ha="center", va="center")

    # Clean whitespace separation (no grey horizontal divider line)

    # Bottom Row 1: 10 downstream decoders — 10-unit proportional bar (pure black text)
    ax_c.text(0.004, 0.204, "10 decoders", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    dec_x0 = 0.235
    dec_gap = 0.016
    dec_avail = 0.988 - dec_x0 - 2 * dec_gap
    unit_w = dec_avail / 10.0
    dec_groups = [
        (3, "3 classical",  "#CBD5E1"),
        (2, "2 CNNs",       C_AMB_HDR),
        (5, "5 frozen FMs", C_TEL_HDR),
    ]
    cx_d = dec_x0
    for n_u, glabel, gfc in dec_groups:
        gw = n_u * unit_w
        ax_c.text(cx_d + gw * 0.5, 0.262, glabel, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center")
        ax_c.add_patch(Rectangle((cx_d, 0.174), gw, 0.058, facecolor=gfc, edgecolor=C_INK, lw=0.65, zorder=3))
        for k in range(1, n_u):
            ax_c.plot([cx_d + k * unit_w, cx_d + k * unit_w], [0.174, 0.232], color="white", lw=0.80, zorder=4)
        cx_d += gw + dec_gap

    # Bottom Row 2: 8 clinical disorders — categorized chips (pure black text)
    ax_c.text(0.004, 0.056, "8 disorders", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    raw_dis = [
        ("AD",      0.064, C_COR_LT),
        ("FTD",     0.076, C_COR_LT),
        ("PD",      0.064, C_COR_LT),
        ("SCZ",     0.078, "#E6F1FA"),
        ("MDD",     0.084, "#E6F1FA"),
        ("ADHD",    0.098, "#E6F1FA"),
        ("Anxiety", 0.118, "#E6F1FA"),
        ("Bipolar", 0.114, "#E6F1FA"),
    ]
    d_x = 0.235
    d_gap = 0.007
    d_grp_gap = 0.020
    d_scale = (0.988 - d_x - 6 * d_gap - d_grp_gap) / sum(r[1] for r in raw_dis)
    dis_specs = [(lab, w * d_scale, fc) for lab, w, fc in raw_dis]

    w_neuro = sum(d[1] for d in dis_specs[:3]) + 2 * d_gap
    x_psych0 = d_x + w_neuro + d_grp_gap
    w_psych = sum(d[1] for d in dis_specs[3:]) + 4 * d_gap
    ax_c.text(d_x + w_neuro * 0.5, 0.118, "Neurodegenerative", fontsize=FS_S, fontweight="bold",
              color=TXT_BLK, ha="center", va="center")
    ax_c.text(x_psych0 + w_psych * 0.5, 0.118, "Psychiatric", fontsize=FS_S, fontweight="bold",
              color=TXT_BLK, ha="center", va="center")
    sep_x = d_x + w_neuro + d_grp_gap * 0.5
    ax_c.plot([sep_x, sep_x], [0.018, 0.128], color="#CBD5E1", lw=0.65, zorder=2)

    cur_x = d_x
    for idx_d, (dlab, dw, dfc) in enumerate(dis_specs):
        ax_c.add_patch(Rectangle((cur_x, 0.020), dw, 0.070, facecolor=dfc, edgecolor=C_INK, lw=0.58, zorder=3))
        ax_c.text(cur_x + dw * 0.5, 0.055, dlab, fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
        cur_x += dw + (d_grp_gap if idx_d == 2 else d_gap)

    # =========================================================================
    # PANEL d (84.5 x 42.5 mm): 4-to-1 architectural fan-in + zero-based CPU latency
    # =========================================================================
    ax_d = _axes_mm(fig, 93.0, 124.2, 84.5, 42.5, FIG_W_MM, FIG_H_MM)
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)
    ax_d.axis("off")
    ax_d.text(0.000, 0.995, "d", fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top")
    ax_d.text(
        0.044, 0.995,
        "Unified four-state model and CPU latency",
        fontsize=FS_L, fontweight="bold", color=TXT_BLK, va="top",
    )

    # Compact top key row synced to exact y = 0.878 with Panel c
    ax_d.add_patch(Rectangle((0.004, 0.860), 0.024, 0.036, facecolor=C_AMB_LT, edgecolor=C_INK, lw=0.60, zorder=4))
    ax_d.text(0.036, 0.878, "Auto router", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")
    ax_d.add_patch(Rectangle((0.238, 0.860), 0.024, 0.036, facecolor=C_COR_LT, edgecolor=C_INK, lw=0.60, ls="--", zorder=4))
    ax_d.text(0.270, 0.878, r"Context $d$", fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="left", va="center")

    # Top architectural zone (y = 0.345 .. 0.822): 4 state chips -> Unified WaveEdit-EEG -> Target EEG
    states_d = [
        ("Eye state",   C_AMB_LT,  "-"),
        ("Fatigue",     C_COR_LT,  "--"),
        ("Sleep loss",  "#E6F1FA", "--"),
        ("Active task", C_TEL_LT,  "--"),
    ]
    chip_h = 0.095
    chip_ys = [0.720, 0.596, 0.472, 0.348]
    y_bus_mid = 0.582
    x_chip_r = 0.262
    x_spine = 0.308

    ax_d.plot([x_spine, x_spine], [chip_ys[-1] + chip_h * 0.5, chip_ys[0] + chip_h * 0.5],
              color=C_INK, lw=0.78, zorder=3)
    ax_d.plot([x_spine], [y_bus_mid], marker="o", ms=2.6, mfc=C_INK, mec="none", zorder=5)
    _arrow(ax_d, x_spine, y_bus_mid, 0.358, y_bus_mid, color=C_INK, lw=0.85, hl=2.6, hw=1.5, shrinkA=0.0, shrinkB=0.0)

    for (sname, sfc, sls), sy in zip(states_d, chip_ys):
        ax_d.add_patch(Rectangle((0.004, sy), x_chip_r - 0.004, chip_h,
                                 facecolor=sfc, edgecolor=C_INK, lw=0.65, linestyle=sls, zorder=3))
        ax_d.text(0.004 + (x_chip_r - 0.004) * 0.5, sy + chip_h * 0.5, sname,
                  fontsize=FS_S, fontweight="bold", color=TXT_BLK, ha="center", va="center", zorder=4)
        ym = sy + chip_h * 0.5
        ax_d.plot([x_chip_r, x_spine], [ym, ym], color=C_INK, lw=0.72, linestyle=sls, zorder=3)

    # Center sharp header-bar stacked block
    mx, my, mw, mh = 0.362, 0.350, 0.402, 0.464
    hdr_h_d = 0.114
    ax_d.add_patch(Rectangle((mx + 0.011, my + 0.015), mw, mh, facecolor="#BCE3DA", edgecolor=C_INK, lw=0.65, zorder=2))
    ax_d.add_patch(Rectangle((mx, my), mw, mh, facecolor="#FFFFFF", edgecolor=C_INK, lw=0.85, zorder=3))
    ax_d.add_patch(Rectangle((mx, my + mh - hdr_h_d), mw, hdr_h_d, facecolor=C_TEL_HDR, edgecolor=C_INK, lw=0.85, zorder=4))
    ax_d.text(mx + mw * 0.5, my + mh - hdr_h_d * 0.5, "Unified WaveEdit-EEG",
              fontsize=FS_M, fontweight="bold", style="italic", color=TXT_BLK, ha="center", va="center", zorder=5)

    mcx = mx + mw * 0.5
    ax_d.text(mcx, 0.642, "1 shared model · 4 states", fontsize=FS_S, fontweight="bold",
              color=TXT_BLK, ha="center", va="center", zorder=5)
    ax_d.add_patch(Rectangle((mcx - 0.095, 0.488), 0.190, 0.096, facecolor=C_COR_LT, edgecolor=C_INK, lw=0.68, zorder=4))
    ax_d.text(mcx, 0.536, r"$\mathrm{FiLM}(d)$", fontsize=FS_S, fontweight="bold",
              color=TXT_BLK, ha="center", va="center", zorder=5)
    ax_d.text(mcx, 0.414, "1.02–2.6 MiB · 1 checkpoint", fontsize=FS_S,
              color=TXT_BLK, ha="center", va="center", zorder=5)

    # Output arrow -> sharp Target EEG card
    _arrow(ax_d, mx + mw + 0.011, y_bus_mid, 0.818, y_bus_mid, color=C_INK, lw=0.85, hl=2.6, hw=1.5, shrinkA=0.0, shrinkB=0.0)
    ox, oy, ow, oh = 0.822, 0.432, 0.168, 0.300
    ax_d.add_patch(Rectangle((ox, oy), ow, oh, facecolor="#EBF5FB", edgecolor=C_INK, lw=0.72, zorder=3))
    tw_d = np.linspace(0.0, 1.0, 120)
    env_d = 0.72 + 0.28 * np.sin(np.pi * tw_d)
    yw_d = (oy + oh * 0.72) + 0.042 * env_d * np.sin(2 * np.pi * 5.0 * tw_d)
    ax_d.plot(ox + 0.016 + tw_d * (ow - 0.032), yw_d, color=C_BLUE, lw=0.95, solid_capstyle="round", zorder=4)
    ax_d.text(ox + ow * 0.5, oy + oh * 0.27, "Target\nEEG", fontsize=FS_M, fontweight="bold",
              color=TXT_BLK, ha="center", va="center", linespacing=1.12, zorder=4)

    # Clean whitespace separation (no grey horizontal divider line)

    # Bottom quantitative strip: 3 transparent zero-based pure-CPU latency bars
    ax_d.text(0.004, 0.268, "Pure-CPU latency", fontsize=FS_M, fontweight="bold", color=TXT_BLK, ha="left", va="center")

    ax_lat = ax_d.inset_axes([0.305, 0.056, 0.685, 0.178], zorder=3)
    ax_lat.set_xlim(0.0, 1.68)
    ax_lat.set_ylim(-0.55, 2.55)
    ax_lat.invert_yaxis()
    ax_lat.set_facecolor("white")

    for gx in (0.5, 1.0, 1.5):
        ax_lat.axvline(gx, color="#E2E8F0", lw=0.55, zorder=1)

    lat_bars = [
        (0, "32-s full",        0.22, C_TEL_HDR, "0.22 s"),
        (1, "5-min unified",    0.64, C_BLUE,    "0.64 s"),
        (2, "5-min full",       1.30, "#004C78", "1.30 s"),
    ]
    for yi, llab, lval, lfc, ltxt in lat_bars:
        ax_lat.barh(yi, lval, height=0.62, color=lfc, edgecolor=C_INK, linewidth=0.62, zorder=3)
        ax_lat.text(lval + 0.045, yi, ltxt, fontsize=FS_S, fontweight="bold", color=TXT_BLK,
                    ha="left", va="center",
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=4)

    ax_lat.set_yticks([0, 1, 2])
    ax_lat.set_yticklabels([b[1] for b in lat_bars], fontsize=FS_S, color=TXT_BLK)
    ax_lat.tick_params(axis="y", length=0, pad=3.2)
    ax_lat.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax_lat.set_xticklabels(["0", "0.5", "1.0", "1.5 s"], fontsize=FS_S, color=TXT_BLK)
    ax_lat.tick_params(axis="x", length=2.2, width=0.6, pad=1.4, color=C_INK)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)
    ax_lat.spines["left"].set_color(C_INK)
    ax_lat.spines["left"].set_linewidth(0.68)
    ax_lat.spines["bottom"].set_color(C_INK)
    ax_lat.spines["bottom"].set_linewidth(0.68)

    save_and_audit(fig, "Fig1_overview_architecture", dpi=600)


if __name__ == "__main__":
    build_fig1()
