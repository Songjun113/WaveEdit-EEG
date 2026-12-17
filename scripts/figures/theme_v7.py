#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified npj Digital Medicine / Nature Visual Theme (v7) for WaveEdit-EEG.
Locked to Astra Round 1 visual grammar:
  - 180.0 mm double-column width (7.0866 in)
  - Editable TrueType vector PDF (pdf.fonttype = 42) + SVG (svg.fonttype = "none") + 600 DPI PNG
  - Exact 7-role Okabe-Ito colorblind-safe palette (yellow excluded for contrast)
  - Strict Zero-Codename Gate across all rendered figure PDFs
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

V7_ROOT = Path(r"${WAVEEDIT_REPORT_ROOT}")
FIG_DIR = V7_ROOT / "figures"
SCRIPT_DIR = V7_ROOT / "fig_scripts"
SD_DIR = V7_ROOT / "source_data"
RES_DIR = Path(r"${WAVEEDIT_WORK_ROOT}/results")

DOUBLE_COL_MM = 180.0
DOUBLE_COL_IN = DOUBLE_COL_MM / 25.4  # 7.086614 in

# Locked 7-role Okabe-Ito semantic palette (Astra Round 1)
PALETTE: Dict[str, str] = {
    "raw":          "#000000",  # Raw / unedited / reference
    "raw_soft":     "#475569",  # Secondary slate for muted raw reference
    "waveedit":     "#0072B2",  # WaveEdit / primary intervention (Okabe-Ito Blue)
    "waveedit_dk":  "#084C78",
    "waveedit_lt":  "#D9ECF7",
    "real_target":  "#009E73",  # Real measured target / paired dual-state (Bluish Green)
    "real_lt":      "#DCF5EC",
    "pooled":       "#E69F00",  # Pooled training / retraining (Okabe-Ito Orange)
    "pooled_dk":    "#9C6800",
    "pooled_lt":    "#FDF3D7",
    "tta":          "#56B4E9",  # TTA / alignment / alternative computational baseline (Sky Blue)
    "tta_dk":       "#2478A8",
    "harm":         "#D55E00",  # Harm / off-target activation / adverse change (Vermillion)
    "harm_lt":      "#FCEAE0",
    "compound":     "#CC79A7",  # Compound states / interaction / context-dependent (Reddish Purple)
    "compound_dk":  "#8B3B68",
    "compound_lt":  "#F8EBF2",
    "ink":          "#0F172A",
    "muted":        "#64748B",
    "grid":         "#E5E9F0",
    "border":       "#CBD5E1",
    "bg_tint":      "#F8FAFC",
}

CMAP_SIGNED = LinearSegmentedColormap.from_list(
    "okabe_signed", [PALETTE["harm"], "#FFFFFF", PALETTE["waveedit"]], N=256
)
CMAP_OFFTARGET = LinearSegmentedColormap.from_list(
    "okabe_offtarget", ["#FFFFFF", "#FCD8C2", PALETTE["harm"]], N=256
)

MODEL_DISPLAY: Dict[str, str] = {
    "welch_165d":      "Multiband spectral",
    "welch_si85d":     "Normalized spectral",
    "riemannian_spd":  "Riemannian SPD",
    "EEGNet":          "EEGNet",
    "ShallowConvNet":  "ShallowConvNet",
    "frozen_eegpt":    "EEGPT*",
    "frozen_labram":   "LaBraM*",
    "frozen_biot":     "BIOT*",
    "frozen_cbramod":  "CBraMod*",
    "frozen_neurorvq": "NeuroRVQ*",
}

MODEL_ORDER: List[str] = [
    "welch_165d", "welch_si85d", "riemannian_spd",
    "EEGNet", "ShallowConvNet",
    "frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq",
]

FORBIDDEN_PDF_REGEX = re.compile(
    r"PsyEEG|\bOracle\b|\bb2_|200\s*Hz|"
    r"\bDEV4\b|\bEXT5\b|\bAdult-?4\b|\b3SRC\b|\bLDO3\b|"
    r"\bBase\s*A\b|\bBaseA\b|"
    r"Discard_EO|Despike_Only|\bDespike\b|FullEDF|"
    r"Welch-?165|\bWelch\b|Welch-?SI85|\bSI85\b|"
    r"\bsCFM\b|ds00\d+|osf_f6pw3|_",
    re.IGNORECASE,
)


def apply_nature_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7.2,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.4,
        "legend.frameon": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.15,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=9.5, fontweight="bold", color=PALETTE["ink"],
        va="bottom", ha="left",
    )


def save_and_audit(fig: plt.Figure, stem: str, dpi: int = 600) -> Dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    svg_p = FIG_DIR / f"{stem}.svg"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # Zero-Codename PDF text audit
    doc = fitz.open(pdf_p)
    txt = "\n".join(page.get_text("text") for page in doc)
    doc.close()
    hits = sorted(set(FORBIDDEN_PDF_REGEX.findall(txt)))
    if hits:
        print(f"[ZERO-CODENAME WARNING] {stem}.pdf contains forbidden tokens: {hits}", flush=True)
    else:
        print(f"[ZERO-CODENAME PASS] {stem}.pdf clean ({png_p.stat().st_size // 1024} KB PNG)", flush=True)
    return {"pdf": str(pdf_p), "svg": str(svg_p), "png": str(png_p), "forbidden_hits": hits}
