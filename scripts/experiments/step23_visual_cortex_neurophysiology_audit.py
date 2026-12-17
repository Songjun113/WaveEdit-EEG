#!/usr/bin/env python3
"""
Step 23: Visual Cortex Neurophysiology Direct Audit (5 Classic Feature Groups)
         on Locked Zero-Exposure Split DEV4 (N=2,142) -> EXT5 (N=260).

Compares 6 editing arms + Oracle_EC on matched valid windows L_match = min(lec_ext, leo_ext):
  - Direct_EO
  - Baseline_A (linear STFT gain)
  - 1D_CycleGAN_Patched (valid lengths + explicit CAR)
  - B2_Step9_Lite (1-epoch DeepFilterNet + Site B2 gate)
  - WaveEdit_Final_Arm1_ZeroShot (8Ep_ModCoh_NoACF + strict single-subject alpha=0, kappa=1.5)
  - WaveEdit_Final_Arm1_SiteB2   (8Ep_ModCoh_NoACF + per-cohort unlabeled B2 gate)
  - Oracle_EC (ground-truth target EC reference, ZERO leakage into any model or threshold)

5 Classic Visual Cortex Neurophysiology Feature Groups:
  1. Periodic Alpha Peak vs Aperiodic 1/f Exponent & Offset (Donoghue Nat Neurosci 2020)
  2. Occipital-to-Frontal Alpha Spatial Gradient (O1/O2 - Fp1/Fp2/F3/F4, dB)
  3. Occipital Alpha Spindle Burst Dynamics (Duty Cycle %, Burst Rate /min, Mean Duration ms)
  4. Visual-Parietal-Frontal Network Coupling (O1/O2 <-> P3/P4 & F3/F4; alpha & low-beta wPLI / orth-AEC)
  5. Spatial Selectivity: Frontal Ocular Low-Freq Kurtosis Residual vs Occipital Periodic Alpha Peak Error

Outputs:
  - results/step23_visual_cortex_neurophysiology_audit.json
  - results/fig6_visual_cortex_neurophysiology.{png,pdf,svg} (300 DPI, 2x3 publication figure, zero PII)

Hard Boundaries:
  - Pure CPU (12 threads), NEVER touches CUDA_VISIBLE_DEVICES.
  - ZERO writes to /data0; ZERO sealed pools; ZERO edits to manuscripts/ or spec/decisions.md.
  - ZERO PII / raw subject IDs saved on disk.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if "${WAVEEDIT_LEGACY_ROOT}/src" not in sys.path:
    sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import orthoeeg_cohort_loader as ocl  # noqa: E402
import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step14_literature_baselines_and_authenticity as s14  # noqa: E402
import step15_full8ep_modulation_upgrade as s15  # noqa: E402
import step20b_patch_step14_and_step19 as s20b  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_JSON = RES_DIR / "step23_visual_cortex_neurophysiology_audit.json"
FIG_STEM = RES_DIR / "fig6_visual_cortex_neurophysiology"

SEED = 20261203
CH16 = list(ocl.CH16)
IDX_O = [CH16.index("O1"), CH16.index("O2")]
IDX_P = [CH16.index("P3"), CH16.index("P4")]
IDX_POST = IDX_O + IDX_P
IDX_FP = [CH16.index("Fp1"), CH16.index("Fp2")]
IDX_F = [CH16.index("F3"), CH16.index("F4")]
IDX_FRONT = IDX_FP + IDX_F

ARM_ORDER = (
    "Direct_EO",
    "Baseline_A",
    "1D_CycleGAN_Patched",
    "B2_Step9_Lite",
    "WaveEdit_Final_Arm1_ZeroShot",
    "WaveEdit_Final_Arm1_SiteB2",
)
ARM_SHORT = {
    "Direct_EO": "Direct EO",
    "Baseline_A": "Baseline A",
    "1D_CycleGAN_Patched": "1D CycleGAN",
    "B2_Step9_Lite": "B2 Lite",
    "WaveEdit_Final_Arm1_ZeroShot": "WaveEdit (ZS)",
    "WaveEdit_Final_Arm1_SiteB2": "WaveEdit (B2)",
    "Oracle_EC": "Oracle EC",
}


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def paired_boot_err(err_a: np.ndarray, err_b: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    """Paired bootstrap for mean(err_a - err_b) where lower error is better (negative = a beats b)."""
    d = err_a - err_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd = np.mean(d[idx], axis=1)
    return {
        "delta_mae": round(float(np.mean(d)), 4),
        "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    }


def eval_scalar_vs_oracle(pred: np.ndarray, true: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
    err = np.abs(pred - true)
    mae = float(np.mean(err))
    rng = np.random.default_rng(SEED + 31)
    idx = rng.integers(0, len(err), size=(n_boot, len(err)))
    b_mae = np.mean(err[idx], axis=1)
    r = float(stats.pearsonr(pred, true)[0]) if (np.std(pred) > 1e-10 and np.std(true) > 1e-10) else 0.0
    return {
        "mean": round(float(np.mean(pred)), 4),
        "sd": round(float(np.std(pred)), 4),
        "mae_vs_ec": round(mae, 4),
        "mae_ci95": [round(float(np.percentile(b_mae, 2.5)), 4), round(float(np.percentile(b_mae, 97.5)), 4)],
        "r_vs_ec": round(r, 4),
    }


# ---------------------------------------------------------------------------
# Zero-Leakage DEV4 Training of B2_Step9_Lite & WaveEdit_Final_Arm1 (8Ep_ModCoh_NoACF)
# ---------------------------------------------------------------------------

def train_dev4_lite_and_arm1(
    X_eo_s: np.ndarray,
    X_ec_s: np.ndarray,
    leo_s: np.ndarray,
    lec_s: np.ndarray,
    M_eo_s: np.ndarray,
    M_eo_inv_s: np.ndarray,
    dM_s: np.ndarray,
    c_s: np.ndarray,
    device: torch.device,
    epochs_8ep: int = 6,
    epochs_lite: int = 20,
    batch_size: int = 64,
) -> Tuple[nn.Module, nn.Module]:
    """
    Zero-leakage training strictly on DEV4:
      1. Split DEV4 subjects into train_sub (85%) / val_sub (15%) FIRST (per-cohort stratified).
      2. Fit upstream equal_cohort Ridge STRICTLY on train_sub (ZERO val_sub EC leakage!).
      3. Train `B2_Step9_Lite` (1-epoch EEGDeepFilterNet) and `WaveEdit_Final_Arm1` (8Ep_ModCoh_NoACF:
         MultiScaleEEGDeepFilterNet with P_C + L_mod + L_band_cov, w_acf=0).
    """
    rng = np.random.default_rng(SEED)
    N = len(c_s)
    tr_sub_list, va_sub_list = [], []
    for c in sorted(set(c_s.tolist())):
        idx = rng.permutation(np.where(c_s == c)[0])
        nv = max(1, int(round(0.15 * len(idx))))
        va_sub_list.append(idx[:nv])
        tr_sub_list.append(idx[nv:])
    tr_sub = np.sort(np.concatenate(tr_sub_list))
    va_sub = np.sort(np.concatenate(va_sub_list))
    assert len(set(tr_sub.tolist()).intersection(set(va_sub.tolist()))) == 0

    X_inv_tr = M_eo_inv_s[tr_sub].reshape(-1, 720).astype(np.float64)
    X_inv_va = M_eo_inv_s[va_sub].reshape(-1, 720).astype(np.float64)
    m_eq_tr = s7.fit_ridge_loco_cv(X_inv_tr, dM_s[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_tr = s7.predict_ridge(m_eq_tr, X_inv_tr).reshape(len(tr_sub), 16, 45)
    dM_va = s7.predict_ridge(m_eq_tr, X_inv_va).reshape(len(va_sub), 16, 45)

    X_ap2_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo_s[tr_sub], dM_tr, kappa=1.5)
    X_ap2_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo_s[va_sub], dM_va, kappa=1.5)

    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    # 1. Train WaveEdit_Final_Arm1 (8Ep_ModCoh_NoACF: w_mod=0.25, w_acf=0.0, w_coh=0.30, use_pc=True)
    X_tr_all, T_tr_all, _, cs_tr = s15.build_8ep_paired_tensors(X_ap2_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub])
    X_va_all, T_va_all, _, _ = s15.build_8ep_paired_tensors(X_ap2_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub])
    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr == c))) for c in sorted(set(cs_tr.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr], dtype=np.float64)
    tr_w /= tr_w.sum()

    va_eval = rng.choice(len(X_va_all), size=min(512, len(X_va_all)), replace=False) if len(X_va_all) > 512 else np.arange(len(X_va_all))
    X_va_t = torch.from_numpy(X_va_all[va_eval]).to(device)
    T_va_t = torch.from_numpy(T_va_all[va_eval]).to(device)

    torch.manual_seed(SEED)
    m_arm1 = s15.MultiScaleEEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5).to(device)
    opt1 = torch.optim.AdamW(m_arm1.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, epochs_8ep))

    def _mod_coh_noacf(y: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B, C, T = y.shape
        Sy = torch.stft(y.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
        St = torch.stft(target.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
        # 0.5-4 Hz alpha-envelope modulation spectrum
        ey = torch.log(torch.abs(Sy[:, :, 2:5, :]).mean(dim=2) + 1e-4)
        et = torch.log(torch.abs(St[:, :, 2:5, :]).mean(dim=2) + 1e-4)
        ey, et = ey - ey.mean(dim=-1, keepdim=True), et - et.mean(dim=-1, keepdim=True)
        my = torch.abs(torch.fft.rfft(ey, dim=-1))[:, :, 2:17]
        mt = torch.abs(torch.fft.rfft(et, dim=-1))[:, :, 2:17]
        l_mod = F.l1_loss(my / (my.mean(dim=-1, keepdim=True) + 1e-5), mt / (mt.mean(dim=-1, keepdim=True) + 1e-5))
        # Band-specific 16x16 Hermitian spatial coherence
        l_coh = torch.tensor(0.0, device=y.device)
        for b_lo, b_hi in ((1, 3), (3, 5), (5, 14)):
            zy = Sy[:, :, b_lo:b_hi, :].reshape(B, C, -1)
            zt = St[:, :, b_lo:b_hi, :].reshape(B, C, -1)
            zy_u = zy / torch.sqrt((zy.real.pow(2) + zy.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
            zt_u = zt / torch.sqrt((zt.real.pow(2) + zt.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
            cy_re = torch.matmul(zy_u.real, zy_u.real.transpose(-1, -2)) + torch.matmul(zy_u.imag, zy_u.imag.transpose(-1, -2))
            cy_im = torch.matmul(zy_u.imag, zy_u.real.transpose(-1, -2)) - torch.matmul(zy_u.real, zy_u.imag.transpose(-1, -2))
            ct_re = torch.matmul(zt_u.real, zt_u.real.transpose(-1, -2)) + torch.matmul(zt_u.imag, zt_u.imag.transpose(-1, -2))
            ct_im = torch.matmul(zt_u.imag, zt_u.real.transpose(-1, -2)) - torch.matmul(zt_u.real, zt_u.imag.transpose(-1, -2))
            denom = float(zy.shape[-1])
            l_coh = l_coh + F.l1_loss(cy_re / denom, ct_re / denom) + 0.5 * F.l1_loss(cy_im / denom, ct_im / denom)
        return 0.25 * l_mod + 0.30 * (l_coh / 3.0)

    best_v1, best_s1 = float("inf"), copy.deepcopy(m_arm1.state_dict())
    steps_ep = max(1, min(len(X_tr_all) // batch_size, 120))
    for _ in range(epochs_8ep):
        m_arm1.train()
        for _ in range(steps_ep):
            bi = rng.choice(len(X_tr_all), size=min(batch_size, len(X_tr_all)), replace=False, p=tr_w)
            xb, tb = torch.from_numpy(X_tr_all[bi]).to(device), torch.from_numpy(T_tr_all[bi]).to(device)
            opt1.zero_grad()
            xh, sh, sc, si = m_arm1(xb)
            loss = s7.physical_loss_with_id_preservation(xh, xb, tb, sh, sc, si, windows, use_id_loss=True) + _mod_coh_noacf(xh, tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_arm1.parameters(), 1.0)
            opt1.step()
        sched1.step()
        m_arm1.eval()
        vls = []
        with torch.no_grad():
            for st in range(0, len(va_eval), batch_size):
                ed = min(st + batch_size, len(va_eval))
                xh, sh, sc, si = m_arm1(X_va_t[st:ed])
                vls.append(float(s7.physical_loss_with_id_preservation(xh, X_va_t[st:ed], T_va_t[st:ed], sh, sc, si, windows, use_id_loss=True).item()))
        if float(np.mean(vls)) < best_v1:
            best_v1 = float(np.mean(vls))
            best_s1 = copy.deepcopy(m_arm1.state_dict())
    m_arm1.load_state_dict(best_s1)
    m_arm1.eval()

    # 2. Train B2_Step9_Lite (1-epoch EEGDeepFilterNet) on same zero-leakage train_sub / val_sub
    torch.manual_seed(SEED)
    m_lite = s7.EEGDeepFilterNet(n_ch=16, hidden=24, n_taps=5, use_id_gate=True).to(device)
    opt_l = torch.optim.AdamW(m_lite.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=max(1, epochs_lite))
    X_tr0, T_tr0 = X_ap2_tr[:, 0].astype(np.float32), X_ec_s[tr_sub, 0].astype(np.float32)
    X_va0 = torch.from_numpy(X_ap2_va[:, 0].astype(np.float32)).to(device)
    T_va0 = torch.from_numpy(X_ec_s[va_sub, 0].astype(np.float32)).to(device)
    w_tr0 = np.array([1.0 / max(1, int(np.sum(c_s[tr_sub] == c))) for c in c_s[tr_sub]], dtype=np.float64)
    w_tr0 /= w_tr0.sum()
    best_vl, best_sl = float("inf"), copy.deepcopy(m_lite.state_dict())
    steps_l = max(1, len(X_tr0) // 32)
    for _ in range(epochs_lite):
        m_lite.train()
        for _ in range(steps_l):
            bi = rng.choice(len(X_tr0), size=min(32, len(X_tr0)), replace=False, p=w_tr0)
            xb, tb = torch.from_numpy(X_tr0[bi]).to(device), torch.from_numpy(T_tr0[bi]).to(device)
            opt_l.zero_grad()
            xh, sh, sc, si = m_lite(xb)
            loss = s7.physical_loss_with_id_preservation(xh, xb, tb, sh, sc, si, windows, use_id_loss=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_lite.parameters(), 1.0)
            opt_l.step()
        sched_l.step()
        m_lite.eval()
        with torch.no_grad():
            xh, sh, sc, si = m_lite(X_va0)
            vl = float(s7.physical_loss_with_id_preservation(xh, X_va0, T_va0, sh, sc, si, windows, use_id_loss=True).item())
        if vl < best_vl:
            best_vl = vl
            best_sl = copy.deepcopy(m_lite.state_dict())
    m_lite.load_state_dict(best_sl)
    m_lite.eval()
    return m_lite, m_arm1


# ---------------------------------------------------------------------------
# 5 Visual Cortex Neurophysiology Feature Extractors
# ---------------------------------------------------------------------------

def compute_dev4_burst_threshold(X_ec_dev: np.ndarray, X_eo_dev: np.ndarray, lec_dev: np.ndarray, leo_dev: np.ndarray) -> float:
    """
    Compute a fixed, zero-target-leakage occipital alpha envelope burst threshold STRICTLY on DEV4:
      env_norm(t) = |Hilbert(bandpass_8_13(x_O1O2))| / RMS(bandpass_2_40(x_O1O2))
      thr_src = median of pooled DEV4 (EC + EO) occipital normalized alpha envelope.
    """
    sos_alp = signal.butter(4, [8.0, 13.0], btype="band", fs=200.0, output="sos")
    sos_bb = signal.butter(4, [2.0, 40.0], btype="band", fs=200.0, output="sos")
    rng = np.random.default_rng(SEED + 77)
    sub_idx = rng.choice(len(lec_dev), size=min(400, len(lec_dev)), replace=False)
    vals = []
    for X_arr, L_arr in ((X_ec_dev, lec_dev), (X_eo_dev, leo_dev)):
        for i in sub_idx:
            L = min(2, int(L_arr[i]))
            if L <= 0:
                continue
            ep = X_arr[i, :L].astype(np.float64)
            ep = ep - np.mean(ep, axis=1, keepdims=True)
            x_occ = ep[:, IDX_O, :]  # (L, 2, 800)
            x_bb = signal.sosfiltfilt(sos_bb, x_occ, axis=-1)[:, :, 50:-50]
            rms_bb = np.sqrt(np.mean(x_bb ** 2, axis=-1, keepdims=True)) + 1e-8
            x_a = signal.sosfiltfilt(sos_alp, x_occ, axis=-1)
            env = np.abs(signal.hilbert(x_a, axis=-1))[:, :, 50:-50]
            vals.append((env / rms_bb).ravel()[::10])
    return float(np.median(np.concatenate(vals)))


def extract_visual_neurophys_features(
    X_ep: np.ndarray, lengths: np.ndarray, burst_thr_src: float
) -> Dict[str, Any]:
    """
    Extract all 5 visual cortex neurophysiology feature groups per subject on matched valid lengths:
      1. Posterior (O1/O2/P3/P4) aperiodic 1/f exponent, offset, and periodic alpha peak height (dB);
         also occipital-only (O1/O2) periodic alpha peak (dB) for Group 5.
      2. Occipital-to-Frontal Alpha Gradient (dB): 10 * (mean log10 P_a(O1,O2) - mean log10 P_a(Fp1,Fp2,F3,F4)).
      3. Occipital Alpha Spindle Burst Dynamics: duty cycle (%), burst rate (/min), mean duration (ms).
      4. Visual-Parietal-Frontal Coupling (alpha 8-13 Hz & low-beta 13-25 Hz wPLI & orth-AEC on 8 visual edges).
      5. Frontal (Fp1/Fp2) low-frequency (0.5-8 Hz) excess kurtosis (ocular artifact residual).
    """
    N = X_ep.shape[0]
    sos_alp = signal.butter(4, [8.0, 13.0], btype="band", fs=200.0, output="sos")
    sos_bb = signal.butter(4, [2.0, 40.0], btype="band", fs=200.0, output="sos")
    sos_low = signal.butter(4, [0.5, 8.0], btype="band", fs=200.0, output="sos")

    freqs_ref = np.fft.rfftfreq(400, d=1.0 / 200.0)  # 0..100 Hz, 0.5 Hz step
    m_2_40 = (freqs_ref >= 2.0) & (freqs_ref <= 40.0)
    m_aper = ((freqs_ref >= 2.0) & (freqs_ref <= 6.5)) | ((freqs_ref >= 15.0) & (freqs_ref <= 40.0))
    m_alp = (freqs_ref >= 8.0) & (freqs_ref <= 13.0)
    log_f_aper = np.log10(freqs_ref[m_aper])
    log_f_alp = np.log10(freqs_ref[m_alp])

    aper_exp = np.zeros(N, dtype=np.float64)
    aper_off = np.zeros(N, dtype=np.float64)
    per_alp_post = np.zeros(N, dtype=np.float64)
    per_alp_occ = np.zeros(N, dtype=np.float64)
    occ_front_grad_db = np.zeros(N, dtype=np.float64)
    burst_duty_pct = np.zeros(N, dtype=np.float64)
    burst_rate_min = np.zeros(N, dtype=np.float64)
    burst_dur_ms = np.zeros(N, dtype=np.float64)
    fp_lowfreq_kurt = np.zeros(N, dtype=np.float64)
    psd_post_log10 = np.zeros((N, int(np.sum(m_2_40))), dtype=np.float64)

    def _fit_aperiodic_and_peak(psd_1d: np.ndarray) -> Tuple[float, float, float]:
        log_p = np.log10(np.maximum(psd_1d, 1e-12))
        # Robust Siegel repeated-medians linear fit on 2-6.5 Hz U 15-40 Hz (immune to spectral bumps)
        res = stats.siegelslopes(log_p[m_aper], log_f_aper)
        slope, intercept = float(res.slope), float(res.intercept)
        aper_at_alp = intercept + slope * log_f_alp
        peak_db = float(np.max(10.0 * (log_p[m_alp] - aper_at_alp)))
        return -slope, intercept, peak_db

    for i in range(N):
        L = int(lengths[i])
        ep = X_ep[i, :L].astype(np.float64)
        ep = ep - np.mean(ep, axis=1, keepdims=True)

        # Welch PSD (L, 16, F) -> mean over epochs -> (16, F)
        _, psd_ep = signal.welch(ep, fs=200.0, window="hann", nperseg=400, noverlap=200, axis=-1)
        psd_ch = np.mean(psd_ep, axis=0)

        # Group 1: Posterior (O1/O2/P3/P4) & Occipital (O1/O2) aperiodic 1/f + periodic alpha peak
        psd_post = np.mean(psd_ch[IDX_POST], axis=0)
        psd_post_log10[i] = np.log10(np.maximum(psd_post[m_2_40], 1e-12))
        ex, of, pk_post = _fit_aperiodic_and_peak(psd_post)
        aper_exp[i], aper_off[i], per_alp_post[i] = ex, of, pk_post

        psd_occ = np.mean(psd_ch[IDX_O], axis=0)
        _, _, pk_occ = _fit_aperiodic_and_peak(psd_occ)
        per_alp_occ[i] = pk_occ

        # Group 2: Occipital-to-Frontal Alpha Gradient (dB)
        lp_occ = np.mean(np.log10(np.maximum(np.mean(psd_ch[IDX_O][:, m_alp], axis=-1), 1e-12)))
        lp_fr = np.mean(np.log10(np.maximum(np.mean(psd_ch[IDX_FRONT][:, m_alp], axis=-1), 1e-12)))
        occ_front_grad_db[i] = 10.0 * (lp_occ - lp_fr)

        # Group 3: Occipital Alpha Spindle Burst Dynamics (O1/O2, zero-leakage DEV4 threshold)
        x_occ = ep[:, IDX_O, :]  # (L, 2, 800)
        x_bb = signal.sosfiltfilt(sos_bb, x_occ, axis=-1)[:, :, 50:-50]
        rms_bb = np.sqrt(np.mean(x_bb ** 2, axis=-1, keepdims=True)) + 1e-8
        x_a = signal.sosfiltfilt(sos_alp, x_occ, axis=-1)
        env_norm = np.abs(signal.hilbert(x_a, axis=-1))[:, :, 50:-50] / rms_bb  # (L, 2, 700) -> 3.5s/ep
        above = env_norm > burst_thr_src
        burst_duty_pct[i] = 100.0 * float(np.mean(above))

        # Contiguous bursts >= 200 ms (40 samples @ 200 Hz)
        n_bursts = 0
        dur_samples: List[int] = []
        total_sec = L * 2 * (700.0 / 200.0)
        for e in range(L):
            for c in range(2):
                arr = above[e, c].astype(np.int8)
                padded = np.concatenate([[0], arr, [0]])
                diff = np.diff(padded)
                starts = np.where(diff == 1)[0]
                ends = np.where(diff == -1)[0]
                for st, ed in zip(starts, ends):
                    ln = int(ed - st)
                    if ln >= 40:
                        n_bursts += 1
                        dur_samples.append(ln)
        burst_rate_min[i] = (n_bursts / max(total_sec, 1e-6)) * 60.0
        burst_dur_ms[i] = (float(np.mean(dur_samples)) * 5.0) if dur_samples else 0.0

        # Group 5: Frontal (Fp1/Fp2) low-frequency (0.5-8 Hz) excess kurtosis
        x_fp = signal.sosfiltfilt(sos_low, ep[:, IDX_FP, :], axis=-1)  # (L, 2, 800)
        k_vals = [float(stats.kurtosis(x_fp[e, c], fisher=True)) for e in range(L) for c in range(2)]
        fp_lowfreq_kurt[i] = float(np.median(k_vals))

    # Group 4: Visual-Parietal-Frontal Network Coupling (alpha & low-beta wPLI & orth-AEC)
    conn = s14.compute_connectivity_matrices(X_ep, lengths)
    iu = np.triu_indices(16, 1)
    edge_lookup = {(int(r), int(c)): idx for idx, (r, c) in enumerate(zip(iu[0], iu[1]))}

    def _edge_idx(a: int, b: int) -> int:
        return edge_lookup[(min(a, b), max(a, b))]

    vp_idx = [_edge_idx(o, p) for o in IDX_O for p in IDX_P]  # 4 Visual-Parietal edges
    vf_idx = [_edge_idx(o, f) for o in IDX_O for f in IDX_F]  # 4 Visual-Frontal edges
    vpf_idx = vp_idx + vf_idx  # 8 Visual-Parietal-Frontal edges

    vpf_conn = {
        "alpha": {
            "wpli_vpf": conn["alpha"]["wpli"][:, vpf_idx],
            "orth_aec_vpf": conn["alpha"]["orth_aec"][:, vpf_idx],
            "wpli_vp": conn["alpha"]["wpli"][:, vp_idx],
            "wpli_vf": conn["alpha"]["wpli"][:, vf_idx],
            "orth_aec_vp": conn["alpha"]["orth_aec"][:, vp_idx],
            "orth_aec_vf": conn["alpha"]["orth_aec"][:, vf_idx],
        },
        "beta": {
            "wpli_vpf": conn["beta"]["wpli"][:, vpf_idx],
            "orth_aec_vpf": conn["beta"]["orth_aec"][:, vpf_idx],
        },
    }

    return {
        "freqs_2_40": freqs_ref[m_2_40],
        "psd_post_log10": psd_post_log10,
        "aperiodic_exponent": aper_exp,
        "aperiodic_offset": aper_off,
        "periodic_alpha_peak_post_db": per_alp_post,
        "periodic_alpha_peak_occ_db": per_alp_occ,
        "occ_front_alpha_grad_db": occ_front_grad_db,
        "burst_duty_cycle_pct": burst_duty_pct,
        "burst_rate_per_min": burst_rate_min,
        "burst_mean_dur_ms": burst_dur_ms,
        "fp_lowfreq_kurtosis": fp_lowfreq_kurt,
        "vpf_conn": vpf_conn,
    }


# ---------------------------------------------------------------------------
# Publication-Quality 2x3 Figure (300 DPI, Zero Overlap, Zero PII)
# ---------------------------------------------------------------------------

def render_fig6(
    feats_by_arm: Dict[str, Dict[str, Any]],
    summary_json: Dict[str, Any],
    out_stem: Path,
) -> Dict[str, str]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    colors = {
        "Oracle_EC": "#111111",
        "Direct_EO": "#D55E00",
        "Baseline_A": "#E69F00",
        "1D_CycleGAN_Patched": "#CC79A7",
        "B2_Step9_Lite": "#56B4E9",
        "WaveEdit_Final_Arm1_ZeroShot": "#009E73",
        "WaveEdit_Final_Arm1_SiteB2": "#0072B2",
    }

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), dpi=300)
    plt.subplots_adjust(wspace=0.30, hspace=0.38, left=0.06, right=0.98, top=0.93, bottom=0.09)

    arms = list(ARM_ORDER)
    x_pos = np.arange(len(arms))
    short_lbls = [ARM_SHORT[a] for a in arms]
    bar_cols = [colors[a] for a in arms]

    # --- Panel A: Posterior 2-40 Hz Mean PSD (log10) & Periodic Alpha Separation ---
    ax = axes[0, 0]
    freqs = feats_by_arm["Oracle_EC"]["freqs_2_40"]
    ax.axvspan(8.0, 13.0, color="#E8F4F8", alpha=0.8, zorder=0, label="Alpha (8-13 Hz)")
    for aname, ls, lw in (
        ("Oracle_EC", "-", 2.2),
        ("Direct_EO", "--", 1.8),
        ("Baseline_A", ":", 1.5),
        ("1D_CycleGAN_Patched", "-.", 1.4),
        ("WaveEdit_Final_Arm1_ZeroShot", "-", 1.8),
        ("WaveEdit_Final_Arm1_SiteB2", "-", 1.8),
    ):
        mu = np.mean(feats_by_arm[aname]["psd_post_log10"], axis=0)
        ax.plot(freqs, mu, color=colors[aname], linestyle=ls, linewidth=lw, label=ARM_SHORT[aname])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Posterior log10 PSD (uV^2/Hz)")
    ax.set_title("A. Posterior Visual PSD & 1/f vs Periodic Alpha", fontweight="bold", loc="left")
    ax.set_xlim(2, 40)
    ax.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.8, columnspacing=0.8)

    # --- Panel B: Occipital-to-Frontal Alpha Gradient MAE (dB) ---
    ax = axes[0, 1]
    g2 = summary_json["group2_occipital_frontal_alpha_gradient"]["arms"]
    vals = [g2[a]["mae_vs_ec"] for a in arms]
    lo = [g2[a]["mae_vs_ec"] - g2[a]["mae_ci95"][0] for a in arms]
    hi = [g2[a]["mae_ci95"][1] - g2[a]["mae_vs_ec"] for a in arms]
    ax.bar(x_pos, vals, color=bar_cols, width=0.62, edgecolor="#222222", linewidth=0.5)
    ax.errorbar(x_pos, vals, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
    for xi, v in enumerate(vals):
        ax.text(xi, v + hi[xi] + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_lbls, rotation=24, ha="right")
    ax.set_ylabel("MAE vs Oracle EC (dB)")
    ax.set_title("B. Occipital-to-Frontal Alpha Gradient Error", fontweight="bold", loc="left")
    ax.set_ylim(0, max(vals) * 1.25)

    # --- Panel C: Occipital Alpha Spindle Burst Duty Cycle MAE (%) ---
    ax = axes[0, 2]
    g3 = summary_json["group3_occipital_alpha_burst_dynamics"]["burst_duty_cycle_pct"]["arms"]
    vals = [g3[a]["mae_vs_ec"] for a in arms]
    lo = [g3[a]["mae_vs_ec"] - g3[a]["mae_ci95"][0] for a in arms]
    hi = [g3[a]["mae_ci95"][1] - g3[a]["mae_vs_ec"] for a in arms]
    ax.bar(x_pos, vals, color=bar_cols, width=0.62, edgecolor="#222222", linewidth=0.5)
    ax.errorbar(x_pos, vals, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
    for xi, v in enumerate(vals):
        ax.text(xi, v + hi[xi] + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_lbls, rotation=24, ha="right")
    ax.set_ylabel("Burst Duty-Cycle MAE (% pts)")
    ax.set_title("C. Occipital Alpha Spindle Burst Dynamics", fontweight="bold", loc="left")
    ax.set_ylim(0, max(vals) * 1.25)

    # --- Panel D: Visual-Parietal-Frontal Coupling (Alpha wPLI & orth-AEC Edge MAE) ---
    ax = axes[1, 0]
    g4 = summary_json["group4_visual_parietal_frontal_coupling"]["arms"]
    w = 0.36
    v_wpli = [g4[a]["alpha_wpli_vpf"]["edge_mae"] for a in arms]
    v_oaec = [g4[a]["alpha_orth_aec_vpf"]["edge_mae"] for a in arms]
    ax.bar(x_pos - w / 2, v_wpli, width=w, color="#4C72B0", edgecolor="#222222", linewidth=0.4, label="Alpha wPLI (8 VPF edges)")
    ax.bar(x_pos + w / 2, v_oaec, width=w, color="#55A868", edgecolor="#222222", linewidth=0.4, label="Alpha orth-AEC (8 VPF edges)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_lbls, rotation=24, ha="right")
    ax.set_ylabel("Edge MAE vs Oracle EC")
    ax.set_title("D. Visual-Parietal-Frontal Network Coupling", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, max(max(v_wpli), max(v_oaec)) * 1.28)

    # --- Panel E: 2D Spatial Selectivity Pareto (Frontal Ocular Kurtosis Err vs Occipital Periodic Alpha Err) ---
    ax = axes[1, 1]
    g5 = summary_json["group5_spatial_selectivity"]["arms"]
    for a in arms:
        xe = g5[a]["frontal_lowfreq_kurt_mae"]["mae_vs_ec"]
        xci = g5[a]["frontal_lowfreq_kurt_mae"]["mae_ci95"]
        ye = g5[a]["occipital_periodic_alpha_mae_db"]["mae_vs_ec"]
        yci = g5[a]["occipital_periodic_alpha_mae_db"]["mae_ci95"]
        ax.errorbar(
            xe, ye,
            xerr=[[xe - xci[0]], [xci[1] - xe]],
            yerr=[[ye - yci[0]], [yci[1] - ye]],
            fmt="o", markersize=7.5, color=colors[a], ecolor=colors[a], elinewidth=1.2, capsize=2.5,
            label=ARM_SHORT[a],
        )
    ax.scatter([0.0], [0.0], marker="*", s=130, color="#111111", zorder=5, label="Oracle EC (0, 0)")
    ax.set_xlabel("Frontal (Fp1/Fp2) Ocular Kurtosis MAE (lower = cleaner)")
    ax.set_ylabel("Occipital (O1/O2) Periodic Alpha MAE (dB)")
    ax.set_title("E. Spatial Selectivity Pareto Frontier", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)
    ax.grid(True, linestyle=":", alpha=0.4)

    # --- Panel F: Normalized Error Reduction Heatmap (% vs Direct_EO) ---
    ax = axes[1, 2]
    row_labels = [
        "Periodic Alpha (dB)",
        "Aperiodic 1/f Exp",
        "Occ-Front Grad (dB)",
        "Burst Duty Cycle",
        "VPF Alpha orth-AEC",
        "Frontal Ocular Kurt",
    ]
    g1_pk = summary_json["group1_periodic_vs_aperiodic"]["periodic_alpha_peak_post_db"]["arms"]
    g1_ex = summary_json["group1_periodic_vs_aperiodic"]["aperiodic_exponent"]["arms"]

    def _pct_red(arm_val: float, eo_val: float) -> float:
        return 100.0 * (eo_val - arm_val) / max(eo_val, 1e-8)

    edit_arms = arms[1:]  # exclude Direct_EO (0% ref)
    mat = np.zeros((len(row_labels), len(edit_arms)), dtype=np.float64)
    for j, a in enumerate(edit_arms):
        mat[0, j] = _pct_red(g1_pk[a]["mae_vs_ec"], g1_pk["Direct_EO"]["mae_vs_ec"])
        mat[1, j] = _pct_red(g1_ex[a]["mae_vs_ec"], g1_ex["Direct_EO"]["mae_vs_ec"])
        mat[2, j] = _pct_red(g2[a]["mae_vs_ec"], g2["Direct_EO"]["mae_vs_ec"])
        mat[3, j] = _pct_red(g3[a]["mae_vs_ec"], g3["Direct_EO"]["mae_vs_ec"])
        mat[4, j] = _pct_red(g4[a]["alpha_orth_aec_vpf"]["edge_mae"], g4["Direct_EO"]["alpha_orth_aec_vpf"]["edge_mae"])
        mat[5, j] = _pct_red(g5[a]["frontal_lowfreq_kurt_mae"]["mae_vs_ec"], g5["Direct_EO"]["frontal_lowfreq_kurt_mae"]["mae_vs_ec"])

    im = ax.imshow(mat, cmap="RdYlGn", vmin=-25.0, vmax=65.0, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_c = "#111111" if -10 <= v <= 48 else "#FFFFFF"
            ax.text(c, r, f"{v:+.0f}%", ha="center", va="center", fontsize=7.0, color=txt_c, fontweight="bold")
    ax.set_xticks(np.arange(len(edit_arms)))
    ax.set_xticklabels([ARM_SHORT[a] for a in edit_arms], rotation=24, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title("F. Error Reduction vs Direct EO (%)", fontweight="bold", loc="left")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7.0)

    fig.suptitle(
        f"Visual Cortex Neurophysiology Direct Audit (Zero-Exposure EXT5 N={summary_json['n_valid_matched']}, Matched Windows)",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    out_hashes: Dict[str, str] = {}
    for ext in ("png", "pdf", "svg"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        out_hashes[ext] = sha256_prefix(p)
    plt.close(fig)
    return out_hashes


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    n_boot = 200 if args.smoke else 2000
    ep_lite = 4 if args.smoke else 20
    ep_8ep = 2 if args.smoke else 6
    ep_gan = 2 if args.smoke else 12

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev = d4["cohort_code"].astype(str)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)

    c_ext = e5["cohort_code"].astype(str)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        kd = s7.subset_for_smoke(c_dev, 20)
        ke = s7.subset_for_smoke(c_ext, 10)
        c_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    N_dev, N_ext = len(c_dev), len(c_ext)
    print(f"Step 23 (Visual Cortex Neurophysiology Direct Audit) running (DEV4={N_dev}, EXT5={N_ext}, smoke={args.smoke})", flush=True)

    # 1. Precompute DEV4 & EXT5 STFT and source-only burst threshold
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)

    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)
    W_eo_ext = s7.extract_welch_and_morphology(X_eo_ext, leo_ext)

    burst_thr_src = compute_dev4_burst_threshold(X_ec_dev, X_eo_dev, lec_dev, leo_dev)
    print(f"  DEV4-only alpha burst threshold (env/rms_bb median) = {burst_thr_src:.4f}", flush=True)

    # 2. Train zero-leakage editors STRICTLY on DEV4
    t_tr = time.time()
    m_lite, m_arm1 = train_dev4_lite_and_arm1(
        X_eo_dev, X_ec_dev, leo_dev, lec_dev, M_eo_dev, M_eo_inv_dev, dM_dev, c_dev,
        device, epochs_8ep=ep_8ep, epochs_lite=ep_lite,
    )
    G_eo2ec, _, gan_scale = s20b.train_cyclegan_patched(X_eo_dev, leo_dev, X_ec_dev, lec_dev, device, epochs=ep_gan)
    print(f"  Trained DEV4 editors (B2_Lite, WaveEdit_Final_Arm1, 1D_CycleGAN_Patched) in {time.time() - t_tr:.1f}s.", flush=True)

    # 3. Synthesize all 6 editing arms on EXT5 (strictly zero target EC leakage)
    X_inv_all = M_eo_inv_dev.reshape(N_dev, 720).astype(np.float64)
    X_inv_ext = M_eo_inv_ext.reshape(N_ext, 720).astype(np.float64)
    m_eq_all = s7.fit_ridge_loco_cv(X_inv_all, dM_dev.reshape(N_dev, 720), c_dev, equal_cohort=True)

    dM_ext_zs = s7.predict_ridge(m_eq_all, X_inv_ext).reshape(N_ext, 16, 45)
    X_baseA = s9.synthesize_baseline_A(X_eo_ext, leo_ext, dM_ext_zs)
    X_gan = s20b.apply_cyclegan_patched(G_eo2ec, gan_scale, X_eo_ext, leo_ext, device)

    X_ap2_zs = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_zs, kappa=1.5)
    X_ap2_b2 = np.zeros_like(X_eo_ext)
    for ec in sorted(set(c_ext.tolist())):
        em = c_ext == ec
        X_inv_g, ke, _ = s9.compute_robust_ood_gate(
            X_inv_all, c_dev, W_eo_dev["patch64_cv"], X_inv_ext[em], W_eo_ext["patch64_cv"][em], base_kappa=1.5
        )
        dM_b2 = s7.predict_ridge(m_eq_all, X_inv_g).reshape(int(np.sum(em)), 16, 45)
        X_ap2_b2[em] = s7.synthesize_Aprime_2(X_eo_ext[em], leo_ext[em], M_eo_ext[em], dM_b2, kappa=ke)

    X_lite_b2 = s7.apply_deepfilternet(m_lite, X_ap2_b2, leo_ext, device)
    X_arm1_zs = s7.apply_deepfilternet(m_arm1, X_ap2_zs, leo_ext, device)
    X_arm1_b2 = s7.apply_deepfilternet(m_arm1, X_ap2_b2, leo_ext, device)

    # 4. Compute all 5 visual cortex neurophysiology feature groups on matched valid windows L_match >= 2
    L_match = np.minimum(lec_ext, leo_ext)
    valid_m = L_match >= 2
    n_valid = int(np.sum(valid_m))
    Lm = L_match[valid_m]

    wave_arms = {
        "Oracle_EC": X_ec_ext[valid_m],
        "Direct_EO": X_eo_ext[valid_m],
        "Baseline_A": X_baseA[valid_m],
        "1D_CycleGAN_Patched": X_gan[valid_m],
        "B2_Step9_Lite": X_lite_b2[valid_m],
        "WaveEdit_Final_Arm1_ZeroShot": X_arm1_zs[valid_m],
        "WaveEdit_Final_Arm1_SiteB2": X_arm1_b2[valid_m],
    }

    print(f"  Extracting 5 visual cortex neurophysiology groups on EXT5 (N_valid={n_valid}/{N_ext}, matched lec_ext)...", flush=True)
    feats: Dict[str, Dict[str, Any]] = {}
    for aname, X_arr in wave_arms.items():
        feats[aname] = extract_visual_neurophys_features(X_arr, Lm, burst_thr_src)

    # 5. Aggregate metrics & 2,000-draw paired bootstrap 95% CIs vs Direct_EO, Baseline_A, 1D_CycleGAN_Patched
    def _summarize_scalar_metric(key: str) -> Dict[str, Any]:
        true = feats["Oracle_EC"][key]
        out_arms = {
            "Oracle_EC": {"mean": round(float(np.mean(true)), 4), "sd": round(float(np.std(true)), 4), "mae_vs_ec": 0.0},
        }
        errs = {}
        for a in ARM_ORDER:
            pred = feats[a][key]
            errs[a] = np.abs(pred - true)
            out_arms[a] = eval_scalar_vs_oracle(pred, true, n_boot)
        cis = {}
        for a in ("B2_Step9_Lite", "WaveEdit_Final_Arm1_ZeroShot", "WaveEdit_Final_Arm1_SiteB2"):
            cis[f"{a}_vs_Direct_EO"] = paired_boot_err(errs[a], errs["Direct_EO"], n_boot)
            cis[f"{a}_vs_Baseline_A"] = paired_boot_err(errs[a], errs["Baseline_A"], n_boot)
            cis[f"{a}_vs_CycleGAN"] = paired_boot_err(errs[a], errs["1D_CycleGAN_Patched"], n_boot)
        return {"arms": out_arms, "paired_bootstrap_ci95": cis}

    # Group 1
    g1_exp = _summarize_scalar_metric("aperiodic_exponent")
    g1_off = _summarize_scalar_metric("aperiodic_offset")
    g1_pk = _summarize_scalar_metric("periodic_alpha_peak_post_db")

    # Group 2 (+ mean recovery %)
    g2_grad = _summarize_scalar_metric("occ_front_alpha_grad_db")
    mu_ec_g2 = g2_grad["arms"]["Oracle_EC"]["mean"]
    mu_eo_g2 = g2_grad["arms"]["Direct_EO"]["mean"]
    for a in ARM_ORDER:
        mu_a = g2_grad["arms"][a]["mean"]
        g2_grad["arms"][a]["mean_shift_recovery_pct"] = round(
            100.0 * (mu_a - mu_eo_g2) / max(abs(mu_ec_g2 - mu_eo_g2), 1e-6), 2
        )

    # Group 3
    g3_duty = _summarize_scalar_metric("burst_duty_cycle_pct")
    g3_rate = _summarize_scalar_metric("burst_rate_per_min")
    g3_dur = _summarize_scalar_metric("burst_mean_dur_ms")

    # Group 4: Visual-Parietal-Frontal Network Coupling (8 edges)
    g4_arms: Dict[str, Any] = {}
    g4_err_maps = {k: {} for k in ("alpha_wpli_vpf", "alpha_orth_aec_vpf", "beta_wpli_vpf", "beta_orth_aec_vpf")}
    for a in ARM_ORDER:
        g4_arms[a] = {}
        for band, mkey, out_k in (
            ("alpha", "wpli_vpf", "alpha_wpli_vpf"),
            ("alpha", "orth_aec_vpf", "alpha_orth_aec_vpf"),
            ("beta", "wpli_vpf", "beta_wpli_vpf"),
            ("beta", "orth_aec_vpf", "beta_orth_aec_vpf"),
        ):
            P = feats[a]["vpf_conn"][band][mkey]
            T = feats["Oracle_EC"]["vpf_conn"][band][mkey]
            sub_mae = np.mean(np.abs(P - T), axis=1)
            g4_err_maps[out_k][a] = sub_mae
            grp_r = float(stats.pearsonr(P.mean(axis=0), T.mean(axis=0))[0]) if np.std(P.mean(axis=0)) > 1e-9 else 0.0
            g4_arms[a][out_k] = {
                "edge_mae": round(float(np.mean(sub_mae)), 4),
                "group_edge_r": round(grp_r, 4),
                "mean_coupling": round(float(np.mean(P)), 4),
            }
    g4_cis: Dict[str, Any] = {}
    for out_k in ("alpha_wpli_vpf", "alpha_orth_aec_vpf", "beta_wpli_vpf", "beta_orth_aec_vpf"):
        g4_cis[out_k] = {
            f"{a}_vs_Direct_EO": paired_boot_err(g4_err_maps[out_k][a], g4_err_maps[out_k]["Direct_EO"], n_boot)
            for a in ("B2_Step9_Lite", "WaveEdit_Final_Arm1_ZeroShot", "WaveEdit_Final_Arm1_SiteB2")
        }

    # Group 5: Spatial Selectivity
    g5_fp = _summarize_scalar_metric("fp_lowfreq_kurtosis")
    g5_occ = _summarize_scalar_metric("periodic_alpha_peak_occ_db")
    g5_arms = {
        a: {
            "frontal_lowfreq_kurt_mae": g5_fp["arms"][a],
            "occipital_periodic_alpha_mae_db": g5_occ["arms"][a],
        }
        for a in ("Oracle_EC", *ARM_ORDER)
    }

    # Print concise audit table
    print("\n=== STEP 23 SUMMARY (EXT5 N=%d, Matched Windows) ===" % n_valid, flush=True)
    for a in ARM_ORDER:
        print(
            f"  {a:30s} | PerAlpMAE={g1_pk['arms'][a]['mae_vs_ec']:.2f}dB | 1/fExpMAE={g1_exp['arms'][a]['mae_vs_ec']:.3f} | "
            f"GradMAE={g2_grad['arms'][a]['mae_vs_ec']:.2f}dB ({g2_grad['arms'][a]['mean_shift_recovery_pct']:+.0f}%) | "
            f"BurstDutyMAE={g3_duty['arms'][a]['mae_vs_ec']:.1f}% | "
            f"VPF_a_wPLI={g4_arms[a]['alpha_wpli_vpf']['edge_mae']:.4f} oAEC={g4_arms[a]['alpha_orth_aec_vpf']['edge_mae']:.4f} | "
            f"FpKurtMAE={g5_fp['arms'][a]['mae_vs_ec']:.2f}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 2)
    payload: Dict[str, Any] = {
        "protocol": "route1_step23_visual_cortex_neurophysiology_audit_20261203",
        "smoke_mode": bool(args.smoke),
        "elapsed_sec": elapsed,
        "n_dev4": int(N_dev),
        "n_ext5": int(N_ext),
        "n_valid_matched": int(n_valid),
        "n_boot": int(n_boot),
        "dev4_only_burst_threshold": round(burst_thr_src, 5),
        "compliance": {
            "fm_blind_age_blind_target_ec_blind": True,
            "oracle_ec_used_matched_lec_ext": True,
            "pure_cpu_12_threads": True,
            "cuda_visible_devices_touched": False,
            "data0_written": False,
            "sealed_pools_touched": False,
            "pii_saved": False,
        },
        "group1_periodic_vs_aperiodic": {
            "periodic_alpha_peak_post_db": g1_pk,
            "aperiodic_exponent": g1_exp,
            "aperiodic_offset": g1_off,
        },
        "group2_occipital_frontal_alpha_gradient": g2_grad,
        "group3_occipital_alpha_burst_dynamics": {
            "burst_duty_cycle_pct": g3_duty,
            "burst_rate_per_min": g3_rate,
            "burst_mean_dur_ms": g3_dur,
        },
        "group4_visual_parietal_frontal_coupling": {
            "edges": ["O1-P3", "O1-P4", "O2-P3", "O2-P4", "O1-F3", "O1-F4", "O2-F3", "O2-F4"],
            "oracle_ec_mean_coupling": {
                "alpha_wpli_vpf": round(float(np.mean(feats["Oracle_EC"]["vpf_conn"]["alpha"]["wpli_vpf"])), 4),
                "alpha_orth_aec_vpf": round(float(np.mean(feats["Oracle_EC"]["vpf_conn"]["alpha"]["orth_aec_vpf"])), 4),
                "beta_wpli_vpf": round(float(np.mean(feats["Oracle_EC"]["vpf_conn"]["beta"]["wpli_vpf"])), 4),
                "beta_orth_aec_vpf": round(float(np.mean(feats["Oracle_EC"]["vpf_conn"]["beta"]["orth_aec_vpf"])), 4),
            },
            "arms": g4_arms,
            "paired_bootstrap_ci95": g4_cis,
        },
        "group5_spatial_selectivity": {
            "arms": g5_arms,
            "paired_bootstrap_ci95": {
                "frontal_lowfreq_kurt_mae": g5_fp["paired_bootstrap_ci95"],
                "occipital_periodic_alpha_mae_db": g5_occ["paired_bootstrap_ci95"],
            },
        },
    }

    if not args.smoke:
        RES_DIR.mkdir(parents=True, exist_ok=True)
        fig_hashes = render_fig6(feats, payload, FIG_STEM)
        payload["figure_sha256_16"] = fig_hashes
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(
            f"\n=== STEP 23 COMPLETE in {elapsed:.2f}s -> {OUT_JSON} (SHA256[:16]={sha256_prefix(OUT_JSON)}) | "
            f"FIG6={fig_hashes} ===",
            flush=True,
        )
    else:
        print(f"\n=== STEP 23 SMOKE TEST PASSED in {elapsed:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
