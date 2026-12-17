#!/usr/bin/env python3
"""
Step 42: First-Principles Methodological Upgrade of WaveEdit-EEG & Soft-DtE (`WaveEdit-EEG v4`),
Fitted STRICTLY on DEV4 / 3SRC_LOCO with Zero External Leakage.

Addresses the three physical bottlenecks exposed in Steps 32-40:
  - Bottleneck A -> M1 (Anatomically & Spectrally Selective Pre-CAR Ocular Soft Compression):
      Replaces uniform MAD-tanh (kappa=1.5 across all 16 leads & all freqs) with selective
      compression: strong (kappa_ant=1.5) on anterior ocular leads (Fp1, Fp2, F7, F8) and
      moderate (kappa_mid=2.5) on mid-frontal (F3, F4) in <=12.5 Hz, while using pop-only
      safety threshold (kappa_post=4.5) on posterior/central/temporal leads and >12.5 Hz bins.
  - Bottleneck B -> M2a (Label-Free & Age-Free Spectral-Reserve MMSE Shrinkage Calibration)
      and M2b (Demographic Age-Covariate-Conditioned `WaveEdit-EEG (Age-Aware)` strictly for
      clinical disease tasks where chronological age is a known clinical header, NEVER Brain-Age).
  - Bottleneck C -> M3 (Margin-Calibrated / Dead-Zone Power `Soft-DtE` Routing):
      Suppresses small false-positive p_EO weights on confident target-state windows via
      LOCO-selected `(p_low, gamma)` margin calibration.

All module selections and hyperparameters are locked STRICTLY via 4-fold DEV4 LOCO CV before
evaluating frozen `waveedit_v4_dev4_locked.pt` and `waveedit_v4_3src_loco_locked.pt` once
on External 5-cohort Brain-Age (n=260), Zero-Exposure ASEEG SCZ (n=97), and TDBRAIN ADHD/MDD.

NEVER overwrites `waveedit_v3_*_locked.pt`, `/data0`, or `spec/decisions.md`.
Submit via `gpu-queue -- ${WAVEEDIT_ARCHIVE_ROOT}/envs/eeg_vlm_biomarker_py311/bin/python ...`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import linalg, signal
from sklearn.linear_model import LogisticRegression, Ridge
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V3_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
OUT_JSON = RES_DIR / "step42_method_upgrade_ocular_and_adaptive_prior.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step12_bidirectional_ec_to_eo as s12
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step20b_patch_step14_and_step19 as s20b
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24d2_waveedit_v3_pareto_audit as d2
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step32_cross_disease_eo_ec_reactivity_atlas as s32

SEED = 20261212
FS = 200.0
CH16 = s32.CH16
ANT_OCULAR_IDX = [CH16.index("Fp1"), CH16.index("Fp2"), CH16.index("F7"), CH16.index("F8")]  # [0,1,10,11]
MID_FRONT_IDX = [CH16.index("F3"), CH16.index("F4")]  # [2,3]

V4_CONFIG: Dict[str, Any] = {
    **s24e.V3_CONFIG,
    "kappa_ant_ocular": 1.5,
    "kappa_mid_front": 2.5,
    "kappa_post_safe": 4.5,
    "ocular_cutoff_hz": 12.5,
}


# ---------------------------------------------------------------------------
# M1: Anatomically & Spectrally Selective Pre-CAR Ocular Soft Compression
# ---------------------------------------------------------------------------

def _build_selective_kappa_matrix(
    kappa_ant: float = 1.5, kappa_mid: float = 2.5, kappa_post: float = 4.5, cutoff_hz: float = 12.5
) -> np.ndarray:
    """Return (1, 1, 16, 33, 1) kappa matrix for n_fft=64 STFT at fs=200 Hz."""
    freqs_64 = np.fft.rfftfreq(64, d=1.0 / FS)  # 33 bins: 0, 3.125, ..., 100.0 Hz
    low_m = freqs_64 <= cutoff_hz
    kmat = np.full((16, len(freqs_64)), float(kappa_post), dtype=np.float64)
    for c in ANT_OCULAR_IDX:
        kmat[c, low_m] = float(kappa_ant)
    for c in MID_FRONT_IDX:
        kmat[c, low_m] = float(kappa_mid)
    return kmat[None, None, :, :, None]


def apply_selective_ocular_compression(
    X_src: np.ndarray,
    lengths: np.ndarray,
    kappa_ant: float = 1.5,
    kappa_mid: float = 2.5,
    kappa_post: float = 4.5,
    cutoff_hz: float = 12.5,
) -> np.ndarray:
    """M1: Anatomically & spectrally selective MAD-tanh compression before CAR."""
    kmat = _build_selective_kappa_matrix(kappa_ant, kappa_mid, kappa_post, cutoff_hz)
    N, _, C, T = X_src.shape
    X_clean = np.zeros_like(X_src, dtype=np.float32)
    for i in range(N):
        L = int(lengths[i])
        if L <= 0:
            continue
        ep = X_src[i, :L].astype(np.float64)
        _, _, Z64 = signal.stft(ep, fs=FS, window="hann", nperseg=64, noverlap=48, axis=-1)
        mag = np.abs(Z64)
        phase = Z64 / np.maximum(mag, 1e-12)
        med = np.median(mag, axis=(0, 3), keepdims=True)
        mad = np.maximum(1.4826 * np.median(np.abs(mag - med), axis=(0, 3), keepdims=True), 1e-6)
        tau = kmat[0] * mad
        mag_comp = med + tau * np.tanh((mag - med) / tau)
        _, x_c = signal.istft(mag_comp * phase, fs=FS, window="hann", nperseg=64, noverlap=48, time_axis=-1, freq_axis=-2)
        x_c = x_c[:, :, :T]
        x_c = x_c - np.mean(x_c, axis=1, keepdims=True)
        X_clean[i, :L] = x_c.astype(np.float32)
    return X_clean


def synthesize_Aprime_2_m1(
    X_eo: np.ndarray,
    lengths: np.ndarray,
    M_eo: np.ndarray,
    dM_eq_hat: np.ndarray,
    cfg: Dict[str, Any] = V4_CONFIG,
) -> np.ndarray:
    X_clean = apply_selective_ocular_compression(
        X_eo,
        lengths,
        kappa_ant=cfg["kappa_ant_ocular"],
        kappa_mid=cfg["kappa_mid_front"],
        kappa_post=cfg["kappa_post_safe"],
        cutoff_hz=cfg["ocular_cutoff_hz"],
    )
    M_clean = s7.compute_mean_log_stft_45(X_clean, lengths)
    dM_reanchor = (M_eo.astype(np.float64) + dM_eq_hat) - M_clean.astype(np.float64)
    return s7.synthesize_zerofir(X_clean, lengths, dM_reanchor, numtaps=129)


# ---------------------------------------------------------------------------
# M2a: Label-Free & Age-Free Spectral-Reserve MMSE Shrinkage Calibration
# ---------------------------------------------------------------------------

def extract_eo_reserve_features(X_eo: np.ndarray, lengths: np.ndarray, M_eo: np.ndarray) -> np.ndarray:
    """
    Extract 12-dim strictly label-free & age-free EO spectral-reserve features per subject:
      - Posterior/occipital periodic alpha peak (dB), IAPF, posterior 1/f exponent & offset
      - Occipital-frontal alpha gradient (dB), alpha/theta ratio, alpha/beta ratio
      - Mean EO log-STFT across 5 bands (delta, theta, alpha, beta, gamma)
    """
    N = X_eo.shape[0]
    feats = np.zeros((N, 12), dtype=np.float64)
    for i in range(N):
        L = max(1, int(lengths[i]))
        ep = X_eo[i, :L].astype(np.float64)
        ep = ep - ep.mean(axis=1, keepdims=True)
        _, psd_ep = signal.welch(ep, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
        psd = psd_ep.mean(axis=0)
        occ = psd[s32.IDX_O].mean(axis=0)
        post = psd[s32.IDX_POST].mean(axis=0)
        post_exp, post_off, _, _ = s32._fit_aperiodic(post)
        _, _, pk_occ_db, iapf_hz = s32._fit_aperiodic(occ)
        grad_db = 10.0 * float(
            np.mean(np.log10(np.maximum(psd[s32.IDX_O][:, s32.M_ALP].mean(axis=-1), 1e-12)))
            - np.mean(np.log10(np.maximum(psd[s32.IDX_FRONT][:, s32.M_ALP].mean(axis=-1), 1e-12)))
        )
        m_i = M_eo[i].astype(np.float64)
        m_post = np.mean(m_i[s32.IDX_POST], axis=0)  # 45 bins: 1..45 Hz
        b_del = float(np.mean(m_post[0:3]))
        b_the = float(np.mean(m_post[3:7]))
        b_alp = float(np.mean(m_post[7:13]))
        b_bet = float(np.mean(m_post[13:30]))
        b_gam = float(np.mean(m_post[30:45]))
        feats[i] = [
            pk_occ_db, iapf_hz, post_exp, post_off, grad_db,
            b_alp - b_the, b_alp - b_bet,
            b_del, b_the, b_alp, b_bet, b_gam,
        ]
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def fit_spectral_reserve_shrinkage(
    X_eo_va: np.ndarray,
    leo_va: np.ndarray,
    M_eo_va: np.ndarray,
    dM_true_va: np.ndarray,
    dM_pred_va: np.ndarray,
    alpha_min: float = 0.25,
    alpha_max: float = 1.05,
) -> Dict[str, Any]:
    """
    Strictly label-free & age-free MMSE shrinkage model fitted on DEV4 `va_sub` ONLY:
      - Target per subject: `g_star_i = clip(<dM_pred_i, dM_true_i> / (||dM_pred_i||^2 + 1e-6), alpha_min, alpha_max)`
      - Predicts `g_hat_i` from 12D EO spectral-reserve features via Ridge(alpha=50.0).
      - Also fits equal-cohort-weighted variance calibration `(mu_cal_eq, sc_cal_eq)` and damps
        variance expansion proportionally: `sc_i = 1.0 + g_hat_i * (sc_cal_eq - 1.0)`.
    """
    # Compute MMSE optimal scalar gain on 6-15 Hz + full band
    num = np.sum(dM_pred_va * dM_true_va, axis=(1, 2))
    den = np.sum(dM_pred_va ** 2, axis=(1, 2)) + 1e-6
    g_star = np.clip(num / den, alpha_min, alpha_max)

    R_va = extract_eo_reserve_features(X_eo_va, leo_va, M_eo_va)
    mu_r = np.mean(R_va, axis=0)
    sd_r = np.maximum(np.std(R_va, axis=0), 1e-6)
    reg = Ridge(alpha=50.0, random_state=SEED)
    reg.fit((R_va - mu_r) / sd_r, g_star)

    mu_cal, sc_cal = s21.fit_alpha_var_calib(dM_true_va, dM_pred_va)
    return {
        "mu_r": mu_r,
        "sd_r": sd_r,
        "coef": reg.coef_.astype(np.float64),
        "intercept": float(reg.intercept_),
        "alpha_min": float(alpha_min),
        "alpha_max": float(alpha_max),
        "mu_cal": mu_cal,
        "sc_cal": sc_cal,
    }


def apply_spectral_reserve_calib(
    dM_pred: np.ndarray,
    X_eo: np.ndarray,
    leo: np.ndarray,
    M_eo: np.ndarray,
    res_cal: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    R = extract_eo_reserve_features(X_eo, leo, M_eo)
    Rz = (R - res_cal["mu_r"]) / res_cal["sd_r"]
    g_hat = np.clip(Rz @ res_cal["coef"] + res_cal["intercept"], res_cal["alpha_min"], res_cal["alpha_max"])
    # Blend variance expansion & shrinkage toward 0 when reserve is low
    sc_base = res_cal["sc_cal"][None, :, :]  # (1, 16, 45)
    mu_base = res_cal["mu_cal"][None, :, :]
    sc_eff = 1.0 + g_hat[:, None, None] * (sc_base - 1.0)
    dM_out = mu_base + sc_eff * (dM_pred - mu_base)
    return dM_out, g_hat


# ---------------------------------------------------------------------------
# M2b: Demographic Age-Covariate-Conditioned Adaptation (Clinical Header Only)
# ---------------------------------------------------------------------------

def fit_age_aware_residual_adapter(
    dM_true_va: np.ndarray, dM_m_cal_va: np.ndarray, age_va: np.ndarray
) -> Dict[str, Any]:
    """
    Fits linear residual adjustment `(dM_true - dM_m_cal) ~ 1 + z(age)` on DEV4 `va_sub` ONLY.
    STRICTLY for clinical disease classification where chronological age is a known clinical header;
    NEVER used on Brain-Age prediction!
    """
    valid = np.isfinite(age_va)
    av = age_va[valid].astype(np.float64)
    age_mu = float(np.mean(av))
    age_sd = max(float(np.std(av)), 1e-6)
    az = (av - age_mu) / age_sd
    resid = (dM_true_va[valid] - dM_m_cal_va[valid]).reshape(int(valid.sum()), -1)
    X_des = np.column_stack([np.ones_like(az), az])
    B, _, _, _ = np.linalg.lstsq(X_des, resid, rcond=None)  # (2, 720)
    return {
        "age_mu": age_mu,
        "age_sd": age_sd,
        "b_intercept": B[0].reshape(16, 45),
        "b_age_slope": B[1].reshape(16, 45),
    }


def apply_age_aware_residual(
    dM_m_cal: np.ndarray, ages: np.ndarray, age_adapter: Dict[str, Any]
) -> np.ndarray:
    out = dM_m_cal.copy()
    valid = np.isfinite(ages)
    if np.any(valid):
        az = np.clip((ages[valid].astype(np.float64) - age_adapter["age_mu"]) / age_adapter["age_sd"], -3.0, 3.0)
        delta = age_adapter["b_intercept"][None, :, :] + az[:, None, None] * age_adapter["b_age_slope"][None, :, :]
        out[valid] = out[valid] + delta
    return out


# ---------------------------------------------------------------------------
# M3: Margin-Calibrated / Shrinkage Soft-DtE
# ---------------------------------------------------------------------------

def soft_dte_margin_weight(p_eo: np.ndarray, p_low: float, gamma: float) -> np.ndarray:
    """Dead-zone power weighting: suppresses confident-EC noise below `p_low`."""
    p = np.asarray(p_eo, dtype=np.float64)
    if p_low >= 0.99:
        return (p >= 0.50).astype(np.float64)
    u = np.clip((p - p_low) / max(1.0 - p_low, 1e-6), 0.0, 1.0)
    return np.power(u, gamma)


# ---------------------------------------------------------------------------
# Stage A: DEV4 4-Fold LOCO CV Selection (Zero External Data!)
# ---------------------------------------------------------------------------

def run_dev4_loco_cv_selection(
    X_eo_dev: np.ndarray,
    X_ec_dev: np.ndarray,
    leo_dev: np.ndarray,
    lec_dev: np.ndarray,
    c_dev: np.ndarray,
    age_dev: np.ndarray,
    pid_dev: np.ndarray,
    device: torch.device,
    smoke: bool,
) -> Dict[str, Any]:
    """
    Strictly inside DEV4 (4 cohorts: dortmund, lemon, ds007987, tdbrain):
      1. Compares M1 vs v3 uniform despike on held-out DEV4 cohort spectral & Brain-Age metrics.
      2. Compares M2a (spectral-reserve MMSE shrinkage) vs v3 uniform VarCalib on held-out DEV4 cohort.
      3. Selects M3 Soft-DtE `(p_low, gamma)` via 4-fold DEV4 LOCO CV minimizing EC-harm + EO-MAE.
    """
    print("\n[Stage A] Running 4-Fold DEV4 LOCO CV for Module Selection (zero external exposure)...", flush=True)
    ok = s24c.rail_qc_subject_mask(X_eo_dev, leo_dev, X_ec_dev, lec_dev, max_std=100.0, min_std=0.5)
    X_eo, X_ec, leo, lec, c, age, pid = X_eo_dev[ok], X_ec_dev[ok], leo_dev[ok], lec_dev[ok], c_dev[ok], age_dev[ok], pid_dev[ok]

    M_ec = s7.compute_mean_log_stft_45(X_ec, lec)
    M_eo = s7.compute_mean_log_stft_45(X_eo, leo)
    M_eo_inv = (M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)).reshape(len(c), 720)
    dM = (M_ec - M_eo).astype(np.float64)

    # Pre-extract raw EC/EO Welch165 & detector features for fast LOCO evaluation
    W_ec_raw = s7.extract_welch_and_morphology(s24.apply_car(X_ec, lec), lec)["feat_165"]
    W_eo_raw = s7.extract_welch_and_morphology(s24.apply_car(X_eo, leo), leo)["feat_165"]

    # Also test M1 vs v3 despike on held-out cohorts
    X_eo_desp_v3 = s24.apply_car(s7.apply_short_window_compression(X_eo, leo, kappa=1.5), leo)
    X_eo_desp_m1 = apply_selective_ocular_compression(X_eo, leo, kappa_ant=1.5, kappa_mid=2.5, kappa_post=4.5, cutoff_hz=12.5)
    W_eo_v3 = s7.extract_welch_and_morphology(X_eo_desp_v3, leo)["feat_165"]
    W_eo_m1 = s7.extract_welch_and_morphology(X_eo_desp_m1, leo)["feat_165"]

    cohs = sorted(set(c.tolist()))
    # Track LOCO Brain-Age MAE on Welch_165d for M1+M2a vs v3 (fast, exact Ridge surrogate)
    mae_nat_ec, mae_raw_eo = [], []
    mae_v3_ap2, mae_m1_ap2, mae_m1_m2a_ap2 = [], [], []
    spec_mse_v3, spec_mse_m2a = [], []

    # Also collect LOCO window detector p_EO + per-subject EC/EO Welch-165 predictions for M3 grid search
    p_ec_all, p_eo_all = [], []
    ae_ec_raw_all, ae_ec_desp_all, ae_ec_edit_all = [], [], []
    ae_eo_raw_all, ae_eo_desp_all, ae_eo_edit_all = [], [], []

    # Candidate M3 grid
    m3_grid = [(0.0, 1.0), (0.15, 1.0), (0.20, 1.5), (0.25, 1.5), (0.25, 2.0), (0.30, 1.5), (0.35, 2.0)]
    m3_ec_harm_gt5 = {g: [] for g in m3_grid}
    m3_ec_mae_diff = {g: [] for g in m3_grid}
    m3_eo_mae = {g: [] for g in m3_grid}

    for vc in cohs:
        tr = c != vc
        va = c == vc
        if int(va.sum()) < 5 or int(tr.sum()) < 20:
            continue

        # Fit Ridge Brain-Age head on EC train cohorts (3 cohorts)
        m_age = s7.fit_ridge_loco_cv(W_ec_raw[tr], age[tr], c[tr], equal_cohort=True)
        y_va = age[va]
        p_nat = s7.predict_ridge(m_age, W_ec_raw[va])
        p_raw = s7.predict_ridge(m_age, W_eo_raw[va])
        mae_nat_ec.append(float(np.mean(np.abs(p_nat - y_va))))
        mae_raw_eo.append(float(np.mean(np.abs(p_raw - y_va))))

        # Split train into inner sub-train/val for VarCalib / M2a fitting (zero leakage!)
        rng = np.random.default_rng(SEED + len(vc))
        tr_idx = np.where(tr)[0]
        up = rng.permutation(np.unique(pid[tr_idx]))
        iv_p = set(up[: max(2, int(round(0.15 * len(up))))].tolist())
        itr = np.array([idx for idx in tr_idx if int(pid[idx]) not in iv_p], dtype=int)
        iva = np.array([idx for idx in tr_idx if int(pid[idx]) in iv_p], dtype=int)

        m_r = s7.fit_ridge_loco_cv(M_eo_inv[itr], dM[itr].reshape(len(itr), 720), c[itr], equal_cohort=True)
        dM_iva = s7.predict_ridge(m_r, M_eo_inv[iva]).reshape(len(iva), 16, 45)
        dM_va = s7.predict_ridge(m_r, M_eo_inv[va]).reshape(int(va.sum()), 16, 45)

        # v3 calibration
        mu_c3, sc_c3 = s21.fit_alpha_var_calib(dM[iva], dM_iva)
        dM_va_v3 = s21.apply_alpha_var_calib(dM_va, mu_c3, sc_c3)

        # M2a calibration
        res_cal = fit_spectral_reserve_shrinkage(X_eo[iva], leo[iva], M_eo[iva], dM[iva], dM_iva)
        dM_va_m2a, _ = apply_spectral_reserve_calib(dM_va, X_eo[va], leo[va], M_eo[va], res_cal)

        spec_mse_v3.append(float(np.mean((dM_va_v3 - dM[va]) ** 2)))
        spec_mse_m2a.append(float(np.mean((dM_va_m2a - dM[va]) ** 2)))

        # Synthesize A'-2 waveforms for held-out cohort `va`
        w_v3 = s7.synthesize_Aprime_2(X_eo[va], leo[va], M_eo[va], dM_va_v3, kappa=1.5)
        w_m1 = synthesize_Aprime_2_m1(X_eo[va], leo[va], M_eo[va], dM_va_v3, V4_CONFIG)
        w_m1_m2a = synthesize_Aprime_2_m1(X_eo[va], leo[va], M_eo[va], dM_va_m2a, V4_CONFIG)

        p_v3 = s7.predict_ridge(m_age, s7.extract_welch_and_morphology(w_v3, leo[va])["feat_165"])
        p_m1 = s7.predict_ridge(m_age, s7.extract_welch_and_morphology(w_m1, leo[va])["feat_165"])
        p_m1_m2a = s7.predict_ridge(m_age, s7.extract_welch_and_morphology(w_m1_m2a, leo[va])["feat_165"])

        mae_v3_ap2.append(float(np.mean(np.abs(p_v3 - y_va))))
        mae_m1_ap2.append(float(np.mean(np.abs(p_m1 - y_va))))
        mae_m1_m2a_ap2.append(float(np.mean(np.abs(p_m1_m2a - y_va))))

        # M3 Soft-DtE LOCO selection on held-out `va`
        ep_w, y_w, _, _ = s16.flatten_windows(X_ec[tr], lec[tr], X_eo[tr], leo[tr], c[tr])
        F_det = s16.extract_window_detector_features(ep_w)
        d_mu = np.mean(F_det, axis=0)
        d_sd = np.maximum(np.std(F_det, axis=0), 1e-6)
        det_c = LogisticRegression(C=1.0, class_weight="balanced", max_iter=400, solver="lbfgs", random_state=SEED)
        det_c.fit(np.nan_to_num((F_det - d_mu) / d_sd), y_w)

        # Build despiked & edited EC (blind edit) and EO on `va`
        w_ec_desp = apply_selective_ocular_compression(X_ec[va], lec[va], 1.5, 2.5, 4.5, 12.5)
        w_eo_desp = apply_selective_ocular_compression(X_eo[va], leo[va], 1.5, 2.5, 4.5, 12.5)
        M_ec_va = s7.compute_mean_log_stft_45(X_ec[va], lec[va])
        M_ec_va_inv = (M_ec_va - np.mean(M_ec_va, axis=(1, 2), keepdims=True)).reshape(int(va.sum()), 720)
        dM_ec_va = s7.predict_ridge(m_r, M_ec_va_inv).reshape(int(va.sum()), 16, 45)
        dM_ec_va_m2a, _ = apply_spectral_reserve_calib(dM_ec_va, X_ec[va], lec[va], M_ec_va, res_cal)
        w_ec_blind = synthesize_Aprime_2_m1(X_ec[va], lec[va], M_ec_va, dM_ec_va_m2a, V4_CONFIG)

        n_va = int(va.sum())
        for (p_low, gamma) in m3_grid:
            w_ec_soft = np.zeros_like(X_ec[va], dtype=np.float32)
            w_eo_soft = np.zeros_like(X_eo[va], dtype=np.float32)
            for idx_i in range(n_va):
                Lc = int(lec[va][idx_i])
                Lo = int(leo[va][idx_i])
                fc = s16.extract_window_detector_features(s24.apply_car(X_ec[va][idx_i : idx_i + 1], lec[va][idx_i : idx_i + 1])[0, :Lc])
                fo = s16.extract_window_detector_features(s24.apply_car(X_eo[va][idx_i : idx_i + 1], leo[va][idx_i : idx_i + 1])[0, :Lo])
                pc = det_c.predict_proba(np.nan_to_num((fc - d_mu) / d_sd))[:, 1]
                po = det_c.predict_proba(np.nan_to_num((fo - d_mu) / d_sd))[:, 1]
                wc = soft_dte_margin_weight(pc, p_low, gamma)[:, None, None].astype(np.float32)
                wo = soft_dte_margin_weight(po, p_low, gamma)[:, None, None].astype(np.float32)
                sc = (1.0 - wc) * w_ec_desp[idx_i, :Lc] + wc * w_ec_blind[idx_i, :Lc]
                so = (1.0 - wo) * w_eo_desp[idx_i, :Lo] + wo * w_m1_m2a[idx_i, :Lo]
                w_ec_soft[idx_i, :Lc] = sc - sc.mean(axis=1, keepdims=True)
                w_eo_soft[idx_i, :Lo] = so - so.mean(axis=1, keepdims=True)
            pr_ec_s = s7.predict_ridge(m_age, s7.extract_welch_and_morphology(w_ec_soft, lec[va])["feat_165"])
            pr_eo_s = s7.predict_ridge(m_age, s7.extract_welch_and_morphology(w_eo_soft, leo[va])["feat_165"])
            ae_ec_s = np.abs(pr_ec_s - y_va)
            ae_ec_n = np.abs(p_nat - y_va)
            m3_ec_harm_gt5[(p_low, gamma)].append(float(np.mean((ae_ec_s - ae_ec_n) > 5.0)))
            m3_ec_mae_diff[(p_low, gamma)].append(float(np.mean(ae_ec_s - ae_ec_n)))
            m3_eo_mae[(p_low, gamma)].append(float(np.mean(np.abs(pr_eo_s - y_va))))

    m3_summary = {}
    best_g, best_score = (0.0, 1.0), float("inf")
    for g in m3_grid:
        h5 = float(np.mean(m3_ec_harm_gt5[g]))
        ec_d = float(np.mean(m3_ec_mae_diff[g]))
        eo_m = float(np.mean(m3_eo_mae[g]))
        # Objective: EO MAE + 2.0 * EC harm (>5yr) + 1.0 * max(0, EC MAE diff)
        obj = eo_m + 20.0 * h5 + max(0.0, ec_d)
        m3_summary[f"p{g[0]:.2f}_g{g[1]:.1f}"] = {
            "p_low": g[0],
            "gamma": g[1],
            "loco_ec_harm_gt5": round(h5, 4),
            "loco_ec_mae_excess": round(ec_d, 4),
            "loco_eo_mae": round(eo_m, 4),
            "loco_objective": round(obj, 4),
        }
        if obj < best_score:
            best_score, best_g = obj, g

    out = {
        "n_dev4_qc": int(len(c)),
        "loco_cohorts": cohs,
        "stage2_loco_brain_age_mae_welch165": {
            "Native_EC": round(float(np.mean(mae_nat_ec)), 4),
            "Raw_EO": round(float(np.mean(mae_raw_eo)), 4),
            "v3_UniformDespike_UniformVarCal": round(float(np.mean(mae_v3_ap2)), 4),
            "M1_SelectiveOcular_UniformVarCal": round(float(np.mean(mae_m1_ap2)), 4),
            "M1_plus_M2a_ReserveMMSE": round(float(np.mean(mae_m1_m2a_ap2)), 4),
        },
        "stage2_loco_spectral_mse": {
            "v3_UniformVarCal": round(float(np.mean(spec_mse_v3)), 4),
            "M2a_ReserveMMSE": round(float(np.mean(spec_mse_m2a)), 4),
        },
        "m3_soft_dte_loco_grid": m3_summary,
        "selected_m3_params": {"p_low": best_g[0], "gamma": best_g[1]},
    }
    print(f"  [Stage A] LOCO Welch165 MAE: {out['stage2_loco_brain_age_mae_welch165']}", flush=True)
    print(f"  [Stage A] LOCO Spectral MSE: v3={out['stage2_loco_spectral_mse']['v3_UniformVarCal']} -> M2a={out['stage2_loco_spectral_mse']['M2a_ReserveMMSE']}", flush=True)
    print(f"  [Stage A] Selected M3 Soft-DtE: p_low={best_g[0]}, gamma={best_g[1]}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage B: Train, Freeze & Verify WaveEdit-EEG v4 Checkpoints
# ---------------------------------------------------------------------------

def fit_waveedit_v4_bundle(
    X_eo_raw: np.ndarray,
    X_ec_raw: np.ndarray,
    leo_raw: np.ndarray,
    lec_raw: np.ndarray,
    c_raw: np.ndarray,
    age_raw: np.ndarray,
    pid_raw: np.ndarray,
    m3_params: Dict[str, float],
    device: torch.device,
    ep_we: int,
    ep_cfm: int,
    ep_mlp: int,
) -> Dict[str, Any]:
    """Fit WaveEdit-EEG v4 (M1 + M2a + M2b + M3 + Flow + Equiv-EMA DFN + Reverse) on source cohorts."""
    ok = s24c.rail_qc_subject_mask(X_eo_raw, leo_raw, X_ec_raw, lec_raw, max_std=100.0, min_std=0.5)
    X_eo_s, X_ec_s, leo_s, lec_s = X_eo_raw[ok], X_ec_raw[ok], leo_raw[ok], lec_raw[ok]
    c_s, age_s, pid_s = c_raw[ok], age_raw[ok], pid_raw[ok]

    M_ec = s7.compute_mean_log_stft_45(X_ec_s, lec_s)
    M_eo = s7.compute_mean_log_stft_45(X_eo_s, leo_s)
    M_eo_inv = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_ec_inv = M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)
    dM = (M_ec - M_eo).astype(np.float64)

    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    for c in sorted(set(c_s.tolist())):
        ic = np.where(c_s == c)[0]
        up = rng.permutation(np.unique(pid_s[ic]))
        va_p = set(up[: max(1, int(round(0.15 * len(up))))].tolist())
        for idx_i in ic:
            (va_l if int(pid_s[idx_i]) in va_p else tr_l).append(int(idx_i))
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)
    assert len(set(pid_s[tr_sub].tolist()) & set(pid_s[va_sub].tolist())) == 0

    # Forward EO -> EC
    m_r_tr = s7.fit_ridge_loco_cv(M_eo_inv[tr_sub].reshape(-1, 720), dM[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_r_tr_oof = s24e._compute_oof_ridge_predictions(M_eo_inv[tr_sub], dM[tr_sub], c_s[tr_sub], pid_s[tr_sub], n_splits=5)
    dM_r_va = s7.predict_ridge(m_r_tr, M_eo_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    dM_r_oof = np.zeros_like(dM)
    dM_r_oof[tr_sub], dM_r_oof[va_sub] = dM_r_tr_oof, dM_r_va

    resmlp_fwd, mu_x_fwd, sd_x_fwd = d2.fit_resmlp_1hz(M_eo_inv, dM, dM_r_oof, c_s, tr_sub, va_sub, device, epochs=ep_mlp, seed=SEED + 801)
    dM_m_tr_raw = d2.predict_resmlp_1hz(resmlp_fwd, mu_x_fwd, sd_x_fwd, M_eo_inv[tr_sub], dM_r_tr_oof, device)
    dM_m_va_raw = d2.predict_resmlp_1hz(resmlp_fwd, mu_x_fwd, sd_x_fwd, M_eo_inv[va_sub], dM_r_va, device)

    # M2a: Label-free & age-free spectral-reserve MMSE shrinkage calibration fitted strictly on va_sub
    res_cal_fwd = fit_spectral_reserve_shrinkage(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], dM[va_sub], dM_m_va_raw)
    dM_m_tr, _ = apply_spectral_reserve_calib(dM_m_tr_raw, X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], res_cal_fwd)
    dM_m_va, _ = apply_spectral_reserve_calib(dM_m_va_raw, X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], res_cal_fwd)

    # M2b: Age-aware residual adapter fitted strictly on va_sub (for clinical disease tasks ONLY!)
    age_adapter_fwd = fit_age_aware_residual_adapter(dM[va_sub], dM_m_va, age_s[va_sub])

    # M1: Selective ocular compression + zero-phase FIR
    X_mlp_tr = synthesize_Aprime_2_m1(X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], dM_m_tr, V4_CONFIG)
    X_mlp_va = synthesize_Aprime_2_m1(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], dM_m_va, V4_CONFIG)

    n_tr, n_va = len(tr_sub), len(va_sub)
    m_flow_fwd = s24.train_standalone_stft_cfm(
        np.concatenate([X_mlp_tr, X_mlp_va]),
        np.concatenate([X_ec_s[tr_sub], X_ec_s[va_sub]]),
        np.concatenate([leo_s[tr_sub], leo_s[va_sub]]),
        np.concatenate([lec_s[tr_sub], lec_s[va_sub]]),
        np.concatenate([c_s[tr_sub], c_s[va_sub]]),
        np.arange(n_tr),
        np.arange(n_tr, n_tr + n_va),
        device,
        epochs=ep_cfm,
        seed=SEED + 814,
    )
    X_f05_tr = d2.apply_controlled_det_flow(m_flow_fwd, X_mlp_tr, leo_s[tr_sub], device, mode=V4_CONFIG["flow_mode"], n_steps=V4_CONFIG["flow_n_steps"])
    X_f05_va = d2.apply_controlled_det_flow(m_flow_fwd, X_mlp_va, leo_s[va_sub], device, mode=V4_CONFIG["flow_mode"], n_steps=V4_CONFIG["flow_n_steps"])
    m_we = s24c.train_waveedit_v2_equiv_ema(
        X_f05_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_f05_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=ep_we, ema_decay=0.99, is_reverse=False, seed=SEED + 816,
    )

    # Reverse EC -> EO
    dM_rev = (-dM).astype(np.float64)
    m_rev_tr = s7.fit_ridge_loco_cv(M_ec_inv[tr_sub].reshape(-1, 720), dM_rev[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_rr_tr_oof = s24e._compute_oof_ridge_predictions(M_ec_inv[tr_sub], dM_rev[tr_sub], c_s[tr_sub], pid_s[tr_sub], n_splits=5)
    dM_rr_va = s7.predict_ridge(m_rev_tr, M_ec_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    dM_rr_oof = np.zeros_like(dM_rev)
    dM_rr_oof[tr_sub], dM_rr_oof[va_sub] = dM_rr_tr_oof, dM_rr_va
    resmlp_rev, mu_x_rev, sd_x_rev = d2.fit_resmlp_1hz(M_ec_inv, dM_rev, dM_rr_oof, c_s, tr_sub, va_sub, device, epochs=ep_mlp, seed=SEED + 901)
    dM_rm_tr = d2.predict_resmlp_1hz(resmlp_rev, mu_x_rev, sd_x_rev, M_ec_inv[tr_sub], dM_rr_tr_oof, device)
    dM_rm_va = d2.predict_resmlp_1hz(resmlp_rev, mu_x_rev, sd_x_rev, M_ec_inv[va_sub], dM_rr_va, device)

    X_rev_tr = s12.synthesize_Aprime_2_rev(X_ec_s[tr_sub], lec_s[tr_sub], dM_rm_tr)
    X_rev_va = s12.synthesize_Aprime_2_rev(X_ec_s[va_sub], lec_s[va_sub], dM_rm_va)
    m_rev = s24c.train_waveedit_v2_equiv_ema(
        X_rev_tr, X_eo_s[tr_sub], lec_s[tr_sub], leo_s[tr_sub], c_s[tr_sub],
        X_rev_va, X_eo_s[va_sub], lec_s[va_sub], leo_s[va_sub], c_s[va_sub],
        device, epochs=ep_we, ema_decay=0.99, is_reverse=True, seed=SEED + 911,
    )

    return {
        "config": dict(V4_CONFIG),
        "m3_params": dict(m3_params),
        "ok_mask": ok,
        "tr_sub": tr_sub,
        "va_sub": va_sub,
        "pid_src": pid_s,
        "c_src": c_s,
        "m_r_tr": m_r_tr,
        "resmlp_fwd": resmlp_fwd,
        "mu_x_fwd": mu_x_fwd,
        "sd_x_fwd": sd_x_fwd,
        "res_cal_fwd": res_cal_fwd,
        "age_adapter_fwd": age_adapter_fwd,
        "m_flow_fwd": m_flow_fwd,
        "m_we": m_we,
        "m_rev_tr": m_rev_tr,
        "resmlp_rev": resmlp_rev,
        "mu_x_rev": mu_x_rev,
        "sd_x_rev": sd_x_rev,
        "m_rev": m_rev,
    }


def save_waveedit_v4_checkpoint(bundle: Dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "protocol": "waveedit_v4_locked_20261212",
        "seed": SEED,
        "config": dict(bundle["config"]),
        "m3_params": dict(bundle["m3_params"]),
        "ok_mask": torch.from_numpy(np.ascontiguousarray(bundle["ok_mask"])).cpu(),
        "tr_sub": torch.from_numpy(np.ascontiguousarray(bundle["tr_sub"])).cpu(),
        "va_sub": torch.from_numpy(np.ascontiguousarray(bundle["va_sub"])).cpu(),
        "pid_src": torch.from_numpy(np.ascontiguousarray(bundle["pid_src"])).cpu(),
        "c_src": [str(x) for x in bundle["c_src"].tolist()],
        "m_r_tr": s24e._ridge_to_tensors(bundle["m_r_tr"]),
        "resmlp_fwd_sd": {k: v.detach().cpu() for k, v in bundle["resmlp_fwd"].state_dict().items()},
        "mu_x_fwd": torch.from_numpy(np.ascontiguousarray(bundle["mu_x_fwd"])).cpu(),
        "sd_x_fwd": torch.from_numpy(np.ascontiguousarray(bundle["sd_x_fwd"])).cpu(),
        "res_cal_fwd": s24e._ridge_to_tensors(bundle["res_cal_fwd"]),
        "age_adapter_fwd": s24e._ridge_to_tensors(bundle["age_adapter_fwd"]),
        "m_flow_fwd_sd": {k: v.detach().cpu() for k, v in bundle["m_flow_fwd"].state_dict().items()},
        "m_we_sd": {k: v.detach().cpu() for k, v in bundle["m_we"].state_dict().items()},
        "m_rev_tr": s24e._ridge_to_tensors(bundle["m_rev_tr"]),
        "resmlp_rev_sd": {k: v.detach().cpu() for k, v in bundle["resmlp_rev"].state_dict().items()},
        "mu_x_rev": torch.from_numpy(np.ascontiguousarray(bundle["mu_x_rev"])).cpu(),
        "sd_x_rev": torch.from_numpy(np.ascontiguousarray(bundle["sd_x_rev"])).cpu(),
        "m_rev_sd": {k: v.detach().cpu() for k, v in bundle["m_rev"].state_dict().items()},
    }
    torch.save(payload, path)
    return s24e.sha256_file(path)


def load_waveedit_v4_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    p = torch.load(path, map_location="cpu", weights_only=True)
    cfg = p["config"]
    resmlp_fwd = d2.ResidualSpectral1HzMLP(cfg["resmlp_dim"], cfg["resmlp_hidden"], cfg["resmlp_dropout"]).to(device)
    resmlp_fwd.load_state_dict(p["resmlp_fwd_sd"])
    resmlp_fwd.eval()

    m_flow_fwd = s24.StandaloneSTFTCFM(cfg["flow_n_ch_f"], cfg["flow_hidden"]).to(device)
    m_flow_fwd.load_state_dict(p["m_flow_fwd_sd"])
    m_flow_fwd.eval()

    m_we = q_eq.ScaleEquivariantWaveEdit(cfg["dfn_n_ch"], cfg["dfn_hidden"], cfg["dfn_n_taps"]).to(device)
    m_we.load_state_dict(p["m_we_sd"])
    m_we.eval()

    resmlp_rev = d2.ResidualSpectral1HzMLP(cfg["resmlp_dim"], cfg["resmlp_hidden"], cfg["resmlp_dropout"]).to(device)
    resmlp_rev.load_state_dict(p["resmlp_rev_sd"])
    resmlp_rev.eval()

    m_rev = q_eq.ScaleEquivariantWaveEdit(cfg["dfn_n_ch"], cfg["dfn_hidden"], cfg["dfn_n_taps"]).to(device)
    m_rev.load_state_dict(p["m_rev_sd"])
    m_rev.eval()

    return {
        "config": cfg,
        "m3_params": p["m3_params"],
        "ok_mask": p["ok_mask"].numpy(),
        "tr_sub": p["tr_sub"].numpy(),
        "va_sub": p["va_sub"].numpy(),
        "pid_src": p["pid_src"].numpy(),
        "c_src": np.array(p["c_src"], dtype=str),
        "m_r_tr": s24e._tensors_to_ridge(p["m_r_tr"]),
        "resmlp_fwd": resmlp_fwd,
        "mu_x_fwd": p["mu_x_fwd"].numpy(),
        "sd_x_fwd": p["sd_x_fwd"].numpy(),
        "res_cal_fwd": s24e._tensors_to_ridge(p["res_cal_fwd"]),
        "age_adapter_fwd": s24e._tensors_to_ridge(p["age_adapter_fwd"]),
        "m_flow_fwd": m_flow_fwd,
        "m_we": m_we,
        "m_rev_tr": s24e._tensors_to_ridge(p["m_rev_tr"]),
        "resmlp_rev": resmlp_rev,
        "mu_x_rev": p["mu_x_rev"].numpy(),
        "sd_x_rev": p["sd_x_rev"].numpy(),
        "m_rev": m_rev,
    }


@torch.no_grad()
def synth_eo2ec_v4(
    X_eo_tgt: np.ndarray,
    leo_tgt: np.ndarray,
    bundle_v4: Dict[str, Any],
    device: torch.device,
    ages_tgt: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    cfg = bundle_v4["config"]
    N = X_eo_tgt.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo_tgt, leo_tgt)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_eo_inv = M_eo_inv_3d.reshape(N, 720)

    dM_r = s7.predict_ridge(bundle_v4["m_r_tr"], M_eo_inv).reshape(N, 16, 45)
    dM_m = d2.predict_resmlp_1hz(bundle_v4["resmlp_fwd"], bundle_v4["mu_x_fwd"], bundle_v4["sd_x_fwd"], M_eo_inv_3d, dM_r, device)
    dM_m_cal, g_hat = apply_spectral_reserve_calib(dM_m, X_eo_tgt, leo_tgt, M_eo, bundle_v4["res_cal_fwd"])

    X_mlp = synthesize_Aprime_2_m1(X_eo_tgt, leo_tgt, M_eo, dM_m_cal, cfg)
    X_f05 = d2.apply_controlled_det_flow(bundle_v4["m_flow_fwd"], X_mlp, leo_tgt, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    w_v4 = q_eq.apply_waveedit_equiv(bundle_v4["m_we"], X_f05, leo_tgt, device)

    out = {
        "Despike_M1": apply_selective_ocular_compression(X_eo_tgt, leo_tgt, cfg["kappa_ant_ocular"], cfg["kappa_mid_front"], cfg["kappa_post_safe"], cfg["ocular_cutoff_hz"]),
        "WaveEdit_v4_ZS": w_v4,
        "g_hat_mean": float(np.mean(g_hat)),
    }
    if ages_tgt is not None:
        dM_age = apply_age_aware_residual(dM_m_cal, ages_tgt, bundle_v4["age_adapter_fwd"])
        X_mlp_a = synthesize_Aprime_2_m1(X_eo_tgt, leo_tgt, M_eo, dM_age, cfg)
        X_f05_a = d2.apply_controlled_det_flow(bundle_v4["m_flow_fwd"], X_mlp_a, leo_tgt, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
        out["WaveEdit_v4_AgeAware"] = q_eq.apply_waveedit_equiv(bundle_v4["m_we"], X_f05_a, leo_tgt, device)
    return out


@torch.no_grad()
def synth_ec2eo_v4(
    X_ec_tgt: np.ndarray, lec_tgt: np.ndarray, bundle_v4: Dict[str, Any], device: torch.device
) -> np.ndarray:
    N = X_ec_tgt.shape[0]
    M_ec = s7.compute_mean_log_stft_45(X_ec_tgt, lec_tgt)
    M_ec_inv_3d = M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)
    M_ec_inv = M_ec_inv_3d.reshape(N, 720)
    dM_r = s7.predict_ridge(bundle_v4["m_rev_tr"], M_ec_inv).reshape(N, 16, 45)
    dM_m = d2.predict_resmlp_1hz(bundle_v4["resmlp_rev"], bundle_v4["mu_x_rev"], bundle_v4["sd_x_rev"], M_ec_inv_3d, dM_r, device)
    return q_eq.apply_waveedit_equiv(bundle_v4["m_rev"], s12.synthesize_Aprime_2_rev(X_ec_tgt, lec_tgt, dM_m), lec_tgt, device)


# ---------------------------------------------------------------------------
# Stage C: Head-to-Head Evaluation Helpers (v4 vs v3, Base_A, Despike, ComBat, RPA)
# ---------------------------------------------------------------------------

def eval_ext5_brain_age_10dec(
    X_ec_dev, lec_dev, X_eo_dev, leo_dev, c_dev, age_dev, pid_dev, ok_dev,
    X_ec_ext, lec_ext, X_eo_ext, leo_ext, c_ext, age_ext,
    bundle_v3, bundle_v4, det_clf, det_mu, det_sd,
    spd_ref_dev, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med,
    fm_args, device, ep_cnn: int, n_boot: int,
) -> Dict[str, Any]:
    print("\n[Stage C.1] Head-to-Head on External 5-Cohort Brain-Age (n=260, 10 Decoders)...", flush=True)
    # Synthesize v3 arms + v4 arms
    arms_v3, _ = s24e.synth_eo2ec_v3(X_eo_ext, leo_ext, c_ext, bundle_v3, device, site_split_b2=False)
    arms_v4 = synth_eo2ec_v4(X_eo_ext, leo_ext, bundle_v4, device, ages_tgt=None)

    # Build Soft-DtE v3 (linear p_EO on v3) & Soft-DtE v4 (M3 margin-calibrated on v4) on Native EO AND Native EC!
    def _apply_soft_dte_batch(X_in, L_in, w_desp_arr, w_edit_arr, p_low: float, gamma: float) -> np.ndarray:
        w_raw = s24.apply_car(X_in, L_in)
        w_out = np.zeros_like(w_raw, dtype=np.float32)
        for i in range(len(L_in)):
            K = int(L_in[i])
            fi = s16.extract_window_detector_features(w_raw[i, :K])
            pi = det_clf.predict_proba(np.nan_to_num((fi - det_mu) / det_sd))[:, 1]
            wi = soft_dte_margin_weight(pi, p_low, gamma)[:, None, None].astype(np.float32)
            si = (1.0 - wi) * w_desp_arr[i, :K] + wi * w_edit_arr[i, :K]
            w_out[i, :K] = si - si.mean(axis=1, keepdims=True)
        return w_out

    m3p = bundle_v4["m3_params"]
    w_ec_v3 = s24e.synth_eo2ec_v3(X_ec_ext, lec_ext, c_ext, bundle_v3, device, site_split_b2=False)[0]
    w_ec_v4 = synth_eo2ec_v4(X_ec_ext, lec_ext, bundle_v4, device, ages_tgt=None)

    all_eo_waves = {
        "Raw_Mismatched": arms_v3["Raw_Mismatched"],
        "Despike_Only_v3": arms_v3["Despike_Only"],
        "Despike_M1": arms_v4["Despike_M1"],
        "Base_A_Stationary": arms_v3["Base_A_Stationary"],
        "WaveEdit_v3_ZS": arms_v3["WaveEdit_ZS"],
        "WaveEdit_v4_ZS": arms_v4["WaveEdit_v4_ZS"],
        "Soft_DtE_v3_on_EO": _apply_soft_dte_batch(X_eo_ext, leo_ext, arms_v3["Despike_Only"], arms_v3["WaveEdit_ZS"], 0.0, 1.0),
        "Soft_DtE_v4_on_EO": _apply_soft_dte_batch(X_eo_ext, leo_ext, arms_v4["Despike_M1"], arms_v4["WaveEdit_v4_ZS"], m3p["p_low"], m3p["gamma"]),
    }
    all_ec_safety_waves = {
        "Native_EC": s24.apply_car(X_ec_ext, lec_ext),
        "Blind_WaveEdit_v3_on_EC": w_ec_v3["WaveEdit_ZS"],
        "Blind_WaveEdit_v4_on_EC": w_ec_v4["WaveEdit_v4_ZS"],
        "Soft_DtE_v3_on_EC": _apply_soft_dte_batch(X_ec_ext, lec_ext, w_ec_v3["Despike_Only"], w_ec_v3["WaveEdit_ZS"], 0.0, 1.0),
        "Soft_DtE_v4_on_EC": _apply_soft_dte_batch(X_ec_ext, lec_ext, w_ec_v4["Despike_M1"], w_ec_v4["WaveEdit_v4_ZS"], m3p["p_low"], m3p["gamma"]),
    }

    F_ec_dev = s24.encode_8_feature_backbones(X_ec_dev[ok_dev], lec_dev[ok_dev], spd_ref_dev, fm_args)
    F_eo_dev = s24.encode_8_feature_backbones(X_eo_dev[ok_dev], leo_dev[ok_dev], spd_ref_dev, fm_args)
    F_ec_ext = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_eo_arms = {k: s24.encode_8_feature_backbones(w, leo_ext, spd_ref_dev, fm_args) for k, w in all_eo_waves.items()}
    F_ec_safe = {k: s24.encode_8_feature_backbones(w, lec_ext, spd_ref_dev, fm_args) for k, w in all_ec_safety_waves.items()}

    # Geometric Riemannian RPA for riemannian_spd
    cov_ec_d = s14.compute_spd_covariances(X_ec_dev[ok_dev], lec_dev[ok_dev], shrink=0.05)
    cov_eo_d = s14.compute_spd_covariances(X_eo_dev[ok_dev], leo_dev[ok_dev], shrink=0.05)
    m_ec_d, m_eo_d = s14.riemannian_mean(cov_ec_d), s14.riemannian_mean(cov_eo_d)
    cov_eo_ext = s14.compute_spd_covariances(X_eo_ext, leo_ext, shrink=0.05)
    cov_rpa_ext = s14.apply_rpa_recentering(cov_eo_ext, m_eo_d, m_ec_d)
    F_rpa_spd = s14.tangent_space_project(cov_rpa_ext, spd_ref_dev).astype(np.float64)

    all_arm_names = ["Native_EC", *all_eo_waves.keys(), "ComBat_Patched", "Riemannian_RPA", *list(all_ec_safety_waves.keys())[1:]]
    preds_10: Dict[str, Dict[str, np.ndarray]] = {a: {} for a in all_arm_names}
    id_top1: Dict[str, Dict[str, float]] = {a: {} for a in (*all_eo_waves.keys(), "ComBat_Patched")}

    for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
        m_ec = s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev[ok_dev], c_dev[ok_dev], equal_cohort=False)
        cb_p = s20b.fit_combat_patched(F_ec_dev[bb], F_eo_dev[bb])
        F_cb = s20b.apply_combat_patched(F_eo_arms["Raw_Mismatched"][bb], cb_p)
        preds_10["Native_EC"][bb] = s7.predict_ridge(m_ec, F_ec_ext[bb])
        for k in all_eo_waves:
            preds_10[k][bb] = s7.predict_ridge(m_ec, F_eo_arms[k][bb])
            id_top1[k][bb] = s7.id_retrieval(F_eo_arms[k][bb], F_ec_ext[bb])["top1"]
        preds_10["ComBat_Patched"][bb] = s7.predict_ridge(m_ec, F_cb)
        id_top1["ComBat_Patched"][bb] = s7.id_retrieval(F_cb, F_ec_ext[bb])["top1"]
        if bb == "riemannian_spd":
            preds_10["Riemannian_RPA"][bb] = s7.predict_ridge(m_ec, F_rpa_spd)
        for k in list(all_ec_safety_waves.keys())[1:]:
            preds_10[k][bb] = s7.predict_ridge(m_ec, F_ec_safe[k][bb])

    for arch in s24.CNNS:
        m_ec, sc_e, ym_e, ys_e = s24c.train_cnn_unified(arch, X_ec_dev[ok_dev], lec_dev[ok_dev], age_dev[ok_dev], "reg", device, epochs=ep_cnn, seed=SEED, groups_tr=pid_dev[ok_dev])
        p_nat, e_nat = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, X_ec_ext, lec_ext, "reg", device)
        preds_10["Native_EC"][arch] = p_nat
        embs = {}
        for k, w in all_eo_waves.items():
            pa, ea = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, w, leo_ext, "reg", device)
            preds_10[k][arch], embs[k] = pa, ea
            id_top1[k][arch] = s7.id_retrieval(ea, e_nat)["top1"]
        _, e_dev_ec = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, X_ec_dev[ok_dev], lec_dev[ok_dev], "reg", device)
        _, e_dev_eo = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, X_eo_dev[ok_dev], leo_dev[ok_dev], "reg", device)
        w_h = m_ec.head.weight.detach().cpu().numpy().reshape(-1)
        b_h = float(m_ec.head.bias.detach().cpu().numpy().reshape(-1)[0])
        cb_p = s20b.fit_combat_patched(e_dev_ec, e_dev_eo)
        e_cb = s20b.apply_combat_patched(embs["Raw_Mismatched"], cb_p)
        preds_10["ComBat_Patched"][arch] = (e_cb @ w_h + b_h) * ys_e + ym_e
        id_top1["ComBat_Patched"][arch] = s7.id_retrieval(e_cb, e_nat)["top1"]
        for k in list(all_ec_safety_waves.keys())[1:]:
            pa, _ = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, all_ec_safety_waves[k], lec_ext, "reg", device)
            preds_10[k][arch] = pa

    # Summarize 10-model mean metrics across All (n=260), Adult-4 (n=211), ds003490 (n=49), Age>=65 (n=36)
    strata = {
        "All_n260": np.ones(len(age_ext), dtype=bool),
        "Adult4_n211": c_ext != "ds003490",
        "ds003490_n49": c_ext == "ds003490",
        "Age_ge65_n36": age_ext >= 65.0,
    }
    summary_strata: Dict[str, Any] = {}
    for sname, sm in strata.items():
        summary_strata[sname] = {}
        yt = age_ext[sm]
        ae_nat_10 = np.mean([np.abs(preds_10["Native_EC"][bb][sm] - yt) for bb in s24.ALL_10_MODELS], axis=0)
        for a in all_arm_names:
            bbs = ["riemannian_spd"] if a == "Riemannian_RPA" else list(s24.ALL_10_MODELS)
            maes, rs, slopes = [], [], []
            ae_list = []
            for bb in bbs:
                yp = preds_10[a][bb][sm]
                ae_list.append(np.abs(yp - yt))
                maes.append(float(np.mean(np.abs(yp - yt))))
                rs.append(float(np.corrcoef(yp, yt)[0, 1]) if np.std(yp) > 1e-8 and np.std(yt) > 1e-8 else 0.0)
                slopes.append(float(np.cov(yt, yp, ddof=0)[0, 1] / max(np.var(yt), 1e-8)))
            ae_10 = np.mean(ae_list, axis=0)
            entry = {
                "mae_mean10": round(float(np.mean(maes)), 4),
                "r_mean10": round(float(np.mean(rs)), 4),
                "cal_slope_beta1_mean10": round(float(np.mean(slopes)), 4),
            }
            if a in ("Blind_WaveEdit_v3_on_EC", "Blind_WaveEdit_v4_on_EC", "Soft_DtE_v3_on_EC", "Soft_DtE_v4_on_EC"):
                entry["ec_harm_gt5_rate"] = round(float(np.mean((ae_10 - ae_nat_10) > 5.0)), 4)
                entry["ec_mae_excess_vs_native"] = round(float(np.mean(ae_10 - ae_nat_10)), 4)
            summary_strata[sname][a] = entry

    # Paired bootstrap v4 vs v3 on All, Adult4, ds003490, Age>=65
    boot_v4_vs_v3 = {}
    for sname, sm in strata.items():
        yt = age_ext[sm]
        ae_v4 = np.mean([np.abs(preds_10["WaveEdit_v4_ZS"][bb][sm] - yt) for bb in s24.ALL_10_MODELS], axis=0)
        ae_v3 = np.mean([np.abs(preds_10["WaveEdit_v3_ZS"][bb][sm] - yt) for bb in s24.ALL_10_MODELS], axis=0)
        ae_sd4 = np.mean([np.abs(preds_10["Soft_DtE_v4_on_EO"][bb][sm] - yt) for bb in s24.ALL_10_MODELS], axis=0)
        ae_sd3 = np.mean([np.abs(preds_10["Soft_DtE_v3_on_EO"][bb][sm] - yt) for bb in s24.ALL_10_MODELS], axis=0)
        boot_v4_vs_v3[sname] = {
            "WaveEdit_v4_minus_v3": s24.paired_boot_diff(ae_v4, ae_v3, n_boot=n_boot, seed=SEED + 11),
            "SoftDtE_v4_minus_v3": s24.paired_boot_diff(ae_sd4, ae_sd3, n_boot=n_boot, seed=SEED + 12),
        }

    # SPD manifold & individual neurophys audit
    manifold_ext5 = {
        k: {
            "spd_manifold": s24.compute_spd_manifold_audit(all_eo_waves[k], leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med),
            "individual_neurophys": s24.compute_individual_neurophys_r(all_eo_waves[k], leo_ext, X_ec_ext, lec_ext),
            "id_top1_mean10": round(float(np.mean(list(id_top1[k].values()))), 4),
        }
        for k in ("Raw_Mismatched", "Despike_Only_v3", "Despike_M1", "Base_A_Stationary", "WaveEdit_v3_ZS", "WaveEdit_v4_ZS")
    }
    print(f"  [EXT5 All n=260] Native_EC={summary_strata['All_n260']['Native_EC']['mae_mean10']} | Raw={summary_strata['All_n260']['Raw_Mismatched']['mae_mean10']} | v3={summary_strata['All_n260']['WaveEdit_v3_ZS']['mae_mean10']} | v4={summary_strata['All_n260']['WaveEdit_v4_ZS']['mae_mean10']}", flush=True)
    print(f"  [EXT5 ds003490 n=49] Native_EC={summary_strata['ds003490_n49']['Native_EC']['mae_mean10']} | v3={summary_strata['ds003490_n49']['WaveEdit_v3_ZS']['mae_mean10']} | v4={summary_strata['ds003490_n49']['WaveEdit_v4_ZS']['mae_mean10']}", flush=True)
    print(f"  [EXT5 Native-EC Safety] v3_Soft_harm>5={summary_strata['All_n260']['Soft_DtE_v3_on_EC']['ec_harm_gt5_rate']} | v4_Soft_harm>5={summary_strata['All_n260']['Soft_DtE_v4_on_EC']['ec_harm_gt5_rate']}", flush=True)
    return {
        "strata_10model_summary": summary_strata,
        "paired_boot_v4_vs_v3": boot_v4_vs_v3,
        "manifold_and_id_ext5": manifold_ext5,
        "g_hat_mean_ext5": arms_v4["g_hat_mean"],
    }


def eval_paired_clinical_10dec(
    task_name: str,
    X_ec_t: np.ndarray,
    L_ec_t: np.ndarray,
    X_eo_t: np.ndarray,
    L_eo_t: np.ndarray,
    y_t: np.ndarray,
    g_t: np.ndarray | None,
    ages_t: np.ndarray | None,
    X_ec_src: np.ndarray,
    L_ec_src: np.ndarray,
    X_eo_src: np.ndarray,
    L_eo_src: np.ndarray,
    bundle_v3: Dict[str, Any],
    bundle_v4: Dict[str, Any],
    spd_ref_src: np.ndarray,
    fm_args: tuple,
    device: torch.device,
    ep_cnn: int,
    n_boot: int,
    seed: int,
    eval_reverse: bool = True,
) -> Dict[str, Any]:
    print(f"\n[Stage C.2] Head-to-Head on Clinical Task `{task_name}` (n={len(y_t)})...", flush=True)
    c_dummy = np.array([task_name] * len(y_t))
    arms_v3_fwd, _ = s24e.synth_eo2ec_v3(X_eo_t, L_eo_t, c_dummy, bundle_v3, device, site_split_b2=False)
    arms_v4_fwd = synth_eo2ec_v4(X_eo_t, L_eo_t, bundle_v4, device, ages_tgt=ages_t)

    waves_fwd_cmp = {
        "Raw_Mismatched": arms_v3_fwd["Raw_Mismatched"],
        "Despike_Only_v3": arms_v3_fwd["Despike_Only"],
        "Despike_M1": arms_v4_fwd["Despike_M1"],
        "Base_A_Stationary": arms_v3_fwd["Base_A_Stationary"],
        "WaveEdit_v3_ZS": arms_v3_fwd["WaveEdit_ZS"],
        "WaveEdit_ZS": arms_v4_fwd["WaveEdit_v4_ZS"],
    }
    if "WaveEdit_v4_AgeAware" in arms_v4_fwd:
        waves_fwd_cmp["WaveEdit_v4_AgeAware"] = arms_v4_fwd["WaveEdit_v4_AgeAware"]

    F_src_ec = s24.encode_8_feature_backbones(X_ec_src, L_ec_src, spd_ref_src, fm_args)
    F_src_eo = s24.encode_8_feature_backbones(X_eo_src, L_eo_src, spd_ref_src, fm_args)
    F_ec_t = s24.encode_8_feature_backbones(X_ec_t, L_ec_t, spd_ref_src, fm_args)
    F_arms_fwd = {k: s24.encode_8_feature_backbones(w, L_eo_t, spd_ref_src, fm_args) for k, w in waves_fwd_cmp.items()}

    res_fwd = s24.eval_5fold_classification_all10(
        X_ec_t, L_ec_t, waves_fwd_cmp, L_eo_t, y_t, g_t,
        F_ec_t, F_arms_fwd, F_src_ec, F_src_eo,
        X_ec_src, L_ec_src, X_eo_src, L_eo_src,
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=seed,
    )

    def _mean10_cls(rdict: Dict[str, Any]) -> Dict[str, float]:
        keys = ["Oracle_Target", *waves_fwd_cmp.keys(), "ComBat_Patched", "Mixed_Retrain"]
        out_m = {}
        for a in keys:
            if any(a in rdict[bb]["arms"] for bb in s24.ALL_10_MODELS):
                disp = "WaveEdit_v4_ZS" if a == "WaveEdit_ZS" else a
                out_m[disp] = round(float(np.mean([rdict[bb]["arms"][a]["auroc"] for bb in s24.ALL_10_MODELS if a in rdict[bb]["arms"]])), 4)
        return out_m

    out: Dict[str, Any] = {"fwd_eo2ec_mean10_auroc": _mean10_cls(res_fwd), "fwd_per_model": {bb: res_fwd[bb]["arms"] for bb in s24.ALL_10_MODELS}}
    print(f"  [{task_name} FWD EO->EC] {out['fwd_eo2ec_mean10_auroc']}", flush=True)

    if eval_reverse:
        arms_v3_rev, _ = s24e.synth_ec2eo_v3(X_ec_t, L_ec_t, bundle_v3, device)
        w_v4_rev = synth_ec2eo_v4(X_ec_t, L_ec_t, bundle_v4, device)
        waves_rev_cmp = {
            "Raw_Mismatched": arms_v3_rev["Raw_Mismatched"],
            "Base_A_Stationary": arms_v3_rev["Base_A_Stationary"],
            "WaveEdit_v3_ZS": arms_v3_rev["WaveEdit_ZS"],
            "WaveEdit_ZS": w_v4_rev,
        }
        F_eo_t = s24.encode_8_feature_backbones(X_eo_t, L_eo_t, spd_ref_src, fm_args)
        F_arms_rev = {k: s24.encode_8_feature_backbones(w, L_ec_t, spd_ref_src, fm_args) for k, w in waves_rev_cmp.items()}
        res_rev = s24.eval_5fold_classification_all10(
            X_eo_t, L_eo_t, waves_rev_cmp, L_ec_t, y_t, g_t,
            F_eo_t, F_arms_rev, F_src_eo, F_src_ec,
            X_eo_src, L_eo_src, X_ec_src, L_ec_src,
            device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=seed + 1,
        )
        keys_r = ["Oracle_Target", *waves_rev_cmp.keys(), "ComBat_Patched", "Mixed_Retrain"]
        rev_m = {}
        for a in keys_r:
            if any(a in res_rev[bb]["arms"] for bb in s24.ALL_10_MODELS):
                disp = "WaveEdit_v4_ZS" if a == "WaveEdit_ZS" else a
                rev_m[disp] = round(float(np.mean([res_rev[bb]["arms"][a]["auroc"] for bb in s24.ALL_10_MODELS if a in res_rev[bb]["arms"]])), 4)
        out["rev_ec2eo_mean10_auroc"] = rev_m
        out["rev_per_model"] = {bb: res_rev[bb]["arms"] for bb in s24.ALL_10_MODELS}
        print(f"  [{task_name} REV EC->EO] {out['rev_ec2eo_mean10_auroc']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s24.train_eeg_cnn = s24c.train_cnn_unified
    assert s24.train_eeg_cnn is s24c.train_cnn_unified

    ep_we = 2 if args.smoke else 12
    ep_cfm = 2 if args.smoke else 20
    ep_mlp = 10 if args.smoke else 120
    ep_cnn = 4 if args.smoke else 35
    n_boot = 200 if args.smoke else 2000

    print(f"=== Step 42: WaveEdit-EEG v4 Methodological Upgrade & Zero-Shot Audit | device={device} | smoke={args.smoke} ===", flush=True)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    za = np.load(RES_DIR / "waveform_aseeg_sub8ep.npz", allow_pickle=True)

    c_dev, age_dev, pid_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64), d4["anon_person_id"].astype(int)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)

    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        keep_d = []
        for c in sorted(set(c_dev.tolist())):
            ic = np.where(c_dev == c)[0]
            if c == "tdbrain":
                for g in ("HC", "ADHD", "MDD"):
                    keep_d.extend(ic[lbl_dev[ic] == g][:14].tolist())
            else:
                keep_d.extend(ic[:20].tolist())
        kd = np.array(sorted(set(keep_d)), dtype=int)
        ke = s7.subset_for_smoke(c_ext, 8)
        c_dev, age_dev, pid_dev, lbl_dev = c_dev[kd], age_dev[kd], pid_dev[kd], lbl_dev[kd]
        X_ec_dev, X_eo_dev, lec_dev, leo_dev = X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext = c_ext[ke], age_ext[ke]
        X_ec_ext, X_eo_ext, lec_ext, leo_ext = X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    # Stage A: Strict DEV4 4-Fold LOCO CV Module Selection
    stage_a = run_dev4_loco_cv_selection(X_eo_dev, X_ec_dev, leo_dev, lec_dev, c_dev, age_dev, pid_dev, device, args.smoke)
    m3_params = stage_a["selected_m3_params"]

    # Stage B: Train & Freeze WaveEdit-v4 Checkpoints (DEV4 & 3SRC_LOCO) — NEVER overwrite v3!
    print("\n[Stage B] Training & Freezing WaveEdit-v4 Checkpoints (DEV4 + 3SRC_LOCO)...", flush=True)
    b_v4_dev4 = fit_waveedit_v4_bundle(X_eo_dev, X_ec_dev, leo_dev, lec_dev, c_dev, age_dev, pid_dev, m3_params, device, ep_we, ep_cfm, ep_mlp)
    v4_dev4_p = CKPT_V4_DIR / ("smoke_waveedit_v4_dev4.pt" if args.smoke else "waveedit_v4_dev4_locked.pt")
    sha_v4_dev4 = save_waveedit_v4_checkpoint(b_v4_dev4, v4_dev4_p)
    # Round-trip reload verification
    b_v4_dev4_rel = load_waveedit_v4_checkpoint(v4_dev4_p, device)
    diff_dev4 = float(np.max(np.abs(
        synth_eo2ec_v4(X_eo_ext[:4], leo_ext[:4], b_v4_dev4, device)["WaveEdit_v4_ZS"]
        - synth_eo2ec_v4(X_eo_ext[:4], leo_ext[:4], b_v4_dev4_rel, device)["WaveEdit_v4_ZS"]
    )))
    assert diff_dev4 < 1e-4, f"v4 DEV4 roundtrip mismatch: {diff_dev4}"

    m_3src = c_dev != "tdbrain"
    b_v4_3src = fit_waveedit_v4_bundle(
        X_eo_dev[m_3src], X_ec_dev[m_3src], leo_dev[m_3src], lec_dev[m_3src],
        c_dev[m_3src], age_dev[m_3src], pid_dev[m_3src], m3_params, device, ep_we, ep_cfm, ep_mlp,
    )
    v4_3src_p = CKPT_V4_DIR / ("smoke_waveedit_v4_3src.pt" if args.smoke else "waveedit_v4_3src_loco_locked.pt")
    sha_v4_3src = save_waveedit_v4_checkpoint(b_v4_3src, v4_3src_p)
    print(f"  Frozen v4 DEV4 SHA[:16]={sha_v4_dev4[:16]} (roundtrip diff={diff_dev4:.2e}) | 3SRC SHA[:16]={sha_v4_3src[:16]}", flush=True)

    # Load frozen v3 checkpoints strictly read-only for head-to-head comparison
    b_v3_dev4 = s24e.load_waveedit_v3_checkpoint(CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt", device)
    b_v3_3src = s24e.load_waveedit_v3_checkpoint(CKPT_V3_DIR / "waveedit_v3_3src_loco_locked.pt", device)

    # Load all 5 frozen FMs
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    ok_dev = b_v4_dev4["ok_mask"]
    ok_3src = b_v4_3src["ok_mask"]
    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev[ok_dev], lec_dev[ok_dev], shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_dev[i]) for i in range(len(cov_ec_dev))], axis=0).reshape(len(cov_ec_dev), -1)
    cov_ec_dev_n = s24._trace_norm_covs(cov_ec_dev)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_dev_n[i]) for i in range(len(cov_ec_dev_n))], axis=0).reshape(len(cov_ec_dev_n), -1)

    cov_ec_ext = s14.compute_spd_covariances(X_ec_ext, lec_ext, shrink=0.05)
    log_ec_ext = np.stack([s14._spd_log(cov_ec_ext[i]) for i in range(len(cov_ec_ext))], axis=0).reshape(len(cov_ec_ext), -1)
    d_real_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext**2,1,keepdims=True)+np.sum(log_ref_dev_ec**2,1,keepdims=True).T-2*(log_ec_ext@log_ref_dev_ec.T),0)),axis=1)))
    cov_ec_ext_n = s24._trace_norm_covs(cov_ec_ext)
    log_ec_ext_n = np.stack([s14._spd_log(cov_ec_ext_n[i]) for i in range(len(cov_ec_ext_n))], axis=0).reshape(len(cov_ec_ext_n), -1)
    d_real_norm_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext_n**2,1,keepdims=True)+np.sum(log_ref_dev_ec_norm**2,1,keepdims=True).T-2*(log_ec_ext_n@log_ref_dev_ec_norm.T),0)),axis=1)))

    # Fit DEV4 98-dim eye-state detector
    ep_w, y_w, _, _ = s16.flatten_windows(X_ec_dev[ok_dev], lec_dev[ok_dev], X_eo_dev[ok_dev], leo_dev[ok_dev], c_dev[ok_dev])
    F_det = s16.extract_window_detector_features(ep_w)
    det_mu = np.mean(F_det, axis=0)
    det_sd = np.maximum(np.std(F_det, axis=0), 1e-6)
    det_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=SEED)
    det_clf.fit(np.nan_to_num((F_det - det_mu) / det_sd), y_w)

    # Stage C.1: External 5-Cohort Brain-Age
    ext5_res = eval_ext5_brain_age_10dec(
        X_ec_dev, lec_dev, X_eo_dev, leo_dev, c_dev, age_dev, pid_dev, ok_dev,
        X_ec_ext, lec_ext, X_eo_ext, leo_ext, c_ext, age_ext,
        b_v3_dev4, b_v4_dev4_rel, det_clf, det_mu, det_sd,
        spd_ref_dev, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med,
        fm_args, device, ep_cnn, n_boot,
    )

    # Stage C.2: Zero-Exposure ASEEG SCZ (n=97)
    qc_a = za["qc_pass_0p5_100uv"].astype(bool)
    ia = np.where(qc_a)[0]
    if args.smoke:
        lbl_a_all = za["label_code"].astype(str)[ia]
        ia = np.concatenate([ia[lbl_a_all == "HC"][:12], ia[lbl_a_all == "SCZ"][:12]])
    aseeg_res = eval_paired_clinical_10dec(
        "ASEEG_SCZ_vs_HC",
        za["X_ec_sub8"][ia], za["len_ec_sub8"][ia].astype(int),
        za["X_eo_sub8"][ia], za["len_eo_sub8"][ia].astype(int),
        (za["label_code"][ia].astype(str) == "SCZ").astype(int),
        None, None,
        X_ec_dev[ok_dev], lec_dev[ok_dev], X_eo_dev[ok_dev], leo_dev[ok_dev],
        b_v3_dev4, b_v4_dev4_rel, spd_ref_dev, fm_args, device, ep_cnn, n_boot, SEED + 201, eval_reverse=True,
    )

    # Stage C.3: TDBRAIN ADHD & MDD (strictly zero-exposure 3SRC_LOCO weights)
    spd_ref_3 = s14.riemannian_mean(s14.compute_spd_covariances(X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], shrink=0.05))
    b_v4_3src_rel = load_waveedit_v4_checkpoint(v4_3src_p, device)

    m_adhd = (c_dev == "tdbrain") & ((lbl_dev == "ADHD") | (lbl_dev == "HC"))
    adhd_res = eval_paired_clinical_10dec(
        "TDBRAIN_ADHD_vs_HC",
        X_ec_dev[m_adhd], lec_dev[m_adhd], X_eo_dev[m_adhd], leo_dev[m_adhd],
        (lbl_dev[m_adhd] == "ADHD").astype(int), None, age_dev[m_adhd],
        X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src],
        b_v3_3src, b_v4_3src_rel, spd_ref_3, fm_args, device, ep_cnn, n_boot, SEED + 301, eval_reverse=True,
    )

    m_mdd = (c_dev == "tdbrain") & ((lbl_dev == "MDD") | (lbl_dev == "HC"))
    mdd_res = eval_paired_clinical_10dec(
        "TDBRAIN_MDD_vs_HC",
        X_ec_dev[m_mdd], lec_dev[m_mdd], X_eo_dev[m_mdd], leo_dev[m_mdd],
        (lbl_dev[m_mdd] == "MDD").astype(int), None, age_dev[m_mdd],
        X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src],
        b_v3_3src, b_v4_3src_rel, spd_ref_3, fm_args, device, ep_cnn, n_boot, SEED + 401, eval_reverse=True,
    )

    payload = {
        "protocol": "step42_waveedit_v4_method_upgrade_20261212",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.time() - t0, 2),
        "v4_checkpoints": {
            "dev4_path": str(v4_dev4_p),
            "dev4_sha256": sha_v4_dev4,
            "dev4_roundtrip_diff": diff_dev4,
            "3src_loco_path": str(v4_3src_p),
            "3src_loco_sha256": sha_v4_3src,
        },
        "stage_a_dev4_loco_selection": stage_a,
        "stage_c_ext5_brain_age": ext5_res,
        "stage_c_aseeg_scz": aseeg_res,
        "stage_c_tdbrain_adhd": adhd_res,
        "stage_c_tdbrain_mdd": mdd_res,
    }
    if args.smoke:
        print(f"\n[SMOKE PASS] Step 42 completed in {payload['elapsed_s']}s (no production JSON written).", flush=True)
    else:
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n=== STEP 42 COMPLETE in {payload['elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
