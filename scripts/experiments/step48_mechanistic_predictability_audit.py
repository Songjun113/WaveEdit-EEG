#!/usr/bin/env python3
"""
Step 48: First-Principles Mechanistic Audit of Single-State Cross-Brain-State EEG Prediction.

Answers three foundational scientific questions under strict person-level isolation and
non-overlapping split halves (Half A source -> Half B target, plus Half B -> Half A):

  Block 1 (Fair Head-to-Head Model Ladder — External Zero-Shot vs Within-Cohort CV):
    Compares 8 models under IDENTICAL training subjects, input waveforms, and evaluation targets
    across 5 datasets (MDD n=514, ADHD n=385, PD n=49, SCZ n=97, EXT5 n=260; both EO->EC & EC->EO):
      - M0_Null_TargetMean: constant training target mean (tests Oldham regression-to-the-mean)
      - M1_Group_MeanShift: source + training population-average state shift (0 individual params)
      - M2_OcularDespike_MeanShift: selective anterior ocular/EMG compression (M1) + group shift
      - M3_Univariate_Damping: per-coordinate 1D affine attenuation/scaling (no cross-band/spatial coupling)
      - M4a_Analytic_XiAlpha: explicit parametric Lorentzian + 1/f damped-oscillator forward spectrum
      - M4b_Biophysical_14D: 14-parameter identifiable neurodynamical state-response model
      - M5a_ScaleInv_Ridge & M5b_Raw_Ridge: L2 linear mappings (separating scale invariance from cohort gain shrinkage)
      - M6_Nonlinear_MLP: 2-layer MLP with inner validation early stopping
      - M7_WaveEdit_v4: locked WaveEdit-EEG v4 (both Stage-1 pre-waveform spectral & post-waveform output,
        frozen zero-shot and 2-scalar mean+slope calibrated)
    Also decomposes why in-cohort raw Ridge exceeded frozen external WaveEdit-v4 in paired_change.py:
      (1) External zero-shot domain gap vs in-cohort training,
      (2) Scale invariance vs cohort global-voltage/discretized-IAF shrinkage toward mean,
      (3) Time-domain waveform synthesis bottleneck vs direct summary-feature regression.

  Block 2 (Mechanistic Ablations & Falsification Predictions):
    - Leave-one-mechanism-out & resonance-frequency permutation on M4b_Biophysical_14D.
    - Alpha-Blind Cross-Frequency Prediction: completely excising 6.5-14.5 Hz from EO Half A and
      predicting unseen individuals' EC Half B posterior 8-13 Hz periodic & total alpha rebound
      solely from non-alpha E/I dynamics (1-6.5 U 14.5-45 Hz 1/f + theta/beta).
    - Hartoyo (2020) Overdamped Floor-Censoring Asymmetry: comparing EO->EC IAPF & periodic alpha
      predictability between sub-damped partial blockers (EO peak >= 1.5 dB) vs overdamped
      floor-censored blockers (EO peak < 1.5 dB), contrasted with reverse EC->EO.

  Block 3 (Age-Controlled & Ocular-Controlled Secondary Disease Mechanisms):
    - ADHD (EC->EO, n=385) age-confounding audit: raw vs age-covariate incremental delta-AUROC vs
      strict 1:1 nearest-neighbor age-matched subset (|age_ADHD - age_HC| <= 2.5 yr), with and
      without anterior ocular leads, localizing EO-specific signal across physiological components.
    - MDD (EO->EC, n=514) endogenous rhythm audit: age-matched & ocular-free decomposition comparing
      stationary periodic alpha amplitude vs endogenous alpha burst waxing-and-waning dynamics
      (burst amplitude CV, duration, occupancy) vs posterior-anterior spatial covariance.

Pure CPU, strictly read-only on all Step 1-47 files and /data0. Writes ONLY to
results/step48_mechanism_audit/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy import linalg, optimize, signal, stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_DIR = RES_DIR / "step48_mechanism_audit"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step14_literature_baselines_and_authenticity as s14
import step24_xyz_stage1_sota_audit as s24
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step32_cross_disease_eo_ec_reactivity_atlas as s32
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step43_equal_duration_10dec_and_oos_electrophys as s43
import step45_dualstate_interaction_matched_sim_and_duration_curves as s45

s45.s7 = s7
s45.s43 = s43

SEED = 20261213
FS = 200.0
CH16 = list(s32.CH16)
IDX_O = [8, 9]                    # O1, O2
IDX_OP = [6, 7, 8, 9, 14, 15]     # P3, P4, O1, O2, P7, P8
IDX_ANT_OC = [0, 1, 10, 11]       # Fp1, Fp2, F7, F8
IDX_FRONT = [0, 1, 2, 3]          # Fp1, Fp2, F3, F4
IDX_FC = [2, 3, 4, 5]             # F3, F4, C3, C4

FREQS_W = np.fft.rfftfreq(400, d=1.0 / FS)  # 0.0 .. 100.0 Hz at 0.5 Hz resolution
M_1_45 = (FREQS_W >= 1.0) & (FREQS_W <= 45.0)  # 89 bins
FREQS_1_45 = FREQS_W[M_1_45]
M_APER_W = ((FREQS_W >= 2.0) & (FREQS_W <= 6.5)) | ((FREQS_W >= 15.0) & (FREQS_W <= 40.0))
M_ALP_W = (FREQS_W >= 8.0) & (FREQS_W <= 13.0)
M_IAPF_W = (FREQS_W >= 6.0) & (FREQS_W <= 14.0)
M_THE_W = (FREQS_W >= 4.0) & (FREQS_W < 8.0)
M_BET_W = (FREQS_W >= 15.0) & (FREQS_W <= 30.0)
M_EMG_W = (FREQS_W >= 25.0) & (FREQS_W <= 45.0)
M_NON_ALPHA_45 = (np.arange(1, 46) < 7) | (np.arange(1, 46) > 14)  # bins outside 7..14 Hz in 1..45 Hz grid

SOS_ALPHA = signal.butter(4, [8.0, 13.0], btype="bandpass", fs=FS, output="sos")
SOS_LOW_OC = signal.butter(4, [0.5, 8.0], btype="bandpass", fs=FS, output="sos")


# ---------------------------------------------------------------------------
# 1. Biophysical 14D Damped-Oscillator + Xi-Alpha Extractor & Forward Synthesis
# ---------------------------------------------------------------------------

BIO14_NAMES = [
    "aper_exp_post",       # 0: Posterior 1/f exponent chi_post
    "aper_off_post",       # 1: Posterior 1/f offset (gain-demeaned)
    "aper_exp_front",      # 2: Frontal 1/f exponent chi_front
    "aper_off_front",      # 3: Frontal 1/f offset (gain-demeaned)
    "iapf_hz",             # 4: Individual resonance center frequency f_0 (Hz)
    "lor_amp_post_db",     # 5: Posterior Lorentzian periodic alpha peak height A_alpha (dB)
    "lor_gamma_hz",        # 6: Posterior Lorentzian half-width / damping rate gamma_alpha (Hz)
    "subdamped_flag",      # 7: Identifiable resonance indicator (prominence >= 1.5 dB & interior)
    "tbr_fc_log",          # 8: Frontocentral log10(theta/beta) E/I ratio
    "tbr_post_log",        # 9: Posterior log10(theta/beta) E/I ratio
    "beta_resid_post_db",  # 10: Posterior periodic beta residual above 1/f (15-26 Hz, dB)
    "ap_alpha_grad_db",    # 11: Occipital-to-frontal alpha spatial gradient (dB)
    "ap_broadband_db",     # 12: Posterior-to-frontal broadband power ratio (dB)
    "ocular_emg_idx",      # 13: Frontopolar low-freq kurtosis + high-freq EMG ratio
]

BIO_MECHANISM_GROUPS = {
    "damped_alpha_resonance": [4, 5, 6, 7],
    "aperiodic_and_ei_scaffold": [0, 1, 2, 3, 8, 9, 10],
    "spatial_ap_topography": [11, 12],
    "peripheral_ocular_emg": [13],
}


LOG_F_APER_W = np.log10(FREQS_W[M_APER_W])
_N_AP = len(LOG_F_APER_W)
_OFF_MASK = ~np.eye(_N_AP, dtype=bool)
_INV_DX_APER = (1.0 / (LOG_F_APER_W[None, :] - LOG_F_APER_W[:, None] + np.eye(_N_AP)))[_OFF_MASK].reshape(_N_AP, _N_AP - 1)


def _fast_siegel_aper(log_p_aper: np.ndarray) -> Tuple[float, float]:
    """Exact vectorized Siegel repeated-median slope & intercept on fixed M_APER_W grid (100x faster)."""
    dy = (log_p_aper[None, :] - log_p_aper[:, None])[_OFF_MASK].reshape(_N_AP, _N_AP - 1)
    med_i = np.median(dy * _INV_DX_APER, axis=1)
    slope = float(np.median(med_i))
    intercept = float(np.median(log_p_aper - slope * LOG_F_APER_W))
    return slope, intercept


def fit_lorentzian_xi_1d(psd_1d: np.ndarray) -> Tuple[float, float, float, float, float, bool]:
    """
    Decompose 1D PSD into Pascual-Marqui / Evertz Xi-Alpha (aperiodic 1/f + damped Lorentzian peak):
      log10 P(f) = b - chi * log10(f) + (A_db / 10) / (1 + ((f - f0) / gamma)^2)
    Returns (chi, b, f0_hz, A_db, gamma_hz, reliable_1p5db).
    """
    log_p = np.log10(np.maximum(psd_1d, 1e-12))
    slope, intercept = _fast_siegel_aper(log_p[M_APER_W])
    chi = -slope

    f_sub = FREQS_W[M_IAPF_W]
    resid_db = 10.0 * (log_p[M_IAPF_W] - (intercept + slope * np.log10(f_sub)))
    pk_idx = int(np.argmax(resid_db))
    f0 = float(f_sub[pk_idx])
    a_db = float(max(0.0, resid_db[pk_idx]))
    interior = 6.5 <= f0 <= 13.5
    local_max = (0 < pk_idx < len(resid_db) - 1) and (resid_db[pk_idx] > max(resid_db[pk_idx - 1], resid_db[pk_idx + 1]))
    reliable = bool(interior and local_max and a_db >= 1.5)

    # Estimate Lorentzian half-width at half-maximum (damping rate proxy gamma in Hz)
    if a_db >= 0.5:
        half_h = 0.5 * a_db
        above = resid_db >= half_h
        # Contiguous width around peak
        left = pk_idx
        while left > 0 and above[left - 1]:
            left -= 1
        right = pk_idx
        while right < len(resid_db) - 1 and above[right + 1]:
            right += 1
        hwhm = max(0.5, 0.5 * float(f_sub[right] - f_sub[left] + 0.5))
        gamma = float(np.clip(hwhm, 0.5, 6.0))
    else:
        gamma = 4.5  # heavily overdamped

    return chi, intercept, f0, a_db, gamma, reliable


def _extract_all_representations_chunk(X_ep: np.ndarray, lengths: np.ndarray) -> Dict[str, np.ndarray]:
    """Single-chunk worker for extract_all_representations."""
    N = X_ep.shape[0]
    w_dict = s7.extract_welch_and_morphology(X_ep, lengths)
    welch165 = w_dict["feat_165"]
    M45 = s7.compute_mean_log_stft_45(X_ep, lengths).astype(np.float64)
    M45_mean = np.mean(M45, axis=(1, 2), keepdims=True)
    M45_shape = (M45 - M45_mean).reshape(N, 720)

    # Trace-normalized SPD covariance tangent space (pure spatial geometry, gain-free)
    covs_norm = np.zeros((N, 16, 16), dtype=np.float64)
    bio14 = np.zeros((N, 14), dtype=np.float64)
    chan_xi = np.zeros((N, 16, 4), dtype=np.float64)
    burst5 = np.zeros((N, 5), dtype=np.float64)
    post_per_alp = np.zeros(N, dtype=np.float64)
    post_abs_alp_log = np.zeros(N, dtype=np.float64)

    f_1_45 = np.arange(1.0, 46.0, dtype=np.float64)

    for i in range(N):
        L = int(lengths[i])
        ep = X_ep[i, :L].astype(np.float64)
        ep = ep - ep.mean(axis=1, keepdims=True)
        covs_norm[i] = s32._cov_trace_norm(ep)

        _, psd_ep = signal.welch(ep, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
        psd = psd_ep.mean(axis=0)  # (16, 201)

        occ_psd = psd[IDX_O].mean(axis=0)
        post_psd = psd[IDX_OP[:4]].mean(axis=0)
        front_psd = psd[IDX_FRONT].mean(axis=0)
        fc_psd = psd[IDX_FC].mean(axis=0)

        chi_p, b_p, f0_p, a_p_db, gam_p, rel_p = fit_lorentzian_xi_1d(post_psd)
        _, _, f0_occ, a_occ_db, gam_occ, rel_occ = fit_lorentzian_xi_1d(occ_psd)
        chi_f, b_f, _, _, _, _ = fit_lorentzian_xi_1d(front_psd)

        # Global log10 offset normalization so b_p and b_f reflect regional scaffold shape
        g_off = float(np.mean(np.log10(np.maximum(psd[:, M_APER_W], 1e-12))))
        f0 = f0_occ if rel_occ else f0_p
        gam = gam_occ if rel_occ else gam_p
        a_db = a_occ_db

        # Cross-frequency E/I ratios & periodic beta residual
        tbr_fc = float(np.log10(max(np.mean(fc_psd[M_THE_W]), 1e-12) / max(np.mean(fc_psd[M_BET_W]), 1e-12)))
        tbr_po = float(np.log10(max(np.mean(post_psd[M_THE_W]), 1e-12) / max(np.mean(post_psd[M_BET_W]), 1e-12)))
        m_bet_per = (FREQS_W >= 15.0) & (FREQS_W <= 26.0)
        log_post = np.log10(np.maximum(post_psd, 1e-12))
        bet_resid_db = float(np.mean(10.0 * (log_post[m_bet_per] - (b_p - chi_p * np.log10(FREQS_W[m_bet_per])))))

        ap_alp_grad = 10.0 * float(
            np.log10(max(np.mean(occ_psd[M_ALP_W]), 1e-12)) - np.log10(max(np.mean(front_psd[M_ALP_W]), 1e-12))
        )
        ap_bb_grad = 10.0 * float(
            np.log10(max(np.mean(post_psd[M_1_45]), 1e-12)) - np.log10(max(np.mean(front_psd[M_1_45]), 1e-12))
        )

        # Frontopolar low-freq ocular kurtosis + high-freq EMG ratio
        x_fp = signal.sosfiltfilt(SOS_LOW_OC, ep[:, [0, 1], :], axis=-1)
        fp_kurt = float(np.median([stats.kurtosis(x_fp[e, c], fisher=True) for e in range(L) for c in range(2)]))
        emg_rat = float(np.log10(max(np.mean(front_psd[M_EMG_W]), 1e-12) / max(np.mean(front_psd[M_1_45]), 1e-12)))
        oc_idx = 0.5 * np.tanh(fp_kurt / 5.0) + 0.5 * emg_rat

        bio14[i] = [
            chi_p, b_p - g_off, chi_f, b_f - g_off,
            f0, a_db, gam, float(rel_occ or rel_p),
            tbr_fc, tbr_po, bet_resid_db,
            ap_alp_grad, ap_bb_grad, oc_idx,
        ]
        post_per_alp[i] = a_db
        post_abs_alp_log[i] = float(np.log10(max(np.mean(occ_psd[M_ALP_W]), 1e-12)))

        # Per-channel Xi-Alpha fit on 1..45 Hz log-STFT shape for analytic forward model M4a
        # M45_shape[i] is natural-log STFT amplitude (0.5 * ln PSD up to const)
        m_i = (M45[i] - M45_mean[i])  # (16, 45)
        lf = np.log10(f_1_45)
        lor_basis = 1.0 / (1.0 + ((f_1_45 - f0) / max(gam, 0.75)) ** 2)
        X_xi = np.column_stack([np.ones_like(lf), -lf, lor_basis])  # [b_c, chi_c, A_c]
        B_xi, _, _, _ = np.linalg.lstsq(X_xi, m_i.T, rcond=None)     # (3, 16)
        chan_xi[i, :, 0] = B_xi[1]          # chi_c
        chan_xi[i, :, 1] = B_xi[0]          # b_c_rel
        chan_xi[i, :, 2] = np.maximum(0.0, B_xi[2])  # A_c >= 0
        chan_xi[i, :, 3] = gam

        # Alpha burst waxing-and-waning dynamics (O1, O2, P3, P4)
        env = np.abs(signal.hilbert(signal.sosfiltfilt(SOS_ALPHA, ep[:, IDX_OP[:4], :], axis=-1), axis=-1))
        med_e = float(np.median(env))
        act = env > (med_e + float(np.median(np.abs(env - med_e))))
        edges = np.diff(np.pad(act.astype(int), ((0, 0), (0, 0), (1, 1))), axis=-1)
        durs = (np.where(edges == -1)[-1] - np.where(edges == 1)[-1]) / FS
        burst5[i] = [
            float(act.mean()),
            float(durs.mean()) if len(durs) else 0.0,
            float(np.median(durs)) if len(durs) else 0.0,
            float(len(durs) * FS / env.size),
            float(env.std() / max(env.mean(), 1e-12)),
        ]

    spd_tan = s14.tangent_space_project(covs_norm, np.eye(16) / 16.0)
    global_gain = np.mean(welch165[:, :80], axis=1, keepdims=True)
    return {
        "welch165": welch165,
        "M45": M45,
        "M45_mean": M45_mean.reshape(N, 1),
        "M45_shape": M45_shape,
        "global_gain": global_gain,
        "spd_tan136": spd_tan,
        "bio14": np.nan_to_num(bio14, nan=0.0, posinf=0.0, neginf=0.0),
        "chan_xi": chan_xi,
        "burst5": burst5,
        "post_per_alp_db": post_per_alp,
        "post_abs_alp_log": post_abs_alp_log,
    }


def extract_all_representations(X_ep: np.ndarray, lengths: np.ndarray) -> Dict[str, np.ndarray]:
    N = X_ep.shape[0]
    if N < 64:
        return _extract_all_representations_chunk(X_ep, lengths)
    n_workers = min(8, max(2, N // 32))
    bounds = np.linspace(0, N, n_workers + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [
            ex.submit(_extract_all_representations_chunk, X_ep[bounds[w] : bounds[w + 1]], lengths[bounds[w] : bounds[w + 1]])
            for w in range(n_workers)
        ]
        parts = [f.result() for f in futs]
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def reconstruct_analytic_xialpha_shape(
    f0_hat: np.ndarray, gamma_hat: np.ndarray, chi_c_hat: np.ndarray, b_c_hat: np.ndarray, A_c_hat: np.ndarray
) -> np.ndarray:
    """
    Pure parametric Pascual-Marqui / Evertz Xi-Alpha forward spectrum reconstruction on 1..45 Hz:
      m_hat_{i,c}(f) = b_{i,c} - chi_{i,c} * log10(f) + A_{i,c} / (1 + ((f - f0_i) / gamma_i)^2),
    demeaned across (16, 45) per subject.
    """
    f_1_45 = np.arange(1.0, 46.0, dtype=np.float64)[None, None, :]  # (1, 1, 45)
    lf = np.log10(f_1_45)
    f0 = np.clip(f0_hat[:, None, None], 6.5, 13.5)
    gam = np.clip(gamma_hat[:, None, None], 0.6, 6.5)
    lor = 1.0 / (1.0 + ((f_1_45 - f0) / gam) ** 2)
    m = b_c_hat[:, :, None] - chi_c_hat[:, :, None] * lf + np.maximum(0.0, A_c_hat[:, :, None]) * lor
    m = m - np.mean(m, axis=(1, 2), keepdims=True)
    return m.reshape(len(f0_hat), 720)


# ---------------------------------------------------------------------------
# 2. Regression & Scoring Helpers (Zero Shared-Segment Noise, Oldham-Safe)
# ---------------------------------------------------------------------------

def fit_cv_ridge_multi(
    X_tr: np.ndarray, Y_tr: np.ndarray, groups_tr: np.ndarray, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Standardize X_tr by sqrt(D), select single global L2 alpha via 3-fold group CV, return model."""
    mu_x = X_tr.mean(axis=0)
    sd_x = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
    scale = sd_x * np.sqrt(X_tr.shape[1])
    Xz = (X_tr - mu_x) / scale
    mu_y = Y_tr.mean(axis=0)
    Yc = Y_tr - mu_y

    uniq_g = np.unique(groups_tr)
    n_sp = min(3, len(uniq_g))
    best_a, best_mse = 1.0, float("inf")
    if n_sp >= 2 and len(X_tr) >= 12:
        gkf = GroupKFold(n_splits=n_sp) if len(uniq_g) < len(X_tr) else StratifiedKFold(n_splits=n_sp)
        splits = list(gkf.split(Xz, np.zeros(len(Xz)), groups_tr))
        for a in alphas:
            err = 0.0
            for itr, iva in splits:
                W = linalg.solve(Xz[itr].T @ Xz[itr] + a * np.eye(Xz.shape[1]), Xz[itr].T @ Yc[itr], assume_a="pos")
                err += float(np.sum((Yc[iva] - Xz[iva] @ W) ** 2))
            if err < best_mse:
                best_mse, best_a = err, float(a)
    W_full = linalg.solve(Xz.T @ Xz + best_a * np.eye(Xz.shape[1]), Xz.T @ Yc, assume_a="pos")
    return mu_x, scale, mu_y, W_full, best_a


def predict_ridge_multi(model_tuple, X_te: np.ndarray) -> np.ndarray:
    mu_x, scale, mu_y, W, _ = model_tuple
    return mu_y + ((X_te - mu_x) / scale) @ W


def fit_predict_univariate_damping(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Coordinate-wise 1D linear regression Y_j = a_j + b_j * X_j (no cross-band/spatial coupling)."""
    mx = X_tr.mean(axis=0)
    my = Y_tr.mean(axis=0)
    xc = X_tr - mx
    yc = Y_tr - my
    var_x = np.sum(xc * xc, axis=0)
    # Mild shrinkage 1e-3 * N * var to prevent degenerate flat channels
    b = np.sum(xc * yc, axis=0) / np.maximum(var_x + 1e-2 * np.maximum(var_x, 1.0), 1e-8)
    return my + (X_te - mx) * b


def fit_predict_mlp(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> np.ndarray:
    """Nonlinear 2-layer MLP predicting residual over group mean shift, with early stopping."""
    mu_x = X_tr.mean(axis=0)
    sd_x = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
    Xz_tr = (X_tr - mu_x) / sd_x
    Xz_te = (X_te - mu_x) / sd_x
    dY_tr = Y_tr - X_tr
    mu_dy = dY_tr.mean(axis=0)
    sd_dy = np.where(dY_tr.std(axis=0) < 1e-8, 1.0, dY_tr.std(axis=0))
    can_es = len(X_tr) >= 40
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        alpha=1.0,
        learning_rate_init=1e-3,
        max_iter=200 if can_es else 80,
        early_stopping=can_es,
        validation_fraction=0.15 if can_es else 0.1,
        n_iter_no_change=12,
        random_state=seed,
    )
    mlp.fit(Xz_tr, (dY_tr - mu_dy) / sd_dy)
    dY_hat = mu_dy + mlp.predict(Xz_te) * sd_dy
    return X_te + dY_hat


def score_cross_half_predictions(
    Y_hat_from_A: np.ndarray,   # shape (2, N, D): [pred_from_A (scored vs B), pred_from_B (scored vs A)]
    X_src_halves: np.ndarray,   # shape (2, N, D): [X_A, X_B]
    Y_tru_halves: np.ndarray,   # shape (2, N, D): [Y_A, Y_B]
    Y_null_target_mean: np.ndarray,  # shape (2, N, D): training-fold target mean
    Y_group_mean_shift: np.ndarray,  # shape (2, N, D): X_src_scoring_half + train_mean_delta OR X_src_input_half + train_mean_delta
    feat_sd_ref: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Strictly independent-half scoring:
      Half 0: prediction made ONLY from X_A is scored against Y_B (and change Y_B - X_B).
      Half 1: prediction made ONLY from X_B is scored against Y_A (and change Y_A - X_A).
    """
    Y_eval = Y_tru_halves[::-1]      # [Y_B, Y_A]
    X_eval = X_src_halves[::-1]      # [X_B, X_A]
    X_in = X_src_halves              # [X_A, X_B]

    d_pred = Y_hat_from_A - X_in     # predicted change on input half: [Yhat(X_A) - X_A, Yhat(X_B) - X_B]
    d_true = Y_eval - X_eval         # realized change on disjoint half: [Y_B - X_B, Y_A - X_A]
    d_mean = Y_group_mean_shift - X_in  # training population-average change

    if feat_sd_ref is not None:
        w = 1.0 / np.maximum(feat_sd_ref[None, None, :], 1e-6)
    else:
        w = np.ones((1, 1, Y_eval.shape[-1]), dtype=np.float64)

    # 1. Target-state R2 against training-fold target mean (Oldham-immune: Null_TargetMean === 0)
    err_tgt = np.sum(((Y_eval - Y_hat_from_A) * w) ** 2)
    den_tgt = np.sum(((Y_eval - Y_null_target_mean) * w) ** 2)
    r2_target = float(1.0 - err_tgt / max(den_tgt, 1e-12))

    # 2. Individual state-change R2 against training-fold mean shift (Group_MeanShift === 0)
    err_chg = np.sum(((d_true - d_pred) * w) ** 2)
    den_chg = np.sum(((d_true - d_mean) * w) ** 2)
    r2_change = float(1.0 - err_chg / max(den_chg, 1e-12))

    # 3. Demeaned cross-half individual change correlation (exact match to paired_change.py when w=1)
    dp_c = np.stack([(d_pred[h] - d_pred[h].mean(axis=0)) * w[0] for h in range(2)])
    dt_c = np.stack([(d_true[h] - d_true[h].mean(axis=0)) * w[0] for h in range(2)])
    num_r = float(np.sum(dp_c * dt_c))
    den_r = float(np.linalg.norm(dp_c) * np.linalg.norm(dt_c))
    r_cross_change = num_r / max(den_r, 1e-12)

    # 4. Demeaned cross-half target-state correlation
    yp_c = np.stack([(Y_hat_from_A[h] - Y_hat_from_A[h].mean(axis=0)) * w[0] for h in range(2)])
    yt_c = np.stack([(Y_eval[h] - Y_eval[h].mean(axis=0)) * w[0] for h in range(2)])
    r_cross_target = float(np.sum(yp_c * yt_c) / max(np.linalg.norm(yp_c) * np.linalg.norm(yt_c), 1e-12))

    return {
        "r2_target": round(r2_target, 4),
        "r2_change": round(r2_change, 4),
        "r_cross_change": round(r_cross_change, 4),
        "r_cross_target": round(r_cross_target, 4),
    }


# ---------------------------------------------------------------------------
# 3. Load Source Training Pools (DEV4 & 3SRC_LOCO) + 5 Evaluation Datasets
# ---------------------------------------------------------------------------

def load_source_and_eval_pools(smoke: bool, device: torch.device):
    # Load DEV4 source pool (for EXT5, PD, SCZ) and 3SRC_LOCO pool (for TDBRAIN MDD, ADHD)
    with np.load(s7.DEV4_NPZ, allow_pickle=True) as z:
        x_ec_d = z["X_ec_sub8"]
        x_eo_d = z["X_eo_sub8"]
        l_ec_d = z["len_ec_sub8"].astype(int)
        l_eo_d = z["len_eo_sub8"].astype(int)
        c_d = z["cohort_code"].astype(str)
        pid_d = z["anon_person_id"].astype(int)
        age_d = z["age"].astype(float)

    ok_d = s24c.rail_qc_subject_mask(x_eo_d, l_eo_d, x_ec_d, l_ec_d, max_std=100.0, min_std=0.5)
    k_d = np.minimum(l_ec_d, l_eo_d)
    ok_d = ok_d & (k_d >= 2)
    if smoke:
        # Small stratified subset per DEV4 cohort
        keep_idx = []
        for co in sorted(set(c_d[ok_d].tolist())):
            keep_idx.extend(np.flatnonzero(ok_d & (c_d == co))[:12].tolist())
        ok_mask = np.zeros_like(ok_d)
        ok_mask[keep_idx] = True
        ok_d = ok_mask

    dev4_pool = {
        "EC": s24.apply_car(x_ec_d[ok_d], k_d[ok_d]),
        "EO": s24.apply_car(x_eo_d[ok_d], k_d[ok_d]),
        "k": k_d[ok_d],
        "cohort": c_d[ok_d],
        "pids": pid_d[ok_d],
        "age": age_d[ok_d],
    }
    m_3src = dev4_pool["cohort"] != "tdbrain"
    loco3_pool = {key: val[m_3src] for key, val in dev4_pool.items()}

    # Pre-extract representations on DEV4 source pool once (3SRC is an exact row slice!)
    print(f"[Load] Extracting representations on DEV4 source pool (n={len(dev4_pool['k'])}, 3SRC={int(m_3src.sum())})...", flush=True)
    dev4_rep = {st: extract_all_representations(dev4_pool[st], dev4_pool["k"]) for st in ("EC", "EO")}
    # Also despiked source representations for M2_OcularDespike_MeanShift check
    loco3_rep = {st: {rk: rv[m_3src] for rk, rv in dev4_rep[st].items()} for st in ("EC", "EO")}

    # Load frozen WaveEdit-EEG v4 checkpoints
    ckpt_3src = s42.load_waveedit_v4_checkpoint(RES_DIR / "waveedit_v4_locked_checkpoints/waveedit_v4_3src_loco_locked.pt", device)
    ckpt_dev4 = s42.load_waveedit_v4_checkpoint(RES_DIR / "waveedit_v4_locked_checkpoints/waveedit_v4_dev4_locked.pt", device)
    assert "tdbrain" not in ckpt_3src["c_src"]

    # Load the 4 clinical tasks from s45.subjects() + full EXT5 (n=260)
    refs = s45.subjects()
    with np.load(s7.EXT5_NPZ, allow_pickle=True) as z:
        k_ext_even = 2 * (np.minimum(z["len_ec_sub8"].astype(int), z["len_eo_sub8"].astype(int)) // 2)
        m_ext = k_ext_even >= 4
        ext_data = {
            "X_ec": z["X_ec_sub8"][m_ext],
            "X_eo": z["X_eo_sub8"][m_ext],
            "n_ec": z["len_ec_sub8"].astype(int)[m_ext],
            "n_eo": z["len_eo_sub8"].astype(int)[m_ext],
            "pids": z["anon_person_id"].astype(int)[m_ext],
            "age": z["age"].astype(float)[m_ext],
            "cohort": z["cohort_code"].astype(str)[m_ext],
            "y": np.zeros(int(m_ext.sum()), dtype=int),
        }

    eval_sets = {}
    for i, tag in enumerate(["MDD", "ADHD", "PD", "SCZ"]):
        d_i = refs[i]
        idx = s45.small(d_i["y"], n=8) if smoke else np.arange(len(d_i["pids"]))
        k_even = 2 * (np.minimum(d_i["n_ec"][idx], d_i["n_eo"][idx]) // 2)
        pids = d_i["pids"][idx]
        y = d_i["y"][idx]

        # Lookup age
        src_npz = (s7.DEV4_NPZ, s7.DEV4_NPZ, s7.EXT5_NPZ, RES_DIR / "waveform_aseeg_sub8ep.npz")[i]
        with np.load(src_npz, allow_pickle=True) as zn:
            m_co = (zn["cohort_code"].astype(str) == "tdbrain") if i < 2 else slice(None)
            age_map = dict(zip(zn["anon_person_id"].astype(int)[m_co], zn["age"].astype(float)[m_co]))
        ages = np.array([age_map[int(p)] for p in pids], dtype=np.float64)

        if not smoke:
            with np.load(RES_DIR / "step45_oof_predictions.npz") as zf:
                pref = f"ab__{s45.TASKS[i]}__"
                folds = zf[pref + "fold"]
                np.testing.assert_array_equal(zf[pref + "pids"], pids)
                np.testing.assert_array_equal(zf[pref + "K_even"], k_even)
        else:
            folds = np.arange(len(pids)) % 5

        is_td = i < 2
        src_pids = loco3_pool["pids"] if is_td else dev4_pool["pids"]
        ckpt = ckpt_3src if is_td else ckpt_dev4
        assert len(np.intersect1d(pids, src_pids)) == 0, f"Leakage in {tag}!"
        assert len(np.intersect1d(pids, ckpt["pid_src"])) == 0, f"Checkpoint leakage in {tag}!"

        eval_sets[tag] = {
            "X_ec": s24.apply_car(d_i["X_ec"][idx], k_even),
            "X_eo": s24.apply_car(d_i["X_eo"][idx], k_even),
            "k": k_even,
            "pids": pids,
            "y": y,
            "age": ages,
            "fold": folds,
            "ext_pool_name": "3SRC_LOCO" if is_td else "DEV4",
            "ckpt": ckpt,
        }

    # Add EXT5 all-cohort benchmark (n=260, or 20 in smoke)
    idx_e = np.arange(min(20, len(ext_data["pids"]))) if smoke else np.arange(len(ext_data["pids"]))
    k_e = 2 * (np.minimum(ext_data["n_ec"][idx_e], ext_data["n_eo"][idx_e]) // 2)
    pids_e = ext_data["pids"][idx_e]
    assert len(np.intersect1d(pids_e, dev4_pool["pids"])) == 0
    assert len(np.intersect1d(pids_e, ckpt_dev4["pid_src"])) == 0
    # 5-fold stratified by cohort on EXT5
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds_e = np.zeros(len(pids_e), dtype=int)
    for fi, (_, te) in enumerate(skf.split(pids_e, ext_data["cohort"][idx_e] if not smoke else np.zeros(len(pids_e)))):
        folds_e[te] = fi
    eval_sets["EXT5"] = {
        "X_ec": s24.apply_car(ext_data["X_ec"][idx_e], k_e),
        "X_eo": s24.apply_car(ext_data["X_eo"][idx_e], k_e),
        "k": k_e,
        "pids": pids_e,
        "y": ext_data["y"][idx_e],
        "age": ext_data["age"][idx_e],
        "cohort": ext_data["cohort"][idx_e],
        "fold": folds_e,
        "ext_pool_name": "DEV4",
        "ckpt": ckpt_dev4,
    }

    return dev4_pool, dev4_rep, loco3_pool, loco3_rep, eval_sets


# ---------------------------------------------------------------------------
# 4. Run Block 1 & Block 2 Across All Cohorts and Both Directions
# ---------------------------------------------------------------------------

def run_mechanistic_ladder_for_dataset(
    tag: str,
    ds: Dict[str, Any],
    ext_pool: Dict[str, Any],
    ext_rep: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    smoke: bool,
) -> Dict[str, Any]:
    t0 = time.time()
    k = ds["k"]
    folds = ds["fold"]
    ckpt = ds["ckpt"]
    N = len(k)

    # Slice strict disjoint halves A and B for EC and EO
    halves_wave: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    halves_rep: Dict[str, Dict[str, np.ndarray]] = {}
    halves_desp_rep: Dict[str, Dict[str, np.ndarray]] = {}
    halves_we_stage1_shape: Dict[str, np.ndarray] = {}
    halves_we_wave_rep: Dict[str, Dict[str, np.ndarray]] = {}

    cfg = ckpt["config"]
    for st in ("EO", "EC"):
        xa, ha, xb, hb = s43.slice_halves(ds["X_" + st.lower()], k)
        assert np.array_equal(ha, hb)
        for hname, xh in (("a", xa[:, : int(ha.max())].copy()), ("b", xb[:, : int(hb.max())].copy())):
            key = st + hname
            halves_wave[key] = (xh, ha)
            halves_rep[key] = extract_all_representations(xh, ha)

            # M2: Ocular/EMG selective compression only (before any spectral shift)
            x_desp = s42.apply_selective_ocular_compression(
                xh, ha, cfg["kappa_ant_ocular"], cfg["kappa_mid_front"], cfg["kappa_post_safe"], cfg["ocular_cutoff_hz"]
            )
            halves_desp_rep[key] = extract_all_representations(x_desp, ha)

            # WaveEdit-v4 Stage-1 pre-waveform spectral target shape AND Full Waveform output
            M_in = halves_rep[key]["M45"]
            M_in_inv3 = M_in - np.mean(M_in, axis=(1, 2), keepdims=True)
            M_in_inv = M_in_inv3.reshape(N, 720)
            if st == "EO":
                dM_r = s7.predict_ridge(ckpt["m_r_tr"], M_in_inv).reshape(N, 16, 45)
                dM_m = s42.d2.predict_resmlp_1hz(ckpt["resmlp_fwd"], ckpt["mu_x_fwd"], ckpt["sd_x_fwd"], M_in_inv3, dM_r, device)
                dM_cal, _ = s42.apply_spectral_reserve_calib(dM_m, xh, ha, M_in, ckpt["res_cal_fwd"])
                M_tgt_s1 = M_in + dM_cal
                w_pred = s42.synth_eo2ec_v4(xh, ha, ckpt, device, ages_tgt=None)["WaveEdit_v4_ZS"]
            else:
                dM_r = s7.predict_ridge(ckpt["m_rev_tr"], M_in_inv).reshape(N, 16, 45)
                dM_m = s42.d2.predict_resmlp_1hz(ckpt["resmlp_rev"], ckpt["mu_x_rev"], ckpt["sd_x_rev"], M_in_inv3, dM_r, device)
                M_tgt_s1 = M_in + dM_m
                w_pred = s42.synth_ec2eo_v4(xh, ha, ckpt, device)

            halves_we_stage1_shape[key] = (M_tgt_s1 - np.mean(M_tgt_s1, axis=(1, 2), keepdims=True)).reshape(N, 720)
            halves_we_wave_rep[key] = extract_all_representations(w_pred, ha)

    # Verify exact bridge to Step 47 / paired_change.py on clinical cohorts when not smoke
    if not smoke and tag in ("MDD", "ADHD", "PD", "SCZ"):
        p47 = RES_DIR / "step47_residual" / f"{tag}_blocks.npz"
        if p47.exists():
            with np.load(p47) as z47:
                np.testing.assert_allclose(halves_rep["EOa"]["welch165"], z47["EOa"][:, :165], atol=1e-6)
                np.testing.assert_allclose(halves_we_wave_rep["EOa"]["welch165"], z47["EOa_pred"][:, :165], atol=1e-3, rtol=1e-3)

    out_dirs: Dict[str, Any] = {}
    for src, dst in (("EO", "EC"), ("EC", "EO")):
        dkey = f"{src}_to_{dst}"
        # External training representations
        X_ext_shape = ext_rep[src]["M45_shape"]
        Y_ext_shape = ext_rep[dst]["M45_shape"]
        X_ext_w165 = ext_rep[src]["welch165"]
        Y_ext_w165 = ext_rep[dst]["welch165"]
        X_ext_bio = ext_rep[src]["bio14"]
        X_ext_cxi = ext_rep[src]["chan_xi"]
        Y_ext_cxi = ext_rep[dst]["chan_xi"]
        Y_ext_bio = ext_rep[dst]["bio14"]
        g_ext = ext_pool["cohort"]

        # Disjoint test halves
        Xa_shape, Xb_shape = halves_rep[src + "a"]["M45_shape"], halves_rep[src + "b"]["M45_shape"]
        Ya_shape, Yb_shape = halves_rep[dst + "a"]["M45_shape"], halves_rep[dst + "b"]["M45_shape"]
        X_halves_sh = np.stack([Xa_shape, Xb_shape])
        Y_halves_sh = np.stack([Ya_shape, Yb_shape])

        Xa_w, Xb_w = halves_rep[src + "a"]["welch165"], halves_rep[src + "b"]["welch165"]
        Ya_w, Yb_w = halves_rep[dst + "a"]["welch165"], halves_rep[dst + "b"]["welch165"]
        X_halves_w = np.stack([Xa_w, Xb_w])
        Y_halves_w = np.stack([Ya_w, Yb_w])

        Xa_bio, Xb_bio = halves_rep[src + "a"]["bio14"], halves_rep[src + "b"]["bio14"]
        X_halves_bio = np.stack([Xa_bio, Xb_bio])

        # Split-half reliability ceilings
        def _split_corr(U, V):
            uc, vc = U - U.mean(0), V - V.mean(0)
            return float(np.sum(uc * vc) / max(np.linalg.norm(uc) * np.linalg.norm(vc), 1e-12))

        ceil_shape_target = _split_corr(Ya_shape, Yb_shape)
        ceil_shape_change = _split_corr(Ya_shape - Xa_shape, Yb_shape - Xb_shape)
        ceil_w165_target = _split_corr(Ya_w, Yb_w)
        ceil_w165_change = _split_corr(Ya_w - Xa_w, Yb_w - Xb_w)

        # ---- REGIME A: STRICT ZERO-SHOT CROSS-COHORT (Trained ONLY on 3SRC_LOCO or DEV4) ----
        mean_y_ext_sh = np.broadcast_to(Y_ext_shape.mean(axis=0), (2, N, 720)).copy()
        delta_ext_sh = (Y_ext_shape - X_ext_shape).mean(axis=0)
        gms_ext_sh = X_halves_sh + delta_ext_sh[None, None, :]

        # M2: Ocular despike + external group shift (minus despike baseline shift)
        desp_sh = np.stack([halves_desp_rep[src + "a"]["M45_shape"], halves_desp_rep[src + "b"]["M45_shape"]])
        m2_zs_sh = desp_sh + delta_ext_sh[None, None, :]

        # M3: External univariate damping
        m3_zs_sh = np.stack([fit_predict_univariate_damping(X_ext_shape, Y_ext_shape, X_halves_sh[h]) for h in range(2)])

        # M4a: Analytic Parametric Xi-Alpha Forward Model (predict target f0, gamma, chi_c, b_c, A_c from Bio14 + chan_xi)
        mod_f0g = fit_cv_ridge_multi(X_ext_bio, Y_ext_bio[:, [4, 6]], g_ext)
        mod_chi = fit_cv_ridge_multi(np.hstack([X_ext_bio, X_ext_cxi[:, :, 0]]), Y_ext_cxi[:, :, 0], g_ext)
        mod_bc = fit_cv_ridge_multi(np.hstack([X_ext_bio, X_ext_cxi[:, :, 1]]), Y_ext_cxi[:, :, 1], g_ext)
        mod_ac = fit_cv_ridge_multi(np.hstack([X_ext_bio, X_ext_cxi[:, :, 2]]), Y_ext_cxi[:, :, 2], g_ext)
        m4a_zs_sh_list = []
        for h_idx, h_let in enumerate(("a", "b")):
            cxi_h = halves_rep[src + h_let]["chan_xi"]
            bio_h = X_halves_bio[h_idx]
            fg_hat = predict_ridge_multi(mod_f0g, bio_h)
            chi_hat = predict_ridge_multi(mod_chi, np.hstack([bio_h, cxi_h[:, :, 0]]))
            bc_hat = predict_ridge_multi(mod_bc, np.hstack([bio_h, cxi_h[:, :, 1]]))
            ac_hat = predict_ridge_multi(mod_ac, np.hstack([bio_h, cxi_h[:, :, 2]]))
            m4a_zs_sh_list.append(reconstruct_analytic_xialpha_shape(fg_hat[:, 0], fg_hat[:, 1], chi_hat, bc_hat, ac_hat))
        m4a_zs_sh = np.stack(m4a_zs_sh_list)

        # M4b: 14D Identifiable Biophysical State-Response Model (predicts delta_shape from ONLY 14 biophysical vars!)
        mod_bio_ext = fit_cv_ridge_multi(X_ext_bio, Y_ext_shape - X_ext_shape, g_ext)
        m4b_zs_sh = np.stack([X_halves_sh[h] + predict_ridge_multi(mod_bio_ext, X_halves_bio[h]) for h in range(2)])

        # M5: Full 720D Scale-Invariant Linear Ridge (same external training set!)
        mod_r_ext = fit_cv_ridge_multi(X_ext_shape, Y_ext_shape - X_ext_shape, g_ext)
        m5_zs_sh = np.stack([X_halves_sh[h] + predict_ridge_multi(mod_r_ext, X_halves_sh[h]) for h in range(2)])

        # M6: Nonlinear 2-Layer MLP (same external training set!)
        m6_zs_sh = np.stack([fit_predict_mlp(X_ext_shape, Y_ext_shape, X_halves_sh[h], SEED + 11) for h in range(2)])

        # M7a & M7b: WaveEdit-v4 Stage-1 pre-waveform spectral shape vs Full synthesized waveform shape
        m7a_zs_sh = np.stack([halves_we_stage1_shape[src + "a"], halves_we_stage1_shape[src + "b"]])
        m7b_zs_sh = np.stack([halves_we_wave_rep[src + "a"]["M45_shape"], halves_we_wave_rep[src + "b"]["M45_shape"]])

        zs_shape_scores = {
            name: score_cross_half_predictions(pred, X_halves_sh, Y_halves_sh, mean_y_ext_sh, gms_ext_sh)
            for name, pred in [
                ("M0_Null_TargetMean", mean_y_ext_sh),
                ("M1_Group_MeanShift", gms_ext_sh),
                ("M2_OcularDespike_MeanShift", m2_zs_sh),
                ("M3_Univariate_Damping", m3_zs_sh),
                ("M4a_Analytic_XiAlpha_Parametric", m4a_zs_sh),
                ("M4b_Biophysical_14D_Response", m4b_zs_sh),
                ("M5_ScaleInv_LinearRidge_720D", m5_zs_sh),
                ("M6_Nonlinear_MLP_720D", m6_zs_sh),
                ("M7a_WaveEdit_v4_Stage1_PreWave", m7a_zs_sh),
                ("M7b_WaveEdit_v4_FullWaveform", m7b_zs_sh),
            ]
        }

        # Also evaluate Welch-165 ZERO-SHOT external models to explain exact gap vs paired_change.py!
        # Compare: (i) Raw external Ridge on Welch-165 (includes cohort gain shrinkage + Hz IAF shrinkage),
        #          (ii) Gain-invariant external Ridge on Welch-165 (preserves individual global log80 offset),
        #          (iii) Biophysical 14D external response on Welch-165,
        #          (iv) WaveEdit-v4 FullWaveform on Welch-165!
        mean_y_ext_w = np.broadcast_to(Y_ext_w165.mean(axis=0), (2, N, 165)).copy()
        delta_ext_w = (Y_ext_w165 - X_ext_w165).mean(axis=0)
        gms_ext_w = X_halves_w + delta_ext_w[None, None, :]
        sd_ext_w = np.maximum(Y_ext_w165.std(axis=0), 1e-6)

        mod_w_raw_ext = fit_cv_ridge_multi(X_ext_w165, Y_ext_w165 - X_ext_w165, g_ext)
        m5_raw_ext_w = np.stack([X_halves_w[h] + predict_ridge_multi(mod_w_raw_ext, X_halves_w[h]) for h in range(2)])

        # Scale-invariant Welch-165 input (demean log80 per person)
        def _w165_inv(W):
            out = W.copy()
            g = out[:, :80].mean(axis=1, keepdims=True)
            out[:, :80] = out[:, :80] - g
            return out

        mod_w_inv_ext = fit_cv_ridge_multi(_w165_inv(X_ext_w165), Y_ext_w165 - X_ext_w165, g_ext)
        m5_inv_ext_w = np.stack([X_halves_w[h] + predict_ridge_multi(mod_w_inv_ext, _w165_inv(X_halves_w[h])) for h in range(2)])

        mod_w_bio_ext = fit_cv_ridge_multi(X_ext_bio, Y_ext_w165 - X_ext_w165, g_ext)
        m4_bio_ext_w = np.stack([X_halves_w[h] + predict_ridge_multi(mod_w_bio_ext, X_halves_bio[h]) for h in range(2)])

        m7_we_w = np.stack([halves_we_wave_rep[src + "a"]["welch165"], halves_we_wave_rep[src + "b"]["welch165"]])

        zs_w165_unscaled = {
            name: score_cross_half_predictions(pred, X_halves_w, Y_halves_w, mean_y_ext_w, gms_ext_w, feat_sd_ref=None)
            for name, pred in [
                ("M1_Group_MeanShift", gms_ext_w),
                ("M4b_Biophysical_14D", m4_bio_ext_w),
                ("M5a_ScaleInv_Ridge", m5_inv_ext_w),
                ("M5b_Raw_Unconstrained_Ridge", m5_raw_ext_w),
                ("M7b_WaveEdit_v4_FullWaveform", m7_we_w),
            ]
        }
        zs_w165_zscaled = {
            name: score_cross_half_predictions(pred, X_halves_w, Y_halves_w, mean_y_ext_w, gms_ext_w, feat_sd_ref=sd_ext_w)
            for name, pred in [
                ("M1_Group_MeanShift", gms_ext_w),
                ("M4b_Biophysical_14D", m4_bio_ext_w),
                ("M5a_ScaleInv_Ridge", m5_inv_ext_w),
                ("M5b_Raw_Unconstrained_Ridge", m5_raw_ext_w),
                ("M7b_WaveEdit_v4_FullWaveform", m7_we_w),
            ]
        }

        # ---- REGIME B: WITHIN-COHORT 5-FOLD PERSON-GROUPED CV (Exact Same Training Folds!) ----
        # Compare all models on 720D log-STFT shape AND Welch-165 (decomposed into global gain, 163D shape, 1D IAF!)
        cv_preds_sh = {
            k_m: np.zeros_like(X_halves_sh)
            for k_m in [
                "M0_Null_TargetMean",
                "M1_Group_MeanShift",
                "M3_Univariate_Damping",
                "M4b_Biophysical_14D",
                "M5_LinearRidge_720D",
                "M6_Nonlinear_MLP_720D",
                "M7a_WaveEdit_Stage1_Calib2P",
                "M7b_WaveEdit_FullWave_Calib2P",
            ]
        }
        cv_preds_w = {
            k_m: np.zeros_like(X_halves_w)
            for k_m in [
                "M0_Null_TargetMean",
                "M1_Group_MeanShift",
                "M4b_Biophysical_14D",
                "M5a_ScaleInv_Ridge_alpha1",
                "M5b_Raw_Ridge_alpha1_PairedChangeExact",
                "M7b_WaveEdit_FullWave_Calib2P",
            ]
        }

        for h in range(2):
            Y_tgt_other = Y_halves_sh[1 - h]  # disjoint target half!
            X_src_other = X_halves_sh[1 - h]
            X_src_cur = X_halves_sh[h]
            bio_cur = X_halves_bio[h]

            Yw_other = Y_halves_w[1 - h]
            Xw_other = X_halves_w[1 - h]
            Xw_cur = X_halves_w[h]

            for fi in range(5):
                tr = folds != fi
                te = folds == fi
                d_tr_sh = Y_tgt_other[tr] - X_src_other[tr]  # true disjoint change in train fold
                m_d_sh = d_tr_sh.mean(axis=0)

                cv_preds_sh["M0_Null_TargetMean"][h, te] = Y_tgt_other[tr].mean(axis=0)
                cv_preds_sh["M1_Group_MeanShift"][h, te] = X_src_cur[te] + m_d_sh
                cv_preds_sh["M3_Univariate_Damping"][h, te] = fit_predict_univariate_damping(
                    X_src_cur[tr], Y_tgt_other[tr], X_src_cur[te]
                )

                # Biophysical 14D response fitted on train fold
                mb = fit_cv_ridge_multi(bio_cur[tr], d_tr_sh, np.arange(int(tr.sum())), alphas=(0.1, 1.0, 10.0, 100.0))
                cv_preds_sh["M4b_Biophysical_14D"][h, te] = X_src_cur[te] + predict_ridge_multi(mb, bio_cur[te])

                # Full 720D Ridge fitted on train fold
                mr = fit_cv_ridge_multi(X_src_cur[tr], d_tr_sh, np.arange(int(tr.sum())), alphas=(0.1, 1.0, 10.0, 100.0))
                cv_preds_sh["M5_LinearRidge_720D"][h, te] = X_src_cur[te] + predict_ridge_multi(mr, X_src_cur[te])

                # Nonlinear MLP fitted on train fold
                cv_preds_sh["M6_Nonlinear_MLP_720D"][h, te] = fit_predict_mlp(
                    X_src_cur[tr], Y_tgt_other[tr], X_src_cur[te], SEED + 100 * h + fi
                )

                # 2-parameter (mean + scalar slope) calibration of WaveEdit Stage-1 and FullWaveform
                for mkey, we_arr in [
                    ("M7a_WaveEdit_Stage1_Calib2P", m7a_zs_sh),
                    ("M7b_WaveEdit_FullWave_Calib2P", m7b_zs_sh),
                ]:
                    u_tr = we_arr[h, tr] - X_src_cur[tr]
                    u_te = we_arr[h, te] - X_src_cur[te]
                    uc = u_tr - u_tr.mean(0)
                    vc = d_tr_sh - m_d_sh
                    sl = float(np.sum(uc * vc) / max(np.sum(uc * uc), 1e-12))
                    cv_preds_sh[mkey][h, te] = X_src_cur[te] + m_d_sh + sl * (u_te - u_tr.mean(0))

                # Welch-165 exact paired_change.py decomposition!
                dw_tr = Yw_other[tr] - Xw_other[tr]
                mw_d = dw_tr.mean(axis=0)
                cv_preds_w["M0_Null_TargetMean"][h, te] = Yw_other[tr].mean(axis=0)
                cv_preds_w["M1_Group_MeanShift"][h, te] = Xw_cur[te] + mw_d

                mb_w = fit_cv_ridge_multi(bio_cur[tr], dw_tr, np.arange(int(tr.sum())), alphas=(0.1, 1.0, 10.0, 100.0))
                cv_preds_w["M4b_Biophysical_14D"][h, te] = Xw_cur[te] + predict_ridge_multi(mb_w, bio_cur[te])

                # Exact paired_change.py alpha=1 Ridge on raw Welch-165 vs Scale-Invariant Welch-165
                for wkey, x_fn in [
                    ("M5b_Raw_Ridge_alpha1_PairedChangeExact", lambda a: a),
                    ("M5a_ScaleInv_Ridge_alpha1", _w165_inv),
                ]:
                    x_tr_f = x_fn(Xw_cur[tr])
                    x_te_f = x_fn(Xw_cur[te])
                    sx = np.where(x_tr_f.std(0) < 1e-8, 1.0, x_tr_f.std(0))
                    z_tr = (x_tr_f - x_tr_f.mean(0)) / sx / np.sqrt(x_tr_f.shape[1])
                    z_te = (x_te_f - x_tr_f.mean(0)) / sx / np.sqrt(x_tr_f.shape[1])
                    coef = linalg.solve(z_tr.T @ z_tr + np.eye(z_tr.shape[1]), z_tr.T @ (dw_tr - mw_d), assume_a="pos")
                    cv_preds_w[wkey][h, te] = Xw_cur[te] + mw_d + z_te @ coef

                uw_tr = m7_we_w[h, tr] - Xw_cur[tr]
                uw_te = m7_we_w[h, te] - Xw_cur[te]
                uc_w = uw_tr - uw_tr.mean(0)
                vc_w = dw_tr - mw_d
                sl_w = float(np.sum(uc_w * vc_w) / max(np.sum(uc_w * uc_w), 1e-12))
                cv_preds_w["M7b_WaveEdit_FullWave_Calib2P"][h, te] = Xw_cur[te] + mw_d + sl_w * (uw_te - uw_tr.mean(0))

        cv_shape_scores = {
            name: score_cross_half_predictions(
                pred, X_halves_sh, Y_halves_sh, cv_preds_sh["M0_Null_TargetMean"], cv_preds_sh["M1_Group_MeanShift"]
            )
            for name, pred in cv_preds_sh.items()
        }

        # Verify exact match of M5b_Raw_Ridge_alpha1_PairedChangeExact & M7b_WaveEdit_FullWave_Calib2P to paired_change.py!
        cv_w165_unscaled = {
            name: score_cross_half_predictions(
                pred, X_halves_w, Y_halves_w, cv_preds_w["M0_Null_TargetMean"], cv_preds_w["M1_Group_MeanShift"]
            )
            for name, pred in cv_preds_w.items()
        }
        # Subspace decomposition of Welch-165 MSE reduction (where did Raw Ridge's extra unscaled R2 come from?):
        # Subspace 1: Column 164 ONLY (discrete argmax iaf_hz, 1 column!)
        # Subspace 2: Global voltage offset (mean of log80, 1 degree of freedom!)
        # Subspace 3: Gain-invariant 163D spectral shape (demeaned log80 + rel80 + 4 gradients)
        def _subspace_r2_breakdown(pred_w):
            Y_ev = Y_halves_w[::-1]
            X_ev = X_halves_w[::-1]
            X_in_w = X_halves_w
            dt = Y_ev - X_ev
            dp = pred_w - X_in_w
            dm = cv_preds_w["M1_Group_MeanShift"] - X_in_w

            # Total SSE of mean shift
            sse_tot = float(np.sum((dt - dm) ** 2))
            # 1) Col 164 (IAF in Hz^2)
            iaf_gain = float(np.sum((dt[..., 164] - dm[..., 164]) ** 2) - np.sum((dt[..., 164] - dp[..., 164]) ** 2))
            # 2) Global mean of log80 (80 cols: 80 * (mean_diff)^2 by orthogonal projection!)
            dt_g = dt[..., :80].mean(axis=-1, keepdims=True)
            dp_g = dp[..., :80].mean(axis=-1, keepdims=True)
            dm_g = dm[..., :80].mean(axis=-1, keepdims=True)
            gain_80 = float(80.0 * (np.sum((dt_g - dm_g) ** 2) - np.sum((dt_g - dp_g) ** 2)))
            # 3) Remaining intrinsic spectral shape (demeaned log80 + cols 80..163)
            tot_gain = float(sse_tot - np.sum((dt - dp) ** 2))
            shape_gain = tot_gain - iaf_gain - gain_80
            return {
                "total_r2_change": round(tot_gain / max(sse_tot, 1e-12), 4),
                "from_col164_argmax_iaf_shrinkage": round(iaf_gain / max(sse_tot, 1e-12), 4),
                "from_global_log_voltage_shrinkage": round(gain_80 / max(sse_tot, 1e-12), 4),
                "from_intrinsic_163d_spectral_shape": round(shape_gain / max(sse_tot, 1e-12), 4),
                "col164_share_of_total_sse_pct": round(100.0 * float(np.sum((dt[..., 164] - dm[..., 164]) ** 2)) / max(sse_tot, 1e-12), 1),
            }

        w165_ridge_vs_we_autopsy = {
            k_m: _subspace_r2_breakdown(cv_preds_w[k_m])
            for k_m in [
                "M4b_Biophysical_14D",
                "M5a_ScaleInv_Ridge_alpha1",
                "M5b_Raw_Ridge_alpha1_PairedChangeExact",
                "M7b_WaveEdit_FullWave_Calib2P",
            ]
        }

        # ---- BLOCK 2A: Leave-One-Mechanism-Out & f0 Permutation on M4b_Biophysical_14D (Zero-Shot External) ----
        ablations_zs = {}
        for gname, drop_cols in BIO_MECHANISM_GROUPS.items():
            keep_c = [c for c in range(14) if c not in drop_cols]
            m_ab = fit_cv_ridge_multi(X_ext_bio[:, keep_c], Y_ext_shape - X_ext_shape, g_ext)
            p_ab = np.stack([X_halves_sh[h] + predict_ridge_multi(m_ab, X_halves_bio[h][:, keep_c]) for h in range(2)])
            sc_ab = score_cross_half_predictions(p_ab, X_halves_sh, Y_halves_sh, mean_y_ext_sh, gms_ext_sh)
            ablations_zs["drop_" + gname] = {
                **sc_ab,
                "delta_r2_change_vs_full14d": round(sc_ab["r2_change"] - zs_shape_scores["M4b_Biophysical_14D_Response"]["r2_change"], 4),
            }
        # Permute individual resonance frequency f0 across test subjects
        rng = np.random.default_rng(SEED + 77)
        perm_idx = rng.permutation(N)
        bio_perm_f0 = X_halves_bio.copy()
        bio_perm_f0[:, :, 4] = bio_perm_f0[:, perm_idx, 4]
        p_pf0 = np.stack([X_halves_sh[h] + predict_ridge_multi(mod_bio_ext, bio_perm_f0[h]) for h in range(2)])
        sc_pf0 = score_cross_half_predictions(p_pf0, X_halves_sh, Y_halves_sh, mean_y_ext_sh, gms_ext_sh)
        ablations_zs["permute_individual_f0"] = {
            **sc_pf0,
            "delta_r2_change_vs_full14d": round(sc_pf0["r2_change"] - zs_shape_scores["M4b_Biophysical_14D_Response"]["r2_change"], 4),
        }

        out_dirs[dkey] = {
            "n": N,
            "ceilings_split_half_r": {
                "shape720_target_r": round(ceil_shape_target, 4),
                "shape720_change_r": round(ceil_shape_change, 4),
                "welch165_target_r": round(ceil_w165_target, 4),
                "welch165_change_r": round(ceil_w165_change, 4),
            },
            "zero_shot_external_shape720": zs_shape_scores,
            "zero_shot_external_welch165_unscaled": zs_w165_unscaled,
            "zero_shot_external_welch165_zscaled": zs_w165_zscaled,
            "within_cohort_cv_shape720": cv_shape_scores,
            "within_cohort_cv_welch165_unscaled": cv_w165_unscaled,
            "welch165_ridge_autopsy": w165_ridge_vs_we_autopsy,
            "biophysical_14d_ablations_zeroshot": ablations_zs,
        }

    # ---- BLOCK 2B: Two Decisive Falsification Tests (on EO -> EC vs EC -> EO) ----
    # Test 1: Alpha-Blind EO -> EC Alpha Rebound!
    # Completely excise 7..14 Hz bins from EO M45_shape (keep ONLY 1..6 Hz & 15..45 Hz, demeaned over non-alpha bins!)
    def _non_alpha_feat(rep_d):
        m_na = rep_d["M45"][:, :, M_NON_ALPHA_45]  # (n, 16, 37)
        m_na_shape = (m_na - m_na.mean(axis=(1, 2), keepdims=True)).reshape(len(m_na), -1)
        # Non-alpha biophysical E/I scaffold ONLY: chi_p, b_p, chi_f, b_f, tbr_fc, tbr_po, beta_resid, ap_bb
        b_na = rep_d["bio14"][:, [0, 1, 2, 3, 8, 9, 10, 12]]
        return m_na_shape, b_na

    Xna_ext_sh, Bna_ext = _non_alpha_feat(ext_rep["EO"])
    # Target: unseen individual's EC posterior periodic alpha peak (dB) AND EC posterior gain-invariant alpha shape!
    Y_ec_per_ext = ext_rep["EC"]["post_per_alp_db"][:, None]
    m_alp_45 = (np.arange(1, 46) >= 8) & (np.arange(1, 46) <= 13)
    Y_ec_alp_sh_ext = ext_rep["EC"]["M45_shape"].reshape(-1, 16, 45)[:, IDX_O, :][:, :, m_alp_45].mean(axis=(1, 2))[:, None]

    mod_na_per = fit_cv_ridge_multi(Bna_ext, Y_ec_per_ext, ext_pool["cohort"])
    mod_full_per = fit_cv_ridge_multi(ext_rep["EO"]["bio14"], Y_ec_per_ext, ext_pool["cohort"])
    mod_na_alpsh = fit_cv_ridge_multi(Xna_ext_sh, Y_ec_alp_sh_ext, ext_pool["cohort"])
    mod_full_alpsh = fit_cv_ridge_multi(ext_rep["EO"]["M45_shape"], Y_ec_alp_sh_ext, ext_pool["cohort"])

    pred_na_per, pred_full_per, true_ec_per = [], [], []
    pred_na_sh, pred_full_sh, true_ec_sh = [], [], []
    for h_in, h_ev in (("a", "b"), ("b", "a")):
        xna_h, bna_h = _non_alpha_feat(halves_rep["EO" + h_in])
        pred_na_per.append(predict_ridge_multi(mod_na_per, bna_h)[:, 0])
        pred_full_per.append(predict_ridge_multi(mod_full_per, halves_rep["EO" + h_in]["bio14"])[:, 0])
        true_ec_per.append(halves_rep["EC" + h_ev]["post_per_alp_db"])

        pred_na_sh.append(predict_ridge_multi(mod_na_alpsh, xna_h)[:, 0])
        pred_full_sh.append(predict_ridge_multi(mod_full_alpsh, halves_rep["EO" + h_in]["M45_shape"])[:, 0])
        true_ec_sh.append(
            halves_rep["EC" + h_ev]["M45_shape"].reshape(-1, 16, 45)[:, IDX_O, :][:, :, m_alp_45].mean(axis=(1, 2))
        )

    def _corr_ci_boot(p_halves, t_halves, seed_b=2026):
        # Average across the two cross-half evaluations per person so each person is 1 independent unit!
        p_sub = 0.5 * (p_halves[0] + p_halves[1])
        t_sub = 0.5 * (t_halves[0] + t_halves[1])
        r_obs, p_val = stats.pearsonr(p_sub, t_sub)
        rng = np.random.default_rng(seed_b)
        boots = []
        for _ in range(2000 if not smoke else 200):
            ix = rng.integers(0, len(p_sub), len(p_sub))
            if np.std(p_sub[ix]) > 1e-9 and np.std(t_sub[ix]) > 1e-9:
                boots.append(float(np.corrcoef(p_sub[ix], t_sub[ix])[0, 1]))
        ci = np.percentile(boots, [2.5, 97.5]).tolist() if boots else [0.0, 0.0]
        return {"r": round(float(r_obs), 4), "ci95": [round(ci[0], 4), round(ci[1], 4)], "p_pearson": float(p_val)}

    alpha_blind_test = {
        "predict_EC_periodic_alpha_peak_dB": {
            "from_AlphaExcised_EO_8D_EI_scaffold": _corr_ci_boot(pred_na_per, true_ec_per, SEED + 1),
            "from_Full_EO_14D_Biophysical": _corr_ci_boot(pred_full_per, true_ec_per, SEED + 2),
            "EC_split_half_ceiling_r": round(
                float(stats.pearsonr(halves_rep["ECa"]["post_per_alp_db"], halves_rep["ECb"]["post_per_alp_db"])[0]), 4
            ),
        },
        "predict_EC_occipital_alpha_relative_shape": {
            "from_AlphaExcised_EO_1_6p5_U_14p5_45Hz": _corr_ci_boot(pred_na_sh, true_ec_sh, SEED + 3),
            "from_Full_EO_1_45Hz": _corr_ci_boot(pred_full_sh, true_ec_sh, SEED + 4),
        },
    }

    # Test 2: Hartoyo (2020) Overdamped Floor-Censoring Asymmetry!
    # Stratify subjects by whether EO Half A has an identifiable sub-damped alpha peak (subdamped_flag == 1)
    # AND evaluate ONLY on subjects whose target EC Half B genuinely has an alpha peak (>= 1.5 dB) so target IAF is well-defined!
    eo_has_pk = halves_rep["EOa"]["bio14"][:, 7] > 0.5
    ec_has_pk = halves_rep["ECb"]["bio14"][:, 7] > 0.5
    iaf_eo_a = halves_rep["EOa"]["bio14"][:, 4]
    iaf_we_ec_from_eoa = halves_we_wave_rep["EOa"]["bio14"][:, 4]
    iaf_ec_b = halves_rep["ECb"]["bio14"][:, 4]

    m_sub = eo_has_pk & ec_has_pk
    m_cen = (~eo_has_pk) & ec_has_pk
    hartoyo_floor_test = {
        "n_total": N,
        "n_ec_halfB_reliable_peak": int(ec_has_pk.sum()),
        "n_subdamped_partial_blockers": int(m_sub.sum()),
        "n_overdamped_floor_censored": int(m_cen.sum()),
        "subdamped_EOa_to_ECb_iapf_mae_hz": round(float(np.mean(np.abs(iaf_eo_a[m_sub] - iaf_ec_b[m_sub]))), 4) if m_sub.sum() >= 5 else None,
        "overdamped_EOa_to_ECb_iapf_mae_hz": round(float(np.mean(np.abs(iaf_eo_a[m_cen] - iaf_ec_b[m_cen]))), 4) if m_cen.sum() >= 5 else None,
        "subdamped_WaveEdit_iapf_r": round(float(stats.pearsonr(iaf_we_ec_from_eoa[m_sub], iaf_ec_b[m_sub])[0]), 4) if m_sub.sum() >= 8 else None,
        "overdamped_WaveEdit_iapf_r": round(float(stats.pearsonr(iaf_we_ec_from_eoa[m_cen], iaf_ec_b[m_cen])[0]), 4) if m_cen.sum() >= 8 else None,
        # Asymmetric periodic alpha change predictability: EC->EO (baseline amplitude directly observed) vs EO->EC (damped source)
        "ECa_peak_predicts_ECb_to_EOb_alpha_suppression_r": round(
            float(
                stats.pearsonr(
                    halves_rep["ECa"]["post_per_alp_db"],
                    halves_rep["EOb"]["post_per_alp_db"] - halves_rep["ECb"]["post_per_alp_db"],
                )[0]
            ),
            4,
        ),
        "EOa_peak_predicts_EOb_to_ECb_alpha_rebound_r": round(
            float(
                stats.pearsonr(
                    halves_rep["EOa"]["post_per_alp_db"],
                    halves_rep["ECb"]["post_per_alp_db"] - halves_rep["EOb"]["post_per_alp_db"],
                )[0]
            ),
            4,
        ),
        # Oldham-free TARGET state correlation: ECa peak -> EOb peak vs EOa peak -> ECb peak
        "ECa_peak_predicts_EOb_target_peak_r": round(
            float(stats.pearsonr(halves_rep["ECa"]["post_per_alp_db"], halves_rep["EOb"]["post_per_alp_db"])[0]), 4
        ),
        "EOa_peak_predicts_ECb_target_peak_r": round(
            float(stats.pearsonr(halves_rep["EOa"]["post_per_alp_db"], halves_rep["ECb"]["post_per_alp_db"])[0]), 4
        ),
    }
    if m_sub.sum() >= 5 and m_cen.sum() >= 5:
        u_stat, p_mw = stats.mannwhitneyu(
            np.abs(iaf_eo_a[m_cen] - iaf_ec_b[m_cen]),
            np.abs(iaf_eo_a[m_sub] - iaf_ec_b[m_sub]),
            alternative="two-sided",
        )
        hartoyo_floor_test["mannwhitney_p_overdamped_vs_subdamped_iapf_err"] = float(p_mw)

    print(f"  [{tag}] Done in {time.time() - t0:.1f}s", flush=True)
    return {
        "directions": out_dirs,
        "alpha_blind_cross_frequency_test": alpha_blind_test,
        "hartoyo_floor_censoring_test": hartoyo_floor_test,
    }


# ---------------------------------------------------------------------------
# 5. Block 3: Age- & Ocular-Controlled Secondary Disease Mechanisms (ADHD & MDD)
# ---------------------------------------------------------------------------

def nested_cv_probs(X_dict: Dict[str, np.ndarray], y: np.ndarray, folds: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    """Person-fold outer CV with inner 3-fold C selection for balanced L2 LogisticRegression."""
    c_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    out = {k: np.zeros(len(y), dtype=np.float64) for k in X_dict}
    for fi in range(5):
        tr = np.flatnonzero(folds != fi)
        te = np.flatnonzero(folds == fi)
        if len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        skf = StratifiedKFold(n_splits=min(3, int(np.bincount(y[tr]).min())), shuffle=True, random_state=seed + 17 * fi)
        splits = list(skf.split(tr, y[tr]))
        for k, X in X_dict.items():
            best_c, best_auc = 0.01, -1.0
            for c_val in c_grid:
                oof_in = np.zeros(len(tr), dtype=np.float64)
                for itr, iva in splits:
                    gi_tr, gi_va = tr[itr], tr[iva]
                    mu = X[gi_tr].mean(0)
                    sd = np.maximum(X[gi_tr].std(0), 1e-6)
                    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
                    clf.fit((X[gi_tr] - mu) / sd, y[gi_tr])
                    oof_in[iva] = clf.predict_proba((X[gi_va] - mu) / sd)[:, 1]
                sc = float(roc_auc_score(y[tr], oof_in))
                if sc > best_auc:
                    best_auc, best_c = sc, c_val
            mu_f = X[tr].mean(0)
            sd_f = np.maximum(X[tr].std(0), 1e-6)
            clf_f = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
            clf_f.fit((X[tr] - mu_f) / sd_f, y[tr])
            out[k][te] = clf_f.predict_proba((X[te] - mu_f) / sd_f)[:, 1]
    return out


def paired_auc_boot(y: np.ndarray, probs: Dict[str, np.ndarray], pairs: Dict[str, Tuple[str, str]], n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    aucs = {k: round(float(roc_auc_score(y, p)), 4) for k, p in probs.items()}
    ctrs = {}
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    b_idx = [np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)] for _ in range(n_boot)]
    for cname, (ka, kb) in pairs.items():
        d0 = float(roc_auc_score(y, probs[ka]) - roc_auc_score(y, probs[kb]))
        draws = np.array([roc_auc_score(y[ix], probs[ka][ix]) - roc_auc_score(y[ix], probs[kb][ix]) for ix in b_idx])
        tail = min(int(np.sum(draws <= 0)), int(np.sum(draws >= 0)))
        p2 = min(1.0, 2.0 * (tail + 1.0) / (len(draws) + 1.0))
        ctrs[cname] = {
            "delta_auroc": round(d0, 4),
            "ci95": [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)],
            "p_boot": round(float(p2), 4),
        }
    return {"auroc": aucs, "contrasts": ctrs}


def greedy_age_match_1to1(y: np.ndarray, age: np.ndarray, caliper_yr: float = 2.5) -> np.ndarray:
    """Deterministic greedy 1:1 nearest-neighbor age matching without replacement within caliper_yr."""
    valid = np.isfinite(age) & (age > 0)
    pos = np.flatnonzero(valid & (y == 1))
    neg = np.flatnonzero(valid & (y == 0))
    # Sort smaller group by age
    used_pos = set()
    used_neg = set()
    # Build all pairs within caliper sorted by |d_age|
    cand = []
    for ip in pos:
        for jn in neg:
            da = abs(float(age[ip] - age[jn]))
            if da <= caliper_yr:
                cand.append((da, int(ip), int(jn)))
    cand.sort(key=lambda t: (t[0], t[1], t[2]))
    keep = np.zeros(len(y), dtype=bool)
    for da, ip, jn in cand:
        if ip not in used_pos and jn not in used_neg:
            used_pos.add(ip)
            used_neg.add(jn)
            keep[ip] = True
            keep[jn] = True
    return keep


def extract_no_ocular_features(X_ep: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Re-CAR on the 12 non-ocular channels (dropping Fp1, Fp2, F7, F8) and extract log+rel Welch + SPD tangent."""
    keep_ch = [c for c in range(16) if c not in IDX_ANT_OC]  # 12 channels
    N = X_ep.shape[0]
    feats = []
    covs = np.zeros((N, 12, 12), dtype=np.float64)
    df = float(FREQS_W[1] - FREQS_W[0])
    b_masks = [(FREQS_W >= f0) & (FREQS_W <= f1) for _, f0, f1 in s7.BANDS]
    for i in range(N):
        L = int(lengths[i])
        ep = X_ep[i, :L][:, keep_ch, :].astype(np.float64)
        ep = ep - ep.mean(axis=1, keepdims=True)
        _, psd_ep = signal.welch(ep, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
        psd = psd_ep.mean(axis=0)
        bp = np.stack([np.maximum(np.sum(psd[:, bm], axis=-1) * df, 1e-12) for bm in b_masks], axis=-1)
        tp = np.maximum(np.sum(psd[:, M_1_45], axis=-1, keepdims=True) * df, 1e-12)
        feats.append(np.concatenate([np.log10(bp).ravel(), (bp / tp).ravel()]))
        X_cat = ep.transpose(1, 0, 2).reshape(12, L * 800)
        X_cat = X_cat - X_cat.mean(axis=1, keepdims=True)
        c_mat = (X_cat @ X_cat.T) / max(X_cat.shape[1] - 1, 1)
        tr_c = max(float(np.trace(c_mat)), 1e-12)
        covs[i] = 0.98 * (c_mat / tr_c) + 0.02 * (np.eye(12) / 12.0)
    # General C x C SPD log-Euclidean tangent space around (I_12 / 12)
    iu, ju = np.triu_indices(12)
    w_off = np.where(iu == ju, 1.0, np.sqrt(2.0))
    tan12 = np.zeros((N, len(iu)), dtype=np.float64)
    for i in range(N):
        ev, evec = linalg.eigh(12.0 * covs[i])
        lmat = (evec * np.log(np.maximum(ev, 1e-10))[None, :]) @ evec.T
        tan12[i] = lmat[iu, ju] * w_off
    return np.hstack([np.vstack(feats), tan12])


def run_secondary_disease_mechanisms(eval_sets: Dict[str, Any], loco3_pool: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    n_boot = 200 if smoke else 2000
    res_sec: Dict[str, Any] = {}
    extract_no_ocular_features_cached = {
        st: extract_no_ocular_features(loco3_pool[st], loco3_pool["k"]) for st in ("EC", "EO")
    }

    for tag in ("ADHD", "MDD"):
        ds = eval_sets[tag]
        y, age, folds, k = ds["y"], ds["age"], ds["fold"], ds["k"]
        valid_age = np.isfinite(age) & (age > 0)
        age_pat = age[valid_age & (y == 1)]
        age_hc = age[valid_age & (y == 0)]
        age_auc = float(roc_auc_score(y[valid_age], -age[valid_age]))
        age_auc = max(age_auc, 1.0 - age_auc)

        # Extract full-duration & half-duration representations + 12-channel No-Ocular representations
        rep_ec = extract_all_representations(ds["X_ec"], k)
        rep_eo = extract_all_representations(ds["X_eo"], k)
        xa_ec, ha, xb_ec, _ = s43.slice_halves(ds["X_ec"], k)
        xa_eo, _, xb_eo, _ = s43.slice_halves(ds["X_eo"], k)
        rep_eca = extract_all_representations(xa_ec[:, : int(ha.max())], ha)
        rep_ecb = extract_all_representations(xb_ec[:, : int(ha.max())], ha)
        rep_eoa = extract_all_representations(xa_eo[:, : int(ha.max())], ha)
        rep_eob = extract_all_representations(xb_eo[:, : int(ha.max())], ha)

        nooc_ec = extract_no_ocular_features(ds["X_ec"], k)
        nooc_eo = extract_no_ocular_features(ds["X_eo"], k)
        nooc_eca = extract_no_ocular_features(xa_ec[:, : int(ha.max())], ha)
        nooc_ecb = extract_no_ocular_features(xb_ec[:, : int(ha.max())], ha)
        nooc_eoa = extract_no_ocular_features(xa_eo[:, : int(ha.max())], ha)
        nooc_eob = extract_no_ocular_features(xb_eo[:, : int(ha.max())], ha)

        # Age basis [age, age^2]
        age_fill = np.where(valid_age, age, np.nanmedian(age))
        az = (age_fill - np.mean(age_fill)) / max(np.std(age_fill), 1e-6)
        A_cov = np.column_stack([az, az ** 2])

        # Feature blocks for physiological mechanism localization
        # 1) Full Welch+SPD, 2) No-Ocular 12ch Welch+SPD, 3) Stationary Periodic Alpha (height + IAPF),
        # 4) Alpha Burst Wax-and-Wane Dynamics (5D), 5) Broadband Aperiodic 1/f + Theta/Beta E/I (7D),
        # 6) Pure Trace-Normalized Spatial Covariance Geometry (136D)
        blocks_ec = {
            "Age_Only": A_cov,
            "Full16ch_WelchSPD_EC": np.hstack([rep_ec["welch165"], rep_ec["spd_tan136"]]),
            "Full16ch_WelchSPD_EO": np.hstack([rep_eo["welch165"], rep_eo["spd_tan136"]]),
            "Age_plus_NoOcular12ch_EC": np.hstack([A_cov, nooc_ec]),
            "Age_plus_NoOcular12ch_EO": np.hstack([A_cov, nooc_eo]),
            "NoOcular12ch_EC": nooc_ec,
            "NoOcular12ch_EO": nooc_eo,
            "NoOcular12ch_Sustained2xEC": 0.5 * (nooc_eca + nooc_ecb),
            "NoOcular12ch_Sustained2xEO": 0.5 * (nooc_eoa + nooc_eob),
            "NoOcular12ch_RealDual_AB": 0.5 * (nooc_eca + nooc_eob),
            # Component mechanism isolation (all evaluated both raw and in 1:1 age-matched cohort!)
            "Comp_StationaryAlpha_EC": rep_ec["bio14"][:, [4, 5, 6]],
            "Comp_StationaryAlpha_EO": rep_eo["bio14"][:, [4, 5, 6]],
            "Comp_AlphaBurstDynamics_EC": rep_ec["burst5"],
            "Comp_AlphaBurstDynamics_EO": rep_eo["burst5"],
            "Comp_Aperiodic_EI_TBR_EC": rep_ec["bio14"][:, [0, 1, 2, 3, 8, 9, 10]],
            "Comp_Aperiodic_EI_TBR_EO": rep_eo["bio14"][:, [0, 1, 2, 3, 8, 9, 10]],
            "Comp_SpatialCovNorm_EC": rep_ec["spd_tan136"],
            "Comp_SpatialCovNorm_EO": rep_eo["spd_tan136"],
        }

        pairs_check = {
            "Full16ch_EO_minus_EC": ("Full16ch_WelchSPD_EO", "Full16ch_WelchSPD_EC"),
            "NoOcular12ch_EO_minus_EC": ("NoOcular12ch_EO", "NoOcular12ch_EC"),
            "AgePlusNoOcular_EO_minus_EC": ("Age_plus_NoOcular12ch_EO", "Age_plus_NoOcular12ch_EC"),
            "AgePlusNoOcular_EC_over_Age": ("Age_plus_NoOcular12ch_EC", "Age_Only"),
            "AgePlusNoOcular_EO_over_Age": ("Age_plus_NoOcular12ch_EO", "Age_Only"),
            "NoOcular_Dual_minus_2xEC": ("NoOcular12ch_RealDual_AB", "NoOcular12ch_Sustained2xEC"),
            "NoOcular_Dual_minus_2xEO": ("NoOcular12ch_RealDual_AB", "NoOcular12ch_Sustained2xEO"),
            "Comp_StationaryAlpha_EO_minus_EC": ("Comp_StationaryAlpha_EO", "Comp_StationaryAlpha_EC"),
            "Comp_AlphaBurst_EO_minus_EC": ("Comp_AlphaBurstDynamics_EO", "Comp_AlphaBurstDynamics_EC"),
            "Comp_AperiodicEI_EO_minus_EC": ("Comp_Aperiodic_EI_TBR_EO", "Comp_Aperiodic_EI_TBR_EC"),
            "Comp_SpatialCov_EO_minus_EC": ("Comp_SpatialCovNorm_EO", "Comp_SpatialCovNorm_EC"),
        }

        probs_all = nested_cv_probs(blocks_ec, y, folds, SEED + (10 if tag == "ADHD" else 20))
        # Also branch-averaged probability fusion for NoOcular Sustained vs Dual
        probs_branch = nested_cv_probs(
            {"eca": nooc_eca, "ecb": nooc_ecb, "eoa": nooc_eoa, "eob": nooc_eob}, y, folds, SEED + 33
        )
        probs_all["NoOcular_ProbFuse_2xEC"] = 0.5 * (probs_branch["eca"] + probs_branch["ecb"])
        probs_all["NoOcular_ProbFuse_2xEO"] = 0.5 * (probs_branch["eoa"] + probs_branch["eob"])
        probs_all["NoOcular_ProbFuse_DualAB"] = 0.5 * (probs_branch["eca"] + probs_branch["eob"])
        pairs_check["NoOcular_ProbFuse_Dual_minus_2xEC"] = ("NoOcular_ProbFuse_DualAB", "NoOcular_ProbFuse_2xEC")
        pairs_check["NoOcular_ProbFuse_Dual_minus_2xEO"] = ("NoOcular_ProbFuse_DualAB", "NoOcular_ProbFuse_2xEO")

        # Cross-fitted symmetric Ridge residual test on NoOcular12ch (EC->EO for ADHD, EO->EC for MDD, plus reverse!)
        def _build_nooc_residual_arms(sub_mask: np.ndarray, f_arr: np.ndarray, include_age: bool):
            eca_s, ecb_s = nooc_eca[sub_mask], nooc_ecb[sub_mask]
            eoa_s, eob_s = nooc_eoa[sub_mask], nooc_eob[sub_mask]
            ac_s = A_cov[sub_mask]
            arms_r = {}
            for s_name, A_mat, B_same, T_cross in [
                ("EC_to_EO", eca_s, ecb_s, eob_s),
                ("EO_to_EC", eoa_s, eob_s, ecb_s),
            ]:
                P_cross = np.zeros_like(T_cross)
                P_same = np.zeros_like(B_same)
                # Strict out-of-fold / inner-fold free prediction: fit Ridge on outer train fold ONLY!
                # Wait: to prevent ANY leakage into outer test fold when nested_cv_probs fits classifier on train fold,
                # fit Ridge via 4-fold cross-fitting inside each outer fold, or use external 3SRC_LOCO NoOcular Ridge!
                # Using external 3SRC_LOCO NoOcular Ridge guarantees ZERO target-cohort leakage across all folds!
                src_st, dst_st = s_name.split("_to_")
                X_3s = extract_no_ocular_features_cached[src_st]
                Y_3s = extract_no_ocular_features_cached[dst_st]
                sx = np.where(X_3s.std(0) < 1e-8, 1.0, X_3s.std(0))
                z_3s = (X_3s - X_3s.mean(0)) / sx / np.sqrt(X_3s.shape[1])
                w_3s = linalg.solve(z_3s.T @ z_3s + np.eye(z_3s.shape[1]), z_3s.T @ (Y_3s - Y_3s.mean(0)), assume_a="pos")
                P_cross = Y_3s.mean(0) + ((A_mat - X_3s.mean(0)) / sx / np.sqrt(X_3s.shape[1])) @ w_3s
                S_res = B_same - A_mat
                R_res = T_cross - P_cross
                base_x = np.hstack([ac_s, A_mat, P_cross]) if include_age else np.hstack([A_mat, P_cross])
                arms_r[f"Res_{s_name}_PredBase"] = base_x
                arms_r[f"Res_{s_name}_PlusSame"] = np.hstack([base_x, S_res])
                arms_r[f"Res_{s_name}_PlusCross"] = np.hstack([base_x, R_res])
            return arms_r

        res_arms_full = _build_nooc_residual_arms(np.ones(len(y), dtype=bool), folds, include_age=True)
        probs_res_full = nested_cv_probs(res_arms_full, y, folds, SEED + 44)
        probs_all.update(probs_res_full)
        for s_name in ("EC_to_EO", "EO_to_EC"):
            pairs_check[f"NoOcularAge_Res_{s_name}_Cross_minus_Same"] = (f"Res_{s_name}_PlusCross", f"Res_{s_name}_PlusSame")
            pairs_check[f"NoOcularAge_Res_{s_name}_Cross_minus_Base"] = (f"Res_{s_name}_PlusCross", f"Res_{s_name}_PredBase")

        full_sample_eval = paired_auc_boot(y, probs_all, pairs_check, n_boot, SEED + 101)

        # Strict 1:1 Nearest-Neighbor Age-Matched Cohort (eliminates age distribution mismatch completely!)
        m_match = greedy_age_match_1to1(y, age, caliper_yr=2.5)
        matched_eval = None
        if int(m_match.sum()) >= 30 and len(np.unique(y[m_match])) == 2:
            ym = y[m_match]
            am = age[m_match]
            # Re-create balanced 5 folds on matched subset
            skf_m = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 77)
            fm = np.zeros(len(ym), dtype=int)
            for fi, (_, te) in enumerate(skf_m.split(np.zeros(len(ym)), ym)):
                fm[te] = fi
            blocks_m = {k_b: v_b[m_match] for k_b, v_b in blocks_ec.items()}
            probs_m = nested_cv_probs(blocks_m, ym, fm, SEED + 55)
            pb_m = nested_cv_probs(
                {k_b: v_b[m_match] for k_b, v_b in {"eca": nooc_eca, "ecb": nooc_ecb, "eoa": nooc_eoa, "eob": nooc_eob}.items()},
                ym, fm, SEED + 66,
            )
            probs_m["NoOcular_ProbFuse_2xEC"] = 0.5 * (pb_m["eca"] + pb_m["ecb"])
            probs_m["NoOcular_ProbFuse_2xEO"] = 0.5 * (pb_m["eoa"] + pb_m["eob"])
            probs_m["NoOcular_ProbFuse_DualAB"] = 0.5 * (pb_m["eca"] + pb_m["eob"])
            res_arms_m = _build_nooc_residual_arms(m_match, fm, include_age=False)
            probs_m.update(nested_cv_probs(res_arms_m, ym, fm, SEED + 88))
            matched_eval = {
                "n_matched": int(m_match.sum()),
                "n_cases": int(ym.sum()),
                "n_controls": int(len(ym) - ym.sum()),
                "age_case_mean_sd": [round(float(am[ym == 1].mean()), 2), round(float(am[ym == 1].std()), 2)],
                "age_hc_mean_sd": [round(float(am[ym == 0].mean()), 2), round(float(am[ym == 0].std()), 2)],
                "age_only_auroc_after_matching": round(
                    max(float(roc_auc_score(ym, am)), 1.0 - float(roc_auc_score(ym, am))), 4
                ),
                "age_mw_p": round(float(stats.mannwhitneyu(am[ym == 1], am[ym == 0]).pvalue), 4),
                **paired_auc_boot(ym, probs_m, pairs_check, n_boot, SEED + 202),
            }

        res_sec[tag] = {
            "n_total": len(y),
            "n_valid_age": int(valid_age.sum()),
            "age_case_mean_sd": [round(float(age_pat.mean()), 2), round(float(age_pat.std()), 2)],
            "age_hc_mean_sd": [round(float(age_hc.mean()), 2), round(float(age_hc.std()), 2)],
            "age_alone_auroc": round(age_auc, 4),
            "age_mw_p": float(stats.mannwhitneyu(age_pat, age_hc).pvalue),
            "n_pediatric_under18_cases_vs_hc": [
                int(np.sum(valid_age & (y == 1) & (age < 18.0))),
                int(np.sum(valid_age & (y == 0) & (age < 18.0))),
            ],
            "full_sample": full_sample_eval,
            "strict_1to1_age_matched_caliper2p5yr": matched_eval,
        }

    return res_sec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)
    device = torch.device("cpu")
    # Quick exactness assertion for _fast_siegel_aper vs scipy.stats.siegelslopes
    _rng_chk = np.random.default_rng(0)
    _v_chk = _rng_chk.standard_normal(_N_AP)
    _s1, _i1 = _fast_siegel_aper(_v_chk)
    _r2 = stats.siegelslopes(_v_chk, LOG_F_APER_W)
    assert abs(_s1 - float(_r2.slope)) < 1e-12 and abs(_i1 - float(_r2.intercept)) < 1e-12

    dev4_pool, dev4_rep, loco3_pool, loco3_rep, eval_sets = load_source_and_eval_pools(args.smoke, device)

    ladder_results = {}
    for tag in ("EXT5", "MDD", "ADHD", "PD", "SCZ"):
        ds = eval_sets[tag]
        is_3src = ds["ext_pool_name"] == "3SRC_LOCO"
        ladder_results[tag] = run_mechanistic_ladder_for_dataset(
            tag,
            ds,
            loco3_pool if is_3src else dev4_pool,
            loco3_rep if is_3src else dev4_rep,
            device,
            args.smoke,
        )

    print("[Block 3] Running age-controlled & ocular-controlled ADHD / MDD mechanism audit...", flush=True)
    disease_mech = run_secondary_disease_mechanisms(eval_sets, loco3_pool, args.smoke)

    summary = {
        "protocol": "step48_mechanistic_predictability_audit_20261213",
        "smoke": bool(args.smoke),
        "seed": SEED,
        "bio14_feature_names": BIO14_NAMES,
        "bio_mechanism_groups": BIO_MECHANISM_GROUPS,
        "datasets": ladder_results,
        "secondary_disease_mechanisms": disease_mech,
        "elapsed_s": round(time.time() - t_start, 2),
    }

    out_file = OUT_DIR / ("step48_summary_smoke.json" if args.smoke else "step48_summary.json")
    tmp_file = out_file.with_suffix(".tmp")
    tmp_file.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    tmp_file.replace(out_file)
    print(f"[PASS] Wrote {out_file} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
