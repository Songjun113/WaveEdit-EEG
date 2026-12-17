#!/usr/bin/env python3
"""
Step 51: Atomic Verification Suite Part 1 (Q3, Q4, Q5-Q6, Q8, Q9).

Contract: spec/plans/eeg_waveform_editing/q1_q10_atomic_verification_contract_20261214.md

Blocks (`--only` comma-separated: b1,b2,b3,b4 or all):
  b1 [T1-1 | Q4]: Disease x Eye-State random-intercept mixed-effects interaction (controlling age & signal
      quality, with disjoint Half A / Half B replication) + 1:1 source-baseline-matched 3SRC_HC healthy-operator
      residual deviation across 6 paired clinical cohorts:
      PD (ds003490 n=49), SCZ (ASEEG n=97), 1:1 MDD (TDBRAIN n=314), 1:1 adult ADHD (TDBRAIN n=208),
      ds003478 paired MDD (n=102, age-matched 19.0 vs 19.0y), Mumtaz deduped paired MDD (n=47; 3-state EC/EO/TASK n=44).
  b2 [T1-2 | Q5-Q6]:
      (2A) External true-EO iso-recall calibration (Recall=0.60..0.90) evaluating p_spec vs p_ocular vs M4
           on verified closed-eyes dementia ds004504 (n=88) and external closed-eyes clinical cohorts
           MODMA (49 MDD), MHRC (82 SCZ), RePOD (28 SCZ) (window FPR, 16s/32s exclusion, disease AUROC preservation).
      (2B) Equal-trigger-rate / equal-weight random gate control (50 draws) on ds004504 FTD AUROC & AD exclusion.
      (2C) Fp1/Fp2-masked vulnerability (unmodified M4 vs p_spec fallback vs DEV4-fitted 14-ch M4_NoFp)
           + 25-45 Hz EMG & 4-7 Hz tremor-band / kurtosis quartile stratification across EXT5, ds004504, ds004584 (PD).
  b3 [T1-3 | Q4 & Q8]:
      (3A) State-Invariance vs Pathology-Preservation Pareto frontier (editing strength lambda in {0,0.25,0.5,0.75,1})
           for WaveEdit-v4 vs M5_ZeroFIR / M4b_ZeroFIR across PD, SCZ, 1:1 MDD, 1:1 ADHD, ds003478.
      (3B) Definitive 10-model (3 trad + 5 frozen FMs + 2 CNNs) 3-Way Attribution on SCZ (n=97) and PD (n=49):
           Locked target-trained probe vs Retrained same-arm probe vs Deleted-residual forensics
           (R = CAR(X_raw) - X_v4 standalone disease AUROC, band-pass R_delta/theta/alpha/betagamma,
            progressive add-back X_v4 + alpha*R, and non-alpha selective add-back X_v4 + R_nonalpha).
  b4 [T2-1 & T2-2 | Q3 & Q9]:
      (4A) Hartoyo overdamped cutoff vs SNR, broadband power, and split-half reliability partial-regression control
           on EXT5 (260), 1:1 MDD (314), 1:1 ADHD (208).
      (4B) Clinical duration Edit-vs-Discard decision threshold curves (EXT5 mixed streams 8s/16s/32s x EO frac 25/50/75%
           & PsyEEG 999 stratified outpatient archive 8s/16s/32s/48s/64s/full with retention + MAE + TOST +/-0.5 yr).

Zero writes to /data0, spec/decisions.md, or locked checkpoints. Zero PII exported.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import linalg, signal, stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
EXT_CACHE = RES_DIR / "ext_clinical_cache"
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
MUMTAZ_CSV = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/mumtaz/records.csv")
OUT_JSON = RES_DIR / "step51_q4_q6_q8_q9_audit.json"
OUT_SMOKE_JSON = RES_DIR / "step51_q4_q6_q8_q9_audit_smoke.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step17_psyeeg_9284_hospital_deployment as s17
import step24_xyz_stage1_sota_audit as s24
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step25b_xyz_stage2_psyeeg_and_scaling_curve as s25b
import step27_astra_audit_remediation_plan_b as s27
import step32_cross_disease_eo_ec_reactivity_atlas as s32
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step48_mechanistic_predictability_audit as s48
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50

SEED = 20261214
SEED_HOSP = 20261204
FS = 200.0
SOS_DELTA = signal.butter(4, [0.5, 4.0], btype="bandpass", fs=FS, output="sos")
SOS_THETA = signal.butter(4, [4.0, 8.0], btype="bandpass", fs=FS, output="sos")
SOS_ALPHA = signal.butter(4, [8.0, 13.0], btype="bandpass", fs=FS, output="sos")
SOS_BETAGAMMA = signal.butter(4, [13.0, 45.0], btype="bandpass", fs=FS, output="sos")
SOS_NONALPHA_LOW = signal.butter(4, [0.5, 7.5], btype="bandpass", fs=FS, output="sos")
SOS_NONALPHA_HIGH = signal.butter(4, [13.5, 45.0], btype="bandpass", fs=FS, output="sos")
SOS_BLINK_4 = signal.butter(4, [0.5, 5.0], btype="bandpass", fs=FS, output="sos")
SOS_EMG_4 = signal.butter(4, [20.0, 45.0], btype="bandpass", fs=FS, output="sos")
OCC_IDX = [6, 7, 8, 9, 14, 15]  # P3, P4, O1, O2, P7, P8
ALL10_MODELS = s50.ALL10_MODELS
BACKBONES_8 = s50.BACKBONES_8


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_8ep_from_continuous(arr_16_t: np.ndarray, max_ep: int = 8) -> Tuple[np.ndarray, int]:
    """Slice a continuous (16, T) 200 Hz array into up to max_ep non-overlapping 4s (800-sample) CAR windows."""
    arr = np.asarray(arr_16_t, dtype=np.float32)
    T = arr.shape[-1]
    n_tot = T // 800
    wins = []
    for k in range(n_tot):
        w = arr[:, k * 800 : (k + 1) * 800]
        if not np.all(np.isfinite(w)):
            continue
        w = w - w.mean(axis=0, keepdims=True)
        sd = float(np.std(w))
        if sd < 1e-6 or sd > 1e5:
            continue
        wins.append(w)
    out = np.zeros((max_ep, 16, 800), dtype=np.float32)
    if len(wins) == 0:
        return out, 0
    arr_w = np.stack(wins, axis=0)
    sel = s49._select_uniform_windows(arr_w, max_ep)
    L = int(len(sel))
    out[:L] = sel
    return out, L


def load_mumtaz_clean_paired() -> Dict[str, Any]:
    """Load deduplicated Mumtaz MDD/HC cohort with paired EC/EO (and 3-state EC/EO/TASK subset)."""
    df = pd.read_csv(MUMTAZ_CSV)
    df = df[df["overlap_status"] != "known_duplicate_subject"].copy()
    by_sub: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        sid = str(row["split_group_id"])
        ctx = str(row["context"])
        lbl = int(row["label"])
        sp = str(row["signal_path"])
        if sid not in by_sub:
            by_sub[sid] = {"label": lbl}
        by_sub[sid][ctx] = sp

    sids_pair = sorted([s for s, d in by_sub.items() if "EC" in d and "EO" in d])
    X_ec_l, l_ec_l, X_eo_l, l_eo_l, y_l, has_task_l, X_tk_l, l_tk_l = [], [], [], [], [], [], [], []
    for sid in sids_pair:
        d = by_sub[sid]
        z_ec = np.load(d["EC"], allow_pickle=True)
        z_eo = np.load(d["EO"], allow_pickle=True)
        wec, lec = _extract_8ep_from_continuous(z_ec["eeg_physical"] if "eeg_physical" in z_ec.files else z_ec["eeg"])
        weo, leo = _extract_8ep_from_continuous(z_eo["eeg_physical"] if "eeg_physical" in z_eo.files else z_eo["eeg"])
        if lec < 4 or leo < 4:
            continue
        wtk = np.zeros((8, 16, 800), dtype=np.float32)
        ltk = 0
        if "TASK" in d and os.path.exists(d["TASK"]):
            z_tk = np.load(d["TASK"], allow_pickle=True)
            wtk, ltk = _extract_8ep_from_continuous(z_tk["eeg_physical"] if "eeg_physical" in z_tk.files else z_tk["eeg"])
        X_ec_l.append(wec)
        l_ec_l.append(lec)
        X_eo_l.append(weo)
        l_eo_l.append(leo)
        y_l.append(int(d["label"]))
        has_task_l.append(bool(ltk >= 4))
        X_tk_l.append(wtk)
        l_tk_l.append(ltk)

    return {
        "X_ec": np.stack(X_ec_l, axis=0),
        "l_ec": np.asarray(l_ec_l, dtype=int),
        "X_eo": np.stack(X_eo_l, axis=0),
        "l_eo": np.asarray(l_eo_l, dtype=int),
        "X_task": np.stack(X_tk_l, axis=0),
        "l_task": np.asarray(l_tk_l, dtype=int),
        "has_task": np.asarray(has_task_l, dtype=bool),
        "y": np.asarray(y_l, dtype=int),
        "age": np.full(len(y_l), np.nan, dtype=np.float64),
    }


def _welch_spd_features_and_cov(X: np.ndarray, lengths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract stateless Welch-165 + raw 16x16 SPD covariances."""
    X_c = s24.apply_car(X, lengths)
    w165 = s44._extract_welch165(X_c, lengths).astype(np.float64)
    covs = s14.compute_spd_covariances(X_c, lengths, shrink=0.05)
    return w165, covs


def _eval_welch_spd_5fold_retrain(
    X: np.ndarray, lengths: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]], seed: int
) -> np.ndarray:
    """Strictly fold-isolated 5-fold CV Welch-165 + SPD tangent LogisticRegression predictions."""
    w165, covs = _welch_spd_features_and_cov(X, lengths)
    oof = np.zeros(len(y), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        ref = s14.riemannian_mean(covs[tr])
        tan_tr = s49._spd_tangent_general(covs[tr], ref)
        tan_va = s49._spd_tangent_general(covs[va], ref)
        Xtr = np.hstack([w165[tr], tan_tr])
        Xva = np.hstack([w165[va], tan_va])
        sc, clf = s50._fit_logreg_fold_inner(Xtr, y[tr], seed=seed + fi * 17)
        oof[va] = s50._predict_logreg_fold(sc, clf, Xva)
    return oof


def _eval_welch_spd_5fold_locked(
    X_tgt: np.ndarray, l_tgt: np.ndarray,
    X_test: np.ndarray, l_test: np.ndarray,
    y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]], seed: int
) -> np.ndarray:
    """Train Welch+SPD strictly on X_tgt[tr], evaluate zero-retraining on X_test[va]."""
    w_t, c_t = _welch_spd_features_and_cov(X_tgt, l_tgt)
    w_s, c_s = _welch_spd_features_and_cov(X_test, l_test)
    oof = np.zeros(len(y), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        ref = s14.riemannian_mean(c_t[tr])
        Xtr = np.hstack([w_t[tr], s49._spd_tangent_general(c_t[tr], ref)])
        Xva = np.hstack([w_s[va], s49._spd_tangent_general(c_s[va], ref)])
        sc, clf = s50._fit_logreg_fold_inner(Xtr, y[tr], seed=seed + fi * 17)
        oof[va] = s50._predict_logreg_fold(sc, clf, Xva)
    return oof


def _paired_boot_diff_1d(
    y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int, seed: int, pair_ids: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    return s49._paired_boot_delta_auc(y, pa, pb, n_boot=n_boot, seed=seed, pair_ids=pair_ids)


def _boot_auroc_ci(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int, pair_ids: Optional[np.ndarray] = None) -> Dict[str, Any]:
    obs = float(roc_auc_score(y, p))
    rng = np.random.default_rng(seed)
    vals = np.zeros(n_boot, dtype=np.float64)
    if pair_ids is not None:
        uniq_p = np.unique(pair_ids)
        p2i = [np.flatnonzero(pair_ids == q) for q in uniq_p]
        np_ = len(uniq_p)
        for bi in range(n_boot):
            pick = rng.integers(0, np_, size=np_)
            idx = np.concatenate([p2i[j] for j in pick])
            vals[bi] = roc_auc_score(y[idx], p[idx])
    else:
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for bi in range(n_boot):
            idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
            vals[bi] = roc_auc_score(y[idx], p[idx])
    p_vs_05 = min(1.0, (2.0 * min(np.sum(vals <= 0.5), np.sum(vals >= 0.5)) + 1.0) / (n_boot + 1.0))
    return {
        "auroc": round(obs, 4),
        "ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
        "p_vs_chance": round(float(p_vs_05), 4),
    }


def _split_halves(X: np.ndarray, L: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic disjoint temporal halves [0:k] and [k:2k] per subject."""
    N = len(X)
    k = np.maximum(L // 2, 1)
    max_k = int(k.max())
    Xa = np.zeros((N, max_k, 16, 800), dtype=np.float32)
    Xb = np.zeros((N, max_k, 16, 800), dtype=np.float32)
    for i in range(N):
        ki = int(k[i])
        Xa[i, :ki] = X[i, :ki]
        Xb[i, :ki] = X[i, ki : 2 * ki] if 2 * ki <= L[i] else X[i, L[i] - ki : L[i]]
    return Xa, k, Xb, k


def _extract_6_phys_features(
    X: np.ndarray, L: np.ndarray, spd_ref_hc: np.ndarray, pc1_vec_hc: np.ndarray
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Extract 6 mechanistic features + signal-quality kurtosis proxy + 720D scale-invariant log-STFT:
      occ_alpha_log, aper_exp, aper_off, periodic_alpha_peak, spd_norm_dev, spec_pc1.
    """
    X_c = s24.apply_car(X, L)
    rep = s48.extract_all_representations(X_c, L)
    bio14 = rep["bio14"].astype(np.float64)
    M = s7.compute_mean_log_stft_45(X_c, L).astype(np.float64)  # (N, 16, 45)
    Z720 = (M - M.mean(axis=(1, 2), keepdims=True)).reshape(len(X_c), 720)

    # Occipital alpha power (8-13 Hz = bins 8..13 in 1..45 Hz)
    occ_alpha_log = M[:, OCC_IDX, 7:13].mean(axis=(1, 2))
    # bio14 layout in step48: verify indices via standard ordering:
    # Let's compute explicit interpretable occipital periodic peak & aperiodic exponent directly via rep['bio14']
    # AND explicit direct Welch check for complete transparency.
    N = len(X_c)
    aper_exp = np.zeros(N, dtype=np.float64)
    aper_off = np.zeros(N, dtype=np.float64)
    per_peak = np.zeros(N, dtype=np.float64)
    kurt_q = np.zeros(N, dtype=np.float64)
    covs_norm = np.zeros((N, 16, 16), dtype=np.float64)
    for i in range(N):
        li = int(L[i])
        ep = X_c[i, :li].astype(np.float64)
        kurt_q[i] = float(np.median(stats.kurtosis(ep, axis=-1, fisher=True)))
        _, psd = signal.welch(ep, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
        freqs = np.fft.rfftfreq(400, d=1.0 / FS)
        psd_occ = np.mean(psd[:, OCC_IDX, :], axis=(0, 1))
        # Aperiodic 1/f fit on non-alpha [2..6 Hz] U [15..40 Hz]
        m_ap = ((freqs >= 2.0) & (freqs <= 6.0)) | ((freqs >= 15.0) & (freqs <= 40.0))
        lf = np.log10(freqs[m_ap])
        lp = np.log10(np.maximum(psd_occ[m_ap], 1e-18))
        slope, intercept = np.polyfit(lf, lp, 1)
        aper_exp[i] = float(-slope)
        aper_off[i] = float(intercept)
        m_al = (freqs >= 7.5) & (freqs <= 13.5)
        ap_al = slope * np.log10(freqs[m_al]) + intercept
        per_peak[i] = float(np.max(np.log10(np.maximum(psd_occ[m_al], 1e-18)) - ap_al))
        # Gain-normalized 16x16 SPD covariance
        flat = ep.transpose(1, 0, 2).reshape(16, -1)
        c_i = np.cov(flat)
        tr_c = float(np.trace(c_i)) / 16.0
        c_i = c_i / max(tr_c, 1e-12)
        c_i = 0.95 * c_i + 0.05 * np.eye(16)
        covs_norm[i] = c_i

    spd_norm_dev = np.array([s49._log_euclidean_dist(covs_norm[i], spd_ref_hc) for i in range(N)], dtype=np.float64)
    spec_pc1 = Z720 @ pc1_vec_hc
    feats = {
        "occ_alpha_log": occ_alpha_log,
        "aper_exp": aper_exp,
        "aper_off": aper_off,
        "periodic_alpha_peak": per_peak,
        "spd_norm_dev": spd_norm_dev,
        "spec_pc1": spec_pc1,
    }
    return feats, kurt_q, bio14


def _ols_with_tstat(y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact OLS beta, SE, two-sided p-value."""
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    dof = max(n - p, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    se = np.sqrt(np.maximum(np.diag(XtX_inv) * s2, 1e-18))
    tvals = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=dof)
    return beta, se, pvals


def _paired_mixed_interaction(
    y_ec: np.ndarray, y_eo: np.ndarray, diag: np.ndarray, q_ec: np.ndarray, q_eo: np.ndarray, age: np.ndarray
) -> Dict[str, Any]:
    """
    Exact subject random-intercept mixed-effects Disease x State interaction:
      Y_{is} = b0 + b_D*D_i + b_S*S_s + b_DS*(D_i*S_s) + b_Q*Q_{is} + b_A*Age_i + u_i + eps_{is}.
    For balanced paired (EC, EO), the within-subject contrast dY_i = Y_{i,EO} - Y_{i,EC} algebraically
    isolates b_DS controlling for subject random intercept u_i, signal-quality shift dQ_i, and (optionally) Age_i
    plus baseline sensitivity check. Also computes exact random-intercept MixedLM when statsmodels is available.
    """
    dY = (y_eo - y_ec).astype(np.float64)
    dQ = (q_eo - q_ec).astype(np.float64)
    D = diag.astype(np.float64)
    has_age = bool(np.isfinite(age).all() and np.std(age) > 1e-6)

    # Model 1: Paired within-subject contrast adjusted for dQ (+ Age if available)
    if has_age:
        a_z = (age - np.mean(age)) / np.std(age)
        X_mat = np.column_stack([np.ones(len(D)), D, dQ, a_z])
    else:
        X_mat = np.column_stack([np.ones(len(D)), D, dQ])
    beta, se, pvals = _ols_with_tstat(dY, X_mat)
    # Effect size (standardized interaction beta in pooled EC+EO SD units)
    sd_pool = max(float(np.std(np.concatenate([y_ec, y_eo]))), 1e-12)
    d_std = float(beta[1] / sd_pool)

    mixed_b, mixed_p, mixed_status = None, None, "not_run"
    try:
        from statsmodels.regression.mixed_linear_model import MixedLM
        N = len(D)
        Y_long = np.concatenate([y_ec, y_eo])
        S_long = np.concatenate([np.zeros(N), np.ones(N)])
        D_long = np.concatenate([D, D])
        DS_long = D_long * S_long
        Q_long = np.concatenate([q_ec, q_eo])
        G_long = np.concatenate([np.arange(N), np.arange(N)])
        if has_age:
            A_long = np.concatenate([a_z, a_z])
            exog = np.column_stack([np.ones(2 * N), D_long, S_long, DS_long, Q_long, A_long])
        else:
            exog = np.column_stack([np.ones(2 * N), D_long, S_long, DS_long, Q_long])
        res_ml = MixedLM(Y_long, exog, groups=G_long).fit(reml=True, disp=False)
        mixed_b = round(float(res_ml.params[3]), 4)
        mixed_p = float(f"{float(res_ml.pvalues[3]):.4e}")
        mixed_status = "converged" if bool(getattr(res_ml, "converged", True)) else "non_converged"
    except Exception as exc:
        mixed_status = f"unavailable:{type(exc).__name__}"

    return {
        "beta_interaction_eo_minus_ec": round(float(beta[1]), 4),
        "se_interaction": round(float(se[1]), 4),
        "std_interaction_effect": round(d_std, 4),
        "p_interaction": float(f"{float(pvals[1]):.4e}"),
        "mixedlm_beta": mixed_b,
        "mixedlm_p": mixed_p,
        "mixedlm_status": mixed_status,
        "case_mean_delta": round(float(dY[diag == 1].mean()), 4),
        "ctrl_mean_delta": round(float(dY[diag == 0].mean()), 4),
        "adjusted_age": has_age,
    }


def _greedy_1to1_baseline_match(X_base_std: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """1:1 greedy nearest-neighbor matching on standardized source-state baseline vector (no replacement)."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    cand = []
    for ip in pos:
        for jn in neg:
            dist = float(np.linalg.norm(X_base_std[ip] - X_base_std[jn]))
            cand.append((dist, int(ip), int(jn)))
    cand.sort(key=lambda t: (t[0], t[1], t[2]))
    used_p, used_n = set(), set()
    p_idx, n_idx, dists = [], [], []
    for dist, ip, jn in cand:
        if ip not in used_p and jn not in used_n:
            used_p.add(ip)
            used_n.add(jn)
            p_idx.append(ip)
            n_idx.append(jn)
            dists.append(dist)
    return np.asarray(p_idx, dtype=int), np.asarray(n_idx, dtype=int), float(np.mean(dists)) if dists else 0.0


# =============================================================================
# BLOCK 1 (T1-1 | Q4): Disease x State Interaction & Baseline-Matched Residual
# =============================================================================

def run_block1_disease_state_interaction(
    d4: Any, z5: Any, ok_dev: np.ndarray, cohorts: Dict[str, Dict[str, Any]], mumtaz: Dict[str, Any], n_boot: int
) -> Dict[str, Any]:
    print("\n=== [BLOCK 1 / T1-1 | Q4] Disease x State Mixed-Effects Interaction & Baseline-Matched Healthy Residual ===", flush=True)
    # Fit strictly healthy external reference & operator on 3SRC_HC (dortmund + ds007987 + lemon, verified HC, ZERO TDBRAIN/clinical)
    co4 = d4["cohort_code"].astype(str)
    lbl4 = z5["dev4_label_code"].astype(str)
    idx_hc = np.flatnonzero(ok_dev & (co4 != "tdbrain") & (lbl4 == "HC"))
    assert len(idx_hc) > 0 and "tdbrain" not in set(co4[idx_hc].tolist())
    assert set(lbl4[idx_hc].tolist()) == {"HC"}, f"Non-HC labels found in 3SRC_HC: {set(lbl4[idx_hc].tolist())}"
    xec_hc = s24.apply_car(d4["X_ec_sub8"][idx_hc].astype(np.float32), d4["len_ec_sub8"][idx_hc].astype(int))
    lec_hc = d4["len_ec_sub8"][idx_hc].astype(int)
    xeo_hc = s24.apply_car(d4["X_eo_sub8"][idx_hc].astype(np.float32), d4["len_eo_sub8"][idx_hc].astype(int))
    leo_hc = d4["len_eo_sub8"][idx_hc].astype(int)

    # Healthy SPD ref (gain-normalized) & EC-EO spectral contrast axis PC1
    covs_hc = []
    for i in range(len(idx_hc)):
        ep = xec_hc[i, : lec_hc[i]].astype(np.float64)
        flat = ep.transpose(1, 0, 2).reshape(16, -1)
        ci = np.cov(flat)
        ci = ci / max(float(np.trace(ci)) / 16.0, 1e-12)
        covs_hc.append(0.95 * ci + 0.05 * np.eye(16))
    spd_ref_hc = s14.riemannian_mean(np.stack(covs_hc, axis=0))

    M_ec_hc = s7.compute_mean_log_stft_45(xec_hc, lec_hc).astype(np.float64)
    M_eo_hc = s7.compute_mean_log_stft_45(xeo_hc, leo_hc).astype(np.float64)
    Z_ec_hc = (M_ec_hc - M_ec_hc.mean(axis=(1, 2), keepdims=True)).reshape(len(idx_hc), 720)
    Z_eo_hc = (M_eo_hc - M_eo_hc.mean(axis=(1, 2), keepdims=True)).reshape(len(idx_hc), 720)
    dZ_hc = Z_eo_hc - Z_ec_hc
    pc1_vec_hc = dZ_hc.mean(axis=0)
    pc1_vec_hc = pc1_vec_hc / max(float(np.linalg.norm(pc1_vec_hc)), 1e-12)

    # Healthy linear operator T_healthy (M5 Ridge alpha=100, exact Step 48)
    op_eo2ec = Ridge(alpha=100.0).fit(Z_eo_hc, Z_ec_hc - Z_eo_hc)
    op_ec2eo = Ridge(alpha=100.0).fit(Z_ec_hc, Z_eo_hc - Z_ec_hc)
    rep_eo_hc = s48.extract_all_representations(xeo_hc, leo_hc)["bio14"].astype(np.float64)
    rep_ec_hc = s48.extract_all_representations(xec_hc, lec_hc)["bio14"].astype(np.float64)
    sc_bio_eo = StandardScaler().fit(rep_eo_hc)
    sc_bio_ec = StandardScaler().fit(rep_ec_hc)

    out_cohorts: Dict[str, Any] = {}
    all_pvals_meta: List[Tuple[str, str, float]] = []

    eval_dict = dict(cohorts)
    eval_dict["Mumtaz_Paired_MDD"] = {
        "X_ec": mumtaz["X_ec"], "l_ec": mumtaz["l_ec"],
        "X_eo": mumtaz["X_eo"], "l_eo": mumtaz["l_eo"],
        "y": mumtaz["y"], "age": mumtaz["age"],
    }

    for cname, cfg in eval_dict.items():
        X_ec, l_ec, X_eo, l_eo, y, age = cfg["X_ec"], cfg["l_ec"], cfg["X_eo"], cfg["l_eo"], cfg["y"], cfg["age"]
        f_ec, q_ec, bio_ec = _extract_6_phys_features(X_ec, l_ec, spd_ref_hc, pc1_vec_hc)
        f_eo, q_eo, bio_eo = _extract_6_phys_features(X_eo, l_eo, spd_ref_hc, pc1_vec_hc)

        # Disjoint split halves for interaction replication
        Xec_a, lec_a, Xec_b, lec_b = _split_halves(X_ec, l_ec)
        Xeo_a, leo_a, Xeo_b, leo_b = _split_halves(X_eo, l_eo)
        f_eca, q_eca, _ = _extract_6_phys_features(Xec_a, lec_a, spd_ref_hc, pc1_vec_hc)
        f_eoa, q_eoa, _ = _extract_6_phys_features(Xeo_a, leo_a, spd_ref_hc, pc1_vec_hc)
        f_ecb, q_ecb, _ = _extract_6_phys_features(Xec_b, lec_b, spd_ref_hc, pc1_vec_hc)
        f_eob, q_eob, _ = _extract_6_phys_features(Xeo_b, leo_b, spd_ref_hc, pc1_vec_hc)

        inter_res = {}
        for fn in f_ec.keys():
            full_r = _paired_mixed_interaction(f_ec[fn], f_eo[fn], y, q_ec, q_eo, age)
            ha_r = _paired_mixed_interaction(f_eca[fn], f_eoa[fn], y, q_eca, q_eoa, age)
            hb_r = _paired_mixed_interaction(f_ecb[fn], f_eob[fn], y, q_ecb, q_eob, age)
            sign_rep = bool(np.sign(ha_r["beta_interaction_eo_minus_ec"]) == np.sign(hb_r["beta_interaction_eo_minus_ec"]) and ha_r["beta_interaction_eo_minus_ec"] != 0.0)
            full_r["half_a_beta"] = ha_r["beta_interaction_eo_minus_ec"]
            full_r["half_a_p"] = ha_r["p_interaction"]
            full_r["half_b_beta"] = hb_r["beta_interaction_eo_minus_ec"]
            full_r["half_b_p"] = hb_r["p_interaction"]
            full_r["split_half_sign_consistent"] = sign_rep
            inter_res[fn] = full_r
            all_pvals_meta.append((cname, fn, float(full_r["p_interaction"])))

        # Healthy-operator residual deviation after 1:1 baseline matching on source-state 14D bio features
        M_ec_c = s7.compute_mean_log_stft_45(s24.apply_car(X_ec, l_ec), l_ec).astype(np.float64)
        M_eo_c = s7.compute_mean_log_stft_45(s24.apply_car(X_eo, l_eo), l_eo).astype(np.float64)
        Z_ec_c = (M_ec_c - M_ec_c.mean(axis=(1, 2), keepdims=True)).reshape(len(y), 720)
        Z_eo_c = (M_eo_c - M_eo_c.mean(axis=(1, 2), keepdims=True)).reshape(len(y), 720)

        resid_dir = {}
        for dname, Z_src, Z_tgt, bio_src, sc_bio, op in (
            ("EO_to_EC", Z_eo_c, Z_ec_c, bio_eo, sc_bio_eo, op_eo2ec),
            ("EC_to_EO", Z_ec_c, Z_eo_c, bio_ec, sc_bio_ec, op_ec2eo),
        ):
            Z_hat = Z_src + op.predict(Z_src)
            R = Z_tgt - Z_hat
            r_l2 = np.linalg.norm(R, axis=1)
            # Occipital alpha signed residual (reshape R -> (N,16,45), occ idx x bins 7:13)
            R_3d = R.reshape(len(y), 16, 45)
            r_occ_alpha = R_3d[:, OCC_IDX, 7:13].mean(axis=(1, 2))

            bio_std = np.nan_to_num(sc_bio.transform(bio_src), nan=0.0)
            p_idx, n_idx, mean_pair_dist = _greedy_1to1_baseline_match(bio_std, y)
            # Verify post-match baseline balance (mean standardized diff across 14D)
            post_smd = float(np.mean(np.abs(bio_std[p_idx].mean(axis=0) - bio_std[n_idx].mean(axis=0))))

            rng = np.random.default_rng(SEED + len(cname) * 13)
            res_m = {"n_matched_pairs": int(len(p_idx)), "mean_baseline_l2_dist": round(mean_pair_dist, 3), "post_match_mean_abs_smd": round(post_smd, 4)}
            for mkey, arr in (("resid_720d_l2", r_l2), ("resid_occ_alpha_signed", r_occ_alpha)):
                diff_pairs = arr[p_idx] - arr[n_idx]
                obs_d = float(diff_pairs.mean())
                _, p_wilc = stats.wilcoxon(diff_pairs) if len(diff_pairs) >= 6 else (0.0, 1.0)
                _, p_mw_unm = stats.mannwhitneyu(arr[y == 1], arr[y == 0], alternative="two-sided")
                bs = np.array([diff_pairs[rng.integers(0, len(diff_pairs), len(diff_pairs))].mean() for _ in range(n_boot)])
                p_bs = min(1.0, (2.0 * min(np.sum(bs <= 0), np.sum(bs >= 0)) + 1.0) / (n_boot + 1.0))
                res_m[mkey] = {
                    "case_matched_mean": round(float(arr[p_idx].mean()), 4),
                    "ctrl_matched_mean": round(float(arr[n_idx].mean()), 4),
                    "matched_diff": round(obs_d, 4),
                    "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                    "boot_p": round(float(p_bs), 4),
                    "wilcoxon_p": float(f"{float(p_wilc):.4e}"),
                    "unmatched_mw_p": float(f"{float(p_mw_unm):.4e}"),
                }
            resid_dir[dname] = res_m

        out_cohorts[cname] = {
            "n": int(len(y)), "n_cases": int(y.sum()),
            "mixed_interactions": inter_res,
            "baseline_matched_healthy_operator_residuals": resid_dir,
        }
        p_al = inter_res["occ_alpha_log"]
        p_sp = inter_res["spd_norm_dev"]
        print(f"  [{cname:26s} n={len(y):3d}] occ_alpha int={p_al['beta_interaction_eo_minus_ec']:+.3f} (p={p_al['p_interaction']:.2e}, half_rep={p_al['split_half_sign_consistent']}) | spd int={p_sp['beta_interaction_eo_minus_ec']:+.3f} (p={p_sp['p_interaction']:.2e})", flush=True)

    # Apply global BH-FDR across all cohort x feature interactions
    q_all = s49._bh_fdr([t[2] for t in all_pvals_meta])
    for (cname, fn, _), qv in zip(all_pvals_meta, q_all):
        out_cohorts[cname]["mixed_interactions"][fn]["q_fdr_global"] = qv

    # Mumtaz 3-state (EC vs EO vs TASK) disease x state interaction
    m_tk = mumtaz["has_task"]
    mumtaz_3st = {"n": int(m_tk.sum()), "n_cases": int(mumtaz["y"][m_tk].sum())}
    if int(m_tk.sum()) >= 10:
        f_ec_t, q_ec_t, _ = _extract_6_phys_features(mumtaz["X_ec"][m_tk], mumtaz["l_ec"][m_tk], spd_ref_hc, pc1_vec_hc)
        f_eo_t, q_eo_t, _ = _extract_6_phys_features(mumtaz["X_eo"][m_tk], mumtaz["l_eo"][m_tk], spd_ref_hc, pc1_vec_hc)
        f_tk_t, q_tk_t, _ = _extract_6_phys_features(mumtaz["X_task"][m_tk], mumtaz["l_task"][m_tk], spd_ref_hc, pc1_vec_hc)
        ytk = mumtaz["y"][m_tk]
        atk = mumtaz["age"][m_tk]
        mumtaz_3st["EO_vs_TASK_interactions"] = {
            fn: _paired_mixed_interaction(f_eo_t[fn], f_tk_t[fn], ytk, q_eo_t, q_tk_t, atk) for fn in f_eo_t
        }
        mumtaz_3st["EC_vs_TASK_interactions"] = {
            fn: _paired_mixed_interaction(f_ec_t[fn], f_tk_t[fn], ytk, q_ec_t, q_tk_t, atk) for fn in f_ec_t
        }

    return {"n_3src_hc_ref": int(len(idx_hc)), "cohorts": out_cohorts, "mumtaz_3state_ec_eo_task": mumtaz_3st}


# =============================================================================
# BLOCK 2 (T1-2 | Q5-Q6): Iso-Recall Safety, External EC Clinics, Random Gate,
#                         and Fp1/Fp2 + EMG/Tremor Vulnerability
# =============================================================================

def _extract_ocular_nofp_features(x_wins: np.ndarray) -> np.ndarray:
    """
    14-channel NO-Fp1/Fp2 fallback non-alpha (ZERO 4.5-20 Hz) ocular/EMG feature extractor.
    Replaces Fp1/Fp2 (0,1) with lateral/mid frontal F7/F8 (10,11) & F3/F4 (2,3).
    """
    x = np.asarray(x_wins, dtype=np.float64).copy()
    x[:, [0, 1], :] = 0.0  # Strictly zero out Fp1/Fp2
    # Re-reference remaining 14 channels (2..15)
    x[:, 2:, :] = x[:, 2:, :] - x[:, 2:, :].mean(axis=1, keepdims=True)
    N = x.shape[0]
    if N == 0:
        return np.zeros((0, 10), dtype=np.float64)
    _, psd = signal.welch(x, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
    freqs = np.fft.rfftfreq(400, d=1.0 / FS)
    m_low = (freqs >= 0.5) & (freqs <= 4.5)
    m_emg = (freqs >= 20.0) & (freqs <= 45.0)
    m_all = (freqs >= 0.5) & (freqs <= 45.0)
    p_low = np.sum(psd[:, :, m_low], axis=-1) + 1e-12
    p_emg = np.sum(psd[:, :, m_emg], axis=-1) + 1e-12
    p_all = np.sum(psd[:, :, m_all], axis=-1) + 1e-12

    idx_f_lat = [10, 11]  # F7, F8
    idx_f_mid = [2, 3]    # F3, F4
    idx_post = [6, 7, 8, 9]
    f1 = np.log10(np.mean(p_low[:, idx_f_lat], axis=1) / np.mean(p_low[:, idx_post], axis=1))
    f2 = np.log10(np.mean(p_low[:, idx_f_mid], axis=1) / np.mean(p_low[:, idx_post], axis=1))
    f3 = np.log10(np.mean(p_emg[:, idx_f_lat], axis=1) / np.mean(p_emg[:, idx_post], axis=1))
    f4 = np.log10(np.mean(p_emg[:, idx_f_lat] / p_all[:, idx_f_lat], axis=1) + 1e-12)
    f5 = np.log10(np.mean(p_emg[:, idx_f_mid] / p_all[:, idx_f_mid], axis=1) + 1e-12)

    x_bl_lat = signal.sosfiltfilt(SOS_BLINK_4, x[:, idx_f_lat, :], axis=-1)
    x_bl_mid = signal.sosfiltfilt(SOS_BLINK_4, x[:, idx_f_mid, :], axis=-1)
    f6 = np.clip(np.mean(stats.kurtosis(x_bl_lat, axis=-1, fisher=True), axis=1), -3.0, 40.0)
    f7 = np.clip(np.mean(stats.kurtosis(x_bl_mid, axis=-1, fisher=True), axis=1), -3.0, 40.0)

    x_lat_diff = x_bl_lat[:, 0, :] - x_bl_lat[:, 1, :]
    x_ctl_diff = signal.sosfiltfilt(SOS_BLINK_4, x[:, 6, :] - x[:, 7, :], axis=-1)
    f8 = np.log10((np.var(x_lat_diff, axis=-1) + 1e-12) / (np.var(x_ctl_diff, axis=-1) + 1e-12))
    f9 = np.clip(stats.kurtosis(x_lat_diff, axis=-1, fisher=True), -3.0, 40.0)

    x_emg_lat = signal.sosfiltfilt(SOS_EMG_4, x[:, idx_f_lat, :], axis=-1)
    f10 = np.clip(np.mean(stats.kurtosis(x_emg_lat, axis=-1, fisher=True), axis=1), -3.0, 40.0)
    return np.nan_to_num(np.column_stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]), nan=0.0, posinf=10.0, neginf=-10.0)


def _eval_dementia_at_threshold(
    ps_by_sub: List[np.ndarray], groups: np.ndarray, thr: float
) -> Dict[str, Any]:
    """Compute window FPR and exact 16s(4-win)/32s(8-win) 0-window complete exclusion at a given threshold."""
    out = {}
    for g in ("A", "F", "C"):
        idx = np.flatnonzero(groups == g)
        w_all = np.concatenate([ps_by_sub[i] for i in idx])
        fpr = float(np.mean(w_all >= thr))
        idx16 = [i for i in idx if len(ps_by_sub[i]) >= 4]
        idx32 = [i for i in idx if len(ps_by_sub[i]) >= 8]
        ex16 = int(sum(int(np.sum(ps_by_sub[i][:4] < thr)) == 0 for i in idx16))
        ex32 = int(sum(int(np.sum(ps_by_sub[i][:8] < thr)) == 0 for i in idx32))
        lt4_32 = int(sum(int(np.sum(ps_by_sub[i][:8] < thr)) < 4 for i in idx32))
        out[g] = {
            "n": int(len(idx)), "n_elig_16s": int(len(idx16)), "n_elig_32s": int(len(idx32)),
            "n_win": int(len(w_all)),
            "win_fpr": round(fpr, 4),
            "ex16_k": ex16, "ex16_rate": round(ex16 / len(idx16), 4) if len(idx16) > 0 else None,
            "ex32_k": ex32, "ex32_rate": round(ex32 / len(idx32), 4) if len(idx32) > 0 else None,
            "lt4_32_k": lt4_32, "lt4_32_rate": round(lt4_32 / len(idx32), 4) if len(idx32) > 0 else None,
        }
    out["ad_vs_cn_ex16"] = s49._fisher_rr_or(out["A"]["ex16_k"], out["A"]["n_elig_16s"], out["C"]["ex16_k"], out["C"]["n_elig_16s"])
    out["ad_vs_cn_ex32"] = s49._fisher_rr_or(out["A"]["ex32_k"], out["A"]["n_elig_32s"], out["C"]["ex32_k"], out["C"]["n_elig_32s"])
    out["ad_vs_cn_lt4_32"] = s49._fisher_rr_or(out["A"]["lt4_32_k"], out["A"]["n_elig_32s"], out["C"]["lt4_32_k"], out["C"]["n_elig_32s"])
    return out


def run_block2_isorecall_safety_and_vulnerability(
    d4: Any, ok_dev: np.ndarray, z5: Any, za: Any,
    b_v4_dev4: Dict[str, Any], router_dev4: Dict[str, Any], device: torch.device, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 2 / T1-2 | Q5-Q6] Iso-Recall Safety, External EC Clinics, Equal-Trigger Random Gate & Fp1/Fp2 Vulnerability ===", flush=True)
    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    gate_mode = str(router_dev4["selected_gate_mode"])
    p_low = float(router_dev4["selected_p_low"])
    gamma = float(router_dev4["selected_gamma"])

    # Fit 14-ch NO-Fp1/Fp2 ocular fallback detector strictly on DEV4
    idx_dev = np.flatnonzero(ok_dev)[:200] if smoke else np.flatnonzero(ok_dev)
    xec_dev = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_dev = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_dev = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_dev = d4["len_eo_sub8"][idx_dev].astype(int)
    f_nofp_ec = np.vstack([_extract_ocular_nofp_features(xec_dev[i, : lec_dev[i]]) for i in range(len(idx_dev))])
    f_nofp_eo = np.vstack([_extract_ocular_nofp_features(xeo_dev[i, : leo_dev[i]]) for i in range(len(idx_dev))])
    F_nf = np.vstack([f_nofp_ec, f_nofp_eo])
    y_nf = np.concatenate([np.zeros(len(f_nofp_ec), dtype=int), np.ones(len(f_nofp_eo), dtype=int)])
    mu_nf = F_nf.mean(axis=0)
    sd_nf = np.maximum(F_nf.std(axis=0), 1e-6)
    clf_nf = LogisticRegression(C=0.5, max_iter=500, random_state=SEED).fit(np.nan_to_num((F_nf - mu_nf) / sd_nf), y_nf)
    oc_nofp_b = (mu_nf, sd_nf, clf_nf)

    def _score_cohort_wins(X: np.ndarray, L: np.ndarray, mask_fp: bool = False) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        Xc = s24.apply_car(X, L)
        if mask_fp:
            Xc = Xc.copy()
            Xc[:, :, [0, 1], :] = 0.0
            Xc[:, :, 2:, :] -= Xc[:, :, 2:, :].mean(axis=2, keepdims=True)
        ps_l, po_l, pm4_l, pnf_l = [], [], [], []
        for i in range(len(Xc)):
            w = Xc[i, : int(L[i])]
            ps, po, pm4 = s49._score_windows_m4(w, det_b, oc_b, gate_mode)
            fnf = _extract_ocular_nofp_features(w)
            po_nf = clf_nf.predict_proba(np.nan_to_num((fnf - mu_nf[None, :]) / sd_nf[None, :]))[:, 1]
            p_m4_nf = s44.combine_conjoint_prob(ps, po_nf, gate_mode)
            ps_l.append(ps)
            po_l.append(po)
            pm4_l.append(pm4)
            pnf_l.append(p_m4_nf)
        return ps_l, po_l, pm4_l, pnf_l

    # Load external EO calibration cohorts (ZERO ds004504 overlap!)
    z_3478 = np.load(EXT_CACHE / "ds003478_paired_mdd.npz", allow_pickle=True)
    z_4584 = np.load(EXT_CACHE / "ds004584_eo_pd.npz", allow_pickle=True)
    z_dem = np.load(EXT_CACHE / "ds004504_ds006036_ad_ftd_cn.npz", allow_pickle=True)

    eo_cal_cohorts = {
        "EXT5_All_EO": (z5["X_eo_sub8"].astype(np.float32), z5["len_eo_sub8"].astype(int)),
        "ASEEG_SCZ_EO": (za["X_eo_sub8"].astype(np.float32), za["len_eo_sub8"].astype(int)),
        "ds003478_MDD_EO": (z_3478["x_eo"].astype(np.float32), z_3478["n_ep_eo"].astype(int)),
        "ds004584_PD_EO": (z_4584["x"].astype(np.float32), z_4584["n_ep"].astype(int)),
    }
    eo_scores = {k: _score_cohort_wins(v[0], v[1], mask_fp=False) for k, v in eo_cal_cohorts.items()}
    dem_x = z_dem["x_ec"].astype(np.float32)
    dem_l = z_dem["n_ep_ec"].astype(int)
    dem_g = z_dem["group"].astype(str)
    dem_ps, dem_po, dem_pm4, dem_pnf = _score_cohort_wins(dem_x, dem_l, mask_fp=False)

    # 2A. Iso-Recall sweep (calibrated strictly on external true-EO windows)
    pool_eo_ps = np.concatenate([np.concatenate(eo_scores[k][0]) for k in eo_cal_cohorts])
    pool_eo_po = np.concatenate([np.concatenate(eo_scores[k][1]) for k in eo_cal_cohorts])
    pool_eo_m4 = np.concatenate([np.concatenate(eo_scores[k][2]) for k in eo_cal_cohorts])
    pool_eo_nf = np.concatenate([np.concatenate(eo_scores[k][3]) for k in eo_cal_cohorts])

    # Also compute AUROC (External True-EO vs ds004504 True-EC AD/FTD/CN) for each detector
    auroc_sep = {}
    for gname, gmask in (("AD", dem_g == "A"), ("FTD", dem_g == "F"), ("CN", dem_g == "C"), ("All_Dem", np.ones(len(dem_g), dtype=bool))):
        idx_g = np.flatnonzero(gmask)
        auroc_sep[gname] = {}
        for dname, eo_arr, dem_l_arr in (
            ("p_spec", pool_eo_ps, dem_ps),
            ("p_ocular", pool_eo_po, dem_po),
            ("M4_conjoint", pool_eo_m4, dem_pm4),
            ("M4_NoFp14ch", pool_eo_nf, dem_pnf),
        ):
            ec_arr = np.concatenate([dem_l_arr[i] for i in idx_g])
            y_bin = np.concatenate([np.ones(len(eo_arr), dtype=int), np.zeros(len(ec_arr), dtype=int)])
            s_bin = np.concatenate([eo_arr, ec_arr])
            auroc_sep[gname][dname] = round(float(roc_auc_score(y_bin, s_bin)), 4)

    iso_recall_table: Dict[str, Any] = {}
    for cal_name, cal_tuple in (
        ("Pooled_4ExtEO", (pool_eo_ps, pool_eo_po, pool_eo_m4, pool_eo_nf)),
        ("ASEEG_SCZ_EO", tuple(np.concatenate(x) for x in eo_scores["ASEEG_SCZ_EO"])),
        ("ds004584_PD_EO", tuple(np.concatenate(x) for x in eo_scores["ds004584_PD_EO"])),
    ):
        iso_recall_table[cal_name] = {}
        for rec_tgt in (0.60, 0.70, 0.80, 0.85, 0.90):
            rk = f"recall_{int(rec_tgt * 100)}"
            iso_recall_table[cal_name][rk] = {}
            for dname, cal_arr, dem_arr in (
                ("p_spec", cal_tuple[0], dem_ps),
                ("p_ocular", cal_tuple[1], dem_po),
                ("M4_conjoint", cal_tuple[2], dem_pm4),
                ("M4_NoFp14ch", cal_tuple[3], dem_pnf),
            ):
                thr = float(np.quantile(cal_arr, 1.0 - rec_tgt))
                ev = _eval_dementia_at_threshold(dem_arr, dem_g, thr)
                ev["threshold"] = round(thr, 4)
                ev["in_sample_cal_recall"] = round(float(np.mean(cal_arr >= thr)), 4)
                di = {"p_spec": 0, "p_ocular": 1, "M4_conjoint": 2, "M4_NoFp14ch": 3}[dname]
                # Separate strictly out-of-sample external EO recalls from calibration cohorts!
                if cal_name == "Pooled_4ExtEO":
                    # Strictly Leave-One-Cohort-Out (LOCO) true-EO recall on each external EO cohort
                    loco_rec = {}
                    for ek in eo_cal_cohorts:
                        other_arr = np.concatenate([np.concatenate(eo_scores[ok_k][di]) for ok_k in eo_cal_cohorts if ok_k != ek])
                        thr_loco = float(np.quantile(other_arr, 1.0 - rec_tgt))
                        loco_rec[ek] = round(float(np.mean(np.concatenate(eo_scores[ek][di]) >= thr_loco)), 4)
                    ev["loco_oos_ext_eo_recalls"] = loco_rec
                else:
                    ev["oos_ext_eo_recalls"] = {
                        ek: round(float(np.mean(np.concatenate(eo_scores[ek][di]) >= thr)), 4)
                        for ek in eo_cal_cohorts if ek != cal_name
                    }
                iso_recall_table[cal_name][rk][dname] = ev

    ad_r80_ps = iso_recall_table["Pooled_4ExtEO"]["recall_80"]["p_spec"]["A"]
    ad_r80_m4 = iso_recall_table["Pooled_4ExtEO"]["recall_80"]["M4_conjoint"]["A"]
    fmt_opt = lambda v: "None" if v is None else f"{v:.3f}"
    print(
        f"  [Iso-Recall @ 80% Pooled EO] AD win FPR: p_spec={fmt_opt(ad_r80_ps['win_fpr'])} vs "
        f"M4={fmt_opt(ad_r80_m4['win_fpr'])} | "
        f"AD 16s Excl: p_spec={fmt_opt(ad_r80_ps['ex16_rate'])} vs "
        f"M4={fmt_opt(ad_r80_m4['ex16_rate'])}",
        flush=True,
    )

    # 2A-ext: External closed-eyes psychiatric cohorts (MODMA 49 MDD, MHRC 82 SCZ, RePOD 28 SCZ)
    ext_ec_clin = {}
    for ec_name, fn in (("MODMA_EC_MDD", "modma_ec_mdd.npz"), ("MHRC_EC_SCZ", "mhrc_ec_scz.npz"), ("RePOD_EC_SCZ", "repod_ec_scz.npz")):
        z = np.load(EXT_CACHE / fn, allow_pickle=True)
        xc, lc, yc = z["x"].astype(np.float32), z["n_ep"].astype(int), z["y"].astype(int)
        ps_c, po_c, pm4_c, _ = _score_cohort_wins(xc, lc, mask_fp=False)
        # Synthesize WaveEdit-v4 and evaluate Raw vs p_spec Soft-DtE vs M4 Soft-DtE disease preservation
        w_v4 = s42.synth_eo2ec_v4(s24.apply_car(xc, lc), lc, b_v4_dev4, device)["WaveEdit_v4_ZS"]
        w_spec, st_spec = s44.soft_dte_mix(xc, w_v4, lc, det_b, None, "spec_only", p_low, gamma)
        w_m4, st_m4 = s44.soft_dte_mix(xc, w_v4, lc, det_b, oc_b, gate_mode, p_low, gamma)
        folds_c = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + len(ec_name)).split(np.zeros(len(yc)), yc))
        p_raw = _eval_welch_spd_5fold_retrain(xc, lc, yc, folds_c, SEED + 11)
        p_sp = _eval_welch_spd_5fold_retrain(w_spec, lc, yc, folds_c, SEED + 11)
        p_m4 = _eval_welch_spd_5fold_retrain(w_m4, lc, yc, folds_c, SEED + 11)
        case_ps = np.concatenate([ps_c[i] for i in np.flatnonzero(yc == 1)])
        ctrl_ps = np.concatenate([ps_c[i] for i in np.flatnonzero(yc == 0)])
        case_m4 = np.concatenate([pm4_c[i] for i in np.flatnonzero(yc == 1)])
        ctrl_m4 = np.concatenate([pm4_c[i] for i in np.flatnonzero(yc == 0)])
        ext_ec_clin[ec_name] = {
            "n": int(len(yc)), "n_cases": int(yc.sum()),
            "p_spec_ge050_case": round(float(np.mean(case_ps >= 0.50)), 4),
            "p_spec_ge050_ctrl": round(float(np.mean(ctrl_ps >= 0.50)), 4),
            "m4_ge050_case": round(float(np.mean(case_m4 >= 0.50)), 4),
            "m4_ge050_ctrl": round(float(np.mean(ctrl_m4 >= 0.50)), 4),
            "auroc_raw_ec": round(float(roc_auc_score(yc, p_raw)), 4),
            "auroc_pspec_soft_dte": round(float(roc_auc_score(yc, p_sp)), 4),
            "auroc_m4_soft_dte": round(float(roc_auc_score(yc, p_m4)), 4),
            "m4_vs_pspec_boot": _paired_boot_diff_1d(yc, p_m4, p_sp, n_boot, SEED + 21),
            "m4_vs_raw_boot": _paired_boot_diff_1d(yc, p_m4, p_raw, n_boot, SEED + 22),
            "spec_stats": st_spec, "m4_stats": st_m4,
        }

    # 2B. Equal-Trigger-Rate & Equal-Weight Random Gate Control on ds004504 (FTD vs CN & AD exclusion)
    dem_xc = s24.apply_car(dem_x, dem_l)
    dem_v4 = s42.synth_eo2ec_v4(dem_xc, dem_l, b_v4_dev4, device)["WaveEdit_v4_ZS"]
    w_dem_spec, _ = s44.soft_dte_mix(dem_xc, dem_v4, dem_l, det_b, None, "spec_only", p_low, gamma)
    w_dem_m4, _ = s44.soft_dte_mix(dem_xc, dem_v4, dem_l, det_b, oc_b, gate_mode, p_low, gamma)
    # Exact M4 per-window weights across all 88 subjects (704 windows)
    m4_w_flat = np.concatenate([s42.soft_dte_margin_weight(dem_pm4[i], p_low=p_low, gamma=gamma) for i in range(len(dem_xc))])
    m4_trig_rate = float(np.mean(np.concatenate(dem_pm4) >= 0.50))

    # FTD vs CN 5-fold CV (Welch + SPD)
    m_ftd = np.isin(dem_g, ["F", "C"])
    y_ftd = (dem_g[m_ftd] == "F").astype(int)
    folds_ftd = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 77).split(np.zeros(len(y_ftd)), y_ftd))
    p_ftd_raw = _eval_welch_spd_5fold_retrain(dem_xc[m_ftd], dem_l[m_ftd], y_ftd, folds_ftd, SEED + 77)
    p_ftd_spec = _eval_welch_spd_5fold_retrain(w_dem_spec[m_ftd], dem_l[m_ftd], y_ftd, folds_ftd, SEED + 77)
    p_ftd_m4 = _eval_welch_spd_5fold_retrain(w_dem_m4[m_ftd], dem_l[m_ftd], y_ftd, folds_ftd, SEED + 77)
    # 50 draws of STRICTLY FOLD-ISOLATED random permutation of M4 weights for FTD 5-fold CV
    # (train-fold weights permuted strictly inside train fold; val-fold weights permuted strictly inside val fold!)
    n_draws = 10 if smoke else 50
    rng_rg = np.random.default_rng(SEED + 88)
    rand_ftd_aucs = []
    rand_ad_ex16 = []
    rand_ad_ex32 = []
    idx_ad = np.flatnonzero(dem_g == "A")
    idx_ftd_all = np.flatnonzero(m_ftd)
    m4_w_per_sub = [s42.soft_dte_margin_weight(dem_pm4[i], p_low=p_low, gamma=gamma).astype(np.float32) for i in range(len(dem_xc))]
    all_m4_bin = (np.concatenate(dem_pm4) >= 0.50).astype(int)

    idx_ad16 = {int(i) for i in idx_ad if int(dem_l[i]) >= 4}
    idx_ad32 = {int(i) for i in idx_ad if int(dem_l[i]) >= 8}
    for di in range(n_draws):
        # 1) Unsupervised AD exclusion rate (exact same >=4 / >=8 window denominator and [:4]/[:8] slicing as main analysis!)
        perm_b = rng_rg.permutation(all_m4_bin)
        pos_w = 0
        ad_e16, ad_e32 = 0, 0
        for i in range(len(dem_xc)):
            L = int(dem_l[i])
            bi = perm_b[pos_w : pos_w + L]
            pos_w += L
            if i in idx_ad16 and int(np.sum(bi[:4] == 0)) == 0:
                ad_e16 += 1
            if i in idx_ad32 and int(np.sum(bi[:8] == 0)) == 0:
                ad_e32 += 1
        if len(idx_ad16) > 0:
            rand_ad_ex16.append(ad_e16 / len(idx_ad16))
        if len(idx_ad32) > 0:
            rand_ad_ex32.append(ad_e32 / len(idx_ad32))

        # 2) Strictly fold-isolated FTD vs CN 5-fold CV random-weight gate (ZERO val->train leakage!)
        oof_r = np.zeros(len(y_ftd), dtype=np.float64)
        for fi, (tr, va) in enumerate(folds_ftd):
            w_tr_pool = rng_rg.permutation(np.concatenate([m4_w_per_sub[idx_ftd_all[j]] for j in tr]))
            w_va_pool = rng_rg.permutation(np.concatenate([m4_w_per_sub[idx_ftd_all[j]] for j in va]))

            def _mix_subset(sub_indices, w_pool):
                out_s = np.zeros((len(sub_indices), dem_xc.shape[1], 16, 800), dtype=np.float32)
                lens_s = np.zeros(len(sub_indices), dtype=int)
                p_cur = 0
                for kk, j_local in enumerate(sub_indices):
                    gi = idx_ftd_all[j_local]
                    L = int(dem_l[gi])
                    lens_s[kk] = L
                    wi = w_pool[p_cur : p_cur + L].astype(np.float32)
                    p_cur += L
                    si = (1.0 - wi[:, None, None]) * dem_xc[gi, :L] + wi[:, None, None] * dem_v4[gi, :L]
                    out_s[kk, :L] = si - si.mean(axis=1, keepdims=True)
                return out_s, lens_s

            x_tr_r, l_tr_r = _mix_subset(tr, w_tr_pool)
            x_va_r, l_va_r = _mix_subset(va, w_va_pool)
            w_tr_f, c_tr_f = _welch_spd_features_and_cov(x_tr_r, l_tr_r)
            w_va_f, c_va_f = _welch_spd_features_and_cov(x_va_r, l_va_r)
            ref_r = s14.riemannian_mean(c_tr_f)
            Xtr_r = np.hstack([w_tr_f, s49._spd_tangent_general(c_tr_f, ref_r)])
            Xva_r = np.hstack([w_va_f, s49._spd_tangent_general(c_va_f, ref_r)])
            sc_r, clf_r = s50._fit_logreg_fold_inner(Xtr_r, y_ftd[tr], seed=SEED + 77 + fi * 17)
            oof_r[va] = s50._predict_logreg_fold(sc_r, clf_r, Xva_r)
        rand_ftd_aucs.append(float(roc_auc_score(y_ftd, oof_r)))

    # Diagnostic oracle equal-trigger-rate p_spec on ds004504 (threshold matched to ds004504's own M4 trigger rate;
    # clearly flagged as post-hoc diagnostic; strictly OOS iso-recall test is in iso_recall_dementia_safety above)
    all_dem_ps = np.concatenate(dem_ps)
    thr_ps_eq_m4 = float(np.quantile(all_dem_ps, 1.0 - m4_trig_rate))
    eq_trig_ps_dem = _eval_dementia_at_threshold(dem_ps, dem_g, thr_ps_eq_m4)
    eq_trig_m4_dem = _eval_dementia_at_threshold(dem_pm4, dem_g, 0.50)

    rand_gate_res = {
        "m4_global_trigger_rate_ds004504": round(m4_trig_rate, 4),
        "m4_mean_weight_ds004504": round(float(m4_w_flat.mean()), 4),
        "ftd_auroc_raw": round(float(roc_auc_score(y_ftd, p_ftd_raw)), 4),
        "ftd_auroc_pspec_soft_dte": round(float(roc_auc_score(y_ftd, p_ftd_spec)), 4),
        "ftd_auroc_m4_soft_dte": round(float(roc_auc_score(y_ftd, p_ftd_m4)), 4),
        "ftd_auroc_fold_isolated_equal_weight_random_gate_mean": round(float(np.mean(rand_ftd_aucs)), 4),
        "ftd_auroc_fold_isolated_equal_weight_random_gate_sd": round(float(np.std(rand_ftd_aucs)), 4),
        "ftd_m4_vs_pspec_boot": _paired_boot_diff_1d(y_ftd, p_ftd_m4, p_ftd_spec, n_boot, SEED + 91),
        "ad_ex16_m4": eq_trig_m4_dem["A"]["ex16_rate"],
        "ad_ex16_oracle_equal_trigger_pspec_diagnostic": eq_trig_ps_dem["A"]["ex16_rate"],
        "ad_ex16_equal_trigger_random_mean": round(float(np.mean(rand_ad_ex16)), 4) if rand_ad_ex16 else None,
        "ad_ex32_m4": eq_trig_m4_dem["A"]["ex32_rate"],
        "ad_ex32_oracle_equal_trigger_pspec_diagnostic": eq_trig_ps_dem["A"]["ex32_rate"],
        "ad_ex32_equal_trigger_random_mean": round(float(np.mean(rand_ad_ex32)), 4) if rand_ad_ex32 else None,
        "ext_pooled_eo_recall_at_oracle_equal_trigger_pspec": round(float(np.mean(pool_eo_ps >= thr_ps_eq_m4)), 4),
        "ext_pooled_eo_recall_at_m4_050": round(float(np.mean(pool_eo_m4 >= 0.50)), 4),
    }

    # 2C. Fp1/Fp2 Masked Vulnerability & EMG (25-45 Hz) / Tremor (4-7 Hz) / Kurtosis Stratification
    dem_ps_mf, dem_po_mf, dem_pm4_mf, dem_pnf_mf = _score_cohort_wins(dem_x, dem_l, mask_fp=True)
    ext5_eo_ps_mf, _, ext5_eo_m4_mf, ext5_eo_nf_mf = _score_cohort_wins(z5["X_eo_sub8"].astype(np.float32), z5["len_eo_sub8"].astype(int), mask_fp=True)
    pd_eo_ps_mf, _, pd_eo_m4_mf, pd_eo_nf_mf = _score_cohort_wins(z_4584["x"].astype(np.float32), z_4584["n_ep"].astype(int), mask_fp=True)

    fp_vuln = {
        "intact_channels_at_050": {
            "ext5_eo_recall_m4": round(float(np.mean(np.concatenate(eo_scores["EXT5_All_EO"][2]) >= 0.50)), 4),
            "pd4584_eo_recall_m4": round(float(np.mean(np.concatenate(eo_scores["ds004584_PD_EO"][2]) >= 0.50)), 4),
            "dem_ad_win_fpr_m4": eq_trig_m4_dem["A"]["win_fpr"],
            "dem_ad_ex16_m4": eq_trig_m4_dem["A"]["ex16_rate"],
        },
        "fp1_fp2_masked_unmodified_m4_at_050": {
            "ext5_eo_recall": round(float(np.mean(np.concatenate(ext5_eo_m4_mf) >= 0.50)), 4),
            "pd4584_eo_recall": round(float(np.mean(np.concatenate(pd_eo_m4_mf) >= 0.50)), 4),
            "dem_ad_win_fpr": _eval_dementia_at_threshold(dem_pm4_mf, dem_g, 0.50)["A"]["win_fpr"],
            "dem_ad_ex16": _eval_dementia_at_threshold(dem_pm4_mf, dem_g, 0.50)["A"]["ex16_rate"],
        },
        "fp1_fp2_masked_fallback_pspec_at_050": {
            "ext5_eo_recall": round(float(np.mean(np.concatenate(ext5_eo_ps_mf) >= 0.50)), 4),
            "pd4584_eo_recall": round(float(np.mean(np.concatenate(pd_eo_ps_mf) >= 0.50)), 4),
            "dem_ad_win_fpr": _eval_dementia_at_threshold(dem_ps_mf, dem_g, 0.50)["A"]["win_fpr"],
            "dem_ad_ex16": _eval_dementia_at_threshold(dem_ps_mf, dem_g, 0.50)["A"]["ex16_rate"],
        },
        "fp1_fp2_masked_14ch_M4_NoFp_at_050": {
            "ext5_eo_recall": round(float(np.mean(np.concatenate(ext5_eo_nf_mf) >= 0.50)), 4),
            "pd4584_eo_recall": round(float(np.mean(np.concatenate(pd_eo_nf_mf) >= 0.50)), 4),
            "dem_ad_win_fpr": _eval_dementia_at_threshold(dem_pnf_mf, dem_g, 0.50)["A"]["win_fpr"],
            "dem_ad_ex16": _eval_dementia_at_threshold(dem_pnf_mf, dem_g, 0.50)["A"]["ex16_rate"],
        },
    }

    # EMG (25-45 Hz relative power) & tremor/theta (4-7 Hz) & frontal kurtosis stratification
    def _win_artifact_strata(X: np.ndarray, L: np.ndarray, ps_l: List[np.ndarray], m4_l: List[np.ndarray], is_eo: bool) -> Dict[str, Any]:
        Xc = s24.apply_car(X, L)
        emg_v, trem_v, kurt_v, ps_v, m4_v = [], [], [], [], []
        for i in range(len(Xc)):
            w = Xc[i, : int(L[i])].astype(np.float64)
            _, psd = signal.welch(w, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
            fr = np.fft.rfftfreq(400, d=1.0 / FS)
            ptot = np.sum(psd[:, :, (fr >= 0.5) & (fr <= 45.0)], axis=-1) + 1e-12
            pemg = np.sum(psd[:, :, (fr >= 25.0) & (fr <= 45.0)], axis=-1) / ptot
            ptrem = np.sum(psd[:, :, (fr >= 4.0) & (fr <= 7.0)], axis=-1) / ptot
            emg_v.append(np.mean(pemg, axis=1))
            trem_v.append(np.mean(ptrem, axis=1))
            kurt_v.append(np.mean(stats.kurtosis(w[:, [0, 1], :], axis=-1, fisher=True), axis=1))
            ps_v.append(ps_l[i])
            m4_v.append(m4_l[i])
        emg_a, trem_a, kurt_a = np.concatenate(emg_v), np.concatenate(trem_v), np.concatenate(kurt_v)
        ps_a, m4_a = np.concatenate(ps_v), np.concatenate(m4_v)
        metric_name = "recall" if is_eo else "fpr"
        res_s = {}
        for sname, arr in (("emg_25_45hz", emg_a), ("tremor_4_7hz", trem_a), ("frontal_kurt", kurt_a)):
            q25, q75 = np.quantile(arr, [0.25, 0.75])
            m_lo, m_hi = arr <= q25, arr >= q75
            res_s[sname] = {
                f"low_q1_pspec_{metric_name}": round(float(np.mean(ps_a[m_lo] >= 0.50)), 4),
                f"high_q4_pspec_{metric_name}": round(float(np.mean(ps_a[m_hi] >= 0.50)), 4),
                f"low_q1_m4_{metric_name}": round(float(np.mean(m4_a[m_lo] >= 0.50)), 4),
                f"high_q4_m4_{metric_name}": round(float(np.mean(m4_a[m_hi] >= 0.50)), 4),
            }
        return res_s

    artifact_strata = {
        "EXT5_EO": _win_artifact_strata(z5["X_eo_sub8"].astype(np.float32), z5["len_eo_sub8"].astype(int), eo_scores["EXT5_All_EO"][0], eo_scores["EXT5_All_EO"][2], is_eo=True),
        "ds004584_EO_PD": _win_artifact_strata(z_4584["x"].astype(np.float32), z_4584["n_ep"].astype(int), eo_scores["ds004584_PD_EO"][0], eo_scores["ds004584_PD_EO"][2], is_eo=True),
        "ds004504_EC_AD": _win_artifact_strata(dem_x[dem_g == "A"], dem_l[dem_g == "A"], [dem_ps[i] for i in idx_ad], [dem_pm4[i] for i in idx_ad], is_eo=False),
    }

    return {
        "external_eo_vs_dementia_ec_auroc": auroc_sep,
        "iso_recall_dementia_safety": iso_recall_table,
        "external_ec_psychiatric_cohorts": ext_ec_clin,
        "equal_trigger_random_gate_control": rand_gate_res,
        "fp1_fp2_masked_vulnerability": fp_vuln,
        "emg_tremor_kurtosis_stratification": artifact_strata,
    }


# =============================================================================
# BLOCK 3 (T1-3 | Q4 & Q8): State-Invariance vs Pathology-Preservation Frontier
#                           & SCZ / PD 10-Model Definitive 3-Way Attribution
# =============================================================================

def _bandpass_batch(X: np.ndarray, L: np.ndarray, sos: np.ndarray) -> np.ndarray:
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(len(X)):
        li = int(L[i])
        if li > 0:
            y = signal.sosfiltfilt(sos, X[i, :li].astype(np.float64), axis=-1).astype(np.float32)
            out[i, :li] = y - y.mean(axis=1, keepdims=True)
    return out


def _eval_state_separability_5fold(
    X_a: np.ndarray, l_a: np.ndarray, X_b: np.ndarray, l_b: np.ndarray, seed: int
) -> float:
    """
    Person-isolated 5-fold CV AUROC of a Welch+SPD classifier separating X_a (edited/raw source)
    from X_b (real target state). 0.50 = indistinguishable (perfect state invariance), 1.00 = fully separable.
    """
    wa, ca = _welch_spd_features_and_cov(X_a, l_a)
    wb, cb = _welch_spd_features_and_cov(X_b, l_b)
    N = len(l_a)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    idx_all = np.arange(N)
    probs = np.zeros(2 * N, dtype=np.float64)
    y_st = np.concatenate([np.zeros(N, dtype=int), np.ones(N, dtype=int)])
    for fi, (tr_s, va_s) in enumerate(skf.split(idx_all, np.zeros(N, dtype=int))):
        cov_tr = np.concatenate([ca[tr_s], cb[tr_s]], axis=0)
        ref = s14.riemannian_mean(cov_tr)
        Xtr = np.vstack([
            np.hstack([wa[tr_s], s49._spd_tangent_general(ca[tr_s], ref)]),
            np.hstack([wb[tr_s], s49._spd_tangent_general(cb[tr_s], ref)]),
        ])
        ytr = np.concatenate([np.zeros(len(tr_s), dtype=int), np.ones(len(tr_s), dtype=int)])
        Xva = np.vstack([
            np.hstack([wa[va_s], s49._spd_tangent_general(ca[va_s], ref)]),
            np.hstack([wb[va_s], s49._spd_tangent_general(cb[va_s], ref)]),
        ])
        sc, clf = s50._fit_logreg_fold_inner(Xtr, ytr, seed=seed + fi * 13)
        pva = s50._predict_logreg_fold(sc, clf, Xva)
        probs[va_s] = pva[: len(va_s)]
        probs[N + va_s] = pva[len(va_s) :]
    return round(float(roc_auc_score(y_st, probs)), 4)


def _eval_10model_locked_and_retrain(
    X_src_arms: Dict[str, Tuple[np.ndarray, np.ndarray]],
    X_tgt: np.ndarray, l_tgt: np.ndarray,
    y: np.ndarray,
    fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, seed: int,
) -> Dict[str, Any]:
    """
    Evaluate BOTH:
      (1) Locked Target-Trained 10 decoders tested zero-retraining on each arm;
      (2) Retrained Same-Arm 10 decoders (strictly 5-fold isolated Train Arm -> Test Arm).
    """
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    N = len(y)
    all_arms = dict(X_src_arms)
    all_arms["Real_Target"] = (X_tgt, l_tgt)

    # Stateless extraction deduplicated by array SHA-256
    f7_map: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]] = {}
    hcache: Dict[Tuple[str, str], Tuple[Dict[str, np.ndarray], np.ndarray]] = {}
    for aname, (wx, lx) in all_arms.items():
        hk = (s50._sha256_array(wx), s50._sha256_array(lx))
        if hk not in hcache:
            hcache[hk] = s50._extract_stateless_7_and_cov(wx, lx, fm_args)
        f7_map[aname] = hcache[hk]

    oof_locked = {a: {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS} for a in all_arms}
    oof_retrain = {a: {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS} for a in all_arms}

    f7_t, cov_t = f7_map["Real_Target"]
    for fi, (tr, va) in enumerate(folds):
        fsd = seed + fi * 29
        # Locked target decoders
        ref_t = s14.riemannian_mean(cov_t[tr])
        tan_t_tr = s49._spd_tangent_general(cov_t[tr], ref_t)
        lock8 = {bb: s50._fit_logreg_fold_inner(tan_t_tr if bb == "riemannian_spd" else f7_t[bb][tr], y[tr], fsd) for bb in BACKBONES_8}
        lock_cnn = {arch: s24c.train_cnn_unified(arch, X_tgt[tr], l_tgt[tr], y[tr], "clf", device, epochs=cnn_epochs, seed=fsd) for arch in s24.CNNS}

        for aname, (wx, lx) in all_arms.items():
            f7_a, cov_a = f7_map[aname]
            # 1) Locked evaluation
            tan_a_va_t = s49._spd_tangent_general(cov_a[va], ref_t)
            for bb in BACKBONES_8:
                Xva = tan_a_va_t if bb == "riemannian_spd" else f7_a[bb][va]
                oof_locked[aname][bb][va] = s50._predict_logreg_fold(*lock8[bb], Xva)
            for arch in s24.CNNS:
                mc, sc_c, ymc, ysc = lock_cnn[arch]
                pva, _ = s24.infer_eeg_cnn(mc, sc_c, ymc, ysc, wx[va], lx[va], "clf", device)
                oof_locked[aname][arch][va] = pva

            # 2) Retrained same-arm evaluation
            if aname == "Real_Target":
                for m in ALL10_MODELS:
                    oof_retrain[aname][m][va] = oof_locked[aname][m][va]
            else:
                ref_a = s14.riemannian_mean(cov_a[tr])
                tan_a_tr = s49._spd_tangent_general(cov_a[tr], ref_a)
                tan_a_va = s49._spd_tangent_general(cov_a[va], ref_a)
                for bb in BACKBONES_8:
                    Xtr_a = tan_a_tr if bb == "riemannian_spd" else f7_a[bb][tr]
                    Xva_a = tan_a_va if bb == "riemannian_spd" else f7_a[bb][va]
                    sc_a, clf_a = s50._fit_logreg_fold_inner(Xtr_a, y[tr], fsd)
                    oof_retrain[aname][bb][va] = s50._predict_logreg_fold(sc_a, clf_a, Xva_a)
                for arch in s24.CNNS:
                    mc, sc_c, ymc, ysc = s24c.train_cnn_unified(arch, wx[tr], lx[tr], y[tr], "clf", device, epochs=cnn_epochs, seed=fsd)
                    pva, _ = s24.infer_eeg_cnn(mc, sc_c, ymc, ysc, wx[va], lx[va], "clf", device)
                    oof_retrain[aname][arch][va] = pva

    def _summarize(oof_d: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
        s = {}
        for aname in all_arms:
            pm = {m: round(float(roc_auc_score(y, oof_d[aname][m])), 4) for m in ALL10_MODELS}
            s[aname] = {
                "mean10_auroc": round(float(np.mean(list(pm.values()))), 4),
                "mean5_fm_auroc": round(float(np.mean([pm[m] for m in s24.FM_NAMES])), 4),
                "mean3_trad_auroc": round(float(np.mean([pm[m] for m in s24.TRAD_ML])), 4),
                "mean2_cnn_auroc": round(float(np.mean([pm[m] for m in s24.CNNS])), 4),
                "per_model": pm,
            }
        return s

    contrasts = {}
    for mode_tag, oof_d in (("locked", oof_locked), ("retrain", oof_retrain)):
        c_m = {}
        for a1, a2 in (
            ("WaveEdit_v4_ZS", "Raw_Source"),
            ("WaveEdit_v4_ZS", "M5_ZeroFIR"),
            ("AddBack_NonAlpha", "WaveEdit_v4_ZS"),
            ("AddBack_NonAlpha", "Raw_Source"),
            ("Real_Target", "Raw_Source"),
            ("Real_Target", "WaveEdit_v4_ZS"),
        ):
            if a1 in oof_d and a2 in oof_d:
                c_m[f"{a1}_minus_{a2}"] = {
                    "all10": s50._paired_boot_mean10_auroc(y, oof_d[a1], oof_d[a2], ALL10_MODELS, n_boot, seed + 101),
                    "fm5": s50._paired_boot_mean10_auroc(y, oof_d[a1], oof_d[a2], tuple(s24.FM_NAMES), n_boot, seed + 102),
                    "trad3": s50._paired_boot_mean10_auroc(y, oof_d[a1], oof_d[a2], tuple(s24.TRAD_ML), n_boot, seed + 103),
                }
        contrasts[mode_tag] = c_m

    # Direct Retrain(v4) vs Locked(v4) contrast (measures Decoder Mismatch directly!)
    contrasts["retrain_v4_minus_locked_v4"] = s50._paired_boot_mean10_auroc(
        y, oof_retrain["WaveEdit_v4_ZS"], oof_locked["WaveEdit_v4_ZS"], ALL10_MODELS, n_boot, seed + 109
    )

    return {
        "locked_probe": _summarize(oof_locked),
        "retrained_probe": _summarize(oof_retrain),
        "contrasts": contrasts,
    }


def run_block3_frontier_and_3way_attribution(
    cohorts: Dict[str, Dict[str, Any]], fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 3 / T1-3 | Q4 & Q8] State-Invariance vs Pathology-Preservation Frontier & SCZ/PD 3-Way Attribution ===", flush=True)
    # 3A. Pareto Frontier across all 5 clinical cohorts (Welch+SPD for fast high-resolution lambda sweep)
    lambdas = [0.0, 0.25, 0.50, 0.75, 1.0]
    frontier: Dict[str, Any] = {}
    for ci, (cname, cfg) in enumerate(cohorts.items()):
        X_ec = s24.apply_car(cfg["X_ec"], cfg["l_ec"])
        X_eo = s24.apply_car(cfg["X_eo"], cfg["l_eo"])
        l_ec, l_eo, y = cfg["l_ec"], cfg["l_eo"], cfg["y"]
        folds = s49._pair_grouped_5folds(y, cfg.get("pair_ids"), SEED + ci * 100)

        lp_fwd = s49.synth_linphys_waveforms_eo2ec(X_eo, l_eo, cfg["lp"])
        w_v4_fwd = s42.synth_eo2ec_v4(X_eo, l_eo, cfg["b_v4"], device)["WaveEdit_v4_ZS"]
        w_v4_rev = s42.synth_ec2eo_v4(X_ec, l_ec, cfg["b_v4"], device)
        dM_base_rev = np.repeat(cfg["lp"]["mean_dM_rev"], len(y), axis=0)
        w_m5_rev = s24.apply_car(s7.synthesize_zerofir(X_ec, l_ec, dM_base_rev, numtaps=129), l_ec)

        c_res: Dict[str, Any] = {
            "n": int(len(y)),
            "ref_ec_auroc": round(float(roc_auc_score(y, _eval_welch_spd_5fold_retrain(X_ec, l_ec, y, folds, SEED + ci))), 4),
            "ref_eo_auroc": round(float(roc_auc_score(y, _eval_welch_spd_5fold_retrain(X_eo, l_eo, y, folds, SEED + ci))), 4),
            "directions": {},
        }
        for dtag, x_src, l_src, x_tgt, l_tgt, ops in (
            ("EO_to_EC", X_eo, l_eo, X_ec, l_ec, {"WaveEdit_v4": w_v4_fwd, "M5_ZeroFIR": lp_fwd["M5_Desp_LinearSpec_ZeroFIR"], "M4b_ZeroFIR": lp_fwd["M4b_Biophys14D_ZeroFIR"]}),
            ("EC_to_EO", X_ec, l_ec, X_eo, l_eo, {"WaveEdit_v4": w_v4_rev, "Base_A_Rev": w_m5_rev}),
        ):
            d_out = {}
            for op_name, x_ed in ops.items():
                pts = []
                for lam in lambdas:
                    x_mix = ((1.0 - lam) * x_src + lam * x_ed).astype(np.float32)
                    x_mix = s24.apply_car(x_mix, l_src)
                    st_sep = _eval_state_separability_5fold(x_mix, l_src, x_tgt, l_tgt, SEED + 300 + ci)
                    # Zero-shot external spectral detector (3SRC-only for TDBRAIN, DEV4 for external cohorts!)
                    mu_s_f, sd_s_f, clf_s_f = cfg["det_bundle"]
                    p_eo_zs_l = []
                    for ii in range(len(y)):
                        fw = s16.extract_window_detector_features(x_mix[ii, : int(l_src[ii])])
                        p_eo_zs_l.append(float(np.mean(clf_s_f.predict_proba(np.nan_to_num((fw - mu_s_f) / sd_s_f))[:, 1])))
                    zs_p_target = float(1.0 - np.mean(p_eo_zs_l)) if dtag == "EO_to_EC" else float(np.mean(p_eo_zs_l))
                    p_lock = _eval_welch_spd_5fold_locked(x_tgt, l_tgt, x_mix, l_src, y, folds, SEED + ci)
                    p_ret = _eval_welch_spd_5fold_retrain(x_mix, l_src, y, folds, SEED + ci)
                    # SPD identity top-1 against Real Target
                    _, c_mix = _welch_spd_features_and_cov(x_mix, l_src)
                    _, c_t = _welch_spd_features_and_cov(x_tgt, l_tgt)
                    # Log-Euclidean distance matrix
                    n_s = len(y)
                    # Faster via logm once per subject
                    def _logm_batch(C):
                        out_l = np.zeros_like(C)
                        for ii in range(len(C)):
                            ew, ev = linalg.eigh(0.5 * (C[ii] + C[ii].T))
                            out_l[ii] = ev @ np.diag(np.log(np.maximum(ew, 1e-8))) @ ev.T
                        return out_l.reshape(len(C), -1)
                    Lm = _logm_batch(c_mix)
                    Lt = _logm_batch(c_t)
                    dmat = np.linalg.norm(Lm[:, None, :] - Lt[None, :, :], axis=-1)
                    id_top1 = float(np.mean(np.argmin(dmat, axis=1) == np.arange(n_s)))
                    pts.append({
                        "lambda": lam,
                        "zs_target_state_prob": round(zs_p_target, 4),
                        "adv_synth_vs_real_sep_auroc": st_sep,
                        "locked_disease_auroc": round(float(roc_auc_score(y, p_lock)), 4),
                        "retrain_disease_auroc": round(float(roc_auc_score(y, p_ret)), 4),
                        "spd_id_top1_to_target": round(id_top1, 4),
                    })
                d_out[op_name] = pts
            c_res["directions"][dtag] = d_out
        frontier[cname] = c_res
        p0 = c_res["directions"]["EO_to_EC"]["WaveEdit_v4"][0]
        p1 = c_res["directions"]["EO_to_EC"]["WaveEdit_v4"][-1]
        print(f"  [Frontier {cname:24s} EO->EC v4] lam=0: zs_pEC={p0['zs_target_state_prob']:.3f}, adv_sep={p0['adv_synth_vs_real_sep_auroc']:.3f}, lock={p0['locked_disease_auroc']:.3f}, ret={p0['retrain_disease_auroc']:.3f} -> lam=1: zs_pEC={p1['zs_target_state_prob']:.3f}, adv_sep={p1['adv_synth_vs_real_sep_auroc']:.3f}, lock={p1['locked_disease_auroc']:.3f}, ret={p1['retrain_disease_auroc']:.3f}", flush=True)

    # 3B. Definitive 10-Model 3-Way Attribution on SCZ (n=97) and PD (n=49)
    attrib_3way: Dict[str, Any] = {}
    for ci, cname in enumerate(("SCZ_ASEEG", "PD_ds003490")):
        cfg = cohorts[cname]
        X_ec = s24.apply_car(cfg["X_ec"], cfg["l_ec"])
        X_eo = s24.apply_car(cfg["X_eo"], cfg["l_eo"])
        l_ec, l_eo, y = cfg["l_ec"], cfg["l_eo"], cfg["y"]
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 600 + ci).split(np.zeros(len(y)), y))

        # Primary attribution direction: EO -> EC (where SCZ had v4 drop 0.729->0.692 and PD had missing EC pathology 0.805 vs 0.632)
        lp_fwd = s49.synth_linphys_waveforms_eo2ec(X_eo, l_eo, cfg["lp"])
        w_v4_fwd = s42.synth_eo2ec_v4(X_eo, l_eo, cfg["b_v4"], device)["WaveEdit_v4_ZS"]

        # Deleted residual R = CAR(X_eo) - X_v4_fwd
        R_full = (X_eo - w_v4_fwd).astype(np.float32)
        R_delta = _bandpass_batch(R_full, l_eo, SOS_DELTA)
        R_theta = _bandpass_batch(R_full, l_eo, SOS_THETA)
        R_alpha = _bandpass_batch(R_full, l_eo, SOS_ALPHA)
        R_bg = _bandpass_batch(R_full, l_eo, SOS_BETAGAMMA)
        R_nonalpha = (_bandpass_batch(R_full, l_eo, SOS_NONALPHA_LOW) + _bandpass_batch(R_full, l_eo, SOS_NONALPHA_HIGH)).astype(np.float32)
        X_addback_nonalpha = s24.apply_car((w_v4_fwd + R_nonalpha).astype(np.float32), l_eo)

        # Standalone disease AUROC of deleted residual R (full + 4 bands) via Welch+SPD 5-fold CV
        resid_forensics: Dict[str, Any] = {}
        for rname, rx in (
            ("R_full", R_full),
            ("R_delta_0.5_4Hz", R_delta),
            ("R_theta_4_8Hz", R_theta),
            ("R_alpha_8_13Hz", R_alpha),
            ("R_betagamma_13_45Hz", R_bg),
            ("R_nonalpha", R_nonalpha),
        ):
            pr = _eval_welch_spd_5fold_retrain(rx, l_eo, y, folds, SEED + 700 + ci)
            resid_forensics[rname] = _boot_auroc_ci(y, pr, n_boot, SEED + 710 + ci)

        # Progressive add-back curve X_v4 + alpha * R_full (Welch+SPD locked & retrain + state separability)
        addback_curve = []
        for alpha_ab in (0.0, 0.25, 0.50, 0.75, 1.0):
            x_ab = s24.apply_car((w_v4_fwd + alpha_ab * R_full).astype(np.float32), l_eo)
            p_l = _eval_welch_spd_5fold_locked(X_ec, l_ec, x_ab, l_eo, y, folds, SEED + 720 + ci)
            p_r = _eval_welch_spd_5fold_retrain(x_ab, l_eo, y, folds, SEED + 720 + ci)
            st_s = _eval_state_separability_5fold(x_ab, l_eo, X_ec, l_ec, SEED + 730 + ci)
            addback_curve.append({
                "alpha_addback": alpha_ab,
                "state_separability_auroc": st_s,
                "locked_auroc": round(float(roc_auc_score(y, p_l)), 4),
                "retrain_auroc": round(float(roc_auc_score(y, p_r)), 4),
            })

        # Non-alpha addback state separability
        nonalpha_st_sep = _eval_state_separability_5fold(X_addback_nonalpha, l_eo, X_ec, l_ec, SEED + 740 + ci)

        # Full 10-model (incl. 5 FMs + 2 CNNs) Locked vs Retrained attribution
        arms_10 = {
            "Raw_Source": (X_eo, l_eo),
            "Base_A_Stationary": (lp_fwd["Base_A_Stationary"], l_eo),
            "M4b_ZeroFIR": (lp_fwd["M4b_Biophys14D_ZeroFIR"], l_eo),
            "M5_ZeroFIR": (lp_fwd["M5_Desp_LinearSpec_ZeroFIR"], l_eo),
            "WaveEdit_v4_ZS": (w_v4_fwd, l_eo),
            "AddBack_NonAlpha": (X_addback_nonalpha, l_eo),
            "Deleted_Residual_R": (R_full, l_eo),
        }
        res_10_eo2ec = _eval_10model_locked_and_retrain(
            arms_10, X_ec, l_ec, y, fm_args, device, cnn_epochs, n_boot, seed=SEED + 800 + ci * 50
        )

        # Also check reverse EC -> EO 10-model Locked vs Retrained (especially for SCZ EO-dominant & PD EC-dominant!)
        w_v4_rev = s42.synth_ec2eo_v4(X_ec, l_ec, cfg["b_v4"], device)
        dM_base_rev = np.repeat(cfg["lp"]["mean_dM_rev"], len(y), axis=0)
        w_base_rev = s24.apply_car(s7.synthesize_zerofir(X_ec, l_ec, dM_base_rev, numtaps=129), l_ec)
        R_rev = (X_ec - w_v4_rev).astype(np.float32)
        arms_10_rev = {
            "Raw_Source": (X_ec, l_ec),
            "Base_A_Stationary": (w_base_rev, l_ec),
            "WaveEdit_v4_ZS": (w_v4_rev, l_ec),
            "Deleted_Residual_R": (R_rev, l_ec),
        }
        res_10_ec2eo = _eval_10model_locked_and_retrain(
            arms_10_rev, X_eo, l_eo, y, fm_args, device, cnn_epochs, n_boot, seed=SEED + 900 + ci * 50
        )

        attrib_3way[cname] = {
            "n": int(len(y)),
            "eo2ec_deleted_residual_band_forensics": resid_forensics,
            "eo2ec_progressive_addback_welch_spd": addback_curve,
            "eo2ec_nonalpha_addback_state_sep": nonalpha_st_sep,
            "eo2ec_10model_locked_vs_retrain": res_10_eo2ec,
            "ec2eo_10model_locked_vs_retrain": res_10_ec2eo,
        }
        lk = res_10_eo2ec["locked_probe"]
        rt = res_10_eo2ec["retrained_probe"]
        print(
            f"  [3-Way {cname} EO->EC All10] Locked: Raw={lk['Raw_Source']['mean10_auroc']:.3f}, M5={lk['M5_ZeroFIR']['mean10_auroc']:.3f}, v4={lk['WaveEdit_v4_ZS']['mean10_auroc']:.3f}, +NonA={lk['AddBack_NonAlpha']['mean10_auroc']:.3f}, RealEC={lk['Real_Target']['mean10_auroc']:.3f} | "
            f"Retrain: Raw={rt['Raw_Source']['mean10_auroc']:.3f}, v4={rt['WaveEdit_v4_ZS']['mean10_auroc']:.3f}, +NonA={rt['AddBack_NonAlpha']['mean10_auroc']:.3f}, R_only={rt['Deleted_Residual_R']['mean10_auroc']:.3f}",
            flush=True,
        )

    return {"pareto_frontier": frontier, "three_way_attribution": attrib_3way}


# =============================================================================
# BLOCK 4 (T2-1 & T2-2 | Q3 & Q9): Hartoyo SNR Control & Duration Decision Curves
# =============================================================================

def _tost_equivalence_paired(diff: np.ndarray, bound: float) -> Dict[str, Any]:
    """Two one-sided t-tests (TOST) for paired differences within [-bound, +bound]."""
    n = len(diff)
    m = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(max(n, 1)))
    if se < 1e-12:
        p_tost = 0.0 if abs(m) < bound else 1.0
    else:
        t1 = (m - (-bound)) / se
        t2 = (bound - m) / se
        p1 = float(stats.t.sf(t1, df=n - 1))
        p2 = float(stats.t.sf(t2, df=n - 1))
        p_tost = max(p1, p2)
    return {
        "mean_diff": round(m, 3),
        "ci90": [round(m - 1.64485 * se, 3), round(m + 1.64485 * se, 3)],
        "bound": bound,
        "tost_p": round(float(p_tost), 4),
        "equivalent": bool(p_tost < 0.05),
    }


def run_block4_damping_control_and_duration_curves(
    d4: Any, ok_dev: np.ndarray, z5: Any, cohorts: Dict[str, Dict[str, Any]],
    b_v4_dev4: Dict[str, Any], router_dev4: Dict[str, Any], device: torch.device, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 4 / T2-1 & T2-2 | Q3 & Q9] Hartoyo Damping vs SNR Control & Edit-vs-Discard Duration Curves ===", flush=True)
    # 4A. T2-2: Hartoyo Overdamped Cutoff vs EO SNR / Broadband Power / Split-Half Reliability
    co4 = d4["cohort_code"].astype(str)
    idx_dev_all = np.flatnonzero(ok_dev)[:200] if smoke else np.flatnonzero(ok_dev)
    idx_3src = np.flatnonzero(ok_dev & (co4 != "tdbrain"))[:150] if smoke else np.flatnonzero(ok_dev & (co4 != "tdbrain"))

    def _fit_m5_op(idx_tr):
        xec = s24.apply_car(d4["X_ec_sub8"][idx_tr].astype(np.float32), d4["len_ec_sub8"][idx_tr].astype(int))
        lec = d4["len_ec_sub8"][idx_tr].astype(int)
        xeo = s24.apply_car(d4["X_eo_sub8"][idx_tr].astype(np.float32), d4["len_eo_sub8"][idx_tr].astype(int))
        leo = d4["len_eo_sub8"][idx_tr].astype(int)
        Mec = s7.compute_mean_log_stft_45(xec, lec).astype(np.float64)
        Meo = s7.compute_mean_log_stft_45(xeo, leo).astype(np.float64)
        Zec = (Mec - Mec.mean(axis=(1, 2), keepdims=True)).reshape(len(idx_tr), 720)
        Zeo = (Meo - Meo.mean(axis=(1, 2), keepdims=True)).reshape(len(idx_tr), 720)
        return Ridge(alpha=100.0).fit(Zeo, Zec - Zeo)

    op_dev4 = _fit_m5_op(idx_dev_all)
    op_3src = _fit_m5_op(idx_3src)

    t22_res = {}
    t22_sets = {
        "EXT5": (z5["X_ec_sub8"].astype(np.float32), z5["len_ec_sub8"].astype(int), z5["X_eo_sub8"].astype(np.float32), z5["len_eo_sub8"].astype(int), z5["age"].astype(np.float64), op_dev4),
        "MDD_AgeMatched_1to1": (cohorts["MDD_AgeMatched_1to1"]["X_ec"], cohorts["MDD_AgeMatched_1to1"]["l_ec"], cohorts["MDD_AgeMatched_1to1"]["X_eo"], cohorts["MDD_AgeMatched_1to1"]["l_eo"], cohorts["MDD_AgeMatched_1to1"]["age"], op_3src),
        "ADHD_AdultAgeMatched_1to1": (cohorts["ADHD_AdultAgeMatched_1to1"]["X_ec"], cohorts["ADHD_AdultAgeMatched_1to1"]["l_ec"], cohorts["ADHD_AdultAgeMatched_1to1"]["X_eo"], cohorts["ADHD_AdultAgeMatched_1to1"]["l_eo"], cohorts["ADHD_AdultAgeMatched_1to1"]["age"], op_3src),
    }
    for sname, (xec, lec, xeo, leo, age, op) in t22_sets.items():
        xec_c, xeo_c = s24.apply_car(xec, lec), s24.apply_car(xeo, leo)
        N = len(lec)
        # Split halves of EO for split-half reliability r_half
        xeo_a, leo_a, xeo_b, leo_b = _split_halves(xeo_c, leo)
        Ma = s7.compute_mean_log_stft_45(xeo_a, leo_a).astype(np.float64).reshape(N, 720)
        Mb = s7.compute_mean_log_stft_45(xeo_b, leo_b).astype(np.float64).reshape(N, 720)
        r_half = np.array([s49._safe_pearsonr(Ma[i], Mb[i]) for i in range(N)], dtype=np.float64)

        prom_ec, prom_eo, iaf_ec, iaf_eo, eo_bb_pow, eo_hf_noise = [np.zeros(N) for _ in range(6)]
        for i in range(N):
            for st_flag, x_arr, l_arr in ((0, xec_c[i], int(lec[i])), (1, xeo_c[i], int(leo[i]))):
                _, psd = signal.welch(x_arr[:l_arr].astype(np.float64), fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
                fr = np.fft.rfftfreq(400, d=1.0 / FS)
                p_occ = np.mean(psd[:, OCC_IDX, :], axis=(0, 1))
                m_ap = ((fr >= 2.0) & (fr <= 6.0)) | ((fr >= 15.0) & (fr <= 40.0))
                sl, ic = np.polyfit(np.log10(fr[m_ap]), np.log10(np.maximum(p_occ[m_ap], 1e-18)), 1)
                m_al = (fr >= 7.0) & (fr <= 14.0)
                flat_al = np.log10(np.maximum(p_occ[m_al], 1e-18)) - (sl * np.log10(fr[m_al]) + ic)
                pk_idx = int(np.argmax(flat_al))
                if st_flag == 0:
                    prom_ec[i] = float(flat_al[pk_idx])
                    iaf_ec[i] = float(fr[m_al][pk_idx])
                else:
                    prom_eo[i] = float(flat_al[pk_idx])
                    iaf_eo[i] = float(fr[m_al][pk_idx])
                    eo_bb_pow[i] = float(np.log10(np.sum(p_occ[(fr >= 1.0) & (fr <= 45.0)]) + 1e-18))
                    eo_hf_noise[i] = float(np.log10((np.sum(p_occ[(fr >= 35.0) & (fr <= 45.0)]) + 1e-18) / (np.sum(p_occ[(fr >= 1.0) & (fr <= 30.0)]) + 1e-18)))

        # EO->EC prediction error (720D residual L2 & IDENTICAL aperiodic-flattened log-STFT IAPF estimator for both Zec & Zhat!)
        Mec = s7.compute_mean_log_stft_45(xec_c, lec).astype(np.float64)
        Meo = s7.compute_mean_log_stft_45(xeo_c, leo).astype(np.float64)
        Zec = (Mec - Mec.mean(axis=(1, 2), keepdims=True)).reshape(N, 720)
        Zeo = (Meo - Meo.mean(axis=(1, 2), keepdims=True)).reshape(N, 720)
        Zhat = Zeo + op.predict(Zeo)
        err_720 = np.linalg.norm(Zec - Zhat, axis=1)

        def _flattened_stft_iaf(Z_mat: np.ndarray) -> np.ndarray:
            """Identical aperiodic-flattened 7-14 Hz occipital peak frequency estimator on 1-45 Hz log-STFT."""
            freqs_stft = np.arange(1.0, 46.0, dtype=np.float64)  # 45 bins: 1..45 Hz
            m_ap_s = ((freqs_stft >= 2.0) & (freqs_stft <= 6.0)) | ((freqs_stft >= 15.0) & (freqs_stft <= 40.0))
            m_al_s = (freqs_stft >= 7.0) & (freqs_stft <= 14.0)
            lf_ap = np.log10(freqs_stft[m_ap_s])
            lf_al = np.log10(freqs_stft[m_al_s])
            f_al = freqs_stft[m_al_s]
            Z3 = Z_mat.reshape(len(Z_mat), 16, 45)[:, OCC_IDX, :].mean(axis=1)
            iafs = np.zeros(len(Z_mat), dtype=np.float64)
            for ii in range(len(Z_mat)):
                sl_s, ic_s = np.polyfit(lf_ap, Z3[ii, m_ap_s], 1)
                fl_s = Z3[ii, m_al_s] - (sl_s * lf_al + ic_s)
                iafs[ii] = float(f_al[int(np.argmax(fl_s))])
            return iafs

        iaf_ec_stft = _flattened_stft_iaf(Zec)
        iaf_hat_stft = _flattened_stft_iaf(Zhat)
        err_iaf = np.abs(iaf_ec_stft - iaf_hat_stft)

        # Restrict to verified EC alpha peak subjects (exact Step 48 criterion: prom_ec > 0.15)
        m_rel = (prom_ec > 0.15) & np.isfinite(age)
        ov = (prom_eo[m_rel] <= 0.05).astype(np.float64)
        X_ctrl = np.column_stack([
            np.ones(int(m_rel.sum())),
            ov,
            (r_half[m_rel] - r_half[m_rel].mean()) / max(r_half[m_rel].std(), 1e-6),
            (eo_bb_pow[m_rel] - eo_bb_pow[m_rel].mean()) / max(eo_bb_pow[m_rel].std(), 1e-6),
            (eo_hf_noise[m_rel] - eo_hf_noise[m_rel].mean()) / max(eo_hf_noise[m_rel].std(), 1e-6),
            (age[m_rel] - age[m_rel].mean()) / max(age[m_rel].std(), 1e-6),
        ])
        b_iaf_raw, _, p_iaf_raw = _ols_with_tstat(err_iaf[m_rel], X_ctrl[:, :2])
        b_iaf_adj, _, p_iaf_adj = _ols_with_tstat(err_iaf[m_rel], X_ctrl)
        b_720_adj, _, p_720_adj = _ols_with_tstat(err_720[m_rel], X_ctrl)

        # Continuous prom_eo (damping depth) controlling for r_half, bb_pow, hf_noise, age
        X_cont = X_ctrl.copy()
        X_cont[:, 1] = (prom_eo[m_rel] - prom_eo[m_rel].mean()) / max(prom_eo[m_rel].std(), 1e-6)
        bc_iaf, _, pc_iaf = _ols_with_tstat(err_iaf[m_rel], X_cont)

        # Matched-reliability stratification (restrict to high EO reliability r_half >= median)
        med_r = float(np.median(r_half[m_rel]))
        m_hi_r = m_rel & (r_half >= med_r)
        ov_hi = prom_eo[m_hi_r] <= 0.05
        p_mw_hi = float(stats.mannwhitneyu(err_iaf[m_hi_r][ov_hi], err_iaf[m_hi_r][~ov_hi])[1]) if (ov_hi.sum() >= 3 and (~ov_hi).sum() >= 3) else 1.0

        t22_res[sname] = {
            "n_reliable_ec_alpha": int(m_rel.sum()),
            "n_overdamped": int(ov.sum()),
            "iapf_mae_unadj_beta_hz": round(float(b_iaf_raw[1]), 3),
            "iapf_mae_unadj_p": float(f"{float(p_iaf_raw[1]):.4e}"),
            "iapf_mae_adj_snr_rel_age_beta_hz": round(float(b_iaf_adj[1]), 3),
            "iapf_mae_adj_p": float(f"{float(p_iaf_adj[1]):.4e}"),
            "iapf_mae_cont_prom_adj_beta_per_sd": round(float(bc_iaf[1]), 3),
            "iapf_mae_cont_prom_adj_p": float(f"{float(pc_iaf[1]):.4e}"),
            "err720_adj_beta": round(float(b_720_adj[1]), 3),
            "err720_adj_p": float(f"{float(p_720_adj[1]):.4e}"),
            "high_reliability_stratum_over_mae": round(float(err_iaf[m_hi_r][ov_hi].mean()), 3) if ov_hi.sum() > 0 else None,
            "high_reliability_stratum_sub_mae": round(float(err_iaf[m_hi_r][~ov_hi].mean()), 3) if (~ov_hi).sum() > 0 else None,
            "high_reliability_stratum_mw_p": float(f"{p_mw_hi:.4e}"),
        }
        print(f"  [T2-2 Damping vs SNR {sname}] Overdamped IAPF beta: unadj={b_iaf_raw[1]:+.2f} Hz -> adj(SNR+rel+age)={b_iaf_adj[1]:+.2f} Hz (p={p_iaf_adj[1]:.2e})", flush=True)

    # 4B. T2-1: Clinical Duration Edit-vs-Discard Decision Curves
    # (i) EXT5 (n=260, adult4=211) controlled mixed streams: duration in {8s(2w), 16s(4w), 32s(8w)} x EO frac in {0.25, 0.50, 0.75}
    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    gate_mode = str(router_dev4["selected_gate_mode"])
    p_low = float(router_dev4["selected_p_low"])
    gamma = float(router_dev4["selected_gamma"])

    # Fit locked EC brain-age Ridge on DEV4 (welch_165d + welch_si85d) for fast, exact multi-condition duration titration
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev_all].astype(np.float32), d4["len_ec_sub8"][idx_dev_all].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev_all].astype(int)
    age_tr = d4["age"][idx_dev_all].astype(np.float64)
    w165_tr = s44._extract_welch165(xec_tr, lec_tr).astype(np.float64)
    sc_age = StandardScaler().fit(w165_tr)
    age_clf = Ridge(alpha=100.0).fit(sc_age.transform(w165_tr), age_tr)
    fallback_age = float(np.mean(age_tr))

    xec5 = s24.apply_car(z5["X_ec_sub8"].astype(np.float32), z5["len_ec_sub8"].astype(int))
    xeo5 = s24.apply_car(z5["X_eo_sub8"].astype(np.float32), z5["len_eo_sub8"].astype(int))
    age5 = z5["age"].astype(np.float64)
    coh5 = z5["cohort_code"].astype(str)
    m_a4 = coh5 != "ds003490"
    v4_eo5 = s42.synth_eo2ec_v4(xeo5, z5["len_eo_sub8"].astype(int), b_v4_dev4, device)["WaveEdit_v4_ZS"]
    v4_ec5 = s42.synth_eo2ec_v4(xec5, z5["len_ec_sub8"].astype(int), b_v4_dev4, device)["WaveEdit_v4_ZS"]
    desp_eo5 = s24.apply_car(s7.apply_short_window_compression(xeo5, z5["len_eo_sub8"].astype(int), kappa=1.5), z5["len_eo_sub8"].astype(int))
    desp_ec5 = s24.apply_car(s7.apply_short_window_compression(xec5, z5["len_ec_sub8"].astype(int), kappa=1.5), z5["len_ec_sub8"].astype(int))

    # Pre-score windows on EXT5 EC & EO once
    N5 = len(age5)
    ps_ec5, m4_ec5, ps_eo5, m4_eo5 = [], [], [], []
    for i in range(N5):
        p1, _, m1 = s49._score_windows_m4(xec5[i, : int(z5["len_ec_sub8"][i])], det_b, oc_b, gate_mode)
        p2, _, m2 = s49._score_windows_m4(xeo5[i, : int(z5["len_eo_sub8"][i])], det_b, oc_b, gate_mode)
        ps_ec5.append(p1)
        m4_ec5.append(m1)
        ps_eo5.append(p2)
        m4_eo5.append(m2)

    dur_grid_ext5: Dict[str, Any] = {}
    len_ec5 = z5["len_ec_sub8"].astype(int)
    len_eo5 = z5["len_eo_sub8"].astype(int)
    # Exact achievable (n_win, n_eo) cells only — zero rounding label mismatch!
    exact_cells = [
        (2, 1, 50), (2, 2, 100),
        (4, 1, 25), (4, 2, 50), (4, 3, 75), (4, 4, 100),
        (8, 2, 25), (8, 4, 50), (8, 6, 75), (8, 8, 100),
    ]
    for n_win, n_eo, eo_pct in exact_cells:
            n_ec = n_win - n_eo
            key = f"dur{n_win*4}s_eo{eo_pct}"
            elig = (len_ec5 >= n_ec) & (len_eo5 >= n_eo)
            idx_el = np.flatnonzero(elig)
            n_el = len(idx_el)
            x_raw_m = np.zeros((n_el, n_win, 16, 800), dtype=np.float32)
            x_ed_m = np.zeros((n_el, n_win, 16, 800), dtype=np.float32)
            x_desp_m = np.zeros((n_el, n_win, 16, 800), dtype=np.float32)
            ps_m = np.zeros((n_el, n_win), dtype=np.float64)
            m4_m = np.zeros((n_el, n_win), dtype=np.float64)
            for kk, i in enumerate(idx_el):
                if n_ec > 0:
                    x_raw_m[kk, :n_ec] = xec5[i, :n_ec]
                    x_ed_m[kk, :n_ec] = v4_ec5[i, :n_ec]
                    x_desp_m[kk, :n_ec] = desp_ec5[i, :n_ec]
                    ps_m[kk, :n_ec] = ps_ec5[i][:n_ec]
                    m4_m[kk, :n_ec] = m4_ec5[i][:n_ec]
                if n_eo > 0:
                    x_raw_m[kk, n_ec:] = xeo5[i, :n_eo]
                    x_ed_m[kk, n_ec:] = v4_eo5[i, :n_eo]
                    x_desp_m[kk, n_ec:] = desp_eo5[i, :n_eo]
                    ps_m[kk, n_ec:] = ps_eo5[i][:n_eo]
                    m4_m[kk, n_ec:] = m4_eo5[i][:n_eo]

            # Method 1: M4 Soft-DtE (100% retention)
            w_m4 = s42.soft_dte_margin_weight(m4_m, p_low=p_low, gamma=gamma).astype(np.float32)
            x_soft_m4 = (1.0 - w_m4[:, :, None, None]) * x_desp_m + w_m4[:, :, None, None] * x_ed_m
            x_soft_m4 -= x_soft_m4.mean(axis=2, keepdims=True)
            pred_m4 = age_clf.predict(sc_age.transform(s44._extract_welch165(x_soft_m4, np.full(n_el, n_win, dtype=int))))

            age_el = age5[idx_el]
            m_a4_el = m_a4[idx_el]
            res_cell = {"n_eligible_ext5": int(n_el), "n_eligible_adult4": int(m_a4_el.sum()), "n_ec_win": int(n_ec), "n_eo_win": int(n_eo)}
            for dname, score_m in (("Discard_pspec", ps_m), ("Discard_M4", m4_m)):
                keep_mask = score_m < 0.50
                surv = np.zeros(n_el, dtype=bool)
                pred_d = np.full(n_el, fallback_age, dtype=np.float64)
                for kk in range(n_el):
                    ki = np.flatnonzero(keep_mask[kk])
                    if len(ki) > 0:
                        surv[kk] = True
                        xi = x_desp_m[kk, ki][None, :, :, :]
                        fi = s44._extract_welch165(xi, np.array([len(ki)], dtype=int))
                        pred_d[kk] = float(age_clf.predict(sc_age.transform(fi))[0])
                ae_m4_a4 = np.abs(pred_m4[m_a4_el] - age_el[m_a4_el])
                ae_d_a4 = np.abs(pred_d[m_a4_el] - age_el[m_a4_el])
                surv_a4 = surv[m_a4_el]
                diff_all = ae_m4_a4 - ae_d_a4  # negative = M4-Soft-DtE better
                res_cell[dname] = {
                    "retention_all_ext5": round(float(surv.mean()), 4),
                    "retention_adult4": round(float(surv_a4.mean()), 4),
                    "mae_m4_soft_dte_adult4": round(float(ae_m4_a4.mean()), 3),
                    "mae_discard_all_with_fallback_adult4": round(float(ae_d_a4.mean()), 3),
                    "mae_discard_survivors_only_adult4": round(float(ae_d_a4[surv_a4].mean()), 3) if surv_a4.any() else None,
                    "mae_m4_on_same_survivors_adult4": round(float(ae_m4_a4[surv_a4].mean()), 3) if surv_a4.any() else None,
                    "tost_all_adult4_05yr": _tost_equivalence_paired(diff_all, bound=0.5),
                    "tost_survivors_adult4_05yr": _tost_equivalence_paired(ae_m4_a4[surv_a4] - ae_d_a4[surv_a4], bound=0.5) if int(surv_a4.sum()) >= 5 else None,
                }
            dur_grid_ext5[key] = res_cell

    # (ii) PsyEEG 999 CONTIGUOUS PREFIX duration exclusion curve (8s, 16s, 32s, 48s, 64s, full),
    # strictly requiring n_wins >= max_w for each finite duration so denominators are genuine eligible records!
    n_hosp = 80 if smoke else 1000
    with open(s25b.PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    sel_rows, _, _ = s27.sample_psyeeg_exact_strata(all_rows, n_target=n_hosp, seed=SEED_HOSP)
    def _edf_dt_key(p: Path) -> str:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", p.stem)
        return m.group(1) if m else p.name

    tasks = []
    for r in sel_rows:
        pdir = s25b.PSYEEG_COLLATE / r["patient_id"].strip()
        edfs = sorted(pdir.glob("*.edf"), key=_edf_dt_key) if pdir.is_dir() else []
        if edfs:
            tasks.append((len(tasks), str(edfs[0])))
    with ProcessPoolExecutor(max_workers=12) as ex:
        loaded_h = list(ex.map(s49._worker_load_and_score_hosp_edf, tasks, chunksize=8))
    mu_s, sd_s, clf_s = det_b
    mu_o, sd_o, clf_o = oc_b
    psyeeg_dur = {}
    ok_h_all = [r for r in loaded_h if r["ok"] and r["n_wins"] >= 2]
    for dtag, max_w in (("8s", 2), ("16s", 4), ("32s", 8), ("48s", 12), ("64s", 16), ("full", None)):
        ok_h = ok_h_all if max_w is None else [r for r in ok_h_all if r["n_wins"] >= max_w]
        ex0_ps, ex0_m4, lt2_ps, lt2_m4 = 0, 0, 0, 0
        for r in ok_h:
            df_w = r["det_feats"] if max_w is None else r["det_feats"][:max_w]
            oc_w = r["oc_feats"] if max_w is None else r["oc_feats"][:max_w]
            ps = clf_s.predict_proba(np.nan_to_num((df_w - mu_s) / sd_s))[:, 1]
            po = clf_o.predict_proba(np.nan_to_num((oc_w - mu_o[None, :]) / sd_o[None, :]))[:, 1]
            pm4 = s44.combine_conjoint_prob(ps, po, gate_mode)
            k_ps = int(np.sum(ps < 0.50))
            k_m4 = int(np.sum(pm4 < 0.50))
            if k_ps == 0:
                ex0_ps += 1
            if k_m4 == 0:
                ex0_m4 += 1
            if k_ps < 2:
                lt2_ps += 1
            if k_m4 < 2:
                lt2_m4 += 1
        nh = len(ok_h)
        psyeeg_dur[dtag] = {
            "n_eligible_records": int(nh),
            "contiguous_prefix_windows": max_w,
            "pspec_zero_win_excl_rate": round(ex0_ps / nh, 4) if nh > 0 else None,
            "m4_zero_win_excl_rate": round(ex0_m4 / nh, 4) if nh > 0 else None,
            "pspec_lt2_win_rate": round(lt2_ps / nh, 4) if nh > 0 else None,
            "m4_lt2_win_rate": round(lt2_m4 / nh, 4) if nh > 0 else None,
        }

    return {
        "t22_damping_vs_snr_control": t22_res,
        "t21_ext5_mixed_duration_decision_curves": dur_grid_ext5,
        "t21_psyeeg_duration_exclusion_curves": psyeeg_dur,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated subset of b1,b2,b3,b4 or all")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    blocks = {"b1", "b2", "b3", "b4"} if args.only == "all" else {x.strip() for x in args.only.split(",") if x.strip()}
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    n_boot = 200 if args.smoke else 2000
    cnn_epochs = 4 if args.smoke else 15

    # Verify locked checkpoint SHA-256 start & end
    p_v4_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_v4_3src = CKPT_V4_DIR / "waveedit_v4_3src_loco_locked.pt"
    p_router_dev4 = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {
        "v4_dev4": _sha256_file(p_v4_dev4),
        "v4_3src": _sha256_file(p_v4_3src),
        "router_dev4": _sha256_file(p_router_dev4),
    }

    print(f"Step 51 started | smoke={args.smoke} | blocks={sorted(blocks)} | device={device} | n_boot={n_boot}", flush=True)
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    za = np.load(RES_DIR / "waveform_aseeg_sub8ep.npz", allow_pickle=True)
    assert np.array_equal(d4["anon_person_id"], z5["dev4_anon_person_id"])
    assert len(np.unique(d4["anon_person_id"])) == len(d4["anon_person_id"])
    assert len(np.unique(z5["anon_person_id"])) == len(z5["anon_person_id"])
    assert len(np.unique(za["anon_person_id"])) == len(za["anon_person_id"])
    # Cross-cohort bare global person-ID disjointness check (zero DEV4/EXT5/ASEEG subject overlap)
    dev_ids = set(int(x) for x in d4["anon_person_id"].tolist())
    ext5_ids = set(int(x) for x in z5["anon_person_id"].tolist())
    aseeg_ids = set(int(x) for x in za["anon_person_id"].tolist())
    assert len(dev_ids & ext5_ids) == 0, f"Bare person_id overlap DEV4 vs EXT5: {len(dev_ids & ext5_ids)}"
    assert len(dev_ids & aseeg_ids) == 0, f"Bare person_id overlap DEV4 vs ASEEG: {len(dev_ids & aseeg_ids)}"
    assert len(ext5_ids & aseeg_ids) == 0, f"Bare person_id overlap EXT5 vs ASEEG: {len(ext5_ids & aseeg_ids)}"
    assert len(set(d4["cohort_code"].astype(str).tolist()) & set(z5["cohort_code"].astype(str).tolist())) == 0
    assert "aseeg" not in set(d4["cohort_code"].astype(str).tolist())

    co4 = d4["cohort_code"].astype(str)
    lbl4 = z5["dev4_label_code"].astype(str)
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_v4_dev4, device)
    b_v4_3src = s42.load_waveedit_v4_checkpoint(p_v4_3src, device)
    assert "tdbrain" not in set(b_v4_3src["c_src"]), "3SRC v4 checkpoint must exclude TDBRAIN!"
    ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)
    router_dev4 = torch.load(p_router_dev4, map_location="cpu", weights_only=False)

    # Assemble paired clinical cohorts cleanly when needed by b1, b3, or b4
    cohorts_map: Dict[str, Dict[str, Any]] = {}
    if blocks & {"b1", "b3", "b4"}:
        idx_dev_lp = np.flatnonzero(ok_dev)[:200] if args.smoke else np.flatnonzero(ok_dev)
        idx_3src_lp = np.flatnonzero(ok_dev & (co4 != "tdbrain"))[:150] if args.smoke else np.flatnonzero(ok_dev & (co4 != "tdbrain"))
        lp_dev4 = s49._fit_linphys_models_on_dev4(
            d4["X_ec_sub8"][idx_dev_lp], d4["len_ec_sub8"][idx_dev_lp].astype(int),
            d4["X_eo_sub8"][idx_dev_lp], d4["len_eo_sub8"][idx_dev_lp].astype(int),
        )
        lp_3src = s49._fit_linphys_models_on_dev4(
            d4["X_ec_sub8"][idx_3src_lp], d4["len_ec_sub8"][idx_3src_lp].astype(int),
            d4["X_eo_sub8"][idx_3src_lp], d4["len_eo_sub8"][idx_3src_lp].astype(int),
        )
        router_3src_b3 = s50._fit_3src_router_zero_tdbrain(d4, ok_dev) if "b3" in blocks else None
        for cname, pos_lbl, min_a in (("MDD_AgeMatched_1to1", "MDD", None), ("ADHD_AdultAgeMatched_1to1", "ADHD", 18.0)):
            m_td = (co4 == "tdbrain") & np.isin(lbl4, [pos_lbl, "HC"])
            xec, lec = d4["X_ec_sub8"][m_td].astype(np.float32), d4["len_ec_sub8"][m_td].astype(int)
            xeo, leo = d4["X_eo_sub8"][m_td].astype(np.float32), d4["len_eo_sub8"][m_td].astype(int)
            yt, aget = (lbl4[m_td] == pos_lbl).astype(int), d4["age"][m_td].astype(np.float64)
            usable = np.array([s32.qc_valid_subject(xec[i], lec[i], xeo[i], leo[i]) for i in range(len(yt))])
            keep0 = usable & ((2 * (np.minimum(lec, leo) // 2)) >= 4)
            xec, lec, xeo, leo, yt, aget = xec[keep0], lec[keep0], xeo[keep0], leo[keep0], yt[keep0], aget[keep0]
            idx_am, pair_am = s49._greedy_age_match_1to1_pairs(yt, aget, caliper_yr=2.5, min_age=min_a)
            if args.smoke:
                m_kp = pair_am < 20
                idx_am, pair_am = idx_am[m_kp], pair_am[m_kp]
            cohorts_map[cname] = {
                "X_ec": xec[idx_am], "l_ec": lec[idx_am], "X_eo": xeo[idx_am], "l_eo": leo[idx_am],
                "y": yt[idx_am], "age": aget[idx_am], "pair_ids": pair_am, "b_v4": b_v4_3src, "lp": lp_3src,
                "det_bundle": router_3src_b3["det_bundle"] if router_3src_b3 is not None else None,
            }

        m_pd = z5["cohort_code"].astype(str) == "ds003490"
        y_pd = (z5["label_code"][m_pd].astype(str) == "PARKINSON").astype(int)
        cohorts_map["PD_ds003490"] = {
            "X_ec": z5["X_ec_sub8"][m_pd].astype(np.float32), "l_ec": z5["len_ec_sub8"][m_pd].astype(int),
            "X_eo": z5["X_eo_sub8"][m_pd].astype(np.float32), "l_eo": z5["len_eo_sub8"][m_pd].astype(int),
            "y": y_pd, "age": z5["age"][m_pd].astype(np.float64), "pair_ids": None, "b_v4": b_v4_dev4, "lp": lp_dev4,
            "det_bundle": router_dev4["det_bundle"],
        }
        ya_all = (za["label_code"].astype(str) == "SCZ").astype(int)
        idx_scz = np.concatenate([np.flatnonzero(ya_all == 1)[:18], np.flatnonzero(ya_all == 0)[:18]]) if args.smoke else np.arange(len(ya_all))
        cohorts_map["SCZ_ASEEG"] = {
            "X_ec": za["X_ec_sub8"][idx_scz].astype(np.float32), "l_ec": za["len_ec_sub8"][idx_scz].astype(int),
            "X_eo": za["X_eo_sub8"][idx_scz].astype(np.float32), "l_eo": za["len_eo_sub8"][idx_scz].astype(int),
            "y": ya_all[idx_scz], "age": za["age"][idx_scz].astype(np.float64), "pair_ids": None, "b_v4": b_v4_dev4, "lp": lp_dev4,
            "det_bundle": router_dev4["det_bundle"],
        }
        z3478 = np.load(EXT_CACHE / "ds003478_paired_mdd.npz", allow_pickle=True)
        y34_all = z3478["y"].astype(int)
        idx_34 = np.concatenate([np.flatnonzero(y34_all == 1)[:15], np.flatnonzero(y34_all == 0)[:25]]) if args.smoke else np.arange(len(y34_all))
        cohorts_map["ds003478_Paired_MDD"] = {
            "X_ec": z3478["x_ec"][idx_34].astype(np.float32), "l_ec": z3478["n_ep_ec"][idx_34].astype(int),
            "X_eo": z3478["x_eo"][idx_34].astype(np.float32), "l_eo": z3478["n_ep_eo"][idx_34].astype(int),
            "y": z3478["y"][idx_34].astype(int), "age": z3478["age"][idx_34].astype(np.float64), "pair_ids": None,
            "b_v4": b_v4_dev4, "lp": lp_dev4, "det_bundle": router_dev4["det_bundle"],
        }

    result: Dict[str, Any] = {
        "meta": {
            "step": "step51_q4_q6_q8_q9_audit",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "smoke": bool(args.smoke),
            "blocks": sorted(blocks),
            "device": str(device),
            "n_boot": int(n_boot),
            "cnn_epochs": int(cnn_epochs),
            "locked_sha256_before": sha_before,
        }
    }

    if "b1" in blocks:
        mumtaz = load_mumtaz_clean_paired()
        result["b1_t11_disease_state_interaction"] = run_block1_disease_state_interaction(
            d4, z5, ok_dev, cohorts_map, mumtaz, n_boot=n_boot
        )

    if "b2" in blocks:
        result["b2_t12_isorecall_safety_and_vuln"] = run_block2_isorecall_safety_and_vulnerability(
            d4, ok_dev, z5, za, b_v4_dev4, router_dev4, device, n_boot=n_boot, smoke=args.smoke
        )

    if "b3" in blocks:
        print("  Loading 5 frozen EEG foundation models for Block 3...", flush=True)
        lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
        ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
        biot_m = s9.load_frozen_biot(device)
        cb_m = s9.load_frozen_cbramod(device)
        nrvq_dec, nrvq_sc = s9.load_frozen_neurorvq(device)
        for m_fm in (lb_m, ep_m, biot_m, cb_m, nrvq_dec):
            m_fm.eval()
        fm_args = (lb_m, lb_ch, ep_m, ep_cids, m200_256, biot_m, cb_m, nrvq_dec, nrvq_sc, device)
        result["b3_t13_frontier_and_3way_attribution"] = run_block3_frontier_and_3way_attribution(
            cohorts_map, fm_args, device, cnn_epochs=cnn_epochs, n_boot=n_boot, smoke=args.smoke
        )

    if "b4" in blocks:
        result["b4_t21_t22_damping_and_duration"] = run_block4_damping_control_and_duration_curves(
            d4, ok_dev, z5, cohorts_map, b_v4_dev4, router_dev4, device, n_boot=n_boot, smoke=args.smoke
        )

    sha_after = {
        "v4_dev4": _sha256_file(p_v4_dev4),
        "v4_3src": _sha256_file(p_v4_3src),
        "router_dev4": _sha256_file(p_router_dev4),
    }
    assert sha_before == sha_after, f"Locked checkpoint modified! {sha_before} vs {sha_after}"
    result["meta"]["locked_sha256_after"] = sha_after
    result["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

    out_path = Path(args.out) if args.out else (OUT_SMOKE_JSON if args.smoke else OUT_JSON)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Step 51 completed in {result['meta']['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
