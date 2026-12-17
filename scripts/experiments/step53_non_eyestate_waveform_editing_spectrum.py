#!/usr/bin/env python3
"""
Step 53: Unified Raw-Waveform Standardization Spectrum Across Physiological States
         (Eye State Anchor vs Sleep Deprivation vs 2-Hour Cognitive Fatigue vs Active Cognitive Task)

Contract: spec/plans/eeg_waveform_editing/step53_non_eyestate_waveform_editing_contract_20261214.md

Blocks (`--only` comma-separated: s0_eye,s1_sleep,s2_fatigue,s3_task or all):
  s0_eye     : Anchor 0 — EXT5 (n=260 / adult4 n=211) EO -> EC using locked DEV4 WaveEdit-v4 & M5_ZeroFIR
               evaluated on the EXACT SAME unified 5-FM alignment, subject retrieval, & 10-decoder drift metrics.
  s1_sleep   : State 1 — ds004902 Sleep Deprivation (100% external to DEV4; fixed EC n=36 & fixed EO n=68):
               - Strict 5-fold CV waveform editing (M1_MeanShift_ZeroFIR, WaveEdit_Phys, WaveEdit_Full,
                 SingleSubj_EA, Cov_Recenter, Cohort_EA) for BOTH SD -> NS and NS -> SD.
               - Downstream 1A: Locked DEV4 10-decoder Brain-Age & Sex within-subject SD drift recovery (SD -> NS).
               - Downstream 1B: Cross-state eye-state spectral mimicry rescue on closed-eyes SD (p_spec 36.6% -> ?).
               - Downstream 1C: Strictly nested inner-OOF waveform-level + 5-FM behavioral vigilance substitutability
                 (PVT_RT_SD, SSS, KSS, PANAS) on NS -> SD.
  s2_fatigue : State 2 — Dortmund 2-Hour Cognitive Fatigue (n=608 fixed EC & n=608 fixed EO; Age 20-70 & Sex):
               - Strict Leave-Dortmund-Out (LDO3 = DEV4 without dortmund; ZERO Dortmund overlap asserted!)
                 10 frozen Brain-Age decoders & 10 frozen Sex decoders (3 trad + 5 frozen FMs + 2 CNNs).
               - Strict 5-fold CV waveform editing for Post -> Pre and Pre -> Post (including full WaveEdit_Full).
               - Evaluates Brain-Age MAE + within-subject fatigue drift + ICC, Sex AUROC/Brier/drift, 5-FM alignment.
  s3_task    : State 3 — Mumtaz Active Visual Oddball Cognitive Task (n=44: 27 MDD / 17 HC; 100% external):
               - Strict Stratified 5-fold CV bidirectional frozen 10-decoder MDD transfer (TASK -> EO & EO -> TASK)
                 AND Retrain-All-10 pathology-erasure / exogenous-information-absence audit.

Zero writes to /data0, spec/decisions.md, or locked checkpoints (SHA-256 verified before & after).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import glob
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
DS4902_ROOT = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg_route_b/ds004902")
DORTMUND_CSV = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/dortmund/records.csv")
OUT_JSON = RES_DIR / "step53_non_eyestate_waveform_editing_audit.json"
OUT_SMOKE_JSON = RES_DIR / "step53_non_eyestate_waveform_editing_audit_smoke.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50
import step51_q4_q6_q8_q9_disentangle_safety_attribution as s51
import step52_q1_q7_q8_q10_envelope_tta_crosspd_state2 as s52

SEED = 20261214
ALL10_MODELS = s50.ALL10_MODELS
BACKBONES_8 = s50.BACKBONES_8
FM_NAMES = tuple(s24.FM_NAMES)
TRAD_ML = tuple(s24.TRAD_ML)
CNNS = tuple(s24.CNNS)
RIDGE_ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)


EXPECTED_LOCKED_SHA256 = {
    "v4_dev4": "c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199",
    "router_dev4": "b110d6c9cb65d8597a443d68e79e6ac5cc9a38969d57a995d1c7ef72d475c7f7",
}


def _apply_5fold_inductive_cohort_ea(
    X_in: np.ndarray, L_in: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Strictly inductive 5-fold Cohort EA: estimate R_bar ONLY on tr, apply to va (zero va covariance leakage)."""
    Xc = s24.apply_car(X_in.astype(np.float32), L_in)
    out = np.zeros_like(Xc, dtype=np.float32)
    for tr, va in folds:
        _, R_tr = s52.apply_cohort_ea(Xc[tr], L_in[tr])
        out[va], _ = s52.apply_cohort_ea(Xc[va], L_in[va], R_ref=R_tr)
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sqrt_spd(R: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    R_sym = 0.5 * (R + R.T)
    tr = float(np.trace(R_sym)) / R_sym.shape[0]
    R_reg = R_sym + max(eps * tr, 1e-8) * np.eye(R_sym.shape[0])
    ew, ev = linalg.eigh(R_reg)
    ew = np.maximum(ew, 1e-8)
    return (ev @ np.diag(np.sqrt(ew)) @ ev.T).astype(np.float64)


def apply_cov_recenter_waveform(
    X_src: np.ndarray, L_src: np.ndarray, R_src: np.ndarray, R_tgt: np.ndarray
) -> np.ndarray:
    """Unsupervised spatial covariance recentering into target state frame: R_tgt^{1/2} R_src^{-1/2} X."""
    Xc = s24.apply_car(X_src, L_src)
    W = (_sqrt_spd(R_tgt) @ s52._inv_sqrt_spd(R_src)).astype(np.float32)
    out = np.zeros_like(Xc, dtype=np.float32)
    for i in range(len(Xc)):
        li = int(L_src[i])
        if li > 0:
            y = np.einsum("cd,edt->ect", W, Xc[i, :li])
            out[i, :li] = y - y.mean(axis=1, keepdims=True)
    return out


def _paired_boot_1d(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    """Paired bootstrap of mean(a - b) with two-sided p-value (handles NaN safely)."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(va) & np.isfinite(vb)
    va, vb = va[ok], vb[ok]
    n = len(va)
    if n < 3:
        return {"n": int(n), "mean_a": None, "mean_b": None, "delta": None, "ci95": None, "p": None}
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    p_two = float(2.0 * min((np.sum(means <= 0.0) + 1) / (n_boot + 1), (np.sum(means >= 0.0) + 1) / (n_boot + 1)))
    return {
        "n": int(n),
        "mean_a": round(float(va.mean()), 4),
        "mean_b": round(float(vb.mean()), 4),
        "delta": round(obs, 4),
        "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "p": round(min(1.0, p_two), 4),
    }


def _fit_inner_cv_ridge_dm(
    Z_tr: np.ndarray, dM_tr_flat: np.ndarray, seed: int
) -> Tuple[Ridge, float]:
    """Select Ridge alpha strictly inside tr via 5-fold (or 3-fold if small N) inner CV minimizing MSE."""
    n = len(Z_tr)
    n_sp = 5 if n >= 25 else max(2, min(3, n // 4))
    kf_in = KFold(n_splits=n_sp, shuffle=True, random_state=seed)
    splits = list(kf_in.split(np.arange(n)))
    best_a, best_mse = 1000.0, 1e18
    for a in RIDGE_ALPHAS:
        mse_s = 0.0
        for itr, iva in splits:
            m = Ridge(alpha=a).fit(Z_tr[itr], dM_tr_flat[itr])
            pred = m.predict(Z_tr[iva])
            mse_s += float(np.mean((pred - dM_tr_flat[iva]) ** 2))
        if mse_s < best_mse:
            best_mse, best_a = mse_s, a
    return Ridge(alpha=best_a).fit(Z_tr, dM_tr_flat), float(best_a)


def _fit_and_synth_waveedit_fold(
    X_s_tr: np.ndarray, L_s_tr: np.ndarray,
    X_t_tr: np.ndarray, L_t_tr: np.ndarray,
    X_s_va: np.ndarray, L_s_va: np.ndarray,
    device: torch.device, we_epochs: int, seed: int, run_neural: bool = True
) -> Dict[str, Any]:
    """
    Fit ALL unsupervised state waveform editors STRICTLY inside training fold `tr` and synthesize `va`:
      - Cov_Recenter: R_tgt^{1/2} R_src^{-1/2} X_src
      - M1_MeanShift_ZeroFIR: group mean log-STFT difference zero-phase FIR
      - WaveEdit_Phys: scale-invariant inner-CV Ridge log-STFT + zero-phase FIR
      - WaveEdit_Full: WaveEdit_Phys Stage 1 + ScaleEquivariantWaveEdit (artifact-free is_reverse=True loss)
                       trained strictly inside an 85/15 subject-isolated split of `tr`!
    """
    Xs_tr = s24.apply_car(X_s_tr.astype(np.float32), L_s_tr)
    Xt_tr = s24.apply_car(X_t_tr.astype(np.float32), L_t_tr)
    Xs_va = s24.apply_car(X_s_va.astype(np.float32), L_s_va)

    R_src = s52._compute_mean_ea_cov(Xs_tr, L_s_tr)
    R_tgt = s52._compute_mean_ea_cov(Xt_tr, L_t_tr)
    w_cov = apply_cov_recenter_waveform(Xs_va, L_s_va, R_src, R_tgt)

    M_s_tr = s7.compute_mean_log_stft_45(Xs_tr, L_s_tr).astype(np.float64)
    M_t_tr = s7.compute_mean_log_stft_45(Xt_tr, L_t_tr).astype(np.float64)
    M_s_va = s7.compute_mean_log_stft_45(Xs_va, L_s_va).astype(np.float64)
    Z_s_tr = (M_s_tr - M_s_tr.mean(axis=(1, 2), keepdims=True)).reshape(len(Xs_tr), 720)
    Z_s_va = (M_s_va - M_s_va.mean(axis=(1, 2), keepdims=True)).reshape(len(Xs_va), 720)
    dM_tr = (M_t_tr - M_s_tr).astype(np.float64)

    # M1: population mean shift ZeroFIR
    dM_mean = np.repeat(dM_tr.mean(axis=0, keepdims=True), len(Xs_va), axis=0)
    w_m1 = s24.apply_car(s7.synthesize_zerofir(Xs_va, L_s_va, dM_mean, numtaps=129), L_s_va)

    # WaveEdit_Phys: individualized inner-CV Ridge + ZeroFIR
    rg, best_alpha = _fit_inner_cv_ridge_dm(Z_s_tr, dM_tr.reshape(len(Xs_tr), 720), seed)
    dM_va_phys = rg.predict(Z_s_va).reshape(len(Xs_va), 16, 45)
    w_phys = s24.apply_car(s7.synthesize_zerofir(Xs_va, L_s_va, dM_va_phys, numtaps=129), L_s_va)

    w_full = None
    if run_neural:
        if len(Xs_tr) < 12:
            raise ValueError(f"Insufficient training subjects (n={len(Xs_tr)}) for neural WaveEdit_Full without silent fallback.")
        # P0-1 FIX: Strict subject-isolated 85/15 split FIRST; inner alpha selection happens STRICTLY inside itr (and each ktr)!
        rng = np.random.default_rng(seed + 17)
        perm = rng.permutation(len(Xs_tr))
        n_iv = max(3, int(round(0.15 * len(Xs_tr))))
        iva_idx = np.sort(perm[:n_iv])
        itr_idx = np.sort(perm[n_iv:])
        # Inner-OOF Stage-1 predictions on itr: each ktr selects its own alpha independently (ZERO iva/kva leakage!)
        dM_itr_oof = np.zeros((len(itr_idx), 16, 45), dtype=np.float64)
        n_sp_in = 5 if len(itr_idx) >= 25 else max(2, min(3, len(itr_idx) // 4))
        for ki, (ktr, kva) in enumerate(KFold(n_splits=n_sp_in, shuffle=True, random_state=seed + 19).split(np.arange(len(itr_idx)))):
            m_k, _ = _fit_inner_cv_ridge_dm(Z_s_tr[itr_idx[ktr]], dM_tr[itr_idx[ktr]].reshape(len(ktr), 720), seed + 200 + ki)
            dM_itr_oof[kva] = m_k.predict(Z_s_tr[itr_idx[kva]]).reshape(len(kva), 16, 45)
        m_itr_full, _ = _fit_inner_cv_ridge_dm(Z_s_tr[itr_idx], dM_tr[itr_idx].reshape(len(itr_idx), 720), seed + 250)
        dM_iva_pred = m_itr_full.predict(Z_s_tr[iva_idx]).reshape(len(iva_idx), 16, 45)

        X_p_itr = s24.apply_car(s7.synthesize_zerofir(Xs_tr[itr_idx], L_s_tr[itr_idx], dM_itr_oof, numtaps=129), L_s_tr[itr_idx])
        X_p_iva = s24.apply_car(s7.synthesize_zerofir(Xs_tr[iva_idx], L_s_tr[iva_idx], dM_iva_pred, numtaps=129), L_s_tr[iva_idx])
        c_itr = np.array(["state_tr"] * len(itr_idx))
        c_iva = np.array(["state_tr"] * len(iva_idx))

        m_we = s24c.train_waveedit_v2_equiv_ema(
            X_p_itr, Xt_tr[itr_idx], L_s_tr[itr_idx], L_t_tr[itr_idx], c_itr,
            X_p_iva, Xt_tr[iva_idx], L_s_tr[iva_idx], L_t_tr[iva_idx], c_iva,
            device, epochs=we_epochs, batch_size=min(64, max(8, len(itr_idx) * 2)),
            ema_decay=0.98, is_reverse=True, seed=seed + 23,
        )
        w_full = s24.apply_car(q_eq.apply_waveedit_equiv(m_we, w_phys, L_s_va, device), L_s_va)

    return {
        "Cov_Recenter": w_cov,
        "M1_MeanShift_ZeroFIR": w_m1,
        "WaveEdit_Phys": w_phys,
        "WaveEdit_Full": w_full,
        "best_alpha": best_alpha,
    }


def synthesize_5fold_state_arms(
    X_src: np.ndarray, L_src: np.ndarray,
    X_tgt: np.ndarray, L_tgt: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    device: torch.device, we_epochs: int, seed: int
) -> Tuple[Dict[str, np.ndarray], List[float]]:
    """Run strict subject-level 5-fold CV producing out-of-fold edited waveforms for every subject."""
    Xs = s24.apply_car(X_src.astype(np.float32), L_src)
    Xt = s24.apply_car(X_tgt.astype(np.float32), L_tgt)
    arms = {
        "Oracle_Tgt": Xt.copy(),
        "Raw_Src": Xs.copy(),
        "SingleSubj_EA": s52.apply_single_subject_ea(Xs, L_src),
        "Cov_Recenter": np.zeros_like(Xs),
        "M1_MeanShift_ZeroFIR": np.zeros_like(Xs),
        "WaveEdit_Phys": np.zeros_like(Xs),
        "WaveEdit_Full": np.zeros_like(Xs),
    }
    alphas = []
    for fi, (tr, va) in enumerate(folds):
        out_f = _fit_and_synth_waveedit_fold(
            Xs[tr], L_src[tr], Xt[tr], L_tgt[tr], Xs[va], L_src[va],
            device=device, we_epochs=we_epochs, seed=seed + fi * 101, run_neural=True,
        )
        for k in ("Cov_Recenter", "M1_MeanShift_ZeroFIR", "WaveEdit_Phys", "WaveEdit_Full"):
            arms[k][va] = out_f[k]
        alphas.append(out_f["best_alpha"])
    return arms, alphas


def evaluate_unified_waveform_and_5fm_metrics(
    arms_wave: Dict[str, np.ndarray],
    L_src: np.ndarray,
    L_tgt: np.ndarray,
    fm_args: tuple,
    n_boot: int,
    seed: int,
    extra_feats_cache: Optional[Dict[str, Any]] = None,
    folds: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    ref_f7_cov: Optional[Tuple[Dict[str, np.ndarray], np.ndarray]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]]]:
    """
    Unified apples-to-apples representation & waveform audit across ALL 4 physiological states:
      - 720D log-STFT MAE, R2_target, R2_change (scale-invariant z720)
      - Riemannian SPD geodesic distance to Oracle_Tgt
      - Frozen 5-FM (LaBraM, EEGPT, BIOT, CBraMod, NeuroRVQ) standardized L2 distance & cosine similarity to Oracle_Tgt
      - Cross-state subject biometric retrieval (Top-1 & MRR) using the EXACT SAME out-of-fold/reference standardized features
        across 5 FMs and 3 Trad backbones.
    P0-3 FIX: Standardization stats (mu, sd, SPD ref) are strictly fitted on external `ref_f7_cov` (for s0_eye)
              or strictly out-of-fold on `Oracle_Tgt[tr]` (when `folds` is supplied), NEVER on evaluated subjects' own Oracle_Tgt.
    """
    X_tgt = arms_wave["Oracle_Tgt"]
    X_raw = arms_wave["Raw_Src"]
    N = len(L_tgt)

    M_tgt = s7.compute_mean_log_stft_45(X_tgt, L_tgt).astype(np.float64)
    Z_tgt = (M_tgt - M_tgt.mean(axis=(1, 2), keepdims=True)).reshape(N, 720)
    M_raw = s7.compute_mean_log_stft_45(X_raw, L_src).astype(np.float64)
    Z_raw = (M_raw - M_raw.mean(axis=(1, 2), keepdims=True)).reshape(N, 720)
    dZ_true = Z_tgt - Z_raw
    var_tgt = float(np.sum((Z_tgt - Z_tgt.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    var_chg = float(np.sum((dZ_true - dZ_true.mean(axis=0, keepdims=True)) ** 2)) + 1e-12

    # Extract 7 stateless backbones + SPD cov for every arm once
    feats_by_arm: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]] = {}
    for aname, w in arms_wave.items():
        if extra_feats_cache is not None and aname in extra_feats_cache:
            feats_by_arm[aname] = extra_feats_cache[aname]
        else:
            L_use = L_tgt if aname == "Oracle_Tgt" else L_src
            feats_by_arm[aname] = s50._extract_stateless_7_and_cov(w, L_use, fm_args)

    f7_tgt, cov_tgt = feats_by_arm["Oracle_Tgt"]

    # Build strictly out-of-fold or external-reference standardization params for every subject & backbone
    if ref_f7_cov is not None:
        f7_ref, cov_ref = ref_f7_cov
        spd_ref_fixed = s14.riemannian_mean(cov_ref)
        bb_mu_fixed = {bb: f7_ref[bb].mean(axis=0, keepdims=True) for bb in f7_tgt}
        bb_sd_fixed = {bb: np.maximum(f7_ref[bb].std(axis=0, keepdims=True), 1e-6) for bb in f7_tgt}
        tan_ref = s49._spd_tangent_general(cov_ref, spd_ref_fixed)
        tan_mu_fixed = tan_ref.mean(axis=0, keepdims=True)
        tan_sd_fixed = np.maximum(tan_ref.std(axis=0, keepdims=True), 1e-6)
        std_mode = "external_DEV4_reference"
    elif folds is not None:
        fold_stats = []
        for tr, va in folds:
            sp_r = s14.riemannian_mean(cov_tgt[tr])
            tan_tr_i = s49._spd_tangent_general(cov_tgt[tr], sp_r)
            fold_stats.append((
                va,
                sp_r,
                {bb: f7_tgt[bb][tr].mean(axis=0, keepdims=True) for bb in f7_tgt},
                {bb: np.maximum(f7_tgt[bb][tr].std(axis=0, keepdims=True), 1e-6) for bb in f7_tgt},
                tan_tr_i.mean(axis=0, keepdims=True),
                np.maximum(tan_tr_i.std(axis=0, keepdims=True), 1e-6),
            ))
        std_mode = "strict_oof_train_fold_reference"
    else:
        raise ValueError("Must supply either `folds` or `ref_f7_cov` to avoid full-cohort evaluation leakage.")

    def _standardize_arm(f7_in: Dict[str, np.ndarray], cov_in: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        if ref_f7_cov is not None:
            z_bb = {bb: (f7_in[bb] - bb_mu_fixed[bb]) / bb_sd_fixed[bb] for bb in f7_in}
            z_tan = (s49._spd_tangent_general(cov_in, spd_ref_fixed) - tan_mu_fixed) / tan_sd_fixed
            return z_bb, z_tan
        z_bb = {bb: np.zeros_like(f7_in[bb], dtype=np.float64) for bb in f7_in}
        z_tan = np.zeros((N, 136), dtype=np.float64)
        for va, sp_r, mu_d, sd_d, t_mu, t_sd in fold_stats:
            for bb in f7_in:
                z_bb[bb][va] = (f7_in[bb][va] - mu_d[bb]) / sd_d[bb]
            z_tan[va] = (s49._spd_tangent_general(cov_in[va], sp_r) - t_mu) / t_sd
        return z_bb, z_tan

    z_tgt_bb, z_tgt_tan = _standardize_arm(f7_tgt, cov_tgt)

    def _cosine_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        na = np.maximum(np.linalg.norm(A, axis=1), 1e-8)
        nb = np.maximum(np.linalg.norm(B, axis=1), 1e-8)
        return np.sum(A * B, axis=1) / (na * nb)

    def _spd_geodesic_rows(C1: np.ndarray, C2: np.ndarray) -> np.ndarray:
        out = np.zeros(len(C1), dtype=np.float64)
        for i in range(len(C1)):
            c1 = C1[i] / max(float(np.trace(C1[i])) / 16.0, 1e-12)
            c2 = C2[i] / max(float(np.trace(C2[i])) / 16.0, 1e-12)
            inv_sq = s52._inv_sqrt_spd(c2)
            M = inv_sq @ c1 @ inv_sq
            ew = np.maximum(linalg.eigvalsh(0.5 * (M + M.T)), 1e-8)
            out[i] = float(np.sqrt(np.sum(np.log(ew) ** 2)))
        return out

    def _cosine_midrank_ranks(Q: np.ndarray, G: np.ndarray, q_indices: np.ndarray, bb_name: str) -> np.ndarray:
        if not (np.isfinite(Q).all() and np.isfinite(G).all()):
            raise RuntimeError(f"Non-finite features in retrieval for backbone {bb_name}")
        q_norm = np.linalg.norm(Q, axis=1, keepdims=True)
        g_norm = np.linalg.norm(G, axis=1, keepdims=True)
        if not (np.all(q_norm > 1e-8) and np.all(g_norm > 1e-8)):
            raise RuntimeError(f"Zero-norm feature vector in retrieval for backbone {bb_name}")
        sim = (Q / q_norm) @ (G / g_norm).T
        if not np.isfinite(sim).all():
            raise RuntimeError(f"Non-finite cosine similarity matrix in retrieval for backbone {bb_name}")
        out_r = np.zeros(len(q_indices), dtype=np.float64)
        for row_i, subj_idx in enumerate(q_indices):
            row_s = sim[row_i]
            own_s = row_s[subj_idx]
            n_greater = int(np.sum(row_s > own_s))
            n_tie_other = int(np.sum(row_s == own_s)) - 1
            out_r[row_i] = float(1 + n_greater + 0.5 * max(0, n_tie_other))
        return out_r

    def _retrieval_same_frame(
        f7_q: Dict[str, np.ndarray], cov_q: np.ndarray, bb_name: str
    ) -> Tuple[float, float]:
        """
        Compute exact Top-1 and MRR retrieval across the full N-subject gallery while guaranteeing
        that EVERY query and EVERY gallery candidate share ONE identical frozen coordinate frame,
        with identical finite-value, non-zero-norm, and tie-conservative midrank semantics!
        """
        if ref_f7_cov is not None:
            if bb_name == "riemannian_spd":
                qa = (s49._spd_tangent_general(cov_q, spd_ref_fixed) - tan_mu_fixed) / tan_sd_fixed
                qt = z_tgt_tan
            else:
                qa = (f7_q[bb_name] - bb_mu_fixed[bb_name]) / bb_sd_fixed[bb_name]
                qt = z_tgt_bb[bb_name]
            ranks = _cosine_midrank_ranks(qa, qt, np.arange(N), bb_name)
            return float(np.mean(ranks == 1.0)), float(np.mean(1.0 / np.maximum(ranks, 1.0)))
        ranks = np.zeros(N, dtype=np.float64)
        for va, sp_r, mu_d, sd_d, t_mu, t_sd in fold_stats:
            if bb_name == "riemannian_spd":
                Q = (s49._spd_tangent_general(cov_q[va], sp_r) - t_mu) / t_sd
                G = (s49._spd_tangent_general(cov_tgt, sp_r) - t_mu) / t_sd
            else:
                Q = (f7_q[bb_name][va] - mu_d[bb_name]) / sd_d[bb_name]
                G = (f7_tgt[bb_name] - mu_d[bb_name]) / sd_d[bb_name]
            ranks[va] = _cosine_midrank_ranks(Q, G, va, bb_name)
        return float(np.mean(ranks == 1.0)), float(np.mean(1.0 / np.maximum(ranks, 1.0)))

    arm_metrics: Dict[str, Any] = {}
    subj_fm5_l2: Dict[str, np.ndarray] = {}
    subj_fm5_cos: Dict[str, np.ndarray] = {}
    subj_spec_mae: Dict[str, np.ndarray] = {}
    subj_spd_dist: Dict[str, np.ndarray] = {}

    for aname, w in arms_wave.items():
        L_use = L_tgt if aname == "Oracle_Tgt" else L_src
        M_a = s7.compute_mean_log_stft_45(w, L_use).astype(np.float64)
        Z_a = (M_a - M_a.mean(axis=(1, 2), keepdims=True)).reshape(N, 720)
        s_mae_vec = np.mean(np.abs(Z_a - Z_tgt), axis=1)
        r2_t = 1.0 - float(np.sum((Z_tgt - Z_a) ** 2)) / var_tgt
        r2_c = 1.0 - float(np.sum((dZ_true - (Z_a - Z_raw)) ** 2)) / var_chg

        f7_a, cov_a = feats_by_arm[aname]
        z_a_bb, z_a_tan = _standardize_arm(f7_a, cov_a)
        spd_d_vec = _spd_geodesic_rows(cov_a, cov_tgt)

        # 5 frozen FMs standardized L2, cosine, AND per-fold unified-coordinate retrieval!
        l2_per_fm, cos_per_fm, top1_fm, mrr_fm = {}, {}, {}, {}
        l2_mat, cos_mat = [], []
        for bb in FM_NAMES:
            za, zt = z_a_bb[bb], z_tgt_bb[bb]
            l2_v = np.sqrt(np.mean((za - zt) ** 2, axis=1))
            cos_v = _cosine_rows(za, zt)
            l2_mat.append(l2_v)
            cos_mat.append(cos_v)
            l2_per_fm[bb] = round(float(l2_v.mean()), 4)
            cos_per_fm[bb] = round(float(cos_v.mean()), 4)
            t1_v, mrr_v = _retrieval_same_frame(f7_a, cov_a, bb)
            top1_fm[bb] = round(t1_v, 4)
            mrr_fm[bb] = round(mrr_v, 4)

        top1_trad = {}
        for bb in TRAD_ML:
            t1_v, _ = _retrieval_same_frame(f7_a, cov_a, bb)
            top1_trad[bb] = round(t1_v, 4)

        subj_fm5_l2[aname] = np.mean(l2_mat, axis=0)
        subj_fm5_cos[aname] = np.mean(cos_mat, axis=0)
        subj_spec_mae[aname] = s_mae_vec
        subj_spd_dist[aname] = spd_d_vec

        arm_metrics[aname] = {
            "z720_mae": round(float(s_mae_vec.mean()), 4),
            "z720_R2_target": round(float(r2_t), 4),
            "z720_R2_change": round(float(r2_c), 4),
            "spd_geodesic_dist": round(float(spd_d_vec.mean()), 4),
            "fm5_l2_rms": round(float(subj_fm5_l2[aname].mean()), 4),
            "fm5_cos_to_tgt": round(float(subj_fm5_cos[aname].mean()), 4),
            "fm5_id_top1": round(float(np.mean(list(top1_fm.values()))), 4),
            "fm5_id_mrr": round(float(np.mean(list(mrr_fm.values()))), 4),
            "trad3_id_top1": round(float(np.mean(list(top1_trad.values()))), 4),
            "per_fm_l2": l2_per_fm,
            "per_fm_cos": cos_per_fm,
            "per_fm_top1": top1_fm,
            "per_trad_top1": top1_trad,
        }

    # Add relative reduction % vs Raw_Src
    raw_l2 = max(float(subj_fm5_l2["Raw_Src"].mean()), 1e-8)
    raw_spd = max(float(subj_spd_dist["Raw_Src"].mean()), 1e-8)
    raw_spec = max(float(subj_spec_mae["Raw_Src"].mean()), 1e-8)
    for aname in arm_metrics:
        arm_metrics[aname]["fm5_l2_red_pct_vs_raw"] = round(100.0 * (raw_l2 - float(subj_fm5_l2[aname].mean())) / raw_l2, 2)
        arm_metrics[aname]["spd_dist_red_pct_vs_raw"] = round(100.0 * (raw_spd - float(subj_spd_dist[aname].mean())) / raw_spd, 2)
        arm_metrics[aname]["z720_mae_red_pct_vs_raw"] = round(100.0 * (raw_spec - float(subj_spec_mae[aname].mean())) / raw_spec, 2)

    contrasts = {}
    cand_pairs = [
        ("WaveEdit_Phys", "Raw_Src"),
        ("WaveEdit_Full", "Raw_Src"),
        ("WaveEdit_Phys", "M1_MeanShift_ZeroFIR"),
        ("WaveEdit_Full", "M1_MeanShift_ZeroFIR"),
        ("WaveEdit_Full", "WaveEdit_Phys"),
        ("WaveEdit_Phys", "SingleSubj_EA"),
        ("WaveEdit_Phys", "Cov_Recenter"),
        ("M1_MeanShift_ZeroFIR", "Raw_Src"),
    ]
    for a1, a2 in cand_pairs:
        if a1 in arms_wave and a2 in arms_wave:
            contrasts[f"{a1}_minus_{a2}"] = {
                "fm5_l2_rms": _paired_boot_1d(subj_fm5_l2[a1], subj_fm5_l2[a2], n_boot, seed + 1),
                "fm5_cos": _paired_boot_1d(subj_fm5_cos[a1], subj_fm5_cos[a2], n_boot, seed + 2),
                "z720_mae": _paired_boot_1d(subj_spec_mae[a1], subj_spec_mae[a2], n_boot, seed + 3),
                "spd_dist": _paired_boot_1d(subj_spd_dist[a1], subj_spd_dist[a2], n_boot, seed + 4),
            }

    return {
        "n": int(N),
        "standardization_mode": std_mode,
        "retrieval_gallery": f"full_cohort_N{N}_standardized_cosine",
        "arms": arm_metrics,
        "contrasts": contrasts,
    }, feats_by_arm


def _summarize_10dec_regression_and_drift(
    preds_by_arm: Dict[str, Dict[str, np.ndarray]],
    y_true: np.ndarray,
    oracle_key: str,
    n_boot: int,
    seed: int,
    compare_pairs: List[Tuple[str, str]],
    per_arm_oracle: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Summarize chronological MAE, within-subject drift |pred(arm) - pred(matched_oracle)|, signed bias, and ICC vs matched Oracle."""
    p_orc_default = preds_by_arm[oracle_key]
    arm_out = {}
    ae_true_mat: Dict[str, np.ndarray] = {}
    drift_mat: Dict[str, np.ndarray] = {}
    for a, pm in preds_by_arm.items():
        p_orc = per_arm_oracle[a] if (per_arm_oracle is not None and a in per_arm_oracle) else p_orc_default
        maes = {m: round(float(mean_absolute_error(y_true, pm[m])), 4) for m in ALL10_MODELS}
        drifts = {m: round(float(np.mean(np.abs(pm[m] - p_orc[m]))), 4) for m in ALL10_MODELS}
        biases = {m: round(float(np.mean(pm[m] - p_orc[m])), 4) for m in ALL10_MODELS}
        iccs = {m: s52._icc_a1_and_var_decomp(pm[m], p_orc[m])["icc_a1"] for m in ALL10_MODELS}
        ae_true_mat[a] = np.mean([np.abs(pm[m] - y_true) for m in ALL10_MODELS], axis=0)
        drift_mat[a] = np.mean([np.abs(pm[m] - p_orc[m]) for m in ALL10_MODELS], axis=0)
        arm_out[a] = {
            "mean10_mae": round(float(np.mean(list(maes.values()))), 4),
            "mean5_fm_mae": round(float(np.mean([maes[m] for m in FM_NAMES])), 4),
            "mean2_cnn_mae": round(float(np.mean([maes[m] for m in CNNS])), 4),
            "mean3_trad_mae": round(float(np.mean([maes[m] for m in TRAD_ML])), 4),
            "mean10_drift_vs_oracle": round(float(np.mean(list(drifts.values()))), 4),
            "mean5_fm_drift_vs_oracle": round(float(np.mean([drifts[m] for m in FM_NAMES])), 4),
            "mean2_cnn_drift_vs_oracle": round(float(np.mean([drifts[m] for m in CNNS])), 4),
            "mean3_trad_drift_vs_oracle": round(float(np.mean([drifts[m] for m in TRAD_ML])), 4),
            "mean10_signed_bias_vs_oracle": round(float(np.mean(list(biases.values()))), 4),
            "mean10_icc_vs_oracle": round(float(np.mean([v for v in iccs.values() if v is not None])), 4),
            "per_model_mae": maes,
            "per_model_drift": drifts,
        }
    raw_d = max(float(drift_mat["Raw_Src"].mean()), 1e-8) if "Raw_Src" in drift_mat else 1.0
    for a in arm_out:
        arm_out[a]["drift_red_pct_vs_raw"] = round(100.0 * (raw_d - float(drift_mat[a].mean())) / raw_d, 2)

    cts = {}
    for a1, a2 in compare_pairs:
        if a1 in preds_by_arm and a2 in preds_by_arm:
            p_o1 = per_arm_oracle[a1] if (per_arm_oracle is not None and a1 in per_arm_oracle) else p_orc_default
            p_o2 = per_arm_oracle[a2] if (per_arm_oracle is not None and a2 in per_arm_oracle) else p_orc_default
            cts[f"{a1}_minus_{a2}"] = {
                "all10_mae": _paired_boot_1d(ae_true_mat[a1], ae_true_mat[a2], n_boot, seed + 1),
                "all10_drift_vs_oracle": _paired_boot_1d(drift_mat[a1], drift_mat[a2], n_boot, seed + 2),
                "fm5_drift_vs_oracle": _paired_boot_1d(
                    np.mean([np.abs(preds_by_arm[a1][m] - p_o1[m]) for m in FM_NAMES], axis=0),
                    np.mean([np.abs(preds_by_arm[a2][m] - p_o2[m]) for m in FM_NAMES], axis=0),
                    n_boot, seed + 3,
                ),
            }
    return {"n": int(len(y_true)), "arms": arm_out, "contrasts": cts}


def _summarize_10dec_classification_and_drift(
    preds_by_arm: Dict[str, Dict[str, np.ndarray]],
    y_bin: np.ndarray,
    oracle_key: str,
    n_boot: int,
    seed: int,
    compare_pairs: List[Tuple[str, str]],
    per_arm_oracle: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, Any]:
    p_orc_default = preds_by_arm[oracle_key]
    arm_out = {}
    drift_mat: Dict[str, np.ndarray] = {}
    for a, pm in preds_by_arm.items():
        p_orc = per_arm_oracle[a] if (per_arm_oracle is not None and a in per_arm_oracle) else p_orc_default
        aucs = {m: round(float(roc_auc_score(y_bin, pm[m])), 4) for m in ALL10_MODELS}
        briers = {m: round(float(brier_score_loss(y_bin, pm[m])), 4) for m in ALL10_MODELS}
        drifts = {m: round(float(np.mean(np.abs(pm[m] - p_orc[m]))), 4) for m in ALL10_MODELS}
        ens_p = np.mean([pm[m] for m in ALL10_MODELS], axis=0)
        drift_mat[a] = np.mean([np.abs(pm[m] - p_orc[m]) for m in ALL10_MODELS], axis=0)
        arm_out[a] = {
            "mean10_auroc": round(float(np.mean(list(aucs.values()))), 4),
            "mean5_fm_auroc": round(float(np.mean([aucs[m] for m in FM_NAMES])), 4),
            "mean2_cnn_auroc": round(float(np.mean([aucs[m] for m in CNNS])), 4),
            "mean3_trad_auroc": round(float(np.mean([aucs[m] for m in TRAD_ML])), 4),
            "ensemble10_auroc": round(float(roc_auc_score(y_bin, ens_p)), 4),
            "mean10_brier": round(float(np.mean(list(briers.values()))), 4),
            "mean10_prob_drift_vs_oracle": round(float(np.mean(list(drifts.values()))), 4),
            "mean5_fm_prob_drift": round(float(np.mean([drifts[m] for m in FM_NAMES])), 4),
            "per_model_auroc": aucs,
            "per_model_brier": briers,
        }
    raw_d = max(float(drift_mat["Raw_Src"].mean()), 1e-8) if "Raw_Src" in drift_mat else 1.0
    for a in arm_out:
        arm_out[a]["prob_drift_red_pct_vs_raw"] = round(100.0 * (raw_d - float(drift_mat[a].mean())) / raw_d, 2)

    cts = {}
    for a1, a2 in compare_pairs:
        if a1 in preds_by_arm and a2 in preds_by_arm:
            cts[f"{a1}_minus_{a2}"] = {
                "all10_auroc": s50._paired_boot_mean10_auroc(y_bin, preds_by_arm[a1], preds_by_arm[a2], ALL10_MODELS, n_boot, seed + 1),
                "fm5_auroc": s50._paired_boot_mean10_auroc(y_bin, preds_by_arm[a1], preds_by_arm[a2], FM_NAMES, n_boot, seed + 2),
                "all10_brier": s50._paired_boot_mean10_scalar(preds_by_arm[a1], preds_by_arm[a2], ALL10_MODELS, "brier", y_bin, None, n_boot, seed + 3),
                "all10_prob_drift": _paired_boot_1d(drift_mat[a1], drift_mat[a2], n_boot, seed + 4),
            }
    return {"n": int(len(y_bin)), "arms": arm_out, "contrasts": cts}


def _predict_10_from_precomputed_and_cnns(
    locked: Dict[str, Any],
    X_te: np.ndarray, L_te: np.ndarray,
    f7_cov: Tuple[Dict[str, np.ndarray], np.ndarray],
    device: torch.device,
    is_clf: bool = False,
) -> Dict[str, np.ndarray]:
    """Fast inference reusing pre-extracted 7 backbones + SPD cov, running only CNN forward passes."""
    f7_te, cov_te = f7_cov
    tan_te = s49._spd_tangent_general(cov_te, locked["spd_ref"])
    preds = {}
    for bb in BACKBONES_8:
        sc, head, _ = locked["heads_8"][bb]
        Xbb = tan_te if bb == "riemannian_spd" else f7_te[bb]
        if is_clf:
            preds[bb] = s50._predict_logreg_fold(sc, head, Xbb)
        else:
            Xbb_s = np.nan_to_num(sc.transform(Xbb), nan=0.0, posinf=0.0, neginf=0.0)
            preds[bb] = head.predict(Xbb_s).astype(np.float64)
    for arch in CNNS:
        mc, sc_c, ymc, ysc = locked["cnns"][arch]
        p, _ = s24.infer_eeg_cnn(mc, sc_c, ymc, ysc, X_te, L_te, "clf" if is_clf else "reg", device)
        preds[arch] = p
    return preds


# =============================================================================
# BLOCK 0 (s0_eye): Eye-State Anchor on EXT5 (n=260 / adult4 n=211)
# =============================================================================

def run_s0_eye_anchor(
    d4: Any, z5: Any, ok_dev: np.ndarray, b_v4_dev4: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 0 | s0_eye] Anchor 0: Eye State (EXT5 n=260, EO -> EC) Unified Spectrum Metrics ===", flush=True)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))[:60] if smoke else np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_tr = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_tr = d4["len_eo_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)

    n_e5 = 24 if smoke else len(z5["age"])
    xec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    lec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    leo5 = z5["len_eo_sub8"][:n_e5].astype(int)
    age5 = z5["age"][:n_e5].astype(np.float64)

    lp_dev4 = s49._fit_linphys_models_on_dev4(xec_tr, lec_tr, xeo_tr, leo_tr)
    lp_e5 = s49.synth_linphys_waveforms_eo2ec(xeo5, leo5, lp_dev4)
    w_v4 = s24.apply_car(s42.synth_eo2ec_v4(xeo5, leo5, b_v4_dev4, device)["WaveEdit_v4_ZS"], leo5)
    R_eo_tr = s52._compute_mean_ea_cov(xeo_tr, leo_tr)
    R_ec_tr = s52._compute_mean_ea_cov(xec_tr, lec_tr)

    arms_wave = {
        "Oracle_Tgt": xec5,
        "Raw_Src": xeo5,
        "SingleSubj_EA": s52.apply_single_subject_ea(xeo5, leo5),
        "Cov_Recenter": apply_cov_recenter_waveform(xeo5, leo5, R_eo_tr, R_ec_tr),
        "M1_MeanShift_ZeroFIR": s24.apply_car(lp_e5["Base_A_Stationary"], leo5),
        "WaveEdit_Phys": s24.apply_car(lp_e5["M5_LinearSpec_RawFIR"], leo5),
        "WaveEdit_Full": w_v4,
    }
    ref_f7_ec = s50._extract_stateless_7_and_cov(xec_tr, lec_tr, fm_args)
    rep_res, feats_by_arm = evaluate_unified_waveform_and_5fm_metrics(arms_wave, leo5, lec5, fm_args, n_boot, SEED + 10, ref_f7_cov=ref_f7_ec)

    locked_ec = s52._fit_10_locked_brain_age_models(xec_tr, lec_tr, age_tr, fm_args, device, cnn_epochs, SEED + 11)
    locked_sea = s52._fit_10_locked_brain_age_models(s52.apply_single_subject_ea(xec_tr, lec_tr), lec_tr, age_tr, fm_args, device, cnn_epochs, SEED + 12)
    locked_cea = s52._fit_10_locked_brain_age_models(xec_tr, lec_tr, age_tr, fm_args, device, cnn_epochs, SEED + 13, apply_inner_cohort_ea=True)

    preds_ba = {}
    for aname in ("Oracle_Tgt", "Raw_Src", "Cov_Recenter", "M1_MeanShift_ZeroFIR", "WaveEdit_Phys", "WaveEdit_Full"):
        L_u = lec5 if aname == "Oracle_Tgt" else leo5
        preds_ba[aname] = _predict_10_from_precomputed_and_cnns(locked_ec, arms_wave[aname], L_u, feats_by_arm[aname], device, is_clf=False)
    preds_ba["SingleSubj_EA"] = _predict_10_from_precomputed_and_cnns(locked_sea, arms_wave["SingleSubj_EA"], leo5, feats_by_arm["SingleSubj_EA"], device, is_clf=False)
    # Inductive Cohort EA (using DEV4 source/target covs) + Transductive Tier-B Cohort EA (EXT5 unlabeled cov)
    x_cea5_ind, _ = s52.apply_cohort_ea(xeo5, leo5, R_ref=R_eo_tr)
    x_ec_cea5_ind, _ = s52.apply_cohort_ea(xec5, lec5, R_ref=R_ec_tr)
    preds_ba["Cohort_EA_Inductive"] = s52._predict_10_brain_age(locked_cea, x_cea5_ind, leo5, fm_args, device)
    x_cea5_tr, _ = s52.apply_cohort_ea(xeo5, leo5)
    x_ec_cea5_tr, _ = s52.apply_cohort_ea(xec5, lec5)
    preds_ba["Cohort_EA_Transductive"] = s52._predict_10_brain_age(locked_cea, x_cea5_tr, leo5, fm_args, device)
    orc_sea = s52._predict_10_brain_age(locked_sea, s52.apply_single_subject_ea(xec5, lec5), lec5, fm_args, device)
    orc_cea_ind = s52._predict_10_brain_age(locked_cea, x_ec_cea5_ind, lec5, fm_args, device)
    orc_cea_tr = s52._predict_10_brain_age(locked_cea, x_ec_cea5_tr, lec5, fm_args, device)

    pairs = [
        ("WaveEdit_Full", "Raw_Src"), ("WaveEdit_Phys", "Raw_Src"), ("WaveEdit_Full", "M1_MeanShift_ZeroFIR"),
        ("WaveEdit_Full", "WaveEdit_Phys"), ("WaveEdit_Full", "Cohort_EA_Inductive"), ("WaveEdit_Full", "Cohort_EA_Transductive"),
    ]
    ba_res = _summarize_10dec_regression_and_drift(
        preds_ba, age5, "Oracle_Tgt", n_boot, SEED + 14, pairs,
        per_arm_oracle={"SingleSubj_EA": orc_sea, "Cohort_EA_Inductive": orc_cea_ind, "Cohort_EA_Transductive": orc_cea_tr},
    )
    print(
        f"  [s0_eye EXT5 n={n_e5}] FM5_L2_red%: M1={rep_res['arms']['M1_MeanShift_ZeroFIR']['fm5_l2_red_pct_vs_raw']}% | "
        f"Phys={rep_res['arms']['WaveEdit_Phys']['fm5_l2_red_pct_vs_raw']}% | Full={rep_res['arms']['WaveEdit_Full']['fm5_l2_red_pct_vs_raw']}% | "
        f"DriftRed%: Full={ba_res['arms']['WaveEdit_Full']['drift_red_pct_vs_raw']}% (MAE {ba_res['arms']['Raw_Src']['mean10_mae']:.2f}->{ba_res['arms']['WaveEdit_Full']['mean10_mae']:.2f})",
        flush=True,
    )
    return {"EO_to_EC_representation": rep_res, "EO_to_EC_brain_age_10dec": ba_res}


# =============================================================================
# BLOCK 1 (s1_sleep): ds004902 Sleep Deprivation (EC n=36 & EO n=68)
# =============================================================================

def _load_ds004902_paired_full(smoke: bool) -> Dict[str, Any]:
    df49 = pd.read_csv(DS4902_ROOT / "participants.tsv", sep="\t").set_index("participant_id")
    subs = sorted(p.name for p in DS4902_ROOT.glob("sub-*") if p.is_dir())

    def _load_eye(eye_tag: str) -> Dict[str, Any]:
        X_ns, L_ns, X_sd, L_sd, sids, ages, males = [], [], [], [], [], [], []
        skipped = []
        cap = 16 if smoke else 1000
        for s in subs:
            if len(sids) >= cap:
                break
            p_ns = sorted(glob.glob(str(DS4902_ROOT / s / "ses-1" / "eeg" / f"*{eye_tag}*.set")))
            p_sd = sorted(glob.glob(str(DS4902_ROOT / s / "ses-2" / "eeg" / f"*{eye_tag}*.set")))
            if not p_ns or not p_sd:
                continue
            w1, l1, err1 = s52._load_ds004902_set_to_16ep(p_ns[0], max_ep=16)
            w2, l2, err2 = s52._load_ds004902_set_to_16ep(p_sd[0], max_ep=16)
            if err1 or err2 or l1 < 4 or l2 < 4:
                skipped.append({"sub": s, "err1": err1, "err2": err2})
                continue
            X_ns.append(w1); L_ns.append(l1); X_sd.append(w2); L_sd.append(l2)
            sids.append(s)
            ages.append(float(df49.loc[s, "Age"]) if s in df49.index else np.nan)
            g_str = str(df49.loc[s, "Gender"]).strip().upper() if (s in df49.index and pd.notna(df49.loc[s, "Gender"])) else ""
            if g_str.startswith("M"):
                males.append(1.0)
            elif g_str.startswith("F"):
                males.append(0.0)
            else:
                males.append(np.nan)
        if len(X_ns) < 15:
            raise ValueError(f"ds004902 {eye_tag} loaded too few valid pairs for 5-fold neural WaveEdit (need >=15, got {len(X_ns)}).")
        return {
            "X_ns": np.stack(X_ns, axis=0), "L_ns": np.asarray(L_ns, dtype=int),
            "X_sd": np.stack(X_sd, axis=0), "L_sd": np.asarray(L_sd, dtype=int),
            "sids": sids, "age": np.asarray(ages, dtype=np.float64), "male": np.asarray(males, dtype=np.float64),
            "n_skipped": len(skipped), "skipped": skipped,
        }

    return {"df49": df49, "EC": _load_eye("eyesclosed"), "EO": _load_eye("eyesopen")}


def run_s1_sleep_deprivation(
    d4: Any, ok_dev: np.ndarray, router_dev4: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int, we_epochs: int, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 1 | s1_sleep] State 1: ds004902 Sleep Deprivation Waveform Editing (EC n=36 & EO n=68) ===", flush=True)
    ds = _load_ds004902_paired_full(smoke)
    df49 = ds["df49"]

    m_dev_age = ok_dev & np.isfinite(d4["age"].astype(np.float64))
    idx_dev = np.flatnonzero(m_dev_age)[:60] if smoke else np.flatnonzero(m_dev_age)
    age_dev = d4["age"][idx_dev].astype(np.float64)
    male_raw_dev = d4["male"][idx_dev].astype(np.float64)
    ok_sex_dev = np.isfinite(male_raw_dev) & np.isin(male_raw_dev, [0.0, 1.0])
    male_dev = np.where(ok_sex_dev, male_raw_dev, 0.0).astype(int)

    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    gmode = str(router_dev4["selected_gate_mode"])

    out_sleep: Dict[str, Any] = {}
    for eye_key, x_dev_key, l_dev_key in (("EC", "X_ec_sub8", "len_ec_sub8"), ("EO", "X_eo_sub8", "len_eo_sub8")):
        pack = ds[eye_key]
        X_ns, L_ns = pack["X_ns"], pack["L_ns"]
        X_sd, L_sd = pack["X_sd"], pack["L_sd"]
        age_t, male_t, sids = pack["age"], pack["male"], pack["sids"]
        N = len(L_ns)
        folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED + (100 if eye_key == "EC" else 200)).split(np.arange(N)))

        # Fit locked DEV4 EC or EO Brain-Age & Sex 10 decoders (100% external to ds004902!)
        x_tr_d = s24.apply_car(d4[x_dev_key][idx_dev].astype(np.float32), d4[l_dev_key][idx_dev].astype(int))
        l_tr_d = d4[l_dev_key][idx_dev].astype(int)
        locked_ba = s52._fit_10_locked_brain_age_models(x_tr_d, l_tr_d, age_dev, fm_args, device, cnn_epochs, SEED + 111)
        locked_ba_sea = s52._fit_10_locked_brain_age_models(s52.apply_single_subject_ea(x_tr_d, l_tr_d), l_tr_d, age_dev, fm_args, device, cnn_epochs, SEED + 112)
        locked_ba_cea = s52._fit_10_locked_brain_age_models(x_tr_d, l_tr_d, age_dev, fm_args, device, cnn_epochs, SEED + 113, apply_inner_cohort_ea=True)

        locked_sex = s52._fit_10_clf_source(x_tr_d[ok_sex_dev], l_tr_d[ok_sex_dev], male_dev[ok_sex_dev], fm_args, device, cnn_epochs, SEED + 114)
        locked_sex_sea = s52._fit_10_clf_source(s52.apply_single_subject_ea(x_tr_d[ok_sex_dev], l_tr_d[ok_sex_dev]), l_tr_d[ok_sex_dev], male_dev[ok_sex_dev], fm_args, device, cnn_epochs, SEED + 115)
        locked_sex_cea = s52._fit_10_clf_source(x_tr_d[ok_sex_dev], l_tr_d[ok_sex_dev], male_dev[ok_sex_dev], fm_args, device, cnn_epochs, SEED + 116, apply_inner_cohort_ea=True)

        # Direction A: SD -> NS (Standardizing sleep-deprived EEG back to alert normal sleep!)
        arms_sd2ns, alphas_sd2ns = synthesize_5fold_state_arms(X_sd, L_sd, X_ns, L_ns, folds, device, we_epochs, SEED + 120)
        rep_sd2ns, feats_sd2ns = evaluate_unified_waveform_and_5fm_metrics(arms_sd2ns, L_sd, L_ns, fm_args, n_boot, SEED + 130, folds=folds)

        preds_ba, preds_sex = {}, {}
        for aname in ("Oracle_Tgt", "Raw_Src", "Cov_Recenter", "M1_MeanShift_ZeroFIR", "WaveEdit_Phys", "WaveEdit_Full"):
            L_u = L_ns if aname == "Oracle_Tgt" else L_sd
            preds_ba[aname] = _predict_10_from_precomputed_and_cnns(locked_ba, arms_sd2ns[aname], L_u, feats_sd2ns[aname], device, is_clf=False)
            preds_sex[aname] = _predict_10_from_precomputed_and_cnns(locked_sex, arms_sd2ns[aname], L_u, feats_sd2ns[aname], device, is_clf=True)
        preds_ba["SingleSubj_EA"] = _predict_10_from_precomputed_and_cnns(locked_ba_sea, arms_sd2ns["SingleSubj_EA"], L_sd, feats_sd2ns["SingleSubj_EA"], device, is_clf=False)
        preds_sex["SingleSubj_EA"] = _predict_10_from_precomputed_and_cnns(locked_sex_sea, arms_sd2ns["SingleSubj_EA"], L_sd, feats_sd2ns["SingleSubj_EA"], device, is_clf=True)
        # P0-2 FIX: Strictly inductive 5-fold Cohort EA (R_src / R_tgt estimated ONLY on tr!)
        x_sd_cea = _apply_5fold_inductive_cohort_ea(X_sd, L_sd, folds)
        x_ns_cea = _apply_5fold_inductive_cohort_ea(X_ns, L_ns, folds)
        preds_ba["Cohort_EA"] = s52._predict_10_brain_age(locked_ba_cea, x_sd_cea, L_sd, fm_args, device)
        preds_sex["Cohort_EA"] = s52._predict_10_clf_target(locked_sex_cea, x_sd_cea, L_sd, fm_args, device)
        x_ns_sea = s52.apply_single_subject_ea(X_ns, L_ns)
        orc_ba_ea = {
            "SingleSubj_EA": s52._predict_10_brain_age(locked_ba_sea, x_ns_sea, L_ns, fm_args, device),
            "Cohort_EA": s52._predict_10_brain_age(locked_ba_cea, x_ns_cea, L_ns, fm_args, device),
        }
        orc_sex_ea = {
            "SingleSubj_EA": s52._predict_10_clf_target(locked_sex_sea, x_ns_sea, L_ns, fm_args, device),
            "Cohort_EA": s52._predict_10_clf_target(locked_sex_cea, x_ns_cea, L_ns, fm_args, device),
        }

        cmp_p = [
            ("WaveEdit_Phys", "Raw_Src"), ("WaveEdit_Full", "Raw_Src"),
            ("WaveEdit_Phys", "M1_MeanShift_ZeroFIR"), ("WaveEdit_Full", "WaveEdit_Phys"),
            ("WaveEdit_Phys", "SingleSubj_EA"), ("WaveEdit_Phys", "Cohort_EA"),
            ("M1_MeanShift_ZeroFIR", "Raw_Src"),
        ]
        ok_age_t = np.isfinite(age_t)
        preds_ba_ok = {a: {m: v[ok_age_t] for m, v in pm.items()} for a, pm in preds_ba.items()}
        orc_ba_ok = {a: {m: v[ok_age_t] for m, v in pm.items()} for a, pm in orc_ba_ea.items()}
        ba_sd2ns = _summarize_10dec_regression_and_drift(preds_ba_ok, age_t[ok_age_t], "Oracle_Tgt", n_boot, SEED + 140, cmp_p, per_arm_oracle=orc_ba_ok)

        ok_sex_t = np.isfinite(male_t) & np.isin(male_t, [0.0, 1.0])
        assert int(ok_sex_t.sum()) >= 6 and len(np.unique(male_t[ok_sex_t])) == 2, f"ds004902 {eye_key} invalid sex labels!"
        preds_sex_ok = {a: {m: v[ok_sex_t] for m, v in pm.items()} for a, pm in preds_sex.items()}
        orc_sex_ok = {a: {m: v[ok_sex_t] for m, v in pm.items()} for a, pm in orc_sex_ea.items()}
        sex_sd2ns = _summarize_10dec_classification_and_drift(preds_sex_ok, male_t[ok_sex_t].astype(int), "Oracle_Tgt", n_boot, SEED + 145, cmp_p, per_arm_oracle=orc_sex_ok)

        # Direction B: NS -> SD (Predicting sleep-deprived waveform from alert baseline)
        arms_ns2sd, alphas_ns2sd = synthesize_5fold_state_arms(X_ns, L_ns, X_sd, L_sd, folds, device, we_epochs, SEED + 150)
        rep_ns2sd, _ = evaluate_unified_waveform_and_5fm_metrics(arms_ns2sd, L_ns, L_sd, fm_args, n_boot, SEED + 160, folds=folds)

        eye_block: Dict[str, Any] = {
            "n": int(N), "n_skipped_corrupt": int(pack["n_skipped"]),
            "SD_to_NS_ridge_alphas": alphas_sd2ns,
            "NS_to_SD_ridge_alphas": alphas_ns2sd,
            "SD_to_NS_representation": rep_sd2ns,
            "SD_to_NS_frozen_DEV4_brain_age_10dec": ba_sd2ns,
            "SD_to_NS_frozen_DEV4_sex_10dec": sex_sd2ns,
            "NS_to_SD_representation": rep_ns2sd,
        }

        # Task 1B: On EC (n=36), does SD -> NS waveform editing rescue closed-eyes false-EO mimicry (p_spec 36.6% -> ~15.8%)?
        if eye_key == "EC":
            mim_arms: Dict[str, Any] = {}
            subj_ps_rate: Dict[str, np.ndarray] = {}
            subj_m4_rate: Dict[str, np.ndarray] = {}
            win_ps_by_arm: Dict[str, np.ndarray] = {}
            for aname in ("Oracle_Tgt", "Raw_Src", "SingleSubj_EA", "Cov_Recenter", "M1_MeanShift_ZeroFIR", "WaveEdit_Phys", "WaveEdit_Full"):
                w_m = arms_sd2ns[aname]
                L_m = L_ns if aname == "Oracle_Tgt" else L_sd
                ps_all, po_all, m4_all = [], [], []
                sr_ps, sr_m4 = np.zeros(N), np.zeros(N)
                for i in range(N):
                    ps, po, pm4 = s49._score_windows_m4(w_m[i, : int(L_m[i])], det_b, oc_b, gmode)
                    ps_all.append(ps); po_all.append(po); m4_all.append(pm4)
                    ps_ok = ps[np.isfinite(ps)]
                    m4_ok = pm4[np.isfinite(pm4)]
                    sr_ps[i] = float(np.mean(ps_ok >= 0.50)) if len(ps_ok) > 0 else np.nan
                    sr_m4[i] = float(np.mean(m4_ok >= 0.50)) if len(m4_ok) > 0 else np.nan
                ps_f, po_f, m4_f = np.concatenate(ps_all), np.concatenate(po_all), np.concatenate(m4_all)
                ps_fv = ps_f[np.isfinite(ps_f)]
                po_fv = po_f[np.isfinite(po_f)]
                m4_fv = m4_f[np.isfinite(m4_f)]
                subj_ps_rate[aname] = sr_ps
                subj_m4_rate[aname] = sr_m4
                if aname != "Oracle_Tgt":
                    win_ps_by_arm[aname] = ps_f
                mim_arms[aname] = {
                    "n_win": int(len(ps_fv)),
                    "pspec_ge050_win": round(float(np.mean(ps_fv >= 0.50)), 4),
                    "pspec_ge050_subj_mean": round(float(np.nanmean(sr_ps)), 4),
                    "pocular_ge050_win": round(float(np.mean(po_fv >= 0.50)), 4),
                    "m4_ge050_win": round(float(np.mean(m4_fv >= 0.50)), 4),
                    "m4_ge050_subj_mean": round(float(np.nanmean(sr_m4)), 4),
                    "mean_pspec": round(float(np.mean(ps_fv)), 4),
                }
            raw_ps_arr = win_ps_by_arm["Raw_Src"]
            raw_fin = np.isfinite(raw_ps_arr)
            for aname, ps_arr in win_ps_by_arm.items():
                if ps_arr.shape != raw_ps_arr.shape:
                    raise RuntimeError(f"Window shape mismatch in mimicry rescue for {aname}: {ps_arr.shape} vs {raw_ps_arr.shape}")
                ok_pair = raw_fin & np.isfinite(ps_arr)
                raw_b = raw_ps_arr[ok_pair] >= 0.50
                arm_b = ps_arr[ok_pair] >= 0.50
                mim_arms[aname]["n_valid_paired_win"] = int(ok_pair.sum())
                mim_arms[aname]["orig_false_eo_corrected_rate"] = round(float(np.mean(~arm_b[raw_b])), 4) if int(raw_b.sum()) > 0 else None
                mim_arms[aname]["orig_true_ec_flipped_rate"] = round(float(np.mean(arm_b[~raw_b])), 4) if int((~raw_b).sum()) > 0 else None
            mim_cts = {}
            for a1, a2 in (("WaveEdit_Phys", "Raw_Src"), ("WaveEdit_Full", "Raw_Src"), ("M1_MeanShift_ZeroFIR", "Raw_Src"), ("WaveEdit_Phys", "Oracle_Tgt"), ("WaveEdit_Full", "Oracle_Tgt")):
                mim_cts[f"{a1}_minus_{a2}"] = {
                    "pspec_false_eo_subj_rate": _paired_boot_1d(subj_ps_rate[a1], subj_ps_rate[a2], n_boot, SEED + 170),
                    "m4_false_eo_subj_rate": _paired_boot_1d(subj_m4_rate[a1], subj_m4_rate[a2], n_boot, SEED + 171),
                }
            eye_block["SD_EC_to_NS_EC_false_EO_mimicry_rescue"] = {"arms": mim_arms, "contrasts": mim_cts}
            print(
                f"  [s1_sleep EC n={N} Mimicry Rescue p_spec>=0.50] Real_NS={mim_arms['Oracle_Tgt']['pspec_ge050_win']:.3f} | "
                f"Raw_SD={mim_arms['Raw_Src']['pspec_ge050_win']:.3f} | M1={mim_arms['M1_MeanShift_ZeroFIR']['pspec_ge050_win']:.3f} | "
                f"Phys={mim_arms['WaveEdit_Phys']['pspec_ge050_win']:.3f} (corr={mim_arms['WaveEdit_Phys']['orig_false_eo_corrected_rate']}) | "
                f"Full={mim_arms['WaveEdit_Full']['pspec_ge050_win']:.3f}",
                flush=True,
            )

        # Task 1C: On EO (n=68), strictly nested inner-OOF waveform-level + 5-FM behavioral vigilance substitutability (NS -> SD)
        if eye_key == "EO":
            vig_wave: Dict[str, Any] = {}
            for vname, col_sd in (
                ("PVT_RT_SD", "PVT_item2_SD"),
                ("SSS_Sleepiness_SD", "SSS_SD"),
                ("KSS_Sleepiness_SD", "KSS_SD"),
                ("PANAS_Pos_SD", "PANAS_P_SD"),
            ):
                yv_all = np.array([float(df49.loc[s, col_sd]) if (s in df49.index and col_sd in df49.columns) else np.nan for s in sids])
                ok_v = np.isfinite(yv_all)
                if int(ok_v.sum()) < 12:
                    continue
                idx_v = np.flatnonzero(ok_v)
                yv = yv_all[idx_v]
                Xns_v, Lns_v = s24.apply_car(X_ns[idx_v].astype(np.float32), L_ns[idx_v]), L_ns[idx_v]
                Xsd_v, Lsd_v = s24.apply_car(X_sd[idx_v].astype(np.float32), L_sd[idx_v]), L_sd[idx_v]

                # Pre-extract Raw_NS and Real_SD 8-backbone features once (stateless per-subject; SPD projected inside fold!)
                f7_ns_v, cov_ns_v = s50._extract_stateless_7_and_cov(Xns_v, Lns_v, fm_args)
                f7_sd_v, cov_sd_v = s50._extract_stateless_7_and_cov(Xsd_v, Lsd_v, fm_args)

                kf_v = KFold(n_splits=5, shuffle=True, random_state=SEED + 180)
                arm_v_keys = ("Raw_NS", "WaveEdit_Phys_NS2SD", "NS_plus_WaveEdit_Phys", "Real_SD")
                preds_v = {ak: {bb: np.zeros(len(yv), dtype=np.float64) for bb in BACKBONES_8} for ak in arm_v_keys}

                for fi_v, (tr, va) in enumerate(kf_v.split(np.arange(len(yv)))):
                    # Strictly nested inner-OOF WaveEdit_Phys waveforms for tr (ZERO in-sample optimism!)
                    W_tr_oof = np.zeros_like(Xns_v[tr])
                    n_sp_in = min(4, max(2, len(tr) // 4))
                    for itr, iva in KFold(n_splits=n_sp_in, shuffle=True, random_state=SEED + 185 + fi_v).split(np.arange(len(tr))):
                        f_in = _fit_and_synth_waveedit_fold(
                            Xns_v[tr[itr]], Lns_v[tr[itr]], Xsd_v[tr[itr]], Lsd_v[tr[itr]],
                            Xns_v[tr[iva]], Lns_v[tr[iva]], device, we_epochs=1, seed=SEED + 190 + fi_v, run_neural=False,
                        )
                        W_tr_oof[iva] = f_in["WaveEdit_Phys"]
                    f_out = _fit_and_synth_waveedit_fold(
                        Xns_v[tr], Lns_v[tr], Xsd_v[tr], Lsd_v[tr], Xns_v[va], Lns_v[va],
                        device, we_epochs=1, seed=SEED + 195 + fi_v, run_neural=False,
                    )
                    W_va_ed = f_out["WaveEdit_Phys"]
                    f7_ed_tr, cov_ed_tr = s50._extract_stateless_7_and_cov(W_tr_oof, Lns_v[tr], fm_args)
                    f7_ed_va, cov_ed_va = s50._extract_stateless_7_and_cov(W_va_ed, Lns_v[va], fm_args)

                    ref_ns = s14.riemannian_mean(cov_ns_v[tr])
                    ref_ed = s14.riemannian_mean(cov_ed_tr)
                    ref_sd = s14.riemannian_mean(cov_sd_v[tr])

                    for bb in BACKBONES_8:
                        x_ns_tr = s49._spd_tangent_general(cov_ns_v[tr], ref_ns) if bb == "riemannian_spd" else f7_ns_v[bb][tr]
                        x_ns_va = s49._spd_tangent_general(cov_ns_v[va], ref_ns) if bb == "riemannian_spd" else f7_ns_v[bb][va]
                        x_ed_tr = s49._spd_tangent_general(cov_ed_tr, ref_ed) if bb == "riemannian_spd" else f7_ed_tr[bb]
                        x_ed_va = s49._spd_tangent_general(cov_ed_va, ref_ed) if bb == "riemannian_spd" else f7_ed_va[bb]
                        x_sd_tr = s49._spd_tangent_general(cov_sd_v[tr], ref_sd) if bb == "riemannian_spd" else f7_sd_v[bb][tr]
                        x_sd_va = s49._spd_tangent_general(cov_sd_v[va], ref_sd) if bb == "riemannian_spd" else f7_sd_v[bb][va]

                        for ak, arr_tr, arr_va in (
                            ("Raw_NS", x_ns_tr, x_ns_va),
                            ("WaveEdit_Phys_NS2SD", x_ed_tr, x_ed_va),
                            ("NS_plus_WaveEdit_Phys", np.hstack([x_ns_tr, x_ed_tr]), np.hstack([x_ns_va, x_ed_va])),
                            ("Real_SD", x_sd_tr, x_sd_va),
                        ):
                            sc = StandardScaler().fit(arr_tr)
                            rg = Ridge(alpha=100.0).fit(np.nan_to_num(sc.transform(arr_tr)), yv[tr])
                            preds_v[ak][bb][va] = rg.predict(np.nan_to_num(sc.transform(arr_va)))

                v_sum = {}
                for ak in arm_v_keys:
                    rs_all = {bb: round(s49._safe_pearsonr(preds_v[ak][bb], yv), 4) for bb in BACKBONES_8}
                    maes_all = {bb: round(float(mean_absolute_error(yv, preds_v[ak][bb])), 3) for bb in BACKBONES_8}
                    ens_p = np.mean([preds_v[ak][bb] for bb in BACKBONES_8], axis=0)
                    v_sum[ak] = {
                        "mean8_r": round(float(np.mean(list(rs_all.values()))), 4),
                        "mean5_fm_r": round(float(np.mean([rs_all[bb] for bb in FM_NAMES])), 4),
                        "mean3_trad_r": round(float(np.mean([rs_all[bb] for bb in TRAD_ML])), 4),
                        "ensemble8_r": round(s49._safe_pearsonr(ens_p, yv), 4),
                        "mean8_mae": round(float(np.mean(list(maes_all.values()))), 3),
                        "ensemble8_mae": round(float(mean_absolute_error(yv, ens_p)), 3),
                        "per_backbone_r": rs_all,
                    }
                vig_wave[vname] = {"n": int(len(yv)), "arms": v_sum}
            eye_block["NS_to_SD_waveform_level_vigilance_8backbones"] = vig_wave
            if "PVT_RT_SD" in vig_wave:
                pv = vig_wave["PVT_RT_SD"]["arms"]
                print(
                    f"  [s1_sleep EO PVT_RT_SD n={vig_wave['PVT_RT_SD']['n']} 8-BB/5FM r] Raw_NS={pv['Raw_NS']['mean8_r']}/{pv['Raw_NS']['mean5_fm_r']} | "
                    f"WaveEdit_Phys={pv['WaveEdit_Phys_NS2SD']['mean8_r']}/{pv['WaveEdit_Phys_NS2SD']['mean5_fm_r']} | "
                    f"Real_SD={pv['Real_SD']['mean8_r']}/{pv['Real_SD']['mean5_fm_r']}",
                    flush=True,
                )

        print(
            f"  [s1_sleep {eye_key} n={N} SD->NS] FM5_L2_red%: M1={rep_sd2ns['arms']['M1_MeanShift_ZeroFIR']['fm5_l2_red_pct_vs_raw']}% | "
            f"Phys={rep_sd2ns['arms']['WaveEdit_Phys']['fm5_l2_red_pct_vs_raw']}% | Full={rep_sd2ns['arms']['WaveEdit_Full']['fm5_l2_red_pct_vs_raw']}% | "
            f"BA_DriftRed%: Phys={ba_sd2ns['arms']['WaveEdit_Phys']['drift_red_pct_vs_raw']}% | Full={ba_sd2ns['arms']['WaveEdit_Full']['drift_red_pct_vs_raw']}%",
            flush=True,
        )
        out_sleep[f"fixed_{eye_key}"] = eye_block

    return out_sleep


# =============================================================================
# BLOCK 2 (s2_fatigue): Dortmund 2-Hour Cognitive Fatigue (n=608, strict LDO3!)
# =============================================================================

def run_s2_dortmund_fatigue(
    d4: Any, ok_dev: np.ndarray,
    fm_args: tuple, device: torch.device, cnn_epochs: int, we_epochs: int, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 2 | s2_fatigue] State 2: Dortmund 2-Hour Cognitive Fatigue (n=608, Strict Leave-Dortmund-Out LDO3!) ===", flush=True)
    # P0-4 FIX: Normalize cohort strings, enforce exact allowed 3 training cohorts, and verify ZERO person_id overlap with Dortmund!
    coh4 = np.array([str(c).strip().lower() for c in d4["cohort_code"].tolist()], dtype=object)
    allowed_ldo3 = {"ds007987", "lemon", "tdbrain"}
    m_dort = np.array([("dort" in str(c)) for c in coh4], dtype=bool)
    m_ldo3 = ok_dev & np.isin(coh4, list(allowed_ldo3)) & (~m_dort) & np.isfinite(d4["age"].astype(np.float64))
    idx_ldo3 = np.flatnonzero(m_ldo3)[:60] if smoke else np.flatnonzero(m_ldo3)
    ldo3_cohs_seen = set(str(c) for c in coh4[idx_ldo3].tolist())
    if not ldo3_cohs_seen.issubset(allowed_ldo3):
        raise RuntimeError(f"Unexpected cohort in LDO3: {ldo3_cohs_seen}")
    if (not smoke) and (ldo3_cohs_seen != allowed_ldo3):
        raise RuntimeError(f"Expected all 3 LDO3 cohorts {allowed_ldo3}, got {ldo3_cohs_seen}")
    pids_ldo3 = set(int(x) for x in d4["anon_person_id"][idx_ldo3].tolist())
    pids_dort_in_d4 = set(int(x) for x in d4["anon_person_id"][m_dort].tolist())
    if len(pids_ldo3 & pids_dort_in_d4) != 0:
        raise RuntimeError(f"LEAKAGE: {len(pids_ldo3 & pids_dort_in_d4)} Dortmund person_ids found in LDO3!")
    age_ldo3 = d4["age"][idx_ldo3].astype(np.float64)
    male_raw_ldo3 = d4["male"][idx_ldo3].astype(np.float64)
    ok_sex_ldo3 = np.isfinite(male_raw_ldo3) & np.isin(male_raw_ldo3, [0.0, 1.0])
    male_ldo3 = np.where(ok_sex_ldo3, male_raw_ldo3, 0.0).astype(int)

    dfd = pd.read_csv(DORTMUND_CSV)
    df1 = dfd[dfd["session_id"] == "ses-1"]
    piv_pre_ec = df1[(df1["context"] == "pre") & (df1["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    piv_post_ec = df1[(df1["context"] == "post") & (df1["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    piv_pre_eo = df1[(df1["context"] == "pre") & (df1["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    piv_post_eo = df1[(df1["context"] == "post") & (df1["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    meta_p = df1.drop_duplicates("person_id").set_index("person_id")
    pids_d = sorted(set(piv_pre_ec) & set(piv_post_ec) & set(piv_pre_eo) & set(piv_post_eo))
    if smoke:
        pids_d = pids_d[:20]

    def _load_dort_eye(map_pre: Dict[str, str], map_post: Dict[str, str]):
        X_pre, L_pre, X_post, L_post, ages, males = [], [], [], [], [], []
        for p in pids_d:
            z1 = np.load(map_pre[p], allow_pickle=True)
            z2 = np.load(map_post[p], allow_pickle=True)
            a1 = (z1["eeg_physical"].astype(np.float64) * 1e6) if "eeg_physical" in z1.files else z1["eeg"].astype(np.float64)
            a2 = (z2["eeg_physical"].astype(np.float64) * 1e6) if "eeg_physical" in z2.files else z2["eeg"].astype(np.float64)
            w1, l1 = s51._extract_8ep_from_continuous(a1, max_ep=8)
            w2, l2 = s51._extract_8ep_from_continuous(a2, max_ep=8)
            if l1 >= 4 and l2 >= 4:
                s1_std = float(np.std(w1[:l1]))
                s2_std = float(np.std(w2[:l2]))
                if 0.5 <= s1_std <= 200.0 and 0.5 <= s2_std <= 200.0:
                    X_pre.append(w1); L_pre.append(l1); X_post.append(w2); L_post.append(l2)
                    ages.append(float(meta_p.loc[p, "age"]) if pd.notna(meta_p.loc[p, "age"]) else np.nan)
                    sx = str(meta_p.loc[p, "sex"]).strip().lower() if pd.notna(meta_p.loc[p, "sex"]) else ""
                    if sx.startswith("m"):
                        males.append(1.0)
                    elif sx.startswith("f"):
                        males.append(0.0)
                    else:
                        males.append(np.nan)
        if len(X_pre) < 15:
            raise ValueError(f"Dortmund loaded too few valid pairs for 5-fold neural WaveEdit (need >=15, got {len(X_pre)}).")
        return (
            np.stack(X_pre, axis=0), np.asarray(L_pre, dtype=int),
            np.stack(X_post, axis=0), np.asarray(L_post, dtype=int),
            np.asarray(ages, dtype=np.float64), np.asarray(males, dtype=np.float64),
        )

    out_fat: Dict[str, Any] = {
        "ldo3_train_cohorts": sorted(set(coh4[idx_ldo3].tolist())),
        "ldo3_n_train": int(len(idx_ldo3)),
    }
    for eye_key, map_pre, map_post, x_dev_key, l_dev_key in (
        ("EC", piv_pre_ec, piv_post_ec, "X_ec_sub8", "len_ec_sub8"),
        ("EO", piv_pre_eo, piv_post_eo, "X_eo_sub8", "len_eo_sub8"),
    ):
        X_pre, L_pre, X_post, L_post, age_d, male_d = _load_dort_eye(map_pre, map_post)
        N = len(L_pre)
        folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED + (300 if eye_key == "EC" else 400)).split(np.arange(N)))

        # Fit strictly LDO3 10 Brain-Age & Sex decoders (ZERO Dortmund subjects!)
        x_tr_l = s24.apply_car(d4[x_dev_key][idx_ldo3].astype(np.float32), d4[l_dev_key][idx_ldo3].astype(int))
        l_tr_l = d4[l_dev_key][idx_ldo3].astype(int)
        locked_ba = s52._fit_10_locked_brain_age_models(x_tr_l, l_tr_l, age_ldo3, fm_args, device, cnn_epochs, SEED + 311)
        locked_ba_sea = s52._fit_10_locked_brain_age_models(s52.apply_single_subject_ea(x_tr_l, l_tr_l), l_tr_l, age_ldo3, fm_args, device, cnn_epochs, SEED + 312)
        locked_ba_cea = s52._fit_10_locked_brain_age_models(x_tr_l, l_tr_l, age_ldo3, fm_args, device, cnn_epochs, SEED + 313, apply_inner_cohort_ea=True)

        locked_sex = s52._fit_10_clf_source(x_tr_l[ok_sex_ldo3], l_tr_l[ok_sex_ldo3], male_ldo3[ok_sex_ldo3], fm_args, device, cnn_epochs, SEED + 314)
        locked_sex_sea = s52._fit_10_clf_source(s52.apply_single_subject_ea(x_tr_l[ok_sex_ldo3], l_tr_l[ok_sex_ldo3]), l_tr_l[ok_sex_ldo3], male_ldo3[ok_sex_ldo3], fm_args, device, cnn_epochs, SEED + 315)
        locked_sex_cea = s52._fit_10_clf_source(x_tr_l[ok_sex_ldo3], l_tr_l[ok_sex_ldo3], male_ldo3[ok_sex_ldo3], fm_args, device, cnn_epochs, SEED + 316, apply_inner_cohort_ea=True)

        # Direction A: Post-2h Fatigue -> Pre-Battery Fresh
        arms_p2r, alphas_p2r = synthesize_5fold_state_arms(X_post, L_post, X_pre, L_pre, folds, device, we_epochs, SEED + 320)
        rep_p2r, feats_p2r = evaluate_unified_waveform_and_5fm_metrics(arms_p2r, L_post, L_pre, fm_args, n_boot, SEED + 330, folds=folds)

        preds_ba, preds_sex = {}, {}
        for aname in ("Oracle_Tgt", "Raw_Src", "Cov_Recenter", "M1_MeanShift_ZeroFIR", "WaveEdit_Phys", "WaveEdit_Full"):
            L_u = L_pre if aname == "Oracle_Tgt" else L_post
            preds_ba[aname] = _predict_10_from_precomputed_and_cnns(locked_ba, arms_p2r[aname], L_u, feats_p2r[aname], device, is_clf=False)
            preds_sex[aname] = _predict_10_from_precomputed_and_cnns(locked_sex, arms_p2r[aname], L_u, feats_p2r[aname], device, is_clf=True)
        preds_ba["SingleSubj_EA"] = _predict_10_from_precomputed_and_cnns(locked_ba_sea, arms_p2r["SingleSubj_EA"], L_post, feats_p2r["SingleSubj_EA"], device, is_clf=False)
        preds_sex["SingleSubj_EA"] = _predict_10_from_precomputed_and_cnns(locked_sex_sea, arms_p2r["SingleSubj_EA"], L_post, feats_p2r["SingleSubj_EA"], device, is_clf=True)
        # P0-2 FIX: Strictly inductive 5-fold Cohort EA (R_post / R_pre estimated ONLY on tr!)
        x_post_cea = _apply_5fold_inductive_cohort_ea(X_post, L_post, folds)
        x_pre_cea = _apply_5fold_inductive_cohort_ea(X_pre, L_pre, folds)
        preds_ba["Cohort_EA"] = s52._predict_10_brain_age(locked_ba_cea, x_post_cea, L_post, fm_args, device)
        preds_sex["Cohort_EA"] = s52._predict_10_clf_target(locked_sex_cea, x_post_cea, L_post, fm_args, device)
        x_pre_sea = s52.apply_single_subject_ea(X_pre, L_pre)
        orc_ba_ea = {
            "SingleSubj_EA": s52._predict_10_brain_age(locked_ba_sea, x_pre_sea, L_pre, fm_args, device),
            "Cohort_EA": s52._predict_10_brain_age(locked_ba_cea, x_pre_cea, L_pre, fm_args, device),
        }
        orc_sex_ea = {
            "SingleSubj_EA": s52._predict_10_clf_target(locked_sex_sea, x_pre_sea, L_pre, fm_args, device),
            "Cohort_EA": s52._predict_10_clf_target(locked_sex_cea, x_pre_cea, L_pre, fm_args, device),
        }

        cmp_p = [
            ("WaveEdit_Phys", "Raw_Src"), ("WaveEdit_Full", "Raw_Src"),
            ("WaveEdit_Phys", "M1_MeanShift_ZeroFIR"), ("WaveEdit_Full", "M1_MeanShift_ZeroFIR"),
            ("WaveEdit_Full", "WaveEdit_Phys"), ("WaveEdit_Phys", "SingleSubj_EA"),
            ("WaveEdit_Phys", "Cohort_EA"), ("M1_MeanShift_ZeroFIR", "Raw_Src"),
        ]
        ok_age_d = np.isfinite(age_d)
        preds_ba_ok = {a: {m: v[ok_age_d] for m, v in pm.items()} for a, pm in preds_ba.items()}
        orc_ba_ok = {a: {m: v[ok_age_d] for m, v in pm.items()} for a, pm in orc_ba_ea.items()}
        ba_res = _summarize_10dec_regression_and_drift(preds_ba_ok, age_d[ok_age_d], "Oracle_Tgt", n_boot, SEED + 340, cmp_p, per_arm_oracle=orc_ba_ok)

        ok_sex_d = np.isfinite(male_d) & np.isin(male_d, [0.0, 1.0])
        assert int(ok_sex_d.sum()) >= 6 and len(np.unique(male_d[ok_sex_d])) == 2, f"Dortmund {eye_key} invalid sex labels!"
        preds_sex_ok = {a: {m: v[ok_sex_d] for m, v in pm.items()} for a, pm in preds_sex.items()}
        orc_sex_ok = {a: {m: v[ok_sex_d] for m, v in pm.items()} for a, pm in orc_sex_ea.items()}
        sex_res = _summarize_10dec_classification_and_drift(preds_sex_ok, male_d[ok_sex_d].astype(int), "Oracle_Tgt", n_boot, SEED + 345, cmp_p, per_arm_oracle=orc_sex_ok)

        # Direction B: Pre -> Post representation alignment
        arms_r2p, alphas_r2p = synthesize_5fold_state_arms(X_pre, L_pre, X_post, L_post, folds, device, we_epochs, SEED + 350)
        rep_r2p, _ = evaluate_unified_waveform_and_5fm_metrics(arms_r2p, L_pre, L_post, fm_args, n_boot, SEED + 360, folds=folds)

        print(
            f"  [s2_fatigue {eye_key} n={N} Post->Pre] FM5_L2_red%: M1={rep_p2r['arms']['M1_MeanShift_ZeroFIR']['fm5_l2_red_pct_vs_raw']}% | "
            f"Phys={rep_p2r['arms']['WaveEdit_Phys']['fm5_l2_red_pct_vs_raw']}% | Full={rep_p2r['arms']['WaveEdit_Full']['fm5_l2_red_pct_vs_raw']}% | "
            f"LDO3 BA MAE: Pre={ba_res['arms']['Oracle_Tgt']['mean10_mae']:.2f} RawPost={ba_res['arms']['Raw_Src']['mean10_mae']:.2f} "
            f"Phys={ba_res['arms']['WaveEdit_Phys']['mean10_mae']:.2f} Full={ba_res['arms']['WaveEdit_Full']['mean10_mae']:.2f} "
            f"(DriftRed Phys={ba_res['arms']['WaveEdit_Phys']['drift_red_pct_vs_raw']}%, Full={ba_res['arms']['WaveEdit_Full']['drift_red_pct_vs_raw']}%)",
            flush=True,
        )
        out_fat[f"fixed_{eye_key}"] = {
            "n": int(N),
            "Post_to_Pre_ridge_alphas": alphas_p2r,
            "Pre_to_Post_ridge_alphas": alphas_r2p,
            "Post_to_Pre_representation": rep_p2r,
            "Post_to_Pre_LDO3_brain_age_10dec": ba_res,
            "Post_to_Pre_LDO3_sex_10dec": sex_res,
            "Pre_to_Post_representation": rep_r2p,
        }

    return out_fat


# =============================================================================
# BLOCK 3 (s3_task): Mumtaz Active Visual Oddball Cognitive Task (n=44 MDD/HC)
# =============================================================================

def run_s3_mumtaz_cognitive_task(
    fm_args: tuple, device: torch.device, cnn_epochs: int, we_epochs: int, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 3 | s3_task] State 3: Mumtaz Active Visual Oddball Cognitive Task (n=44 MDD/HC) ===", flush=True)
    mum = s51.load_mumtaz_clean_paired()
    mtk = mum["has_task"]
    X_eo, L_eo = s24.apply_car(mum["X_eo"][mtk].astype(np.float32), mum["l_eo"][mtk].astype(int)), mum["l_eo"][mtk].astype(int)
    X_tk, L_tk = s24.apply_car(mum["X_task"][mtk].astype(np.float32), mum["l_task"][mtk].astype(int)), mum["l_task"][mtk].astype(int)
    y = mum["y"][mtk].astype(int)
    N = len(y)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 500).split(np.zeros(N), y))

    out_task: Dict[str, Any] = {"n": int(N), "n_mdd": int(y.sum()), "n_hc": int((1 - y).sum())}

    for dtag, X_src, L_src, X_tgt, L_tgt, dseed in (
        ("TASK_to_EO", X_tk, L_tk, X_eo, L_eo, SEED + 510),
        ("EO_to_TASK", X_eo, L_eo, X_tk, L_tk, SEED + 550),
    ):
        arms_wave, alphas = synthesize_5fold_state_arms(X_src, L_src, X_tgt, L_tgt, folds, device, we_epochs, dseed)
        rep_res, feats_by_arm = evaluate_unified_waveform_and_5fm_metrics(arms_wave, L_src, L_tgt, fm_args, n_boot, dseed + 10, folds=folds)

        # Strict 5-fold frozen target-state 10-decoder MDD transfer (trained on X_tgt[tr], evaluated on edited X_src[va]!)
        arm_keys_eval = ("Oracle_Tgt", "Raw_Src", "SingleSubj_EA", "Cohort_EA", "Cov_Recenter", "M1_MeanShift_ZeroFIR", "WaveEdit_Phys", "WaveEdit_Full")
        preds_locked = {a: {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS} for a in arm_keys_eval}
        orc_sea_m = {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS}
        orc_cea_m = {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS}
        # Also Retrain-All-10 pathology-erasure audit (trained on edited/raw waveforms inside tr, tested on same arm in va!)
        retrain_keys = ("Oracle_Tgt", "Raw_Src", "WaveEdit_Phys", "WaveEdit_Full")
        preds_retrain = {a: {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS} for a in retrain_keys}

        for fi, (tr, va) in enumerate(folds):
            # Fit target-state 10 classifiers strictly inside tr
            locked_tgt = s52._fit_10_clf_source(X_tgt[tr], L_tgt[tr], y[tr], fm_args, device, cnn_epochs, dseed + 20 + fi)
            locked_sea = s52._fit_10_clf_source(s52.apply_single_subject_ea(X_tgt[tr], L_tgt[tr]), L_tgt[tr], y[tr], fm_args, device, cnn_epochs, dseed + 30 + fi)
            locked_cea = s52._fit_10_clf_source(X_tgt[tr], L_tgt[tr], y[tr], fm_args, device, cnn_epochs, dseed + 40 + fi, apply_inner_cohort_ea=True)

            # Fit fold-local Cohort EA cov on unlabeled X_src[tr] & X_tgt[tr] (no leakage from va!)
            _, R_src_tr = s52.apply_cohort_ea(X_src[tr], L_src[tr])
            _, R_tgt_tr = s52.apply_cohort_ea(X_tgt[tr], L_tgt[tr])
            x_va_cea, _ = s52.apply_cohort_ea(X_src[va], L_src[va], R_ref=R_src_tr)
            p_cea_f = s52._predict_10_clf_target(locked_cea, x_va_cea, L_src[va], fm_args, device)
            x_tgt_va_cea, _ = s52.apply_cohort_ea(X_tgt[va], L_tgt[va], R_ref=R_tgt_tr)
            p_orc_cea_f = s52._predict_10_clf_target(locked_cea, x_tgt_va_cea, L_tgt[va], fm_args, device)
            p_orc_sea_f = s52._predict_10_clf_target(locked_sea, s52.apply_single_subject_ea(X_tgt[va], L_tgt[va]), L_tgt[va], fm_args, device)
            for m in ALL10_MODELS:
                preds_locked["Cohort_EA"][m][va] = p_cea_f[m]
                orc_cea_m[m][va] = p_orc_cea_f[m]
                orc_sea_m[m][va] = p_orc_sea_f[m]

            for aname in ("Oracle_Tgt", "Raw_Src", "Cov_Recenter", "M1_MeanShift_ZeroFIR", "WaveEdit_Phys", "WaveEdit_Full"):
                L_u = L_tgt[va] if aname == "Oracle_Tgt" else L_src[va]
                f7_sub = ({bb: feats_by_arm[aname][0][bb][va] for bb in feats_by_arm[aname][0]}, feats_by_arm[aname][1][va])
                p_f = _predict_10_from_precomputed_and_cnns(locked_tgt, arms_wave[aname][va], L_u, f7_sub, device, is_clf=True)
                for m in ALL10_MODELS:
                    preds_locked[aname][m][va] = p_f[m]

            f7_sea_va = ({bb: feats_by_arm["SingleSubj_EA"][0][bb][va] for bb in feats_by_arm["SingleSubj_EA"][0]}, feats_by_arm["SingleSubj_EA"][1][va])
            p_sea_f = _predict_10_from_precomputed_and_cnns(locked_sea, arms_wave["SingleSubj_EA"][va], L_src[va], f7_sea_va, device, is_clf=True)
            for m in ALL10_MODELS:
                preds_locked["SingleSubj_EA"][m][va] = p_sea_f[m]

            # Retrain-All-10 pathology-erasure audit (strictly inner-OOF edited tr waveforms!)
            W_tr_phys = np.zeros_like(X_src[tr])
            W_tr_full = np.zeros_like(X_src[tr])
            for itr, iva in StratifiedKFold(n_splits=3, shuffle=True, random_state=dseed + 60 + fi).split(np.zeros(len(tr)), y[tr]):
                of_in = _fit_and_synth_waveedit_fold(
                    X_src[tr[itr]], L_src[tr[itr]], X_tgt[tr[itr]], L_tgt[tr[itr]],
                    X_src[tr[iva]], L_src[tr[iva]], device, we_epochs=we_epochs, seed=dseed + 70 + fi, run_neural=True,
                )
                W_tr_phys[iva] = of_in["WaveEdit_Phys"]
                W_tr_full[iva] = of_in["WaveEdit_Full"]

            for rname, Xr_tr, Lr_tr, Xr_va, Lr_va in (
                ("Oracle_Tgt", X_tgt[tr], L_tgt[tr], X_tgt[va], L_tgt[va]),
                ("Raw_Src", X_src[tr], L_src[tr], X_src[va], L_src[va]),
                ("WaveEdit_Phys", W_tr_phys, L_src[tr], arms_wave["WaveEdit_Phys"][va], L_src[va]),
                ("WaveEdit_Full", W_tr_full, L_src[tr], arms_wave["WaveEdit_Full"][va], L_src[va]),
            ):
                m_ret = s52._fit_10_clf_source(Xr_tr, Lr_tr, y[tr], fm_args, device, cnn_epochs, dseed + 80 + fi)
                p_r = s52._predict_10_clf_target(m_ret, Xr_va, Lr_va, fm_args, device)
                for m in ALL10_MODELS:
                    preds_retrain[rname][m][va] = p_r[m]

        cmp_l = [
            ("WaveEdit_Phys", "Raw_Src"), ("WaveEdit_Full", "Raw_Src"),
            ("WaveEdit_Phys", "M1_MeanShift_ZeroFIR"), ("WaveEdit_Full", "WaveEdit_Phys"),
            ("WaveEdit_Phys", "Cohort_EA"), ("Oracle_Tgt", "WaveEdit_Phys"),
        ]
        cmp_r = [("WaveEdit_Phys", "Raw_Src"), ("WaveEdit_Full", "Raw_Src"), ("Oracle_Tgt", "WaveEdit_Phys"), ("Oracle_Tgt", "WaveEdit_Full")]
        locked_res = _summarize_10dec_classification_and_drift(preds_locked, y, "Oracle_Tgt", n_boot, dseed + 90, cmp_l, per_arm_oracle={"SingleSubj_EA": orc_sea_m, "Cohort_EA": orc_cea_m})
        retrain_res = _summarize_10dec_classification_and_drift(preds_retrain, y, "Oracle_Tgt", n_boot, dseed + 95, cmp_r)

        print(
            f"  [s3_task {dtag} n={N}] FM5_L2_red%: M1={rep_res['arms']['M1_MeanShift_ZeroFIR']['fm5_l2_red_pct_vs_raw']}% | "
            f"Phys={rep_res['arms']['WaveEdit_Phys']['fm5_l2_red_pct_vs_raw']}% | Full={rep_res['arms']['WaveEdit_Full']['fm5_l2_red_pct_vs_raw']}% | "
            f"Locked MDD AUROC: Orc={locked_res['arms']['Oracle_Tgt']['mean10_auroc']:.3f} Raw={locked_res['arms']['Raw_Src']['mean10_auroc']:.3f} "
            f"Phys={locked_res['arms']['WaveEdit_Phys']['mean10_auroc']:.3f} Full={locked_res['arms']['WaveEdit_Full']['mean10_auroc']:.3f} | "
            f"Retrain: Raw={retrain_res['arms']['Raw_Src']['mean10_auroc']:.3f} Phys={retrain_res['arms']['WaveEdit_Phys']['mean10_auroc']:.3f}",
            flush=True,
        )
        out_task[dtag] = {
            "ridge_alphas": alphas,
            "representation": rep_res,
            "frozen_target_10dec_mdd": locked_res,
            "retrain_10dec_pathology_audit": retrain_res,
        }

    return out_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated subset of s0_eye,s1_sleep,s2_fatigue,s3_task or all")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    blocks = {"s0_eye", "s1_sleep", "s2_fatigue", "s3_task"} if args.only == "all" else {x.strip() for x in args.only.split(",") if x.strip()}
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "16")))
    n_boot = 200 if args.smoke else 2000
    cnn_epochs = 4 if args.smoke else 15
    we_epochs = 2 if args.smoke else 8

    out_path = Path(args.out) if args.out else (OUT_SMOKE_JSON if args.smoke else OUT_JSON)
    out_resolved = str(out_path.resolve())
    if "${WAVEEDIT_READONLY_ARCHIVE}/" in out_resolved or str(CKPT_V4_DIR.resolve()) in out_resolved:
        raise RuntimeError(f"Forbidden output path: {out_resolved}")

    p_v4_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_router_dev4 = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_v4_dev4), "router_dev4": _sha256_file(p_router_dev4)}
    if sha_before != EXPECTED_LOCKED_SHA256:
        raise RuntimeError(f"Locked checkpoint SHA mismatch before start: {sha_before}")

    try:
        print(f"Step 53 started | smoke={args.smoke} | blocks={sorted(blocks)} | device={device} | n_boot={n_boot} | we_epochs={we_epochs}", flush=True)
        d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
        z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
        dev_ids = set(int(x) for x in d4["anon_person_id"].tolist())
        ext5_ids = set(int(x) for x in z5["anon_person_id"].tolist())
        if len(dev_ids & ext5_ids) != 0:
            raise RuntimeError("Bare person_id overlap DEV4 vs EXT5!")
        b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_v4_dev4, device)
        ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)
        router_dev4 = torch.load(p_router_dev4, map_location="cpu", weights_only=False)

        print("  Loading 5 frozen EEG foundation models...", flush=True)
        lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
        ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
        biot_m = s9.load_frozen_biot(device)
        cb_m = s9.load_frozen_cbramod(device)
        nrvq_dec, nrvq_sc = s9.load_frozen_neurorvq(device)
        for m_fm in (lb_m, ep_m, biot_m, cb_m, nrvq_dec):
            m_fm.eval()
        fm_args = (lb_m, lb_ch, ep_m, ep_cids, m200_256, biot_m, cb_m, nrvq_dec, nrvq_sc, device)

        result: Dict[str, Any] = {
            "meta": {
                "step": "step53_non_eyestate_waveform_editing_audit",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "smoke": bool(args.smoke),
                "blocks": sorted(blocks),
                "device": str(device),
                "n_boot": int(n_boot),
                "cnn_epochs": int(cnn_epochs),
                "we_epochs": int(we_epochs),
                "locked_sha256_before": sha_before,
            }
        }

        if "s0_eye" in blocks:
            result["s0_eye_anchor"] = run_s0_eye_anchor(d4, z5, ok_dev, b_v4_dev4, fm_args, device, cnn_epochs, n_boot, args.smoke)
        if "s1_sleep" in blocks:
            result["s1_sleep_deprivation"] = run_s1_sleep_deprivation(d4, ok_dev, router_dev4, fm_args, device, cnn_epochs, we_epochs, n_boot, args.smoke)
        if "s2_fatigue" in blocks:
            result["s2_dortmund_fatigue"] = run_s2_dortmund_fatigue(d4, ok_dev, fm_args, device, cnn_epochs, we_epochs, n_boot, args.smoke)
        if "s3_task" in blocks:
            result["s3_mumtaz_cognitive_task"] = run_s3_mumtaz_cognitive_task(fm_args, device, cnn_epochs, we_epochs, n_boot, args.smoke)

        sha_after = {"v4_dev4": _sha256_file(p_v4_dev4), "router_dev4": _sha256_file(p_router_dev4)}
        if sha_after != EXPECTED_LOCKED_SHA256:
            raise RuntimeError(f"Locked checkpoint modified! {sha_before} vs {sha_after}")
        result["meta"]["locked_sha256_after"] = sha_after
        result["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Step 53 completed in {result['meta']['elapsed_sec']}s -> {out_path}", flush=True)
    finally:
        sha_fin = {"v4_dev4": _sha256_file(p_v4_dev4), "router_dev4": _sha256_file(p_router_dev4)}
        if sha_fin != EXPECTED_LOCKED_SHA256:
            raise RuntimeError(f"Locked checkpoint integrity check failed in finally: {sha_fin}")


if __name__ == "__main__":
    main()
