#!/usr/bin/env python3
"""
Step 55: Comprehensive Reviewer Remediation Audit (Blocks E1-E4).

Read-only with respect to locked WaveEdit-v4 and Conjoint M4 router checkpoints
(SHA-256 verified before and after). Zero writes to /data0 or spec/decisions.md.

Blocks:
  E1 (ext5_ablation_and_comparators):
    - Preprocessing-equalized ablation ladder on EXT5 (n=260, unified 10-decoder A2 panel):
      Raw_EO -> OcularClip_Only -> GroupMean_FIR -> Indiv_Stage1_FIR -> Fast_NoFlow -> Full_v4
      evaluated under BOTH Raw-EC-trained frozen decoders AND OcularClip-EC-trained frozen decoders.
    - Missing comparators: Single-Subject CMMN, Cohort CMMN, Dual-Frozen (EC+EO) + M4 Router.
    - Known-state ceiling vs Unlabeled Auto-Router M4 end-to-end vs Pooled 2N Full.
    - Blind forced editing on native EC, constant-mean baseline, calibration slope, Bland-Altman LoA,
      within-subject ICC(A,1), and per-site MAE across all 5 unseen sites.
  E2 (dementia_m4_safety):
    - Exact p_eff > 0.15 active-edit window rate, weight quantiles, waveform relative L2,
      IAF & posterior theta/alpha & delta+theta slowing preservation in AD (n=36), FTD (n=23), CN (n=29),
      plus 10-decoder AD vs CN and FTD vs CN AUROC, Brier, and subject-level flip rate.
  E3 (pd_calibration_and_router3src):
    - Cross-hospital PD (Site A EC n=136 <-> Site B EO n=149) prevalence, Murphy 3-term Brier
      decomposition (reliability, resolution, uncertainty), logistic calibration intercept & slope,
      and prior-shifted Raw baseline.
    - 3-cohort (DEV4 minus TDBRAIN) zero-exposure conjoint M4 router tested on TDBRAIN MDD (n=343)
      and HC (n=171).
    - Holm-Bonferroni multiplicity audit across prespecified primary manuscript endpoints.
  E4 (hospital_999_within_patient):
    - Within-patient consistency on hospital archive records (>=64 s): first-16s Raw vs Despike vs
      Soft-M4 against same-patient rest-of-record clean EC reference (p_eff <= 0.15).
    - Hospital diagnostic preservation (SCZ vs Anxiety, MDD vs Anxiety, Bipolar vs Anxiety) before vs
      after M4 soft editing on the stratified hospital sample.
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
from pathlib import Path
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "16")
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import signal
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
EXT_CACHE = RES_DIR / "ext_clinical_cache"
OUT_JSON = RES_DIR / "step55_reviewer_remediation_audit.json"
OUT_SMOKE_JSON = RES_DIR / "step55_reviewer_remediation_audit_smoke.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step17_psyeeg_9284_hospital_deployment as s17
import step18_psyeeg_ablation_and_5fm as s18
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24d2_waveedit_v3_pareto_audit as d2
import step25b_xyz_stage2_psyeeg_and_scaling_curve as s25b
import step27_astra_audit_remediation_plan_b as s27
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50
import step52_q1_q7_q8_q10_envelope_tta_crosspd_state2 as s52
import step53_non_eyestate_waveform_editing_spectrum as s53
import step54a_multistate_upgrade_and_router_audit as s54a
import step54b_multistate_pooled_training_head2head as s54b

SEED = 20261216
FS = 200.0
ALL10_MODELS = s50.ALL10_MODELS
FM_NAMES = tuple(s24.FM_NAMES)
TRAD_ML = tuple(s24.TRAD_ML)
CNNS = tuple(s24.CNNS)

EXPECTED_LOCKED_SHA256 = {
    "v4_dev4": "c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199",
    "v4_3src": "4b13c6417e1d2cef4f7b1142d428c2993336357b3a46b2095e3d888bc8aec79a",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _paired_boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    p = max(min(p, 1.0), 1.0 / (n_boot + 1.0))
    return {
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "delta_a_minus_b": round(obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(p, 4),
    }


def _reg_metrics_10(preds: Dict[str, np.ndarray], y: np.ndarray, oracle_preds: Dict[str, np.ndarray]) -> Dict[str, Any]:
    per_mae = {m: float(mean_absolute_error(y, preds[m])) for m in ALL10_MODELS}
    per_r = {m: float(np.corrcoef(y, preds[m])[0, 1]) if np.std(preds[m]) > 1e-8 else 0.0 for m in ALL10_MODELS}
    per_slope = {}
    for m in ALL10_MODELS:
        yv = np.asarray(y, dtype=np.float64)
        pv = np.asarray(preds[m], dtype=np.float64)
        per_slope[m] = float(np.cov(yv, pv, ddof=1)[0, 1] / max(np.var(yv, ddof=1), 1e-12))
    per_drift = {m: float(np.mean(np.abs(preds[m] - oracle_preds[m]))) for m in ALL10_MODELS}
    ens_pred = np.mean([preds[m] for m in ALL10_MODELS], axis=0)
    ens_ora = np.mean([oracle_preds[m] for m in ALL10_MODELS], axis=0)
    ba_diff = ens_pred - ens_ora
    ba_bias = float(np.mean(ba_diff))
    ba_sd = float(np.std(ba_diff, ddof=1))
    icc_ws = s52._icc_a1_and_var_decomp(ens_pred, ens_ora)["icc_a1"]
    return {
        "mean10_mae": round(float(np.mean(list(per_mae.values()))), 4),
        "mean5_fm_mae": round(float(np.mean([per_mae[m] for m in FM_NAMES])), 4),
        "mean2_cnn_mae": round(float(np.mean([per_mae[m] for m in CNNS])), 4),
        "mean3_trad_mae": round(float(np.mean([per_mae[m] for m in TRAD_ML])), 4),
        "mean10_r": round(float(np.mean(list(per_r.values()))), 4),
        "mean10_cal_slope": round(float(np.mean(list(per_slope.values()))), 4),
        "mean10_drift_vs_oracle": round(float(np.mean(list(per_drift.values()))), 4),
        "ens10_mae": round(float(mean_absolute_error(y, ens_pred)), 4),
        "ens10_ws_icc_vs_oracle": round(float(icc_ws), 4),
        "ens10_bland_altman_bias": round(ba_bias, 4),
        "ens10_bland_altman_loa95": [round(ba_bias - 1.96 * ba_sd, 4), round(ba_bias + 1.96 * ba_sd, 4)],
        "per_model_mae": {k: round(v, 4) for k, v in per_mae.items()},
    }


def _subject_mean10_abs_err(preds: Dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    return np.mean([np.abs(preds[m] - y) for m in ALL10_MODELS], axis=0)


def _compute_barycenter_rfft_psd(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Geometric-mean (log-space mean) rfft PSD barycenter across all valid windows (C, F)."""
    log_psds = []
    for i in range(len(L)):
        k = int(L[i])
        if k <= 0:
            continue
        spec = np.fft.rfft(X[i, :k].astype(np.float64), axis=-1)
        psd = np.mean(np.abs(spec) ** 2, axis=0)
        log_psds.append(np.log(np.maximum(psd, 1e-12)))
    return np.exp(np.mean(log_psds, axis=0))


def _apply_cmmn(X: np.ndarray, L: np.ndarray, S_bary: np.ndarray, mode: str = "cohort") -> np.ndarray:
    """
    Convolution Monge Mapping Normalization (Gnassounou et al., NeurIPS 2023):
    Zero-phase 1D Fourier-domain Monge transport H(c, f) = sqrt(S_bary(c, f) / S_src(c, f)).
    mode='cohort': align target cohort mean PSD to source barycenter;
    mode='single': align each individual recording's PSD to source barycenter.
    """
    out = np.zeros_like(X, dtype=np.float32)
    if mode == "cohort":
        S_src = _compute_barycenter_rfft_psd(X, L)
        H_coh = np.sqrt(np.clip(S_bary / np.maximum(S_src, 1e-12), 0.1, 10.0))
        for i in range(len(L)):
            k = int(L[i])
            if k <= 0:
                continue
            ep = X[i, :k].astype(np.float64)
            y = np.fft.irfft(np.fft.rfft(ep, axis=-1) * H_coh[None, :, :], n=ep.shape[-1], axis=-1)
            y = y - np.mean(y, axis=1, keepdims=True)
            out[i, :k] = y.astype(np.float32)
    else:
        for i in range(len(L)):
            k = int(L[i])
            if k <= 0:
                continue
            ep = X[i, :k].astype(np.float64)
            spec = np.fft.rfft(ep, axis=-1)
            S_sub = np.mean(np.abs(spec) ** 2, axis=0)
            H_sub = np.sqrt(np.clip(S_bary / np.maximum(S_sub, 1e-12), 0.1, 10.0))
            y = np.fft.irfft(spec * H_sub[None, :, :], n=ep.shape[-1], axis=-1)
            y = y - np.mean(y, axis=1, keepdims=True)
            out[i, :k] = y.astype(np.float32)
    return out


def _synth_v4_ablation_stages(
    X_eo: np.ndarray,
    L_eo: np.ndarray,
    b_v4: Dict[str, Any],
    dM_pop: np.ndarray,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Return every incremental stage of WaveEdit-v4 under identical locked weights."""
    cfg = b_v4["config"]
    N = X_eo.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo, L_eo)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_eo_inv = M_eo_inv_3d.reshape(N, 720)

    # Stage 0: Pre-CAR selective ocular compression ONLY (zero spectral shift)
    x_clip = s42.apply_selective_ocular_compression(
        X_eo, L_eo, cfg["kappa_ant_ocular"], cfg["kappa_mid_front"], cfg["kappa_post_safe"], cfg["ocular_cutoff_hz"]
    )
    # Stage 1a: OcularClip + Population-mean EO->EC shift zero-phase FIR (zero individualization)
    dM_pop_b = np.repeat(dM_pop[None, :, :], N, axis=0)
    x_group_fir = s42.synthesize_Aprime_2_m1(X_eo, L_eo, M_eo, dM_pop_b, cfg)
    # Stage 1b: OcularClip + Individualized Ridge+ResMLP+ReserveCal zero-phase FIR (no Stage-2 flow/deepfilt)
    dM_r = s7.predict_ridge(b_v4["m_r_tr"], M_eo_inv).reshape(N, 16, 45)
    dM_m = d2.predict_resmlp_1hz(b_v4["resmlp_fwd"], b_v4["mu_x_fwd"], b_v4["sd_x_fwd"], M_eo_inv_3d, dM_r, device)
    dM_m_cal, _ = s42.apply_spectral_reserve_calib(dM_m, X_eo, L_eo, M_eo, b_v4["res_cal_fwd"])
    x_indiv_fir = s42.synthesize_Aprime_2_m1(X_eo, L_eo, M_eo, dM_m_cal, cfg)
    # Stage 2a: Fast WaveEdit (Stage-1 + complex deep-filter WITHOUT temporal flow matching)
    x_fast_noflow = q_eq.apply_waveedit_equiv(b_v4["m_we"], x_indiv_fir, L_eo, device)
    # Stage 2b: Full WaveEdit v4 (Stage-1 + temporal flow matching + complex deep-filter)
    x_flow = d2.apply_controlled_det_flow(b_v4["m_flow_fwd"], x_indiv_fir, L_eo, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    x_full_v4 = q_eq.apply_waveedit_equiv(b_v4["m_we"], x_flow, L_eo, device)

    return {
        "OcularClip_Only": s24.apply_car(x_clip, L_eo),
        "GroupMean_FIR": s24.apply_car(x_group_fir, L_eo),
        "Indiv_Stage1_FIR": s24.apply_car(x_indiv_fir, L_eo),
        "Fast_NoFlow": s24.apply_car(x_fast_noflow, L_eo),
        "Full_WaveEdit_v4": s24.apply_car(x_full_v4, L_eo),
    }


def _score_m4_windows_per_subject(
    X: np.ndarray, L: np.ndarray, router_ckpt: Dict[str, Any]
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return per-subject arrays of p_eff and dead-zone soft weight w under locked M4 conjoint router."""
    det_b = router_ckpt["det_bundle"]
    oc_b = (router_ckpt["mu_ocular"], router_ckpt["sd_ocular"], router_ckpt["clf_ocular"])
    mode = str(router_ckpt["selected_gate_mode"])
    p_low = float(router_ckpt["selected_p_low"])
    gamma = float(router_ckpt["selected_gamma"])
    mu_s, sd_s, clf_s = det_b
    mu_o, sd_o, clf_o = oc_b

    peff_list, w_list = [], []
    for i in range(len(L)):
        k = int(L[i])
        if k <= 0:
            peff_list.append(np.zeros(0, dtype=np.float64))
            w_list.append(np.zeros(0, dtype=np.float64))
            continue
        wins = X[i, :k].astype(np.float32)
        wins = wins - wins.mean(axis=1, keepdims=True)
        # 98-dim spectral detector features
        fs_w = s16.extract_window_detector_features(wins)
        p_spec = clf_s.predict_proba(np.nan_to_num((fs_w - mu_s) / sd_s))[:, 1]
        fo_w = s44.extract_ocular_kinematic_features(wins)
        p_oc = clf_o.predict_proba((fo_w - mu_o[None, :]) / sd_o[None, :])[:, 1]
        p_eff = s44.combine_conjoint_prob(p_spec, p_oc, mode)
        w = np.clip((p_eff - p_low) / max(1.0 - p_low, 1e-6), 0.0, 1.0) ** gamma
        peff_list.append(p_eff)
        w_list.append(w)
    return peff_list, w_list


def _murphy_brier_decomposition(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Exact 3-term Murphy Brier decomposition (Reliability - Resolution + Uncertainty) + logistic calibration."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = len(y)
    y_bar = float(np.mean(y))
    unc = y_bar * (1.0 - y_bar)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rel, res = 0.0, 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        nb = int(np.sum(m))
        if nb == 0:
            continue
        p_b = float(np.mean(p[m]))
        o_b = float(np.mean(y[m]))
        rel += (nb / n) * ((p_b - o_b) ** 2)
        res += (nb / n) * ((o_b - y_bar) ** 2)
    brier_raw = float(np.mean((p - y) ** 2))
    # Logistic calibration intercept & slope: logit(P(Y=1)) = alpha + beta * logit(p)
    lp = logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(lp, y.astype(int))
    cal_slope = float(lr.coef_[0, 0])
    cal_intercept = float(lr.intercept_[0])
    # Calibration-in-the-large intercept with slope fixed to 1 (via simple 1D Newton/grid)
    grid_a = np.linspace(-3.0, 3.0, 601)
    cil = float(grid_a[np.argmin([np.abs(np.mean(expit(lp[:, 0] + a)) - y_bar) for a in grid_a])])
    return {
        "brier": round(brier_raw, 4),
        "reliability": round(float(rel), 4),
        "resolution": round(float(res), 4),
        "uncertainty": round(float(unc), 4),
        "brier_check_rel_minus_res_plus_unc": round(float(rel - res + unc), 4),
        "cal_intercept": round(cal_intercept, 4),
        "cal_slope": round(cal_slope, 4),
        "cal_in_the_large": round(cil, 4),
        "mean_pred_prob": round(float(np.mean(p)), 4),
        "prevalence": round(y_bar, 4),
    }


# =============================================================================
# BLOCK E1: EXT5 Ablation Ladder + CMMN + Dual-Frozen + Auto-Router vs Pooled 2N
# =============================================================================
def run_e1_ext5_ablation_and_comparators(
    d4: Any,
    z5: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 55 | E1] EXT5 (n=260) Preprocessing-Equalized Ablation, CMMN, Dual-Frozen & Auto-Router ===", flush=True)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    if smoke:
        idx_dev = idx_dev[:80]
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_tr = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_tr = d4["len_eo_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    pid_tr = d4["anon_person_id"][idx_dev].astype(int)

    cfg = b_v4_dev4["config"]
    xec_tr_clip = s24.apply_car(
        s42.apply_selective_ocular_compression(
            xec_tr, lec_tr, cfg["kappa_ant_ocular"], cfg["kappa_mid_front"], cfg["kappa_post_safe"], cfg["ocular_cutoff_hz"]
        ),
        lec_tr,
    )

    n_e5 = 30 if smoke else len(z5["age"])
    xec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    lec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    leo5 = z5["len_eo_sub8"][:n_e5].astype(int)
    age5 = z5["age"][:n_e5].astype(np.float64)
    site5 = np.array([str(c) for c in z5["cohort_code"][:n_e5].tolist()])

    # DEV4 population-mean EO->EC shift (zero EXT5 exposure) & DEV4 EC rfft barycenter for CMMN
    M_ec_tr = s7.compute_mean_log_stft_45(xec_tr, lec_tr)
    M_eo_tr = s7.compute_mean_log_stft_45(xeo_tr, leo_tr)
    dM_pop = np.mean(M_ec_tr - M_eo_tr, axis=0)
    S_bary_ec = _compute_barycenter_rfft_psd(xec_tr, lec_tr)

    # Synthesize all ablation stages on EXT5 EO + native EC
    stages_eo = _synth_v4_ablation_stages(xeo5, leo5, b_v4_dev4, dM_pop, device)
    x_ec5_clip = s24.apply_car(
        s42.apply_selective_ocular_compression(
            xec5, lec5, cfg["kappa_ant_ocular"], cfg["kappa_mid_front"], cfg["kappa_post_safe"], cfg["ocular_cutoff_hz"]
        ),
        lec5,
    )
    x_blind_ec = s24.apply_car(s42.synth_eo2ec_v4(xec5, lec5, b_v4_dev4, device)["WaveEdit_v4_ZS"], lec5)

    # CMMN comparators
    x_cmmn_single = _apply_cmmn(xeo5, leo5, S_bary_ec, mode="single")
    x_cmmn_cohort = _apply_cmmn(xeo5, leo5, S_bary_ec, mode="cohort")

    # Auto-router M4 soft-edited EO & EC (EXACT s44.soft_dte_mix)
    det_b = router_ckpt["det_bundle"]
    oc_b = (router_ckpt["mu_ocular"], router_ckpt["sd_ocular"], router_ckpt["clf_ocular"])
    sel_mode = str(router_ckpt["selected_gate_mode"])
    sel_plow = float(router_ckpt["selected_p_low"])
    sel_gamma = float(router_ckpt["selected_gamma"])
    x_auto_m4_eo, st_m4_eo = s44.soft_dte_mix(xeo5, stages_eo["Full_WaveEdit_v4"], leo5, det_b, oc_b, sel_mode, sel_plow, sel_gamma)
    x_auto_m4_ec, st_m4_ec = s44.soft_dte_mix(xec5, x_blind_ec, lec5, det_b, oc_b, sel_mode, sel_plow, sel_gamma)
    x_auto_m4_eo = s24.apply_car(x_auto_m4_eo, leo5)
    x_auto_m4_ec = s24.apply_car(x_auto_m4_ec, lec5)
    peff_eo_list, w_eo_list = _score_m4_windows_per_subject(xeo5, leo5, router_ckpt)
    peff_eo_sub = np.array([float(np.mean(p)) for p in peff_eo_list], dtype=np.float64)
    w_eo_sub = np.array([float(np.mean(w)) for w in w_eo_list], dtype=np.float64)

    # Pre-extract features for training sets
    f7_ec_tr, cov_ec_tr = s50._extract_stateless_7_and_cov(xec_tr, lec_tr, fm_args)
    f7_eo_tr, cov_eo_tr = s50._extract_stateless_7_and_cov(xeo_tr, leo_tr, fm_args)
    f7_ec_tr_clip, cov_ec_tr_clip = s50._extract_stateless_7_and_cov(xec_tr_clip, lec_tr, fm_args)

    # Fit 4 decoder families on exact same DEV4 subjects:
    # (1) m_ec (frozen Single-EC), (2) m_eo (frozen Single-EO for Dual-Frozen+Router),
    # (3) m_ec_clip (preprocessing-equalized EC trained with identical ocular clip!),
    # (4) m_2n_full (Pooled 2N Full Epoch)
    m_ec = s54b._fit_10_reg_fair(xec_tr, lec_tr, age_tr, f7_ec_tr, cov_ec_tr, device, cnn_epochs, SEED + 10)
    m_eo = s54b._fit_10_reg_fair(xeo_tr, leo_tr, age_tr, f7_eo_tr, cov_eo_tr, device, cnn_epochs, SEED + 11)
    m_ec_clip = s54b._fit_10_reg_fair(xec_tr_clip, lec_tr, age_tr, f7_ec_tr_clip, cov_ec_tr_clip, device, cnn_epochs, SEED + 12)

    X_2n = np.concatenate([xec_tr, xeo_tr], axis=0)
    L_2n = np.concatenate([lec_tr, leo_tr], axis=0)
    y_2n = np.concatenate([age_tr, age_tr], axis=0)
    g_2n = np.concatenate([pid_tr, pid_tr], axis=0)
    sw_2n = np.full(len(y_2n), 0.5, dtype=np.float64)
    f7_2n, cov_2n = s54b._concat_f7(f7_ec_tr, cov_ec_tr, f7_eo_tr, cov_eo_tr)
    m_2n_full = s54b._fit_10_reg_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, cnn_epochs, SEED + 41, groups=g_2n, sample_weight=sw_2n)

    def _pred_all(model_bundle, X_arr, L_arr):
        f7_a, cov_a = s50._extract_stateless_7_and_cov(X_arr, L_arr, fm_args)
        return s53._predict_10_from_precomputed_and_cnns(model_bundle, X_arr, L_arr, (f7_a, cov_a), device, False), (f7_a, cov_a)

    # Evaluate all arms on m_ec
    p_ec_on_ec, fc_ec5 = _pred_all(m_ec, xec5, lec5)
    p_ec_on_eo, fc_eo5 = _pred_all(m_ec, xeo5, leo5)
    p_eo_on_eo = s53._predict_10_from_precomputed_and_cnns(m_eo, xeo5, leo5, fc_eo5, device, False)

    p_clip, fc_clip = _pred_all(m_ec, stages_eo["OcularClip_Only"], leo5)
    p_gmfir, fc_gmfir = _pred_all(m_ec, stages_eo["GroupMean_FIR"], leo5)
    p_ifir, fc_ifir = _pred_all(m_ec, stages_eo["Indiv_Stage1_FIR"], leo5)
    p_fast, fc_fast = _pred_all(m_ec, stages_eo["Fast_NoFlow"], leo5)
    p_full, fc_full = _pred_all(m_ec, stages_eo["Full_WaveEdit_v4"], leo5)
    p_cmmn_s, _ = _pred_all(m_ec, x_cmmn_single, leo5)
    p_cmmn_c, _ = _pred_all(m_ec, x_cmmn_cohort, leo5)
    p_auto_eo, fc_auto_eo = _pred_all(m_ec, x_auto_m4_eo, leo5)
    p_auto_ec, _ = _pred_all(m_ec, x_auto_m4_ec, lec5)
    p_blind_ec, _ = _pred_all(m_ec, x_blind_ec, lec5)

    # Pooled 2N Full predictions
    p_2nf_ec = s53._predict_10_from_precomputed_and_cnns(m_2n_full, xec5, lec5, fc_ec5, device, False)
    p_2nf_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_full, xeo5, leo5, fc_eo5, device, False)
    p_2nf_auto_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_full, x_auto_m4_eo, leo5, fc_auto_eo, device, False)
    p_2nf_full_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_full, stages_eo["Full_WaveEdit_v4"], leo5, fc_full, device, False)

    # Dual-Frozen (EC + EO) + M4 Router comparators
    p_dual_soft_peff = {m: (1.0 - peff_eo_sub) * p_ec_on_eo[m] + peff_eo_sub * p_eo_on_eo[m] for m in ALL10_MODELS}
    p_dual_soft_w = {m: (1.0 - w_eo_sub) * p_ec_on_eo[m] + w_eo_sub * p_eo_on_eo[m] for m in ALL10_MODELS}
    sw_hard = (peff_eo_sub >= 0.50).astype(np.float64)
    p_dual_hard = {m: (1.0 - sw_hard) * p_ec_on_eo[m] + sw_hard * p_eo_on_eo[m] for m in ALL10_MODELS}

    # Preprocessing-equalized m_ec_clip predictions (EC decoder trained with identical ocular clip!)
    p_ecclip_on_ecclip, _ = _pred_all(m_ec_clip, x_ec5_clip, lec5)
    p_ecclip_on_clip = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["OcularClip_Only"], leo5, fc_clip, device, False)
    p_ecclip_on_gmfir = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["GroupMean_FIR"], leo5, fc_gmfir, device, False)
    p_ecclip_on_ifir = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["Indiv_Stage1_FIR"], leo5, fc_ifir, device, False)
    p_ecclip_on_full = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["Full_WaveEdit_v4"], leo5, fc_full, device, False)

    arms_main = {
        "Oracle_SingleEC_on_EC": p_ec_on_ec,
        "Raw_EO": p_ec_on_eo,
        "OcularClip_Only_EO": p_clip,
        "GroupMean_FIR_EO": p_gmfir,
        "Indiv_Stage1_FIR_EO": p_ifir,
        "Fast_NoFlow_EO": p_fast,
        "Full_WaveEdit_v4_EO": p_full,
        "SingleSubj_CMMN_EO": p_cmmn_s,
        "Cohort_CMMN_EO": p_cmmn_c,
        "AutoRouter_M4_WaveEdit_EO": p_auto_eo,
        "AutoRouter_M4_WaveEdit_EC": p_auto_ec,
        "Blind_WaveEdit_on_EC": p_blind_ec,
        "DualFrozen_OracleEO_on_EO": p_eo_on_eo,
        "DualFrozen_M4_SoftPeff_EO": p_dual_soft_peff,
        "DualFrozen_M4_SoftW_EO": p_dual_soft_w,
        "DualFrozen_M4_Hard050_EO": p_dual_hard,
        "Pooled_2N_Full_RawEO": p_2nf_eo,
        "Pooled_2N_Full_AutoM4_EO": p_2nf_auto_eo,
        "Pooled_2N_Full_WaveEdit_EO": p_2nf_full_eo,
    }
    oracle_map = {k: (p_2nf_ec if k.startswith("Pooled_2N") else p_ec_on_ec) for k in arms_main}

    summaries = {k: _reg_metrics_10(v, age5, oracle_map[k]) for k, v in arms_main.items()}
    const_mean_mae = float(mean_absolute_error(age5, np.full_like(age5, np.mean(age_tr))))

    # Paired bootstrap contrasts on subject-level mean10 absolute error
    errs = {k: _subject_mean10_abs_err(v, age5) for k, v in arms_main.items()}
    contrast_pairs = [
        ("OcularClip_Only_EO", "Raw_EO"),
        ("GroupMean_FIR_EO", "OcularClip_Only_EO"),
        ("Indiv_Stage1_FIR_EO", "GroupMean_FIR_EO"),
        ("Fast_NoFlow_EO", "Indiv_Stage1_FIR_EO"),
        ("Full_WaveEdit_v4_EO", "Indiv_Stage1_FIR_EO"),
        ("Full_WaveEdit_v4_EO", "GroupMean_FIR_EO"),
        ("Full_WaveEdit_v4_EO", "OcularClip_Only_EO"),
        ("Full_WaveEdit_v4_EO", "SingleSubj_CMMN_EO"),
        ("Full_WaveEdit_v4_EO", "Cohort_CMMN_EO"),
        ("Full_WaveEdit_v4_EO", "DualFrozen_OracleEO_on_EO"),
        ("AutoRouter_M4_WaveEdit_EO", "Raw_EO"),
        ("AutoRouter_M4_WaveEdit_EO", "Pooled_2N_Full_RawEO"),
        ("AutoRouter_M4_WaveEdit_EO", "DualFrozen_M4_SoftPeff_EO"),
        ("AutoRouter_M4_WaveEdit_EO", "DualFrozen_M4_Hard050_EO"),
        ("Pooled_2N_Full_AutoM4_EO", "Pooled_2N_Full_RawEO"),
        ("AutoRouter_M4_WaveEdit_EC", "Oracle_SingleEC_on_EC"),
        ("Blind_WaveEdit_on_EC", "Oracle_SingleEC_on_EC"),
    ]
    contrasts = {f"{a}_minus_{b}": _paired_boot_diff(errs[a], errs[b], n_boot, SEED + 100 + idx) for idx, (a, b) in enumerate(contrast_pairs)}

    # Equalized-preprocessing decoder (m_ec_clip) summary & contrasts
    arms_eq = {
        "ECClip_on_ECClip": p_ecclip_on_ecclip,
        "ECClip_on_OcularClipEO": p_ecclip_on_clip,
        "ECClip_on_GroupMeanFIR": p_ecclip_on_gmfir,
        "ECClip_on_IndivStage1FIR": p_ecclip_on_ifir,
        "ECClip_on_FullWaveEditV4": p_ecclip_on_full,
    }
    eq_summaries = {k: _reg_metrics_10(v, age5, p_ecclip_on_ecclip) for k, v in arms_eq.items()}
    eq_errs = {k: _subject_mean10_abs_err(v, age5) for k, v in arms_eq.items()}
    eq_contrasts = {
        f"{a}_minus_{b}": _paired_boot_diff(eq_errs[a], eq_errs[b], n_boot, SEED + 200 + idx)
        for idx, (a, b) in enumerate([
            ("ECClip_on_GroupMeanFIR", "ECClip_on_OcularClipEO"),
            ("ECClip_on_IndivStage1FIR", "ECClip_on_GroupMeanFIR"),
            ("ECClip_on_FullWaveEditV4", "ECClip_on_IndivStage1FIR"),
            ("ECClip_on_FullWaveEditV4", "ECClip_on_OcularClipEO"),
        ])
    }

    # Per-site breakdown across all 5 unseen sites
    per_site: Dict[str, Any] = {}
    key_site_arms = ["Oracle_SingleEC_on_EC", "Raw_EO", "OcularClip_Only_EO", "GroupMean_FIR_EO", "Indiv_Stage1_FIR_EO", "Full_WaveEdit_v4_EO", "AutoRouter_M4_WaveEdit_EO", "Pooled_2N_Full_RawEO", "Pooled_2N_Full_WaveEdit_EO"]
    for st in sorted(np.unique(site5).tolist()):
        m = site5 == st
        per_site[st] = {
            "n": int(np.sum(m)),
            "age_mean_sd": [round(float(np.mean(age5[m])), 2), round(float(np.std(age5[m])), 2)],
            "arms_mean10_mae": {ak: round(float(np.mean(errs[ak][m])), 4) for ak in key_site_arms},
        }
    loso_delta_full_vs_raw = []
    for st in sorted(np.unique(site5).tolist()):
        m = site5 != st
        loso_delta_full_vs_raw.append(round(float(np.mean(errs["Full_WaveEdit_v4_EO"][m] - errs["Raw_EO"][m])), 4))

    print(
        f"  [E1] ConstMean={const_mean_mae:.2f} | RawEO={summaries['Raw_EO']['mean10_mae']:.2f} | "
        f"Clip={summaries['OcularClip_Only_EO']['mean10_mae']:.2f} | GrpFIR={summaries['GroupMean_FIR_EO']['mean10_mae']:.2f} | "
        f"IndFIR={summaries['Indiv_Stage1_FIR_EO']['mean10_mae']:.2f} | Fast={summaries['Fast_NoFlow_EO']['mean10_mae']:.2f} | "
        f"FullV4={summaries['Full_WaveEdit_v4_EO']['mean10_mae']:.2f} | CMMN_1={summaries['SingleSubj_CMMN_EO']['mean10_mae']:.2f} | "
        f"CMMN_C={summaries['Cohort_CMMN_EO']['mean10_mae']:.2f} | AutoM4={summaries['AutoRouter_M4_WaveEdit_EO']['mean10_mae']:.2f} | "
        f"DualM4={summaries['DualFrozen_M4_SoftPeff_EO']['mean10_mae']:.2f} | Pool2N={summaries['Pooled_2N_Full_RawEO']['mean10_mae']:.2f}",
        flush=True,
    )
    return {
        "n_ext5": int(n_e5),
        "dev4_mean_age_constant_baseline_mae": round(const_mean_mae, 4),
        "m4_gate_stats_eo100": st_m4_eo,
        "m4_gate_stats_ec100": st_m4_ec,
        "arms": summaries,
        "contrasts": contrasts,
        "equalized_clip_ec_decoder": {"arms": eq_summaries, "contrasts": eq_contrasts},
        "per_site_breakdown": per_site,
        "loso_full_v4_minus_raw_range": [min(loso_delta_full_vs_raw), max(loso_delta_full_vs_raw)],
    }


# =============================================================================
# BLOCK E2: Dementia (AD/FTD/CN, n=88) M4 Active-Edit (p>0.15) Biomarker & Flip Audit
# =============================================================================
def _posterior_spectral_biomarkers(X: np.ndarray, L: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute subject-level occipital/parietal (P3,P4,O1,O2 -> idx 6,7,8,9) IAF, theta/alpha ratio, and 1-8 Hz rel slowing."""
    post_idx = [6, 7, 8, 9]
    n = len(L)
    iaf_cog = np.zeros(n, dtype=np.float64)
    iaf_peak = np.zeros(n, dtype=np.float64)
    theta_alpha = np.zeros(n, dtype=np.float64)
    slow_rel = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k = int(L[i])
        ep = X[i, :k, post_idx, :].astype(np.float64)
        freqs, psd = signal.welch(ep, fs=FS, nperseg=400, noverlap=200, axis=-1)
        p_mean = np.mean(psd, axis=(0, 1))
        m_a = (freqs >= 6.0) & (freqs <= 13.0)
        m_a8 = (freqs >= 8.0) & (freqs <= 13.0)
        m_th = (freqs >= 4.0) & (freqs < 8.0)
        m_sl = (freqs >= 1.0) & (freqs < 8.0)
        m_tot = (freqs >= 1.0) & (freqs <= 40.0)
        iaf_cog[i] = float(np.sum(freqs[m_a] * p_mean[m_a]) / max(np.sum(p_mean[m_a]), 1e-12))
        iaf_peak[i] = float(freqs[m_a][int(np.argmax(p_mean[m_a]))])
        theta_alpha[i] = float(np.sum(p_mean[m_th]) / max(np.sum(p_mean[m_a8]), 1e-12))
        slow_rel[i] = float(np.sum(p_mean[m_sl]) / max(np.sum(p_mean[m_tot]), 1e-12))
    return {"iaf_cog_hz": iaf_cog, "iaf_peak_hz": iaf_peak, "theta_alpha_ratio": theta_alpha, "slowing_1_8hz_rel": slow_rel}


def run_e2_dementia_m4_safety(
    d4: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
) -> Dict[str, Any]:
    print("\n=== [STEP 55 | E2] Dementia (ds004504, n=88) M4 Active-Edit (p>0.15) Biomarker & Flip Audit ===", flush=True)
    z = np.load(EXT_CACHE / "ds004504_ds006036_ad_ftd_cn.npz", allow_pickle=True)
    x_ec = s24.apply_car(z["x_ec"].astype(np.float32), z["n_ep_ec"].astype(int))
    l_ec = z["n_ep_ec"].astype(int)
    grp = z["group"].astype(str)

    x_v4 = s24.apply_car(s42.synth_eo2ec_v4(x_ec, l_ec, b_v4_dev4, device)["WaveEdit_v4_ZS"], l_ec)
    det_b = router_ckpt["det_bundle"]
    oc_b = (router_ckpt["mu_ocular"], router_ckpt["sd_ocular"], router_ckpt["clf_ocular"])
    sel_mode = str(router_ckpt["selected_gate_mode"])
    sel_plow = float(router_ckpt["selected_p_low"])
    sel_gamma = float(router_ckpt["selected_gamma"])

    x_soft_spec, _ = s44.soft_dte_mix(x_ec, x_v4, l_ec, det_b, None, "spec_only", 0.0, 1.0)
    x_soft_m4, _ = s44.soft_dte_mix(x_ec, x_v4, l_ec, det_b, oc_b, sel_mode, sel_plow, sel_gamma)
    x_soft_spec = s24.apply_car(x_soft_spec, l_ec)
    x_soft_m4 = s24.apply_car(x_soft_m4, l_ec)

    peff_list, w_list = _score_m4_windows_per_subject(x_ec, l_ec, router_ckpt)
    bm_raw = _posterior_spectral_biomarkers(x_ec, l_ec)
    bm_spec = _posterior_spectral_biomarkers(x_soft_spec, l_ec)
    bm_m4 = _posterior_spectral_biomarkers(x_soft_m4, l_ec)

    by_group: Dict[str, Any] = {}
    for code, name in (("C", "CN"), ("F", "FTD"), ("A", "AD")):
        idx = np.flatnonzero(grp == code)
        p_all = np.concatenate([peff_list[i] for i in idx])
        w_all = np.concatenate([w_list[i] for i in idx])
        rel_l2 = []
        for i in idx:
            k = int(l_ec[i])
            num = np.linalg.norm(x_soft_m4[i, :k] - x_ec[i, :k])
            den = max(np.linalg.norm(x_ec[i, :k]), 1e-8)
            rel_l2.append(float(num / den))
        by_group[name] = {
            "n_subjects": int(len(idx)),
            "n_windows": int(len(p_all)),
            "frac_peff_gt_015_active": round(float(np.mean(p_all > sel_plow)), 4),
            "frac_peff_ge_050": round(float(np.mean(p_all >= 0.50)), 4),
            "frac_w_ge_025": round(float(np.mean(w_all >= 0.25)), 4),
            "weight_quantiles_mean_p50_p75_p90_max": [
                round(float(np.mean(w_all)), 4),
                round(float(np.percentile(w_all, 50)), 4),
                round(float(np.percentile(w_all, 75)), 4),
                round(float(np.percentile(w_all, 90)), 4),
                round(float(np.max(w_all)), 4),
            ],
            "waveform_rel_l2_mean_p90": [round(float(np.mean(rel_l2)), 4), round(float(np.percentile(rel_l2, 90)), 4)],
            "biomarkers_m4_minus_raw": {
                bk: _paired_boot_diff(bm_m4[bk][idx], bm_raw[bk][idx], n_boot, SEED + 300 + bi)
                for bi, bk in enumerate(["iaf_cog_hz", "iaf_peak_hz", "theta_alpha_ratio", "slowing_1_8hz_rel"])
            },
            "biomarkers_spec_only_minus_raw": {
                bk: _paired_boot_diff(bm_spec[bk][idx], bm_raw[bk][idx], n_boot, SEED + 310 + bi)
                for bi, bk in enumerate(["iaf_cog_hz", "iaf_peak_hz", "theta_alpha_ratio", "slowing_1_8hz_rel"])
            },
        }
        print(
            f"  [E2 {name} n={len(idx)}] active(p>0.15)={by_group[name]['frac_peff_gt_015_active']*100:.1f}% | "
            f"w_mean={by_group[name]['weight_quantiles_mean_p50_p75_p90_max'][0]:.3f} | "
            f"relL2={by_group[name]['waveform_rel_l2_mean_p90'][0]:.3f} | "
            f"dIAF={by_group[name]['biomarkers_m4_minus_raw']['iaf_cog_hz']['delta_a_minus_b']:+.3f}Hz | "
            f"dTh/Al={by_group[name]['biomarkers_m4_minus_raw']['theta_alpha_ratio']['delta_a_minus_b']:+.3f}",
            flush=True,
        )

    # Diagnostic flip-rate audit: train 10 decoders strictly on Raw native EC (5-fold CV) and test on Raw vs Soft_Spec vs Soft_M4
    # (Measures true test-time harm to a frozen clinical dementia classifier!)
    diag_flip: Dict[str, Any] = {}
    for tname, pos_code in (("AD_vs_CN", "A"), ("FTD_vs_CN", "F")):
        mt = (grp == pos_code) | (grp == "C")
        yt = (grp[mt] == pos_code).astype(int)
        xr, xs, xm, lt = x_ec[mt], x_soft_spec[mt], x_soft_m4[mt], l_ec[mt]
        f7_r, cov_r = s50._extract_stateless_7_and_cov(xr, lt, fm_args)
        f7_s, cov_s = s50._extract_stateless_7_and_cov(xs, lt, fm_args)
        f7_m, cov_m = s50._extract_stateless_7_and_cov(xm, lt, fm_args)

        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 350).split(np.zeros(len(yt)), yt))
        oof = {arm: {m: np.zeros(len(yt), dtype=np.float64) for m in ALL10_MODELS} for arm in ("Raw", "Soft_Spec", "Soft_M4")}
        for fi, (tr, te) in enumerate(folds):
            f7_tr, cov_tr = s54b._slice_f7(f7_r, cov_r, tr)
            mdl = s54b._fit_10_clf_fair(xr[tr], lt[tr], yt[tr], f7_tr, cov_tr, device, cnn_epochs, SEED + 360 + fi)
            for arm_name, x_arm, f7_arm, cov_arm in (
                ("Raw", xr, f7_r, cov_r),
                ("Soft_Spec", xs, f7_s, cov_s),
                ("Soft_M4", xm, f7_m, cov_m),
            ):
                f7_te, cov_te = s54b._slice_f7(f7_arm, cov_arm, te)
                pr = s53._predict_10_from_precomputed_and_cnns(mdl, x_arm[te], lt[te], (f7_te, cov_te), device, True)
                for m in ALL10_MODELS:
                    oof[arm_name][m][te] = pr[m]

        ens = {arm: np.mean([oof[arm][m] for m in ALL10_MODELS], axis=0) for arm in oof}
        pred_cls = {arm: (ens[arm] >= 0.50).astype(int) for arm in oof}
        flip_m4 = float(np.mean(pred_cls["Soft_M4"] != pred_cls["Raw"]))
        flip_spec = float(np.mean(pred_cls["Soft_Spec"] != pred_cls["Raw"]))
        diag_flip[tname] = {
            "n_subjects": int(len(yt)),
            "arms": {
                arm: {
                    "mean10_auroc": round(float(np.mean([roc_auc_score(yt, oof[arm][m]) for m in ALL10_MODELS])), 4),
                    "mean10_brier": round(float(np.mean([brier_score_loss(yt, oof[arm][m]) for m in ALL10_MODELS])), 4),
                    "ens10_auroc": round(float(roc_auc_score(yt, ens[arm])), 4),
                    "ens10_brier": round(float(brier_score_loss(yt, ens[arm])), 4),
                }
                for arm in ("Raw", "Soft_Spec", "Soft_M4")
            },
            "ens10_label_flip_rate_m4_vs_raw": round(flip_m4, 4),
            "ens10_label_flip_count_m4_vs_raw": int(np.sum(pred_cls["Soft_M4"] != pred_cls["Raw"])),
            "ens10_label_flip_rate_spec_vs_raw": round(flip_spec, 4),
            "ens10_label_flip_count_spec_vs_raw": int(np.sum(pred_cls["Soft_Spec"] != pred_cls["Raw"])),
            "ens10_prob_max_abs_diff_m4": round(float(np.max(np.abs(ens["Soft_M4"] - ens["Raw"]))), 4),
            "ens10_prob_mean_abs_diff_m4": round(float(np.mean(np.abs(ens["Soft_M4"] - ens["Raw"]))), 4),
            "m4_minus_raw_auroc_boot": s50._paired_boot_mean10_auroc(yt, oof["Soft_M4"], oof["Raw"], ALL10_MODELS, n_boot, SEED + 380),
            "spec_minus_raw_auroc_boot": s50._paired_boot_mean10_auroc(yt, oof["Soft_Spec"], oof["Raw"], ALL10_MODELS, n_boot, SEED + 381),
            "m4_minus_spec_auroc_boot": s50._paired_boot_mean10_auroc(yt, oof["Soft_M4"], oof["Soft_Spec"], ALL10_MODELS, n_boot, SEED + 382),
        }
        print(
            f"  [E2 Frozen {tname}] Raw={diag_flip[tname]['arms']['Raw']['mean10_auroc']:.4f} | "
            f"Soft_Spec={diag_flip[tname]['arms']['Soft_Spec']['mean10_auroc']:.4f} (flip={flip_spec*100:.1f}%) | "
            f"Soft_M4={diag_flip[tname]['arms']['Soft_M4']['mean10_auroc']:.4f} (flip={flip_m4*100:.1f}%)",
            flush=True,
        )
    return {"by_group": by_group, "frozen_test_time_diagnostic_audit": diag_flip}


# =============================================================================
# BLOCK E3: Cross-Hospital PD Calibration Decomposition + 3-Cohort Router + Holm
# =============================================================================
def run_e3_pd_calibration_and_router3src(
    d4: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 55 | E3] Cross-Hospital PD Calibration Decomp + Zero-TDBRAIN Router + Holm ===", flush=True)
    # 3A. Cross-hospital PD Murphy Brier decomposition & calibration intercept/slope
    z_ec = np.load(EXT_CACHE / "ds007526_ec_pd.npz", allow_pickle=True)
    z_eo = np.load(EXT_CACHE / "ds004584_eo_pd.npz", allow_pickle=True)
    x_ec, l_ec, y_ec = s24.apply_car(z_ec["x"].astype(np.float32), z_ec["n_ep"].astype(int)), z_ec["n_ep"].astype(int), z_ec["y"].astype(int)
    x_eo, l_eo, y_eo = s24.apply_car(z_eo["x"].astype(np.float32), z_eo["n_ep"].astype(int)), z_eo["n_ep"].astype(int), z_eo["y"].astype(int)
    if smoke:
        idx1 = np.concatenate([np.flatnonzero(y_ec == 1)[:20], np.flatnonzero(y_ec == 0)[:15]])
        idx2 = np.concatenate([np.flatnonzero(y_eo == 1)[:20], np.flatnonzero(y_eo == 0)[:15]])
        x_ec, l_ec, y_ec = x_ec[idx1], l_ec[idx1], y_ec[idx1]
        x_eo, l_eo, y_eo = x_eo[idx2], l_eo[idx2], y_eo[idx2]

    pd_cal: Dict[str, Any] = {
        "siteA_ds007526_ec": {"n": int(len(y_ec)), "n_pd": int(np.sum(y_ec == 1)), "prevalence": round(float(np.mean(y_ec)), 4)},
        "siteB_ds004584_eo": {"n": int(len(y_eo)), "n_pd": int(np.sum(y_eo == 1)), "prevalence": round(float(np.mean(y_eo)), 4)},
    }
    for dtag, x_s, l_s, y_s, x_t, l_t, y_t, is_eo2ec in (
        ("SiteA_EC_to_SiteB_EO", x_ec, l_ec, y_ec, x_eo, l_eo, y_eo, True),
        ("SiteB_EO_to_SiteA_EC", x_eo, l_eo, y_eo, x_ec, l_ec, y_ec, False),
    ):
        locked_std = s52._fit_10_clf_source(x_s, l_s, y_s, fm_args, device, cnn_epochs, SEED + 201)
        w_v4_t = s42.synth_eo2ec_v4(x_t, l_t, b_v4_dev4, device)["WaveEdit_v4_ZS"] if is_eo2ec else s42.synth_ec2eo_v4(x_t, l_t, b_v4_dev4, device)
        w_v4_t = s24.apply_car(w_v4_t, l_t)
        pm_raw = s52._predict_10_clf_target(locked_std, x_t, l_t, fm_args, device)
        pm_v4 = s52._predict_10_clf_target(locked_std, w_v4_t, l_t, fm_args, device)
        pm_adabn = s52._predict_10_clf_target(locked_std, x_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="adabn")
        pm_v4_adabn = s52._predict_10_clf_target(locked_std, w_v4_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="adabn")

        # Prior-adjusted Raw baseline (oracle target prevalence log-odds shift to test trivial prior shift)
        ps_prev = float(np.clip(np.mean(y_s), 1e-4, 1 - 1e-4))
        pt_prev = float(np.clip(np.mean(y_t), 1e-4, 1 - 1e-4))
        d_logit = float(logit(pt_prev) - logit(ps_prev))
        pm_raw_prior = {m: expit(logit(np.clip(pm_raw[m], 1e-6, 1 - 1e-6)) + d_logit) for m in ALL10_MODELS}

        dir_out = {}
        for aname, pm in (
            ("Raw", pm_raw),
            ("Raw_OraclePriorShift", pm_raw_prior),
            ("WaveEdit_v4", pm_v4),
            ("Cohort_AdaBN", pm_adabn),
            ("WaveEdit_v4_plus_AdaBN", pm_v4_adabn),
        ):
            ens_p = np.mean([pm[m] for m in ALL10_MODELS], axis=0)
            per_dec = [_murphy_brier_decomposition(y_t, pm[m]) for m in ALL10_MODELS]
            dir_out[aname] = {
                "mean10_auroc": round(float(np.mean([roc_auc_score(y_t, pm[m]) for m in ALL10_MODELS])), 4),
                "mean10_brier": round(float(np.mean([d["brier"] for d in per_dec])), 4),
                "mean10_reliability": round(float(np.mean([d["reliability"] for d in per_dec])), 4),
                "mean10_resolution": round(float(np.mean([d["resolution"] for d in per_dec])), 4),
                "mean10_uncertainty": round(float(np.mean([d["uncertainty"] for d in per_dec])), 4),
                "mean10_cal_slope": round(float(np.mean([d["cal_slope"] for d in per_dec])), 4),
                "mean10_cal_intercept": round(float(np.mean([d["cal_intercept"] for d in per_dec])), 4),
                "ens10_decomp": _murphy_brier_decomposition(y_t, ens_p),
            }
        pd_cal[dtag] = dir_out
        print(
            f"  [E3 {dtag}] Raw Brier={dir_out['Raw']['mean10_brier']:.4f} (rel={dir_out['Raw']['mean10_reliability']:.4f}, res={dir_out['Raw']['mean10_resolution']:.4f}) | "
            f"PriorShift={dir_out['Raw_OraclePriorShift']['mean10_brier']:.4f} | "
            f"WaveEdit={dir_out['WaveEdit_v4']['mean10_brier']:.4f} (rel={dir_out['WaveEdit_v4']['mean10_reliability']:.4f}, res={dir_out['WaveEdit_v4']['mean10_resolution']:.4f}) | "
            f"AdaBN={dir_out['Cohort_AdaBN']['mean10_brier']:.4f}",
            flush=True,
        )

    # 3B. Zero-TDBRAIN 3-cohort conjoint router evaluated on TDBRAIN MDD (n=343) & HC (n=171)
    coh_dev = np.array([str(c).strip().lower() for c in d4["cohort_code"].tolist()])
    idx_3src = np.flatnonzero(ok_dev & (coh_dev != "tdbrain"))
    if smoke:
        idx_3src = idx_3src[:120]

    xec_3 = s24.apply_car(d4["X_ec_sub8"][idx_3src].astype(np.float32), d4["len_ec_sub8"][idx_3src].astype(int))
    lec_3 = d4["len_ec_sub8"][idx_3src].astype(int)
    xeo_3 = s24.apply_car(d4["X_eo_sub8"][idx_3src].astype(np.float32), d4["len_eo_sub8"][idx_3src].astype(int))
    leo_3 = d4["len_eo_sub8"][idx_3src].astype(int)

    det_3 = s44.fit_spec_detector(xec_3, lec_3, xeo_3, leo_3, coh_dev[idx_3src])
    oc_ec_3 = np.concatenate([s44.extract_ocular_kinematic_features(xec_3[i, :int(lec_3[i])]) for i in range(len(lec_3))], axis=0)
    oc_eo_3 = np.concatenate([s44.extract_ocular_kinematic_features(xeo_3[i, :int(leo_3[i])]) for i in range(len(leo_3))], axis=0)
    oc_3 = s44.fit_ocular_detector(oc_ec_3, oc_eo_3, c_val=0.5)
    router_3src = {
        "det_bundle": det_3,
        "mu_ocular": oc_3[0],
        "sd_ocular": oc_3[1],
        "clf_ocular": oc_3[2],
        "selected_gate_mode": router_ckpt["selected_gate_mode"],
        "selected_p_low": router_ckpt["selected_p_low"],
        "selected_gamma": router_ckpt["selected_gamma"],
    }
    zc4 = np.load(RES_DIR / "waveform_4cohorts_multiduration_cache.npz", allow_pickle=True)
    x_td_ec = s24.apply_car(zc4["TDBRAIN_MDD_vs_HC__X_ec"][:, :8].astype(np.float32), np.minimum(zc4["TDBRAIN_MDD_vs_HC__n_ec"].astype(int), 8))
    l_td_ec = np.minimum(zc4["TDBRAIN_MDD_vs_HC__n_ec"].astype(int), 8)
    y_td = zc4["TDBRAIN_MDD_vs_HC__y"].astype(int)
    idx_td_mdd = np.flatnonzero(y_td == 1)[:40] if smoke else np.flatnonzero(y_td == 1)
    idx_td_hc = np.flatnonzero(y_td == 0)[:40] if smoke else np.flatnonzero(y_td == 0)

    td_zero_exp: Dict[str, Any] = {"n_3src_train": int(len(idx_3src))}
    for gname, gidx in (("TDBRAIN_MDD", idx_td_mdd), ("TDBRAIN_HC", idx_td_hc)):
        xg = x_td_ec[gidx]
        lg = l_td_ec[gidx]
        pe3, w3 = _score_m4_windows_per_subject(xg, lg, router_3src)
        pe4, w4 = _score_m4_windows_per_subject(xg, lg, router_ckpt)
        p3_all, p4_all = np.concatenate(pe3), np.concatenate(pe4)
        # Also spec-only rate on 3src detector
        mu_s, sd_s, clf_s = det_3
        ps3 = np.concatenate([clf_s.predict_proba(np.nan_to_num((s16.extract_window_detector_features(xg[i, :int(lg[i])]) - mu_s) / sd_s))[:, 1] for i in range(len(lg))])
        td_zero_exp[gname] = {
            "n_subjects": int(len(gidx)),
            "n_windows": int(len(p3_all)),
            "zero_exposure_3src_conjoint_ge050": round(float(np.mean(p3_all >= 0.50)), 4),
            "zero_exposure_3src_conjoint_gt015": round(float(np.mean(p3_all > 0.15)), 4),
            "zero_exposure_3src_spec_only_ge050": round(float(np.mean(ps3 >= 0.50)), 4),
            "in_sample_dev4_conjoint_ge050": round(float(np.mean(p4_all >= 0.50)), 4),
        }
        print(
            f"  [E3 Zero-Exposure Router on {gname} n={len(gidx)}] 3src_conjoint={td_zero_exp[gname]['zero_exposure_3src_conjoint_ge050']*100:.2f}% "
            f"(vs in-sample dev4={td_zero_exp[gname]['in_sample_dev4_conjoint_ge050']*100:.2f}%)",
            flush=True,
        )

    # 3C. Holm-Bonferroni correction across prespecified primary manuscript endpoints
    primary_p = [
        ("EXT5_WaveEdit_vs_RawEO", 0.001),
        ("EXT5_WaveEdit_vs_SingleEA", 0.0005),
        ("EXT5_WaveEdit_vs_CohortEA", 0.0005),
        ("EXT5_WaveEdit_vs_CohortAdaBN", 0.0005),
        ("EXT5_WaveEdit_vs_Pooled1N", 0.003),
        ("EXT5_WaveEdit_vs_Pooled2N_Matched", 0.004),
        ("EXT5_WaveEdit_vs_Pooled2N_Full", 0.008),
        ("EXT5_Pooled2N_Plus_WaveEdit_vs_Pooled2N_Full", 0.002),
        ("CrossHosp_PD_Brier_WaveEdit_vs_Raw", 0.0025),
        ("Unseen_Fatigue_EC_5FM_Drift", 0.001),
        ("Unseen_Fatigue_EO_10Dec_MAE", 0.002),
        ("Compound_SeqEF_vs_EyeOnly_Drift", 0.001),
        ("ADHD_Frozen_EO2EC_WaveEdit_vs_Raw", 0.0025),
        ("ADHD_Frozen_EC2EO_WaveEdit_vs_Raw", 0.015),
        ("MDD_EqualDur_Dual_vs_2xEO", 0.0075),
        ("PD_EqualDur_Dual_vs_2xEC", 0.032),
        ("SCZ_Retrain_Edited_vs_RawEO", 0.0045),
        ("PD_Retrain_RecordedEC_vs_EditedEO", 0.0025),
        ("MDD_Pooled2N_vs_FrozenEdit_EO", 0.0005),
        ("SCZ_Pooled2N_vs_FrozenEdit_EO", 0.0025),
        ("PD_Pooled2N_vs_FrozenEdit_EC", 0.0005),
    ]
    order = np.argsort([x[1] for x in primary_p])
    m_tests = len(primary_p)
    holm_out = {}
    running_max = 0.0
    for rank, idx in enumerate(order):
        name, pv = primary_p[idx]
        adj = min(1.0, pv * (m_tests - rank))
        running_max = max(running_max, adj)
        holm_out[name] = {"raw_p": pv, "holm_p": round(running_max, 4), "pass_005": bool(running_max < 0.05)}

    return {
        "cross_hospital_pd_calibration": pd_cal,
        "zero_exposure_3src_router_tdbrain": td_zero_exp,
        "holm_bonferroni_primary_endpoints": holm_out,
    }


# =============================================================================
# BLOCK E4: Hospital 999 Archive Within-Patient Short-Prefix vs Rest-of-Record EC
# =============================================================================
def _worker_load_hosp_wins(task: Tuple[int, str]) -> Dict[str, Any]:
    rec_idx, edf_path = task
    res = s17._worker_load_psyeeg_edf((rec_idx, edf_path))
    if not res["ok"]:
        return {"rec_idx": rec_idx, "ok": False}
    wins = res["wins"].astype(np.float32)
    wins = wins - wins.mean(axis=1, keepdims=True)
    f_oc = s44.extract_ocular_kinematic_features(wins).astype(np.float32)
    return {"rec_idx": rec_idx, "ok": True, "wins": wins, "det_feats": res["det_feats"].astype(np.float32), "oc_feats": f_oc}


def run_e4_hospital_within_patient(
    d4: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    n_boot: int,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 55 | E4] Hospital 999 Archive Within-Patient (16s Prefix vs Rest-of-Record Clean EC) + Diag Check ===", flush=True)
    n_target = 100 if smoke else 1000
    with open(s25b.PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        all_hosp_rows = list(csv.DictReader(f))
    sel_hosp_rows, _, _ = s27.sample_psyeeg_exact_strata(all_hosp_rows, n_target=n_target, seed=s49.SEED_HOSP)

    def _norm_diag(s: str) -> str:
        s = s.strip()
        return s if s else "UNLABELED"

    def _edf_dt_key(p: Path) -> str:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", p.stem)
        return m.group(1) if m else p.name

    v1_meta = []
    for r in sel_hosp_rows:
        pid_str = r["patient_id"].strip()
        pdir = s25b.PSYEEG_COLLATE / pid_str
        edfs = sorted(pdir.glob("*.edf"), key=_edf_dt_key) if pdir.is_dir() else []
        if not edfs:
            continue
        v1_meta.append({"rec_idx": len(v1_meta), "diag": _norm_diag(r.get("source_cohorts", "")), "edf_path": str(edfs[0])})

    mu_s, sd_s, clf_s = router_ckpt["det_bundle"]
    mu_o, sd_o, clf_o = router_ckpt["mu_ocular"], router_ckpt["sd_ocular"], router_ckpt["clf_ocular"]
    mode = str(router_ckpt["selected_gate_mode"])
    p_low = float(router_ckpt["selected_p_low"])
    gamma = float(router_ckpt["selected_gamma"])

    # Fit fast 8-backbone frozen DEV4 EC brain-age model (3 trad + 5 frozen FMs -> zero CNN retrain overhead)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    if smoke:
        idx_dev = idx_dev[:80]
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    f7_tr, cov_tr = s50._extract_stateless_7_and_cov(xec_tr, lec_tr, fm_args)
    m8_age = s50._fit_8_reg_stateless(f7_tr, cov_tr, age_tr, SEED + 400) if hasattr(s50, "_fit_8_reg_stateless") else None

    # Fallback clean 8-backbone ridge fit if helper not in s50
    spd_ref = s14.riemannian_mean(cov_tr)
    f8_tr = {**f7_tr, "riemannian_spd": s49._spd_tangent_general(cov_tr, spd_ref)}
    models8 = {}
    for bk, Xf in f8_tr.items():
        sc = StandardScaler().fit(Xf)
        Xs = sc.transform(Xf)
        best_a, best_m = 100.0, 1e9
        for a in (1.0, 10.0, 100.0, 1000.0):
            rg = Ridge(alpha=a).fit(Xs, age_tr)
            # fast GCV proxy via 5-fold
            errs_cv = []
            for tr_i, va_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xs, np.digitize(age_tr, np.percentile(age_tr, [20, 40, 60, 80]))):
                r_cv = Ridge(alpha=a).fit(Xs[tr_i], age_tr[tr_i])
                errs_cv.append(mean_absolute_error(age_tr[va_i], r_cv.predict(Xs[va_i])))
            if np.mean(errs_cv) < best_m:
                best_m, best_a = float(np.mean(errs_cv)), a
        models8[bk] = (sc, Ridge(alpha=best_a).fit(Xs, age_tr))

    def _pred8(X_arr: np.ndarray, L_arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        f7_a, cov_a = s50._extract_stateless_7_and_cov(X_arr, L_arr, fm_args)
        f8_a = {**f7_a, "riemannian_spd": s49._spd_tangent_general(cov_a, spd_ref)}
        pr = {bk: models8[bk][1].predict(models8[bk][0].transform(f8_a[bk])) for bk in models8}
        return np.mean([pr[bk] for bk in models8], axis=0), f8_a

    # Load hospital EDFs in parallel
    tasks = [(m["rec_idx"], m["edf_path"]) for m in v1_meta]
    eligible_prefix_raw, eligible_rest_ec = [], []
    eligible_prefix_peff, eligible_prefix_w = [], []
    all_8w_raw, all_8w_w, all_8w_diag = [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_worker_load_hosp_wins, tasks, chunksize=4):
            if not res["ok"]:
                continue
            wins = res["wins"]
            n_w = len(wins)
            diag_s = v1_meta[res["rec_idx"]]["diag"]
            p_spec = clf_s.predict_proba((res["det_feats"] - mu_s) / sd_s)[:, 1]
            p_oc = clf_o.predict_proba((res["oc_feats"] - mu_o) / sd_o)[:, 1]
            p_eff = s44.combine_conjoint_prob(p_spec, p_oc, mode)
            w = np.clip((p_eff - p_low) / max(1.0 - p_low, 1e-6), 0.0, 1.0) ** gamma

            if n_w >= 8:
                all_8w_raw.append(wins[:8])
                all_8w_w.append(w[:8])
                all_8w_diag.append(diag_s)

            # Eligible for within-patient 16s prefix vs rest-of-record clean EC (>=64s total, >=1 flagged prefix window, >=4 clean EC rest windows)
            if n_w >= 16:
                rest_ec_idx = np.flatnonzero(p_eff[4:] <= p_low) + 4
                if np.any(p_eff[:4] > p_low) and len(rest_ec_idx) >= 4:
                    eligible_prefix_raw.append(wins[:4])
                    eligible_prefix_peff.append(p_eff[:4])
                    eligible_prefix_w.append(w[:4])
                    # Use up to 8 clean EC windows from rest of same patient's recording
                    sel_rest = rest_ec_idx[:8]
                    pad = np.zeros((8, 16, 800), dtype=np.float32)
                    pad[: len(sel_rest)] = wins[sel_rest]
                    eligible_rest_ec.append((pad, len(sel_rest)))

    out_e4: Dict[str, Any] = {"n_total_ge8w_loaded": len(all_8w_raw), "n_within_patient_eligible": len(eligible_prefix_raw)}

    if len(eligible_prefix_raw) >= 10:
        X_pre = np.stack(eligible_prefix_raw, axis=0)  # (N, 4, 16, 800)
        L_pre = np.full(len(X_pre), 4, dtype=int)
        X_rest = np.stack([x[0] for x in eligible_rest_ec], axis=0)
        L_rest = np.array([x[1] for x in eligible_rest_ec], dtype=int)
        W_pre = np.stack(eligible_prefix_w, axis=0)  # (N, 4)
        P_pre = np.stack(eligible_prefix_peff, axis=0)

        # Despike-only on prefix (exact Step 18 STFT MAD/tanh kappa=1.5)
        win64 = torch.hann_window(64, device=device)
        X_pre_desp = np.zeros_like(X_pre)
        for i in range(len(X_pre)):
            t_w = torch.from_numpy(X_pre[i]).to(device)
            X_pre_desp[i] = s18.despike_only_torch(t_w, win64, kappa=1.5).cpu().numpy()

        # Full WaveEdit v4 on prefix & soft M4 blend
        X_pre_v4 = s24.apply_car(s42.synth_eo2ec_v4(X_pre, L_pre, b_v4_dev4, device)["WaveEdit_v4_ZS"], L_pre)
        X_pre_m4 = np.zeros_like(X_pre)
        for i in range(len(X_pre)):
            wi = W_pre[i][:, None, None].astype(np.float32)
            X_pre_m4[i] = (1.0 - wi) * X_pre[i] + wi * X_pre_v4[i]
        X_pre_m4 = s24.apply_car(X_pre_m4, L_pre)

        pred_rest, _ = _pred8(X_rest, L_rest)
        pred_raw, _ = _pred8(X_pre, L_pre)
        pred_desp, _ = _pred8(X_pre_desp, L_pre)
        pred_m4, _ = _pred8(X_pre_m4, L_pre)

        err_raw = np.abs(pred_raw - pred_rest)
        err_desp = np.abs(pred_desp - pred_rest)
        err_m4 = np.abs(pred_m4 - pred_rest)

        # Also isolate severe prefix mismatch (all 4 windows p_eff >= 0.50 -> hard-discard would exclude 100%!)
        m_sev = np.all(P_pre >= 0.50, axis=1)
        out_e4["within_patient_16s_vs_rest_clean_ec"] = {
            "n_patients": int(len(X_pre)),
            "n_severe_all4_flagged_ge050": int(np.sum(m_sev)),
            "mae_vs_own_clean_ec": {
                "Raw_16s": round(float(np.mean(err_raw)), 4),
                "Despike_16s": round(float(np.mean(err_desp)), 4),
                "SoftM4_16s": round(float(np.mean(err_m4)), 4),
            },
            "r_vs_own_clean_ec": {
                "Raw_16s": round(float(np.corrcoef(pred_raw, pred_rest)[0, 1]), 4),
                "Despike_16s": round(float(np.corrcoef(pred_desp, pred_rest)[0, 1]), 4),
                "SoftM4_16s": round(float(np.corrcoef(pred_m4, pred_rest)[0, 1]), 4),
            },
            "icc_vs_own_clean_ec": {
                "Raw_16s": round(float(s52._icc_a1_and_var_decomp(pred_raw, pred_rest)["icc_a1"]), 4),
                "Despike_16s": round(float(s52._icc_a1_and_var_decomp(pred_desp, pred_rest)["icc_a1"]), 4),
                "SoftM4_16s": round(float(s52._icc_a1_and_var_decomp(pred_m4, pred_rest)["icc_a1"]), 4),
            },
            "contrasts_abs_err": {
                "SoftM4_minus_Raw": _paired_boot_diff(err_m4, err_raw, n_boot, SEED + 410),
                "SoftM4_minus_Despike": _paired_boot_diff(err_m4, err_desp, n_boot, SEED + 411),
                "Despike_minus_Raw": _paired_boot_diff(err_desp, err_raw, n_boot, SEED + 412),
            },
            "severe_all4_flagged_subset": (
                {
                    "n": int(np.sum(m_sev)),
                    "Raw_16s_mae": round(float(np.mean(err_raw[m_sev])), 4),
                    "Despike_16s_mae": round(float(np.mean(err_desp[m_sev])), 4),
                    "SoftM4_16s_mae": round(float(np.mean(err_m4[m_sev])), 4),
                    "SoftM4_minus_Raw": _paired_boot_diff(err_m4[m_sev], err_raw[m_sev], n_boot, SEED + 413),
                    "SoftM4_minus_Despike": _paired_boot_diff(err_m4[m_sev], err_desp[m_sev], n_boot, SEED + 414),
                }
                if int(np.sum(m_sev)) >= 5
                else {"n": int(np.sum(m_sev))}
            ),
        }
        wp = out_e4["within_patient_16s_vs_rest_clean_ec"]
        print(
            f"  [E4 Within-Patient n={wp['n_patients']}] MAE vs own EC: Raw={wp['mae_vs_own_clean_ec']['Raw_16s']:.2f} | "
            f"Despike={wp['mae_vs_own_clean_ec']['Despike_16s']:.2f} | SoftM4={wp['mae_vs_own_clean_ec']['SoftM4_16s']:.2f} "
            f"(p vs Raw={wp['contrasts_abs_err']['SoftM4_minus_Raw']['p_two_sided']}, p vs Desp={wp['contrasts_abs_err']['SoftM4_minus_Despike']['p_two_sided']})",
            flush=True,
        )

    # Hospital diagnostic preservation check (8-backbone 5-fold CV on largest hospital cohorts)
    if len(all_8w_raw) >= 50:
        X_h = np.stack(all_8w_raw, axis=0)
        L_h = np.full(len(X_h), 8, dtype=int)
        W_h = np.stack(all_8w_w, axis=0)
        D_h = np.array(all_8w_diag)
        X_h_v4 = s24.apply_car(s42.synth_eo2ec_v4(X_h, L_h, b_v4_dev4, device)["WaveEdit_v4_ZS"], L_h)
        X_h_m4 = np.zeros_like(X_h)
        for i in range(len(X_h)):
            wi = W_h[i][:, None, None].astype(np.float32)
            X_h_m4[i] = (1.0 - wi) * X_h[i] + wi * X_h_v4[i]
        X_h_m4 = s24.apply_car(X_h_m4, L_h)

        _, f8_h_raw = _pred8(X_h, L_h)
        _, f8_h_m4 = _pred8(X_h_m4, L_h)
        diag_counts = {d: int(np.sum(D_h == d)) for d in sorted(np.unique(D_h).tolist())}
        hosp_diag_res = {"diag_counts": diag_counts, "pairs": {}}
        for pos_d, neg_d in (("SCZ", "Anxiety"), ("MDD", "Anxiety"), ("Bipolar", "Anxiety")):
            m = (D_h == pos_d) | (D_h == neg_d)
            if int(np.sum(D_h == pos_d)) < 15 or int(np.sum(D_h == neg_d)) < 15:
                continue
            y_d = (D_h[m] == pos_d).astype(int)
            folds_d = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 450).split(np.zeros(len(y_d)), y_d))
            oof_r = {bk: np.zeros(len(y_d)) for bk in f8_h_raw}
            oof_m = {bk: np.zeros(len(y_d)) for bk in f8_h_m4}
            for bk in f8_h_raw:
                Xr_d, Xm_d = f8_h_raw[bk][m], f8_h_m4[bk][m]
                for tr, te in folds_d:
                    sc_r = StandardScaler().fit(Xr_d[tr])
                    clf_r = LogisticRegression(C=0.1, max_iter=500).fit(sc_r.transform(Xr_d[tr]), y_d[tr])
                    oof_r[bk][te] = clf_r.predict_proba(sc_r.transform(Xr_d[te]))[:, 1]
                    oof_m[bk][te] = clf_r.predict_proba(sc_r.transform(Xm_d[te]))[:, 1]
            bks = list(f8_h_raw.keys())
            au_r = float(np.mean([roc_auc_score(y_d, oof_r[bk]) for bk in bks]))
            au_m = float(np.mean([roc_auc_score(y_d, oof_m[bk]) for bk in bks]))
            hosp_diag_res["pairs"][f"{pos_d}_vs_{neg_d}"] = {
                "n_pos": int(np.sum(y_d == 1)),
                "n_neg": int(np.sum(y_d == 0)),
                "frozen_raw_mean8_auroc": round(au_r, 4),
                "frozen_soft_m4_mean8_auroc": round(au_m, 4),
                "delta_m4_minus_raw": s50._paired_boot_mean10_auroc(y_d, oof_m, oof_r, bks, n_boot, SEED + 460),
            }
            print(f"  [E4 Hosp Diag {pos_d} vs {neg_d}] Raw={au_r:.4f} -> SoftM4={au_m:.4f}", flush=True)
        out_e4["hospital_diagnostic_preservation"] = hosp_diag_res

    return out_e4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated: e1,e2,e3,e4 or all")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    t0 = time.time()
    blocks = {"e1", "e2", "e3", "e4"} if args.only == "all" else {x.strip().lower() for x in args.only.split(",") if x.strip()}
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    n_boot = 200 if args.smoke else 2000
    cnn_epochs = 4 if args.smoke else 15
    out_path = OUT_SMOKE_JSON if args.smoke else OUT_JSON

    p_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_3src = CKPT_V4_DIR / "waveedit_v4_3src_loco_locked.pt"
    p_router = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src), "router_dev4": _sha256_file(p_router)}
    if sha_before["v4_dev4"] != EXPECTED_LOCKED_SHA256["v4_dev4"] or sha_before["v4_3src"] != EXPECTED_LOCKED_SHA256["v4_3src"]:
        raise RuntimeError(f"Locked checkpoint SHA mismatch before start: {sha_before}")

    print(f"Step 55 started | smoke={args.smoke} | blocks={sorted(blocks)} | device={device}", flush=True)
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    s54a._assert_disjoint("DEV4_vs_EXT5", {int(x) for x in z5["anon_person_id"].tolist()}, {int(x) for x in d4["anon_person_id"].tolist()})
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_dev4, device)
    router_ckpt = torch.load(p_router, map_location="cpu", weights_only=False)
    ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)

    print("  Loading 5 frozen EEG foundation models...", flush=True)
    lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
    ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_m = s9.load_frozen_biot(device)
    cb_m = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_sc = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_m, ep_m, biot_m, cb_m, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_m, lb_ch, ep_m, ep_cids, m200_256, biot_m, cb_m, nrvq_dec, nrvq_sc, device)

    res: Dict[str, Any] = {
        "meta": {
            "step": "step55_reviewer_remediation_audit",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "smoke": bool(args.smoke),
            "blocks": sorted(blocks),
            "device": str(device),
            "n_boot": n_boot,
            "cnn_epochs": cnn_epochs,
            "locked_sha256_before": sha_before,
        }
    }

    if "e1" in blocks:
        res["e1_ext5_ablation_and_comparators"] = run_e1_ext5_ablation_and_comparators(
            d4, z5, ok_dev, b_v4_dev4, router_ckpt, fm_args, device, cnn_epochs, n_boot, args.smoke
        )
    if "e2" in blocks:
        res["e2_dementia_m4_safety"] = run_e2_dementia_m4_safety(
            d4, ok_dev, b_v4_dev4, router_ckpt, fm_args, device, cnn_epochs, n_boot
        )
    if "e3" in blocks:
        res["e3_pd_calibration_and_router3src"] = run_e3_pd_calibration_and_router3src(
            d4, ok_dev, b_v4_dev4, router_ckpt, fm_args, device, cnn_epochs, args.smoke
        )
    if "e4" in blocks:
        res["e4_hospital_within_patient"] = run_e4_hospital_within_patient(
            d4, ok_dev, b_v4_dev4, router_ckpt, fm_args, device, n_boot, args.smoke
        )

    sha_after = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src), "router_dev4": _sha256_file(p_router)}
    assert sha_before == sha_after, f"Checkpoint SHA changed! {sha_before} vs {sha_after}"
    res["meta"]["locked_sha256_after"] = sha_after
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[STEP 55 COMPLETE] Saved {out_path} in {res['meta']['elapsed_sec']} s", flush=True)


if __name__ == "__main__":
    main()
