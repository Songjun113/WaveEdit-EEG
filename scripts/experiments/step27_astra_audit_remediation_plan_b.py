#!/usr/bin/env python3
"""
Step 27 (Plan B Comprehensive Astra Audit Remediation — Remediated after Astra Pre-Run Review):

Closes EVERY Critical and Major code/methodology finding from the 5-slice `gpt-6.2-astra` audit AND all pre-run
review checks, with ZERO retraining of the two primary locked checkpoints (`DEV4: 73e4484616dbbf12`, `3SRC: 1a47fe7bb709e38f`):

  Block 0 — Hard Integrity, Expected SHA-256 Enforcement, Fresh-Reload Bidirectional Round-Trip, Band Energy & Scale-Equivariance:
    - Enforces exact expected SHA-256 prefixes on BOTH frozen checkpoints (`weights_only=True`), aligns `ok_mask` with `bundle["pid_src"]`,
      and asserts element-wise `(cohort_code, anon_person_id)` equality across DEV4/EXT5 plus zero person overlap across DEV4/EXT5/OSF.
    - Measures stage-by-stage input, output, and residual energy in `<15.625 Hz` vs `>=15.625 Hz` directly along the exact frozen
      `WaveEdit_ZS` forward path (asserting `max_abs_diff == 0.0` vs production `synth_eo2ec_v3["WaveEdit_ZS"]`).
    - Measures empirical positive scale-equivariance error (`c in {0.1, 0.5, 2.0, 10.0}`) and fresh-disk-reload bidirectional round-trip.
  Block 1 — Strictly Reference-Isolated & Window-End Causal LEMON 16-min Continuous Alternating Streams (`N=40`, C1 + M1/M2 fix):
    - Splits RAW 2500 Hz EEG FIRST at chronological midpoint `split_raw = T_raw // 2` before ANY resampling/filtering (`max(t_query) < min(t_gallery)`).
    - Offline reference-isolated path resamples/filters query half and future gallery half independently (plus `Hard/Soft_SharedEdit` control).
    - Window-end causal online path uses causal 80 Hz anti-alias `sosfilt` + causal floor indexing + causal `[0.5,45]` Hz `sosfilt` + CAR,
      keeps ALL transition windows `win_state == -1`, uses exact `1.4826 * MAD` causal despike (`[max(0,w-7)..w]`) and running causal spectrum.
    - Direct end-to-end runtime unit tests asserted to `0.0`:
        (i) Gallery-mutation invariance test from RAW 2500 Hz input (corrupting future half changes gallery >100 uV, query/det/edit by `0.0`);
        (ii) Future-perturbation causality test from RAW 2500 Hz input (corrupting raw samples after window `t0` changes causal det/edit `0..t0` by `0.0`).
    - Exact `.vmrk` marker-to-window-end switching latency on contiguous adjacent raw blocks (`>=20 s` each, gap `<=15 s`), separating
      already-target pre-switch windows, pre-switch-correct detections, and exact right-censored follow-up (`min(32s, t_end_blk - t_mk)`).
  Block 2 — Clinical Strict Inner-Fold Standardization Re-Run (8 Feature Backbones × All 11 Main Tasks + Isolated `osf v0 N=43`):
    - Fits scaler `(mu, sd)` strictly inside EACH inner CV fold; passes duplicated person group IDs into `Mixed_Retrain` even when `groups is None`.
    - Exact production labels (`NORM_SLEEP/SLEEP_DEP`, `HC`, `PARKINSON`), 4-tuple `(pid, vis, cond, eye)` verified pairing, shared outer folds
      between Forward & Reverse ADHD and MDD, and `osf v0 N=43` synthesized strictly from `v0` baseline rows only (zero future visits).
  Block 3 — Fairness, Mechanism & Neurophys/Manifold Controls on `EXT5` & `osf_f6pw3`:
    - 3A: Strictly equal 8-second (`2`-window) frozen FM control on `(leo >= 2) & (lec >= 2)` subjects (truncated to 2 windows BEFORE editing).
    - 3B: Zero-noise deterministic `Standalone_CFM` (full-band and `>=15.625 Hz` 0.50-damped) using frozen `m_scfm_fwd`.
    - 3C: Paired AIRM SPD distance + geometric Riemannian RPA (`s14.apply_rpa_recentering`), identifiable alpha-peak subset & within-center
          `IAF_r` / `Z7` ID, joint subject-clustered bootstrap CIs on EXT5 Native EC/EO (numerator, denominator & ratio), and exact
          production-function latency (single CAR on pre-CAR 8-window input, asserting `0.0` parity + exact GPU model).
  Block 4 — Hospital `PsyEEG (N=1,000)` Exact Stratified Design-Weighted Prevalence, Matched-Coefficient Gating Ablations & `SCZ vs ANX` CIs:
    - Exact largest-remainder stratum quota sampling (no tail truncation!), asserts unique non-empty `patient_id` before sampling & CV,
      and logs missing-file vs load-failure counts separately.
    - Design-weighted Rogan-Gladen prevalence with stratified bootstrap (census strata like HC fixed at zero variance) + 2-stage LOCO uncertainty.
    - Adds `FixedMean_Gate` & `Shuffled_pEO_Gate` (reporting residual RMS per arm) with paired bootstrap CIs on `MAE`, `>2 yr`, `>5 yr`, and `P95`,
      plus strict inner-fold `SCZ vs ANX` with 2,000-draw paired CIs and `2`-window vs `12`-window FM sensitivity check.
  Block 5 — Constructively Nested Proportional Cross-Subject Scaling Curve (`N_unique = 100 / 300 / 800 / FULL × 3 Seeds`):
    - Incremental largest-remainder proportional allocation from previous scale (`S_100 ⊂ S_300 ⊂ S_800 ⊂ S_FULL` by construction!),
      exact 3 seeds at ALL 4 scales (`N_full` pairs locked checkpoint `seed 0` with 2 fresh full-DEV4 seeds `seed 1, 2`), evaluated on
      BOTH `EXT5` (overall + per-center) and untouched `osf_f6pw3 (N=43)`.
"""
from __future__ import annotations

import argparse
import collections
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import orthoeeg_cohort_loader as ocl
import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step13_expanded_clinical_state_tasks as s13
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step17_psyeeg_9284_hospital_deployment as s17
import step19_continuous_blocks_ablations_and_fairness as s19
import step20b_patch_step14_and_step19 as s20b
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24d2_waveedit_v3_pareto_audit as d2
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step25a_xyz_stage2_clinical_and_osf_confirmatory as s25a
import step25b_xyz_stage2_psyeeg_and_scaling_curve as s25b
import step26_waveedit_v3_final_closure_audit as s26

SEED = 20261204
FS = 200.0
EXPECTED_DEV4_SHA16 = "73e4484616dbbf12"
EXPECTED_3SRC_SHA16 = "1a47fe7bb709e38f"
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
LEMON_RAW_DIR = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/lemon/EEG_Raw_BIDS_ID")


# =============================================================================
# 0. Strict Finite-Guarded Statistical & Metric Utilities
# =============================================================================

def safe_paired_boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    """Finite-guarded paired bootstrap difference (mean(a - b), 95% CI, 2-sided p)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0, f"Invalid shapes: {a.shape} vs {b.shape}"
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), "Non-finite input to safe_paired_boot_diff!"
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff[idx], axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p_pos = (float(np.sum(means <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_neg = (float(np.sum(means >= 0.0)) + 1.0) / (n_boot + 1.0)
    return {
        "delta": round(float(np.mean(diff)), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_boot": round(float(min(1.0, 2.0 * min(p_pos, p_neg))), 6),
        "n_valid": int(n),
    }


def safe_paired_boot_p95_diff(ae_a: np.ndarray, ae_b: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    """Paired bootstrap difference in 95th percentile absolute error: P95(ae_a) - P95(ae_b)."""
    ae_a = np.asarray(ae_a, dtype=np.float64)
    ae_b = np.asarray(ae_b, dtype=np.float64)
    assert ae_a.shape == ae_b.shape and ae_a.ndim == 1 and len(ae_a) > 0
    assert np.all(np.isfinite(ae_a)) and np.all(np.isfinite(ae_b))
    n = len(ae_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.percentile(ae_a[idx], 95, axis=1) - np.percentile(ae_b[idx], 95, axis=1)
    pt = float(np.percentile(ae_a, 95) - np.percentile(ae_b, 95))
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_pos = (float(np.sum(diffs <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_neg = (float(np.sum(diffs >= 0.0)) + 1.0) / (n_boot + 1.0)
    return {
        "delta": round(pt, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_boot": round(float(min(1.0, 2.0 * min(p_pos, p_neg))), 6),
    }


def safe_bh_fdr(pvals: List[float]) -> List[float]:
    arr = np.asarray(pvals, dtype=np.float64)
    assert len(arr) > 0 and np.all(np.isfinite(arr)) and np.all((arr >= 0.0) & (arr <= 1.0)), "Invalid pvals for BH-FDR!"
    return [float(q) for q in s24.bh_fdr(arr.tolist())]


def safe_pearsonr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3 or float(np.std(a[m])) <= 1e-8 or float(np.std(b[m])) <= 1e-8:
        return None
    return round(float(stats.pearsonr(a[m], b[m])[0]), 4)


def compute_paired_airm(cov_a: np.ndarray, cov_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact paired Affine-Invariant Riemannian Metric d_AIRM(A, B) = ||log(A^{-1/2} B A^{-1/2})||_F (raw & trace-norm)."""
    n = len(cov_a)
    d_raw = np.zeros(n, dtype=np.float64)
    d_norm = np.zeros(n, dtype=np.float64)
    cov_an = s24._trace_norm_covs(cov_a)
    cov_bn = s24._trace_norm_covs(cov_b)
    for i in range(n):
        Ai = s14._spd_pow(cov_a[i], -0.5)
        M = 0.5 * (Ai @ cov_b[i] @ Ai + (Ai @ cov_b[i] @ Ai).T)
        d_raw[i] = float(np.linalg.norm(s14._spd_log(M), ord="fro"))
        Ain = s14._spd_pow(cov_an[i], -0.5)
        Mn = 0.5 * (Ain @ cov_bn[i] @ Ain + (Ain @ cov_bn[i] @ Ain).T)
        d_norm[i] = float(np.linalg.norm(s14._spd_log(Mn), ord="fro"))
    return d_raw, d_norm


def fit_binary_logreg_cv_strict_inner(
    X_tr: np.ndarray, y_tr: np.ndarray, seed: int, groups_tr: np.ndarray | None = None
) -> Tuple[LogisticRegression, np.ndarray, np.ndarray]:
    """Strictly leak-free inner-fold CV: fits StandardScaler inside EACH inner training fold `ti` before scoring `vi`."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=int)
    if groups_tr is not None:
        n_g = len(np.unique(groups_tr))
        assert n_g >= 2, "Need at least 2 unique groups for GroupKFold!"
        splitter = list(GroupKFold(n_splits=min(3, n_g)).split(X_tr, y_tr, groups_tr))
    else:
        min_cls = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
        ns = 3 if min_cls >= 3 else 2
        splitter = list(StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed).split(X_tr, y_tr))

    best_c, best_auc = 0.1, -1.0
    for c in (1e-3, 1e-2, 0.1, 1.0, 10.0):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        valid_c = True
        for ti, vi in splitter:
            if len(np.unique(y_tr[ti])) < 2:
                valid_c = False
                break
            mu_i = np.mean(X_tr[ti], axis=0)
            sd_i = np.maximum(np.std(X_tr[ti], axis=0), 1e-6)
            X_ti = (X_tr[ti] - mu_i[None, :]) / sd_i[None, :]
            X_vi = (X_tr[vi] - mu_i[None, :]) / sd_i[None, :]
            clf = LogisticRegression(C=c, max_iter=500, class_weight="balanced", random_state=seed)
            clf.fit(X_ti, y_tr[ti])
            oof[vi] = clf.predict_proba(X_vi)[:, 1]
        if not valid_c:
            continue
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best_auc:
            best_auc, best_c = auc, c

    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Xs = (X_tr - mu[None, :]) / sd[None, :]
    clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced", random_state=seed)
    clf.fit(Xs, y_tr)
    return clf, mu, sd


def id_retrieval_with_keys(
    Z_query: np.ndarray, Z_gallery: np.ndarray, q_ids: np.ndarray, g_ids: np.ndarray
) -> Dict[str, float]:
    """Explicit key-matched closed-set cosine retrieval (tie-aware, verifies exact ID alignment)."""
    assert len(Z_query) == len(q_ids) and len(Z_gallery) == len(g_ids)
    mu = np.mean(Z_gallery, axis=0, keepdims=True)
    sd = np.maximum(np.std(Z_gallery, axis=0, keepdims=True), 1e-6)
    Zq = (Z_query - mu) / sd
    Zg = (Z_gallery - mu) / sd
    Zq = Zq / np.maximum(np.linalg.norm(Zq, axis=1, keepdims=True), 1e-8)
    Zg = Zg / np.maximum(np.linalg.norm(Zg, axis=1, keepdims=True), 1e-8)
    sim = Zq @ Zg.T
    top1, top5 = 0, 0
    for i in range(len(q_ids)):
        order = np.argsort(-sim[i], kind="mergesort")
        if g_ids[order[0]] == q_ids[i]:
            top1 += 1
        if q_ids[i] in g_ids[order[: min(5, len(g_ids))]]:
            top5 += 1
    n = max(1, len(q_ids))
    return {"top1": round(top1 / n, 4), "top5": round(top5 / n, 4), "n_gallery": int(len(g_ids))}


# =============================================================================
# 1. Block 0: Exact Frozen Band-Energy Audit, Scale Equivariance & Fresh-Reload Round-Trip
# =============================================================================

@torch.no_grad()
def run_block0_frozen_physics_and_repro(
    X_eo_ext: np.ndarray, leo_ext: np.ndarray, X_ec_ext: np.ndarray, lec_ext: np.ndarray,
    bundle_dev4: Dict[str, Any], dev4_ckpt_p: Path, src3_ckpt_p: Path, device: torch.device
) -> Dict[str, Any]:
    """
    Quantifies exact stage-by-stage input/output/residual energy in `[0.5, 15.625) Hz` vs `[15.625, 47.0] Hz`
    along the EXACT production `WaveEdit_ZS` forward path (zero extra intermediate CAR, verified `diff == 0.0` vs
    `s24e.synth_eo2ec_v3["WaveEdit_ZS"]`), empirical positive scale equivariance, and fresh disk-reload round-trip.
    """
    b = bundle_dev4
    cfg = b["config"]
    M_eo = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    dM_r = s7.predict_ridge(b["m_r_tr"], M_eo_inv.reshape(len(leo_ext), 720)).reshape(len(leo_ext), 16, 45)
    dM_m = d2.predict_resmlp_1hz(b["resmlp_fwd"], b["mu_x_fwd"], b["sd_x_fwd"], M_eo_inv, dM_r, device)
    dM_cal = s21.apply_alpha_var_calib(dM_m, b["mu_cal_fwd"], b["sc_cal_fwd"])
    # Exact production chain (matching step24e:410-417 with ZERO extra intermediate CAR!)
    X_s1a = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo, dM_cal, kappa=cfg["despike_kappa_fwd"])
    X_s1b = d2.apply_controlled_det_flow(b["m_flow_fwd"], X_s1a, leo_ext, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    X_s2 = q_eq.apply_waveedit_equiv(b["m_we"], X_s1b, leo_ext, device)

    # Verify exact parity with production `synth_eo2ec_v3["WaveEdit_ZS"]` on identical batch (`k8` subjects)
    k8 = min(8, len(leo_ext))
    X_8, L_8 = X_eo_ext[:k8], leo_ext[:k8]
    M_8 = s7.compute_mean_log_stft_45(X_8, L_8)
    M_8_inv = M_8 - np.mean(M_8, axis=(1, 2), keepdims=True)
    dM_r8 = s7.predict_ridge(b["m_r_tr"], M_8_inv.reshape(k8, 720)).reshape(k8, 16, 45)
    dM_m8 = d2.predict_resmlp_1hz(b["resmlp_fwd"], b["mu_x_fwd"], b["sd_x_fwd"], M_8_inv, dM_r8, device)
    dM_c8 = s21.apply_alpha_var_calib(dM_m8, b["mu_cal_fwd"], b["sc_cal_fwd"])
    X_s2_8 = q_eq.apply_waveedit_equiv(b["m_we"], d2.apply_controlled_det_flow(b["m_flow_fwd"], s7.synthesize_Aprime_2(X_8, L_8, M_8, dM_c8, kappa=cfg["despike_kappa_fwd"]), L_8, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"]), L_8, device)
    w_prod_chk, _ = s24e.synth_eo2ec_v3(X_8, L_8, np.array(["ext"] * k8), b, device, site_split_b2=False)
    chain_parity_diff = float(np.max(np.abs(X_s2_8 - w_prod_chk["WaveEdit_ZS"])))
    assert chain_parity_diff == 0.0, f"Band audit chain diverged from production WaveEdit_ZS: {chain_parity_diff}"

    def _band_delta_stats(X_before: np.ndarray, X_after: np.ndarray, L: np.ndarray) -> Dict[str, float]:
        freqs = np.fft.rfftfreq(800, d=1.0 / FS)
        m_lo = (freqs >= 0.5) & (freqs < 15.625)
        m_hi = (freqs >= 15.625) & (freqs <= 47.0)
        rel_lo, rel_hi, frac_lo, frac_hi, p_ratio_lo, p_ratio_hi = [], [], [], [], [], []
        for i in range(len(L)):
            li = int(L[i])
            if li <= 0:
                continue
            xb = X_before[i, :li].astype(np.float64)
            xa = X_after[i, :li].astype(np.float64)
            Fb = np.fft.rfft(xb, axis=-1)
            Fa = np.fft.rfft(xa, axis=-1)
            Fd = np.fft.rfft(xa - xb, axis=-1)
            eb_lo = float(np.sum(np.abs(Fb[:, :, m_lo]) ** 2))
            eb_hi = float(np.sum(np.abs(Fb[:, :, m_hi]) ** 2))
            ea_lo = float(np.sum(np.abs(Fa[:, :, m_lo]) ** 2))
            ea_hi = float(np.sum(np.abs(Fa[:, :, m_hi]) ** 2))
            ed_lo = float(np.sum(np.abs(Fd[:, :, m_lo]) ** 2))
            ed_hi = float(np.sum(np.abs(Fd[:, :, m_hi]) ** 2))
            ed_tot = max(ed_lo + ed_hi, 1e-12)
            rel_lo.append(math.sqrt(ed_lo / max(eb_lo, 1e-12)))
            rel_hi.append(math.sqrt(ed_hi / max(eb_hi, 1e-12)))
            frac_lo.append(ed_lo / ed_tot)
            frac_hi.append(ed_hi / ed_tot)
            p_ratio_lo.append(ea_lo / max(eb_lo, 1e-12))
            p_ratio_hi.append(ea_hi / max(eb_hi, 1e-12))
        return {
            "band_def": "[0.5, 15.625) Hz vs [15.625, 47.0] Hz (800-pt rFFT)",
            "residual_rel_rms_lo_median": round(float(np.median(rel_lo)), 4),
            "residual_rel_rms_lo_p95": round(float(np.percentile(rel_lo, 95)), 4),
            "residual_rel_rms_hi_median": round(float(np.median(rel_hi)), 4),
            "residual_rel_rms_hi_p95": round(float(np.percentile(rel_hi, 95)), 4),
            "residual_energy_share_lo_mean": round(float(np.mean(frac_lo)), 4),
            "residual_energy_share_hi_mean": round(float(np.mean(frac_hi)), 4),
            "out_to_in_power_ratio_lo_median": round(float(np.median(p_ratio_lo)), 4),
            "out_to_in_power_ratio_hi_median": round(float(np.median(p_ratio_hi)), 4),
        }

    band_energy = {
        "production_chain_parity_max_abs_diff": chain_parity_diff,
        "stage1a_1hz_fir_despike_vs_raw": _band_delta_stats(X_eo_ext, X_s1a, leo_ext),
        "stage1b_hi_flow_vs_stage1a": _band_delta_stats(X_s1a, X_s1b, leo_ext),
        "stage2_complex_dfn_vs_stage1b": _band_delta_stats(X_s1b, X_s2, leo_ext),
        "total_waveedit_v3_vs_raw": _band_delta_stats(X_eo_ext, X_s2, leo_ext),
    }

    # Empirical positive scale equivariance test of ScaleEquivariantWaveEdit (`m_we`) on real uV waveforms
    sub_k = min(32, len(leo_ext))
    X_ref_in = X_s1b[:sub_k].copy()
    L_ref = leo_ext[:sub_k].copy()
    Y_1 = q_eq.apply_waveedit_equiv(b["m_we"], X_ref_in, L_ref, device)
    scale_equiv: Dict[str, Dict[str, float]] = {}
    for c_scale in (0.1, 0.5, 2.0, 10.0):
        Y_c = q_eq.apply_waveedit_equiv(b["m_we"], (X_ref_in * c_scale).astype(np.float32), L_ref, device)
        rel_errs = []
        for i in range(sub_k):
            li = int(L_ref[i])
            if li <= 0:
                continue
            num = float(np.linalg.norm((Y_c[i, :li] - c_scale * Y_1[i, :li]).astype(np.float64)))
            den = max(float(np.linalg.norm((c_scale * Y_1[i, :li]).astype(np.float64))), 1e-12)
            rel_errs.append(num / den)
        scale_equiv[f"scale_{c_scale}x"] = {
            "rel_l2_err_median": float(f"{np.median(rel_errs):.3e}"),
            "rel_l2_err_max": float(f"{np.max(rel_errs):.3e}"),
        }

    # Fresh Disk-Reload Bidirectional Round-Trip Reproducibility (TWO independent `load_waveedit_v3_checkpoint` loads!)
    k4 = min(4, len(leo_ext))
    repro: Dict[str, Any] = {}
    for name, ck_p in (("dev4_locked", dev4_ckpt_p), ("3src_loco_locked", src3_ckpt_p)):
        b_load1 = s24e.load_waveedit_v3_checkpoint(ck_p, device)
        b_load2 = s24e.load_waveedit_v3_checkpoint(ck_p, device)
        w_f1, _ = s24e.synth_eo2ec_v3(X_eo_ext[:k4], leo_ext[:k4], np.array(["ext"] * k4), b_load1, device, site_split_b2=False)
        w_f2, _ = s24e.synth_eo2ec_v3(X_eo_ext[:k4], leo_ext[:k4], np.array(["ext"] * k4), b_load2, device, site_split_b2=False)
        w_r1, _ = s24e.synth_ec2eo_v3(X_ec_ext[:k4], lec_ext[:k4], b_load1, device)
        w_r2, _ = s24e.synth_ec2eo_v3(X_ec_ext[:k4], lec_ext[:k4], b_load2, device)
        d_f = float(np.max(np.abs(w_f1["WaveEdit_ZS"] - w_f2["WaveEdit_ZS"])))
        d_r = float(np.max(np.abs(w_r1["WaveEdit_ZS"] - w_r2["WaveEdit_ZS"])))
        h_f1 = hashlib.sha256(np.ascontiguousarray(w_f1["WaveEdit_ZS"]).tobytes()).hexdigest()[:16]
        h_f2 = hashlib.sha256(np.ascontiguousarray(w_f2["WaveEdit_ZS"]).tobytes()).hexdigest()[:16]
        h_r1 = hashlib.sha256(np.ascontiguousarray(w_r1["WaveEdit_ZS"]).tobytes()).hexdigest()[:16]
        h_r2 = hashlib.sha256(np.ascontiguousarray(w_r2["WaveEdit_ZS"]).tobytes()).hexdigest()[:16]
        assert d_f == 0.0 and d_r == 0.0 and h_f1 == h_f2 and h_r1 == h_r2, f"Non-deterministic fresh-reload on {name}: {d_f}, {d_r}"
        repro[name] = {
            "fresh_reload_fwd_max_abs_diff": d_f, "fresh_reload_fwd_bytes_match": h_f1 == h_f2,
            "fresh_reload_rev_max_abs_diff": d_r, "fresh_reload_rev_bytes_match": h_r1 == h_r2,
        }

    return {
        "stage_band_energy_ext5": band_energy,
        "dfn_positive_scale_equivariance_uv": scale_equiv,
        "bidirectional_fresh_reload_repro": repro,
    }


# =============================================================================
# 2. Block 1: Strictly Raw-Split Reference-Isolated & Window-End Causal LEMON Streams
# =============================================================================

def _load_lemon_raw_2500hz(sub_dir: Path) -> Optional[Dict[str, Any]]:
    """Loads raw 2500 Hz physical uV `(16, T_raw)` EEG and `.vmrk` markers WITHOUT any filtering yet."""
    rseeg = sub_dir / "RSEEG"
    vhdrs = sorted(rseeg.glob("*.vhdr"))
    if not vhdrs:
        return None
    vhdr = vhdrs[0]
    eeg_path, vmrk_path = vhdr.with_suffix(".eeg"), vhdr.with_suffix(".vmrk")
    if not (eeg_path.exists() and vmrk_path.exists()):
        return None

    n_ch, s_int_us, bin_fmt = 0, 400.0, "INT_16"
    ch_names: List[str] = []
    ch_res: List[float] = []
    with open(vhdr, "r", encoding="utf-8", errors="ignore") as f:
        section = ""
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line
                continue
            if section == "[Common Infos]":
                if line.startswith("NumberOfChannels="):
                    n_ch = int(line.split("=", 1)[1])
                elif line.startswith("SamplingInterval="):
                    s_int_us = float(line.split("=", 1)[1])
            elif section == "[Binary Infos]":
                if line.startswith("BinaryFormat="):
                    bin_fmt = line.split("=", 1)[1].strip().upper()
            elif section == "[Channel Infos]" and line.startswith("Ch"):
                parts = line.split("=", 1)[1].split(",")
                ch_names.append(parts[0].strip())
                ch_res.append(float(parts[2]) if len(parts) > 2 and parts[2].strip() else 0.1)

    if n_ch <= 0 or len(ch_names) != n_ch:
        return None
    fs_raw = 1e6 / s_int_us
    if abs(fs_raw - 2500.0) > 5.0:
        return None

    canon_map: Dict[str, int] = {}
    for idx, nm in enumerate(ch_names):
        cn = ocl.canonicalize_channel_name(nm)
        if cn and cn not in canon_map:
            canon_map[cn] = idx
    if not all(c in canon_map for c in s19.CH16):
        return None
    pick_idx = [canon_map[c] for c in s19.CH16]
    pick_res = np.array([ch_res[i] for i in pick_idx], dtype=np.float32)

    markers: List[Tuple[int, int]] = []
    with open(vmrk_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "S200" in line or "S 200" in line or "S210" in line or "S 210" in line:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    desc = parts[1].replace(" ", "")
                    try:
                        pos = int(parts[2]) - 1
                    except ValueError:
                        continue
                    if desc == "S210":
                        markers.append((pos, 0))
                    elif desc == "S200":
                        markers.append((pos, 1))
    if len(markers) < 60:
        return None
    markers.sort(key=lambda t: t[0])

    dtype = np.int16 if "16" in bin_fmt else np.float32
    raw_flat = np.fromfile(eeg_path, dtype=dtype)
    n_samp_raw = len(raw_flat) // n_ch
    if n_samp_raw < int(fs_raw * 120):
        return None
    raw_mat = raw_flat[: n_samp_raw * n_ch].reshape(n_samp_raw, n_ch)
    x16_raw = (raw_mat[:, pick_idx].astype(np.float32) * pick_res[None, :]).T  # (16, T_raw) in uV

    # Build contiguous marker runs on RAW chronological markers (pair ONLY strictly adjacent raw runs!)
    runs_mk: List[Tuple[float, float, int]] = []
    cur_s, cur_t0, cur_t1 = markers[0][1], markers[0][0] / fs_raw, markers[0][0] / fs_raw + 2.0
    for pos_raw, st in markers[1:]:
        t_sec = pos_raw / fs_raw
        if st == cur_s and (t_sec - cur_t1) <= 5.0:
            cur_t1 = t_sec + 2.0
        else:
            runs_mk.append((cur_t0, cur_t1, cur_s))
            cur_s, cur_t0, cur_t1 = st, t_sec, t_sec + 2.0
    runs_mk.append((cur_t0, cur_t1, cur_s))

    # Pair ONLY strictly adjacent raw runs where BOTH runs persist >= 20 s and gap <= 15 s (fixes Astra Major M2!)
    block_switches: List[Tuple[float, int, int, float]] = []
    for bi in range(1, len(runs_mk)):
        b_prev, b_cur = runs_mk[bi - 1], runs_mk[bi]
        if (b_prev[1] - b_prev[0]) >= 20.0 and (b_cur[1] - b_cur[0]) >= 20.0:
            if b_cur[2] != b_prev[2] and 0.0 <= (b_cur[0] - b_prev[1]) <= 15.0:
                block_switches.append((float(b_cur[0]), int(b_prev[2]), int(b_cur[2]), float(b_cur[1])))

    # Ground-truth sample labels at 200 Hz (aligned to exact 4s = 10000 raw samples = 800 200Hz samples!)
    n_win_tot = n_samp_raw // 10000
    T200 = n_win_tot * 800
    gt_200 = np.full(T200, -1, dtype=np.int8)
    for pos_raw, st in markers:
        p0 = int(round(pos_raw * (200.0 / fs_raw)))
        p1 = min(T200, p0 + 400)
        if 0 <= p0 < T200:
            gt_200[p0:p1] = st
    win_state = np.full(n_win_tot, -1, dtype=np.int8)
    for w in range(n_win_tot):
        seg = gt_200[w * 800 : (w + 1) * 800]
        n0, n1 = int(np.sum(seg == 0)), int(np.sum(seg == 1))
        if n0 >= 720 and n1 == 0:
            win_state[w] = 0
        elif n1 >= 720 and n0 == 0:
            win_state[w] = 1

    return {"x16_raw": x16_raw[:, : n_win_tot * 10000].copy(), "fs_raw": fs_raw, "n_win_tot": n_win_tot, "win_state": win_state, "block_switches": block_switches}


def _preprocess_half_offline(x16_raw_seg: np.ndarray) -> np.ndarray:
    """Offline zero-phase preprocessing applied INDEPENDENTLY to one raw segment `(16, W*10000)` -> `(W, 16, 800)`."""
    n_w = x16_raw_seg.shape[1] // 10000
    x200 = signal.resample_poly(x16_raw_seg[:, : n_w * 10000], up=2, down=25, axis=-1).astype(np.float32)
    sos_bp = signal.butter(4, [0.5, 45.0], btype="bandpass", fs=200.0, output="sos")
    x200 = signal.sosfiltfilt(sos_bp, x200, axis=-1).astype(np.float32)
    x200 = x200 - np.mean(x200, axis=0, keepdims=True)
    return x200[:, : n_w * 800].reshape(16, n_w, 800).transpose(1, 0, 2).copy()


def _preprocess_stream_strictly_causal(x16_raw_seg: np.ndarray, fs_raw: float) -> np.ndarray:
    """Strictly causal preprocessing from raw 2500 Hz `(16, W*10000)` -> `(W, 16, 800)` (ZERO future sample lookahead!)."""
    n_w = x16_raw_seg.shape[1] // 10000
    T_r = n_w * 10000
    n200 = n_w * 800
    sos_aa = signal.butter(8, 80.0, btype="lowpass", fs=fs_raw, output="sos")
    x_lp = signal.sosfilt(sos_aa, x16_raw_seg[:, :T_r], axis=-1).astype(np.float32)
    idx_raw = np.minimum(np.floor(np.arange(n200, dtype=np.float64) * (fs_raw / 200.0)).astype(np.int64), T_r - 1)
    x200 = x_lp[:, idx_raw].astype(np.float32)
    sos_bp = signal.butter(4, [0.5, 45.0], btype="bandpass", fs=200.0, output="sos")
    x200 = signal.sosfilt(sos_bp, x200, axis=-1).astype(np.float32)
    x200 = x200 - np.mean(x200, axis=0, keepdims=True)
    return x200.reshape(16, n_w, 800).transpose(1, 0, 2).copy()


def causal_despike_single_window(hist_wins: np.ndarray, kappa: float = 1.5) -> np.ndarray:
    """
    Window-end causal short-window STFT MAD/tanh compression for the LAST window `hist_wins[-1]`,
    using ONLY causal history `hist_wins` (`(H, 16, 800)`) with exact `1.4826 * MAD` scaling matching `s7:273`!
    """
    x_h = hist_wins.astype(np.float64)
    _, _, Z = signal.stft(x_h, fs=FS, window="hann", nperseg=64, noverlap=48, axis=-1)
    mag = np.abs(Z)
    med = np.median(mag, axis=(0, 3), keepdims=True)
    mad = np.maximum(1.4826 * np.median(np.abs(mag - med), axis=(0, 3), keepdims=True), 1e-6)
    tau = kappa * mad
    z_cur, m_cur, med_c, tau_c = Z[-1], mag[-1], med[0], tau[0]
    m_comp = med_c + tau_c * np.tanh((m_cur - med_c) / tau_c)
    scale = m_comp / np.maximum(m_cur, 1e-12)
    _, x_rec = signal.istft(z_cur * scale, fs=FS, window="hann", nperseg=64, noverlap=48, input_onesided=True, time_axis=-1)
    x_rec = x_rec[:, :800].astype(np.float32)
    return (x_rec - np.mean(x_rec, axis=0, keepdims=True)).astype(np.float32)


@torch.no_grad()
def run_window_end_causal_stream_from_raw(
    x16_raw_query: np.ndarray, fs_raw: float,
    det_nl_clf: LogisticRegression, det_nl_mu: np.ndarray, det_nl_sd: np.ndarray,
    bundle: Dict[str, Any], device: torch.device, despike_hist_len: int = 8,
) -> Dict[str, np.ndarray]:
    """
    Full end-to-end window-end causal pipeline directly from RAW 2500 Hz query stream (INCLUDING transition windows):
      raw 2500Hz -> causal sosfilt -> 4s windows -> causal 3-win detector -> causal despike -> causal WaveEdit-v3.
    Output for window `w` is emitted at window end `(w+1)*4.0 s` and depends ONLY on raw samples `<= (w+1)*10000 - 1`.
    """
    wins_q = _preprocess_stream_strictly_causal(x16_raw_query, fs_raw)
    W_q = len(wins_q)
    fw = s16.extract_window_detector_features(wins_q)
    p_raw = det_nl_clf.predict_proba(np.nan_to_num((fw - det_nl_mu) / det_nl_sd))[:, 1].astype(np.float32)
    p_sm = np.array([float(np.mean(p_raw[max(0, w - 2) : w + 1])) for w in range(W_q)], dtype=np.float32)

    cfg = bundle["config"]
    kappa = float(cfg["despike_kappa_fwd"])
    per_w_stft = np.stack([s7.compute_mean_log_stft_45(wins_q[w : w + 1][None], np.array([1], dtype=np.int32))[0] for w in range(W_q)], axis=0)

    w_desp = np.zeros_like(wins_q, dtype=np.float32)
    w_blind = np.zeros_like(wins_q, dtype=np.float32)
    w_hard = np.zeros_like(wins_q, dtype=np.float32)
    w_soft = np.zeros_like(wins_q, dtype=np.float32)
    cum_M_unw = np.zeros((16, 45), dtype=np.float64)
    cum_M_pw = np.zeros((16, 45), dtype=np.float64)
    cum_w_pw = 0.0
    cum_M_clean = np.zeros((16, 45), dtype=np.float64)

    for w in range(W_q):
        h0 = max(0, w - despike_hist_len + 1)
        wd = causal_despike_single_window(wins_q[h0 : w + 1], kappa=kappa)
        w_desp[w] = wd
        cum_M_unw += per_w_stft[w]
        M_unw_w = cum_M_unw / float(w + 1)
        pw = float(p_sm[w])
        cum_M_pw += pw * per_w_stft[w]
        cum_w_pw += pw
        M_pw_w = (cum_M_pw / cum_w_pw) if cum_w_pw >= 1e-4 else M_unw_w
        M_clean_cur = s7.compute_mean_log_stft_45(wd[None, None], np.array([1], dtype=np.int32))[0]
        cum_M_clean += M_clean_cur
        M_clean_w = cum_M_clean / float(w + 1)

        def _ed_w(M_est: np.ndarray) -> np.ndarray:
            M_inv = (M_est - float(np.mean(M_est)))[None]
            dM_r = s7.predict_ridge(bundle["m_r_tr"], M_inv.reshape(1, 720)).reshape(1, 16, 45)
            dM_m = d2.predict_resmlp_1hz(bundle["resmlp_fwd"], bundle["mu_x_fwd"], bundle["sd_x_fwd"], M_inv, dM_r, device)
            dM_cal = s21.apply_alpha_var_calib(dM_m, bundle["mu_cal_fwd"], bundle["sc_cal_fwd"])
            dM_eff = (M_est[None] + dM_cal) - M_clean_w[None]
            x_fir = s7.synthesize_zerofir(wd[None, None], np.array([1], dtype=np.int32), dM_eff)
            x_fl = d2.apply_controlled_det_flow(bundle["m_flow_fwd"], x_fir, np.array([1], dtype=np.int32), device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
            x_ed = q_eq.apply_waveedit_equiv(bundle["m_we"], x_fl, np.array([1], dtype=np.int32), device)[0, 0]
            return (x_ed - np.mean(x_ed, axis=0, keepdims=True)).astype(np.float32)

        we_u, we_p = _ed_w(M_unw_w), _ed_w(M_pw_w)
        w_blind[w] = we_u
        w_hard[w] = we_p if pw >= 0.5 else wd
        ws = (1.0 - pw) * wd + pw * we_p
        w_soft[w] = (ws - np.mean(ws, axis=0, keepdims=True)).astype(np.float32)

    return {
        "wins_q": wins_q, "p_raw": p_raw, "p_sm": p_sm,
        "Causal_Raw_Query": wins_q, "Causal_Despike_Online": w_desp, "Causal_Blind_Online": w_blind,
        "Causal_Hard_DtE_Online": w_hard, "Causal_Soft_pEO_DtE_Online": w_soft,
    }


def _run_offline_isolated_from_raw(
    x16_raw_full: np.ndarray, split_w: int, wst: np.ndarray,
    det_nl_clf: LogisticRegression, det_nl_mu: np.ndarray, det_nl_sd: np.ndarray,
    bundle: Dict[str, Any], device: torch.device,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly splits RAW 2500 Hz array FIRST at `split_w * 10000`, then preprocesses query half and gallery half
    INDEPENDENTLY so zero future gallery sample ever touches query resampling, filtering, despike, or editing!
    """
    split_raw = split_w * 10000
    wins_q_off = _preprocess_half_offline(x16_raw_full[:, :split_raw])
    wins_g_off = _preprocess_half_offline(x16_raw_full[:, split_raw:])
    fw_q = s16.extract_window_detector_features(wins_q_off)
    pr_q = det_nl_clf.predict_proba(np.nan_to_num((fw_q - det_nl_mu) / det_nl_sd))[:, 1].astype(np.float32)
    ps_q = np.array([float(np.mean(pr_q[max(0, w - 2) : w + 1])) for w in range(len(pr_q))], dtype=np.float32)

    m_qp = (wst[:split_w] == 0) | (wst[:split_w] == 1)
    q_pure = wins_q_off[m_qp]
    ps_pure = ps_q[m_qp]
    q_desp, q_blind = s26.edit_stream_with_frozen_v3(q_pure, bundle, device, spec_weights=None)
    _, q_ed_h = s26.edit_stream_with_frozen_v3(q_pure, bundle, device, spec_weights=(ps_pure >= 0.5).astype(np.float64), precomp_desp=q_desp)
    _, q_ed_s = s26.edit_stream_with_frozen_v3(q_pure, bundle, device, spec_weights=ps_pure.astype(np.float64), precomp_desp=q_desp)

    def _car(a: np.ndarray) -> np.ndarray:
        return (a - a.mean(axis=1, keepdims=True)).astype(np.float32)

    arms = {
        "Raw_Query_Stream": q_pure,
        "Despike_Only_Isolated": q_desp,
        "Blind_WaveEdit_Isolated": q_blind,
        "Hard_DtE_050_SharedEdit": _car(np.where((ps_pure >= 0.5)[:, None, None], q_blind, q_desp)),
        "Soft_pEO_DtE_SharedEdit": _car((1.0 - ps_pure[:, None, None]) * q_desp + ps_pure[:, None, None] * q_blind),
        "Hard_DtE_050_Causal3_Isolated": _car(np.where((ps_pure >= 0.5)[:, None, None], q_ed_h, q_desp)),
        "Soft_pEO_DtE_Causal3_Isolated": _car((1.0 - ps_pure[:, None, None]) * q_desp + ps_pure[:, None, None] * q_ed_s),
    }
    m_g_ec = (wst[split_w:] == 0)
    return arms, wins_g_off[m_g_ec], pr_q, ps_q


def run_block1_lemon_clean_and_causal(
    det_nl_clf: LogisticRegression, det_nl_mu: np.ndarray, det_nl_sd: np.ndarray,
    spd_ref_nl: np.ndarray, bundle_dev4: Dict[str, Any], fm_args: tuple,
    device: torch.device, max_subs: int = 40, n_boot: int = 2000,
) -> Dict[str, Any]:
    sub_dirs = sorted([d for d in LEMON_RAW_DIR.iterdir() if d.is_dir() and d.name.startswith("sub-")])
    OFF_ARMS = (
        "Raw_Query_Stream", "Despike_Only_Isolated", "Blind_WaveEdit_Isolated",
        "Hard_DtE_050_SharedEdit", "Soft_pEO_DtE_SharedEdit",
        "Hard_DtE_050_Causal3_Isolated", "Soft_pEO_DtE_Causal3_Isolated",
    )
    CAU_ARMS = (
        "Causal_Raw_Query", "Causal_Despike_Online", "Causal_Blind_Online",
        "Causal_Hard_DtE_Online", "Causal_Soft_pEO_DtE_Online",
    )

    def _init_acc(arms_t):
        return {
            "spd": {a: [] for a in arms_t}, "spdn": {a: [] for a in arms_t},
            "airm": {a: [] for a in arms_t}, "airmn": {a: [] for a in arms_t},
            "tr": {a: [] for a in arms_t},
            "spdn_ec": {a: [] for a in arms_t}, "spdn_eo": {a: [] for a in arms_t},
            "feats": {a: {bb: [] for bb in (*s24.TRAD_ML, *s24.FM_NAMES)} for a in arms_t},
            "gal_feats": {bb: [] for bb in (*s24.TRAD_ML, *s24.FM_NAMES)},
            "q_waves": {a: [] for a in arms_t}, "gal_waves": [],
        }

    acc_off = _init_acc(OFF_ARMS)
    acc_cau = _init_acc(CAU_ARMS)
    y_det_cau, pr_cau_all, ps_cau_all = [], [], []
    sw_records = {"raw_ec2eo": [], "raw_eo2ec": [], "cau3_ec2eo": [], "cau3_eo2ec": []}
    unit_tests: Dict[str, Any] = {}
    n_used = 0

    for sd_dir in sub_dirs:
        if n_used >= max_subs:
            break
        raw_obj = _load_lemon_raw_2500hz(sd_dir)
        if raw_obj is None:
            continue
        x16_raw, fs_raw, W_tot, wst = raw_obj["x16_raw"], raw_obj["fs_raw"], raw_obj["n_win_tot"], raw_obj["win_state"]
        split_w = W_tot // 2
        if int((wst[:split_w] == 0).sum()) < 8 or int((wst[:split_w] == 1).sum()) < 8 or int((wst[split_w:] == 0).sum()) < 8:
            continue

        # Full 16-min strictly causal detector stream for detector AUROC & true `.vmrk` switching latency
        wins_cau_full = _preprocess_stream_strictly_causal(x16_raw, fs_raw)
        fw_full = s16.extract_window_detector_features(wins_cau_full)
        pr_full = det_nl_clf.predict_proba(np.nan_to_num((fw_full - det_nl_mu) / det_nl_sd))[:, 1].astype(np.float32)
        ps_full = np.array([float(np.mean(pr_full[max(0, w - 2) : w + 1])) for w in range(W_tot)], dtype=np.float32)
        m_pure_full = (wst == 0) | (wst == 1)
        y_det_cau.append(wst[m_pure_full]); pr_cau_all.append(pr_full[m_pure_full]); ps_cau_all.append(ps_full[m_pure_full])

        # Exact `.vmrk` Marker-to-Window-End Switching Latency (strictly `t_mk < t_wend <= min(t_mk+32, t_end_blk, 4*W_tot)`)
        for t_mk, f_st, t_st, t_end_blk in raw_obj["block_switches"]:
            d_key = "ec2eo" if (f_st == 0 and t_st == 1) else "eo2ec"
            w_first = int(math.floor(t_mk / 4.0))
            w_prev = w_first - 1
            t_cap = min(t_mk + 32.0, t_end_blk, float(W_tot * 4.0))
            follow_sec = max(0.0, t_cap - t_mk)
            if follow_sec < 4.0:
                continue
            for tag, p_seq in ((f"raw_{d_key}", pr_full), (f"cau3_{d_key}", ps_full)):
                already_target = bool(w_prev >= 0 and int(p_seq[w_prev] >= 0.5) == t_st)
                pre_correct = bool(w_prev >= 0 and int(p_seq[w_prev] >= 0.5) == f_st)
                det_sec = None
                for w_c in range(w_first, W_tot):
                    t_wend = (w_c + 1) * 4.0
                    if t_wend <= t_mk:
                        continue
                    if t_wend > t_cap:
                        break
                    if int(p_seq[w_c] >= 0.5) == t_st:
                        det_sec = float(t_wend - t_mk)
                        break
                sw_records[tag].append({
                    "already_target_before_switch": already_target,
                    "pre_correct": pre_correct,
                    "det_sec": det_sec,
                    "follow_sec": round(follow_sec, 2),
                })

        # Path A: Raw-split offline reference-isolated
        off_arms, g_off_ec, pr_q_off, ps_q_off = _run_offline_isolated_from_raw(x16_raw, split_w, wst, det_nl_clf, det_nl_mu, det_nl_sd, bundle_dev4, device)

        # REAL End-to-End Gallery-Isolation Unit Test on subject 0 (inject 10 Hz in-band 1e4 uV sine into ch 0 of future half -> gallery changes >1000 uV, query/det/edit == 0.0!)
        if n_used == 0:
            x16_mut = x16_raw.copy()
            n_g_samps = x16_mut.shape[1] - split_w * 10000
            t_g = np.arange(n_g_samps, dtype=np.float32) / float(fs_raw)
            x16_mut[0, split_w * 10000 :] += (1e4 * np.sin(2.0 * math.pi * 10.0 * t_g)).astype(np.float32)
            off_arms_m, g_off_ec_m, pr_q_m, ps_q_m = _run_offline_isolated_from_raw(x16_mut, split_w, wst, det_nl_clf, det_nl_mu, det_nl_sd, bundle_dev4, device)
            gal_delta = float(np.max(np.abs(g_off_ec - g_off_ec_m)))
            assert gal_delta > 100.0, f"Gallery mutation failed to perturb gallery: {gal_delta}"
            q_diff_max = float(max(
                np.max(np.abs(pr_q_off - pr_q_m)),
                np.max(np.abs(ps_q_off - ps_q_m)),
                *(np.max(np.abs(off_arms[a] - off_arms_m[a])) for a in OFF_ARMS),
            ))
            assert q_diff_max == 0.0, f"Gallery isolation FAILED: diff={q_diff_max}"
            unit_tests["gallery_mutation_delta_uv"] = round(gal_delta, 2)
            unit_tests["gallery_isolation_max_abs_diff"] = q_diff_max

        # Path B: End-to-end window-end causal online stream directly from RAW first-half 2500 Hz samples!
        cau_out = run_window_end_causal_stream_from_raw(x16_raw[:, : split_w * 10000], fs_raw, det_nl_clf, det_nl_mu, det_nl_sd, bundle_dev4, device)
        g_cau_ec = _preprocess_stream_strictly_causal(x16_raw[:, split_w * 10000 :], fs_raw)[wst[split_w:] == 0]

        # REAL End-to-End Future-Causality Unit Test from RAW 2500 Hz input on subject 0 (10 Hz in-band 1e4 uV sine into ch 0 after window t0_w)!
        if n_used == 0:
            t0_w = split_w // 2
            x16_pert = x16_raw[:, : split_w * 10000].copy()
            n_f_samps = x16_pert.shape[1] - (t0_w + 1) * 10000
            t_f = np.arange(n_f_samps, dtype=np.float32) / float(fs_raw)
            x16_pert[0, (t0_w + 1) * 10000 :] += (1e4 * np.sin(2.0 * math.pi * 10.0 * t_f)).astype(np.float32)
            cau_pert = run_window_end_causal_stream_from_raw(x16_pert, fs_raw, det_nl_clf, det_nl_mu, det_nl_sd, bundle_dev4, device)
            fut_delta = float(np.max(np.abs(cau_out["wins_q"][t0_w + 1 :] - cau_pert["wins_q"][t0_w + 1 :])))
            assert fut_delta > 100.0, f"Future perturbation failed: {fut_delta}"
            prefix_diff = float(max(
                np.max(np.abs(cau_out["p_raw"][: t0_w + 1] - cau_pert["p_raw"][: t0_w + 1])),
                np.max(np.abs(cau_out["p_sm"][: t0_w + 1] - cau_pert["p_sm"][: t0_w + 1])),
                *(np.max(np.abs(cau_out[a][: t0_w + 1] - cau_pert[a][: t0_w + 1])) for a in CAU_ARMS),
            ))
            assert prefix_diff == 0.0, f"End-to-end causality FAILED: diff={prefix_diff}"
            unit_tests["future_raw_perturbation_delta_uv"] = round(fut_delta, 2)
            unit_tests["end_to_end_future_causality_max_abs_diff"] = prefix_diff

        m_qp = (wst[:split_w] == 0) | (wst[:split_w] == 1)
        q_st_pure = wst[:split_w][m_qp]
        cau_arms_scored = {a: cau_out[a][m_qp] for a in CAU_ARMS}

        def _score_into(acc, wave_map, gal_ec):
            cov_g = s14.compute_spd_covariances(gal_ec[None], np.array([len(gal_ec)], dtype=np.int32), shrink=0.05)
            log_g = s14._spd_log(cov_g[0]).reshape(-1)
            log_gn = s14._spd_log(s24._trace_norm_covs(cov_g)[0]).reshape(-1)
            tr_g = float(np.trace(cov_g[0]))
            sel_g = np.linspace(0, len(gal_ec) - 1, min(12, len(gal_ec)), dtype=int)
            fg = s25b.encode_8_backbones_all_windows(gal_ec[sel_g][None], np.array([len(sel_g)], dtype=np.int32), spd_ref_nl, fm_args, max_ep=len(sel_g))
            for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
                acc["gal_feats"][bb].append(fg[bb][0])
            acc["gal_waves"].append(gal_ec[: min(24, len(gal_ec))])
            m_ec_s, m_eo_s = (q_st_pure == 0), (q_st_pure == 1)
            for a, wa in wave_map.items():
                cov_a = s14.compute_spd_covariances(wa[None], np.array([len(wa)], dtype=np.int32), shrink=0.05)
                acc["spd"][a].append(float(np.linalg.norm(s14._spd_log(cov_a[0]).reshape(-1) - log_g)))
                acc["spdn"][a].append(float(np.linalg.norm(s14._spd_log(s24._trace_norm_covs(cov_a)[0]).reshape(-1) - log_gn)))
                da_r, da_n = compute_paired_airm(cov_a, cov_g)
                acc["airm"][a].append(float(da_r[0])); acc["airmn"][a].append(float(da_n[0]))
                acc["tr"][a].append(float(np.trace(cov_a[0]) / max(tr_g, 1e-12)))
                cov_aec = s14.compute_spd_covariances(wa[m_ec_s][None], np.array([int(m_ec_s.sum())], dtype=np.int32), shrink=0.05)
                cov_aeo = s14.compute_spd_covariances(wa[m_eo_s][None], np.array([int(m_eo_s.sum())], dtype=np.int32), shrink=0.05)
                acc["spdn_ec"][a].append(float(np.linalg.norm(s14._spd_log(s24._trace_norm_covs(cov_aec)[0]).reshape(-1) - log_gn)))
                acc["spdn_eo"][a].append(float(np.linalg.norm(s14._spd_log(s24._trace_norm_covs(cov_aeo)[0]).reshape(-1) - log_gn)))
                sel_q = np.linspace(0, len(wa) - 1, min(12, len(wa)), dtype=int)
                fq = s25b.encode_8_backbones_all_windows(wa[sel_q][None], np.array([len(sel_q)], dtype=np.int32), spd_ref_nl, fm_args, max_ep=len(sel_q))
                for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
                    acc["feats"][a][bb].append(fq[bb][0])
                acc["q_waves"][a].append(wa[: min(24, len(wa))])

        _score_into(acc_off, off_arms, g_off_ec)
        _score_into(acc_cau, cau_arms_scored, g_cau_ec)
        n_used += 1

    def _summarize_acc(arms_t, raw_k, acc) -> Dict[str, Any]:
        sub_ids = np.arange(n_used, dtype=int)
        X_gal = np.zeros((n_used, 24, 16, 800), dtype=np.float32)
        L_gal = np.array([len(x) for x in acc["gal_waves"]], dtype=np.int32)
        for i, arr in enumerate(acc["gal_waves"]):
            X_gal[i, : len(arr)] = arr
        out, fdr_keys, fdr_p = {}, [], []
        for a in arms_t:
            Xa = np.zeros((n_used, 24, 16, 800), dtype=np.float32)
            La = np.array([len(x) for x in acc["q_waves"][a]], dtype=np.int32)
            for i, arr in enumerate(acc["q_waves"][a]):
                Xa[i, : len(arr)] = arr
            np_m = s24.compute_individual_neurophys_r(Xa, La, X_gal, L_gal)
            bt_spdn = None if a == raw_k else safe_paired_boot_diff(np.array(acc["spdn"][a]), np.array(acc["spdn"][raw_k]), n_boot=n_boot, seed=SEED + 2701)
            bt_airmn = None if a == raw_k else safe_paired_boot_diff(np.array(acc["airmn"][a]), np.array(acc["airmn"][raw_k]), n_boot=n_boot, seed=SEED + 2702)
            if bt_spdn is not None:
                fdr_keys.append((a, "delta_spd_norm_vs_raw")); fdr_p.append(bt_spdn["p_boot"])
                fdr_keys.append((a, "delta_airm_norm_vs_raw")); fdr_p.append(bt_airmn["p_boot"])
            id_8 = {bb: id_retrieval_with_keys(np.stack(acc["feats"][a][bb], axis=0), np.stack(acc["gal_feats"][bb], axis=0), sub_ids, sub_ids)["top1"] for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
            out[a] = {
                "mixed_spd_raw_mean": round(float(np.mean(acc["spd"][a])), 4),
                "mixed_spd_norm_mean": round(float(np.mean(acc["spdn"][a])), 4),
                "mixed_airm_raw_mean": round(float(np.mean(acc["airm"][a])), 4),
                "mixed_airm_norm_mean": round(float(np.mean(acc["airmn"][a])), 4),
                "trace_ratio_query_to_ref_median": round(float(np.median(acc["tr"][a])), 4),
                "delta_spd_norm_vs_raw": bt_spdn, "delta_airm_norm_vs_raw": bt_airmn,
                "true_ec_spd_norm_mean": round(float(np.mean(acc["spdn_ec"][a])), 4),
                "true_eo_spd_norm_mean": round(float(np.mean(acc["spdn_eo"][a])), 4),
                "neurophys_vs_future_ec": np_m,
                "cross_half_id_top1_8feat": id_8,
            }
        if fdr_p:
            for (a, fld), qv in zip(fdr_keys, safe_bh_fdr(fdr_p)):
                out[a][fld]["q_fdr"] = round(float(qv), 6)
        return out

    def _summarize_sw(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n_tot = len(recs)
        already = [r for r in recs if r["already_target_before_switch"]]
        pre_ok = [r for r in recs if r["pre_correct"]]
        det_pre = [r["det_sec"] for r in pre_ok if r["det_sec"] is not None]
        cens_pre = [r["det_sec"] if r["det_sec"] is not None else r["follow_sec"] for r in pre_ok]
        return {
            "n_total_adjacent_vmrk_switches": int(n_tot),
            "already_target_before_switch_pct": round(100.0 * len(already) / max(1, n_tot), 2),
            "n_pre_switch_correct": int(len(pre_ok)),
            "pre_switch_correct_pct": round(100.0 * len(pre_ok) / max(1, n_tot), 2),
            "detected_within_block_of_pre_correct_pct": round(100.0 * len(det_pre) / max(1, len(pre_ok)), 2),
            "marker_to_win_end_median_sec_pre_correct_right_censored": round(float(np.median(cens_pre)), 2) if cens_pre else None,
            "marker_to_win_end_median_sec_pre_correct_detected": round(float(np.median(det_pre)), 2) if det_pre else None,
            "marker_to_win_end_mean_sec_pre_correct_detected": round(float(np.mean(det_pre)), 2) if det_pre else None,
            "median_followup_horizon_sec": round(float(np.median([r["follow_sec"] for r in recs])), 2) if recs else None,
        }

    return {
        "protocol_design": "raw_2500hz_chronological_midpoint_split (first-half query vs second-half future EC gallery; window-end causal online output)",
        "eval_tier_detector": "zero_shot_lemon_excluded_3cohort_loco",
        "eval_tier_editing_arms": "in_sample_dev4_frozen_editor_on_strictly_raw_isolated_chronological_halves",
        "n_subjects": int(n_used),
        "unit_tests_asserted_zero": unit_tests,
        "detector_strictly_causal_sosfilt": {
            "raw_4s": s16.eval_detector_preds(np.concatenate(y_det_cau), np.concatenate(pr_cau_all)),
            "causal_3win": s16.eval_detector_preds(np.concatenate(y_det_cau), np.concatenate(ps_cau_all)),
        },
        "true_vmrk_marker_to_win_end_latency_causal": {k: _summarize_sw(v) for k, v in sw_records.items()},
        "offline_raw_isolated_arms": _summarize_acc(OFF_ARMS, "Raw_Query_Stream", acc_off),
        "window_end_causal_online_arms": _summarize_acc(CAU_ARMS, "Causal_Raw_Query", acc_cau),
    }


# =============================================================================
# 3. Block 2: Clinical Strict Inner-Fold Standardization Re-Run (8 Feature Backbones)
# =============================================================================

def eval_5fold_strict_inner_8feat(
    y: np.ndarray, groups: np.ndarray | None,
    F_target_state: Dict[str, np.ndarray],
    F_arms: Dict[str, Dict[str, np.ndarray]],
    F_src_target: Dict[str, np.ndarray],
    F_src_mismatched: Dict[str, np.ndarray],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    n_boot: int, seed: int,
) -> Dict[str, Any]:
    """Strictly leak-free inner-fold scaling & guaranteed person-grouped Mixed_Retrain across all 8 feature backbones."""
    y = np.asarray(y, dtype=int)
    arms_order = list(F_arms.keys())
    out: Dict[str, Any] = {}
    for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
        X_tgt = F_target_state[bb]
        X_raw = F_arms["Raw_Mismatched"][bb]
        shift_ms = np.mean(F_src_target[bb], axis=0) - np.mean(F_src_mismatched[bb], axis=0)
        cb_params = s20b.fit_combat_patched(F_src_target[bb], F_src_mismatched[bb])
        X_cb_all = s20b.apply_combat_patched(X_raw, cb_params)
        X_ms_all = X_raw + shift_ms[None, :]

        oof: Dict[str, np.ndarray] = {k: np.zeros(len(y), dtype=np.float64) for k in ("Oracle_Target", *arms_order, "ComBat_Patched", "Feat_MeanShift", "Mixed_Retrain")}
        for fi, (tr, te) in enumerate(folds):
            g_tr = None if groups is None else groups[tr]
            clf_t, mu_t, sd_t = fit_binary_logreg_cv_strict_inner(X_tgt[tr], y[tr], seed + fi, g_tr)
            oof["Oracle_Target"][te] = s24.pred_binary_logreg(clf_t, mu_t, sd_t, X_tgt[te])
            for a in arms_order:
                oof[a][te] = s24.pred_binary_logreg(clf_t, mu_t, sd_t, F_arms[a][bb][te])
            oof["ComBat_Patched"][te] = s24.pred_binary_logreg(clf_t, mu_t, sd_t, X_cb_all[te])
            oof["Feat_MeanShift"][te] = s24.pred_binary_logreg(clf_t, mu_t, sd_t, X_ms_all[te])
            # Always keep EC & EO copies of the SAME person in identical inner folds (fixes Astra Major M4!)
            X_mix_tr = np.concatenate([X_tgt[tr], X_raw[tr]], axis=0)
            y_mix_tr = np.concatenate([y[tr], y[tr]], axis=0)
            g_base = tr if groups is None else groups[tr]
            g_mix_tr = np.concatenate([g_base, g_base], axis=0)
            clf_m, mu_m, sd_m = fit_binary_logreg_cv_strict_inner(X_mix_tr, y_mix_tr, seed + 100 + fi, g_mix_tr)
            oof["Mixed_Retrain"][te] = s24.pred_binary_logreg(clf_m, mu_m, sd_m, X_raw[te])

        arms_res = {k: {"auroc": round(float(roc_auc_score(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4)} for k, p in oof.items()}
        comp_names = ("Raw_Mismatched", "FastICA_EOG", "ASR", "Despike_Only", "Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM", "ComBat_Patched", "Feat_MeanShift")
        bt_res = {comp: s24.paired_boot_clf_auc_brier(y, oof["WaveEdit_ZS"], oof[comp], groups=groups, n_boot=n_boot, seed=seed + 500) for comp in comp_names}
        out[bb] = {"arms": arms_res, "boot_vs_waveedit_zs": bt_res}
    return out


# =============================================================================
# 4. Block 3 & 4 Helpers: Zero-Noise sCFM, Identifiable IAF, Exact PsyEEG Stratification
# =============================================================================

@torch.no_grad()
def apply_standalone_cfm_deterministic(
    model: s24.StandaloneSTFTCFM, X_ep: np.ndarray, lengths: np.ndarray, device: torch.device,
    hi_only_050: bool = False, n_steps: int = 8,
) -> np.ndarray:
    model.eval()
    win64 = torch.hann_window(64, device=device)
    N, _, C, T = X_ep.shape
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    for i in range(N):
        L = int(lengths[i])
        if L <= 0:
            continue
        x = X_ep[i, :L].astype(np.float32)
        x = x - np.mean(x, axis=1, keepdims=True)
        xb = torch.from_numpy(x).to(device)
        S, M0 = s24._stft_logmag_15(xb, win64)
        u0 = M0 - M0.mean(dim=(1, 2), keepdim=True)
        u = u0.clone()
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0_v = torch.full((L, 1), s * dt, device=device)
            tm_v = torch.full((L, 1), (s + 0.5) * dt, device=device)
            v0 = model(u, t0_v, u0)
            vm = model(u + 0.5 * dt * v0, tm_v, u0)
            u = u + dt * vm
        delta = torch.clamp(u - u0, -2.5, 2.5).reshape(L, C, 15, -1)
        if hi_only_050:
            delta[:, :, :4, :] = 0.0
            delta[:, :, 4:, :] = 0.50 * delta[:, :, 4:, :]
        S_mod = S.clone()
        S_mod[:, :, 1:16, :] = S[:, :, 1:16, :] * torch.exp(delta)
        y = torch.istft(S_mod.reshape(L * C, 33, -1), n_fft=64, hop_length=16, win_length=64, window=win64, length=T).reshape(L, C, T)
        y = y - y.mean(dim=1, keepdim=True)
        X_out[i, :L] = y.cpu().numpy().astype(np.float32)
    return X_out


def extract_iaf_peak_per_subject(X: np.ndarray, L: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(L)
    iaf = np.full(N, np.nan, dtype=np.float64)
    pk = np.full(N, np.nan, dtype=np.float64)
    ident = np.zeros(N, dtype=bool)
    for i in range(N):
        li = int(L[i])
        if li <= 0:
            continue
        x = X[i, :li].astype(np.float64)
        x = x - np.mean(x, axis=1, keepdims=True)
        freqs, psd = signal.welch(x, fs=FS, nperseg=400, noverlap=200, axis=-1)
        psd_m = np.mean(psd, axis=0)
        log_o = 10.0 * np.log10(np.mean(psd_m[[8, 9]], axis=0) + 1e-12)
        bg_m = ((freqs >= 2.0) & (freqs <= 6.0)) | ((freqs >= 16.0) & (freqs <= 35.0))
        slope, intercept = np.polyfit(np.log10(freqs[bg_m]), log_o[bg_m], 1)
        a_m = (freqs >= 7.0) & (freqs <= 14.0)
        detr = log_o[a_m] - (slope * np.log10(freqs[a_m]) + intercept)
        best_k = int(np.argmax(detr))
        f_pk, p_db = float(freqs[a_m][best_k]), float(detr[best_k])
        iaf[i], pk[i] = f_pk, p_db
        ident[i] = bool((p_db > 1.0) and (7.25 <= f_pk <= 13.75))
    return iaf, pk, ident


def sample_psyeeg_exact_strata(
    rows: List[Dict[str, str]], n_target: int, seed: int
) -> Tuple[List[Dict[str, str]], Dict[str, int], Dict[str, int]]:
    """
    Exact stratified sampling without tail truncation:
      - Verifies every row has non-empty unique `patient_id` BEFORE sampling
      - Includes all HC (census stratum when n_target >= 200) and allocates remaining slots via largest-remainder
        so `sum(n_h) == n_target` EXACTLY, then draws uniformly without replacement inside each stratum!
    """
    pids = [r.get("patient_id", "").strip() for r in rows]
    assert all(len(p) > 0 for p in pids) and len(set(pids)) == len(pids), "Non-unique or empty patient_id in PsyEEG index!"
    rng = np.random.default_rng(seed)

    def _skey(r: Dict[str, str]) -> str:
        sc = r.get("source_cohorts", "").strip()
        return sc if sc in ("焦虑", "精分", "抑郁", "双相", "强迫", "HC") else ("UNLABELED" if not sc else "OTHER")

    buckets: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        buckets[_skey(r)].append(r)
    pop_counts = {k: len(v) for k, v in buckets.items()}
    n_target = min(n_target, len(rows))

    alloc: Dict[str, int] = {}
    rem = n_target
    if "HC" in buckets and n_target >= 200 and len(buckets["HC"]) < n_target:
        alloc["HC"] = len(buckets["HC"])
        rem -= alloc["HC"]
        other_keys = sorted(k for k in buckets if k != "HC")
    else:
        other_keys = sorted(buckets.keys())

    other_tot = sum(len(buckets[k]) for k in other_keys)
    exact = {k: rem * (len(buckets[k]) / max(1, other_tot)) for k in other_keys}
    for k in other_keys:
        alloc[k] = min(len(buckets[k]), int(math.floor(exact[k])))
    left = n_target - sum(alloc.values())
    for k in sorted(other_keys, key=lambda kk: -(exact[kk] - math.floor(exact[kk]))):
        if left <= 0:
            break
        if alloc[k] < len(buckets[k]):
            alloc[k] += 1
            left -= 1
    assert sum(alloc.values()) == n_target

    selected: List[Dict[str, str]] = []
    for k in sorted(alloc.keys()):
        b = buckets[k]
        idx = rng.choice(len(b), size=alloc[k], replace=False)
        selected.extend([b[i] for i in sorted(idx.tolist())])
    return selected, pop_counts, alloc


# =============================================================================
# 5. Block 5: Constructively Incremental Nested Proportional Person Sampler
# =============================================================================

def build_constructively_nested_proportional_splits(
    c_s: np.ndarray, pid_s: np.ndarray, targets: List[int], seed: int
) -> Dict[int, Dict[str, Any]]:
    """
    Constructs strictly nested, cohort-proportional person-isolated subsamples by incremental largest-remainder
    allocation from each previous scale (`S_k ⊂ S_{k+1}` by construction!), enforcing exact `len(unique(pid)) == N_target`.
    """
    rng = np.random.default_rng(seed)
    cohs = sorted(set(c_s.tolist()))
    coh_upids = {c: rng.permutation(np.unique(pid_s[c_s == c])) for c in cohs}
    tot_unique = sum(len(v) for v in coh_upids.values())
    assert tot_unique == len(np.unique(pid_s)), "Person IDs must not span multiple cohorts!"
    assert all(len(v) >= 2 for v in coh_upids.values()), "Every cohort needs >=2 unique persons!"
    targets_s = sorted(targets)
    assert len(set(targets_s)) == len(targets_s), f"Duplicate scale targets: {targets_s}"
    assert targets_s[0] >= 2 * len(cohs) and targets_s[-1] <= tot_unique, f"Invalid scale targets {targets_s} for tot={tot_unique}"

    # Start with minimum 2 per cohort, then incrementally add `n_tgt - cur_tot` proportionally to remaining capacity!
    cur_alloc = {c: 2 for c in cohs}
    out: Dict[int, Dict[str, Any]] = {}
    prev_pids: set = set()
    for n_tgt in targets_s:
        if n_tgt == tot_unique:
            cur_alloc = {c: len(coh_upids[c]) for c in cohs}
        else:
            delta = n_tgt - sum(cur_alloc.values())
            assert delta >= 0
            if delta > 0:
                rem_caps = {c: len(coh_upids[c]) - cur_alloc[c] for c in cohs}
                cap_sum = sum(rem_caps.values())
                exact = {c: delta * (rem_caps[c] / cap_sum) for c in cohs}
                add = {c: min(rem_caps[c], int(math.floor(exact[c]))) for c in cohs}
                left = delta - sum(add.values())
                for c in sorted(cohs, key=lambda cc: -(exact[cc] - math.floor(exact[cc]))):
                    if left <= 0:
                        break
                    if add[c] < rem_caps[c]:
                        add[c] += 1
                        left -= 1
                for c in cohs:
                    cur_alloc[c] += add[c]
        assert sum(cur_alloc.values()) == n_tgt
        chosen_pids = set()
        for c in cohs:
            chosen_pids.update(coh_upids[c][: cur_alloc[c]].tolist())
        assert prev_pids.issubset(chosen_pids), "Nesting invariant violated!"
        idx = np.array([i for i, p in enumerate(pid_s.tolist()) if p in chosen_pids], dtype=int)
        assert len(np.unique(pid_s[idx])) == n_tgt
        out[n_tgt] = {"idx": idx, "n_unique_persons": int(n_tgt), "per_cohort_persons": dict(cur_alloc)}
        prev_pids = chosen_pids
    return out


# =============================================================================
# 6. Main Orchestrator
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-psyeeg", type=int, default=1000)
    parser.add_argument("--max-win", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu_only"

    n_boot = 200 if args.smoke else 2000
    n_lemon = 4 if args.smoke else 40
    n_psyeeg = 40 if args.smoke else args.n_psyeeg
    max_win = 6 if args.smoke else args.max_win
    ep_cnn = 4 if args.smoke else 35
    ep_we = 2 if args.smoke else 12
    ep_cfm = 2 if args.smoke else 20
    ep_mlp = 10 if args.smoke else 120
    n_lat_cpu = 4 if args.smoke else 40
    n_lat_gpu = 6 if args.smoke else 50

    print(f"=== Step 27 Plan B Astra Remediation (smoke={args.smoke}, device={device} [{gpu_name}]) ===", flush=True)

    # -------------------------------------------------------------------------
    # BLOCK 0: Hard Checkpoint SHA-256 Enforcement + Cross-File Key Assertions
    # -------------------------------------------------------------------------
    dev4_ckpt_p = CKPT_DIR / "waveedit_v3_dev4_locked.pt"
    src3_ckpt_p = CKPT_DIR / "waveedit_v3_3src_loco_locked.pt"
    assert dev4_ckpt_p.exists() and src3_ckpt_p.exists(), "Locked checkpoints missing!"
    dev4_sha = s24e.sha256_file(dev4_ckpt_p)
    src3_sha = s24e.sha256_file(src3_ckpt_p)
    assert dev4_sha[:16] == EXPECTED_DEV4_SHA16, f"DEV4 SHA mismatch: {dev4_sha[:16]} != {EXPECTED_DEV4_SHA16}"
    assert src3_sha[:16] == EXPECTED_3SRC_SHA16, f"3SRC SHA mismatch: {src3_sha[:16]} != {EXPECTED_3SRC_SHA16}"
    bundle_dev4 = s24e.load_waveedit_v3_checkpoint(dev4_ckpt_p, device)
    bundle_3src = s24e.load_waveedit_v3_checkpoint(src3_ckpt_p, device)
    print(f"  [Block 0] Verified frozen checkpoints: DEV4={dev4_sha[:16]}, 3SRC={src3_sha[:16]} (weights_only=True)", flush=True)

    # Load frozen 5 FMs (exact `_ch16` APIs!)
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
        assert not m_fm.training
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, age_dev, pid_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64), d4["anon_person_id"].astype(int)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)

    # Explicit cross-file `(cohort, pid)` element-wise alignment assertions + bundle `pid_src` alignment!
    assert "dev4_cohort_code" in e5 and "dev4_anon_person_id" in e5
    assert np.array_equal(c_dev, e5["dev4_cohort_code"].astype(str)), "DEV4 cohort_code mismatch vs EXT5!"
    assert np.array_equal(pid_dev, e5["dev4_anon_person_id"].astype(int)), "DEV4 anon_person_id mismatch vs EXT5!"
    c_ext, age_ext, pid_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64), e5["anon_person_id"].astype(int)
    assert len(set(zip(c_ext.tolist(), pid_ext.tolist()))) == len(c_ext), "Duplicate (cohort, pid) in EXT5!"
    assert len(set(pid_dev.tolist()) & set(pid_ext.tolist())) == 0, "Person overlap DEV4 vs EXT5!"

    ok_dev = bundle_dev4["ok_mask"]
    ok_idx = np.where(ok_dev)[0]
    m_3src = c_dev != "tdbrain"
    ok_3src_idx = np.where(m_3src)[0][bundle_3src["ok_mask"]]
    assert np.array_equal(pid_dev[ok_idx], bundle_dev4["pid_src"]), "DEV4 ok_mask pid mismatch vs bundle pid_src!"
    assert np.array_equal(pid_dev[ok_3src_idx], bundle_3src["pid_src"]), "3SRC ok_mask pid mismatch vs bundle pid_src!"
    assert len(set(pid_dev[ok_3src_idx].tolist()) & set(pid_dev[~m_3src].tolist())) == 0

    osf = s25a.extract_osf_f6pw3_paired_waveforms()
    assert len(set(osf["pids_all"].tolist()) & set(pid_dev.tolist())) == 0
    assert len(set(osf["pids_all"].tolist()) & set(pid_ext.tolist())) == 0
    v0 = osf["v0_idx"]
    X_ec_osf, L_ec_osf = s24.apply_car(osf["X_ec_all"][v0], osf["L_ec_all"][v0]), osf["L_ec_all"][v0]
    X_eo_osf, L_eo_osf = s24.apply_car(osf["X_eo_all"][v0], osf["L_eo_all"][v0]), osf["L_eo_all"][v0]
    pid_osf_v0 = osf["pids_all"][v0]
    assert len(np.unique(pid_osf_v0)) == len(v0)

    if args.smoke:
        ok_idx = ok_idx[s7.subset_for_smoke(c_dev[ok_idx], 24)]
        ok_3src_idx = ok_3src_idx[s7.subset_for_smoke(c_dev[ok_3src_idx], 20)]

    X_ec_s, X_eo_s = s24.apply_car(X_ec_dev[ok_idx], lec_dev[ok_idx]), s24.apply_car(X_eo_dev[ok_idx], leo_dev[ok_idx])
    lec_s, leo_s, c_s, age_s, pid_s = lec_dev[ok_idx], leo_dev[ok_idx], c_dev[ok_idx], age_dev[ok_idx], pid_dev[ok_idx]

    X_eo_ext_precar = e5["X_eo_sub8"].copy()
    X_ec_ext_precar = e5["X_ec_sub8"].copy()
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)
    if args.smoke:
        ke = s7.subset_for_smoke(c_ext, 8)
        c_ext, age_ext, pid_ext = c_ext[ke], age_ext[ke], pid_ext[ke]
        X_ec_ext_precar, X_eo_ext_precar = X_ec_ext_precar[ke], X_eo_ext_precar[ke]
        lec_ext, leo_ext = lec_ext[ke], leo_ext[ke]
    X_ec_ext = s24.apply_car(X_ec_ext_precar, lec_ext)
    X_eo_ext = s24.apply_car(X_eo_ext_precar, leo_ext)

    cross_file_integrity = {
        "dev4_ckpt_sha256_verified": True, "3src_ckpt_sha256_verified": True,
        "dev4_ext5_companion_keys_exact_match": True, "bundle_pid_src_exact_match": True,
        "dev4_vs_ext5_person_overlap": 0, "dev4_vs_osf_person_overlap": 0,
        "ext5_vs_osf_person_overlap": 0, "3src_vs_tdbrain_person_overlap": 0,
        "ext5_unique_cohort_pid_rows": int(len(c_ext)), "osf_v0_unique_persons": int(len(v0)),
    }
    print("  [Block 0] Running exact production-chain band-energy, scale-equivariance & fresh-reload round-trip...", flush=True)
    block0_physics = run_block0_frozen_physics_and_repro(X_eo_ext, leo_ext, X_ec_ext, lec_ext, bundle_dev4, dev4_ckpt_p, src3_ckpt_p, device)
    block0_physics["cross_file_integrity"] = cross_file_integrity

    # Shared DEV4 EC SPD ref, 8 feature backbones, 8 Brain-Age Ridge heads, 2 DEV4 EC CNNs, and DEV4 detector
    cov_ec_s = s14.compute_spd_covariances(X_ec_s, lec_s, shrink=0.05)
    cov_eo_s = s14.compute_spd_covariances(X_eo_s, leo_s, shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_s)
    spd_mean_eo_dev = s14.riemannian_mean(cov_eo_s)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_s[i]) for i in range(len(cov_ec_s))], axis=0).reshape(len(cov_ec_s), -1)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(s24._trace_norm_covs(cov_ec_s)[i]) for i in range(len(cov_ec_s))], axis=0).reshape(len(cov_ec_s), -1)

    F_ec_s = s24.encode_8_feature_backbones(X_ec_s, lec_s, spd_ref_dev, fm_args)
    F_eo_s = s24.encode_8_feature_backbones(X_eo_s, leo_s, spd_ref_dev, fm_args)
    age_heads_8 = {bb: s7.fit_ridge_loco_cv(F_ec_s[bb], age_s, c_s, equal_cohort=False) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
    cnn_age_models = {
        arch: s24c.train_cnn_unified(arch, X_ec_s, lec_s, age_s, "reg", device, epochs=ep_cnn, seed=SEED, groups_tr=pid_s)
        for arch in s24.CNNS
    }

    ep_w, y_w, c_w, _ = s16.flatten_windows(X_ec_s, lec_s, X_eo_s, leo_s, c_s)
    F_det_dev = s16.extract_window_detector_features(ep_w)
    det_mu, det_sd = np.mean(F_det_dev, axis=0), np.maximum(np.std(F_det_dev, axis=0), 1e-6)
    det_clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED)
    det_clf.fit(np.nan_to_num((F_det_dev - det_mu) / det_sd), y_w)

    # -------------------------------------------------------------------------
    # BLOCK 1: Strictly Raw-Split Reference-Isolated & Window-End Causal LEMON Streams
    # -------------------------------------------------------------------------
    print(f"\n[Block 1] LEMON 16-min Raw-Split Chronological First-Half vs Future-EC Gallery (N_max={n_lemon})...", flush=True)
    m_nolemon = c_s != "lemon"
    ep_nl, y_nl, _, _ = s16.flatten_windows(X_ec_s[m_nolemon], lec_s[m_nolemon], X_eo_s[m_nolemon], leo_s[m_nolemon], c_s[m_nolemon])
    F_det_nl = s16.extract_window_detector_features(ep_nl)
    det_nl_mu, det_nl_sd = np.mean(F_det_nl, axis=0), np.maximum(np.std(F_det_nl, axis=0), 1e-6)
    det_nl_clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED)
    det_nl_clf.fit(np.nan_to_num((F_det_nl - det_nl_mu) / det_nl_sd), y_nl)
    spd_ref_nl = s14.riemannian_mean(s14.compute_spd_covariances(X_ec_s[m_nolemon], lec_s[m_nolemon], shrink=0.05))
    block1_lemon = run_block1_lemon_clean_and_causal(det_nl_clf, det_nl_mu, det_nl_sd, spd_ref_nl, bundle_dev4, fm_args, device, max_subs=n_lemon, n_boot=n_boot)
    print(f"  [Block 1] LEMON done: N={block1_lemon['n_subjects']}, unit_tests={block1_lemon['unit_tests_asserted_zero']}", flush=True)

    # -------------------------------------------------------------------------
    # BLOCK 2: Clinical Strict Inner-Fold Standardization Re-Run (8 Feature Backbones)
    # -------------------------------------------------------------------------
    print("\n[Block 2] Clinical Strict Inner-Fold CV Re-Run (8 Feature Backbones × 11 Main Tasks + Isolated osf v0)...", flush=True)
    X_ec_3, X_eo_3 = s24.apply_car(X_ec_dev[ok_3src_idx], lec_dev[ok_3src_idx]), s24.apply_car(X_eo_dev[ok_3src_idx], leo_dev[ok_3src_idx])
    lec_3, leo_3 = lec_dev[ok_3src_idx], leo_dev[ok_3src_idx]
    spd_ref_3 = s14.riemannian_mean(s14.compute_spd_covariances(X_ec_3, lec_3, shrink=0.05))
    F_3_ec = s24.encode_8_feature_backbones(X_ec_3, lec_3, spd_ref_3, fm_args)
    F_3_eo = s24.encode_8_feature_backbones(X_eo_3, leo_3, spd_ref_3, fm_args)

    def _make_folds(y_arr: np.ndarray, g_arr: np.ndarray | None, seed_f: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        if g_arr is not None and len(np.unique(g_arr)) >= 5:
            return list(GroupKFold(n_splits=5).split(np.zeros(len(y_arr)), y_arr, g_arr))
        return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_f).split(np.zeros(len(y_arr)), y_arr))

    def _extract_paired_verified(cohort: str, c_neg: str, c_pos: str) -> Dict[str, Any]:
        """Strictly uses 4-tuple `(apid, vis, cond, eye)` for BOTH duplicate checks AND within-visit EC/EO pairing!"""
        ez = np.load(s13.SUPP_CACHE / "eegpt_supplement.npz", allow_pickle=True)
        ec_c, ec_p, ec_v, ec_e, ec_cd, ec_n = ez["cohort_code"].astype(str), ez["anon_person_id"], ez["visit_idx"], ez["eye_state"].astype(str), ez["cond_code"].astype(str), ez["n_ep"]
        cache_rows = [(int(ec_p[i]), int(ec_v[i]), ec_e[i], ec_cd[i], int(ec_n[i])) for i in range(len(ec_c)) if ec_c[i].lower() == cohort]
        jobs = s13.orbl.build_route_b_jobs(cohorts=(cohort,))
        with Pool(processes=8) as pool:
            loaded = [x for x in pool.imap(s13._worker_load_supp_sub8, list(enumerate(jobs)), chunksize=4) if x is not None]
        assert len(loaded) == len(cache_rows)
        wmap4: Dict[Tuple[int, int, str, str], Dict[str, Any]] = {}
        for rec, (apid, vis, eye, cond, nep) in zip(loaded, cache_rows):
            assert rec["visit_idx"] == vis and rec["eye_state"] == eye and rec["n_ep"] == nep and rec["cond_code"] == cond, "Paired cond_code/visit mismatch!"
            k4_key = (apid, vis, cond, eye)
            assert k4_key not in wmap4, f"Duplicate 4-tuple key {k4_key}!"
            wmap4[k4_key] = rec
        # Group by `(apid, cond)` selecting the earliest visit `vis` that has BOTH EC and EO within the SAME visit!
        by_pc: Dict[Tuple[int, str], Tuple[int, Dict[str, Any], Dict[str, Any]]] = {}
        for (apid, vis, cond, eye), rec in sorted(wmap4.items()):
            if eye == "EC" and (apid, vis, cond, "EO") in wmap4:
                if (apid, cond) not in by_pc:
                    by_pc[(apid, cond)] = (vis, rec, wmap4[(apid, vis, cond, "EO")])
        pids = sorted({p for (p, cd) in by_pc if (p, c_neg) in by_pc and (p, c_pos) in by_pc})
        assert len(pids) >= 10, f"Too few paired persons for {cohort} ({c_neg} vs {c_pos}): {len(pids)}"
        n_rows = len(pids) * 2
        Xec = np.zeros((n_rows, 8, 16, 800), dtype=np.float32); Xeo = np.zeros((n_rows, 8, 16, 800), dtype=np.float32)
        Lec = np.zeros(n_rows, dtype=np.int32); Leo = np.zeros(n_rows, dtype=np.int32)
        y_o = np.zeros(n_rows, dtype=int); g_o = np.zeros(n_rows, dtype=int)
        row = 0
        for p in pids:
            for lv, cd in ((0, c_neg), (1, c_pos)):
                _, re_c, re_o = by_pc[(p, cd)]
                Xec[row, : re_c["k_sub"]] = re_c["sub_ep"]; Xeo[row, : re_o["k_sub"]] = re_o["sub_ep"]
                Lec[row], Leo[row], y_o[row], g_o[row] = re_c["k_sub"], re_o["k_sub"], lv, p
                row += 1
        return {"X_ec": Xec, "X_eo": Xeo, "L_ec": Lec, "L_eo": Leo, "y": y_o, "groups": g_o, "n_persons": len(pids)}

    clin_strict: Dict[str, Any] = {}
    # Z2 Sleep (exact production labels: NORM_SLEEP vs SLEEP_DEP!)
    slp = _extract_paired_verified("ds004902", "NORM_SLEEP", "SLEEP_DEP")
    assert int((slp["y"] == 1).sum()) == slp["n_persons"] and int((slp["y"] == 0).sum()) == slp["n_persons"]
    w_slp, _ = s24e.synth_eo2ec_v3(slp["X_eo"], slp["L_eo"], np.array(["ds004902"] * len(slp["y"])), bundle_dev4, device, site_split_b2=False)
    clin_strict["Z2_ds004902_sleep_eo2ec"] = eval_5fold_strict_inner_8feat(slp["y"], slp["groups"], s24.encode_8_feature_backbones(slp["X_ec"], slp["L_ec"], spd_ref_dev, fm_args), {k: s24.encode_8_feature_backbones(w, slp["L_eo"], spd_ref_dev, fm_args) for k, w in w_slp.items()}, F_ec_s, F_eo_s, _make_folds(slp["y"], slp["groups"], SEED + 201), n_boot, SEED + 201)

    # Z1a PD vs HC (`ds003490`, exact labels PARKINSON vs HC!) & Z1b PD Med (`MED_OFF` vs `MED_ON`)
    m_pd_ext = e5["cohort_code"].astype(str) == "ds003490"
    X_ec_p1, L_ec_p1 = s24.apply_car(e5["X_ec_sub8"][m_pd_ext], e5["len_ec_sub8"][m_pd_ext].astype(int)), e5["len_ec_sub8"][m_pd_ext].astype(int)
    X_eo_p1, L_eo_p1 = s24.apply_car(e5["X_eo_sub8"][m_pd_ext], e5["len_eo_sub8"][m_pd_ext].astype(int)), e5["len_eo_sub8"][m_pd_ext].astype(int)
    lbl_p1 = e5["label_code"][m_pd_ext].astype(str)
    u_p1 = set(lbl_p1.tolist())
    assert u_p1 == {"PARKINSON", "HC"} and int((lbl_p1 == "PARKINSON").sum()) == 25 and int((lbl_p1 == "HC").sum()) == 24, f"Unexpected PD labels: {np.unique(lbl_p1, return_counts=True)}"
    y_p1 = (lbl_p1 == "PARKINSON").astype(int)
    w_p1, _ = s24e.synth_eo2ec_v3(X_eo_p1, L_eo_p1, np.array(["ds003490"] * len(y_p1)), bundle_dev4, device, site_split_b2=False)
    clin_strict["Z1a_ds003490_pd_vs_hc_eo2ec"] = eval_5fold_strict_inner_8feat(y_p1, None, s24.encode_8_feature_backbones(X_ec_p1, L_ec_p1, spd_ref_dev, fm_args), {k: s24.encode_8_feature_backbones(w, L_eo_p1, spd_ref_dev, fm_args) for k, w in w_p1.items()}, F_ec_s, F_eo_s, _make_folds(y_p1, None, SEED + 1101), n_boot, SEED + 1101)

    pm = _extract_paired_verified("ds003490", "MED_OFF", "MED_ON")
    w_pm, _ = s24e.synth_eo2ec_v3(pm["X_eo"], pm["L_eo"], np.array(["ds003490"] * len(pm["y"])), bundle_dev4, device, site_split_b2=False)
    clin_strict["Z1b_ds003490_pd_med_eo2ec"] = eval_5fold_strict_inner_8feat(pm["y"], pm["groups"], s24.encode_8_feature_backbones(pm["X_ec"], pm["L_ec"], spd_ref_dev, fm_args), {k: s24.encode_8_feature_backbones(w, pm["L_eo"], spd_ref_dev, fm_args) for k, w in w_pm.items()}, F_ec_s, F_eo_s, _make_folds(pm["y"], pm["groups"], SEED + 1102), n_boot, SEED + 1102)

    # TDBRAIN tasks (exact control label `"HC"`! Shared outer folds for bidir ADHD & MDD!)
    m_td = c_dev == "tdbrain"
    X_ec_td, X_eo_td = s24.apply_car(X_ec_dev[m_td], lec_dev[m_td]), s24.apply_car(X_eo_dev[m_td], leo_dev[m_td])
    lec_td, leo_td, pid_td, lbl_td = lec_dev[m_td], leo_dev[m_td], pid_dev[m_td], lbl_dev[m_td]
    assert int((lbl_td == "HC").sum()) == 175, f"Unexpected TDBRAIN HC count: {(lbl_td == 'HC').sum()}"
    w_td_fwd, _ = s24e.synth_eo2ec_v3(X_eo_td, leo_td, np.array(["tdbrain"] * len(pid_td)), bundle_3src, device, site_split_b2=False)
    w_td_rev, _ = s24e.synth_ec2eo_v3(X_ec_td, lec_td, bundle_3src, device)
    F_td_ec = s24.encode_8_feature_backbones(X_ec_td, lec_td, spd_ref_3, fm_args)
    F_td_eo = s24.encode_8_feature_backbones(X_eo_td, leo_td, spd_ref_3, fm_args)
    F_td_fwd = {k: s24.encode_8_feature_backbones(w, leo_td, spd_ref_3, fm_args) for k, w in w_td_fwd.items()}
    F_td_rev = {k: s24.encode_8_feature_backbones(w, lec_td, spd_ref_3, fm_args) for k, w in w_td_rev.items()}

    def _sub_f(F_d: Dict[str, np.ndarray], m: np.ndarray) -> Dict[str, np.ndarray]:
        return {bb: arr[m] for bb, arr in F_d.items()}

    # Z4 ADHD (shared folds!)
    m_adhd = np.isin(lbl_td, ["ADHD", "HC"])
    y_adhd = (lbl_td[m_adhd] == "ADHD").astype(int)
    assert int(y_adhd.sum()) > 100 and int((y_adhd == 0).sum()) == 175
    g_adhd = pid_td[m_adhd] if len(np.unique(pid_td[m_adhd])) < len(y_adhd) else None
    folds_adhd = _make_folds(y_adhd, g_adhd, SEED + 301)
    clin_strict["Z4_tdbrain_adhd_eo2ec"] = eval_5fold_strict_inner_8feat(y_adhd, g_adhd, _sub_f(F_td_ec, m_adhd), {k: _sub_f(v, m_adhd) for k, v in F_td_fwd.items()}, F_3_ec, F_3_eo, folds_adhd, n_boot, SEED + 301)
    clin_strict["Z4_tdbrain_adhd_ec2eo"] = eval_5fold_strict_inner_8feat(y_adhd, g_adhd, _sub_f(F_td_eo, m_adhd), {k: _sub_f(v, m_adhd) for k, v in F_td_rev.items()}, F_3_eo, F_3_ec, folds_adhd, n_boot, SEED + 301)

    # Z3a SMC & Z3b ANY_CLINICAL
    m_smc = np.isin(lbl_td, ["SMC", "HC"])
    y_smc = (lbl_td[m_smc] == "SMC").astype(int)
    assert int(y_smc.sum()) == 86 and int((y_smc == 0).sum()) == 175
    g_smc = pid_td[m_smc] if len(np.unique(pid_td[m_smc])) < len(y_smc) else None
    clin_strict["Z3a_tdbrain_smc_eo2ec"] = eval_5fold_strict_inner_8feat(y_smc, g_smc, _sub_f(F_td_ec, m_smc), {k: _sub_f(v, m_smc) for k, v in F_td_fwd.items()}, F_3_ec, F_3_eo, _make_folds(y_smc, g_smc, SEED + 1301), n_boot, SEED + 1301)

    m_any = lbl_td != "UNKNOWN"
    y_any = (lbl_td[m_any] != "HC").astype(int)
    assert int(y_any.sum()) == 857 and int((y_any == 0).sum()) == 175
    g_any = pid_td[m_any] if len(np.unique(pid_td[m_any])) < len(y_any) else None
    clin_strict["Z3b_tdbrain_any_clinical_eo2ec"] = eval_5fold_strict_inner_8feat(y_any, g_any, _sub_f(F_td_ec, m_any), {k: _sub_f(v, m_any) for k, v in F_td_fwd.items()}, F_3_ec, F_3_eo, _make_folds(y_any, g_any, SEED + 1302), n_boot, SEED + 1302)

    # Z5a MDD (shared folds!)
    m_mdd = np.isin(lbl_td, ["MDD", "HC"])
    y_mdd = (lbl_td[m_mdd] == "MDD").astype(int)
    assert int(y_mdd.sum()) == 350 and int((y_mdd == 0).sum()) == 175
    g_mdd = pid_td[m_mdd] if len(np.unique(pid_td[m_mdd])) < len(y_mdd) else None
    folds_mdd = _make_folds(y_mdd, g_mdd, SEED + 1401)
    clin_strict["Z5a_tdbrain_mdd_eo2ec"] = eval_5fold_strict_inner_8feat(y_mdd, g_mdd, _sub_f(F_td_ec, m_mdd), {k: _sub_f(v, m_mdd) for k, v in F_td_fwd.items()}, F_3_ec, F_3_eo, folds_mdd, n_boot, SEED + 1401)
    clin_strict["Z5a_tdbrain_mdd_ec2eo"] = eval_5fold_strict_inner_8feat(y_mdd, g_mdd, _sub_f(F_td_eo, m_mdd), {k: _sub_f(v, m_mdd) for k, v in F_td_rev.items()}, F_3_eo, F_3_ec, folds_mdd, n_boot, SEED + 1401)

    # Z5b osf_f6pw3 Responder: synthesize v0-ONLY strictly from v0 rows (ZERO future visits exposed even to B2!)
    w_osf_v0_f, _ = s24e.synth_eo2ec_v3(X_eo_osf, L_eo_osf, np.array(["osf_f6pw3"] * len(v0)), bundle_dev4, device, site_split_b2=False)
    w_osf_v0_r, _ = s24e.synth_ec2eo_v3(X_ec_osf, L_ec_osf, bundle_dev4, device)
    F_osf_v0_ec = s24.encode_8_feature_backbones(X_ec_osf, L_ec_osf, spd_ref_dev, fm_args)
    F_osf_v0_eo = s24.encode_8_feature_backbones(X_eo_osf, L_eo_osf, spd_ref_dev, fm_args)
    y_ov0 = osf["y_resp_all"][v0].astype(int)
    folds_ov0 = _make_folds(y_ov0, None, SEED + 1205)
    clin_strict["Z5b_osf_v0_baseline_n43_eo2ec"] = eval_5fold_strict_inner_8feat(y_ov0, None, F_osf_v0_ec, {k: s24.encode_8_feature_backbones(w, L_eo_osf, spd_ref_dev, fm_args) for k, w in w_osf_v0_f.items()}, F_ec_s, F_eo_s, folds_ov0, n_boot, SEED + 1205)
    clin_strict["Z5b_osf_v0_baseline_n43_ec2eo"] = eval_5fold_strict_inner_8feat(y_ov0, None, F_osf_v0_eo, {k: s24.encode_8_feature_backbones(w, L_ec_osf, spd_ref_dev, fm_args) for k, w in w_osf_v0_r.items()}, F_eo_s, F_ec_s, folds_ov0, n_boot, SEED + 1205)

    w_osf_f, _ = s24e.synth_eo2ec_v3(osf["X_eo_all"], osf["L_eo_all"], np.array(["osf_f6pw3"] * osf["n_paired_visits"]), bundle_dev4, device, site_split_b2=False)
    w_osf_r, _ = s24e.synth_ec2eo_v3(osf["X_ec_all"], osf["L_ec_all"], bundle_dev4, device)
    y_oall, g_oall = osf["y_resp_all"].astype(int), osf["pids_all"].astype(int)
    folds_oall = _make_folds(y_oall, g_oall, SEED + 1201)
    clin_strict["Z5b_osf_all128_grouped_eo2ec"] = eval_5fold_strict_inner_8feat(y_oall, g_oall, s24.encode_8_feature_backbones(osf["X_ec_all"], osf["L_ec_all"], spd_ref_dev, fm_args), {k: s24.encode_8_feature_backbones(w, osf["L_eo_all"], spd_ref_dev, fm_args) for k, w in w_osf_f.items()}, F_ec_s, F_eo_s, folds_oall, n_boot, SEED + 1201)
    clin_strict["Z5b_osf_all128_grouped_ec2eo"] = eval_5fold_strict_inner_8feat(y_oall, g_oall, s24.encode_8_feature_backbones(osf["X_eo_all"], osf["L_eo_all"], spd_ref_dev, fm_args), {k: s24.encode_8_feature_backbones(w, osf["L_ec_all"], spd_ref_dev, fm_args) for k, w in w_osf_r.items()}, F_eo_s, F_ec_s, folds_oall, n_boot, SEED + 1201)

    main_11_keys = [k for k in clin_strict.keys() if not k.startswith("Z5b_osf_v0_baseline")]
    g_auc_p, g_br_p, g_refs = [], [], []
    for tk in main_11_keys:
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            for comp, bv in clin_strict[tk][bb]["boot_vs_waveedit_zs"].items():
                g_refs.append((tk, bb, comp))
                g_auc_p.append(float(bv["p_auc"])); g_br_p.append(float(bv["p_brier"]))
    q_g_auc, q_g_br = safe_bh_fdr(g_auc_p), safe_bh_fdr(g_br_p)
    auc_w = auc_l = br_w = br_l = 0
    for (tk, bb, comp), qa, qb in zip(g_refs, q_g_auc, q_g_br):
        bv = clin_strict[tk][bb]["boot_vs_waveedit_zs"][comp]
        bv["q_global_880_auc"] = round(qa, 6); bv["q_global_880_brier"] = round(qb, 6)
        if qa < 0.05:
            if bv["delta_auc"] > 0: auc_w += 1
            elif bv["delta_auc"] < 0: auc_l += 1
        if qb < 0.05:
            if bv["delta_brier"] < 0: br_w += 1
            elif bv["delta_brier"] > 0: br_l += 1
    block2_clinical = {
        "n_global_tests_8feat": len(g_refs),
        "global_q05_auc_wins_vs_losses": {"wins": auc_w, "losses": auc_l},
        "global_q05_brier_wins_vs_losses": {"wins": br_w, "losses": br_l},
        "tasks": clin_strict,
    }
    print(f"  [Block 2] Strict inner-fold clinical done: 880-test global q<0.05 AUROC +{auc_w}/-{auc_l}, Brier +{br_w}/-{br_l}", flush=True)

    # -------------------------------------------------------------------------
    # BLOCK 3: Fairness & Mechanism Controls on EXT5 & osf_f6pw3
    # -------------------------------------------------------------------------
    print("\n[Block 3] Running EXT5 & osf_f6pw3 Fairness Controls...", flush=True)
    waves_ext, _ = s24e.synth_eo2ec_v3(X_eo_ext, leo_ext, c_ext, bundle_dev4, device, site_split_b2=False)
    F_ec_ext = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_ext_we = s24.encode_8_feature_backbones(waves_ext["WaveEdit_ZS"], leo_ext, spd_ref_dev, fm_args)
    F_ext_ba = s24.encode_8_feature_backbones(waves_ext["Base_A_Stationary"], leo_ext, spd_ref_dev, fm_args)

    # 3A: Strictly Equal 8-Second (2-Window) Control on `(leo_ext >= 2) & (lec_ext >= 2)` subjects!
    m_ge2 = (leo_ext >= 2) & (lec_ext >= 2)
    X_eo_e2 = X_eo_ext[m_ge2, :2].copy()
    X_ec_e2 = X_ec_ext[m_ge2, :2].copy()
    L_eq2 = np.full(int(m_ge2.sum()), 2, dtype=np.int32)
    age_ge2 = age_ext[m_ge2]
    w2_arms, _ = s24e.synth_eo2ec_v3(X_eo_e2, L_eq2, c_ext[m_ge2], bundle_dev4, device, site_split_b2=False)
    equal_2win_mae: Dict[str, Any] = {"n_subjects_both_ge2_win": int(m_ge2.sum())}
    for arm_k, w_arr in (("Oracle_EC_8s", X_ec_e2), ("Raw_EO_8s", w2_arms["Raw_Mismatched"]), ("Base_A_8s", w2_arms["Base_A_Stationary"]), ("Standalone_CFM_8s", w2_arms["Standalone_CFM"]), ("WaveEdit_ZS_8s", w2_arms["WaveEdit_ZS"])):
        F_2 = s24.encode_8_feature_backbones(w_arr, L_eq2, spd_ref_dev, fm_args)
        per_m = {bb: round(float(np.mean(np.abs(s7.predict_ridge(age_heads_8[bb], F_2[bb]) - age_ge2))), 4) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
        for arch in s24.CNNS:
            mc, scc, ymc, ysc = cnn_age_models[arch]
            p, _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, w_arr, L_eq2, "reg", device)
            per_m[arch] = round(float(np.mean(np.abs(p - age_ge2))), 4)
        equal_2win_mae[arm_k] = {"per_model_mae": per_m, "mean_all10": round(float(np.mean(list(per_m.values()))), 4), "mean_fm5": round(float(np.mean([per_m[b] for b in s24.FM_NAMES])), 4)}

    # 3B: Zero-Noise Deterministic `Standalone_CFM` Control (frozen `m_scfm_fwd`)
    w_scfm_det_full = apply_standalone_cfm_deterministic(bundle_dev4["m_scfm_fwd"], X_eo_ext, leo_ext, device, hi_only_050=False)
    w_scfm_det_hi05 = apply_standalone_cfm_deterministic(bundle_dev4["m_scfm_fwd"], X_eo_ext, leo_ext, device, hi_only_050=True)
    cov_ec_ext = s14.compute_spd_covariances(X_ec_ext, lec_ext, shrink=0.05)
    zero_noise_scfm: Dict[str, Any] = {}
    for arm_k, w_arr in (("sCFM_Stochastic_015", waves_ext["Standalone_CFM"]), ("sCFM_ZeroNoise_Full", w_scfm_det_full), ("sCFM_ZeroNoise_Hi050", w_scfm_det_hi05), ("WaveEdit_ZS", waves_ext["WaveEdit_ZS"])):
        F_a = s24.encode_8_feature_backbones(w_arr, leo_ext, spd_ref_dev, fm_args)
        per_m = {bb: round(float(np.mean(np.abs(s7.predict_ridge(age_heads_8[bb], F_a[bb]) - age_ext))), 4) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
        for arch in s24.CNNS:
            mc, scc, ymc, ysc = cnn_age_models[arch]
            p, _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, w_arr, leo_ext, "reg", device)
            per_m[arch] = round(float(np.mean(np.abs(p - age_ext))), 4)
        da_r, da_n = compute_paired_airm(s14.compute_spd_covariances(w_arr, leo_ext, shrink=0.05), cov_ec_ext)
        np_a = s24.compute_individual_neurophys_r(w_arr, leo_ext, X_ec_ext, lec_ext)
        zero_noise_scfm[arm_k] = {
            "per_model_mae": per_m, "mean_all10": round(float(np.mean(list(per_m.values()))), 4),
            "paired_airm_raw": round(float(np.mean(da_r)), 4), "paired_airm_norm": round(float(np.mean(da_n)), 4),
            "iaf_r": np_a["iaf_subject_r"],
            "id_welch_top1": id_retrieval_with_keys(F_a["welch_165d"], F_ec_ext["welch_165d"], pid_ext, pid_ext)["top1"],
            "id_spd_top1": id_retrieval_with_keys(F_a["riemannian_spd"], F_ec_ext["riemannian_spd"], pid_ext, pid_ext)["top1"],
        }

    # 3C: Paired AIRM + Geometric Riemannian RPA + Identifiable Peak IAF + Within-Center IAF/ID
    def _airm_and_rpa(X_ec_t, L_ec_t, X_eo_t, L_eo_t, w_dict_t, age_t=None) -> Dict[str, Any]:
        cov_o = s14.compute_spd_covariances(X_ec_t, L_ec_t, shrink=0.05)
        cov_eo = s14.compute_spd_covariances(X_eo_t, L_eo_t, shrink=0.05)
        cov_rpa = s14.apply_rpa_recentering(cov_eo, spd_mean_eo_dev, spd_ref_dev)
        out_m = {}
        for k in ("Raw_Mismatched", "Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM", "WaveEdit_ZS", "WaveEdit_v3_NoFlow"):
            if k not in w_dict_t:
                continue
            dr, dn = compute_paired_airm(s14.compute_spd_covariances(w_dict_t[k], L_eo_t, shrink=0.05), cov_o)
            out_m[k] = {"airm_raw_mean": round(float(np.mean(dr)), 4), "airm_norm_mean": round(float(np.mean(dn)), 4)}
        dr_rpa, dn_rpa = compute_paired_airm(cov_rpa, cov_o)
        out_m["Riemannian_RPA_Geometric"] = {"airm_raw_mean": round(float(np.mean(dr_rpa)), 4), "airm_norm_mean": round(float(np.mean(dn_rpa)), 4)}
        if age_t is not None:
            Z_rpa = s14.tangent_space_project(cov_rpa, spd_ref_dev).astype(np.float64)
            out_m["Riemannian_RPA_Geometric"]["spd_brain_age_mae"] = round(float(np.mean(np.abs(s7.predict_ridge(age_heads_8["riemannian_spd"], Z_rpa) - age_t))), 4)
            out_m["Riemannian_RPA_Geometric"]["spd_id_top1"] = id_retrieval_with_keys(Z_rpa, F_ec_ext["riemannian_spd"], pid_ext, pid_ext)["top1"]
        return out_m

    airm_rpa_audit = {
        "ext5": _airm_and_rpa(X_ec_ext, lec_ext, X_eo_ext, leo_ext, waves_ext, age_t=age_ext),
        "osf_f6pw3_v0": _airm_and_rpa(X_ec_osf, L_ec_osf, X_eo_osf, L_eo_osf, w_osf_v0_f, age_t=None),
    }

    iaf_ec, _, id_ec = extract_iaf_peak_per_subject(X_ec_ext, lec_ext)
    iaf_we, _, id_we = extract_iaf_peak_per_subject(waves_ext["WaveEdit_ZS"], leo_ext)
    iaf_ba, _, _ = extract_iaf_peak_per_subject(waves_ext["Base_A_Stationary"], leo_ext)
    iaf_raw, _, _ = extract_iaf_peak_per_subject(X_eo_ext, leo_ext)
    m_id_ec = id_ec & np.isfinite(iaf_ec) & np.isfinite(iaf_we)
    rng_iaf = np.random.default_rng(SEED + 3301)
    idx_v = np.where(np.isfinite(iaf_ec) & np.isfinite(iaf_we) & np.isfinite(iaf_ba))[0]
    diffs_r = []
    for _ in range(n_boot):
        bi = rng_iaf.choice(idx_v, size=len(idx_v), replace=True)
        r_w, r_b = safe_pearsonr(iaf_we[bi], iaf_ec[bi]), safe_pearsonr(iaf_ba[bi], iaf_ec[bi])
        if r_w is not None and r_b is not None:
            diffs_r.append(r_w - r_b)
    within_center_iaf_id: Dict[str, Any] = {}
    for cname in sorted(set(c_ext.tolist())):
        mc = (c_ext == cname)
        within_center_iaf_id[cname] = {
            "n": int(mc.sum()),
            "iaf_r_raw": safe_pearsonr(iaf_raw[mc], iaf_ec[mc]),
            "iaf_r_base_a": safe_pearsonr(iaf_ba[mc], iaf_ec[mc]),
            "iaf_r_waveedit": safe_pearsonr(iaf_we[mc], iaf_ec[mc]),
            "id_welch_within_center_top1_waveedit": id_retrieval_with_keys(F_ext_we["welch_165d"][mc], F_ec_ext["welch_165d"][mc], pid_ext[mc], pid_ext[mc])["top1"],
            "id_welch_within_center_top1_base_a": id_retrieval_with_keys(F_ext_ba["welch_165d"][mc], F_ec_ext["welch_165d"][mc], pid_ext[mc], pid_ext[mc])["top1"],
            "id_spd_within_center_top1_waveedit": id_retrieval_with_keys(F_ext_we["riemannian_spd"][mc], F_ec_ext["riemannian_spd"][mc], pid_ext[mc], pid_ext[mc])["top1"],
            "id_spd_within_center_top1_base_a": id_retrieval_with_keys(F_ext_ba["riemannian_spd"][mc], F_ec_ext["riemannian_spd"][mc], pid_ext[mc], pid_ext[mc])["top1"],
        }
    pt_rw, pt_rb = safe_pearsonr(iaf_we[idx_v], iaf_ec[idx_v]), safe_pearsonr(iaf_ba[idx_v], iaf_ec[idx_v])
    neurophys_deep = {
        "oracle_ec_identifiable_peak_frac": round(float(np.mean(id_ec)), 4),
        "waveedit_identifiable_peak_frac": round(float(np.mean(id_we)), 4),
        "identifiable_oracle_subset_n": int(m_id_ec.sum()),
        "identifiable_subset_iaf_r_raw": safe_pearsonr(iaf_raw[m_id_ec], iaf_ec[m_id_ec]),
        "identifiable_subset_iaf_r_base_a": safe_pearsonr(iaf_ba[m_id_ec], iaf_ec[m_id_ec]),
        "identifiable_subset_iaf_r_waveedit": safe_pearsonr(iaf_we[m_id_ec], iaf_ec[m_id_ec]),
        "boot_delta_iaf_r_waveedit_minus_base_a": {
            "delta": round(pt_rw - pt_rb, 4) if (pt_rw is not None and pt_rb is not None) else None,
            "ci95": [round(float(np.percentile(diffs_r, 2.5)), 4), round(float(np.percentile(diffs_r, 97.5)), 4)] if diffs_r else None,
            "n_valid_boot": len(diffs_r),
        },
        "within_center_iaf_and_id": within_center_iaf_id,
    }

    # Unified single-CAR production Soft-DtE function shared identically between evaluation AND timing!
    def _prod_soft_fn(wins_precar: np.ndarray, bnd: Dict[str, Any], dev: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w_car = (wins_precar - wins_precar.mean(axis=1, keepdims=True)).astype(np.float32)
        fi = s16.extract_window_detector_features(w_car)
        pi = det_clf.predict_proba(np.nan_to_num((fi - det_mu) / det_sd))[:, 1].astype(np.float32)
        wd, we = s26.edit_stream_with_frozen_v3(w_car, bnd, dev, spec_weights=None)
        ws = (1.0 - pi[:, None, None]) * wd + pi[:, None, None] * we
        ws = (ws - ws.mean(axis=1, keepdims=True)).astype(np.float32)
        return w_car, wd, we, ws

    def _build_ext_attr_arms(X_precar: np.ndarray, L_in: np.ndarray) -> Dict[str, np.ndarray]:
        out_w = {a: np.zeros_like(X_precar, dtype=np.float32) for a in ("Raw", "Despike_Only", "Blind_WaveEdit_v3", "Soft_pEO_DtE_WaveEdit_v3")}
        for i in range(len(L_in)):
            li = int(L_in[i])
            wc, wd, we, ws = _prod_soft_fn(X_precar[i, :li], bundle_dev4, device)
            out_w["Raw"][i, :li] = wc; out_w["Despike_Only"][i, :li] = wd
            out_w["Blind_WaveEdit_v3"][i, :li] = we; out_w["Soft_pEO_DtE_WaveEdit_v3"][i, :li] = ws
        return out_w

    w_attr_ec = _build_ext_attr_arms(X_ec_ext_precar, lec_ext)
    w_attr_eo = _build_ext_attr_arms(X_eo_ext_precar, leo_ext)

    def _preds_all10(w_dict: Dict[str, np.ndarray], L_in: np.ndarray) -> Dict[str, np.ndarray]:
        F_d = {a: s24.encode_8_feature_backbones(w, L_in, spd_ref_dev, fm_args) for a, w in w_dict.items()}
        ae_mat = {}
        for a in w_dict:
            rows = []
            for bb in s24.ALL_10_MODELS:
                if bb in s24.CNNS:
                    mc, scc, ymc, ysc = cnn_age_models[bb]
                    p, _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, w_dict[a], L_in, "reg", device)
                else:
                    p = s7.predict_ridge(age_heads_8[bb], F_d[a][bb])
                rows.append(np.abs(p - age_ext))
            ae_mat[a] = np.stack(rows, axis=0)
        return ae_mat

    ae_ec, ae_eo = _preds_all10(w_attr_ec, lec_ext), _preds_all10(w_attr_eo, leo_ext)
    rng_jt = np.random.default_rng(SEED + 3401)
    N_e = len(age_ext)
    h5_b, h2_b, num_eo_b, den_eo_b, ret_b, ec_sd_b, eo_sd_b = [], [], [], [], [], [], []
    for _ in range(n_boot):
        bi = rng_jt.integers(0, N_e, size=N_e)
        h5_b.append(float(np.mean((ae_ec["Soft_pEO_DtE_WaveEdit_v3"][:, bi] - ae_ec["Raw"][:, bi]) > 5.0) - np.mean((ae_ec["Blind_WaveEdit_v3"][:, bi] - ae_ec["Raw"][:, bi]) > 5.0)))
        h2_b.append(float(np.mean((ae_ec["Soft_pEO_DtE_WaveEdit_v3"][:, bi] - ae_ec["Raw"][:, bi]) > 2.0) - np.mean((ae_ec["Blind_WaveEdit_v3"][:, bi] - ae_ec["Raw"][:, bi]) > 2.0)))
        dm_s = float(np.mean(ae_eo["Soft_pEO_DtE_WaveEdit_v3"][:, bi] - ae_eo["Raw"][:, bi]))
        dm_b = float(np.mean(ae_eo["Blind_WaveEdit_v3"][:, bi] - ae_eo["Raw"][:, bi]))
        num_eo_b.append(dm_s); den_eo_b.append(dm_b)
        if dm_b < -0.1:
            ret_b.append(dm_s / dm_b)
        ec_sd_b.append(float(np.mean(ae_ec["Soft_pEO_DtE_WaveEdit_v3"][:, bi] - ae_ec["Despike_Only"][:, bi])))
        eo_sd_b.append(float(np.mean(ae_eo["Soft_pEO_DtE_WaveEdit_v3"][:, bi] - ae_eo["Despike_Only"][:, bi])))
    pt_num = float(np.mean(ae_eo["Soft_pEO_DtE_WaveEdit_v3"] - ae_eo["Raw"]))
    pt_den = float(np.mean(ae_eo["Blind_WaveEdit_v3"] - ae_eo["Raw"]))
    ext5_joint_tail_cis = {
        "native_ec_harm_gt5_soft_minus_blind": {"delta": round(float(np.mean((ae_ec["Soft_pEO_DtE_WaveEdit_v3"] - ae_ec["Raw"]) > 5.0) - np.mean((ae_ec["Blind_WaveEdit_v3"] - ae_ec["Raw"]) > 5.0)), 4), "ci95": [round(float(np.percentile(h5_b, 2.5)), 4), round(float(np.percentile(h5_b, 97.5)), 4)]},
        "native_ec_harm_gt2_soft_minus_blind": {"delta": round(float(np.mean((ae_ec["Soft_pEO_DtE_WaveEdit_v3"] - ae_ec["Raw"]) > 2.0) - np.mean((ae_ec["Blind_WaveEdit_v3"] - ae_ec["Raw"]) > 2.0)), 4), "ci95": [round(float(np.percentile(h2_b, 2.5)), 4), round(float(np.percentile(h2_b, 97.5)), 4)]},
        "native_eo_dmae_soft_vs_raw": {"delta": round(pt_num, 4), "ci95": [round(float(np.percentile(num_eo_b, 2.5)), 4), round(float(np.percentile(num_eo_b, 97.5)), 4)]},
        "native_eo_dmae_blind_vs_raw": {"delta": round(pt_den, 4), "ci95": [round(float(np.percentile(den_eo_b, 2.5)), 4), round(float(np.percentile(den_eo_b, 97.5)), 4)]},
        "native_eo_repair_retention_ratio": {"ratio": round(pt_num / pt_den, 4) if pt_den < -0.1 else None, "ci95": [round(float(np.percentile(ret_b, 2.5)), 4), round(float(np.percentile(ret_b, 97.5)), 4)] if len(ret_b) >= 10 else None, "n_valid_boot_denom_lt_m01": len(ret_b), "n_total_boot": n_boot},
        "native_ec_mae_soft_minus_despike_all10": {"delta": round(float(np.mean(ae_ec["Soft_pEO_DtE_WaveEdit_v3"] - ae_ec["Despike_Only"])), 4), "ci95": [round(float(np.percentile(ec_sd_b, 2.5)), 4), round(float(np.percentile(ec_sd_b, 97.5)), 4)]},
        "native_eo_mae_soft_minus_despike_all10": {"delta": round(float(np.mean(ae_eo["Soft_pEO_DtE_WaveEdit_v3"] - ae_eo["Despike_Only"])), 4), "ci95": [round(float(np.percentile(eo_sd_b, 2.5)), 4), round(float(np.percentile(eo_sd_b, 97.5)), 4)]},
    }

    # Exact Production-Function Latency on PRE-CAR 8-window input (single CAR, bit-exact parity asserted!)
    idx_8 = int(np.where(leo_ext >= 8)[0][0])
    sample_8_precar = X_eo_ext_precar[idx_8, :8].astype(np.float32)
    _, _, _, out_prod_chk = _prod_soft_fn(sample_8_precar, bundle_dev4, device)
    lat_parity_diff = float(np.max(np.abs(out_prod_chk - w_attr_eo["Soft_pEO_DtE_WaveEdit_v3"][idx_8, :8])))
    assert lat_parity_diff == 0.0, f"Production latency parity mismatch: {lat_parity_diff}"

    prod_latency: Dict[str, Any] = {
        "timing_scope": "8 pre-windowed 4s segments (32 s EEG, pre-CAR) -> single CAR + detector + WaveEdit-v3 + Soft blend + final CAR (warm-start, excludes disk I/O & model load)",
        "gpu_device_name": gpu_name,
        "eval_parity_max_abs_diff": lat_parity_diff,
    }
    for dev_key, dev_str, n_w, n_r in (("cpu_4threads", "cpu", 5, n_lat_cpu), ("gpu_cuda", "cuda", 10, n_lat_gpu)):
        if dev_str == "cuda" and not torch.cuda.is_available():
            continue
        dev_t = torch.device(dev_str)
        torch.set_num_threads(4)
        bnd_t = s24e.load_waveedit_v3_checkpoint(dev4_ckpt_p, dev_t)
        for _ in range(n_w):
            with torch.inference_mode():
                _ = _prod_soft_fn(sample_8_precar, bnd_t, dev_t)
                if dev_str == "cuda":
                    torch.cuda.synchronize(dev_t)
        ts_ms = []
        for _ in range(n_r):
            with torch.inference_mode():
                if dev_str == "cuda":
                    torch.cuda.synchronize(dev_t)
                t_a = time.perf_counter()
                _ = _prod_soft_fn(sample_8_precar, bnd_t, dev_t)
                if dev_str == "cuda":
                    torch.cuda.synchronize(dev_t)
                ts_ms.append((time.perf_counter() - t_a) * 1000.0)
        prod_latency[dev_key] = {
            "median_ms": round(float(np.median(ts_ms)), 2),
            "p95_ms": round(float(np.percentile(ts_ms, 95)), 2),
            "mean_ms": round(float(np.mean(ts_ms)), 2),
            "realtime_speedup_median": round(32000.0 / float(np.median(ts_ms)), 1),
        }

    block3_fairness = {
        "equal_8s_2win_fm_control": equal_2win_mae,
        "zero_noise_deterministic_scfm_control": zero_noise_scfm,
        "paired_airm_and_geometric_rpa": airm_rpa_audit,
        "neurophys_identifiable_peak_and_within_center_id": neurophys_deep,
        "ext5_joint_subject_tail_and_retention_cis": ext5_joint_tail_cis,
        "exact_production_soft_dte_latency": prod_latency,
    }
    print(f"  [Block 3] Fairness controls done: 8s-2win FM5 WE={equal_2win_mae['WaveEdit_ZS_8s']['mean_fm5']} vs Raw={equal_2win_mae['Raw_EO_8s']['mean_fm5']} | ZeroNoise sCFM={zero_noise_scfm['sCFM_ZeroNoise_Full']['mean_all10']} vs WE={zero_noise_scfm['WaveEdit_ZS']['mean_all10']}", flush=True)

    # -------------------------------------------------------------------------
    # BLOCK 4: Hospital `PsyEEG` Exact Stratified Design-Weighted Prevalence, Matched-Coeff Gate Ablation & SCZ/ANX CIs
    # -------------------------------------------------------------------------
    print(f"\n[Block 4] Hospital PsyEEG (exact strata N={n_psyeeg}) Design-Weighted Prevalence, Gating Controls & SCZ/ANX CIs...", flush=True)
    loco_se, loco_sp = [], []
    for c_hold in sorted(set(c_s.tolist())):
        m_ho = (c_w == c_hold)
        if int((~m_ho).sum()) < 20 or len(np.unique(y_w[m_ho])) < 2:
            continue
        mu_l, sd_l = np.mean(F_det_dev[~m_ho], axis=0), np.maximum(np.std(F_det_dev[~m_ho], axis=0), 1e-6)
        clf_l = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED)
        clf_l.fit(np.nan_to_num((F_det_dev[~m_ho] - mu_l) / sd_l), y_w[~m_ho])
        pr_l = clf_l.predict_proba(np.nan_to_num((F_det_dev[m_ho] - mu_l) / sd_l))[:, 1]
        loco_se.append(float(np.mean(pr_l[y_w[m_ho] == 1] >= 0.5)))
        loco_sp.append(float(np.mean(pr_l[y_w[m_ho] == 0] < 0.5)))
    det_se, det_sp = float(np.mean(loco_se)), float(np.mean(loco_sp))

    with open(s25b.PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    sel_rows, pop_strata, samp_strata = sample_psyeeg_exact_strata(all_rows, n_target=n_psyeeg, seed=SEED)

    def _skey_r(r: Dict[str, str]) -> str:
        sc = r.get("source_cohorts", "").strip()
        return sc if sc in ("焦虑", "精分", "抑郁", "双相", "强迫", "HC") else ("UNLABELED" if not sc else "OTHER")

    def _norm_diag(s: str) -> int:
        s = s.strip()
        return s17.DIAG_TO_CODE["UNLABELED"] if not s else s17.DIAG_TO_CODE.get(s, s17.DIAG_TO_CODE["COMORBID_OR_OTHER"])

    records_meta: List[Dict[str, Any]] = []
    n_missing_dir_or_edf, n_date_mismatch = 0, 0
    for r in sel_rows:
        pid_str = r["patient_id"].strip()
        pdir = s25b.PSYEEG_COLLATE / pid_str
        edfs = sorted(pdir.glob("*.edf")) if pdir.is_dir() else []
        if not edfs:
            n_missing_dir_or_edf += 1
            continue
        def _edf_dt_key(p: Path) -> str:
            m = re.search(r"(\d{4}-\d{2}-\d{2})", p.stem)
            return m.group(1) if m else p.name
        edfs_by_dt = sorted(edfs, key=_edf_dt_key)
        if edfs_by_dt[0] != edfs[0]:
            n_date_mismatch += 1
        ep_path = edfs_by_dt[0]
        age_yr = -1.0
        bday_s = r.get("birthday", "").strip()
        if bday_s:
            m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ep_path.stem)
            if m_dt:
                try:
                    av = (datetime.strptime(m_dt.group(1), "%Y-%m-%d") - datetime.strptime(bday_s[:10], "%Y-%m-%d")).days / 365.25
                    if 3.0 <= av <= 105.0:
                        age_yr = float(av)
                except Exception:
                    pass
        sk = _skey_r(r)
        w_stratum = float(pop_strata[sk]) / max(1.0, float(samp_strata[sk]))
        is_census = bool(samp_strata[sk] == pop_strata[sk])
        records_meta.append({"rec_idx": len(records_meta), "pid_hash": hashlib.sha256(pid_str.encode()).hexdigest()[:12], "stratum": sk, "is_census": is_census, "age": age_yr, "diag": _norm_diag(r.get("source_cohorts", "")), "edf_path": str(ep_path), "design_w": w_stratum})

    PSY_ARMS_EXT = ("Raw_Unannotated", "FastICA_EOG", "ASR", "Despike_Only", "Blind_WaveEdit_v3", "FixedMean_Gate", "Shuffled_pEO_Gate", "Soft_pEO_DtE_WaveEdit_v3")
    valid_ages, valid_diags, valid_eo_frac, valid_n_win, valid_design_w, valid_strata, valid_census, valid_pid_h = [], [], [], [], [], [], [], []
    arm_feats_12 = {a: {bb: [] for bb in (*s24.TRAD_ML, *s24.FM_NAMES)} for a in PSY_ARMS_EXT}
    arm_feats_2win = {a: {bb: [] for bb in s24.FM_NAMES} for a in ("Raw_Unannotated", "Despike_Only", "Blind_WaveEdit_v3", "Soft_pEO_DtE_WaveEdit_v3")}
    arm_cnn_preds = {a: {arch: [] for arch in s24.CNNS} for a in PSY_ARMS_EXT}
    gate_resid_rms = {a: [] for a in ("Blind_WaveEdit_v3", "FixedMean_Gate", "Shuffled_pEO_Gate", "Soft_pEO_DtE_WaveEdit_v3")}
    n_edf_failed = 0
    rng_shuf = np.random.default_rng(SEED + 4401)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ch_st in range(0, len(records_meta), 64):
            ch_ed = min(ch_st + 64, len(records_meta))
            tasks = [(i, records_meta[i]["edf_path"]) for i in range(ch_st, ch_ed)]
            batch_waves = {a: [] for a in PSY_ARMS_EXT}
            batch_lens = []
            for res in ex.map(s17._worker_load_psyeeg_edf, tasks):
                ri = res["rec_idx"]
                if not res["ok"]:
                    n_edf_failed += 1
                    continue
                wins_all = res["wins"]
                W_tot = len(wins_all)
                p_eo_all = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
                eo_f = float(np.mean(p_eo_all >= 0.5))
                sel = np.linspace(0, W_tot - 1, max_win, dtype=int) if W_tot > max_win else np.arange(W_tot, dtype=int)
                w_sub = wins_all[sel].astype(np.float32)
                w_sub = w_sub - w_sub.mean(axis=1, keepdims=True)
                p_sub = p_eo_all[sel].astype(np.float32)
                K = len(w_sub)

                w_desp, w_edit = s25b.apply_waveedit_v3_single_recording(w_sub, bundle_dev4, device)
                p_perm = rng_shuf.permutation(p_sub)
                def _bl_car(pv: np.ndarray) -> np.ndarray:
                    wb = (1.0 - pv[:, None, None]) * w_desp + pv[:, None, None] * w_edit
                    return (wb - wb.mean(axis=1, keepdims=True)).astype(np.float32)

                w_soft, w_fix, w_shuf = _bl_car(p_sub), _bl_car(np.full(K, float(np.mean(p_sub)), dtype=np.float32)), _bl_car(p_perm)
                for ak_r, wa_r in (("Blind_WaveEdit_v3", w_edit), ("FixedMean_Gate", w_fix), ("Shuffled_pEO_Gate", w_shuf), ("Soft_pEO_DtE_WaveEdit_v3", w_soft)):
                    gate_resid_rms[ak_r].append(float(np.sqrt(np.mean((wa_r - w_desp) ** 2))))
                w_ica, _ = s24.apply_fastica_eog(w_sub[None], np.array([K], dtype=np.int32))
                w_asr, _ = s24.apply_asr_canonical(w_sub[None], np.array([K], dtype=np.int32), k_sd=5.0, maxdims=0.66)

                pmap = {"Raw_Unannotated": w_sub, "FastICA_EOG": w_ica[0], "ASR": w_asr[0], "Despike_Only": w_desp, "Blind_WaveEdit_v3": w_edit, "FixedMean_Gate": w_fix, "Shuffled_pEO_Gate": w_shuf, "Soft_pEO_DtE_WaveEdit_v3": w_soft}
                for a, wa in pmap.items():
                    arr = np.zeros((max_win, 16, 800), dtype=np.float32)
                    arr[:K] = wa
                    batch_waves[a].append(arr)
                batch_lens.append(K)
                rm = records_meta[ri]
                valid_ages.append(rm["age"]); valid_diags.append(rm["diag"]); valid_eo_frac.append(eo_f)
                valid_n_win.append(W_tot); valid_design_w.append(rm["design_w"]); valid_strata.append(rm["stratum"])
                valid_census.append(rm["is_census"]); valid_pid_h.append(rm["pid_hash"])

            if not batch_lens:
                continue
            L_b, L_b2 = np.array(batch_lens, dtype=np.int32), np.minimum(np.array(batch_lens, dtype=np.int32), 2)
            for a in PSY_ARMS_EXT:
                X_b = np.stack(batch_waves[a], axis=0)
                F_b = s25b.encode_8_backbones_all_windows(X_b, L_b, spd_ref_dev, fm_args, max_ep=max_win)
                for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
                    arm_feats_12[a][bb].append(F_b[bb])
                if a in arm_feats_2win:
                    F_b2 = s25b.encode_8_backbones_all_windows(X_b[:, :2], L_b2, spd_ref_dev, fm_args, max_ep=2)
                    for bb in s24.FM_NAMES:
                        arm_feats_2win[a][bb].append(F_b2[bb])
                for arch in s24.CNNS:
                    mc, scc, ymc, ysc = cnn_age_models[arch]
                    pk, _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, X_b, L_b, "reg", device)
                    arm_cnn_preds[a][arch].extend(pk.tolist())

    ages_psy = np.array(valid_ages, dtype=np.float64)
    diags_psy = np.array(valid_diags, dtype=int)
    eo_psy = np.array(valid_eo_frac, dtype=np.float64)
    nwin_psy = np.array(valid_n_win, dtype=np.float64)
    dw_psy = np.array(valid_design_w, dtype=np.float64)
    strata_psy = np.array(valid_strata, dtype=str)
    census_psy = np.array(valid_census, dtype=bool)
    assert len(set(valid_pid_h)) == len(valid_pid_h), "Duplicate patient hash in valid PsyEEG!"
    F_psy = {a: {bb: np.concatenate(v, axis=0) for bb, v in d_a.items()} for a, d_a in arm_feats_12.items()}
    F_psy2 = {a: {bb: np.concatenate(v, axis=0) for bb, v in d_a.items()} for a, d_a in arm_feats_2win.items()}
    P_psy_cnn = {a: {arch: np.array(v, dtype=np.float64) for arch, v in d_a.items()} for a, d_a in arm_cnn_preds.items()}

    # Design-Weighted Stratified Bootstrap Rogan-Gladen (census strata fixed at zero sampling variance!)
    denom_rg = det_se + det_sp - 1.0
    assert denom_rg > 0.05
    pi_app_pat_unw = float(np.mean(eo_psy))
    pi_app_pat_dw = float(np.sum(dw_psy * eo_psy) / np.sum(dw_psy))
    pi_app_win_dw = float(np.sum(dw_psy * nwin_psy * eo_psy) / np.sum(dw_psy * nwin_psy))
    rg_pat_dw = float(np.clip((pi_app_pat_dw + det_sp - 1.0) / denom_rg, 0.0, 1.0))
    rg_win_dw = float(np.clip((pi_app_win_dw + det_sp - 1.0) / denom_rg, 0.0, 1.0))
    stratum_indices = {sk: np.where(strata_psy == sk)[0] for sk in sorted(set(strata_psy.tolist()))}
    census_set = {sk for sk in stratum_indices if bool(census_psy[stratum_indices[sk][0]])}
    rng_2s = np.random.default_rng(SEED + 4402)
    b_dw_cond, b_dw_2stage = [], []
    n_loco = len(loco_se)
    for _ in range(n_boot):
        bi_list = []
        for sk, s_idx in stratum_indices.items():
            if sk in census_set:
                bi_list.append(s_idx)  # Census stratum contributes zero sampling variance!
            else:
                bi_list.append(rng_2s.choice(s_idx, size=len(s_idx), replace=True))
        bi = np.concatenate(bi_list, axis=0)
        pa_b = float(np.sum(dw_psy[bi] * eo_psy[bi]) / np.sum(dw_psy[bi]))
        b_dw_cond.append(float(np.clip((pa_b + det_sp - 1.0) / denom_rg, 0.0, 1.0)))
        ci = rng_2s.integers(0, n_loco, size=n_loco)
        se_b, sp_b = float(np.mean([loco_se[j] for j in ci])), float(np.mean([loco_sp[j] for j in ci]))
        if (se_b + sp_b - 1.0) > 0.05:
            b_dw_2stage.append(float(np.clip((pa_b + sp_b - 1.0) / (se_b + sp_b - 1.0), 0.0, 1.0)))

    # Brain Age + Matched-Coefficient Gate Ablation + Full Paired CIs (`MAE`, `>2yr`, `>5yr`, `P95`)
    m_age = ages_psy > 0
    z8_gate_ablation: Dict[str, Any] = {
        "n_valid_age": int(m_age.sum()),
        "mean_edit_residual_rms_uv_vs_despike": {k: round(float(np.mean(v)), 4) for k, v in gate_resid_rms.items()},
        "per_model": {}, "fm5_2win_vs_12win_mae": {},
    }
    for bb in s24.ALL_10_MODELS:
        pa = {a: (P_psy_cnn[a][bb][m_age] if bb in s24.CNNS else s7.predict_ridge(age_heads_8[bb], F_psy[a][bb][m_age])) for a in PSY_ARMS_EXT}
        ae = {a: np.abs(pa[a] - ages_psy[m_age]) for a in PSY_ARMS_EXT}
        d_m = {
            a: {"mae": round(float(np.mean(ae[a])), 4), "p95": round(float(np.percentile(ae[a], 95)), 4), "harm_gt2": round(float(np.mean((ae[a] - ae["Raw_Unannotated"]) > 2.0)), 4), "harm_gt5": round(float(np.mean((ae[a] - ae["Raw_Unannotated"]) > 5.0)), 4)}
            for a in PSY_ARMS_EXT
        }
        comps_bt = {}
        for comp in ("Blind_WaveEdit_v3", "FixedMean_Gate", "Shuffled_pEO_Gate", "Despike_Only", "Raw_Unannotated"):
            h2_s = ((ae["Soft_pEO_DtE_WaveEdit_v3"] - ae["Raw_Unannotated"]) > 2.0).astype(np.float64)
            h2_c = ((ae[comp] - ae["Raw_Unannotated"]) > 2.0).astype(np.float64)
            h5_s = ((ae["Soft_pEO_DtE_WaveEdit_v3"] - ae["Raw_Unannotated"]) > 5.0).astype(np.float64)
            h5_c = ((ae[comp] - ae["Raw_Unannotated"]) > 5.0).astype(np.float64)
            comps_bt[f"Soft_vs_{comp}"] = {
                "mae_diff": safe_paired_boot_diff(ae["Soft_pEO_DtE_WaveEdit_v3"], ae[comp], n_boot=n_boot, seed=SEED + 4410),
                "harm_gt2_diff": safe_paired_boot_diff(h2_s, h2_c, n_boot=n_boot, seed=SEED + 4411),
                "harm_gt5_diff": safe_paired_boot_diff(h5_s, h5_c, n_boot=n_boot, seed=SEED + 4412),
                "p95_diff": safe_paired_boot_p95_diff(ae["Soft_pEO_DtE_WaveEdit_v3"], ae[comp], n_boot=n_boot, seed=SEED + 4413),
            }
        z8_gate_ablation["per_model"][bb] = {"arms": d_m, "boot": comps_bt}
    for bb in s24.FM_NAMES:
        z8_gate_ablation["fm5_2win_vs_12win_mae"][bb] = {
            a: {
                "mae_12win": round(float(np.mean(np.abs(s7.predict_ridge(age_heads_8[bb], F_psy[a][bb][m_age]) - ages_psy[m_age]))), 4),
                "mae_2win": round(float(np.mean(np.abs(s7.predict_ridge(age_heads_8[bb], F_psy2[a][bb][m_age]) - ages_psy[m_age]))), 4),
            }
            for a in ("Raw_Unannotated", "Despike_Only", "Blind_WaveEdit_v3", "Soft_pEO_DtE_WaveEdit_v3")
        }

    # SCZ vs ANX with STRICT inner-fold standardization + 2,000-draw paired CIs (`paired_boot_clf_auc_brier`!)
    scz_code, anx_code = s17.DIAG_TO_CODE["精分"], s17.DIAG_TO_CODE["焦虑"]
    m_sa = (diags_psy == scz_code) | (diags_psy == anx_code)
    z8_scz_anx: Dict[str, Any] = {"n_total": int(m_sa.sum()), "n_scz": int((diags_psy == scz_code).sum()), "n_anx": int((diags_psy == anx_code).sum()), "backbones": {}}
    if int((diags_psy == scz_code).sum()) >= 5 and int((diags_psy == anx_code).sum()) >= 5:
        y_sa = (diags_psy[m_sa] == scz_code).astype(int)
        folds_sa = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 808).split(np.zeros(len(y_sa)), y_sa))
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            oof_sa = {a: np.zeros(len(y_sa), dtype=np.float64) for a in PSY_ARMS_EXT}
            for fi, (tr, te) in enumerate(folds_sa):
                for a in PSY_ARMS_EXT:
                    clf, mu_f, sd_f = fit_binary_logreg_cv_strict_inner(F_psy[a][bb][m_sa][tr], y_sa[tr], SEED + 808 + fi)
                    oof_sa[a][te] = s24.pred_binary_logreg(clf, mu_f, sd_f, F_psy[a][bb][m_sa][te])
            arms_sa = {a: {"auroc": round(float(roc_auc_score(y_sa, oof_sa[a])), 4), "brier": round(float(brier_score_loss(y_sa, oof_sa[a])), 4)} for a in PSY_ARMS_EXT}
            bt_sa = {comp: s24.paired_boot_clf_auc_brier(y_sa, oof_sa["Soft_pEO_DtE_WaveEdit_v3"], oof_sa[comp], groups=None, n_boot=n_boot, seed=SEED + 4420) for comp in ("Raw_Unannotated", "FastICA_EOG", "ASR", "Despike_Only", "Blind_WaveEdit_v3", "FixedMean_Gate", "Shuffled_pEO_Gate")}
            z8_scz_anx["backbones"][bb] = {"arms": arms_sa, "boot_soft_vs": bt_sa}

    block4_psyeeg = {
        "index_integrity": {
            "total_index_rows": len(all_rows), "selected_exact_rows": len(sel_rows),
            "valid_loaded_unique_patients": len(valid_pid_h),
            "n_missing_dir_or_edf": int(n_missing_dir_or_edf), "n_edf_load_failed": int(n_edf_failed),
            "n_date_vs_lex_first_edf_diff": int(n_date_mismatch), "census_strata_zero_boot_var": sorted(census_set),
        },
        "design_weighted_rogan_gladen": {
            "apparent_patient_unweighted": round(pi_app_pat_unw, 4),
            "apparent_patient_design_weighted": round(pi_app_pat_dw, 4),
            "apparent_window_design_weighted": round(pi_app_win_dw, 4),
            "rogan_gladen_patient_design_weighted": round(rg_pat_dw, 4),
            "rogan_gladen_window_design_weighted": round(rg_win_dw, 4),
            "ci95_stratified_hospital_only_fixed_calib": [round(float(np.percentile(b_dw_cond, 2.5)), 4), round(float(np.percentile(b_dw_cond, 97.5)), 4)],
            "ci95_two_stage_stratified_hosp_plus_loco_calib": [round(float(np.percentile(b_dw_2stage, 2.5)), 4), round(float(np.percentile(b_dw_2stage, 97.5)), 4)] if b_dw_2stage else None,
        },
        "brain_age_matched_coeff_gating_ablation": z8_gate_ablation,
        "scz_vs_anx_strict_inner_with_cis": z8_scz_anx,
    }
    print(f"  [Block 4] PsyEEG done: valid={len(ages_psy)}, missing={n_missing_dir_or_edf}, failed={n_edf_failed}, RG_dw={rg_pat_dw:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # BLOCK 5: Constructively Nested Proportional Cross-Subject Scaling Curve (`N = 100 / 300 / 800 / FULL × 3 Seeds`)
    # -------------------------------------------------------------------------
    tot_unique_dev4 = len(np.unique(pid_s))
    n_cohs = len(set(c_s.tolist()))
    if args.smoke:
        s1 = max(2 * n_cohs, tot_unique_dev4 // 3)
        s2 = max(s1 + 2, (2 * tot_unique_dev4) // 3)
        scale_targets = [s1, s2, tot_unique_dev4] if s2 < tot_unique_dev4 else [s1, tot_unique_dev4]
        scale_seeds = [0, 1]
    else:
        assert tot_unique_dev4 > 800, f"Expected full DEV4 > 800 unique persons, got {tot_unique_dev4}"
        scale_targets = [100, 300, 800, tot_unique_dev4]
        scale_seeds = [0, 1, 2]
    print(f"\n[Block 5] Constructively Nested Proportional Scaling Curve {scale_targets} × {len(scale_seeds)} seeds...", flush=True)

    def _spd_med(X_t, L_t):
        ct = s14.compute_spd_covariances(X_t, L_t, shrink=0.05)
        lt = np.stack([s14._spd_log(ct[i]) for i in range(len(ct))], axis=0).reshape(len(ct), -1)
        ltn = np.stack([s14._spd_log(s24._trace_norm_covs(ct)[i]) for i in range(len(ct))], axis=0).reshape(len(ct), -1)
        dm = float(np.median(np.min(np.sqrt(np.maximum(np.sum(lt ** 2, 1, keepdims=True) + np.sum(log_ref_dev_ec ** 2, 1, keepdims=True).T - 2.0 * (lt @ log_ref_dev_ec.T), 0.0)), axis=1)))
        dmn = float(np.median(np.min(np.sqrt(np.maximum(np.sum(ltn ** 2, 1, keepdims=True) + np.sum(log_ref_dev_ec_norm ** 2, 1, keepdims=True).T - 2.0 * (ltn @ log_ref_dev_ec_norm.T), 0.0)), axis=1)))
        return dm, dmn

    d_ext_med, d_ext_nmed = _spd_med(X_ec_ext, lec_ext)
    d_osf_med, d_osf_nmed = _spd_med(X_ec_osf, L_ec_osf)
    F_ec_osf = s24.encode_8_feature_backbones(X_ec_osf, L_ec_osf, spd_ref_dev, fm_args)
    cov_ec_osf = s14.compute_spd_covariances(X_ec_osf, L_ec_osf, shrink=0.05)

    def _eval_sc(b_sc: Dict[str, Any]) -> Dict[str, Any]:
        w_ext = s25b.synth_waveedit_v3_only(X_eo_ext, leo_ext, b_sc, device)
        w_osf = s25b.synth_waveedit_v3_only(X_eo_osf, L_eo_osf, b_sc, device)
        F_w_ext = s24.encode_8_feature_backbones(w_ext, leo_ext, spd_ref_dev, fm_args)
        F_w_osf = s24.encode_8_feature_backbones(w_osf, L_eo_osf, spd_ref_dev, fm_args)
        mae_by_bb, per_center_mae = {}, {cn: [] for cn in sorted(set(c_ext.tolist()))}
        for bb in s24.ALL_10_MODELS:
            if bb in s24.CNNS:
                mc, scc, ymc, ysc = cnn_age_models[bb]
                p, _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, w_ext, leo_ext, "reg", device)
            else:
                p = s7.predict_ridge(age_heads_8[bb], F_w_ext[bb])
            ae_i = np.abs(p - age_ext)
            mae_by_bb[bb] = round(float(np.mean(ae_i)), 4)
            for cn in per_center_mae:
                per_center_mae[cn].append(float(np.mean(ae_i[c_ext == cn])))
        sp_e = s24.compute_spd_manifold_audit(w_ext, leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_ext_med, log_ref_dev_ec_norm, d_ext_nmed)
        np_e = s24.compute_individual_neurophys_r(w_ext, leo_ext, X_ec_ext, lec_ext)
        sp_o = s24.compute_spd_manifold_audit(w_osf, L_eo_osf, X_ec_osf, L_ec_osf, log_ref_dev_ec, d_osf_med, log_ref_dev_ec_norm, d_osf_nmed)
        np_o = s24.compute_individual_neurophys_r(w_osf, L_eo_osf, X_ec_osf, L_ec_osf)
        ae_r, ae_n = compute_paired_airm(s14.compute_spd_covariances(w_ext, leo_ext, shrink=0.05), cov_ec_ext)
        ao_r, ao_n = compute_paired_airm(s14.compute_spd_covariances(w_osf, L_eo_osf, shrink=0.05), cov_ec_osf)
        return {
            "ext5_mae_all10_mean": round(float(np.mean(list(mae_by_bb.values()))), 4),
            "ext5_mae_fm5_mean": round(float(np.mean([mae_by_bb[b] for b in s24.FM_NAMES])), 4),
            "ext5_mae_per_center_10m": {cn: round(float(np.mean(v)), 4) for cn, v in per_center_mae.items()},
            "ext5_spd_raw": sp_e["paired_le_dist_mean"], "ext5_spd_norm": sp_e["paired_le_dist_norm_mean"],
            "ext5_airm_raw": round(float(np.mean(ae_r)), 4), "ext5_airm_norm": round(float(np.mean(ae_n)), 4),
            "ext5_iaf_r": np_e["iaf_subject_r"], "ext5_peak_r": np_e["periodic_alpha_peak_subject_r"],
            "ext5_id_welch": id_retrieval_with_keys(F_w_ext["welch_165d"], F_ec_ext["welch_165d"], pid_ext, pid_ext)["top1"],
            "ext5_id_spd": id_retrieval_with_keys(F_w_ext["riemannian_spd"], F_ec_ext["riemannian_spd"], pid_ext, pid_ext)["top1"],
            "osf_spd_raw": sp_o["paired_le_dist_mean"], "osf_spd_norm": sp_o["paired_le_dist_norm_mean"],
            "osf_airm_raw": round(float(np.mean(ao_r)), 4), "osf_airm_norm": round(float(np.mean(ao_n)), 4),
            "osf_iaf_r": np_o["iaf_subject_r"], "osf_peak_r": np_o["periodic_alpha_peak_subject_r"],
            "osf_id_welch": id_retrieval_with_keys(F_w_osf["welch_165d"], F_ec_osf["welch_165d"], pid_osf_v0, pid_osf_v0)["top1"],
            "osf_id_spd": id_retrieval_with_keys(F_w_osf["riemannian_spd"], F_ec_osf["riemannian_spd"], pid_osf_v0, pid_osf_v0)["top1"],
        }

    nested_by_seed = {s_i: build_constructively_nested_proportional_splits(c_s, pid_s, scale_targets, seed=SEED + 5000 + s_i * 100) for s_i in scale_seeds}
    agg_keys = ("ext5_mae_all10_mean", "ext5_mae_fm5_mean", "ext5_spd_raw", "ext5_spd_norm", "ext5_airm_raw", "ext5_iaf_r", "osf_spd_raw", "osf_spd_norm", "osf_airm_raw", "osf_iaf_r", "osf_id_spd")
    scaling_nested: Dict[str, Any] = {}
    for n_tgt in scale_targets:
        runs = []
        for s_i in scale_seeds:
            sp_info = nested_by_seed[s_i][n_tgt]
            idx_sub = sp_info["idx"]
            if (not args.smoke) and n_tgt == tot_unique_dev4 and s_i == 0:
                b_run, run_src = bundle_dev4, "locked_dev4_ckpt_seed0"
            else:
                b_run = s25b.fit_waveedit_v3_only_subset(
                    X_eo_s[idx_sub], X_ec_s[idx_sub], leo_s[idx_sub], lec_s[idx_sub],
                    c_s[idx_sub], pid_s[idx_sub], device, ep_we, ep_cfm, ep_mlp,
                    seed=SEED + 6000 + s_i * 100 + n_tgt,
                )
                run_src = f"fresh_train_seed{s_i}"
            ev = _eval_sc(b_run)
            ev["seed_idx"] = int(s_i); ev["source"] = run_src
            ev["n_unique_persons"] = int(sp_info["n_unique_persons"])
            ev["per_cohort_persons"] = sp_info["per_cohort_persons"]
            runs.append(ev)
            print(f"  [Nested N={sp_info['n_unique_persons']:4d} seed={s_i} ({run_src})] EXT5 MAE={ev['ext5_mae_all10_mean']:.2f} SPD={ev['ext5_spd_raw']:.3f} IAF={ev['ext5_iaf_r']:.3f} | OSF SPD={ev['osf_spd_raw']:.3f} IAF={ev['osf_iaf_r']:.3f} ID_spd={ev['osf_id_spd']:.3f}", flush=True)
        dd = 1 if len(runs) > 1 else 0
        exact_n = runs[0]["n_unique_persons"]
        scaling_nested[f"N_{exact_n}"] = {
            "n_seeds": len(runs), "exact_n_unique_persons": int(exact_n), "runs": runs,
            "summary_mean_sample_sd": {
                k: {"mean": round(float(np.mean([r[k] for r in runs])), 4), "sd_ddof1": round(float(np.std([r[k] for r in runs], ddof=dd)), 4)}
                for k in agg_keys
            },
        }

    payload = {
        "protocol": "step27_astra_audit_remediation_plan_b_20261204_v2",
        "smoke": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "gpu_device_name": gpu_name,
        "primary_locked_checkpoints_retrained": False,
        "frozen_dev4_ckpt_sha256": dev4_sha,
        "frozen_3src_ckpt_sha256": src3_sha,
        "block0_integrity_physics_and_repro": block0_physics,
        "block1_lemon_strictly_isolated_and_causal": block1_lemon,
        "block2_clinical_strict_inner_cv_8feat": block2_clinical,
        "block3_fairness_mechanism_and_latency": block3_fairness,
        "block4_psyeeg_design_weighted_and_gating_ablation": block4_psyeeg,
        "block5_strictly_nested_proportional_scaling_3seeds": scaling_nested,
    }
    out_p = RES_DIR / ("step27_plan_b_smoke.json" if args.smoke else "step27_astra_audit_remediation_plan_b.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n=== Step 27 Plan B COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
