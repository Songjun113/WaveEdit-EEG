#!/usr/bin/env python3
"""
Step 57: Sol Blind-Review Targeted Remediation + Lightweight Pathology-Slowing Protection Gate.

Strict leakage & truth boundaries:
  - Locked checkpoints read-only (SHA-256 asserted identical before & after).
  - New protection gate parameters (`M4_OcFloor`, `M4_Prot`) are calibrated STRICTLY on DEV4
    (zero exposure to EXT5, Dementia, Hangzhou 7th, or Huaxi) and verified 100% scale-invariant
    (f(cx) == f(x) for c in {0.01, 0.5, 10.0, 100.0}).
  - Saves locked DEV4 protection-gate parameters to `results/step57_protgate_params.json` for
    exact reuse in Step 58a (Hangzhou 7th) and Step 58b (Huaxi).

Blocks executed:
  1. DEV4-only calibration of `M4_OcFloor` and `M4_Prot` + exact scale-invariance verification.
  2. EXT5 Brain-Age (n = 260, unified SEED = 20261214 10-decoder panel):
     - Stratified <50 yr (n=208) vs >=50 yr (n=52) + older PD site (n=49): MAE, signed error, const-age baseline
     - End-to-end SAME-ROUTER comparison: Raw EO, Discard-EO (M4_Orig / M4_Prot), Auto-M4_Orig,
       Auto-M4_OcFloor, Auto-M4_Prot, Pooled 2N, Pooled 2N + Auto-M4_Orig / M4_Prot, Full WaveEdit v4
     - Strictly 5 non-FM decoders summary (Welch-165d, Welch-SI85d, Riemannian SPD, EEGNet, ShallowConvNet)
       eliminating any potential pretrained FM corpus overlap.
  3. Same-Site Unconfounded PD (ds003490, n = 49 paired EC/EO, 25 PD / 24 HC, 5-fold subject-grouped CV):
     - Site fixed (zero hospital/hardware confounding!): Train EC -> Test EO & Reverse Train EO -> Test EC
     - Reports 10-decoder & 5-non-FM AUROC, Brier, Murphy reliability/resolution, calibration slope/intercept.
  4. Greek Dementia Safety Audit (n = 88: AD 36, FTD 23, CN 29):
     - Compares Raw, Spec-only, M4_Orig, M4_OcFloor, M4_Prot on p>=0.50, active w>0 window %, mean/median w,
       rel L2, theta/alpha shift, IAF shift, frozen AD/FTD AUROC, Brier, AND exact per-subject flip directions
       (AD->CN vs CN->AD; FTD->CN vs CN->FTD).
  5. Hangzhou 7th 1,065 Repeat-Visit Pairs Cascade Ablation:
     - Exact 6-arm comparison on the same 1,065 consecutive repeat pairs (median 298 d):
       Raw | Despike_Only | Joint_Soft_Edit_NoPreDespike | Step52_Hybrid_M4Soft |
       Despike_Then_M4Orig_SoftEdit | Despike_Then_M4Prot_SoftEdit
     - Reports Brain-Age ICC(A,1), mean |DeltaAge|, sigma2_within, sigma2_between, and paired 95% CIs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "16")
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import signal
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
EXT_CACHE = RES_DIR / "ext_clinical_cache"
OUT_JSON = RES_DIR / "step57_sol_remediation_and_protgate.json"
OUT_GATE_JSON = RES_DIR / "step57_protgate_params.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step16_info_increment_and_detect_then_edit as s16
import step17_psyeeg_9284_hospital_deployment as s17
import step24_xyz_stage1_sota_audit as s24
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50
import step52_q1_q7_q8_q10_envelope_tta_crosspd_state2 as s52
import step53_non_eyestate_waveform_editing_spectrum as s53
import step54b_multistate_pooled_training_head2head as s54b
import step55_reviewer_remediation_audit as s55
import step56_unified_single_truth_alignment as s56

SEED = 20261214
ALL10_MODELS = tuple(s50.ALL10_MODELS)
NON_FM_5 = ("welch_165d", "welch_si85d", "riemannian_spd", "EEGNet", "ShallowConvNet")
FM_NAMES = tuple(s24.FM_NAMES)
POSTERIOR_IDX = (6, 7, 8, 9, 14, 15)  # P3, P4, O1, O2, P7, P8
OCC_IDX = (8, 9)

EXPECTED_LOCKED_SHA256 = {
    "v4_dev4": "c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199",
    "v4_3src": "4b13c6417e1d2cef4f7b1142d428c2993336357b3a46b2095e3d888bc8aec79a",
    "router_dev4": "b110d6c9cb65d8597a443d68e79e6ac5cc9a38969d57a995d1c7ef72d475c7f7",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# STRICTLY SCALE-INVARIANT PATHOLOGY-SLOWING / OCULAR-CORROBORATED PROTECTION GATE
# =============================================================================
def compute_window_log_theta_alpha_ratio(wins: np.ndarray, fs: float = 200.0) -> np.ndarray:
    """
    Strictly positive scale-invariant posterior log(theta / alpha) ratio per 4-s window (K, 16, 800).
    Multiplying `wins` by any c > 0 yields identical output (up to floating-point epsilon).
    """
    x = np.asarray(wins, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, :, :]
    if len(x) == 0:
        return np.zeros((0,), dtype=np.float64)
    x = x - np.mean(x, axis=-1, keepdims=True)
    x = x - np.mean(x, axis=1, keepdims=True)
    # Normalize per window RMS so even tiny 1e-12 floor is strictly scale-invariant!
    rms = np.sqrt(np.mean(x ** 2, axis=(1, 2), keepdims=True))
    x = x / np.maximum(rms, 1e-12)
    freqs, psd = signal.welch(x, fs=fs, window="hann", nperseg=400, noverlap=200, axis=-1)
    m_theta = (freqs >= 4.0) & (freqs < 8.0)
    m_alpha = (freqs >= 8.0) & (freqs <= 13.0)
    p_th = np.mean(np.sum(psd[:, list(POSTERIOR_IDX), :][:, :, m_theta], axis=-1), axis=1)
    p_al = np.mean(np.sum(psd[:, list(POSTERIOR_IDX), :][:, :, m_alpha], axis=-1), axis=1)
    return np.log((p_th + 1e-9) / (p_al + 1e-9)).astype(np.float64)


def score_router_variants_windows(
    wins: np.ndarray,
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """
    Score one recording's windows (K, 16, 800) with:
      - Spec-only (`p_spec`, `w_spec`)
      - M4_Orig (`p_m4`, `w_m4_orig`)
      - M4_OcFloor (affirmative ocular floor p_ocular >= p_oc_floor + raised dead-zone p_low_oc)
      - M4_Prot (M4_OcFloor + smooth DEV4-calibrated posterior theta/alpha slowing attenuation g_slow)
    Strictly scale-invariant: normalizes per-window RMS before feature extraction so 1e-12 eps never breaks scaling!
    """
    x = np.asarray(wins, dtype=np.float64)
    if len(x) == 0:
        z = np.zeros((0,), dtype=np.float64)
        return {k: z for k in ("p_spec", "p_ocular", "p_m4", "r_ta", "g_slow", "w_spec", "w_m4_orig", "w_ocfloor", "w_prot", "p_prot_eff")}
    x = x - np.mean(x, axis=-1, keepdims=True)
    x = x - np.mean(x, axis=1, keepdims=True)
    # Unit-RMS normalization guarantees mathematical scale invariance f(cx) == f(x) for ANY c > 0 (e.g. Huaxi unknown_native!)
    rms = np.sqrt(np.mean(x ** 2, axis=(1, 2), keepdims=True))
    x_norm = (x / np.maximum(rms, 1e-12)).astype(np.float32)

    mu_s, sd_s, clf_s = router_ckpt["det_bundle"]
    mu_o, sd_o, clf_o = router_ckpt["mu_ocular"], router_ckpt["sd_ocular"], router_ckpt["clf_ocular"]
    gmode = str(router_ckpt["selected_gate_mode"])
    p_low = float(router_ckpt["selected_p_low"])
    gamma = float(router_ckpt["selected_gamma"])

    f_spec = s16.extract_window_detector_features(x_norm)
    f_oc = s44.extract_ocular_kinematic_features(x_norm)
    p_spec = clf_s.predict_proba(np.nan_to_num((f_spec - mu_s) / sd_s))[:, 1].astype(np.float64)
    p_ocular = clf_o.predict_proba(np.nan_to_num((f_oc - mu_o[None, :]) / sd_o[None, :]))[:, 1].astype(np.float64)
    p_m4 = s44.combine_conjoint_prob(p_spec, p_ocular, gmode).astype(np.float64)

    w_spec = s42.soft_dte_margin_weight(p_spec, p_low=p_low, gamma=gamma).astype(np.float64)
    w_m4_orig = s42.soft_dte_margin_weight(p_m4, p_low=p_low, gamma=gamma).astype(np.float64)

    # Variant 1: M4_OcFloor (affirmative frontal ocular corroboration required; zero edit when p_ocular < p_oc_floor)
    p_oc_floor = float(gate_params["p_oc_floor"])
    p_low_prot = float(gate_params["p_low_prot"])
    gamma_prot = float(gate_params["gamma_prot"])
    oc_ramp = np.clip((p_ocular - p_oc_floor) / max(1e-6, 0.70 - p_oc_floor), 0.0, 1.0)
    w_base_prot = s42.soft_dte_margin_weight(p_m4, p_low=p_low_prot, gamma=gamma_prot).astype(np.float64)
    w_ocfloor = w_base_prot * oc_ramp

    # Variant 2: M4_Prot (adds DEV4-calibrated posterior theta/alpha slowing attenuation)
    r_ta = compute_window_log_theta_alpha_ratio(x_norm)
    tau_ta = float(gate_params["dev4_ec_r_ta_p85"])
    slope_ta = float(gate_params["slow_attenuation_slope"])
    # Smooth attenuation: ~1 when r_ta <= tau_ta, decays smoothly when posterior theta/alpha exceeds DEV4 EC p85
    # Unless ocular evidence is overwhelmingly strong (p_ocular >= 0.85, clear active blinking!)
    slow_excess = np.maximum(0.0, r_ta - tau_ta)
    g_slow = np.exp(-slope_ta * slow_excess)
    strong_oc_override = np.clip((p_ocular - 0.80) / 0.15, 0.0, 1.0)
    g_eff = g_slow + (1.0 - g_slow) * 0.5 * strong_oc_override
    w_prot = w_ocfloor * g_eff
    p_prot_eff = p_m4 * (p_ocular >= p_oc_floor).astype(np.float64) * g_eff

    return {
        "p_spec": p_spec,
        "p_ocular": p_ocular,
        "p_m4": p_m4,
        "r_ta": r_ta,
        "g_slow": g_eff,
        "w_spec": w_spec,
        "w_m4_orig": w_m4_orig,
        "w_ocfloor": w_ocfloor,
        "w_prot": w_prot,
        "p_prot_eff": p_prot_eff,
    }


def calibrate_protgate_strictly_on_dev4(d4: Any, ok_dev: np.ndarray, router_ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Calibrate protection gate thresholds STRICTLY on DEV4 (zero external exposure!) + verify scale invariance."""
    print("\n=== [STEP 57 | PART 1] Calibrating Protection Gate STRICTLY on DEV4 + Scale-Invariance Proof ===", flush=True)
    idx_dev = np.flatnonzero(ok_dev)
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_tr = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_tr = d4["len_eo_sub8"][idx_dev].astype(int)

    ec_wins = np.concatenate([xec_tr[i, : lec_tr[i]] for i in range(len(idx_dev))], axis=0)
    eo_wins = np.concatenate([xeo_tr[i, : leo_tr[i]] for i in range(len(idx_dev))], axis=0)

    r_ta_ec = compute_window_log_theta_alpha_ratio(ec_wins)
    r_ta_eo = compute_window_log_theta_alpha_ratio(eo_wins)
    p85_ec = float(np.percentile(r_ta_ec, 85.0))
    p90_ec = float(np.percentile(r_ta_ec, 90.0))
    med_ec = float(np.median(r_ta_ec))
    med_eo = float(np.median(r_ta_eo))

    gate_params = {
        "calibrated_on": "DEV4_only_zero_external_exposure",
        "n_dev4_subjects": int(len(idx_dev)),
        "n_dev4_ec_windows": int(len(ec_wins)),
        "n_dev4_eo_windows": int(len(eo_wins)),
        "dev4_ec_r_ta_median": round(med_ec, 4),
        "dev4_eo_r_ta_median": round(med_eo, 4),
        "dev4_ec_r_ta_p85": round(p85_ec, 4),
        "dev4_ec_r_ta_p90": round(p90_ec, 4),
        "p_oc_floor": 0.45,        # Require non-trivial frontal ocular-EMG support before editing
        "p_low_prot": 0.20,        # Mildly raised dead-zone vs 0.15
        "gamma_prot": 1.5,         # Same power scaling as locked M4
        "slow_attenuation_slope": 1.25,  # Smooth exp attenuation above DEV4 EC 85th pct log(theta/alpha)
    }

    # Verify EXACT positive scale invariance on 32 DEV4 windows across c in {0.01, 0.5, 10.0, 100.0}
    test_w = eo_wins[:32].copy()
    ref_out = score_router_variants_windows(test_w, router_ckpt, gate_params)
    max_scale_diff = 0.0
    for c_scale in (0.01, 0.5, 10.0, 100.0):
        sc_out = score_router_variants_windows(test_w * c_scale, router_ckpt, gate_params)
        for k in ("p_spec", "p_ocular", "p_m4", "r_ta", "w_m4_orig", "w_ocfloor", "w_prot"):
            max_scale_diff = max(max_scale_diff, float(np.max(np.abs(sc_out[k] - ref_out[k]))))
    gate_params["scale_invariance_max_abs_diff_0p01_to_100x"] = float(max_scale_diff)
    assert max_scale_diff < 1e-6, f"Scale invariance violated: {max_scale_diff}"

    # Check DEV4 EC false-active rate vs DEV4 EO active rate (sanity check on dev set)
    sc_ec = score_router_variants_windows(ec_wins[::4], router_ckpt, gate_params)
    sc_eo = score_router_variants_windows(eo_wins[::4], router_ckpt, gate_params)
    gate_params["dev4_sanity_check"] = {
        "dev4_ec_active_w_gt0": {
            "M4_Orig": round(float(np.mean(sc_ec["w_m4_orig"] > 0)), 4),
            "M4_OcFloor": round(float(np.mean(sc_ec["w_ocfloor"] > 0)), 4),
            "M4_Prot": round(float(np.mean(sc_ec["w_prot"] > 0)), 4),
        },
        "dev4_eo_active_w_gt0": {
            "M4_Orig": round(float(np.mean(sc_eo["w_m4_orig"] > 0)), 4),
            "M4_OcFloor": round(float(np.mean(sc_eo["w_ocfloor"] > 0)), 4),
            "M4_Prot": round(float(np.mean(sc_eo["w_prot"] > 0)), 4),
        },
        "dev4_eo_mean_w": {
            "M4_Orig": round(float(np.mean(sc_eo["w_m4_orig"])), 4),
            "M4_OcFloor": round(float(np.mean(sc_eo["w_ocfloor"])), 4),
            "M4_Prot": round(float(np.mean(sc_eo["w_prot"])), 4),
        },
    }
    print(
        f"  [DEV4 GATE CALIB] tau_ta_p85={p85_ec:.3f} | scale_inv_max_diff={max_scale_diff:.2e} | "
        f"DEV4 EC active: Orig={gate_params['dev4_sanity_check']['dev4_ec_active_w_gt0']['M4_Orig']:.3f} -> "
        f"Prot={gate_params['dev4_sanity_check']['dev4_ec_active_w_gt0']['M4_Prot']:.3f} | "
        f"DEV4 EO mean w: Orig={gate_params['dev4_sanity_check']['dev4_eo_mean_w']['M4_Orig']:.3f} -> "
        f"Prot={gate_params['dev4_sanity_check']['dev4_eo_mean_w']['M4_Prot']:.3f}",
        flush=True,
    )
    OUT_GATE_JSON.write_text(json.dumps(gate_params, indent=2), encoding="utf-8")
    return gate_params


def apply_soft_gate_mix_batch(
    X_raw: np.ndarray,
    X_edit: np.ndarray,
    L: np.ndarray,
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    weight_key: str,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Apply per-window soft blending `(1 - w)*X_raw + w*X_edit` with exact CAR, returning blended array & stats."""
    N = len(L)
    out = np.zeros_like(X_raw, dtype=np.float32)
    all_w, all_p, all_peff = [], [], []
    for i in range(N):
        li = int(L[i])
        if li <= 0:
            continue
        sc = score_router_variants_windows(X_raw[i, :li], router_ckpt, gate_params)
        w = sc[weight_key].astype(np.float32)
        mix = (1.0 - w[:, None, None]) * X_raw[i, :li] + w[:, None, None] * X_edit[i, :li]
        mix -= mix.mean(axis=1, keepdims=True)
        out[i, :li] = mix
        all_w.append(w)
        all_p.append(sc["p_m4"])
        all_peff.append(sc["p_prot_eff"])
    w_cat = np.concatenate(all_w) if all_w else np.zeros((1,))
    p_cat = np.concatenate(all_p) if all_p else np.zeros((1,))
    pe_cat = np.concatenate(all_peff) if all_peff else np.zeros((1,))
    stats = {
        "frac_active_w_gt0": round(float(np.mean(w_cat > 0.0)), 4),
        "mean_w": round(float(np.mean(w_cat)), 4),
        "median_w": round(float(np.median(w_cat)), 4),
        "frac_pm4_ge050": round(float(np.mean(p_cat >= 0.50)), 4),
        "frac_pprot_ge050": round(float(np.mean(pe_cat >= 0.50)), 4),
    }
    return out, stats


def apply_discard_eo_batch(
    X_raw: np.ndarray,
    L: np.ndarray,
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    prob_key: str,
    thr: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Keep windows with prob < thr; if all windows discarded for a subject, fallback to keeping lowest-prob window (tracks exclusion rate)."""
    N, E_max, C, T = X_raw.shape
    out = np.zeros_like(X_raw, dtype=np.float32)
    L_out = np.zeros(N, dtype=int)
    n_fallback = 0
    tot_kept, tot_wins = 0, 0
    for i in range(N):
        li = int(L[i])
        if li <= 0:
            continue
        sc = score_router_variants_windows(X_raw[i, :li], router_ckpt, gate_params)
        pr = sc[prob_key]
        keep = np.flatnonzero(pr < thr)
        tot_wins += li
        if len(keep) == 0:
            n_fallback += 1
            keep = np.array([int(np.argmin(pr))], dtype=int)
        tot_kept += len(keep)
        out[i, : len(keep)] = X_raw[i, keep]
        L_out[i] = len(keep)
    return out, L_out, {
        "n_hard_excluded_fallback": int(n_fallback),
        "hard_exclusion_rate": round(float(n_fallback / max(1, N)), 4),
        "window_retention_rate": round(float(tot_kept / max(1, tot_wins)), 4),
    }


def _subset_metrics(
    preds: Dict[str, np.ndarray],
    age_true: np.ndarray,
    oracle_preds: Dict[str, np.ndarray],
    models: Tuple[str, ...],
    mask: np.ndarray,
) -> Dict[str, Any]:
    y = age_true[mask]
    per_m = {m: float(mean_absolute_error(y, preds[m][mask])) for m in models}
    ens = np.mean([preds[m][mask] for m in models], axis=0)
    ens_or = np.mean([oracle_preds[m][mask] for m in models], axis=0)
    r_m = float(np.mean([np.corrcoef(y, preds[m][mask])[0, 1] for m in models if np.std(preds[m][mask]) > 1e-8]))
    return {
        "n": int(np.sum(mask)),
        "mean_mae": round(float(np.mean(list(per_m.values()))), 4),
        "signed_err": round(float(np.mean(ens - y)), 4),
        "mean_r": round(r_m, 4),
        "ws_icc_vs_ec": round(float(s17.icc_a1(ens, ens_or)), 4) if len(y) >= 4 else None,
        "per_model_mae": {m: round(v, 4) for m, v in per_m.items()},
    }


def _subj_err(preds: Dict[str, np.ndarray], y: np.ndarray, models: Tuple[str, ...]) -> np.ndarray:
    return np.mean([np.abs(preds[m] - y) for m in models], axis=0)


# =============================================================================
# PART 2: EXT5 <50 vs >=50 + SAME-ROUTER FAIR COMPARISON + 5-NON-FM SENSITIVITY
# =============================================================================
def run_ext5_sol_remediation(
    d4: Any,
    z5: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 57 | PART 2] EXT5 <50 vs >=50 + Same-Router Fair Comparison + 5-Non-FM Audit ===", flush=True)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    if smoke:
        idx_dev = idx_dev[:120]
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_tr = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_tr = d4["len_eo_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    pid_tr = d4["anon_person_id"][idx_dev].astype(int)

    n_e5 = 40 if smoke else len(z5["age"])
    xec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    lec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    leo5 = z5["len_eo_sub8"][:n_e5].astype(int)
    age5 = z5["age"][:n_e5].astype(np.float64)
    site5 = np.array([str(c) for c in z5["cohort_code"][:n_e5].tolist()])

    w_full_eo = s24.apply_car(s42.synth_eo2ec_v4(xeo5, leo5, b_v4_dev4, device)["WaveEdit_v4_ZS"], leo5)
    w_blind_ec = s24.apply_car(s42.synth_eo2ec_v4(xec5, lec5, b_v4_dev4, device)["WaveEdit_v4_ZS"], lec5)

    # Same-router arms on EO and EC
    w_auto_orig_eo, st_orig_eo = apply_soft_gate_mix_batch(xeo5, w_full_eo, leo5, router_ckpt, gate_params, "w_m4_orig")
    w_auto_ocfl_eo, st_ocfl_eo = apply_soft_gate_mix_batch(xeo5, w_full_eo, leo5, router_ckpt, gate_params, "w_ocfloor")
    w_auto_prot_eo, st_prot_eo = apply_soft_gate_mix_batch(xeo5, w_full_eo, leo5, router_ckpt, gate_params, "w_prot")

    w_auto_orig_ec, st_orig_ec = apply_soft_gate_mix_batch(xec5, w_blind_ec, lec5, router_ckpt, gate_params, "w_m4_orig")
    w_auto_prot_ec, st_prot_ec = apply_soft_gate_mix_batch(xec5, w_blind_ec, lec5, router_ckpt, gate_params, "w_prot")

    w_disc_orig_eo, l_disc_orig_eo, st_disc_orig_eo = apply_discard_eo_batch(xeo5, leo5, router_ckpt, gate_params, "p_m4", thr=0.50)
    w_disc_prot_eo, l_disc_prot_eo, st_disc_prot_eo = apply_discard_eo_batch(xeo5, leo5, router_ckpt, gate_params, "p_prot_eff", thr=0.50)

    # Fit exact SEED=20261214 Single-EC & Pooled-2N-Full 10-decoder bundles
    f7_ec_tr, cov_ec_tr = s50._extract_stateless_7_and_cov(xec_tr, lec_tr, fm_args)
    f7_eo_tr, cov_eo_tr = s50._extract_stateless_7_and_cov(xeo_tr, leo_tr, fm_args)
    m_ec = s54b._fit_10_reg_fair(xec_tr, lec_tr, age_tr, f7_ec_tr, cov_ec_tr, device, cnn_epochs, SEED + 10)

    X_2n = np.concatenate([xec_tr, xeo_tr], axis=0)
    L_2n = np.concatenate([lec_tr, leo_tr], axis=0)
    y_2n = np.concatenate([age_tr, age_tr], axis=0)
    g_2n = np.concatenate([pid_tr, pid_tr], axis=0)
    sw_2n = np.full(len(y_2n), 0.5, dtype=np.float64)
    f7_2n, cov_2n = s54b._concat_f7(f7_ec_tr, cov_ec_tr, f7_eo_tr, cov_eo_tr)
    m_2n = s54b._fit_10_reg_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, cnn_epochs, SEED + 41, groups=g_2n, sample_weight=sw_2n)
    # Fix Pooled-2N CNN internal val split to strictly group by participant ID (zero EC/EO subject leakage!)
    for ci, arch in enumerate(("EEGNet", "ShallowConvNet")):
        m_2n["cnns"][arch] = s24.train_eeg_cnn(
            arch, X_2n, L_2n, y_2n, "reg", device, epochs=cnn_epochs, seed=SEED + 41 + 31 * (ci + 1), groups_tr=g_2n
        )

    def _pred(mb, X_a, L_a, fc=None):
        if fc is None:
            fc = s50._extract_stateless_7_and_cov(X_a, L_a, fm_args)
        return s53._predict_10_from_precomputed_and_cnns(mb, X_a, L_a, fc, device, False), fc

    p_ec, fc_ec = _pred(m_ec, xec5, lec5)
    p_eo, fc_eo = _pred(m_ec, xeo5, leo5)
    p_full, fc_full = _pred(m_ec, w_full_eo, leo5)
    p_orig_eo, fc_orig_eo = _pred(m_ec, w_auto_orig_eo, leo5)
    p_ocfl_eo, _ = _pred(m_ec, w_auto_ocfl_eo, leo5)
    p_prot_eo, fc_prot_eo = _pred(m_ec, w_auto_prot_eo, leo5)
    p_orig_ec, _ = _pred(m_ec, w_auto_orig_ec, lec5)
    p_prot_ec, _ = _pred(m_ec, w_auto_prot_ec, lec5)
    p_disc_orig_eo, _ = _pred(m_ec, w_disc_orig_eo, l_disc_orig_eo)
    p_disc_prot_eo, _ = _pred(m_ec, w_disc_prot_eo, l_disc_prot_eo)

    p_2n_ec, _ = _pred(m_2n, xec5, lec5, fc_ec)
    p_2n_eo, _ = _pred(m_2n, xeo5, leo5, fc_eo)
    p_2n_full_eo, _ = _pred(m_2n, w_full_eo, leo5, fc_full)
    p_2n_orig_eo, _ = _pred(m_2n, w_auto_orig_eo, leo5, fc_orig_eo)
    p_2n_prot_eo, _ = _pred(m_2n, w_auto_prot_eo, leo5, fc_prot_eo)

    # Constant DEV4 scalar shift baseline
    p_d4_ec = s53._predict_10_from_precomputed_and_cnns(m_ec, xec_tr, lec_tr, (f7_ec_tr, cov_ec_tr), device, False)
    p_d4_eo = s53._predict_10_from_precomputed_and_cnns(m_ec, xeo_tr, leo_tr, (f7_eo_tr, cov_eo_tr), device, False)
    d4_bias = {m: float(np.mean(p_d4_eo[m] - p_d4_ec[m])) for m in ALL10_MODELS}
    p_const_shift = {m: p_eo[m] - d4_bias[m] for m in ALL10_MODELS}
    mean_age_tr = float(np.mean(age_tr))

    arms = {
        "Native_EC": p_ec,
        "Raw_EO": p_eo,
        "ConstBiasShift_EO": p_const_shift,
        "Full_WaveEdit_v4_EO": p_full,
        "Auto_M4Orig_EO": p_orig_eo,
        "Auto_M4OcFloor_EO": p_ocfl_eo,
        "Auto_M4Prot_EO": p_prot_eo,
        "DiscardEO_M4Orig_EO": p_disc_orig_eo,
        "DiscardEO_M4Prot_EO": p_disc_prot_eo,
        "Auto_M4Orig_EC": p_orig_ec,
        "Auto_M4Prot_EC": p_prot_ec,
        "Pooled2N_RawEO": p_2n_eo,
        "Pooled2N_FullV4_EO": p_2n_full_eo,
        "Pooled2N_AutoM4Orig_EO": p_2n_orig_eo,
        "Pooled2N_AutoM4Prot_EO": p_2n_prot_eo,
    }
    or_map = {k: (p_2n_ec if k.startswith("Pooled2N") else p_ec) for k in arms}

    masks = {
        "all_n260": np.ones(len(age5), dtype=bool),
        "age_lt50": age5 < 50.0,
        "age_ge50": age5 >= 50.0,
        "older_pd_site_ds003490": site5 == "ds003490",
    }

    summary_all10 = {}
    summary_nonfm5 = {}
    const_mean_by_stratum = {}
    for sname, msk in masks.items():
        if int(np.sum(msk)) == 0:
            continue
        const_mean_by_stratum[sname] = {
            "n": int(np.sum(msk)),
            "age_mean_sd": [round(float(np.mean(age5[msk])), 2), round(float(np.std(age5[msk])), 2)],
            "const_dev4_mean_age_mae": round(float(mean_absolute_error(age5[msk], np.full(int(np.sum(msk)), mean_age_tr))), 4),
            "const_dev4_mean_age_signed": round(float(np.mean(mean_age_tr - age5[msk])), 4),
        }
        summary_all10[sname] = {ak: _subset_metrics(av, age5, or_map[ak], ALL10_MODELS, msk) for ak, av in arms.items()}
        summary_nonfm5[sname] = {ak: _subset_metrics(av, age5, or_map[ak], NON_FM_5, msk) for ak, av in arms.items()}

    # Paired bootstrap contrasts (All-10 AND Non-FM-5, Overall + <50 + >=50)
    contrast_specs = [
        ("Full_WaveEdit_v4_EO", "Raw_EO"),
        ("Full_WaveEdit_v4_EO", "Pooled2N_RawEO"),
        ("Auto_M4Orig_EO", "Raw_EO"),
        ("Auto_M4Orig_EO", "Pooled2N_RawEO"),
        ("Auto_M4Orig_EO", "DiscardEO_M4Orig_EO"),
        ("Auto_M4Prot_EO", "Raw_EO"),
        ("Auto_M4Prot_EO", "Auto_M4Orig_EO"),
        ("Auto_M4Prot_EO", "Pooled2N_RawEO"),
        ("Auto_M4Prot_EO", "DiscardEO_M4Prot_EO"),
        ("Auto_M4OcFloor_EO", "Raw_EO"),
        ("Auto_M4OcFloor_EO", "Auto_M4Orig_EO"),
        ("Pooled2N_AutoM4Orig_EO", "Pooled2N_RawEO"),
        ("Pooled2N_AutoM4Prot_EO", "Pooled2N_RawEO"),
        ("Pooled2N_FullV4_EO", "Pooled2N_RawEO"),
    ]
    contrasts_out: Dict[str, Any] = {}
    for mset_name, mset in (("all10", ALL10_MODELS), ("nonfm5", NON_FM_5)):
        contrasts_out[mset_name] = {}
        errs = {ak: _subj_err(av, age5, mset) for ak, av in arms.items()}
        for sname in ("all_n260", "age_lt50", "age_ge50"):
            msk = masks[sname]
            if int(np.sum(msk)) < 5:
                continue
            contrasts_out[mset_name][sname] = {
                f"{a}_minus_{b}": s55._paired_boot_diff(errs[a][msk], errs[b][msk], n_boot, SEED + 500 + idx)
                for idx, (a, b) in enumerate(contrast_specs)
            }

    a10 = summary_all10["all_n260"]
    n5 = summary_nonfm5["all_n260"]
    g50 = summary_all10.get("age_ge50", {})
    l50 = summary_all10.get("age_lt50", {})
    print(
        f"  [EXT5 ALL-10] Raw={a10['Raw_EO']['mean_mae']:.2f} | FullV4={a10['Full_WaveEdit_v4_EO']['mean_mae']:.2f} | "
        f"AutoOrig={a10['Auto_M4Orig_EO']['mean_mae']:.2f} | AutoProt={a10['Auto_M4Prot_EO']['mean_mae']:.2f} | "
        f"DiscOrig={a10['DiscardEO_M4Orig_EO']['mean_mae']:.2f} | Pool2N={a10['Pooled2N_RawEO']['mean_mae']:.2f}",
        flush=True,
    )
    print(
        f"  [EXT5 NON-FM-5] Raw={n5['Raw_EO']['mean_mae']:.2f} | FullV4={n5['Full_WaveEdit_v4_EO']['mean_mae']:.2f} | "
        f"AutoOrig={n5['Auto_M4Orig_EO']['mean_mae']:.2f} | AutoProt={n5['Auto_M4Prot_EO']['mean_mae']:.2f} | "
        f"Pool2N={n5['Pooled2N_RawEO']['mean_mae']:.2f} | EC={n5['Native_EC']['mean_mae']:.2f}",
        flush=True,
    )
    if g50 and l50:
        print(
            f"  [EXT5 STRATA] <50: Raw={l50['Raw_EO']['mean_mae']:.2f} -> Orig={l50['Auto_M4Orig_EO']['mean_mae']:.2f} / "
            f"Prot={l50['Auto_M4Prot_EO']['mean_mae']:.2f} / Full={l50['Full_WaveEdit_v4_EO']['mean_mae']:.2f} | "
            f">=50: Raw={g50['Raw_EO']['mean_mae']:.2f} ({g50['Raw_EO']['signed_err']:+.2f}) -> "
            f"Orig={g50['Auto_M4Orig_EO']['mean_mae']:.2f} ({g50['Auto_M4Orig_EO']['signed_err']:+.2f}) / "
            f"Prot={g50['Auto_M4Prot_EO']['mean_mae']:.2f} ({g50['Auto_M4Prot_EO']['signed_err']:+.2f}) / "
            f"Full={g50['Full_WaveEdit_v4_EO']['mean_mae']:.2f}",
            flush=True,
        )
    return {
        "gate_activation_stats": {
            "EO_M4Orig": st_orig_eo,
            "EO_M4OcFloor": st_ocfl_eo,
            "EO_M4Prot": st_prot_eo,
            "EC_M4Orig": st_orig_ec,
            "EC_M4Prot": st_prot_ec,
            "Discard_M4Orig_EO": st_disc_orig_eo,
            "Discard_M4Prot_EO": st_disc_prot_eo,
        },
        "strata_const_baseline": const_mean_by_stratum,
        "all10_by_stratum": summary_all10,
        "nonfm5_by_stratum": summary_nonfm5,
        "contrasts": contrasts_out,
    }


# =============================================================================
# PART 3: SAME-SITE UNCONFOUNDED PD (ds003490, n=49, 25 PD / 24 HC, 5-FOLD CV)
# =============================================================================
def run_samesite_pd_ds003490(
    z5: Any,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
) -> Dict[str, Any]:
    print("\n=== [STEP 57 | PART 3] Same-Site Unconfounded PD (ds003490, n=49, 25 PD / 24 HC, 5-Fold Subject CV) ===", flush=True)
    m_pd = np.array([str(c) for c in z5["cohort_code"]]) == "ds003490"
    x_ec = s24.apply_car(z5["X_ec_sub8"][m_pd].astype(np.float32), z5["len_ec_sub8"][m_pd].astype(int))
    l_ec = z5["len_ec_sub8"][m_pd].astype(int)
    x_eo = s24.apply_car(z5["X_eo_sub8"][m_pd].astype(np.float32), z5["len_eo_sub8"][m_pd].astype(int))
    l_eo = z5["len_eo_sub8"][m_pd].astype(int)
    y = (np.array([str(v) for v in z5["label_code"][m_pd]]) == "PARKINSON").astype(int)
    n_sub = len(y)
    assert n_sub == 49 and int(y.sum()) == 25, f"Unexpected ds003490 counts: n={n_sub}, pd={y.sum()}"

    w_eo2ec = s24.apply_car(s42.synth_eo2ec_v4(x_eo, l_eo, b_v4_dev4, device)["WaveEdit_v4_ZS"], l_eo)
    w_ec2eo = s24.apply_car(s42.synth_ec2eo_v4(x_ec, l_ec, b_v4_dev4, device), l_ec)
    w_auto_orig_eo, st_pd_orig = apply_soft_gate_mix_batch(x_eo, w_eo2ec, l_eo, router_ckpt, gate_params, "w_m4_orig")
    w_auto_prot_eo, st_pd_prot = apply_soft_gate_mix_batch(x_eo, w_eo2ec, l_eo, router_ckpt, gate_params, "w_prot")

    # Pre-extract 7 stateless backbones + SPD cov ONCE for all 6 waveform arrays!
    fc_ec = s50._extract_stateless_7_and_cov(x_ec, l_ec, fm_args)
    fc_eo = s50._extract_stateless_7_and_cov(x_eo, l_eo, fm_args)
    fc_eo2ec = s50._extract_stateless_7_and_cov(w_eo2ec, l_eo, fm_args)
    fc_ec2eo = s50._extract_stateless_7_and_cov(w_ec2eo, l_ec, fm_args)
    fc_orig = s50._extract_stateless_7_and_cov(w_auto_orig_eo, l_eo, fm_args)
    fc_prot = s50._extract_stateless_7_and_cov(w_auto_prot_eo, l_eo, fm_args)

    def _slice_fc(fc, idx):
        return ({k: v[idx] for k, v in fc[0].items()}, fc[1][idx])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 77)
    out_dirs = {}

    for dtag, x_tr_all, l_tr_all, fc_tr_all, te_dict in (
        (
            "Train_EC_Test_EO_SameSite",
            x_ec, l_ec, fc_ec,
            {
                "Recorded_EC": (x_ec, l_ec, fc_ec),
                "Raw_EO": (x_eo, l_eo, fc_eo),
                "WaveEdit_v4": (w_eo2ec, l_eo, fc_eo2ec),
                "Auto_M4Orig": (w_auto_orig_eo, l_eo, fc_orig),
                "Auto_M4Prot": (w_auto_prot_eo, l_eo, fc_prot),
            },
        ),
        (
            "Train_EO_Test_EC_SameSite",
            x_eo, l_eo, fc_eo,
            {
                "Recorded_EO": (x_eo, l_eo, fc_eo),
                "Raw_EC": (x_ec, l_ec, fc_ec),
                "WaveEdit_v4": (w_ec2eo, l_ec, fc_ec2eo),
            },
        ),
    ):
        oof_preds = {ak: {m: np.zeros(n_sub, dtype=np.float64) for m in ALL10_MODELS} for ak in te_dict}
        for fi, (itr, ite) in enumerate(skf.split(np.arange(n_sub), y)):
            f7_tr, cov_tr = _slice_fc(fc_tr_all, itr)
            mb = s54b._fit_10_clf_fair(x_tr_all[itr], l_tr_all[itr], y[itr], f7_tr, cov_tr, device, cnn_epochs, SEED + 700 + fi)
            for ak, (x_te_all, l_te_all, fc_te_all) in te_dict.items():
                p_fold = s53._predict_10_from_precomputed_and_cnns(mb, x_te_all[ite], l_te_all[ite], _slice_fc(fc_te_all, ite), device, is_clf=True)
                for m in ALL10_MODELS:
                    oof_preds[ak][m][ite] = p_fold[m]

        dir_res = {"arms_all10": {}, "arms_nonfm5": {}, "contrasts_all10": {}}
        for ak, pm in oof_preds.items():
            for mtag, mlist in (("arms_all10", ALL10_MODELS), ("arms_nonfm5", NON_FM_5)):
                decs = [s55._murphy_brier_decomposition(y, pm[m]) for m in mlist]
                dir_res[mtag][ak] = {
                    "mean_auroc": round(float(np.mean([roc_auc_score(y, pm[m]) for m in mlist])), 4),
                    "mean_brier": round(float(np.mean([d["brier"] for d in decs])), 4),
                    "mean_reliability": round(float(np.mean([d["reliability"] for d in decs])), 4),
                    "mean_resolution": round(float(np.mean([d["resolution"] for d in decs])), 4),
                    "mean_uncertainty": round(float(np.mean([d["uncertainty"] for d in decs])), 4),
                    "mean_cal_slope": round(float(np.mean([d["cal_slope"] for d in decs])), 4),
                    "mean_cal_intercept": round(float(np.mean([d["cal_intercept"] for d in decs])), 4),
                }
        # Paired bootstrap contrasts vs Raw
        raw_k = "Raw_EO" if "Raw_EO" in oof_preds else "Raw_EC"
        for ak in oof_preds:
            if ak == raw_k:
                continue
            rng = np.random.default_rng(SEED + 750)
            da_l, db_l = [], []
            for _ in range(n_boot):
                bi = rng.integers(0, n_sub, size=n_sub)
                if len(np.unique(y[bi])) < 2:
                    continue
                da = np.mean([roc_auc_score(y[bi], oof_preds[ak][m][bi]) - roc_auc_score(y[bi], oof_preds[raw_k][m][bi]) for m in ALL10_MODELS])
                db = np.mean([brier_score_loss(y[bi], oof_preds[ak][m][bi]) - brier_score_loss(y[bi], oof_preds[raw_k][m][bi]) for m in ALL10_MODELS])
                da_l.append(da); db_l.append(db)
            da_arr, db_arr = np.asarray(da_l), np.asarray(db_l)
            pa = float(2.0 * min(np.mean(da_arr <= 0), np.mean(da_arr >= 0))) if len(da_arr) else 1.0
            pb = float(2.0 * min(np.mean(db_arr <= 0), np.mean(db_arr >= 0))) if len(db_arr) else 1.0
            dir_res["contrasts_all10"][f"{ak}_minus_{raw_k}"] = {
                "delta_auroc": round(float(dir_res["arms_all10"][ak]["mean_auroc"] - dir_res["arms_all10"][raw_k]["mean_auroc"]), 4),
                "ci95_auroc": [round(float(np.percentile(da_arr, 2.5)), 4), round(float(np.percentile(da_arr, 97.5)), 4)],
                "p_auroc": round(max(1.0 / (len(da_arr) + 1), min(1.0, pa)), 4),
                "delta_brier": round(float(dir_res["arms_all10"][ak]["mean_brier"] - dir_res["arms_all10"][raw_k]["mean_brier"]), 4),
                "ci95_brier": [round(float(np.percentile(db_arr, 2.5)), 4), round(float(np.percentile(db_arr, 97.5)), 4)],
                "p_brier": round(max(1.0 / (len(db_arr) + 1), min(1.0, pb)), 4),
            }
        out_dirs[dtag] = dir_res
        print(
            f"  [SAME-SITE PD {dtag}] Raw={dir_res['arms_all10'][raw_k]['mean_auroc']:.4f}/{dir_res['arms_all10'][raw_k]['mean_brier']:.4f} | "
            f"WaveEdit={dir_res['arms_all10']['WaveEdit_v4']['mean_auroc']:.4f}/{dir_res['arms_all10']['WaveEdit_v4']['mean_brier']:.4f} "
            f"(dBrier={dir_res['contrasts_all10'][f'WaveEdit_v4_minus_{raw_k}']['delta_brier']:+.4f}, P={dir_res['contrasts_all10'][f'WaveEdit_v4_minus_{raw_k}']['p_brier']:.4f})",
            flush=True,
        )
    return {"n": n_sub, "n_pd": int(y.sum()), "n_hc": int(n_sub - y.sum()), "router_stats": {"M4Orig": st_pd_orig, "M4Prot": st_pd_prot}, "directions": out_dirs}


# =============================================================================
# PART 4: GREEK DEMENTIA SAFETY AUDIT + EXACT FLIP DIRECTIONS (n = 88)
# =============================================================================
def _compute_iaf_and_theta_alpha(X: np.ndarray, L: np.ndarray, fs: float = 200.0) -> Tuple[np.ndarray, np.ndarray]:
    """Per-subject posterior theta/alpha ratio & occipital IAF (Hz)."""
    N = len(L)
    ta_out = np.zeros(N, dtype=np.float64)
    iaf_out = np.zeros(N, dtype=np.float64)
    for i in range(N):
        li = int(L[i])
        w = X[i, :li].astype(np.float64)
        w = w - w.mean(axis=1, keepdims=True)
        freqs, psd = signal.welch(w, fs=fs, window="hann", nperseg=400, noverlap=200, axis=-1)
        m_th = (freqs >= 4.0) & (freqs < 8.0)
        m_al = (freqs >= 8.0) & (freqs <= 13.0)
        m_iaf = (freqs >= 6.0) & (freqs <= 13.5)
        p_post = np.mean(psd[:, list(POSTERIOR_IDX), :], axis=(0, 1))
        p_occ = np.mean(psd[:, list(OCC_IDX), :], axis=(0, 1))
        ta_out[i] = float(np.sum(p_post[m_th]) / (np.sum(p_post[m_al]) + 1e-12))
        f_sub = freqs[m_iaf]
        p_sub = p_occ[m_iaf]
        iaf_out[i] = float(np.sum(f_sub * p_sub) / (np.sum(p_sub) + 1e-12))
    return ta_out, iaf_out


def run_dementia_protgate_and_flips(
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
) -> Dict[str, Any]:
    print("\n=== [STEP 57 | PART 4] Greek Dementia (n=88) Protection Gate + Exact Flip Directions ===", flush=True)
    zd = np.load(EXT_CACHE / "ds004504_ds006036_ad_ftd_cn.npz", allow_pickle=True)
    x_raw = s24.apply_car(zd["x_ec"].astype(np.float32), zd["n_ep_ec"].astype(int))
    l_ep = zd["n_ep_ec"].astype(int)
    g_map = {"A": "AD", "F": "FTD", "C": "CN", "AD": "AD", "FTD": "FTD", "CN": "CN"}
    grp = np.array([g_map.get(str(g).strip(), str(g).strip()) for g in zd["group"].tolist()])
    N = len(grp)

    w_v4 = s24.apply_car(s42.synth_eo2ec_v4(x_raw, l_ep, b_v4_dev4, device)["WaveEdit_v4_ZS"], l_ep)
    variants = {
        "Raw": x_raw,
        "Spec_Only": apply_soft_gate_mix_batch(x_raw, w_v4, l_ep, router_ckpt, gate_params, "w_spec")[0],
        "M4_Orig": apply_soft_gate_mix_batch(x_raw, w_v4, l_ep, router_ckpt, gate_params, "w_m4_orig")[0],
        "M4_OcFloor": apply_soft_gate_mix_batch(x_raw, w_v4, l_ep, router_ckpt, gate_params, "w_ocfloor")[0],
        "M4_Prot": apply_soft_gate_mix_batch(x_raw, w_v4, l_ep, router_ckpt, gate_params, "w_prot")[0],
    }

    # Window-level active edit stats & biomarker shifts by group (AD, FTD, CN)
    win_stats_by_grp: Dict[str, Any] = {}
    ta_raw, iaf_raw = _compute_iaf_and_theta_alpha(x_raw, l_ep)
    biomarker_shifts: Dict[str, Any] = {}

    for gname in ("AD", "FTD", "CN"):
        idx_g = np.flatnonzero(grp == gname)
        w_spec_l, w_orig_l, w_ocfl_l, w_prot_l = [], [], [], []
        ps_l, pm4_l, pp_l = [], [], []
        for i in idx_g:
            sc = score_router_variants_windows(x_raw[i, : l_ep[i]], router_ckpt, gate_params)
            w_spec_l.append(sc["w_spec"]); w_orig_l.append(sc["w_m4_orig"])
            w_ocfl_l.append(sc["w_ocfloor"]); w_prot_l.append(sc["w_prot"])
            ps_l.append(sc["p_spec"]); pm4_l.append(sc["p_m4"]); pp_l.append(sc["p_prot_eff"])
        win_stats_by_grp[gname] = {
            "n_subjects": int(len(idx_g)),
            "n_windows": int(sum(len(a) for a in ps_l)),
            "flag_ge050": {
                "Spec_Only": round(float(np.mean(np.concatenate(ps_l) >= 0.50)), 4),
                "M4_Orig": round(float(np.mean(np.concatenate(pm4_l) >= 0.50)), 4),
                "M4_Prot": round(float(np.mean(np.concatenate(pp_l) >= 0.50)), 4),
            },
            "active_w_gt0": {
                "Spec_Only": round(float(np.mean(np.concatenate(w_spec_l) > 0.0)), 4),
                "M4_Orig": round(float(np.mean(np.concatenate(w_orig_l) > 0.0)), 4),
                "M4_OcFloor": round(float(np.mean(np.concatenate(w_ocfl_l) > 0.0)), 4),
                "M4_Prot": round(float(np.mean(np.concatenate(w_prot_l) > 0.0)), 4),
            },
            "mean_w": {
                "Spec_Only": round(float(np.mean(np.concatenate(w_spec_l))), 4),
                "M4_Orig": round(float(np.mean(np.concatenate(w_orig_l))), 4),
                "M4_OcFloor": round(float(np.mean(np.concatenate(w_ocfl_l))), 4),
                "M4_Prot": round(float(np.mean(np.concatenate(w_prot_l))), 4),
            },
            "median_w": {
                "M4_Orig": round(float(np.median(np.concatenate(w_orig_l))), 4),
                "M4_OcFloor": round(float(np.median(np.concatenate(w_ocfl_l))), 4),
                "M4_Prot": round(float(np.median(np.concatenate(w_prot_l))), 4),
            },
        }
        biomarker_shifts[gname] = {}
        for vname, x_var in variants.items():
            if vname == "Raw":
                continue
            ta_v, iaf_v = _compute_iaf_and_theta_alpha(x_var, l_ep)
            # rel L2 per subject
            l2s = []
            for i in idx_g:
                li = int(l_ep[i])
                num = np.linalg.norm(x_var[i, :li] - x_raw[i, :li])
                den = np.linalg.norm(x_raw[i, :li]) + 1e-12
                l2s.append(float(num / den))
            biomarker_shifts[gname][vname] = {
                "rel_l2_mean": round(float(np.mean(l2s)), 4),
                "delta_theta_alpha_mean": round(float(np.mean(ta_v[idx_g] - ta_raw[idx_g])), 4),
                "delta_iaf_hz_mean": round(float(np.mean(iaf_v[idx_g] - iaf_raw[idx_g])), 4),
            }

    # Frozen 10-decoder AD vs CN (n=65) & FTD vs CN (n=52): 5-fold CV trained on RAW EC, evaluated on all variants!
    fc_vars = {vn: s50._extract_stateless_7_and_cov(xv, l_ep, fm_args) for vn, xv in variants.items()}

    def _slice_fc(fc, idx):
        return ({k: v[idx] for k, v in fc[0].items()}, fc[1][idx])

    diag_audit = {}
    for task_name, pos_grp in (("AD_vs_CN", "AD"), ("FTD_vs_CN", "FTD")):
        idx_t = np.flatnonzero((grp == pos_grp) | (grp == "CN"))
        y_t = (grp[idx_t] == pos_grp).astype(int)
        n_t = len(idx_t)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 88)
        oof_p = {vn: {m: np.zeros(n_t, dtype=np.float64) for m in ALL10_MODELS} for vn in variants}
        fold_youden_thr = np.full(n_t, 0.50, dtype=np.float64)
        t_grid = np.linspace(0.15, 0.85, 71)
        for fi, (itr, ite) in enumerate(skf.split(np.arange(n_t), y_t)):
            g_tr, g_te = idx_t[itr], idx_t[ite]
            mb = s54b._fit_10_clf_fair(x_raw[g_tr], l_ep[g_tr], y_t[itr], *_slice_fc(fc_vars["Raw"], g_tr), device, cnn_epochs, SEED + 800 + fi)
            # Derive held-out Youden operating point strictly on training fold Raw predictions (zero test-label leakage!)
            p_tr_raw = s53._predict_10_from_precomputed_and_cnns(mb, x_raw[g_tr], l_ep[g_tr], _slice_fc(fc_vars["Raw"], g_tr), device, is_clf=True)
            ens_tr_raw = np.mean([p_tr_raw[m] for m in ALL10_MODELS], axis=0)
            y_tr_f = y_t[itr]
            yt_f = float(t_grid[int(np.argmax([np.mean((ens_tr_raw >= t)[y_tr_f == 1]) + np.mean((ens_tr_raw < t)[y_tr_f == 0]) - 1.0 for t in t_grid]))])
            fold_youden_thr[ite] = yt_f
            for vn, xv in variants.items():
                pf = s53._predict_10_from_precomputed_and_cnns(mb, xv[g_te], l_ep[g_te], _slice_fc(fc_vars[vn], g_te), device, is_clf=True)
                for m in ALL10_MODELS:
                    oof_p[vn][m][ite] = pf[m]

        ens_raw = np.mean([oof_p["Raw"][m] for m in ALL10_MODELS], axis=0)
        pred_raw_050 = (ens_raw >= 0.50).astype(int)
        pred_raw_y = (ens_raw >= fold_youden_thr).astype(int)

        t_res = {
            "n": int(n_t),
            "n_pos": int(y_t.sum()),
            "n_cn": int(n_t - y_t.sum()),
            "youden_thr_fold_mean": round(float(np.mean(fold_youden_thr)), 3),
            "variants": {},
        }
        for vn in variants:
            au10 = float(np.mean([roc_auc_score(y_t, oof_p[vn][m]) for m in ALL10_MODELS]))
            br10 = float(np.mean([brier_score_loss(y_t, oof_p[vn][m]) for m in ALL10_MODELS]))
            ens_v = np.mean([oof_p[vn][m] for m in ALL10_MODELS], axis=0)
            p_v_050 = (ens_v >= 0.50).astype(int)
            p_v_y = (ens_v >= fold_youden_thr).astype(int)

            # Exact flip direction counts (at thr=0.50 AND Youden threshold!)
            def _flip_detail(pr0, pr1):
                flips = pr0 != pr1
                # Direction of predicted label change + true class breakdown!
                pos_to_neg = int(np.sum((pr0 == 1) & (pr1 == 0)))
                neg_to_pos = int(np.sum((pr0 == 0) & (pr1 == 1)))
                true_pos_missed = int(np.sum((y_t == 1) & (pr0 == 1) & (pr1 == 0)))
                true_pos_gained = int(np.sum((y_t == 1) & (pr0 == 0) & (pr1 == 1)))
                true_cn_fp = int(np.sum((y_t == 0) & (pr0 == 0) & (pr1 == 1)))
                true_cn_fixed = int(np.sum((y_t == 0) & (pr0 == 1) & (pr1 == 0)))
                return {
                    "total_flips": int(np.sum(flips)),
                    "flip_rate": round(float(np.mean(flips)), 4),
                    f"pred_{pos_grp}_to_CN": pos_to_neg,
                    f"pred_CN_to_{pos_grp}": neg_to_pos,
                    f"true_{pos_grp}_flipped_to_CN_harmful": true_pos_missed,
                    f"true_{pos_grp}_flipped_to_{pos_grp}_helpful": true_pos_gained,
                    f"true_CN_flipped_to_{pos_grp}_false_pos": true_cn_fp,
                    f"true_CN_flipped_to_CN_helpful": true_cn_fixed,
                }

            # Paired bootstrap vs Raw AUROC
            p_vs_raw = None
            if vn != "Raw":
                rng = np.random.default_rng(SEED + 850)
                dl = []
                for _ in range(n_boot):
                    bi = rng.integers(0, n_t, size=n_t)
                    if len(np.unique(y_t[bi])) < 2:
                        continue
                    dl.append(np.mean([roc_auc_score(y_t[bi], oof_p[vn][m][bi]) - roc_auc_score(y_t[bi], oof_p["Raw"][m][bi]) for m in ALL10_MODELS]))
                da = np.asarray(dl)
                p_vs_raw = {
                    "delta_auroc": round(au10 - float(np.mean([roc_auc_score(y_t, oof_p["Raw"][m]) for m in ALL10_MODELS])), 4),
                    "ci95": [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)],
                    "p_two_sided": round(max(1.0 / (len(da) + 1), min(1.0, float(2.0 * min(np.mean(da <= 0), np.mean(da >= 0))))), 4),
                }
            t_res["variants"][vn] = {
                "mean10_auroc": round(au10, 4),
                "mean10_brier": round(br10, 4),
                "vs_raw": p_vs_raw,
                "flips_thr050": _flip_detail(pred_raw_050, p_v_050),
                "flips_youden": _flip_detail(pred_raw_y, p_v_y),
            }
        diag_audit[task_name] = t_res

    print(
        f"  [DEMENTIA AD active w>0] Spec={win_stats_by_grp['AD']['active_w_gt0']['Spec_Only']:.3f} | "
        f"M4Orig={win_stats_by_grp['AD']['active_w_gt0']['M4_Orig']:.3f} | "
        f"M4OcFl={win_stats_by_grp['AD']['active_w_gt0']['M4_OcFloor']:.3f} | "
        f"M4Prot={win_stats_by_grp['AD']['active_w_gt0']['M4_Prot']:.3f} (mean_w={win_stats_by_grp['AD']['mean_w']['M4_Prot']:.4f})",
        flush=True,
    )
    print(
        f"  [DEMENTIA FTD active w>0] M4Orig={win_stats_by_grp['FTD']['active_w_gt0']['M4_Orig']:.3f} -> "
        f"M4Prot={win_stats_by_grp['FTD']['active_w_gt0']['M4_Prot']:.3f} | "
        f"AD flips(0.50): Orig={diag_audit['AD_vs_CN']['variants']['M4_Orig']['flips_thr050']} | Prot={diag_audit['AD_vs_CN']['variants']['M4_Prot']['flips_thr050']}",
        flush=True,
    )
    return {"window_stats_by_group": win_stats_by_grp, "biomarker_shifts": biomarker_shifts, "diagnostic_audit": diag_audit}


# =============================================================================
# PART 5: HANGZHOU 7TH 1,065 REPEAT-VISIT PAIRS TRUE 2-STAGE CASCADE ABLATION
# =============================================================================
def _worker_load_repeat_visit(args: Tuple[int, str]) -> Dict[str, Any]:
    idx, edf_path = args
    res = s17._worker_load_psyeeg_edf((idx, edf_path))
    if not res["ok"]:
        return {"idx": idx, "ok": False}
    wins = res["wins"].astype(np.float32)
    wins = wins - wins.mean(axis=1, keepdims=True)
    return {"idx": idx, "ok": True, "wins": wins}


def run_hospital_1065_cascade_ablation(
    d4: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    device: torch.device,
    n_boot: int,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 57 | PART 5] Hangzhou 7th 1,065 Repeat-Visit Pairs: True 2-Stage Cascade Ablation ===", flush=True)
    with open(s17.PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    multi_rows = [r for r in rows if int(r.get("edf_count", "0") or 0) >= 2]
    if smoke:
        multi_rows = multi_rows[:40]

    visit_tasks, pair_map = [], []
    for anon_i, r in enumerate(multi_rows):
        pdir = s17.PSYEEG_COLLATE / r["patient_id"].strip()
        if not pdir.is_dir():
            continue
        edfs_dated = []
        for ep in pdir.glob("*.edf"):
            m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ep.stem)
            if m_dt:
                try:
                    edfs_dated.append((datetime.strptime(m_dt.group(1), "%Y-%m-%d"), ep))
                except Exception:
                    continue
        if len(edfs_dated) < 2:
            continue
        edfs_dated.sort(key=lambda t: (t[0], t[1].name))
        gap_d = (edfs_dated[-1][0] - edfs_dated[0][0]).days
        if gap_d <= 0:
            continue
        i1 = len(visit_tasks); visit_tasks.append((i1, str(edfs_dated[0][1])))
        i2 = len(visit_tasks); visit_tasks.append((i2, str(edfs_dated[-1][1])))
        pair_map.append((anon_i, i1, i2, gap_d))

    with ProcessPoolExecutor(max_workers=12) as ex:
        loaded = list(ex.map(_worker_load_repeat_visit, visit_tasks, chunksize=8))

    # Fit exact locked DEV4 EC Welch-165d + Welch-SI85d Brain-Age heads (matches step52!)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    if smoke:
        idx_dev = idx_dev[:120]
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    w165_tr = s44._extract_welch165(xec_tr, lec_tr).astype(np.float64)
    sc_w165 = StandardScaler().fit(w165_tr)
    reg_w165 = Ridge(alpha=100.0).fit(sc_w165.transform(w165_tr), age_tr)

    valid_pairs = [(i1, i2, gd) for (_, i1, i2, gd) in pair_map if loaded[i1]["ok"] and loaded[i2]["ok"]]
    strats = (
        "Raw",
        "Despike_Only",
        "Joint_SoftEdit_NoPreDespike",
        "Step52_Hybrid_M4Soft",
        "Despike_Then_M4Orig_SoftEdit",
        "Despike_Then_M4Prot_SoftEdit",
    )
    a1_d = {st: [] for st in strats}
    a2_d = {st: [] for st in strats}
    n_active_orig, n_active_prot, n_tot_w = 0, 0, 0

    def _pred_age(arr_k: np.ndarray) -> float:
        x_in = arr_k[None, :, :, :].astype(np.float32)
        l_in = np.array([len(arr_k)], dtype=int)
        f165 = s44._extract_welch165(x_in, l_in)
        return float(reg_w165.predict(sc_w165.transform(f165))[0])

    def _score_visit(w_raw: np.ndarray) -> Tuple[Dict[str, float], int, int, int]:
        K = len(w_raw)
        X1 = w_raw[None, :, :, :]
        L1 = np.array([K], dtype=int)
        # 1. Uniform despike (kappa = 1.5)
        w_desp = s24.apply_car(s7.apply_short_window_compression(X1, L1, kappa=1.5), L1)[0]
        # 2. WaveEdit on RAW (for NoPreDespike & Step52_Hybrid)
        w_v4_on_raw = s42.synth_eo2ec_v4(X1, L1, b_v4_dev4, device)["WaveEdit_v4_ZS"][0]
        sc_raw = score_router_variants_windows(w_raw, router_ckpt, gate_params)
        wm4_r = sc_raw["w_m4_orig"].astype(np.float32)
        # 3. TRUE 2-stage cascade: WaveEdit on DESPIKED + router on DESPIKED!
        X1_d = w_desp[None, :, :, :]
        w_v4_on_desp = s42.synth_eo2ec_v4(X1_d, L1, b_v4_dev4, device)["WaveEdit_v4_ZS"][0]
        sc_desp = score_router_variants_windows(w_desp, router_ckpt, gate_params)
        wm4_d = sc_desp["w_m4_orig"].astype(np.float32)
        wpr_d = sc_desp["w_prot"].astype(np.float32)

        def _blend(base, ed, w):
            m = (1.0 - w[:, None, None]) * base + w[:, None, None] * ed
            m -= m.mean(axis=1, keepdims=True)
            return m

        res_v = {
            "Raw": _pred_age(w_raw),
            "Despike_Only": _pred_age(w_desp),
            "Joint_SoftEdit_NoPreDespike": _pred_age(_blend(w_raw, w_v4_on_raw, wm4_r)),
            "Step52_Hybrid_M4Soft": _pred_age(_blend(w_desp, w_v4_on_raw, wm4_r)),
            "Despike_Then_M4Orig_SoftEdit": _pred_age(_blend(w_desp, w_v4_on_desp, wm4_d)),
            "Despike_Then_M4Prot_SoftEdit": _pred_age(_blend(w_desp, w_v4_on_desp, wpr_d)),
        }
        return res_v, int(np.sum(wm4_d > 0)), int(np.sum(wpr_d > 0)), K

    for i1, i2, _ in valid_pairs:
        r1, o1, p1, k1 = _score_visit(loaded[i1]["wins"])
        r2, o2, p2, k2 = _score_visit(loaded[i2]["wins"])
        n_active_orig += (o1 + o2); n_active_prot += (p1 + p2); n_tot_w += (k1 + k2)
        for st in strats:
            a1_d[st].append(r1[st]); a2_d[st].append(r2[st])

    out_arms = {}
    for st in strats:
        v1 = np.asarray(a1_d[st], dtype=np.float64)
        v2 = np.asarray(a2_d[st], dtype=np.float64)
        icc = float(s17.icc_a1(v1, v2))
        abs_d = float(np.mean(np.abs(v1 - v2)))
        sw2 = float(0.5 * np.mean((v1 - v2) ** 2))
        sb2 = float(max(0.0, np.var(0.5 * (v1 + v2), ddof=1) - 0.5 * sw2))
        out_arms[st] = {
            "icc_a1": round(icc, 4),
            "mean_abs_diff_yr": round(abs_d, 3),
            "sigma2_within": round(sw2, 2),
            "sigma2_between": round(sb2, 2),
        }

    # Paired bootstrap contrasts on ICC and |DeltaAge|
    contrasts = {}
    rng = np.random.default_rng(SEED + 900)
    n_p = len(valid_pairs)
    for sa, sb in (
        ("Joint_SoftEdit_NoPreDespike", "Raw"),
        ("Despike_Only", "Raw"),
        ("Despike_Then_M4Orig_SoftEdit", "Despike_Only"),
        ("Despike_Then_M4Prot_SoftEdit", "Despike_Only"),
        ("Despike_Then_M4Prot_SoftEdit", "Despike_Then_M4Orig_SoftEdit"),
        ("Despike_Then_M4Orig_SoftEdit", "Step52_Hybrid_M4Soft"),
    ):
        a1_a, a2_a = np.asarray(a1_d[sa]), np.asarray(a2_d[sa])
        a1_b, a2_b = np.asarray(a1_d[sb]), np.asarray(a2_d[sb])
        dicc, dabs = [], []
        for _ in range(n_boot):
            bi = rng.integers(0, n_p, size=n_p)
            dicc.append(s17.icc_a1(a1_a[bi], a2_a[bi]) - s17.icc_a1(a1_b[bi], a2_b[bi]))
            dabs.append(np.mean(np.abs(a1_a[bi] - a2_a[bi])) - np.mean(np.abs(a1_b[bi] - a2_b[bi])))
        dicc, dabs = np.asarray(dicc), np.asarray(dabs)
        contrasts[f"{sa}_minus_{sb}"] = {
            "delta_icc": round(float(out_arms[sa]["icc_a1"] - out_arms[sb]["icc_a1"]), 4),
            "ci95_icc": [round(float(np.percentile(dicc, 2.5)), 4), round(float(np.percentile(dicc, 97.5)), 4)],
            "p_icc": round(max(1.0 / (n_boot + 1), min(1.0, float(2.0 * min(np.mean(dicc <= 0), np.mean(dicc >= 0))))), 4),
            "delta_abs_diff": round(float(out_arms[sa]["mean_abs_diff_yr"] - out_arms[sb]["mean_abs_diff_yr"]), 3),
            "ci95_abs_diff": [round(float(np.percentile(dabs, 2.5)), 3), round(float(np.percentile(dabs, 97.5)), 3)],
            "p_abs_diff": round(max(1.0 / (n_boot + 1), min(1.0, float(2.0 * min(np.mean(dabs <= 0), np.mean(dabs >= 0))))), 4),
        }

    print(
        f"  [1065 CASCADE n={n_p}] Raw={out_arms['Raw']['icc_a1']:.3f} ({out_arms['Raw']['mean_abs_diff_yr']:.2f}) | "
        f"NoPreDesp={out_arms['Joint_SoftEdit_NoPreDespike']['icc_a1']:.3f} ({out_arms['Joint_SoftEdit_NoPreDespike']['mean_abs_diff_yr']:.2f}) | "
        f"DespOnly={out_arms['Despike_Only']['icc_a1']:.3f} ({out_arms['Despike_Only']['mean_abs_diff_yr']:.2f}) | "
        f"Desp->Orig={out_arms['Despike_Then_M4Orig_SoftEdit']['icc_a1']:.3f} ({out_arms['Despike_Then_M4Orig_SoftEdit']['mean_abs_diff_yr']:.2f}) | "
        f"Desp->Prot={out_arms['Despike_Then_M4Prot_SoftEdit']['icc_a1']:.3f} ({out_arms['Despike_Then_M4Prot_SoftEdit']['mean_abs_diff_yr']:.2f})",
        flush=True,
    )
    return {
        "n_pairs": int(n_p),
        "median_gap_days": round(float(np.median([gd for _, _, gd in valid_pairs])), 1) if valid_pairs else None,
        "despiked_active_window_frac": {
            "M4_Orig": round(float(n_active_orig / max(1, n_tot_w)), 4),
            "M4_Prot": round(float(n_active_prot / max(1, n_tot_w)), 4),
        },
        "arms": out_arms,
        "contrasts": contrasts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_3src = CKPT_V4_DIR / "waveedit_v4_3src_loco_locked.pt"
    p_router = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src), "router_dev4": _sha256_file(p_router)}
    for k, v in EXPECTED_LOCKED_SHA256.items():
        assert sha_before[k] == v, f"Lock mismatch {k}: {sha_before[k]}"

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_dev4, device)
    router_ckpt = torch.load(p_router, map_location="cpu", weights_only=False)
    ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)

    print("Loading 5 frozen EEG foundation models...", flush=True)
    lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
    ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_m = s9.load_frozen_biot(device)
    cb_m = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_sc = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_m, ep_m, biot_m, cb_m, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_m, lb_ch, ep_m, ep_cids, m200_256, biot_m, cb_m, nrvq_dec, nrvq_sc, device)

    cnn_ep = 3 if args.smoke else 15
    n_boot = 200 if args.smoke else 2000

    gate_params = calibrate_protgate_strictly_on_dev4(d4, ok_dev, router_ckpt)
    ext5_res = run_ext5_sol_remediation(d4, z5, ok_dev, b_v4_dev4, router_ckpt, gate_params, fm_args, device, cnn_ep, n_boot, args.smoke)
    pd_res = run_samesite_pd_ds003490(z5, b_v4_dev4, router_ckpt, gate_params, fm_args, device, cnn_ep, n_boot)
    dem_res = run_dementia_protgate_and_flips(b_v4_dev4, router_ckpt, gate_params, fm_args, device, cnn_ep, n_boot)
    hosp_res = run_hospital_1065_cascade_ablation(d4, ok_dev, b_v4_dev4, router_ckpt, gate_params, device, n_boot, args.smoke)

    sha_after = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src), "router_dev4": _sha256_file(p_router)}
    assert sha_before == sha_after, "Locked checkpoint mutated!"

    out = {
        "meta": {
            "step": "step57_sol_remediation_and_protgate",
            "smoke": bool(args.smoke),
            "seed": SEED,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "device": str(device),
            "locked_sha256_before": sha_before,
            "locked_sha256_after": sha_after,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "protgate_dev4_params": gate_params,
        "ext5_sol_remediation": ext5_res,
        "samesite_pd_ds003490": pd_res,
        "dementia_protgate_and_flips": dem_res,
        "hospital_1065_cascade": hosp_res,
    }
    target_path = RES_DIR / ("step57_sol_remediation_smoke.json" if args.smoke else OUT_JSON.name)
    target_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[STEP 57 COMPLETE] Saved {target_path} in {out['meta']['elapsed_sec']} s", flush=True)


if __name__ == "__main__":
    main()
