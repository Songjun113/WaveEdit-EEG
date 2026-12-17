#!/usr/bin/env python3
"""
Step 56: Single-Truth Numeric Alignment Pass (SEED = 20261214).

Eliminates ALL cross-table numeric drift by running:
  1. EXT5 Brain-Age (n = 260) on the EXACT locked `step54b` 10-decoder panel
     (`SEED = 20261214`, `_fit_10_reg_fair`, `cnn_epochs = 15`), reproducing
     `step54b_b1_ext5.json` (`Raw EO 15.841 / WaveEdit v4 13.917 / Pooled 2N 14.724 / Native EC 13.050`)
     while computing ALL comparators & ablations on that SAME panel:
       - Single-subject EA, Cohort EA, Cohort AdaBN
       - OcularClip-Only, GroupMean FIR, Indiv Stage-1 FIR (selective clip),
         Biophys-14D Despiked FIR (uniform despike + 14-D ridge, formerly Fig. 3d Lin. FIR),
         Fast NoFlow (with Fast vs Full v4 paired CI), Full WaveEdit v4
       - Single-subject CMMN, Cohort CMMN
       - Constant DEV4 scalar age-bias shift baseline (per-decoder EO-minus-EC offset learned on DEV4)
       - Dual-Frozen (EC+EO) + M4 Router, Unlabeled Auto-M4 WaveEdit, Pooled 2N + Auto-M4, Blind EC
       - Equalized-preprocessing EC decoder (trained on OcularClip EC)
       - Per-site signed error (pred - age), prediction SD, and age-stratified (<30, 30-50, >=50 yr) metrics
  2. Bidirectional Cross-Hospital PD (Site A EC n = 136 <-> Site B EO n = 149) using the EXACT
     `step52` `_fit_10_clf_source` (`SEED = 20261214`, `cnn_epochs = 15`), reproducing
     `step52_q1_q7_q8_q10_audit.json` (`Forward Raw 0.2374 -> 0.2185`; `Reverse 0.1981 -> 0.2079`)
     and computing Murphy 3-term Brier decomposition, calibration slope/intercept, and prior shift
     on THOSE EXACT SAME predictions.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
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
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
EXT_CACHE = RES_DIR / "ext_clinical_cache"
OUT_JSON = RES_DIR / "step56_unified_single_truth_alignment.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step24_xyz_stage1_sota_audit as s24
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50
import step52_q1_q7_q8_q10_envelope_tta_crosspd_state2 as s52
import step53_non_eyestate_waveform_editing_spectrum as s53
import step54a_multistate_upgrade_and_router_audit as s54a
import step54b_multistate_pooled_training_head2head as s54b
import step55_reviewer_remediation_audit as s55

# EXACT SAME SEED AS step52 AND step54b!
SEED = 20261214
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


def _predict_10_with_cohort_adabn(
    m_bundle: Dict[str, Any],
    X_te: np.ndarray,
    L_te: np.ndarray,
    fc_te: Tuple[Dict[str, np.ndarray], np.ndarray],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Exact step52 cohort feature recentering (8 backbones) + CNN AdaBN on the step54b regression bundle."""
    f7_te, cov_te = fc_te
    spd_ref_use = s54b.s14.riemannian_mean(cov_te)
    tan_te = s49._spd_tangent_general(cov_te, spd_ref_use)
    out: Dict[str, np.ndarray] = {}
    for bb in s50.BACKBONES_8:
        sc, rg, _ = m_bundle["heads_8"][bb]
        Xbb = tan_te if bb == "riemannian_spd" else f7_te[bb]
        if bb != "riemannian_spd":
            Xbb = Xbb - np.mean(Xbb, axis=0, keepdims=True) + sc.mean_[None, :]
        Xbb_s = np.nan_to_num(sc.transform(Xbb), nan=0.0, posinf=0.0, neginf=0.0)
        out[bb] = rg.predict(Xbb_s).astype(np.float64)
    for cname in CNNS:
        mc, sc_c, ymc, ysc = m_bundle["cnns"][cname]
        m_adabn = s52.adapt_cnn_adabn(mc, sc_c, X_te, L_te, device)
        p, _ = s24.infer_eeg_cnn(m_adabn, sc_c, ymc, ysc, X_te, L_te, "reg", device)
        out[cname] = p
    return out


def run_unified_ext5(
    d4: Any,
    z5: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
) -> Dict[str, Any]:
    print("\n=== [STEP 56 | PART 1] Unified EXT5 Brain-Age Single-Truth Panel (SEED=20261214, n=260) ===", flush=True)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_tr = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_tr = d4["len_eo_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    pid_tr = d4["anon_person_id"][idx_dev].astype(int)
    coh_tr = np.array([str(c) for c in d4["cohort_code"][idx_dev].tolist()])

    n_e5 = len(z5["age"])
    xec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    lec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    leo5 = z5["len_eo_sub8"][:n_e5].astype(int)
    age5 = z5["age"][:n_e5].astype(np.float64)
    site5 = np.array([str(c) for c in z5["cohort_code"][:n_e5].tolist()])

    cfg = b_v4_dev4["config"]
    xec_tr_clip = s24.apply_car(
        s42.apply_selective_ocular_compression(
            xec_tr, lec_tr, cfg["kappa_ant_ocular"], cfg["kappa_mid_front"], cfg["kappa_post_safe"], cfg["ocular_cutoff_hz"]
        ),
        lec_tr,
    )
    xec5_clip = s24.apply_car(
        s42.apply_selective_ocular_compression(
            xec5, lec5, cfg["kappa_ant_ocular"], cfg["kappa_mid_front"], cfg["kappa_post_safe"], cfg["ocular_cutoff_hz"]
        ),
        lec5,
    )

    # Fit DEV4 population shift + DEV4 Biophys-14D Despiked FIR (exact step49 M4b) + DEV4 CMMN barycenter
    M_ec_tr = s7.compute_mean_log_stft_45(xec_tr, lec_tr)
    M_eo_tr = s7.compute_mean_log_stft_45(xeo_tr, leo_tr)
    dM_pop = np.mean(M_ec_tr - M_eo_tr, axis=0)
    S_bary_ec = s55._compute_barycenter_rfft_psd(xec_tr, lec_tr)
    lp_dev4 = s49._fit_linphys_models_on_dev4(
        d4["X_ec_sub8"][ok_dev], d4["len_ec_sub8"][ok_dev].astype(int),
        d4["X_eo_sub8"][ok_dev], d4["len_eo_sub8"][ok_dev].astype(int),
    )
    w_m4b_biofir = s24.apply_car(s49.synth_linphys_waveforms_eo2ec(xeo5, leo5, lp_dev4)["M4b_Biophys14D_ZeroFIR"], leo5)

    # Synthesize all WaveEdit-v4 stages & comparators
    stages_eo = s55._synth_v4_ablation_stages(xeo5, leo5, b_v4_dev4, dM_pop, device)
    x_blind_ec = s24.apply_car(s42.synth_eo2ec_v4(xec5, lec5, b_v4_dev4, device)["WaveEdit_v4_ZS"], lec5)
    x_cmmn_single = s55._apply_cmmn(xeo5, leo5, S_bary_ec, mode="single")
    x_cmmn_cohort = s55._apply_cmmn(xeo5, leo5, S_bary_ec, mode="cohort")

    # Auto-router M4 soft-edited EO & EC
    det_b = router_ckpt["det_bundle"]
    oc_b = (router_ckpt["mu_ocular"], router_ckpt["sd_ocular"], router_ckpt["clf_ocular"])
    sel_mode = str(router_ckpt["selected_gate_mode"])
    sel_plow = float(router_ckpt["selected_p_low"])
    sel_gamma = float(router_ckpt["selected_gamma"])
    x_auto_m4_eo, st_m4_eo = s44.soft_dte_mix(xeo5, stages_eo["Full_WaveEdit_v4"], leo5, det_b, oc_b, sel_mode, sel_plow, sel_gamma)
    x_auto_m4_ec, st_m4_ec = s44.soft_dte_mix(xec5, x_blind_ec, lec5, det_b, oc_b, sel_mode, sel_plow, sel_gamma)
    x_auto_m4_eo = s24.apply_car(x_auto_m4_eo, leo5)
    x_auto_m4_ec = s24.apply_car(x_auto_m4_ec, lec5)
    peff_eo_list, w_eo_list = s55._score_m4_windows_per_subject(xeo5, leo5, router_ckpt)
    peff_eo_sub = np.array([float(np.mean(p)) for p in peff_eo_list], dtype=np.float64)

    # Extract DEV4 features & fit EXACT step54b models (IDENTICAL SEED+10, SEED+41!)
    f7_ec_tr, cov_ec_tr = s50._extract_stateless_7_and_cov(xec_tr, lec_tr, fm_args)
    f7_eo_tr, cov_eo_tr = s50._extract_stateless_7_and_cov(xeo_tr, leo_tr, fm_args)
    f7_ec_tr_clip, cov_ec_tr_clip = s50._extract_stateless_7_and_cov(xec_tr_clip, lec_tr, fm_args)

    m_ec = s54b._fit_10_reg_fair(xec_tr, lec_tr, age_tr, f7_ec_tr, cov_ec_tr, device, cnn_epochs, SEED + 10)
    m_eo = s54b._fit_10_reg_fair(xeo_tr, leo_tr, age_tr, f7_eo_tr, cov_eo_tr, device, cnn_epochs, SEED + 11)
    m_ec_clip = s54b._fit_10_reg_fair(xec_tr_clip, lec_tr, age_tr, f7_ec_tr_clip, cov_ec_tr_clip, device, cnn_epochs, SEED + 12)

    # Single-subject EA and Cohort EA source models trained on same DEV4 EC with SEED+10
    xec_tr_sea = s52.apply_single_subject_ea(xec_tr, lec_tr)
    xeo5_sea = s52.apply_single_subject_ea(xeo5, leo5)
    f7_sea_tr, cov_sea_tr = s50._extract_stateless_7_and_cov(xec_tr_sea, lec_tr, fm_args)
    m_ec_sea = s54b._fit_10_reg_fair(xec_tr_sea, lec_tr, age_tr, f7_sea_tr, cov_sea_tr, device, cnn_epochs, SEED + 10)

    xec_tr_cea, _ = s52.apply_cohort_ea(xec_tr, lec_tr)
    xeo5_cea, _ = s52.apply_cohort_ea(xeo5, leo5)
    f7_cea_tr, cov_cea_tr = s50._extract_stateless_7_and_cov(xec_tr_cea, lec_tr, fm_args)
    m_ec_cea = s54b._fit_10_reg_fair(xec_tr_cea, lec_tr, age_tr, f7_cea_tr, cov_cea_tr, device, cnn_epochs, SEED + 10)

    # Pooled 1N (50/50 EO/EC, 3 random assignments) + Pooled 2N matched updates + Pooled 2N full epochs (EXACT step54b!)
    p_1n_ec_list, p_1n_eo_list = [], []
    m_1n_list = []
    for sd_i in range(3):
        Xm, Lm, f7m, covm = s54b._mix_1n_50_50(xec_tr, lec_tr, f7_ec_tr, cov_ec_tr, xeo_tr, leo_tr, f7_eo_tr, cov_eo_tr, coh_tr, SEED + 20 + sd_i)
        m_1n_list.append(s54b._fit_10_reg_fair(Xm, Lm, age_tr, f7m, covm, device, cnn_epochs, SEED + 30 + sd_i))

    X_2n = np.concatenate([xec_tr, xeo_tr], axis=0)
    L_2n = np.concatenate([lec_tr, leo_tr], axis=0)
    y_2n = np.concatenate([age_tr, age_tr], axis=0)
    g_2n = np.concatenate([pid_tr, pid_tr], axis=0)
    sw_2n = np.full(len(y_2n), 0.5, dtype=np.float64)
    f7_2n, cov_2n = s54b._concat_f7(f7_ec_tr, cov_ec_tr, f7_eo_tr, cov_eo_tr)
    m_2n_match = s54b._fit_10_reg_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, max(2, cnn_epochs // 2), SEED + 40, groups=g_2n, sample_weight=sw_2n)
    m_2n_full = s54b._fit_10_reg_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, cnn_epochs, SEED + 41, groups=g_2n, sample_weight=sw_2n)

    def _pred_all(model_bundle, X_arr, L_arr):
        f7_a, cov_a = s50._extract_stateless_7_and_cov(X_arr, L_arr, fm_args)
        return s53._predict_10_from_precomputed_and_cnns(model_bundle, X_arr, L_arr, (f7_a, cov_a), device, False), (f7_a, cov_a)

    # Predictions on EXT5
    p_ec_on_ec, fc_ec5 = _pred_all(m_ec, xec5, lec5)
    p_ec_on_eo, fc_eo5 = _pred_all(m_ec, xeo5, leo5)
    p_eo_on_eo = s53._predict_10_from_precomputed_and_cnns(m_eo, xeo5, leo5, fc_eo5, device, False)

    # Constant DEV4 scalar age-shift baseline: subtract mean(m_ec(EO_dev4) - m_ec(EC_dev4)) per decoder!
    p_dev4_ec = s53._predict_10_from_precomputed_and_cnns(m_ec, xec_tr, lec_tr, (f7_ec_tr, cov_ec_tr), device, False)
    p_dev4_eo = s53._predict_10_from_precomputed_and_cnns(m_ec, xeo_tr, leo_tr, (f7_eo_tr, cov_eo_tr), device, False)
    dev4_eo_bias = {m: float(np.mean(p_dev4_eo[m] - p_dev4_ec[m])) for m in ALL10_MODELS}
    p_const_shift_eo = {m: p_ec_on_eo[m] - dev4_eo_bias[m] for m in ALL10_MODELS}

    p_sea, _ = _pred_all(m_ec_sea, xeo5_sea, leo5)
    p_cea, _ = _pred_all(m_ec_cea, xeo5_cea, leo5)
    p_adabn = _predict_10_with_cohort_adabn(m_ec, xeo5, leo5, fc_eo5, device)

    p_clip, fc_clip = _pred_all(m_ec, stages_eo["OcularClip_Only"], leo5)
    p_gmfir, fc_gmfir = _pred_all(m_ec, stages_eo["GroupMean_FIR"], leo5)
    p_ifir, fc_ifir = _pred_all(m_ec, stages_eo["Indiv_Stage1_FIR"], leo5)
    p_biofir, _ = _pred_all(m_ec, w_m4b_biofir, leo5)
    p_fast, fc_fast = _pred_all(m_ec, stages_eo["Fast_NoFlow"], leo5)
    p_full, fc_full = _pred_all(m_ec, stages_eo["Full_WaveEdit_v4"], leo5)
    p_full_adabn = _predict_10_with_cohort_adabn(m_ec, stages_eo["Full_WaveEdit_v4"], leo5, fc_full, device)
    p_cmmn_s, _ = _pred_all(m_ec, x_cmmn_single, leo5)
    p_cmmn_c, _ = _pred_all(m_ec, x_cmmn_cohort, leo5)
    p_auto_eo, fc_auto_eo = _pred_all(m_ec, x_auto_m4_eo, leo5)
    p_auto_ec, _ = _pred_all(m_ec, x_auto_m4_ec, lec5)
    p_blind_ec, _ = _pred_all(m_ec, x_blind_ec, lec5)

    for m_1n in m_1n_list:
        p_1n_ec_list.append(s53._predict_10_from_precomputed_and_cnns(m_1n, xec5, lec5, fc_ec5, device, False))
        p_1n_eo_list.append(s53._predict_10_from_precomputed_and_cnns(m_1n, xeo5, leo5, fc_eo5, device, False))
    p_1n_ec = {m: np.mean([d[m] for d in p_1n_ec_list], axis=0) for m in ALL10_MODELS}
    p_1n_eo = {m: np.mean([d[m] for d in p_1n_eo_list], axis=0) for m in ALL10_MODELS}
    p_2nm_ec = s53._predict_10_from_precomputed_and_cnns(m_2n_match, xec5, lec5, fc_ec5, device, False)
    p_2nm_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_match, xeo5, leo5, fc_eo5, device, False)

    p_2nf_ec = s53._predict_10_from_precomputed_and_cnns(m_2n_full, xec5, lec5, fc_ec5, device, False)
    p_2nf_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_full, xeo5, leo5, fc_eo5, device, False)
    p_2nf_auto_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_full, x_auto_m4_eo, leo5, fc_auto_eo, device, False)
    p_2nf_full_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_full, stages_eo["Full_WaveEdit_v4"], leo5, fc_full, device, False)

    p_dual_soft = {m: (1.0 - peff_eo_sub) * p_ec_on_eo[m] + peff_eo_sub * p_eo_on_eo[m] for m in ALL10_MODELS}
    sw_hard = (peff_eo_sub >= 0.50).astype(np.float64)
    p_dual_hard = {m: (1.0 - sw_hard) * p_ec_on_eo[m] + sw_hard * p_eo_on_eo[m] for m in ALL10_MODELS}

    # Equalized Clip-EC decoder
    p_ecclip_on_ecclip, _ = _pred_all(m_ec_clip, xec5_clip, lec5)
    p_ecclip_on_clip = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["OcularClip_Only"], leo5, fc_clip, device, False)
    p_ecclip_on_gmfir = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["GroupMean_FIR"], leo5, fc_gmfir, device, False)
    p_ecclip_on_ifir = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["Indiv_Stage1_FIR"], leo5, fc_ifir, device, False)
    p_ecclip_on_full = s53._predict_10_from_precomputed_and_cnns(m_ec_clip, stages_eo["Full_WaveEdit_v4"], leo5, fc_full, device, False)

    arms_main = {
        "Oracle_SingleEC_on_EC": p_ec_on_ec,
        "Raw_EO": p_ec_on_eo,
        "SingleSubj_EA_EO": p_sea,
        "Cohort_EA_EO": p_cea,
        "Cohort_AdaBN_EO": p_adabn,
        "ConstBiasShift_EO": p_const_shift_eo,
        "OcularClip_Only_EO": p_clip,
        "GroupMean_FIR_EO": p_gmfir,
        "Indiv_Stage1_FIR_EO": p_ifir,
        "Biophys14D_Despiked_FIR_EO": p_biofir,
        "Fast_NoFlow_EO": p_fast,
        "Full_WaveEdit_v4_EO": p_full,
        "Full_WaveEdit_v4_plus_AdaBN_EO": p_full_adabn,
        "SingleSubj_CMMN_EO": p_cmmn_s,
        "Cohort_CMMN_EO": p_cmmn_c,
        "AutoRouter_M4_WaveEdit_EO": p_auto_eo,
        "AutoRouter_M4_WaveEdit_EC": p_auto_ec,
        "Blind_WaveEdit_on_EC": p_blind_ec,
        "DualFrozen_OracleEO_on_EO": p_eo_on_eo,
        "DualFrozen_M4_SoftPeff_EO": p_dual_soft,
        "DualFrozen_M4_Hard050_EO": p_dual_hard,
        "Pooled_1N_50_50_RawEO": p_1n_eo,
        "Pooled_1N_50_50_on_EC": p_1n_ec,
        "Pooled_2N_MatchedUpd_RawEO": p_2nm_eo,
        "Pooled_2N_MatchedUpd_on_EC": p_2nm_ec,
        "Pooled_2N_Full_RawEO": p_2nf_eo,
        "Pooled_2N_Full_on_EC": p_2nf_ec,
        "Pooled_2N_Full_AutoM4_EO": p_2nf_auto_eo,
        "Pooled_2N_Full_WaveEdit_EO": p_2nf_full_eo,
    }
    oracle_map = {
        k: (p_1n_ec if k.startswith("Pooled_1N") else (p_2nm_ec if k.startswith("Pooled_2N_Matched") else (p_2nf_ec if k.startswith("Pooled_2N_Full") else p_ec_on_ec)))
        for k in arms_main
    }
    summaries = {k: s55._reg_metrics_10(v, age5, oracle_map[k]) for k, v in arms_main.items()}
    # Add signed error (mean10(pred - age)) & prediction SD to each arm
    for k, v in arms_main.items():
        ens_p = np.mean([v[m] for m in ALL10_MODELS], axis=0)
        summaries[k]["mean10_signed_err"] = round(float(np.mean(ens_p - age5)), 4)
        summaries[k]["ens10_pred_mean_sd"] = [round(float(np.mean(ens_p)), 3), round(float(np.std(ens_p, ddof=1)), 3)]

    const_mean_mae = float(mean_absolute_error(age5, np.full_like(age5, np.mean(age_tr))))
    errs = {k: s55._subject_mean10_abs_err(v, age5) for k, v in arms_main.items()}

    contrast_pairs = [
        ("Full_WaveEdit_v4_EO", "Raw_EO"),
        ("Full_WaveEdit_v4_EO", "SingleSubj_EA_EO"),
        ("Full_WaveEdit_v4_EO", "Cohort_EA_EO"),
        ("Full_WaveEdit_v4_EO", "Cohort_AdaBN_EO"),
        ("Full_WaveEdit_v4_EO", "ConstBiasShift_EO"),
        ("OcularClip_Only_EO", "Raw_EO"),
        ("GroupMean_FIR_EO", "OcularClip_Only_EO"),
        ("Indiv_Stage1_FIR_EO", "GroupMean_FIR_EO"),
        ("Biophys14D_Despiked_FIR_EO", "Raw_EO"),
        ("Full_WaveEdit_v4_EO", "Biophys14D_Despiked_FIR_EO"),
        ("Fast_NoFlow_EO", "Indiv_Stage1_FIR_EO"),
        ("Full_WaveEdit_v4_EO", "Fast_NoFlow_EO"),
        ("Full_WaveEdit_v4_EO", "Indiv_Stage1_FIR_EO"),
        ("Full_WaveEdit_v4_EO", "GroupMean_FIR_EO"),
        ("Full_WaveEdit_v4_EO", "OcularClip_Only_EO"),
        ("Full_WaveEdit_v4_EO", "SingleSubj_CMMN_EO"),
        ("Full_WaveEdit_v4_EO", "Cohort_CMMN_EO"),
        ("Full_WaveEdit_v4_EO", "DualFrozen_OracleEO_on_EO"),
        ("Full_WaveEdit_v4_EO", "Pooled_1N_50_50_RawEO"),
        ("Full_WaveEdit_v4_EO", "Pooled_2N_MatchedUpd_RawEO"),
        ("Full_WaveEdit_v4_EO", "Pooled_2N_Full_RawEO"),
        ("Pooled_1N_50_50_on_EC", "Oracle_SingleEC_on_EC"),
        ("Pooled_2N_MatchedUpd_on_EC", "Oracle_SingleEC_on_EC"),
        ("Pooled_2N_Full_on_EC", "Oracle_SingleEC_on_EC"),
        ("AutoRouter_M4_WaveEdit_EO", "Raw_EO"),
        ("AutoRouter_M4_WaveEdit_EO", "Pooled_2N_Full_RawEO"),
        ("AutoRouter_M4_WaveEdit_EO", "DualFrozen_M4_SoftPeff_EO"),
        ("Pooled_2N_Full_AutoM4_EO", "Pooled_2N_Full_RawEO"),
        ("Pooled_2N_Full_WaveEdit_EO", "Pooled_2N_Full_RawEO"),
        ("AutoRouter_M4_WaveEdit_EC", "Oracle_SingleEC_on_EC"),
        ("Blind_WaveEdit_on_EC", "Oracle_SingleEC_on_EC"),
    ]
    contrasts = {f"{a}_minus_{b}": s55._paired_boot_diff(errs[a], errs[b], n_boot, SEED + 100 + idx) for idx, (a, b) in enumerate(contrast_pairs)}

    # Equalized Clip-EC summary
    arms_eq = {
        "ECClip_on_ECClip": p_ecclip_on_ecclip,
        "ECClip_on_OcularClipEO": p_ecclip_on_clip,
        "ECClip_on_GroupMeanFIR": p_ecclip_on_gmfir,
        "ECClip_on_IndivStage1FIR": p_ecclip_on_ifir,
        "ECClip_on_FullWaveEditV4": p_ecclip_on_full,
    }
    eq_summaries = {k: s55._reg_metrics_10(v, age5, p_ecclip_on_ecclip) for k, v in arms_eq.items()}
    eq_errs = {k: s55._subject_mean10_abs_err(v, age5) for k, v in arms_eq.items()}
    eq_contrasts = {
        f"{a}_minus_{b}": s55._paired_boot_diff(eq_errs[a], eq_errs[b], n_boot, SEED + 200 + idx)
        for idx, (a, b) in enumerate([
            ("ECClip_on_GroupMeanFIR", "ECClip_on_OcularClipEO"),
            ("ECClip_on_IndivStage1FIR", "ECClip_on_GroupMeanFIR"),
            ("ECClip_on_FullWaveEditV4", "ECClip_on_IndivStage1FIR"),
            ("ECClip_on_FullWaveEditV4", "ECClip_on_OcularClipEO"),
        ])
    }

    # Per-site signed error, MAE, and age-stratified (<30, 30-50, >=50 yr) breakdown!
    key_arms_sub = ["Oracle_SingleEC_on_EC", "Raw_EO", "ConstBiasShift_EO", "Biophys14D_Despiked_FIR_EO", "Full_WaveEdit_v4_EO", "AutoRouter_M4_WaveEdit_EO", "Pooled_2N_Full_RawEO", "Blind_WaveEdit_on_EC"]
    per_site: Dict[str, Any] = {}
    for st in sorted(np.unique(site5).tolist()):
        m = site5 == st
        per_site[st] = {
            "n": int(np.sum(m)),
            "age_mean_sd": [round(float(np.mean(age5[m])), 2), round(float(np.std(age5[m])), 2)],
            "mae": {ak: round(float(np.mean(errs[ak][m])), 4) for ak in key_arms_sub},
            "signed_err": {
                ak: round(float(np.mean(np.mean([arms_main[ak][mm][m] for mm in ALL10_MODELS], axis=0) - age5[m])), 4)
                for ak in key_arms_sub
            },
        }
    age_strata: Dict[str, Any] = {}
    for slabel, smask in [("<30 yr", age5 < 30.0), ("30-50 yr", (age5 >= 30.0) & (age5 < 50.0)), (">=50 yr", age5 >= 50.0)]:
        age_strata[slabel] = {
            "n": int(np.sum(smask)),
            "age_mean": round(float(np.mean(age5[smask])), 2),
            "mae": {ak: round(float(np.mean(errs[ak][smask])), 4) for ak in key_arms_sub},
            "signed_err": {
                ak: round(float(np.mean(np.mean([arms_main[ak][mm][smask] for mm in ALL10_MODELS], axis=0) - age5[smask])), 4)
                for ak in key_arms_sub
            },
            "delta_full_v4_minus_raw": s55._paired_boot_diff(errs["Full_WaveEdit_v4_EO"][smask], errs["Raw_EO"][smask], n_boot, SEED + 310),
        }

    print(
        f"  [PARITY CHECK vs step54b] EC={summaries['Oracle_SingleEC_on_EC']['mean10_mae']:.4f} (exp 13.050) | "
        f"RawEO={summaries['Raw_EO']['mean10_mae']:.4f} (exp 15.841) | "
        f"FullV4={summaries['Full_WaveEdit_v4_EO']['mean10_mae']:.4f} (exp 13.917) | "
        f"Pool2N={summaries['Pooled_2N_Full_RawEO']['mean10_mae']:.4f} (exp 14.724) | "
        f"Pool2N+V4={summaries['Pooled_2N_Full_WaveEdit_EO']['mean10_mae']:.4f} (exp 13.504)",
        flush=True,
    )
    print(
        f"  [ABLATION] Clip={summaries['OcularClip_Only_EO']['mean10_mae']:.2f} | GrpFIR={summaries['GroupMean_FIR_EO']['mean10_mae']:.2f} | "
        f"IndS1FIR={summaries['Indiv_Stage1_FIR_EO']['mean10_mae']:.2f} | Bio14DespFIR={summaries['Biophys14D_Despiked_FIR_EO']['mean10_mae']:.2f} | "
        f"Fast={summaries['Fast_NoFlow_EO']['mean10_mae']:.2f} | FullV4={summaries['Full_WaveEdit_v4_EO']['mean10_mae']:.2f} | "
        f"ConstShift={summaries['ConstBiasShift_EO']['mean10_mae']:.2f} (DEV4 mean bias={np.mean(list(dev4_eo_bias.values())):+.2f} yr)",
        flush=True,
    )
    return {
        "seed": SEED,
        "n_ext5": int(n_e5),
        "dev4_mean_age_constant_baseline_mae": round(const_mean_mae, 4),
        "dev4_mean10_eo_minus_ec_pred_bias_yr": round(float(np.mean(list(dev4_eo_bias.values()))), 4),
        "arms": summaries,
        "contrasts": contrasts,
        "equalized_clip_ec_decoder": {"arms": eq_summaries, "contrasts": eq_contrasts},
        "per_site_breakdown": per_site,
        "age_stratified_breakdown": age_strata,
    }


def run_unified_pd(
    b_v4_dev4: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
) -> Dict[str, Any]:
    print("\n=== [STEP 56 | PART 2] Unified Cross-Hospital PD Calibration Decomp (SEED=20261214 == step52) ===", flush=True)
    z_ec = np.load(EXT_CACHE / "ds007526_ec_pd.npz", allow_pickle=True)
    z_eo = np.load(EXT_CACHE / "ds004584_eo_pd.npz", allow_pickle=True)
    x_ec, l_ec, y_ec = s24.apply_car(z_ec["x"].astype(np.float32), z_ec["n_ep"].astype(int)), z_ec["n_ep"].astype(int), z_ec["y"].astype(int)
    x_eo, l_eo, y_eo = s24.apply_car(z_eo["x"].astype(np.float32), z_eo["n_ep"].astype(int)), z_eo["n_ep"].astype(int), z_eo["y"].astype(int)

    pd_out: Dict[str, Any] = {
        "seed": SEED,
        "siteA_ds007526_ec": {"n": int(len(y_ec)), "n_pd": int(np.sum(y_ec == 1)), "prevalence": round(float(np.mean(y_ec)), 4)},
        "siteB_ds004584_eo": {"n": int(len(y_eo)), "n_pd": int(np.sum(y_eo == 1)), "prevalence": round(float(np.mean(y_eo)), 4)},
    }
    for dtag, x_s, l_s, y_s, x_t, l_t, y_t, is_eo2ec in (
        ("SiteA_EC_to_SiteB_EO", x_ec, l_ec, y_ec, x_eo, l_eo, y_eo, True),
        ("SiteB_EO_to_SiteA_EC", x_eo, l_eo, y_eo, x_ec, l_ec, y_ec, False),
    ):
        # EXACT step52 call & seed (`SEED + 201` where `SEED = 20261214`!)
        locked_std = s52._fit_10_clf_source(x_s, l_s, y_s, fm_args, device, cnn_epochs, SEED + 201)
        # Note: step52 line 743 does NOT apply_car after synth_eo2ec_v4 / synth_ec2eo_v4; mirror EXACTLY!
        w_v4_t = s42.synth_eo2ec_v4(x_t, l_t, b_v4_dev4, device)["WaveEdit_v4_ZS"] if is_eo2ec else s42.synth_ec2eo_v4(x_t, l_t, b_v4_dev4, device)
        pm_raw = s52._predict_10_clf_target(locked_std, x_t, l_t, fm_args, device)
        pm_v4 = s52._predict_10_clf_target(locked_std, w_v4_t, l_t, fm_args, device)
        pm_adabn = s52._predict_10_clf_target(locked_std, x_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="adabn")
        pm_v4_adabn = s52._predict_10_clf_target(locked_std, w_v4_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="adabn")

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
            per_dec = [s55._murphy_brier_decomposition(y_t, pm[m]) for m in ALL10_MODELS]
            dir_out[aname] = {
                "mean10_auroc": round(float(np.mean([roc_auc_score(y_t, pm[m]) for m in ALL10_MODELS])), 4),
                "mean10_brier": round(float(np.mean([d["brier"] for d in per_dec])), 4),
                "mean10_reliability": round(float(np.mean([d["reliability"] for d in per_dec])), 4),
                "mean10_resolution": round(float(np.mean([d["resolution"] for d in per_dec])), 4),
                "mean10_uncertainty": round(float(np.mean([d["uncertainty"] for d in per_dec])), 4),
                "mean10_cal_slope": round(float(np.mean([d["cal_slope"] for d in per_dec])), 4),
                "mean10_cal_intercept": round(float(np.mean([d["cal_intercept"] for d in per_dec])), 4),
                "ens10_decomp": s55._murphy_brier_decomposition(y_t, ens_p),
            }
        pd_out[dtag] = dir_out
        print(
            f"  [PARITY CHECK {dtag}] Raw={dir_out['Raw']['mean10_auroc']:.4f}/{dir_out['Raw']['mean10_brier']:.4f} | "
            f"PriorShift={dir_out['Raw_OraclePriorShift']['mean10_brier']:.4f} | "
            f"WaveEdit={dir_out['WaveEdit_v4']['mean10_auroc']:.4f}/{dir_out['WaveEdit_v4']['mean10_brier']:.4f} "
            f"(rel={dir_out['WaveEdit_v4']['mean10_reliability']:.4f}, res={dir_out['WaveEdit_v4']['mean10_resolution']:.4f}) | "
            f"AdaBN={dir_out['Cohort_AdaBN']['mean10_auroc']:.4f}/{dir_out['Cohort_AdaBN']['mean10_brier']:.4f} | "
            f"WE+AdaBN={dir_out['WaveEdit_v4_plus_AdaBN']['mean10_brier']:.4f}",
            flush=True,
        )
    return pd_out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_3src = CKPT_V4_DIR / "waveedit_v4_3src_loco_locked.pt"
    p_router = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src), "router_dev4": _sha256_file(p_router)}
    assert sha_before["v4_dev4"] == EXPECTED_LOCKED_SHA256["v4_dev4"]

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

    prev_pd = None
    if OUT_JSON.exists():
        try:
            prev_pd = json.loads(OUT_JSON.read_text(encoding="utf-8")).get("unified_cross_hospital_pd")
        except Exception:
            prev_pd = None

    res = {
        "meta": {
            "step": "step56_unified_single_truth_alignment",
            "seed": SEED,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "device": str(device),
            "locked_sha256_before": sha_before,
        },
        "unified_ext5_panel": run_unified_ext5(d4, z5, ok_dev, b_v4_dev4, router_ckpt, fm_args, device, cnn_epochs=15, n_boot=2000),
        "unified_cross_hospital_pd": prev_pd if prev_pd is not None else run_unified_pd(b_v4_dev4, fm_args, device, cnn_epochs=15),
    }
    sha_after = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src), "router_dev4": _sha256_file(p_router)}
    assert sha_before == sha_after
    res["meta"]["locked_sha256_after"] = sha_after
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[STEP 56 COMPLETE] Saved {OUT_JSON} in {res['meta']['elapsed_sec']} s", flush=True)


if __name__ == "__main__":
    main()
