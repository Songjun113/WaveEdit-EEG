#!/usr/bin/env python3
"""
Step 25B (Stage 2 — Z8 Unannotated Hospital `PsyEEG` Safety/Tail-Risk/Rogan-Gladen Audit + Cross-Subject Data Scaling Curve):

Part A (`Z8` Unannotated Hospital `PsyEEG`, N=1,000 stratified unique first-visit patients, read-only, ZERO PII):
  - Loads BIT-EXACT frozen DEV4 `WaveEdit-v3` checkpoint (`waveedit_v3_dev4_locked.pt`, `weights_only=True`).
  - Compares L0 `Raw_Unannotated`, L1 `FastICA_EOG`, L1 `ASR`, L1 `Despike_Only`, L3 `Blind_WaveEdit_v3`,
    and L3 `Soft_pEO_DtE_WaveEdit_v3` across ALL 10 models (`welch_165d`, `welch_si85d`, `riemannian_spd`,
    `EEGNet`, `ShallowConvNet`, + ALL 5 frozen FMs!).
  - Reports:
      1. Zero-shot Cross-Center Brain Age (`DEV4 EC -> PsyEEG`, ALL patients + High-EO `>=30%` patients),
      2. Per-patient Tail-Risk Harm-Rate Audit (`P(err_increase > 2 yr / 5 yr)`, `benefit > 2 yr`, `P95 abs err`),
      3. Rogan-Gladen Prevalence Debiasing of real-world hospital EO contamination using DEV4 LOCO Sensitivity & Specificity,
      4. In-hospital 5-fold person-stratified CV `Schizophrenia vs Anxiety` (`AUROC` & `Brier`, 8 feature backbones).

Part B (Cross-Subject Generalization Data Scaling Curve — `N_train ∈ {100, 300, 800, 2,137}` × 3 Seeds):
  - Trains the EXACT frozen `WaveEdit-v3` architecture (zero hyperparameter changes!) on equal-cohort person-isolated
    subsets of size `N ∈ {100, 300, 800}` (3 random seeds each) + full `N=2,137` locked reference.
  - Evaluates generalization on BOTH unseen `EXT5` (`N=260`, 10-model Brain Age + SPD + Neurophys + Z7 ID)
    AND untouched independent `osf_f6pw3` (`N=43` baseline MDD, SPD + Neurophys + Z7 ID).

Hard Boundaries:
  - Launched via `gpu-queue`; NEVER mutates `CUDA_VISIBLE_DEVICES`.
  - Strictly READ-ONLY on `/data0` & `${WAVEEDIT_HOSPITAL_A_ROOT}`; ZERO PII saved; ZERO manuscript/decisions edits.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step17_psyeeg_9284_hospital_deployment as s17
import step18_psyeeg_ablation_and_5fm as s18
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24d2_waveedit_v3_pareto_audit as d2
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step25a_xyz_stage2_clinical_and_osf_confirmatory as s25a

SEED = 20261204
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
PSYEEG_INDEX = Path("${WAVEEDIT_HOSPITAL_A_ROOT}/docs/eeg_index.csv")
PSYEEG_COLLATE = Path("${WAVEEDIT_HOSPITAL_A_ROOT}/collate")

PSY_ARMS = ("Raw_Unannotated", "FastICA_EOG", "ASR", "Despike_Only", "Blind_WaveEdit_v3", "Soft_pEO_DtE_WaveEdit_v3")


def compute_tail_risk_audit(age_true: np.ndarray, pred_method: np.ndarray, pred_raw: np.ndarray) -> Dict[str, float]:
    """Per-patient safety & tail-risk harm-rate audit relative to untouched Raw."""
    ae_m = np.abs(pred_method - age_true)
    ae_r = np.abs(pred_raw - age_true)
    delta = ae_m - ae_r  # >0 means method hurt patient; <0 means method helped patient
    return {
        "mae": round(float(np.mean(ae_m)), 4),
        "r": round(float(np.corrcoef(pred_method, age_true)[0, 1]), 4) if float(np.std(pred_method)) > 1e-8 else 0.0,
        "p95_abs_err": round(float(np.percentile(ae_m, 95)), 4),
        "harm_gt2_rate": round(float(np.mean(delta > 2.0)), 4),
        "harm_gt5_rate": round(float(np.mean(delta > 5.0)), 4),
        "benefit_gt2_rate": round(float(np.mean(delta < -2.0)), 4),
        "benefit_gt5_rate": round(float(np.mean(delta < -5.0)), 4),
        "net_gt2_gain_rate": round(float(np.mean(delta < -2.0) - np.mean(delta > 2.0)), 4),
    }


def encode_8_backbones_all_windows(
    X: np.ndarray, lengths: np.ndarray, spd_ref_mean: np.ndarray, fm_args: tuple, max_ep: int
) -> Dict[str, np.ndarray]:
    """
    EXACT same preprocessing & pooling as `s21.encode_all7_exact` / `s7.encode_frozen_fms` (bit-exact match
    to DEV4 `age_heads_8`!), but averaging over ALL `min(lengths[i], max_ep)` strided windows instead of capping at 2!
    """
    lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device = fm_args
    W = s7.extract_welch_and_morphology(X, lengths)
    Z_ep, Z_lb = s7.encode_frozen_fms(X, lengths, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device, max_ep=max_ep)
    N = X.shape[0]
    Z_biot = np.zeros((N, 256), dtype=np.float32)
    Z_cb = np.zeros((N, 200), dtype=np.float32)
    Z_nrvq = np.zeros((N, 512), dtype=np.float32)
    with torch.no_grad():
        for i in range(N):
            L = min(int(lengths[i]), max_ep)
            if L <= 0:
                continue
            blk = X[i, :L].astype(np.float32)
            blk = blk - blk.mean(axis=1, keepdims=True)
            xb = torch.from_numpy(s9.ch16_to_biot_bipolar(blk)).to(device)
            Z_biot[i] = biot_model(xb, return_features=True)["features"].mean(dim=0).cpu().numpy()
            xc = torch.from_numpy(blk / 100.0).to(device)
            fc = cbramod_model(xc, return_features=True)["features"]
            if fc.ndim == 4:
                fc = fc.mean(dim=(1, 2))
            elif fc.ndim == 3:
                fc = fc.mean(dim=1)
            Z_cb[i] = fc.mean(dim=0).cpu().numpy()
            xn = torch.from_numpy(s9.ch16_to_tracka19_car(blk, nrvq_scale)).to(device)
            ls = nrvq_dec.encode_zpre(xn)
            Z_nrvq[i] = torch.cat([lk.mean(dim=(2, 3)) for lk in ls], dim=-1).mean(dim=0).cpu().numpy()
    covs = s14.compute_spd_covariances(X, lengths, shrink=0.05)
    return {
        "welch_165d": W["feat_165"],
        "welch_si85d": W["feat_si85"],
        "riemannian_spd": s14.tangent_space_project(covs, spd_ref_mean).astype(np.float64),
        "frozen_eegpt": Z_ep,
        "frozen_labram": Z_lb,
        "frozen_biot": Z_biot.astype(np.float64),
        "frozen_cbramod": Z_cb.astype(np.float64),
        "frozen_neurorvq": Z_nrvq.astype(np.float64),
    }


def apply_waveedit_v3_single_recording(wins_np: np.ndarray, bundle: Dict[str, Any], device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply frozen single-subject zero-shot WaveEdit-v3 AND pure Despike_Only to `(K, 16, 800)` uV windows
    of a single unannotated hospital recording. Returns `(w_despike, w_edit_v3)`.
    """
    K = int(wins_np.shape[0])
    X_1 = wins_np[None, :, :, :].astype(np.float32)  # (1, K, 16, 800)
    L_1 = np.array([K], dtype=np.int32)
    cfg = bundle.get("config", s24e.V3_CONFIG)

    w_desp = s24.apply_car(s7.apply_short_window_compression(X_1, L_1, kappa=cfg["despike_kappa_fwd"]), L_1)[0]

    M_eo = s7.compute_mean_log_stft_45(X_1, L_1)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    dM_r = s7.predict_ridge(bundle["m_r_tr"], M_eo_inv_3d.reshape(1, 720)).reshape(1, 16, 45)
    dM_m = d2.predict_resmlp_1hz(bundle["resmlp_fwd"], bundle["mu_x_fwd"], bundle["sd_x_fwd"], M_eo_inv_3d, dM_r, device)
    dM_cal = s21.apply_alpha_var_calib(dM_m, bundle["mu_cal_fwd"], bundle["sc_cal_fwd"])
    X_mlp = s7.synthesize_Aprime_2(X_1, L_1, M_eo, dM_cal, kappa=cfg["despike_kappa_fwd"])
    X_f05 = d2.apply_controlled_det_flow(bundle["m_flow_fwd"], X_mlp, L_1, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    w_edit = q_eq.apply_waveedit_equiv(bundle["m_we"], X_f05, L_1, device)[0]
    return w_desp.astype(np.float32), w_edit.astype(np.float32)


def fit_waveedit_v3_only_subset(
    X_eo_s: np.ndarray, X_ec_s: np.ndarray, leo_s: np.ndarray, lec_s: np.ndarray,
    c_s: np.ndarray, pid_s: np.ndarray, device: torch.device,
    ep_we: int, ep_cfm: int, ep_mlp: int, seed: int,
) -> Dict[str, Any]:
    """Fit ONLY frozen WaveEdit-v3 architecture (exact Step 24E hyperparameters) on a training subset."""
    M_ec = s7.compute_mean_log_stft_45(X_ec_s, lec_s)
    M_eo = s7.compute_mean_log_stft_45(X_eo_s, leo_s)
    M_eo_inv = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    dM = (M_ec - M_eo).astype(np.float64)

    rng = np.random.default_rng(seed)
    tr_l, va_l = [], []
    for c in sorted(set(c_s.tolist())):
        ic = np.where(c_s == c)[0]
        up = rng.permutation(np.unique(pid_s[ic]))
        va_p = set(up[: max(1, int(round(0.15 * len(up))))].tolist())
        for ii in ic:
            (va_l if int(pid_s[ii]) in va_p else tr_l).append(int(ii))
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)
    assert len(set(pid_s[tr_sub].tolist()) & set(pid_s[va_sub].tolist())) == 0

    m_r_tr = s7.fit_ridge_loco_cv(M_eo_inv[tr_sub].reshape(-1, 720), dM[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_r_tr_oof = s24e._compute_oof_ridge_predictions(M_eo_inv[tr_sub], dM[tr_sub], c_s[tr_sub], pid_s[tr_sub], n_splits=5)
    dM_r_va = s7.predict_ridge(m_r_tr, M_eo_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)

    dM_r_oof = np.zeros_like(dM)
    dM_r_oof[tr_sub], dM_r_oof[va_sub] = dM_r_tr_oof, dM_r_va
    resmlp_fwd, mu_x_fwd, sd_x_fwd = d2.fit_resmlp_1hz(M_eo_inv, dM, dM_r_oof, c_s, tr_sub, va_sub, device, epochs=ep_mlp, seed=seed + 11)
    dM_m_tr_raw = d2.predict_resmlp_1hz(resmlp_fwd, mu_x_fwd, sd_x_fwd, M_eo_inv[tr_sub], dM_r_tr_oof, device)
    dM_m_va_raw = d2.predict_resmlp_1hz(resmlp_fwd, mu_x_fwd, sd_x_fwd, M_eo_inv[va_sub], dM_r_va, device)

    mu_cal_fwd, sc_cal_fwd = s21.fit_alpha_var_calib(dM[va_sub], dM_m_va_raw)
    dM_m_tr = s21.apply_alpha_var_calib(dM_m_tr_raw, mu_cal_fwd, sc_cal_fwd)
    dM_m_va = s21.apply_alpha_var_calib(dM_m_va_raw, mu_cal_fwd, sc_cal_fwd)

    X_mlp_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], dM_m_tr, kappa=1.5)
    X_mlp_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], dM_m_va, kappa=1.5)

    n_tr, n_va = len(tr_sub), len(va_sub)
    m_flow_fwd = s24.train_standalone_stft_cfm(
        np.concatenate([X_mlp_tr, X_mlp_va]), np.concatenate([X_ec_s[tr_sub], X_ec_s[va_sub]]),
        np.concatenate([leo_s[tr_sub], leo_s[va_sub]]), np.concatenate([lec_s[tr_sub], lec_s[va_sub]]),
        np.concatenate([c_s[tr_sub], c_s[va_sub]]), np.arange(n_tr), np.arange(n_tr, n_tr + n_va),
        device, epochs=ep_cfm, seed=seed + 14,
    )
    X_f05_tr = d2.apply_controlled_det_flow(m_flow_fwd, X_mlp_tr, leo_s[tr_sub], device, mode=s24e.V3_CONFIG["flow_mode"], n_steps=s24e.V3_CONFIG["flow_n_steps"])
    X_f05_va = d2.apply_controlled_det_flow(m_flow_fwd, X_mlp_va, leo_s[va_sub], device, mode=s24e.V3_CONFIG["flow_mode"], n_steps=s24e.V3_CONFIG["flow_n_steps"])
    m_we = s24c.train_waveedit_v2_equiv_ema(
        X_f05_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_f05_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=ep_we, ema_decay=0.99, is_reverse=False, seed=seed + 16,
    )
    return {
        "config": dict(s24e.V3_CONFIG),
        "m_r_tr": m_r_tr, "resmlp_fwd": resmlp_fwd, "mu_x_fwd": mu_x_fwd, "sd_x_fwd": sd_x_fwd,
        "mu_cal_fwd": mu_cal_fwd, "sc_cal_fwd": sc_cal_fwd,
        "m_flow_fwd": m_flow_fwd, "m_we": m_we,
    }


def synth_waveedit_v3_only(X_eo: np.ndarray, L_eo: np.ndarray, b: Dict[str, Any], device: torch.device) -> np.ndarray:
    M_eo = s7.compute_mean_log_stft_45(X_eo, L_eo)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    dM_r = s7.predict_ridge(b["m_r_tr"], M_eo_inv_3d.reshape(len(L_eo), 720)).reshape(len(L_eo), 16, 45)
    dM_m = d2.predict_resmlp_1hz(b["resmlp_fwd"], b["mu_x_fwd"], b["sd_x_fwd"], M_eo_inv_3d, dM_r, device)
    dM_cal = s21.apply_alpha_var_calib(dM_m, b["mu_cal_fwd"], b["sc_cal_fwd"])
    X_mlp = s7.synthesize_Aprime_2(X_eo, L_eo, M_eo, dM_cal, kappa=1.5)
    cfg = b.get("config", s24e.V3_CONFIG)
    X_f05 = d2.apply_controlled_det_flow(b["m_flow_fwd"], X_mlp, L_eo, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    return q_eq.apply_waveedit_equiv(b["m_we"], X_f05, L_eo, device)


def sample_equal_cohort_persons(c_s: np.ndarray, pid_s: np.ndarray, n_target: int, seed: int) -> np.ndarray:
    """Person-isolated equal-cohort stratified subsample of size `n_target`."""
    rng = np.random.default_rng(seed)
    cohs = sorted(set(c_s.tolist()))
    per_c = max(8, n_target // len(cohs))
    sel = []
    for c in cohs:
        ic = np.where(c_s == c)[0]
        up = rng.permutation(np.unique(pid_s[ic]))
        chosen = []
        for p in up:
            ip = ic[pid_s[ic] == p]
            chosen.extend(ip.tolist())
            if len(chosen) >= per_c:
                break
        sel.extend(chosen)
    return np.array(sorted(set(sel)), dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-psyeeg", type=int, default=1000)
    parser.add_argument("--max-win", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 25B: Stage 2 Z8 PsyEEG Safety/Tail-Risk/Rogan-Gladen + Cross-Subject Scaling | device={device} | smoke={args.smoke} ===", flush=True)

    s24.train_eeg_cnn = s24c.train_cnn_unified
    assert s24.train_eeg_cnn is s24c.train_cnn_unified

    n_psy = 48 if args.smoke else int(args.n_psyeeg)
    max_win = 6 if args.smoke else int(args.max_win)
    ep_we = 2 if args.smoke else 12
    ep_cfm = 2 if args.smoke else 20
    ep_mlp = 10 if args.smoke else 120
    ep_cnn = 4 if args.smoke else 35
    n_boot = 200 if args.smoke else 2000
    scale_sizes = (40, 80) if args.smoke else (100, 300, 800)
    scale_seeds = (0,) if args.smoke else (0, 1, 2)

    dev4_ckpt_p = CKPT_DIR / ("smoke_waveedit_v3_dev4.pt" if args.smoke else "waveedit_v3_dev4_locked.pt")
    assert dev4_ckpt_p.exists(), f"Missing frozen DEV4 checkpoint: {dev4_ckpt_p}"
    dev4_sha = s24e.sha256_file(dev4_ckpt_p)
    bundle_dev4 = s24e.load_waveedit_v3_checkpoint(dev4_ckpt_p, device)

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
    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        ok_dev = s24c.rail_qc_subject_mask(X_eo_dev, leo_dev, X_ec_dev, lec_dev, max_std=100.0, min_std=0.5)
        ok_all = np.where(ok_dev)[0]
        ok_idx = ok_all[s7.subset_for_smoke(c_dev[ok_all], 24)]
        ke = s7.subset_for_smoke(c_ext, 8)
        c_ext, age_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], age_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]
    else:
        ok_dev = bundle_dev4["ok_mask"]
        ok_idx = np.where(ok_dev)[0]

    X_ec_s, X_eo_s, lec_s, leo_s = X_ec_dev[ok_idx], X_eo_dev[ok_idx], lec_dev[ok_idx], leo_dev[ok_idx]
    c_s, age_s, pid_s = c_dev[ok_idx], age_dev[ok_idx], pid_dev[ok_idx]

    cov_ec_s = s14.compute_spd_covariances(X_ec_s, lec_s, shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_s)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_s[i]) for i in range(len(cov_ec_s))], axis=0).reshape(len(cov_ec_s), -1)
    cov_ec_s_n = s24._trace_norm_covs(cov_ec_s)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_s_n[i]) for i in range(len(cov_ec_s_n))], axis=0).reshape(len(cov_ec_s_n), -1)

    print("  Encoding clean DEV4 EC across all 8 feature backbones + training 2 converged CNNs (shared for Part A & Part B)...", flush=True)
    F_ec_s = s24.encode_8_feature_backbones(X_ec_s, lec_s, spd_ref_dev, fm_args)
    age_heads_8 = {bb: s7.fit_ridge_loco_cv(F_ec_s[bb], age_s, c_s, equal_cohort=False) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
    cnn_age_models = {
        arch: s24c.train_cnn_unified(arch, X_ec_s, lec_s, age_s, "reg", device, epochs=ep_cnn, seed=SEED, groups_tr=pid_s)
        for arch in s24.CNNS
    }

    # =========================================================================
    # PART A: Z8 Unannotated Hospital `PsyEEG` (ALL 10 Models × 6 Arms + Tail-Risk + Rogan-Gladen!)
    # =========================================================================
    print(f"\n[Part A] Z8 Hospital PsyEEG (N_target={n_psy}, max_win={max_win}, ALL 10 models × 6 arms + Tail-Risk + Rogan-Gladen)...", flush=True)

    # A1: Fit DEV4 98-dim window eye-state detector AND compute LOCO Sensitivity/Specificity for Rogan-Gladen!
    ep_w, y_w, c_w, _ = s16.flatten_windows(X_ec_s, lec_s, X_eo_s, leo_s, c_s)
    F_det_dev = s16.extract_window_detector_features(ep_w)
    det_mu = np.mean(F_det_dev, axis=0)
    det_sd = np.maximum(np.std(F_det_dev, axis=0), 1e-6)
    det_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=SEED)
    det_clf.fit(np.nan_to_num((F_det_dev - det_mu) / det_sd), y_w)

    # Held-out LOCO Sensitivity (P(pred=EO | true=EO)) & Specificity (P(pred=EC | true=EC)) for Rogan-Gladen!
    loco_se, loco_sp = [], []
    for coh in sorted(set(c_w.tolist())):
        m_te = c_w == coh
        m_tr = ~m_te
        if int(m_tr.sum()) < 20 or len(np.unique(y_w[m_te])) < 2:
            continue
        mu_f = np.mean(F_det_dev[m_tr], axis=0)
        sd_f = np.maximum(np.std(F_det_dev[m_tr], axis=0), 1e-6)
        cf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=400, solver="lbfgs", random_state=SEED)
        cf.fit(np.nan_to_num((F_det_dev[m_tr] - mu_f) / sd_f), y_w[m_tr])
        pr = cf.predict_proba(np.nan_to_num((F_det_dev[m_te] - mu_f) / sd_f))[:, 1] >= 0.5
        loco_se.append(float(np.mean(pr[y_w[m_te] == 1])))
        loco_sp.append(float(np.mean(~pr[y_w[m_te] == 0])))
    det_se = float(np.mean(loco_se)) if loco_se else 0.85
    det_sp = float(np.mean(loco_sp)) if loco_sp else 0.85
    print(f"  DEV4 LOCO Eye-State Detector Calibration: Se={det_se:.4f}, Sp={det_sp:.4f} (Youden J={det_se + det_sp - 1:.4f})", flush=True)

    # A2: Load stratified unique first-visit hospital patients (ZERO PII stored!)
    with open(PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    sel_rows = s18.stratified_sample_psyeeg(all_rows, n_target=n_psy, seed=42)

    def _norm_diag(s: str) -> int:
        s = s.strip()
        return s17.DIAG_TO_CODE["UNLABELED"] if not s else s17.DIAG_TO_CODE.get(s, s17.DIAG_TO_CODE["COMORBID_OR_OTHER"])

    records_meta: List[Dict[str, Any]] = []
    for r in sel_rows:
        pdir = PSYEEG_COLLATE / r["patient_id"].strip()
        if not pdir.is_dir():
            continue
        edfs = sorted(pdir.glob("*.edf"))
        if not edfs:
            continue
        ep_path = edfs[0]
        diag_c = _norm_diag(r.get("source_cohorts", ""))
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
        records_meta.append({"rec_idx": len(records_meta), "age": age_yr, "diag": diag_c, "edf_path": str(ep_path)})

    N_rec = len(records_meta)
    valid_mask = np.zeros(N_rec, dtype=bool)
    eo_frac_arr = np.zeros(N_rec, dtype=np.float64)
    all_win_pred_eo: List[float] = []
    # Collect padded `(N_valid, max_win, 16, 800)` waveforms per arm in chunks to encode all 10 models cleanly
    valid_ages, valid_diags, valid_eo_frac = [], [], []
    arm_feats_8: Dict[str, Dict[str, List[np.ndarray]]] = {a: {bb: [] for bb in (*s24.TRAD_ML, *s24.FM_NAMES)} for a in PSY_ARMS}
    arm_cnn_preds: Dict[str, Dict[str, List[float]]] = {a: {arch: [] for arch in s24.CNNS} for a in PSY_ARMS}

    chunk_size = 64
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ch_st in range(0, N_rec, chunk_size):
            ch_ed = min(ch_st + chunk_size, N_rec)
            tasks = [(i, records_meta[i]["edf_path"]) for i in range(ch_st, ch_ed)]
            batch_waves = {a: [] for a in PSY_ARMS}
            batch_lens = []
            for res in ex.map(s17._worker_load_psyeeg_edf, tasks):
                ri = res["rec_idx"]
                if not res["ok"]:
                    continue
                wins_all = res["wins"]
                W_tot = len(wins_all)
                p_eo_all = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
                valid_mask[ri] = True
                eo_frac_arr[ri] = float(np.mean(p_eo_all >= 0.5))
                all_win_pred_eo.extend((p_eo_all >= 0.5).astype(float).tolist())

                sel = np.linspace(0, W_tot - 1, max_win, dtype=int) if W_tot > max_win else np.arange(W_tot, dtype=int)
                w_sub = wins_all[sel].astype(np.float32)
                w_sub = w_sub - w_sub.mean(axis=1, keepdims=True)
                p_sub = p_eo_all[sel].astype(np.float32)
                K = len(w_sub)

                w_desp, w_edit = apply_waveedit_v3_single_recording(w_sub, bundle_dev4, device)
                w_soft = (1.0 - p_sub[:, None, None]) * w_desp + p_sub[:, None, None] * w_edit
                w_soft = (w_soft - w_soft.mean(axis=1, keepdims=True)).astype(np.float32)
                w_ica, _ = s24.apply_fastica_eog(w_sub[None], np.array([K], dtype=np.int32))
                w_asr, _ = s24.apply_asr_canonical(w_sub[None], np.array([K], dtype=np.int32), k_sd=5.0, maxdims=0.66)

                pad_dict = {
                    "Raw_Unannotated": w_sub,
                    "FastICA_EOG": w_ica[0],
                    "ASR": w_asr[0],
                    "Despike_Only": w_desp,
                    "Blind_WaveEdit_v3": w_edit,
                    "Soft_pEO_DtE_WaveEdit_v3": w_soft,
                }
                for a, wa in pad_dict.items():
                    arr = np.zeros((max_win, 16, 800), dtype=np.float32)
                    arr[:K] = wa
                    batch_waves[a].append(arr)
                batch_lens.append(K)
                valid_ages.append(records_meta[ri]["age"])
                valid_diags.append(records_meta[ri]["diag"])
                valid_eo_frac.append(eo_frac_arr[ri])

            if not batch_lens:
                continue
            L_b = np.array(batch_lens, dtype=np.int32)
            for a in PSY_ARMS:
                X_b = np.stack(batch_waves[a], axis=0)
                F_b = encode_8_backbones_all_windows(X_b, L_b, spd_ref_dev, fm_args, max_ep=max_win)
                for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
                    arm_feats_8[a][bb].append(F_b[bb])
                for arch in s24.CNNS:
                    m_c, sc_c, ym_c, ys_c = cnn_age_models[arch]
                    pk, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, X_b, L_b, "reg", device)
                    arm_cnn_preds[a][arch].extend(pk.tolist())
            if (ch_ed % 256 == 0) or (ch_ed == N_rec):
                print(f"  [PsyEEG] Processed {ch_ed}/{N_rec} patients (valid={len(valid_ages)})...", flush=True)

    ages_psy = np.array(valid_ages, dtype=np.float64)
    diags_psy = np.array(valid_diags, dtype=int)
    eo_psy = np.array(valid_eo_frac, dtype=np.float64)
    F_psy = {a: {bb: np.concatenate(v, axis=0) for bb, v in d_a.items()} for a, d_a in arm_feats_8.items()}
    P_psy_cnn = {a: {arch: np.array(v, dtype=np.float64) for arch, v in d_a.items()} for a, d_a in arm_cnn_preds.items()}

    # Rogan-Gladen prevalence debiasing (consistent patient-mean point estimate & patient-cluster bootstrap + LOCO Se/Sp sensitivity!)
    pi_app_win = float(np.mean(all_win_pred_eo))
    pi_app_pat = float(np.mean(eo_psy))
    denom_rg = max(det_se + det_sp - 1.0, 1e-4)
    pi_true_pat = float(np.clip((pi_app_pat + det_sp - 1.0) / denom_rg, 0.0, 1.0))
    pi_true_win = float(np.clip((pi_app_win + det_sp - 1.0) / denom_rg, 0.0, 1.0))
    rng_rg = np.random.default_rng(SEED + 888)
    b_rg = []
    for _ in range(n_boot):
        idx_b = rng_rg.integers(0, len(eo_psy), size=len(eo_psy))
        pa_b = float(np.mean(eo_psy[idx_b]))
        b_rg.append(float(np.clip((pa_b + det_sp - 1.0) / denom_rg, 0.0, 1.0)))
    # Sensitivity bounds across individual DEV4 LOCO cohorts
    rg_by_coh = [
        float(np.clip((pi_app_pat + sp_i - 1.0) / max(se_i + sp_i - 1.0, 1e-4), 0.0, 1.0))
        for se_i, sp_i in zip(loco_se, loco_sp)
    ] if loco_se else [pi_true_pat]
    rogan_gladen = {
        "n_valid_patients": int(len(ages_psy)),
        "n_total_windows_scored": int(len(all_win_pred_eo)),
        "dev4_loco_sensitivity_mean": round(det_se, 4),
        "dev4_loco_specificity_mean": round(det_sp, 4),
        "dev4_loco_sensitivity_range": [round(float(min(loco_se)), 4), round(float(max(loco_se)), 4)] if loco_se else [round(det_se, 4), round(det_se, 4)],
        "dev4_loco_specificity_range": [round(float(min(loco_sp)), 4), round(float(max(loco_sp)), 4)] if loco_sp else [round(det_sp, 4), round(det_sp, 4)],
        "apparent_window_eo_prevalence": round(pi_app_win, 4),
        "apparent_patient_mean_eo_frac": round(pi_app_pat, 4),
        "patients_ge30pct_eo_frac": round(float(np.mean(eo_psy >= 0.30)), 4),
        "rogan_gladen_debiased_patient_mean": round(pi_true_pat, 4),
        "rogan_gladen_debiased_window_weighted": round(pi_true_win, 4),
        "rogan_gladen_patient_boot_ci95": [round(float(np.percentile(b_rg, 2.5)), 4), round(float(np.percentile(b_rg, 97.5)), 4)],
        "rogan_gladen_loco_site_calibration_range": [round(float(min(rg_by_coh)), 4), round(float(max(rg_by_coh)), 4)],
    }

    # Brain Age + Per-Patient Tail-Risk Harm Audit across ALL 10 models (ALL valid age & High-EO >= 30%!)
    m_age_all = ages_psy > 0
    m_age_hi = m_age_all & (eo_psy >= 0.30)
    z8_brain_age: Dict[str, Any] = {"n_valid_age_all": int(m_age_all.sum()), "n_valid_age_high_eo30": int(m_age_hi.sum()), "all_patients": {}, "high_eo_ge30": {}}
    for bb in s24.ALL_10_MODELS:
        preds_a = {}
        for a in PSY_ARMS:
            preds_a[a] = P_psy_cnn[a][bb] if bb in s24.CNNS else s7.predict_ridge(age_heads_8[bb], F_psy[a][bb])
        for sub_name, mask_s in (("all_patients", m_age_all), ("high_eo_ge30", m_age_hi)):
            if int(mask_s.sum()) < 10:
                continue
            d_sub = {}
            for a in PSY_ARMS:
                d_sub[a] = compute_tail_risk_audit(ages_psy[mask_s], preds_a[a][mask_s], preds_a["Raw_Unannotated"][mask_s])
            # Paired bootstrap Soft_pEO_DtE vs Raw, FastICA, ASR, Blind
            boots = {}
            for comp in ("Raw_Unannotated", "FastICA_EOG", "ASR", "Despike_Only", "Blind_WaveEdit_v3"):
                boots[f"Soft_DtE_vs_{comp}"] = s24.paired_boot_diff(
                    np.abs(preds_a["Soft_pEO_DtE_WaveEdit_v3"][mask_s] - ages_psy[mask_s]),
                    np.abs(preds_a[comp][mask_s] - ages_psy[mask_s]),
                    n_boot=n_boot, seed=SEED + 800,
                )
            z8_brain_age[sub_name][bb] = {"arms": d_sub, "boot": boots}

    # In-hospital 5-fold CV Schizophrenia vs Anxiety (8 feature backbones)
    scz_code, anx_code = s17.DIAG_TO_CODE["精分"], s17.DIAG_TO_CODE["焦虑"]
    m_sa = (diags_psy == scz_code) | (diags_psy == anx_code)
    z8_scz_vs_anx: Dict[str, Any] = {"n_total": int(m_sa.sum()), "n_scz": int((diags_psy == scz_code).sum()), "n_anx": int((diags_psy == anx_code).sum()), "backbones": {}}
    if int((diags_psy == scz_code).sum()) >= 5 and int((diags_psy == anx_code).sum()) >= 5:
        y_sa = (diags_psy[m_sa] == scz_code).astype(int)
        folds_sa = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 808).split(np.zeros(len(y_sa)), y_sa))
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            oof_sa = {a: np.zeros(len(y_sa), dtype=np.float64) for a in PSY_ARMS}
            for fi, (tr, te) in enumerate(folds_sa):
                for a in PSY_ARMS:
                    clf, mu_f, sd_f = s24.fit_binary_logreg_cv(F_psy[a][bb][m_sa][tr], y_sa[tr], SEED + 808 + fi)
                    oof_sa[a][te] = s24.pred_binary_logreg(clf, mu_f, sd_f, F_psy[a][bb][m_sa][te])
            z8_scz_vs_anx["backbones"][bb] = {
                a: {"auroc": round(float(roc_auc_score(y_sa, oof_sa[a])), 4), "brier": round(float(brier_score_loss(y_sa, oof_sa[a])), 4)}
                for a in PSY_ARMS
            }

    # =========================================================================
    # PART B: Cross-Subject Generalization Data Scaling Curve (`N_train ∈ {100, 300, 800, Full}` × 3 Seeds!)
    # =========================================================================
    print(f"\n[Part B] Cross-Subject Generalization Data Scaling Curve {scale_sizes} + Full ({len(c_s)}) on EXT5 & osf_f6pw3...", flush=True)
    osf = s25a.extract_osf_f6pw3_paired_waveforms()
    v0 = osf["v0_idx"]
    X_ec_osf, L_ec_osf = osf["X_ec_all"][v0], osf["L_ec_all"][v0]
    X_eo_osf, L_eo_osf = osf["X_eo_all"][v0], osf["L_eo_all"][v0]

    # Precompute target EC encodings & SPD references once
    F_ec_ext = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_ec_osf = s24.encode_8_feature_backbones(X_ec_osf, L_ec_osf, spd_ref_dev, fm_args)

    def _spd_med(X_t, L_t):
        cv = s14.compute_spd_covariances(X_t, L_t, shrink=0.05)
        lg = np.stack([s14._spd_log(cv[i]) for i in range(len(cv))], axis=0).reshape(len(cv), -1)
        dm = float(np.median(np.min(np.sqrt(np.maximum(np.sum(lg**2,1,keepdims=True)+np.sum(log_ref_dev_ec**2,1,keepdims=True).T-2*(lg@log_ref_dev_ec.T),0)),axis=1)))
        cvn = s24._trace_norm_covs(cv)
        lgn = np.stack([s14._spd_log(cvn[i]) for i in range(len(cvn))], axis=0).reshape(len(cvn), -1)
        dmn = float(np.median(np.min(np.sqrt(np.maximum(np.sum(lgn**2,1,keepdims=True)+np.sum(log_ref_dev_ec_norm**2,1,keepdims=True).T-2*(lgn@log_ref_dev_ec_norm.T),0)),axis=1)))
        return dm, dmn

    d_ext_med, d_ext_nmed = _spd_med(X_ec_ext, lec_ext)
    d_osf_med, d_osf_nmed = _spd_med(X_ec_osf, L_ec_osf)

    def _eval_scaling_bundle(b_sc: Dict[str, Any]) -> Dict[str, Any]:
        w_ext = synth_waveedit_v3_only(X_eo_ext, leo_ext, b_sc, device)
        w_osf = synth_waveedit_v3_only(X_eo_osf, L_eo_osf, b_sc, device)
        F_w_ext = s24.encode_8_feature_backbones(w_ext, leo_ext, spd_ref_dev, fm_args)
        F_w_osf = s24.encode_8_feature_backbones(w_osf, L_eo_osf, spd_ref_dev, fm_args)

        mae_by_bb = {}
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            p = s7.predict_ridge(age_heads_8[bb], F_w_ext[bb])
            mae_by_bb[bb] = round(float(np.mean(np.abs(p - age_ext))), 4)
        for arch in s24.CNNS:
            m_c, sc_c, ym_c, ys_c = cnn_age_models[arch]
            p, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, w_ext, leo_ext, "reg", device)
            mae_by_bb[arch] = round(float(np.mean(np.abs(p - age_ext))), 4)

        sp_ext = s24.compute_spd_manifold_audit(w_ext, leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_ext_med, log_ref_dev_ec_norm, d_ext_nmed)
        np_ext = s24.compute_individual_neurophys_r(w_ext, leo_ext, X_ec_ext, lec_ext)
        sp_osf = s24.compute_spd_manifold_audit(w_osf, L_eo_osf, X_ec_osf, L_ec_osf, log_ref_dev_ec, d_osf_med, log_ref_dev_ec_norm, d_osf_nmed)
        np_osf = s24.compute_individual_neurophys_r(w_osf, L_eo_osf, X_ec_osf, L_ec_osf)
        return {
            "ext5_mae_all10_mean": round(float(np.mean(list(mae_by_bb.values()))), 4),
            "ext5_mae_classic3_mean": round(float(np.mean([mae_by_bb[b] for b in s24.TRAD_ML])), 4),
            "ext5_mae_cnn2_mean": round(float(np.mean([mae_by_bb[b] for b in s24.CNNS])), 4),
            "ext5_mae_fm5_mean": round(float(np.mean([mae_by_bb[b] for b in s24.FM_NAMES])), 4),
            "ext5_mae_by_model": mae_by_bb,
            "ext5_spd_raw": sp_ext["paired_le_dist_mean"],
            "ext5_spd_norm": sp_ext["paired_le_dist_norm_mean"],
            "ext5_iaf_r": np_ext["iaf_subject_r"],
            "ext5_peak_r": np_ext["periodic_alpha_peak_subject_r"],
            "ext5_grad_r": np_ext["occ_front_grad_subject_r"],
            "ext5_id_welch": s7.id_retrieval(F_w_ext["welch_165d"], F_ec_ext["welch_165d"])["top1"],
            "ext5_id_spd": s7.id_retrieval(F_w_ext["riemannian_spd"], F_ec_ext["riemannian_spd"])["top1"],
            "osf_spd_raw": sp_osf["paired_le_dist_mean"],
            "osf_spd_norm": sp_osf["paired_le_dist_norm_mean"],
            "osf_iaf_r": np_osf["iaf_subject_r"],
            "osf_peak_r": np_osf["periodic_alpha_peak_subject_r"],
            "osf_grad_r": np_osf["occ_front_grad_subject_r"],
            "osf_id_welch": s7.id_retrieval(F_w_osf["welch_165d"], F_ec_osf["welch_165d"])["top1"],
            "osf_id_spd": s7.id_retrieval(F_w_osf["riemannian_spd"], F_ec_osf["riemannian_spd"])["top1"],
        }

    scaling_curve: Dict[str, Any] = {}
    for n_tr in scale_sizes:
        runs = []
        for s_idx in scale_seeds:
            idx_sub = sample_equal_cohort_persons(c_s, pid_s, n_tr, seed=SEED + 2000 + n_tr * 10 + s_idx)
            b_sub = fit_waveedit_v3_only_subset(
                X_eo_s[idx_sub], X_ec_s[idx_sub], leo_s[idx_sub], lec_s[idx_sub],
                c_s[idx_sub], pid_s[idx_sub], device, ep_we, ep_cfm, ep_mlp, seed=SEED + 3000 + n_tr * 10 + s_idx,
            )
            ev = _eval_scaling_bundle(b_sub)
            ev["n_actual_subjects"] = int(len(idx_sub))
            ev["n_actual_unique_persons"] = int(len(np.unique(pid_s[idx_sub])))
            runs.append(ev)
            print(f"  [Scaling N={n_tr:4d} seed={s_idx}] EXT5 10-model MAE={ev['ext5_mae_all10_mean']:.2f} | SPD={ev['ext5_spd_raw']:.3f}(n={ev['ext5_spd_norm']:.3f}) IAF_r={ev['ext5_iaf_r']:.3f} | OSF SPD={ev['osf_spd_raw']:.3f}(n={ev['osf_spd_norm']:.3f}) IAF_r={ev['osf_iaf_r']:.3f}", flush=True)
        # Aggregate mean & sd across seeds
        agg_keys = ("ext5_mae_all10_mean", "ext5_mae_classic3_mean", "ext5_mae_cnn2_mean", "ext5_mae_fm5_mean", "ext5_spd_raw", "ext5_spd_norm", "ext5_iaf_r", "osf_spd_raw", "osf_spd_norm", "osf_iaf_r")
        scaling_curve[f"N_{n_tr}"] = {
            "runs": runs,
            "summary_mean_sd": {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4), "sd": round(float(np.std([r[k] for r in runs])), 4)} for k in agg_keys},
        }

    # Full locked DEV4 point (zero retraining — directly uses frozen `bundle_dev4`!)
    ev_full = _eval_scaling_bundle(bundle_dev4)
    ev_full["n_actual_subjects"] = int(len(c_s))
    ev_full["n_actual_unique_persons"] = int(len(np.unique(pid_s)))
    scaling_curve[f"N_full_{len(c_s)}"] = {"runs": [ev_full], "summary_mean_sd": {k: {"mean": ev_full[k], "sd": 0.0} for k in ("ext5_mae_all10_mean", "ext5_mae_classic3_mean", "ext5_mae_cnn2_mean", "ext5_mae_fm5_mean", "ext5_spd_raw", "ext5_spd_norm", "ext5_iaf_r", "osf_spd_raw", "osf_spd_norm", "osf_iaf_r")}}
    print(f"  [Scaling N=FULL({len(c_s)})] EXT5 10-model MAE={ev_full['ext5_mae_all10_mean']:.2f} | SPD={ev_full['ext5_spd_raw']:.3f}(n={ev_full['ext5_spd_norm']:.3f}) IAF_r={ev_full['ext5_iaf_r']:.3f} | OSF SPD={ev_full['osf_spd_raw']:.3f}(n={ev_full['osf_spd_norm']:.3f}) IAF_r={ev_full['osf_iaf_r']:.3f}", flush=True)

    payload = {
        "protocol": "step25b_xyz_stage2_psyeeg_and_scaling_20261204",
        "eval_tier": "STAGE2_HOSPITAL_DEPLOYMENT_AND_DATA_SCALING",
        "smoke": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "frozen_dev4_ckpt_sha256": dev4_sha,
        "z8_psyeeg_rogan_gladen_prevalence": rogan_gladen,
        "z8_psyeeg_brain_age_and_tail_risk_all10": z8_brain_age,
        "z8_psyeeg_scz_vs_anx_8feat": z8_scz_vs_anx,
        "cross_subject_data_scaling_curve": scaling_curve,
    }
    out_p = RES_DIR / ("step25b_stage2_psyeeg_scaling_smoke.json" if args.smoke else "step25b_xyz_stage2_psyeeg_and_scaling.json")
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STEP 25B COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
