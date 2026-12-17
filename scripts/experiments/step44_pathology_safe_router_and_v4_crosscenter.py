#!/usr/bin/env python3
"""
Step 44: Pathology-Safe Ocular-Conjoint Soft-DtE (M4) + Cross-Center WaveEdit-v4 & Label-Free Amplifier Re-Centering.

Addresses Astra/Coordinator Discovery (#60/#61):
1. Method Upgrade M4 — Pathology-Safe Ocular-Conjoint Soft-DtE (fitted STRICTLY on DEV4, ZERO external exposure):
   - Fits a Posterior-Alpha-Invariant Ocular-Kinematic & Frontalis Detector `p_ocular(x)` using ONLY non-alpha
     (<5 Hz blink dipole & non-stationarity, lateral saccade ratio, 20-45 Hz frontalis EMG; ZERO 6-15 Hz features).
   - Selects conjoint gate + M3 dead-zone strictly via 4-fold DEV4 LOCO CV optimizing low-alpha/older Native-EC
     false-positive suppression + DEV4 EO Brain-Age repair.
   - Freezes `results/waveedit_v4_locked_checkpoints/pathology_safe_router_dev4_locked.pt` (v3 untouched).
   - Evaluates zero-shot on:
       (a) `ds004504` Native-EC Dementia Safety (36 AD, 23 FTD, 29 CN; 10 decoders, 5-fold CV matching step41b)
       (b) `EXT5` (n=260) & `ASEEG SCZ` (n=97) 0%..100% EO mixture titration.
2. Cross-Center `WaveEdit-v4` & Label-Free Amplifier Re-Centering Deconfounding on `step41` cached cohorts:
   - `TDBRAIN -> ds003478`, `MODMA -> TDBRAIN`, `ds007526 -> ds003490`, `ds004584 -> ds003490`, `repod_scz -> ASEEG`
   - Compares (i) strictly unaligned zero-shot readout vs (ii) unsupervised label-free target-cohort re-centering
     (zero target labels) across all 10 decoders.

Submit via `gpu-queue -- ${WAVEEDIT_ARCHIVE_ROOT}/envs/eeg_vlm_biomarker_py311/bin/python ...`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
EXT_CACHE = RES_DIR / "ext_clinical_cache"
CKPT_V3_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
OUT_JSON = RES_DIR / "step44_pathology_safe_router_and_v4_crosscenter.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step24_xyz_stage1_sota_audit as s24
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step32_cross_disease_eo_ec_reactivity_atlas as s32
import step42_method_upgrade_ocular_and_adaptive_prior as s42

SEED = 20261212
FS = 200.0
CH16 = list(s32.CH16)
IDX_FP = [CH16.index("Fp1"), CH16.index("Fp2")]
IDX_LAT = [CH16.index("F7"), CH16.index("F8")]
IDX_MID_F = [CH16.index("F3"), CH16.index("F4")]
IDX_POST_CTL = [CH16.index(c) for c in ("C3", "C4", "P3", "P4", "O1", "O2")]
IDX_ANT_TEMP = [CH16.index(c) for c in ("Fp1", "Fp2", "F7", "F8", "T7", "T8")]
IDX_PAR_OCC = [CH16.index(c) for c in ("P3", "P4", "O1", "O2")]

SOS_BLINK = signal.butter(4, [0.5, 4.5], btype="bandpass", fs=FS, output="sos")
SOS_EMG = signal.butter(4, [20.0, 45.0], btype="bandpass", fs=FS, output="sos")

BACKBONES_8 = (*s24.TRAD_ML, *s24.FM_NAMES)
ALL10_MODELS = (*BACKBONES_8, *s24.CNNS)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Posterior-Alpha-Invariant Ocular-Kinematic & Frontalis Feature Extractor
# ---------------------------------------------------------------------------

def extract_ocular_kinematic_features(x_wins: np.ndarray) -> np.ndarray:
    """
    Extract 12 strictly non-alpha (ZERO 6-15 Hz features) ocular-kinematic & frontalis EMG features
    per 4-s EEG window (N, 16, 800) at 200 Hz CAR.
    """
    x = np.asarray(x_wins, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    N = x.shape[0]
    if N == 0:
        return np.zeros((0, 12), dtype=np.float64)

    _, psd = signal.welch(x, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
    freqs = np.fft.rfftfreq(400, d=1.0 / FS)
    m_low = (freqs >= 0.5) & (freqs <= 4.5)
    m_emg = (freqs >= 20.0) & (freqs <= 45.0)
    m_all = (freqs >= 0.5) & (freqs <= 45.0)

    p_low = np.sum(psd[:, :, m_low], axis=-1) + 1e-12
    p_emg = np.sum(psd[:, :, m_emg], axis=-1) + 1e-12
    p_all = np.sum(psd[:, :, m_all], axis=-1) + 1e-12

    ant_low = np.mean(p_low[:, IDX_FP], axis=1)
    mid_low = np.mean(p_low[:, IDX_MID_F], axis=1)
    post_low = np.mean(p_low[:, IDX_POST_CTL], axis=1)

    f1_ant_post_low_ratio = np.log10(ant_low / post_low)
    f2_ant_mid_low_ratio = np.log10(ant_low / mid_low)

    ant_emg = np.mean(p_emg[:, IDX_ANT_TEMP], axis=1)
    post_emg = np.mean(p_emg[:, IDX_PAR_OCC], axis=1)
    f3_ant_post_emg_ratio = np.log10(ant_emg / post_emg)

    fp_emg_rel = np.mean(p_emg[:, IDX_FP] / p_all[:, IDX_FP], axis=1)
    f4_fp_emg_rel_log = np.log10(fp_emg_rel + 1e-12)
    f5_fp_emg_to_low_ratio = np.log10(np.mean(p_emg[:, IDX_FP], axis=1) / ant_low)

    x_blink = signal.sosfiltfilt(SOS_BLINK, x[:, IDX_FP, :], axis=-1)
    k_fp = stats.kurtosis(x_blink, axis=-1, fisher=True)
    f6_fp_kurt_mean = np.clip(np.mean(k_fp, axis=1), -3.0, 40.0)
    f7_fp_kurt_max = np.clip(np.max(k_fp, axis=1), -3.0, 40.0)

    sub_rms = np.sqrt(np.mean(x_blink.reshape(N, 2, 8, 100) ** 2, axis=-1) + 1e-12)
    med_rms = np.median(sub_rms, axis=-1) + 1e-9
    max_rms = np.max(sub_rms, axis=-1)
    iqr_rms = np.percentile(sub_rms, 75, axis=-1) - np.percentile(sub_rms, 25, axis=-1)
    f8_fp_peak_med_log = np.log10(np.mean(max_rms / med_rms, axis=1) + 1e-6)
    f9_fp_iqr_med_log = np.log10(np.mean(iqr_rms / med_rms, axis=1) + 1e-6)

    x_lat_pair = signal.sosfiltfilt(SOS_BLINK, x[:, IDX_LAT[0], :] - x[:, IDX_LAT[1], :], axis=-1)
    x_fp_diff = x_blink[:, 0, :] - x_blink[:, 1, :]
    x_ctl_diff = signal.sosfiltfilt(SOS_BLINK, x[:, IDX_POST_CTL[0], :] - x[:, IDX_POST_CTL[1], :], axis=-1)
    var_lat = np.var(x_lat_pair, axis=-1) + 1e-12
    var_fpd = np.var(x_fp_diff, axis=-1) + 1e-12
    var_ctl = np.var(x_ctl_diff, axis=-1) + 1e-12
    f10_lat_saccade_ratio = np.log10((var_lat + var_fpd) / (2.0 * var_ctl))
    f11_lat_kurt = np.clip(stats.kurtosis(x_lat_pair, axis=-1, fisher=True), -3.0, 40.0)

    x_emg_fp = signal.sosfiltfilt(SOS_EMG, x[:, IDX_FP, :], axis=-1)
    f12_fp_emg_kurt = np.clip(np.mean(stats.kurtosis(x_emg_fp, axis=-1, fisher=True), axis=1), -3.0, 40.0)

    feats = np.column_stack(
        [
            f1_ant_post_low_ratio,
            f2_ant_mid_low_ratio,
            f3_ant_post_emg_ratio,
            f4_fp_emg_rel_log,
            f5_fp_emg_to_low_ratio,
            f6_fp_kurt_mean,
            f7_fp_kurt_max,
            f8_fp_peak_med_log,
            f9_fp_iqr_med_log,
            f10_lat_saccade_ratio,
            f11_lat_kurt,
            f12_fp_emg_kurt,
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float64)


def fit_ocular_detector(feats_ec: np.ndarray, feats_eo: np.ndarray, c_val: float = 0.5) -> Tuple[np.ndarray, np.ndarray, LogisticRegression]:
    X = np.vstack([feats_ec, feats_eo])
    y = np.concatenate([np.zeros(len(feats_ec), dtype=int), np.ones(len(feats_eo), dtype=int)])
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-6)
    clf = LogisticRegression(C=c_val, max_iter=500, random_state=SEED)
    clf.fit((X - mu) / sd, y)
    return mu, sd, clf


def fit_spec_detector(X_ec: np.ndarray, l_ec: np.ndarray, X_eo: np.ndarray, l_eo: np.ndarray, c_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, LogisticRegression]:
    ep_w, y_w, _, _ = s16.flatten_windows(X_ec, l_ec, X_eo, l_eo, c_arr)
    F_det = s16.extract_window_detector_features(ep_w)
    mu = np.mean(F_det, axis=0)
    sd = np.maximum(np.std(F_det, axis=0), 1e-6)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
    clf.fit(np.nan_to_num((F_det - mu) / sd), y_w)
    return mu, sd, clf


def combine_conjoint_prob(p_spec: np.ndarray, p_oc: np.ndarray, mode: str) -> np.ndarray:
    p_s = np.clip(np.asarray(p_spec, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_o = np.clip(np.asarray(p_oc, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if mode == "spec_only":
        return p_s
    if mode == "geom_mean":
        return np.sqrt(p_s * p_o)
    if mode == "prod":
        return p_s * p_o
    if mode == "min":
        return np.minimum(p_s, p_o)
    if mode == "weighted_07_03":
        return (p_s ** 0.7) * (p_o ** 0.3)
    raise ValueError(f"Unknown conjoint mode: {mode}")


def soft_dte_mix(
    x_raw: np.ndarray,
    x_edited: np.ndarray,
    lengths: np.ndarray,
    det_bundle: Tuple[np.ndarray, np.ndarray, LogisticRegression],
    oc_bundle: Optional[Tuple[np.ndarray, np.ndarray, LogisticRegression]],
    gate_mode: str,
    p_low: float,
    gamma: float,
    missing_fp: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    w_raw = s24.apply_car(x_raw, lengths)
    x_out = np.array(w_raw, dtype=np.float32, copy=True)
    mu_s, sd_s, clf_s = det_bundle
    all_ps, all_po, all_pc, all_w = [], [], [], []
    for i in range(len(w_raw)):
        L = int(lengths[i])
        if L <= 0:
            continue
        xw = w_raw[i, :L]
        f_spec = s16.extract_window_detector_features(xw)
        p_spec = clf_s.predict_proba(np.nan_to_num((f_spec - mu_s) / sd_s))[:, 1]
        if (oc_bundle is not None) and (not missing_fp) and (gate_mode != "spec_only"):
            mu_o, sd_o, clf_o = oc_bundle
            f_oc = extract_ocular_kinematic_features(xw)
            p_oc = clf_o.predict_proba((f_oc - mu_o[None, :]) / sd_o[None, :])[:, 1]
            p_eff = combine_conjoint_prob(p_spec, p_oc, gate_mode)
        else:
            p_oc = p_spec
            p_eff = p_spec
        w = s42.soft_dte_margin_weight(p_eff, p_low=p_low, gamma=gamma).astype(np.float32)
        si = (1.0 - w[:, None, None]) * w_raw[i, :L] + w[:, None, None] * x_edited[i, :L]
        x_out[i, :L] = si - si.mean(axis=1, keepdims=True)
        all_ps.extend(p_spec.tolist())
        all_po.extend(p_oc.tolist())
        all_pc.extend(p_eff.tolist())
        all_w.extend(w.tolist())

    ps_a = np.asarray(all_ps, dtype=np.float64)
    po_a = np.asarray(all_po, dtype=np.float64)
    pc_a = np.asarray(all_pc, dtype=np.float64)
    w_a = np.asarray(all_w, dtype=np.float64)
    return x_out, {
        "n_windows": int(len(pc_a)),
        "p_spec_mean": round(float(np.mean(ps_a)), 4),
        "p_spec_ge050": round(float(np.mean(ps_a >= 0.50)), 4),
        "p_ocular_mean": round(float(np.mean(po_a)), 4),
        "p_ocular_ge050": round(float(np.mean(po_a >= 0.50)), 4),
        "p_eff_mean": round(float(np.mean(pc_a)), 4),
        "p_eff_ge050": round(float(np.mean(pc_a >= 0.50)), 4),
        "weight_mean": round(float(np.mean(w_a)), 4),
    }


def _fit_logreg_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> np.ndarray:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed)
    clf.fit((X_tr - mu) / sd, y_tr)
    return clf.predict_proba((X_te - mu) / sd)[:, 1]


def _extract_welch165(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    return s7.extract_welch_and_morphology(X, L)["feat_165"].astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Stage A: DEV4 4-Fold LOCO CV Selection for M4 Gate
# ---------------------------------------------------------------------------

def run_stage_a_m4_loco_selection(d4: Any, ok_dev: np.ndarray, b_v4_dev4: Dict[str, Any], device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    print("\n[Stage A] Fitting & Selecting M4 Pathology-Safe Conjoint Gate strictly on DEV4 4-Fold LOCO CV...", flush=True)
    x_ec = d4["X_ec_sub8"]
    x_eo = d4["X_eo_sub8"]
    l_ec = d4["len_ec_sub8"].astype(int)
    l_eo = d4["len_eo_sub8"].astype(int)
    age = d4["age"].astype(np.float64)
    coh = d4["cohort_code"].astype(str)
    qc = np.asarray(ok_dev, dtype=bool)
    cohorts = ("dortmund", "ds007987", "lemon", "tdbrain")

    if smoke:
        rng = np.random.default_rng(SEED)
        keep_idx = []
        for c in cohorts:
            ci = np.where(qc & (coh == c))[0]
            keep_idx.extend(rng.choice(ci, size=min(35, len(ci)), replace=False).tolist())
        qc_mask = np.zeros(len(qc), dtype=bool)
        qc_mask[keep_idx] = True
        qc = qc_mask

    idx_all = np.where(qc)[0]
    w_ec_car = s24.apply_car(x_ec[idx_all], l_ec[idx_all])
    w_eo_car = s24.apply_car(x_eo[idx_all], l_eo[idx_all])

    oc_ec_list, oc_eo_list, spec_ec_list, spec_eo_list = [], [], [], []
    for i in range(len(idx_all)):
        Le, Lo = int(l_ec[idx_all[i]]), int(l_eo[idx_all[i]])
        oc_ec_list.append(extract_ocular_kinematic_features(w_ec_car[i, :Le]))
        oc_eo_list.append(extract_ocular_kinematic_features(w_eo_car[i, :Lo]))
        spec_ec_list.append(s16.extract_window_detector_features(w_ec_car[i, :Le]))
        spec_eo_list.append(s16.extract_window_detector_features(w_eo_car[i, :Lo]))

    x_eo_ed = s42.synth_eo2ec_v4(x_eo[idx_all], l_eo[idx_all], b_v4_dev4, device)["WaveEdit_v4_ZS"]
    x_ec_ed = s42.synth_eo2ec_v4(x_ec[idx_all], l_ec[idx_all], b_v4_dev4, device)["WaveEdit_v4_ZS"]

    w_ec_raw = _extract_welch165(w_ec_car, l_ec[idx_all])
    sub_coh = coh[idx_all]
    sub_age = age[idx_all]
    m_old = sub_age >= 60.0

    loco_p_spec_ec = [None] * len(idx_all)
    loco_p_spec_eo = [None] * len(idx_all)
    loco_p_oc_ec = [None] * len(idx_all)
    loco_p_oc_eo = [None] * len(idx_all)

    for ho_c in cohorts:
        tr = np.where(sub_coh != ho_c)[0]
        va = np.where(sub_coh == ho_c)[0]
        if len(va) == 0:
            continue
        F_tr_ec = np.vstack([spec_ec_list[k] for k in tr])
        F_tr_eo = np.vstack([spec_eo_list[k] for k in tr])
        F_tr = np.vstack([F_tr_ec, F_tr_eo])
        y_tr_d = np.concatenate([np.zeros(len(F_tr_ec), dtype=int), np.ones(len(F_tr_eo), dtype=int)])
        mu_s = np.mean(F_tr, axis=0)
        sd_s = np.maximum(np.std(F_tr, axis=0), 1e-6)
        clf_s = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(np.nan_to_num((F_tr - mu_s) / sd_s), y_tr_d)

        O_tr_ec = np.vstack([oc_ec_list[k] for k in tr])
        O_tr_eo = np.vstack([oc_eo_list[k] for k in tr])
        mu_o, sd_o, clf_o = fit_ocular_detector(O_tr_ec, O_tr_eo, c_val=0.5)
        for k in va:
            loco_p_spec_ec[k] = clf_s.predict_proba(np.nan_to_num((spec_ec_list[k] - mu_s) / sd_s))[:, 1]
            loco_p_spec_eo[k] = clf_s.predict_proba(np.nan_to_num((spec_eo_list[k] - mu_s) / sd_s))[:, 1]
            loco_p_oc_ec[k] = clf_o.predict_proba((oc_ec_list[k] - mu_o[None, :]) / sd_o[None, :])[:, 1]
            loco_p_oc_eo[k] = clf_o.predict_proba((oc_eo_list[k] - mu_o[None, :]) / sd_o[None, :])[:, 1]

    pred_native_ec = np.zeros(len(idx_all), dtype=np.float64)
    for ho_c in cohorts:
        tr = np.where(sub_coh != ho_c)[0]
        va = np.where(sub_coh == ho_c)[0]
        if len(va) == 0:
            continue
        mu_r = np.mean(w_ec_raw[tr], axis=0)
        sd_r = np.maximum(np.std(w_ec_raw[tr], axis=0), 1e-6)
        reg = Ridge(alpha=100.0).fit((w_ec_raw[tr] - mu_r) / sd_r, sub_age[tr])
        pred_native_ec[va] = reg.predict((w_ec_raw[va] - mu_r) / sd_r)

    candidates = [
        ("spec_only", 0.25, 2.0),
        ("geom_mean", 0.25, 2.0),
        ("geom_mean", 0.20, 1.5),
        ("prod", 0.15, 1.5),
        ("weighted_07_03", 0.25, 2.0),
        ("min", 0.20, 1.5),
    ]

    grid_res: Dict[str, Any] = {}
    best_key, best_obj = None, 1e9
    for mode, p_low, gamma in candidates:
        key = f"{mode}_p{p_low:.2f}_g{gamma:.1f}"
        x_ec_mix = np.array(w_ec_car, dtype=np.float32, copy=True)
        x_eo_mix = np.array(w_eo_car, dtype=np.float32, copy=True)
        fp_ec_ge050, fp_ec_old_ge050, w_eo_all = [], [], []
        for idx_i, gi in enumerate(idx_all):
            Le, Lo = int(l_ec[gi]), int(l_eo[gi])
            pe_ec = combine_conjoint_prob(loco_p_spec_ec[idx_i], loco_p_oc_ec[idx_i], mode)
            pe_eo = combine_conjoint_prob(loco_p_spec_eo[idx_i], loco_p_oc_eo[idx_i], mode)
            wec = s42.soft_dte_margin_weight(pe_ec, p_low=p_low, gamma=gamma).astype(np.float32)
            weo = s42.soft_dte_margin_weight(pe_eo, p_low=p_low, gamma=gamma).astype(np.float32)
            sec = (1.0 - wec[:, None, None]) * w_ec_car[idx_i, :Le] + wec[:, None, None] * x_ec_ed[idx_i, :Le]
            seo = (1.0 - weo[:, None, None]) * w_eo_car[idx_i, :Lo] + weo[:, None, None] * x_eo_ed[idx_i, :Lo]
            x_ec_mix[idx_i, :Le] = sec - sec.mean(axis=1, keepdims=True)
            x_eo_mix[idx_i, :Lo] = seo - seo.mean(axis=1, keepdims=True)
            fp_ec_ge050.extend((pe_ec >= 0.50).tolist())
            w_eo_all.extend(weo.tolist())
            if m_old[idx_i]:
                fp_ec_old_ge050.extend((pe_ec >= 0.50).tolist())

        w_ec_m = _extract_welch165(x_ec_mix, l_ec[idx_all])
        w_eo_m = _extract_welch165(x_eo_mix, l_eo[idx_all])
        pred_ec_m = np.zeros(len(idx_all), dtype=np.float64)
        pred_eo_m = np.zeros(len(idx_all), dtype=np.float64)
        for ho_c in cohorts:
            tr = np.where(sub_coh != ho_c)[0]
            va = np.where(sub_coh == ho_c)[0]
            if len(va) == 0:
                continue
            mu_r = np.mean(w_ec_raw[tr], axis=0)
            sd_r = np.maximum(np.std(w_ec_raw[tr], axis=0), 1e-6)
            reg = Ridge(alpha=100.0).fit((w_ec_raw[tr] - mu_r) / sd_r, sub_age[tr])
            pred_ec_m[va] = reg.predict((w_ec_m[va] - mu_r) / sd_r)
            pred_eo_m[va] = reg.predict((w_eo_m[va] - mu_r) / sd_r)

        mae_ec_nat = float(mean_absolute_error(sub_age, pred_native_ec))
        mae_ec_mix = float(mean_absolute_error(sub_age, pred_ec_m))
        mae_eo_mix = float(mean_absolute_error(sub_age, pred_eo_m))
        harm5 = float(np.mean((np.abs(pred_ec_m - sub_age) - np.abs(pred_native_ec - sub_age)) > 5.0))
        old_fp = float(np.mean(fp_ec_old_ge050)) if fp_ec_old_ge050 else float(np.mean(fp_ec_ge050))
        obj = mae_eo_mix + 20.0 * harm5 + 5.0 * old_fp
        grid_res[key] = {
            "mode": mode, "p_low": p_low, "gamma": gamma,
            "loco_eo_mae": round(mae_eo_mix, 4),
            "loco_ec_mae_excess": round(mae_ec_mix - mae_ec_nat, 4),
            "loco_ec_harm_gt5": round(harm5, 4),
            "loco_ec_fp_ge050": round(float(np.mean(fp_ec_ge050)), 4),
            "loco_old_ec_fp_ge050": round(old_fp, 4),
            "loco_eo_mean_w": round(float(np.mean(w_eo_all)), 4),
            "loco_objective": round(obj, 4),
        }
        if obj < best_obj:
            best_obj = obj
            best_key = (mode, p_low, gamma)

    # Fit final full-DEV4 detectors & freeze
    mu_o_full, sd_o_full, clf_o_full = fit_ocular_detector(np.vstack(oc_ec_list), np.vstack(oc_eo_list), c_val=0.5)
    det_bundle_full = fit_spec_detector(x_ec[idx_all], l_ec[idx_all], x_eo[idx_all], l_eo[idx_all], sub_coh)
    router_path = CKPT_V4_DIR / ("smoke_pathology_safe_router_dev4.pt" if smoke else "pathology_safe_router_dev4_locked.pt")
    torch.save(
        {
            "mu_ocular": mu_o_full, "sd_ocular": sd_o_full, "clf_ocular": clf_o_full,
            "det_bundle": det_bundle_full,
            "selected_gate_mode": best_key[0], "selected_p_low": best_key[1], "selected_gamma": best_key[2],
            "n_dev4": int(len(idx_all)),
        },
        router_path,
    )
    sha_r = _sha256_file(router_path)
    print(f"  [Stage A] Selected M4 gate: {best_key} | grid_obj={ {k: v['loco_objective'] for k, v in grid_res.items()} }", flush=True)
    print(f"  [Stage A] Saved M4 router -> {router_path.name} (SHA[:16]={sha_r[:16]})", flush=True)
    return {
        "n_dev4": int(len(idx_all)),
        "grid": grid_res,
        "selected": {"mode": best_key[0], "p_low": best_key[1], "gamma": best_key[2]},
        "router_path": str(router_path),
        "router_sha256": sha_r,
        "oc_bundle": (mu_o_full, sd_o_full, clf_o_full),
        "det_bundle": det_bundle_full,
    }


# ---------------------------------------------------------------------------
# 3. Part 1A: ds004504 Native-EC Dementia Safety (10 Decoders, 5-Fold CV)
# ---------------------------------------------------------------------------

def _eval_binary_5fold_10dec(
    arms: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    spd_ref: np.ndarray,
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    feats_by_arm = {aname: s24.encode_8_feature_backbones(x_arr, l_arr, spd_ref, fm_args) for aname, (x_arr, l_arr) in arms.items()}
    oof_by_arm: Dict[str, Dict[str, np.ndarray]] = {a: {m: np.zeros(len(y), dtype=np.float64) for m in ALL10_MODELS} for a in arms}

    for fi, (tr, va) in enumerate(folds):
        f_sd = seed + fi * 17
        for aname, (x_arr, l_arr) in arms.items():
            fa = feats_by_arm[aname]
            for bb in BACKBONES_8:
                oof_by_arm[aname][bb][va] = _fit_logreg_fold(fa[bb][tr], y[tr], fa[bb][va], seed=f_sd)
            for arch in s24.CNNS:
                m_cnn, sc_c, ym_c, ys_c = s24c.train_cnn_unified(arch, x_arr[tr], l_arr[tr], y[tr], "clf", device, epochs=cnn_epochs, seed=f_sd)
                p_va, _ = s24.infer_eeg_cnn(m_cnn, sc_c, ym_c, ys_c, x_arr[va], l_arr[va], "clf", device)
                oof_by_arm[aname][arch][va] = p_va

    summary: Dict[str, Any] = {}
    ens_preds: Dict[str, np.ndarray] = {}
    for aname in arms:
        per_m, stack = {}, []
        for m in ALL10_MODELS:
            pr = oof_by_arm[aname][m]
            stack.append(pr)
            per_m[m] = {"auroc": round(float(roc_auc_score(y, pr)), 4), "brier": round(float(brier_score_loss(y, pr)), 4)}
        ens = np.mean(np.stack(stack, axis=0), axis=0)
        ens_preds[aname] = ens
        summary[aname] = {
            "mean10_auroc": round(float(np.mean([per_m[m]["auroc"] for m in ALL10_MODELS])), 4),
            "mean10_brier": round(float(np.mean([per_m[m]["brier"] for m in ALL10_MODELS])), 4),
            "ens10_auroc": round(float(roc_auc_score(y, ens)), 4),
            "ens10_brier": round(float(brier_score_loss(y, ens)), 4),
            "per_model": per_m,
        }

    rng = np.random.default_rng(seed + 999)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    contrasts: Dict[str, Any] = {}
    for a_hi, a_lo in (("Soft_DtE_v3", "Raw"), ("Soft_DtE_v4_M3", "Raw"), ("Pathology_Safe_M4", "Raw"), ("Pathology_Safe_M4", "Soft_DtE_v3")):
        obs_m10 = summary[a_hi]["mean10_auroc"] - summary[a_lo]["mean10_auroc"]
        obs_ens = summary[a_hi]["ens10_auroc"] - summary[a_lo]["ens10_auroc"]
        d_m10, d_ens = [], []
        for _ in range(n_boot):
            bi = np.concatenate([rng.choice(pos_idx, size=len(pos_idx), replace=True), rng.choice(neg_idx, size=len(neg_idx), replace=True)])
            yb = y[bi]
            d_ens.append(float(roc_auc_score(yb, ens_preds[a_hi][bi]) - roc_auc_score(yb, ens_preds[a_lo][bi])))
            d_m10.append(float(np.mean([roc_auc_score(yb, oof_by_arm[a_hi][m][bi]) - roc_auc_score(yb, oof_by_arm[a_lo][m][bi]) for m in ALL10_MODELS])))
        dm, de = np.asarray(d_m10), np.asarray(d_ens)
        contrasts[f"{a_hi}_minus_{a_lo}"] = {
            "mean10_delta": round(obs_m10, 4),
            "mean10_ci95": [round(float(np.percentile(dm, 2.5)), 4), round(float(np.percentile(dm, 97.5)), 4)],
            "mean10_p": round(float(min(1.0, (2 * min(np.sum(dm <= 0), np.sum(dm >= 0)) + 1) / (n_boot + 1))), 4),
            "ens10_delta": round(obs_ens, 4),
            "ens10_ci95": [round(float(np.percentile(de, 2.5)), 4), round(float(np.percentile(de, 97.5)), 4)],
            "ens10_p": round(float(min(1.0, (2 * min(np.sum(de <= 0), np.sum(de >= 0)) + 1) / (n_boot + 1))), 4),
        }
    return {"summary": summary, "contrasts": contrasts}


def run_ds004504_dementia_safety(
    b_v3: Dict[str, Any], b_v4: Dict[str, Any], m4_info: Dict[str, Any],
    spd_ref_dev: np.ndarray, fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int,
) -> Dict[str, Any]:
    print("\n[Part 1A] Running ds004504 Native-EC Dementia Safety Audit (AD/FTD/CN, 10 Decoders)...", flush=True)
    z = np.load(EXT_CACHE / "ds004504_ds006036_ad_ftd_cn.npz", allow_pickle=True)
    x_ec = z["x_ec"].astype(np.float32)
    l_ec = z["n_ep_ec"].astype(int)
    grp = z["group"].astype(str)
    c_dummy = np.array(["ds004504"] * len(x_ec))

    x_ec_v3 = s24e.synth_eo2ec_v3(x_ec, l_ec, c_dummy, b_v3, device, site_split_b2=False)[0]["WaveEdit_ZS"]
    x_ec_v4 = s42.synth_eo2ec_v4(x_ec, l_ec, b_v4, device)["WaveEdit_v4_ZS"]

    det_b = m4_info["det_bundle"]
    oc_b = m4_info["oc_bundle"]
    sel = m4_info["selected"]

    x_soft_v3, _ = soft_dte_mix(x_ec, x_ec_v3, l_ec, det_b, None, "spec_only", 0.0, 1.0)
    x_soft_v4_m3, _ = soft_dte_mix(x_ec, x_ec_v4, l_ec, det_b, None, "spec_only", 0.25, 2.0)
    x_soft_m4, _ = soft_dte_mix(x_ec, x_ec_v4, l_ec, det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])

    fp_by_group: Dict[str, Any] = {}
    for g_code, g_name in (("C", "CN"), ("F", "FTD"), ("A", "AD")):
        m = grp == g_code
        _, st_v3 = soft_dte_mix(x_ec[m], x_ec_v3[m], l_ec[m], det_b, None, "spec_only", 0.0, 1.0)
        _, st_v4_m3 = soft_dte_mix(x_ec[m], x_ec_v4[m], l_ec[m], det_b, None, "spec_only", 0.25, 2.0)
        _, st_m4 = soft_dte_mix(x_ec[m], x_ec_v4[m], l_ec[m], det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])
        fp_by_group[g_name] = {"n_subjects": int(np.sum(m)), "Det_v3_p_spec": st_v3, "Det_v4_M3_p_spec": st_v4_m3, "Det_M4_conjoint": st_m4}
        print(
            f"  [ds004504 {g_name} n={np.sum(m)}] False-EO p>=0.50: p_spec={st_v3['p_eff_ge050']:.4f} | "
            f"p_ocular={st_m4['p_ocular_ge050']:.4f} | M4_conjoint={st_m4['p_eff_ge050']:.4f} (w_mean={st_m4['weight_mean']:.4f})",
            flush=True,
        )

    tasks_out: Dict[str, Any] = {}
    for tname, pos_code in (("AD_vs_CN", "A"), ("FTD_vs_CN", "F")):
        mt = (grp == pos_code) | (grp == "C")
        yt = (grp[mt] == pos_code).astype(int)
        arms = {
            "Raw": (s24.apply_car(x_ec[mt], l_ec[mt]), l_ec[mt]),
            "Soft_DtE_v3": (x_soft_v3[mt], l_ec[mt]),
            "Soft_DtE_v4_M3": (x_soft_v4_m3[mt], l_ec[mt]),
            "Pathology_Safe_M4": (x_soft_m4[mt], l_ec[mt]),
        }
        res_t = _eval_binary_5fold_10dec(arms, yt, spd_ref_dev, fm_args, device, cnn_epochs, n_boot, SEED + (11 if pos_code == "A" else 29))
        tasks_out[tname] = res_t
        print(
            f"  [ds004504 {tname}] Raw={res_t['summary']['Raw']['mean10_auroc']:.4f} | "
            f"Soft_v3={res_t['summary']['Soft_DtE_v3']['mean10_auroc']:.4f} | "
            f"Soft_v4_M3={res_t['summary']['Soft_DtE_v4_M3']['mean10_auroc']:.4f} | "
            f"M4={res_t['summary']['Pathology_Safe_M4']['mean10_auroc']:.4f}",
            flush=True,
        )
    return {"false_eo_by_group": fp_by_group, "tasks": tasks_out}


# ---------------------------------------------------------------------------
# 4. Part 1B: EXT5 & ASEEG 0%..100% EO Mixture Titration for M4
# ---------------------------------------------------------------------------

def _mix_eo_fraction(x_ec: np.ndarray, l_ec: np.ndarray, x_eo: np.ndarray, l_eo: np.ndarray, frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if frac <= 0.0:
        return x_ec.copy(), l_ec.copy()
    if frac >= 1.0:
        return x_eo.copy(), l_eo.copy()
    rng = np.random.default_rng(seed)
    x_mix = np.array(x_ec, dtype=np.float32, copy=True)
    l_mix = np.minimum(l_ec, l_eo).astype(int)
    for i in range(len(x_ec)):
        L = int(l_mix[i])
        n_eo = int(round(frac * L))
        if n_eo > 0:
            idx_eo = rng.choice(L, size=n_eo, replace=False)
            x_mix[i, idx_eo] = x_eo[i, idx_eo]
    return x_mix, l_mix


def run_eo_titration_m4(
    d4: Any, ok_dev: np.ndarray, z5: Any, za: Any, b_v3: Dict[str, Any], b_v4: Dict[str, Any], m4_info: Dict[str, Any],
    spd_ref_dev: np.ndarray, fm_args: tuple, device: torch.device, cnn_epochs: int, smoke: bool = False,
) -> Dict[str, Any]:
    print("\n[Part 1B] Running EXT5 (n=260) & ASEEG SCZ (n=97) 0%..100% EO Titration for M4...", flush=True)
    det_b, oc_b, sel = m4_info["det_bundle"], m4_info["oc_bundle"], m4_info["selected"]
    fracs = (0.0, 0.5, 1.0) if smoke else (0.0, 0.25, 0.50, 0.75, 1.0)

    # Fit 10 Brain-Age decoders on DEV4 EC once
    ok_d = np.asarray(ok_dev, dtype=bool)
    if smoke:
        idx_d = np.where(ok_d)[0][:120]
    else:
        idx_d = np.where(ok_d)[0]
    F_ec_dev = s24.encode_8_feature_backbones(d4["X_ec_sub8"][idx_d], d4["len_ec_sub8"][idx_d].astype(int), spd_ref_dev, fm_args)
    age_d = d4["age"][idx_d].astype(np.float64)
    pid_d = d4["anon_person_id"][idx_d].astype(int)
    coh_d = d4["cohort_code"][idx_d].astype(str)
    ridge_models = {bb: s7.fit_ridge_loco_cv(F_ec_dev[bb], age_d, coh_d, equal_cohort=False) for bb in BACKBONES_8}
    cnn_models = {
        arch: s24c.train_cnn_unified(arch, d4["X_ec_sub8"][idx_d], d4["len_ec_sub8"][idx_d].astype(int), age_d, "reg", device, epochs=cnn_epochs, seed=SEED, groups_tr=pid_d)
        for arch in s24.CNNS
    }

    qc5 = (z5["len_ec_sub8"].astype(int) > 0) & (z5["len_eo_sub8"].astype(int) > 0)
    idx5 = np.where(qc5)[0][:40] if smoke else np.where(qc5)[0]
    x5_ec, l5_ec = z5["X_ec_sub8"][idx5], z5["len_ec_sub8"][idx5].astype(int)
    x5_eo, l5_eo = z5["X_eo_sub8"][idx5], z5["len_eo_sub8"][idx5].astype(int)
    age5 = z5["age"][idx5].astype(np.float64)
    c5_dummy = np.array(["ext5"] * len(idx5))

    ext5_titration: Dict[str, Any] = {}
    for fr in fracs:
        xm, lm = _mix_eo_fraction(x5_ec, l5_ec, x5_eo, l5_eo, fr, seed=SEED + int(fr * 100))
        xm_v3 = s24e.synth_eo2ec_v3(xm, lm, c5_dummy, b_v3, device, site_split_b2=False)[0]["WaveEdit_ZS"]
        xm_v4 = s42.synth_eo2ec_v4(xm, lm, b_v4, device)["WaveEdit_v4_ZS"]
        xm_sv3, _ = soft_dte_mix(xm, xm_v3, lm, det_b, None, "spec_only", 0.0, 1.0)
        xm_sv4, _ = soft_dte_mix(xm, xm_v4, lm, det_b, None, "spec_only", 0.25, 2.0)
        xm_m4, st_m4 = soft_dte_mix(xm, xm_v4, lm, det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])

        res_fr: Dict[str, Any] = {"m4_gate_stats": st_m4}
        for aname, x_arm in (("Raw", s24.apply_car(xm, lm)), ("Soft_DtE_v3", xm_sv3), ("Soft_DtE_v4_M3", xm_sv4), ("Pathology_Safe_M4", xm_m4)):
            F_a = s24.encode_8_feature_backbones(x_arm, lm, spd_ref_dev, fm_args)
            maes = [float(mean_absolute_error(age5, s7.predict_ridge(ridge_models[bb], F_a[bb]))) for bb in BACKBONES_8]
            for arch in s24.CNNS:
                m_c, sc_c, ym_c, ys_c = cnn_models[arch]
                p_c, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, x_arm, lm, "reg", device)
                maes.append(float(mean_absolute_error(age5, p_c)))
            res_fr[aname] = round(float(np.mean(maes)), 4)
        ext5_titration[f"eo_{int(fr*100)}pct"] = res_fr
        print(f"  [EXT5 EO={int(fr*100)}%] Raw={res_fr['Raw']:.4f} | Soft_v3={res_fr['Soft_DtE_v3']:.4f} | Soft_v4_M3={res_fr['Soft_DtE_v4_M3']:.4f} | M4={res_fr['Pathology_Safe_M4']:.4f}", flush=True)

    # ASEEG SCZ 0..100% EO Titration (8 non-CNN decoders trained on Native EC)
    qa = za["qc_pass_0p5_100uv"].astype(int) == 1
    if smoke:
        lbl_a = za["label_code"].astype(str)
        ia = np.concatenate([np.where(qa & (lbl_a == "HC"))[0][:15], np.where(qa & (lbl_a == "SCZ"))[0][:15]])
    else:
        ia = np.where(qa)[0]
    xa_ec, la_ec = za["X_ec_sub8"][ia], za["len_ec_sub8"][ia].astype(int)
    xa_eo, la_eo = za["X_eo_sub8"][ia], za["len_eo_sub8"][ia].astype(int)
    ya = (za["label_code"][ia].astype(str) == "SCZ").astype(int)
    ca_dummy = np.array(["aseeg"] * len(ia))
    folds_a = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 33).split(np.zeros(len(ya)), ya))
    F_a_ec = s24.encode_8_feature_backbones(xa_ec, la_ec, spd_ref_dev, fm_args)

    aseeg_titration: Dict[str, Any] = {}
    for fr in fracs:
        xm, lm = _mix_eo_fraction(xa_ec, la_ec, xa_eo, la_eo, fr, seed=SEED + 500 + int(fr * 100))
        xm_v3 = s24e.synth_eo2ec_v3(xm, lm, ca_dummy, b_v3, device, site_split_b2=False)[0]["WaveEdit_ZS"]
        xm_v4 = s42.synth_eo2ec_v4(xm, lm, b_v4, device)["WaveEdit_v4_ZS"]
        xm_sv3, _ = soft_dte_mix(xm, xm_v3, lm, det_b, None, "spec_only", 0.0, 1.0)
        xm_sv4, _ = soft_dte_mix(xm, xm_v4, lm, det_b, None, "spec_only", 0.25, 2.0)
        xm_m4, st_m4 = soft_dte_mix(xm, xm_v4, lm, det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])

        res_a: Dict[str, Any] = {"m4_gate_stats": st_m4}
        for aname, x_arm in (("Raw", s24.apply_car(xm, lm)), ("Soft_DtE_v3", xm_sv3), ("Soft_DtE_v4_M3", xm_sv4), ("Pathology_Safe_M4", xm_m4)):
            F_te = s24.encode_8_feature_backbones(x_arm, lm, spd_ref_dev, fm_args)
            oof = {bb: np.zeros(len(ya), dtype=np.float64) for bb in BACKBONES_8}
            for fi, (tr, va) in enumerate(folds_a):
                for bb in BACKBONES_8:
                    oof[bb][va] = _fit_logreg_fold(F_a_ec[bb][tr], ya[tr], F_te[bb][va], seed=SEED + fi)
            res_a[aname] = round(float(np.mean([roc_auc_score(ya, oof[bb]) for bb in BACKBONES_8])), 4)
        aseeg_titration[f"eo_{int(fr*100)}pct"] = res_a
        print(f"  [ASEEG EO={int(fr*100)}%] Raw={res_a['Raw']:.4f} | Soft_v3={res_a['Soft_DtE_v3']:.4f} | Soft_v4_M3={res_a['Soft_DtE_v4_M3']:.4f} | M4={res_a['Pathology_Safe_M4']:.4f}", flush=True)

    return {"ext5_brain_age_mean10_mae": ext5_titration, "aseeg_scz_mean8_auroc": aseeg_titration}


# ---------------------------------------------------------------------------
# 5. Part 2: Cross-Center WaveEdit-v4 + Label-Free Amplifier Re-Centering
# ---------------------------------------------------------------------------

def _eval_crosscenter_pair(
    name: str,
    x_src: np.ndarray,
    l_src: np.ndarray,
    y_src: np.ndarray,
    tgt_arms: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_tgt: np.ndarray,
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    seed: int,
) -> Dict[str, Any]:
    cov_src = s14.compute_spd_covariances(x_src, l_src, shrink=0.05)
    ref_src = s14.riemannian_mean(cov_src)
    src_f = s24.encode_8_feature_backbones(x_src, l_src, ref_src, fm_args)

    src_models: Dict[str, Tuple[LogisticRegression, np.ndarray, np.ndarray]] = {}
    for bb in BACKBONES_8:
        Xtr = src_f[bb]
        mu = np.mean(Xtr, axis=0)
        sd = np.maximum(np.std(Xtr, axis=0), 1e-6)
        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit((Xtr - mu) / sd, y_src)
        src_models[bb] = (clf, mu, sd)

    cnn_models = {
        arch: s24c.train_cnn_unified(arch, x_src, l_src, y_src, "clf", device, epochs=cnn_epochs, seed=seed)
        for arch in s24.CNNS
    }

    out_unaligned: Dict[str, Any] = {}
    out_recentered: Dict[str, Any] = {}
    for aname, (x_t, l_t) in tgt_arms.items():
        tf = s24.encode_8_feature_backbones(x_t, l_t, ref_src, fm_args)
        cov_t = s14.compute_spd_covariances(x_t, l_t, shrink=0.05)
        ref_t = s14.riemannian_mean(cov_t)
        cov_t_rec = s14.apply_rpa_recentering(cov_t, ref_t, ref_src)
        tf_spd_rec = s14.tangent_space_project(cov_t_rec, ref_src).astype(np.float64)

        pu, pr = {}, {}
        for bb in BACKBONES_8:
            clf, mu_s, sd_s = src_models[bb]
            Xt = tf[bb]
            pu[bb] = clf.predict_proba((Xt - mu_s) / sd_s)[:, 1]
            if bb == "riemannian_spd":
                pr[bb] = clf.predict_proba((tf_spd_rec - mu_s) / sd_s)[:, 1]
            else:
                mu_t = np.mean(Xt, axis=0)
                sd_t = np.maximum(np.std(Xt, axis=0), 1e-6)
                pr[bb] = clf.predict_proba((Xt - mu_t) / sd_t)[:, 1]

        for arch in s24.CNNS:
            m_c, sc_c, ym_c, ys_c = cnn_models[arch]
            p_raw, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, x_t, l_t, "clf", device)
            pu[arch] = p_raw
            logits = np.log(np.clip(p_raw, 1e-6, 1 - 1e-6) / np.clip(1 - p_raw, 1e-6, 1 - 1e-6))
            z_log = (logits - np.mean(logits)) / max(float(np.std(logits)), 1e-6)
            pr[arch] = 1.0 / (1.0 + np.exp(-np.clip(z_log, -20.0, 20.0)))

        ens_u = np.mean(np.stack([pu[m] for m in ALL10_MODELS], axis=0), axis=0)
        ens_r = np.mean(np.stack([pr[m] for m in ALL10_MODELS], axis=0), axis=0)
        out_unaligned[aname] = {
            "mean10_auroc": round(float(np.mean([roc_auc_score(y_tgt, pu[m]) for m in ALL10_MODELS])), 4),
            "ens10_auroc": round(float(roc_auc_score(y_tgt, ens_u)), 4),
        }
        out_recentered[aname] = {
            "mean10_auroc": round(float(np.mean([roc_auc_score(y_tgt, pr[m]) for m in ALL10_MODELS])), 4),
            "ens10_auroc": round(float(roc_auc_score(y_tgt, ens_r)), 4),
        }

    print(f"  [{name}] Unaligned: { {k: v['mean10_auroc'] for k, v in out_unaligned.items()} }", flush=True)
    print(f"  [{name}] ReCentered: { {k: v['mean10_auroc'] for k, v in out_recentered.items()} }", flush=True)
    return {"unaligned": out_unaligned, "label_free_recentered": out_recentered}


def run_part2_crosscenter_v4(
    d4: Any, ok_dev: np.ndarray, e5: Any, z5: Any, za: Any, b_v4_dev4: Dict[str, Any], b_v4_3src: Dict[str, Any], m4_info: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int,
) -> Dict[str, Any]:
    print("\n[Part 2] Running Cross-Center WaveEdit-v4 & Label-Free Amplifier Re-Centering...", flush=True)
    det_b, oc_b, sel = m4_info["det_bundle"], m4_info["oc_bundle"], m4_info["selected"]

    ds3478 = np.load(EXT_CACHE / "ds003478_paired_mdd.npz", allow_pickle=True)
    modma = np.load(EXT_CACHE / "modma_ec_mdd.npz", allow_pickle=True)
    ds7526 = np.load(EXT_CACHE / "ds007526_ec_pd.npz", allow_pickle=True)
    ds4584 = np.load(EXT_CACHE / "ds004584_eo_pd.npz", allow_pickle=True)
    repod = np.load(EXT_CACHE / "repod_ec_scz.npz", allow_pickle=True)

    lbl_dev = e5["dev4_label_code"].astype(str)
    m_td = (d4["cohort_code"].astype(str) == "tdbrain") & np.asarray(ok_dev, dtype=bool) & np.isin(lbl_dev, ["MDD", "HC"])
    itd = np.where(m_td)[0]
    x_td_ec, l_td_ec = d4["X_ec_sub8"][itd], d4["len_ec_sub8"][itd].astype(int)
    x_td_eo, l_td_eo = d4["X_eo_sub8"][itd], d4["len_eo_sub8"][itd].astype(int)
    y_td = (lbl_dev[itd] == "MDD").astype(int)

    m34 = (z5["cohort_code"].astype(str) == "ds003490") & (z5["len_ec_sub8"].astype(int) > 0) & (z5["len_eo_sub8"].astype(int) > 0)
    i34 = np.where(m34)[0]
    x34_ec, l34_ec = z5["X_ec_sub8"][i34], z5["len_ec_sub8"][i34].astype(int)
    x34_eo, l34_eo = z5["X_eo_sub8"][i34], z5["len_eo_sub8"][i34].astype(int)
    y34 = (z5["label_code"][i34].astype(str) == "PARKINSON").astype(int)
    age34 = z5["age"][i34].astype(np.float64)

    ma = za["qc_pass_0p5_100uv"].astype(int) == 1
    ia = np.where(ma)[0]
    xa_ec, la_ec = za["X_ec_sub8"][ia], za["len_ec_sub8"][ia].astype(int)
    xa_eo, la_eo = za["X_eo_sub8"][ia], za["len_eo_sub8"][ia].astype(int)
    ya = (za["label_code"][ia].astype(str) == "SCZ").astype(int)

    results: Dict[str, Any] = {}

    # 1. TDBRAIN EC -> ds003478
    x3478_ec, l3478_ec = ds3478["x_ec"], ds3478["n_ep_ec"].astype(int)
    x3478_eo, l3478_eo = ds3478["x_eo"], ds3478["n_ep_eo"].astype(int)
    y3478, age3478 = ds3478["y"].astype(int), ds3478["age"].astype(np.float64)
    ed3478 = s42.synth_eo2ec_v4(x3478_eo, l3478_eo, b_v4_dev4, device, ages_tgt=age3478)
    x3478_m4, _ = soft_dte_mix(x3478_eo, ed3478["WaveEdit_v4_ZS"], l3478_eo, det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])
    results["TDBRAIN_EC_to_ds003478"] = _eval_crosscenter_pair(
        "TDBRAIN_EC->ds003478", x_td_ec, l_td_ec, y_td,
        {"Target_EC": (x3478_ec, l3478_ec), "Target_EO": (x3478_eo, l3478_eo), "Target_EO_v4": (ed3478["WaveEdit_v4_ZS"], l3478_eo), "Target_EO_v4_AgeAware": (ed3478["WaveEdit_v4_AgeAware"], l3478_eo), "Target_EO_M4": (x3478_m4, l3478_eo)},
        y3478, fm_args, device, cnn_epochs, SEED + 101,
    )

    # 2. MODMA EC -> TDBRAIN
    xm_ec, lm_ec, ym = modma["x"], modma["n_ep"].astype(int), modma["y"].astype(int)
    ed_td = s42.synth_eo2ec_v4(x_td_eo, l_td_eo, b_v4_3src, device)
    x_td_m4, _ = soft_dte_mix(x_td_eo, ed_td["WaveEdit_v4_ZS"], l_td_eo, det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])
    results["MODMA_EC_to_TDBRAIN"] = _eval_crosscenter_pair(
        "MODMA_EC->TDBRAIN", xm_ec, lm_ec, ym,
        {"Target_EC": (x_td_ec, l_td_ec), "Target_EO": (x_td_eo, l_td_eo), "Target_EO_v4": (ed_td["WaveEdit_v4_ZS"], l_td_eo), "Target_EO_M4": (x_td_m4, l_td_eo)},
        y_td, fm_args, device, cnn_epochs, SEED + 202,
    )

    # 3. ds007526 EC -> ds003490
    ed34 = s42.synth_eo2ec_v4(x34_eo, l34_eo, b_v4_dev4, device, ages_tgt=age34)
    x34_m4, _ = soft_dte_mix(x34_eo, ed34["WaveEdit_v4_ZS"], l34_eo, det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])
    results["ds007526_EC_to_ds003490"] = _eval_crosscenter_pair(
        "ds007526_EC->ds003490", ds7526["x"], ds7526["n_ep"].astype(int), ds7526["y"].astype(int),
        {"Target_EC": (x34_ec, l34_ec), "Target_EO": (x34_eo, l34_eo), "Target_EO_v4": (ed34["WaveEdit_v4_ZS"], l34_eo), "Target_EO_v4_AgeAware": (ed34["WaveEdit_v4_AgeAware"], l34_eo), "Target_EO_M4": (x34_m4, l34_eo)},
        y34, fm_args, device, cnn_epochs, SEED + 303,
    )

    # 4. ds004584 EO -> ds003490
    x34_ec_rev_v4 = s42.synth_ec2eo_v4(x34_ec, l34_ec, b_v4_dev4, device)
    results["ds004584_EO_to_ds003490"] = _eval_crosscenter_pair(
        "ds004584_EO->ds003490", ds4584["x"], ds4584["n_ep"].astype(int), ds4584["y"].astype(int),
        {"Target_EO": (x34_eo, l34_eo), "Target_EC": (x34_ec, l34_ec), "Target_EC_RevEO_v4": (x34_ec_rev_v4, l34_ec)},
        y34, fm_args, device, cnn_epochs, SEED + 404,
    )

    # 5. repod_scz EC -> ASEEG
    ed_a = s42.synth_eo2ec_v4(xa_eo, la_eo, b_v4_dev4, device)
    xa_m4, _ = soft_dte_mix(xa_eo, ed_a["WaveEdit_v4_ZS"], la_eo, det_b, oc_b, sel["mode"], sel["p_low"], sel["gamma"])
    results["repod_EC_to_ASEEG"] = _eval_crosscenter_pair(
        "repod_EC->ASEEG", repod["x"], repod["n_ep"].astype(int), repod["y"].astype(int),
        {"Target_EC": (xa_ec, la_ec), "Target_EO": (xa_eo, la_eo), "Target_EO_v4": (ed_a["WaveEdit_v4_ZS"], la_eo), "Target_EO_M4": (xa_m4, la_eo)},
        ya, fm_args, device, cnn_epochs, SEED + 505,
    )

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 44: Pathology-Safe M4 Router & Cross-Center WaveEdit-v4 | device={device} | smoke={args.smoke} ===", flush=True)

    cnn_epochs = 4 if args.smoke else 25
    n_boot = 200 if args.smoke else 2000

    s24.train_eeg_cnn = s24c.train_cnn_unified
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    z5 = e5
    za = np.load(RES_DIR / "waveform_aseeg_sub8ep.npz", allow_pickle=True)

    b_v3_dev4 = s24e.load_waveedit_v3_checkpoint(CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt", device)
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt", device)
    b_v4_3src = s42.load_waveedit_v4_checkpoint(CKPT_V4_DIR / "waveedit_v4_3src_loco_locked.pt", device)

    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)
    cov_ec_dev = s14.compute_spd_covariances(d4["X_ec_sub8"][ok_dev], d4["len_ec_sub8"][ok_dev].astype(int), shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)

    m4_info = run_stage_a_m4_loco_selection(d4, ok_dev, b_v4_dev4, device=device, smoke=args.smoke)
    part1a = run_ds004504_dementia_safety(b_v3_dev4, b_v4_dev4, m4_info, spd_ref_dev, fm_args, device=device, cnn_epochs=cnn_epochs, n_boot=n_boot)
    part1b = run_eo_titration_m4(d4, ok_dev, z5, za, b_v3_dev4, b_v4_dev4, m4_info, spd_ref_dev, fm_args, device=device, cnn_epochs=cnn_epochs, smoke=args.smoke)
    part2 = run_part2_crosscenter_v4(d4, ok_dev, e5, z5, za, b_v4_dev4, b_v4_3src, m4_info, fm_args, device=device, cnn_epochs=cnn_epochs)

    payload = {
        "protocol": "step44_pathology_safe_router_and_v4_crosscenter",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.time() - t0, 2),
        "m4_loco_selection": {k: v for k, v in m4_info.items() if k not in ("oc_bundle", "det_bundle")},
        "part1a_ds004504_dementia_safety": part1a,
        "part1b_eo_titration_m4": part1b,
        "part2_crosscenter_v4_and_recentering": part2,
    }
    if args.smoke:
        print(f"\n[SMOKE PASS] Step 44 completed in {payload['elapsed_s']}s (no production JSON written).", flush=True)
    else:
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n=== STEP 44 COMPLETE in {payload['elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
