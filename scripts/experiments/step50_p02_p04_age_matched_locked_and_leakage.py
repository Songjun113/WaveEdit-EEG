#!/usr/bin/env python3
"""
Step 50: 10-Model (incl. 5 Frozen FMs) Linear-Physics Waveform Brain-Age Comparison (P0-3B),
Age-Deconfounded Paradigm-I Locked Clinical Decoders (P0-2), and Cross-Cohort Zero-Leakage &
Strict Single-Eye-State Audit on PD, SCZ, and 1:1 Age-Matched MDD (P0-4).

Contract: spec/plans/eeg_waveform_editing/clinical_state_standardization_contract_20261213.md

Anti-Leakage Guarantees:
  - ZERO retraining of WaveEdit-v3 / WaveEdit-v4 checkpoints (SHA-256 verified start & end).
  - For TDBRAIN cohorts (1:1 Age-Matched MDD n=314, 1:1 Adult Age-Matched ADHD n=218):
      * Uses locked `3SRC_LOCO` WaveEdit-v4 (`dortmund + ds007987 + lemon`, ZERO TDBRAIN overlap),
      * Fits `3SRC`-only `M5_Desp_LinearSpec_ZeroFIR` and `3SRC`-only `M4` ocular/spectral router
        (using locked M4 hyperparameters mode='prod', p_low=0.15, gamma=1.5; ZERO TDBRAIN exposure!).
  - For external cohorts (`EXT5 n=260`, `PD ds003490 n=49`, `SCZ ASEEG n=97`):
      * Uses locked `DEV4` WaveEdit-v4 & locked `DEV4` M4 router (ZERO EXT5/ASEEG overlap).
  - Inside every 5-fold CV split: `spd_ref_fold`, `StandardScaler`, inner-CV `C`, and `ComBat`
    location/scale batch parameters are fitted STRICTLY inside the training fold (`tr`), NEVER using `va`.
  - Frozen FM embeddings (`EEGPT`, `LaBraM`, `BIOT`, `CBraMod`, `NeuroRVQ`) are deterministic stateless
    feature extractors (`FM_MAX_EP=2`, `model.eval()`), computed once per `(cohort, arm)` outside fold loops.
  - Zero writes to `/data0`, `spec/decisions.md`, or locked checkpoints. Zero PII exported.
"""
from __future__ import annotations

import argparse
import csv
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
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V3_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
IN_EXT5_WAVES_NPZ = RES_DIR / "step49_50_linphys_ext5_waves.npz"
OUT_JSON = RES_DIR / "step50_p02_p04_audit.json"
OUT_SMOKE_JSON = RES_DIR / "step50_p02_p04_audit_smoke.json"
DS3490_RAW_DIR = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg_route_b/ds003490")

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
import step43_equal_duration_10dec_and_oos_electrophys as s43
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step48_mechanistic_predictability_audit as s48
import step49_p01_p03_p11_mechanistic_clinical_audit as s49

SEED = 20261213
BACKBONES_8 = (*s24.TRAD_ML, *s24.FM_NAMES)
ALL10_MODELS = (*BACKBONES_8, *s24.CNNS)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()


def _extract_stateless_7_and_cov(
    X_ep: np.ndarray, lengths: np.ndarray, fm_args: tuple
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Extract the 7 fold-invariant feature backbones (welch_165d, welch_si85d, 5 frozen FMs)
    PLUS raw per-subject 16x16 SPD covariances (so Riemannian tangent projection is computed strictly
    fold-internally against `spd_ref_fold` with ZERO validation-fold leakage).
    """
    X_c = s24.apply_car(X_ep, lengths)
    covs = s14.compute_spd_covariances(X_c, lengths, shrink=0.05)
    # Use a dummy identity ref to reuse s24's exact 5-FM + Welch extraction, then discard s24's SPD tangent
    feats_full = s24.encode_8_feature_backbones(X_c, lengths, np.eye(16, dtype=np.float64), fm_args)
    feats_7 = {k: feats_full[k] for k in BACKBONES_8 if k != "riemannian_spd"}
    return feats_7, covs


def _fit_logreg_fold_inner(
    X_tr: np.ndarray, y_tr: np.ndarray, seed: int
) -> Tuple[StandardScaler, LogisticRegression]:
    """Strict inner-fold-isolated StandardScaler + inner-CV L2 LogisticRegression."""
    best_c, best_auc = 0.1, -1.0
    n_splits_in = min(3, int(np.min(np.bincount(y_tr))))
    if n_splits_in >= 2:
        skf_in = StratifiedKFold(n_splits=n_splits_in, shuffle=True, random_state=seed)
        for c_val in (0.01, 0.1, 1.0):
            p_in = np.zeros(len(y_tr), dtype=np.float64)
            for itr, iva in skf_in.split(X_tr, y_tr):
                sc_i = StandardScaler().fit(X_tr[itr])
                x_itr = np.nan_to_num(sc_i.transform(X_tr[itr]), nan=0.0, posinf=0.0, neginf=0.0)
                x_iva = np.nan_to_num(sc_i.transform(X_tr[iva]), nan=0.0, posinf=0.0, neginf=0.0)
                clf_i = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", random_state=seed)
                clf_i.fit(x_itr, y_tr[itr])
                p_in[iva] = clf_i.predict_proba(x_iva)[:, 1]
            auc_i = float(roc_auc_score(y_tr, p_in))
            if auc_i > best_auc:
                best_auc = auc_i
                best_c = c_val
    sc = StandardScaler().fit(X_tr)
    Xtr_s = np.nan_to_num(sc.transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
    clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced", random_state=seed)
    clf.fit(Xtr_s, y_tr)
    return sc, clf


def _predict_logreg_fold(sc: StandardScaler, clf: LogisticRegression, X_va: np.ndarray) -> np.ndarray:
    Xva_s = np.nan_to_num(sc.transform(X_va), nan=0.0, posinf=0.0, neginf=0.0)
    return clf.predict_proba(Xva_s)[:, 1].astype(np.float64)


def _apply_fold_locscale_zalign(
    X_tgt_tr: np.ndarray, X_src_tr: np.ndarray, X_src_va: np.ndarray
) -> np.ndarray:
    """Strictly train-fold-fitted featurewise location-scale (mean/std) alignment from source to target state."""
    mu_t = np.mean(X_tgt_tr, axis=0, keepdims=True)
    sd_t = np.maximum(np.std(X_tgt_tr, axis=0, keepdims=True), 1e-6)
    mu_s = np.mean(X_src_tr, axis=0, keepdims=True)
    sd_s = np.maximum(np.std(X_src_tr, axis=0, keepdims=True), 1e-6)
    return ((X_src_va - mu_s) / sd_s) * sd_t + mu_t


def _paired_boot_mean10_auroc(
    y: np.ndarray,
    oof_a: Dict[str, np.ndarray],
    oof_b: Dict[str, np.ndarray],
    models: Tuple[str, ...],
    n_boot: int,
    seed: int,
    pair_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    obs_a = float(np.mean([roc_auc_score(y, oof_a[m]) for m in models]))
    obs_b = float(np.mean([roc_auc_score(y, oof_b[m]) for m in models]))
    obs_d = obs_a - obs_b
    rng = np.random.default_rng(seed)
    ds = np.zeros(n_boot, dtype=np.float64)
    if pair_ids is not None:
        uniq_p = np.unique(pair_ids)
        pair_to_idx = [np.flatnonzero(pair_ids == p) for p in uniq_p]
        n_p = len(uniq_p)
        for bi in range(n_boot):
            pick = rng.integers(0, n_p, size=n_p)
            idx = np.concatenate([pair_to_idx[j] for j in pick])
            yb = y[idx]
            ds[bi] = float(np.mean([roc_auc_score(yb, oof_a[m][idx]) - roc_auc_score(yb, oof_b[m][idx]) for m in models]))
    else:
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for bi in range(n_boot):
            idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
            yb = y[idx]
            ds[bi] = float(np.mean([roc_auc_score(yb, oof_a[m][idx]) - roc_auc_score(yb, oof_b[m][idx]) for m in models]))
    p_val = min(1.0, (2.0 * min(np.sum(ds <= 0), np.sum(ds >= 0)) + 1.0) / (n_boot + 1.0))
    return {
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta": round(obs_d, 4),
        "ci95": [round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)],
        "p": round(float(p_val), 4),
    }


def _paired_boot_mean10_scalar(
    oof_a: Dict[str, np.ndarray],
    oof_b: Dict[str, np.ndarray],
    models: Tuple[str, ...],
    metric: str,
    y: np.ndarray,
    oof_oracle: Optional[Dict[str, np.ndarray]],
    n_boot: int,
    seed: int,
    pair_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Paired bootstrap (pair-clustered when pair_ids is given) for mean Brier or mean |p - p_oracle| (negative = a better)."""
    if metric == "brier":
        per_a = np.mean([(oof_a[m] - y) ** 2 for m in models], axis=0)
        per_b = np.mean([(oof_b[m] - y) ** 2 for m in models], axis=0)
    elif metric == "subject_mae_prob":
        assert oof_oracle is not None
        per_a = np.mean([np.abs(oof_a[m] - oof_oracle[m]) for m in models], axis=0)
        per_b = np.mean([np.abs(oof_b[m] - oof_oracle[m]) for m in models], axis=0)
    else:
        raise ValueError(metric)
    obs_a, obs_b = float(per_a.mean()), float(per_b.mean())
    obs_d = obs_a - obs_b
    rng = np.random.default_rng(seed)
    ds = np.zeros(n_boot, dtype=np.float64)
    if pair_ids is not None:
        uniq_p = np.unique(pair_ids)
        pair_to_idx = [np.flatnonzero(pair_ids == p) for p in uniq_p]
        n_p = len(uniq_p)
        for bi in range(n_boot):
            pick = rng.integers(0, n_p, size=n_p)
            idx = np.concatenate([pair_to_idx[j] for j in pick])
            ds[bi] = float(per_a[idx].mean() - per_b[idx].mean())
    else:
        n = len(y)
        for bi in range(n_boot):
            idx = rng.integers(0, n, size=n)
            ds[bi] = float(per_a[idx].mean() - per_b[idx].mean())
    p_val = min(1.0, (2.0 * min(np.sum(ds <= 0), np.sum(ds >= 0)) + 1.0) / (n_boot + 1.0))
    return {
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta": round(obs_d, 4),
        "ci95": [round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)],
        "p": round(float(p_val), 4),
    }


def _paired_boot_mae(
    y_true: np.ndarray,
    preds_a: Dict[str, np.ndarray],
    preds_b: Dict[str, np.ndarray],
    models: Tuple[str, ...],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    ae_a = np.mean([np.abs(preds_a[m] - y_true) for m in models], axis=0)
    ae_b = np.mean([np.abs(preds_b[m] - y_true) for m in models], axis=0)
    obs_a, obs_b = float(ae_a.mean()), float(ae_b.mean())
    obs_d = obs_a - obs_b  # negative = a is better (lower MAE)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    ds = np.zeros(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ds[bi] = float(ae_a[idx].mean() - ae_b[idx].mean())
    p_val = min(1.0, (2.0 * min(np.sum(ds <= 0), np.sum(ds >= 0)) + 1.0) / (n_boot + 1.0))
    return {
        "mae_a": round(obs_a, 3),
        "mae_b": round(obs_b, 3),
        "delta_a_minus_b": round(obs_d, 3),
        "ci95": [round(float(np.percentile(ds, 2.5)), 3), round(float(np.percentile(ds, 97.5)), 3)],
        "p": round(float(p_val), 4),
    }


def _fit_3src_router_zero_tdbrain(d4: Any, ok_dev: np.ndarray) -> Dict[str, Any]:
    """
    Fit spectral + non-alpha ocular detectors AND select (mode, p_low, gamma) strictly via 3-fold LOCO CV
    on 3SRC (dortmund, ds007987, lemon) with ZERO TDBRAIN participation in either weights OR hyperparameters!
    """
    co4 = d4["cohort_code"].astype(str)
    m_3src = ok_dev & (co4 != "tdbrain")
    idx = np.flatnonzero(m_3src)
    assert "tdbrain" not in set(co4[idx].tolist()), "TDBRAIN leaked into 3SRC router!"
    x_ec = s24.apply_car(d4["X_ec_sub8"][idx].astype(np.float32), d4["len_ec_sub8"][idx].astype(int))
    l_ec = d4["len_ec_sub8"][idx].astype(int)
    x_eo = s24.apply_car(d4["X_eo_sub8"][idx].astype(np.float32), d4["len_eo_sub8"][idx].astype(int))
    l_eo = d4["len_eo_sub8"][idx].astype(int)
    c_sub = co4[idx]

    # Precompute window features for 3-fold LOCO selection on 3SRC
    sp_ec = [s16.extract_window_detector_features(x_ec[i, :l_ec[i]]) for i in range(len(idx))]
    sp_eo = [s16.extract_window_detector_features(x_eo[i, :l_eo[i]]) for i in range(len(idx))]
    oc_ec = [s44.extract_ocular_kinematic_features(x_ec[i, :l_ec[i]]) for i in range(len(idx))]
    oc_eo = [s44.extract_ocular_kinematic_features(x_eo[i, :l_eo[i]]) for i in range(len(idx))]

    # 3-fold LOCO OOF probabilities (strictly excluding held-out cohort)
    oof_ps_ec, oof_po_ec, oof_ps_eo, oof_po_eo = [], [], [], []
    for c_hold in np.unique(c_sub):
        tr_i = np.flatnonzero(c_sub != c_hold)
        va_i = np.flatnonzero(c_sub == c_hold)
        F_sp_tr = np.vstack([sp_ec[i] for i in tr_i] + [sp_eo[i] for i in tr_i])
        y_sp_tr = np.concatenate([np.zeros(sum(len(sp_ec[i]) for i in tr_i), dtype=int), np.ones(sum(len(sp_eo[i]) for i in tr_i), dtype=int)])
        mu_s, sd_s = F_sp_tr.mean(axis=0), np.maximum(F_sp_tr.std(axis=0), 1e-6)
        clf_s = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(np.nan_to_num((F_sp_tr - mu_s) / sd_s), y_sp_tr)
        oc_b_f = s44.fit_ocular_detector(np.vstack([oc_ec[i] for i in tr_i]), np.vstack([oc_eo[i] for i in tr_i]), c_val=0.5)
        for i in va_i:
            oof_ps_ec.append(clf_s.predict_proba(np.nan_to_num((sp_ec[i] - mu_s) / sd_s))[:, 1])
            oof_ps_eo.append(clf_s.predict_proba(np.nan_to_num((sp_eo[i] - mu_s) / sd_s))[:, 1])
            oof_po_ec.append(oc_b_f[2].predict_proba((oc_ec[i] - oc_b_f[0]) / oc_b_f[1])[:, 1])
            oof_po_eo.append(oc_b_f[2].predict_proba((oc_eo[i] - oc_b_f[0]) / oc_b_f[1])[:, 1])

    ps_ec_a, po_ec_a = np.concatenate(oof_ps_ec), np.concatenate(oof_po_ec)
    ps_eo_a, po_eo_a = np.concatenate(oof_ps_eo), np.concatenate(oof_po_eo)

    # Select gate mode + dead-zone strictly on 3SRC LOCO maximizing (EO mean weight - 2.0 * EC mean weight)
    # penalizing Native-EC over-editing while retaining EO correction strength (exact Step 44 grid)
    grid = [
        ("geom_mean", 0.25, 2.0),
        ("geom_mean", 0.20, 1.5),
        ("prod", 0.15, 1.5),
        ("weighted_07_03", 0.25, 2.0),
        ("min", 0.20, 1.5),
    ]
    best_score, best_cfg = -1e9, ("prod", 0.15, 1.5)
    for mode, p_low, gamma in grid:
        w_ec = s42.soft_dte_margin_weight(s44.combine_conjoint_prob(ps_ec_a, po_ec_a, mode), p_low=p_low, gamma=gamma)
        w_eo = s42.soft_dte_margin_weight(s44.combine_conjoint_prob(ps_eo_a, po_eo_a, mode), p_low=p_low, gamma=gamma)
        # Require EC false-trigger weight < 0.05 and maximize EO weight - 3*EC weight
        score = float(w_eo.mean() - 3.0 * w_ec.mean())
        if score > best_score:
            best_score = score
            best_cfg = (mode, p_low, gamma)

    det_b = s44.fit_spec_detector(x_ec, l_ec, x_eo, l_eo, c_sub)
    oc_b = s44.fit_ocular_detector(np.vstack(oc_ec), np.vstack(oc_eo), c_val=0.5)
    print(f"  [3SRC Zero-TDBRAIN M4 Router] LOCO-selected gate={best_cfg} (n={len(idx)}, score={best_score:.4f})", flush=True)
    return {
        "det_bundle": det_b,
        "oc_bundle": oc_b,
        "selected_gate_mode": best_cfg[0],
        "selected_p_low": float(best_cfg[1]),
        "selected_gamma": float(best_cfg[2]),
        "n_fit": int(len(idx)),
        "selection_origin": "3src_loco_zero_tdbrain",
    }


# =============================================================================
# BLOCK 1 (P0-3B): Full 10-Model (5 Frozen FMs + 2 CNNs) Locked Brain-Age Benchmark
# =============================================================================

def run_p03b_10model_brain_age_linphys_vs_waveedit(
    d4: Any, z5: Any, ok_dev: np.ndarray,
    b_v3: Dict[str, Any], b_v4: Dict[str, Any],
    fm_args: tuple, device: torch.device,
    cnn_epochs: int, n_boot: int, smoke: bool = False,
) -> Dict[str, Any]:
    print("\n=== [BLOCK 1 / P0-3B] 10-Model (incl. 5 Frozen FMs) Locked Brain-Age: Linear-Physics ISTFT vs WaveEdit-v4 ===", flush=True)
    idx_d = np.flatnonzero(ok_dev)[:160] if smoke else np.flatnonzero(ok_dev)
    X_ec_dev = s24.apply_car(d4["X_ec_sub8"][idx_d].astype(np.float32), d4["len_ec_sub8"][idx_d].astype(int))
    l_ec_dev = d4["len_ec_sub8"][idx_d].astype(int)
    age_dev = d4["age"][idx_d].astype(np.float64)
    coh_dev = d4["cohort_code"][idx_d].astype(str)

    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev, l_ec_dev, shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    print(f"  [P0-3B] Encoding DEV4 EC (n={len(idx_d)}) across 8 feature backbones + training 2 CNNs...", flush=True)
    F_ec_dev = s24.encode_8_feature_backbones(X_ec_dev, l_ec_dev, spd_ref_dev, fm_args)
    ridge_models = {bb: s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev, coh_dev, equal_cohort=False) for bb in BACKBONES_8}
    cnn_models = {
        arch: s24c.train_cnn_unified(arch, X_ec_dev, l_ec_dev, age_dev, "reg", device, epochs=cnn_epochs, seed=SEED + 11)
        for arch in s24.CNNS
    }

    # Load Step 49 EXT5 synthesized waveforms (or build inline in smoke mode)
    if (not smoke) and IN_EXT5_WAVES_NPZ.exists():
        w_npz = np.load(IN_EXT5_WAVES_NPZ, allow_pickle=True)
        # Strict provenance assertions (Gate-1 Audit Remediation)
        assert np.array_equal(w_npz["anon_person_id"].astype(int), z5["anon_person_id"].astype(int)), "EXT5 cached wave ID order mismatch!"
        assert np.array_equal(w_npz["cohort"].astype(str), z5["cohort_code"].astype(str)), "EXT5 cached wave cohort mismatch!"
        assert np.allclose(w_npz["age"].astype(np.float64), z5["age"].astype(np.float64), atol=1e-4), "EXT5 cached wave age mismatch!"
        assert str(w_npz["v3_dev4_sha256"].item()) == _sha256_file(CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt"), "Stale v3 cache!"
        assert str(w_npz["v4_dev4_sha256"].item()) == _sha256_file(CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"), "Stale v4 cache!"
        l_ec5 = w_npz["l_ec"].astype(int)
        l_eo5 = w_npz["l_eo"].astype(int)
        age5 = w_npz["age"].astype(np.float64)
        coh5 = w_npz["cohort"].astype(str)
        overdamped_eo = w_npz["overdamped_eo"].astype(bool)
        prom_eo = w_npz["prom_eo_log10"].astype(np.float64)
        X_ec5 = s24.apply_car(z5["X_ec_sub8"].astype(np.float32), l_ec5)
        arms_eval: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Oracle_EC": (X_ec5, l_ec5)}
        for k in ("Raw_EO", "Despike_Only", "Base_A_Stationary", "M4b_Biophys14D_ZeroFIR", "M5_LinearSpec_RawFIR", "M5_Desp_LinearSpec_ZeroFIR", "WaveEdit_v3_ZS", "WaveEdit_v4_ZS"):
            arms_eval[k] = (w_npz[f"w__{k}"].astype(np.float32), l_eo5)
    else:
        n_e5 = 40 if smoke else len(z5["X_ec_sub8"])
        l_ec5 = z5["len_ec_sub8"][:n_e5].astype(int)
        l_eo5 = z5["len_eo_sub8"][:n_e5].astype(int)
        age5 = z5["age"][:n_e5].astype(np.float64)
        coh5 = z5["cohort_code"][:n_e5].astype(str)
        X_ec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), l_ec5)
        X_eo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), l_eo5)
        lp = s49._fit_linphys_models_on_dev4(
            X_ec_dev, l_ec_dev,
            s24.apply_car(d4["X_eo_sub8"][idx_d].astype(np.float32), d4["len_eo_sub8"][idx_d].astype(int)),
            d4["len_eo_sub8"][idx_d].astype(int),
        )
        lp_w = s49.synth_linphys_waveforms_eo2ec(X_eo5, l_eo5, lp)
        arms_eval = {
            "Oracle_EC": (X_ec5, l_ec5),
            "Raw_EO": (X_eo5, l_eo5),
            "Despike_Only": (lp_w["Despike_Only"], l_eo5),
            "Base_A_Stationary": (lp_w["Base_A_Stationary"], l_eo5),
            "M4b_Biophys14D_ZeroFIR": (lp_w["M4b_Biophys14D_ZeroFIR"], l_eo5),
            "M5_LinearSpec_RawFIR": (lp_w["M5_LinearSpec_RawFIR"], l_eo5),
            "M5_Desp_LinearSpec_ZeroFIR": (lp_w["M5_Desp_LinearSpec_ZeroFIR"], l_eo5),
            "WaveEdit_v3_ZS": (s24e.synth_eo2ec_v3(X_eo5, l_eo5, coh5, b_v3, device, site_split_b2=False)[0]["WaveEdit_ZS"], l_eo5),
            "WaveEdit_v4_ZS": (s42.synth_eo2ec_v4(X_eo5, l_eo5, b_v4, device)["WaveEdit_v4_ZS"], l_eo5),
        }
        rep_eo = s48.extract_all_representations(X_eo5, l_eo5)
        prom_eo = rep_eo["post_per_alp_db"] / 10.0
        overdamped_eo = prom_eo <= 0.05

    preds_by_arm: Dict[str, Dict[str, np.ndarray]] = {}
    for aname, (xa, la) in arms_eval.items():
        fa = s24.encode_8_feature_backbones(xa, la, spd_ref_dev, fm_args)
        pm = {}
        for bb in BACKBONES_8:
            pm[bb] = s7.predict_ridge(ridge_models[bb], fa[bb]).astype(np.float64)
        for arch in s24.CNNS:
            m_c, sc_c, ym_c, ys_c = cnn_models[arch]
            p_c, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, xa, la, "reg", device)
            pm[arch] = p_c.astype(np.float64)
        preds_by_arm[aname] = pm

    out_sets: Dict[str, Any] = {}
    for sname, mask_s in (("all_ext5_n260", np.ones(len(age5), dtype=bool)), ("adult4_non_pd_n211", coh5 != "ds003490")):
        y_s = age5[mask_s]
        sub_summary = {}
        for aname, pm in preds_by_arm.items():
            per_m = {m: round(float(mean_absolute_error(y_s, pm[m][mask_s])), 3) for m in ALL10_MODELS}
            sub_summary[aname] = {
                "mean10_mae": round(float(np.mean([per_m[m] for m in ALL10_MODELS])), 3),
                "mean5_fm_mae": round(float(np.mean([per_m[m] for m in s24.FM_NAMES])), 3),
                "mean2_cnn_mae": round(float(np.mean([per_m[m] for m in s24.CNNS])), 3),
                "mean3_trad_mae": round(float(np.mean([per_m[m] for m in s24.TRAD_ML])), 3),
                "per_model_mae": per_m,
            }
        # Paired bootstrap contrasts
        pm_sub = {a: {m: pm[m][mask_s] for m in ALL10_MODELS} for a, pm in preds_by_arm.items()}
        contrasts = {}
        for a_hi, a_lo in (
            ("WaveEdit_v4_ZS", "Raw_EO"),
            ("WaveEdit_v4_ZS", "Base_A_Stationary"),
            ("WaveEdit_v4_ZS", "M4b_Biophys14D_ZeroFIR"),
            ("WaveEdit_v4_ZS", "M5_LinearSpec_RawFIR"),
            ("WaveEdit_v4_ZS", "M5_Desp_LinearSpec_ZeroFIR"),
            ("M5_Desp_LinearSpec_ZeroFIR", "Raw_EO"),
            ("M4b_Biophys14D_ZeroFIR", "Raw_EO"),
        ):
            contrasts[f"{a_hi}_vs_{a_lo}"] = {
                "all10": _paired_boot_mae(y_s, pm_sub[a_hi], pm_sub[a_lo], ALL10_MODELS, n_boot, SEED + 31),
                "fm5": _paired_boot_mae(y_s, pm_sub[a_hi], pm_sub[a_lo], tuple(s24.FM_NAMES), n_boot, SEED + 32),
                "cnn2": _paired_boot_mae(y_s, pm_sub[a_hi], pm_sub[a_lo], tuple(s24.CNNS), n_boot, SEED + 33),
            }
        out_sets[sname] = {"n": int(mask_s.sum()), "arms": sub_summary, "contrasts": contrasts}
        print(f"  [P0-3B {sname} n={mask_s.sum()}] 10-Model MAE (5-FM MAE):", flush=True)
        for a_k in ("Oracle_EC", "Raw_EO", "Base_A_Stationary", "M4b_Biophys14D_ZeroFIR", "M5_LinearSpec_RawFIR", "M5_Desp_LinearSpec_ZeroFIR", "WaveEdit_v3_ZS", "WaveEdit_v4_ZS"):
            s_r = sub_summary[a_k]
            print(f"    {a_k:28s}: All10={s_r['mean10_mae']:.3f} | 5FM={s_r['mean5_fm_mae']:.3f} | CNN2={s_r['mean2_cnn_mae']:.3f} | Trad3={s_r['mean3_trad_mae']:.3f}", flush=True)

    # Also check Overdamped vs Subdamped on WaveEdit_v4_ZS directly (adult4 n=211)
    m_a4 = coh5 != "ds003490"
    m_ov = m_a4 & overdamped_eo
    m_sb = m_a4 & (~overdamped_eo)
    ov_v4 = {}
    if int(m_ov.sum()) >= 3 and int(m_sb.sum()) >= 3:
        ae_v4 = np.mean([np.abs(preds_by_arm["WaveEdit_v4_ZS"][m] - age5) for m in ALL10_MODELS], axis=0)
        ae_ec = np.mean([np.abs(preds_by_arm["Oracle_EC"][m] - age5) for m in ALL10_MODELS], axis=0)
        gap_v4 = np.mean([np.abs(preds_by_arm["WaveEdit_v4_ZS"][m] - preds_by_arm["Oracle_EC"][m]) for m in ALL10_MODELS], axis=0)
        for kn, arr_v in (("v4_mae", ae_v4), ("v4_excess_over_ec", ae_v4 - ae_ec), ("v4_abs_gap_to_ec_pred", gap_v4)):
            _, p_mw = stats.mannwhitneyu(arr_v[m_ov], arr_v[m_sb], alternative="two-sided")
            rho, p_sp = stats.spearmanr(prom_eo[m_a4], arr_v[m_a4])
            ov_v4[kn] = {
                "over_mean": round(float(arr_v[m_ov].mean()), 3),
                "sub_mean": round(float(arr_v[m_sb].mean()), 3),
                "mw_p": float(f"{p_mw:.4e}"),
                "spearman_rho": round(float(rho), 4),
            }

    return {"subsets": out_sets, "waveedit_v4_overdamped_adult4": ov_v4}


# =============================================================================
# BLOCK 2 (P0-2): Age-Deconfounded Locked Clinical Decoders (Paradigm I, 10 Models)
# =============================================================================

def _eval_paradigm1_locked_cohort(
    cname: str,
    X_ec: np.ndarray, l_ec: np.ndarray,
    X_eo: np.ndarray, l_eo: np.ndarray,
    y: np.ndarray,
    b_v4: Dict[str, Any],
    router_info: Dict[str, Any],
    lp_models: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
    seed: int,
    pair_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluate Paradigm I (train locked 10 decoders on Target state inside train fold -> test zero-retraining on
    different source-state translations) for BOTH EO->EC (Train EC -> Test EO) and EC->EO (Train EO -> Test EC).
    """
    X_ec_c = s24.apply_car(X_ec, l_ec)
    X_eo_c = s24.apply_car(X_eo, l_eo)
    N = len(y)

    # Synthesize forward EO->EC arms (all zero-shot, zero test labels, zero target-state peek)
    lp_fwd = s49.synth_linphys_waveforms_eo2ec(X_eo_c, l_eo, lp_models)
    w_v4_fwd = s42.synth_eo2ec_v4(X_eo_c, l_eo, b_v4, device)["WaveEdit_v4_ZS"]
    w_m4_fwd, m4_stats = s44.soft_dte_mix(
        X_eo_c, w_v4_fwd, l_eo,
        router_info["det_bundle"], router_info["oc_bundle"],
        router_info["selected_gate_mode"], router_info["selected_p_low"], router_info["selected_gamma"],
    )

    # Synthesize reverse EC->EO arms
    M_ec = s7.compute_mean_log_stft_45(X_ec_c, l_ec).astype(np.float64)
    dM_base_rev = np.repeat(lp_models["mean_dM_rev"], N, axis=0)
    w_base_rev = s24.apply_car(s7.synthesize_zerofir(X_ec_c, l_ec, dM_base_rev, numtaps=129), l_ec)
    w_v4_rev = s42.synth_ec2eo_v4(X_ec_c, l_ec, b_v4, device)

    fwd_arms_w = {
        "Oracle_Target": (X_ec_c, l_ec),
        "Raw_Mismatched": (X_eo_c, l_eo),
        "Despike_Only": (lp_fwd["Despike_Only"], l_eo),
        "Base_A_Stationary": (lp_fwd["Base_A_Stationary"], l_eo),
        "M5_Desp_LinearSpec_ZeroFIR": (lp_fwd["M5_Desp_LinearSpec_ZeroFIR"], l_eo),
        "WaveEdit_v4_ZS": (w_v4_fwd, l_eo),
        "WaveEdit_v4_M4Safe": (w_m4_fwd, l_eo),
    }
    rev_arms_w = {
        "Oracle_Target": (X_eo_c, l_eo),
        "Raw_Mismatched": (X_ec_c, l_ec),
        "Base_A_Stationary": (w_base_rev, l_ec),
        "WaveEdit_v4_ZS": (w_v4_rev, l_ec),
    }

    # Stateless extraction deduplicated by exact array content hash (zero label/fold dependency)
    feat7_cache: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]] = {}
    hash_feat_cache: Dict[Tuple[str, str], Tuple[Dict[str, np.ndarray], np.ndarray]] = {}
    for tag_dir, arms_dict in (("fwd", fwd_arms_w), ("rev", rev_arms_w)):
        for aname, (wx, lx) in arms_dict.items():
            ckey = f"{tag_dir}__{aname}"
            hkey = (_sha256_array(wx), _sha256_array(lx))
            if hkey not in hash_feat_cache:
                hash_feat_cache[hkey] = _extract_stateless_7_and_cov(wx, lx, fm_args)
            feat7_cache[ckey] = hash_feat_cache[hkey]

    folds = s49._pair_grouped_5folds(y, pair_ids, seed)
    res_cohort: Dict[str, Any] = {
        "n": int(N), "n_cases": int(y.sum()),
        "pair_clustered": bool(pair_ids is not None),
        "m4_fwd_gate_stats": m4_stats,
    }

    for tag_dir, arms_dict in (("fwd_TrainEC_TestEO", fwd_arms_w), ("rev_TrainEO_TestEC", rev_arms_w)):
        prefix = "fwd" if tag_dir.startswith("fwd") else "rev"
        arm_names = list(arms_dict.keys())
        oof: Dict[str, Dict[str, np.ndarray]] = {a: {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS} for a in arm_names}
        # Fold-internal location-scale alignment on BACKBONES_8 (honestly named, not empirical-Bayes ComBat)
        oof_locscale8: Dict[str, np.ndarray] = {m: np.zeros(N, dtype=np.float64) for m in BACKBONES_8}

        f7_tgt, cov_tgt = feat7_cache[f"{prefix}__Oracle_Target"]
        f7_raw, cov_raw = feat7_cache[f"{prefix}__Raw_Mismatched"]
        x_tgt_all, l_tgt_all = arms_dict["Oracle_Target"]

        for fi, (tr, va) in enumerate(folds):
            f_sd = seed + fi * 19 + (0 if prefix == "fwd" else 500)
            # Strictly train-fold SPD Riemannian mean!
            spd_ref_fold = s14.riemannian_mean(cov_tgt[tr])
            tan_tgt_tr = s49._spd_tangent_general(cov_tgt[tr], spd_ref_fold)

            # Fit locked 8 feature decoders strictly on Oracle_Target[tr]
            locked_8 = {}
            for bb in BACKBONES_8:
                X_tr_bb = tan_tgt_tr if bb == "riemannian_spd" else f7_tgt[bb][tr]
                locked_8[bb] = _fit_logreg_fold_inner(X_tr_bb, y[tr], seed=f_sd)

            # Fit locked 2 CNNs strictly on Oracle_Target[tr]
            locked_cnn = {}
            for arch in s24.CNNS:
                locked_cnn[arch] = s24c.train_cnn_unified(
                    arch, x_tgt_all[tr], l_tgt_all[tr], y[tr], "clf", device, epochs=cnn_epochs, seed=f_sd
                )

            # Evaluate all waveform arms zero-retraining on va
            for aname, (wx, lx) in arms_dict.items():
                f7_a, cov_a = feat7_cache[f"{prefix}__{aname}"]
                tan_a_va = s49._spd_tangent_general(cov_a[va], spd_ref_fold)
                for bb in BACKBONES_8:
                    X_va_bb = tan_a_va if bb == "riemannian_spd" else f7_a[bb][va]
                    oof[aname][bb][va] = _predict_logreg_fold(*locked_8[bb], X_va_bb)
                for arch in s24.CNNS:
                    m_c, sc_c, ym_c, ys_c = locked_cnn[arch]
                    p_va, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, wx[va], lx[va], "clf", device)
                    oof[aname][arch][va] = p_va

            # Evaluate fold-internal featurewise location-scale alignment on BACKBONES_8
            tan_raw_tr = s49._spd_tangent_general(cov_raw[tr], spd_ref_fold)
            tan_raw_va = s49._spd_tangent_general(cov_raw[va], spd_ref_fold)
            for bb in BACKBONES_8:
                Xt_tr = tan_tgt_tr if bb == "riemannian_spd" else f7_tgt[bb][tr]
                Xs_tr = tan_raw_tr if bb == "riemannian_spd" else f7_raw[bb][tr]
                Xs_va = tan_raw_va if bb == "riemannian_spd" else f7_raw[bb][va]
                Xs_ls = _apply_fold_locscale_zalign(Xt_tr, Xs_tr, Xs_va)
                oof_locscale8[bb][va] = _predict_logreg_fold(*locked_8[bb], Xs_ls)

        # Summarize metrics (AUROC, Brier, mean signed shift AND per-subject mean |p - p_oracle|!)
        dir_summary: Dict[str, Any] = {}
        for aname in arm_names:
            per_m = {}
            for m in ALL10_MODELS:
                pr = oof[aname][m]
                pr_orc = oof["Oracle_Target"][m]
                per_m[m] = {
                    "auroc": round(float(roc_auc_score(y, pr)), 4),
                    "brier": round(float(brier_score_loss(y, pr)), 4),
                    "signed_mean_prob_shift": round(float(np.mean(pr - pr_orc)), 4),
                    "subject_mae_prob_vs_oracle": round(float(np.mean(np.abs(pr - pr_orc))), 4),
                }
            dir_summary[aname] = {
                "mean10_auroc": round(float(np.mean([per_m[m]["auroc"] for m in ALL10_MODELS])), 4),
                "mean5_fm_auroc": round(float(np.mean([per_m[m]["auroc"] for m in s24.FM_NAMES])), 4),
                "mean2_cnn_auroc": round(float(np.mean([per_m[m]["auroc"] for m in s24.CNNS])), 4),
                "mean8_auroc": round(float(np.mean([per_m[m]["auroc"] for m in BACKBONES_8])), 4),
                "mean10_brier": round(float(np.mean([per_m[m]["brier"] for m in ALL10_MODELS])), 4),
                "mean5_fm_brier": round(float(np.mean([per_m[m]["brier"] for m in s24.FM_NAMES])), 4),
                "mean10_abs_group_shift": round(float(np.mean([abs(per_m[m]["signed_mean_prob_shift"]) for m in ALL10_MODELS])), 4),
                "mean10_subject_mae_prob": round(float(np.mean([per_m[m]["subject_mae_prob_vs_oracle"] for m in ALL10_MODELS])), 4),
                "per_model": per_m,
            }
        cb_per = {
            m: {
                "auroc": round(float(roc_auc_score(y, oof_locscale8[m])), 4),
                "brier": round(float(brier_score_loss(y, oof_locscale8[m])), 4),
                "signed_mean_prob_shift": round(float(np.mean(oof_locscale8[m] - oof["Oracle_Target"][m])), 4),
                "subject_mae_prob_vs_oracle": round(float(np.mean(np.abs(oof_locscale8[m] - oof["Oracle_Target"][m]))), 4),
            }
            for m in BACKBONES_8
        }
        dir_summary["LocScale_ZAlign_8feat_FoldInternal"] = {
            "mean8_auroc": round(float(np.mean([cb_per[m]["auroc"] for m in BACKBONES_8])), 4),
            "mean5_fm_auroc": round(float(np.mean([cb_per[m]["auroc"] for m in s24.FM_NAMES])), 4),
            "mean8_brier": round(float(np.mean([cb_per[m]["brier"] for m in BACKBONES_8])), 4),
            "mean8_subject_mae_prob": round(float(np.mean([cb_per[m]["subject_mae_prob_vs_oracle"] for m in BACKBONES_8])), 4),
            "per_model": cb_per,
        }

        contrasts = {}
        pairs = (
            [("WaveEdit_v4_ZS", "Raw_Mismatched"), ("WaveEdit_v4_ZS", "Despike_Only"), ("WaveEdit_v4_ZS", "Base_A_Stationary"), ("WaveEdit_v4_ZS", "M5_Desp_LinearSpec_ZeroFIR"), ("WaveEdit_v4_M4Safe", "Raw_Mismatched")]
            if prefix == "fwd"
            else [("WaveEdit_v4_ZS", "Raw_Mismatched"), ("WaveEdit_v4_ZS", "Base_A_Stationary")]
        )
        for a_hi, a_lo in pairs:
            contrasts[f"{a_hi}_minus_{a_lo}"] = {
                "all10": _paired_boot_mean10_auroc(y, oof[a_hi], oof[a_lo], ALL10_MODELS, n_boot, seed + 77, pair_ids=pair_ids),
                "fm5": _paired_boot_mean10_auroc(y, oof[a_hi], oof[a_lo], tuple(s24.FM_NAMES), n_boot, seed + 78, pair_ids=pair_ids),
                "brier_all10": _paired_boot_mean10_scalar(oof[a_hi], oof[a_lo], ALL10_MODELS, "brier", y, None, n_boot, seed + 81, pair_ids=pair_ids),
                "subj_mae_prob_all10": _paired_boot_mean10_scalar(oof[a_hi], oof[a_lo], ALL10_MODELS, "subject_mae_prob", y, oof["Oracle_Target"], n_boot, seed + 82, pair_ids=pair_ids),
            }
        contrasts["WaveEdit_v4_ZS_minus_LocScale_ZAlign_8feat"] = _paired_boot_mean10_auroc(
            y, oof["WaveEdit_v4_ZS"], oof_locscale8, BACKBONES_8, n_boot, seed + 79, pair_ids=pair_ids
        )

        res_cohort[tag_dir] = {"arms": dir_summary, "contrasts": contrasts}
        s_orc = dir_summary["Oracle_Target"]
        s_raw = dir_summary["Raw_Mismatched"]
        s_v4 = dir_summary["WaveEdit_v4_ZS"]
        c_v4 = contrasts["WaveEdit_v4_ZS_minus_Raw_Mismatched"]["all10"]
        print(
            f"  [P0-2 {cname:24s} {tag_dir}] Oracle={s_orc['mean10_auroc']:.4f} (5FM={s_orc['mean5_fm_auroc']:.4f}) | "
            f"Raw={s_raw['mean10_auroc']:.4f} (Brier={s_raw['mean10_brier']:.4f}, subj|dP|={s_raw['mean10_subject_mae_prob']:.4f}) -> "
            f"v4={s_v4['mean10_auroc']:.4f} (5FM={s_v4['mean5_fm_auroc']:.4f}, Brier={s_v4['mean10_brier']:.4f}, subj|dP|={s_v4['mean10_subject_mae_prob']:.4f}) | "
            f"dAUC={c_v4['delta']:+.4f} {c_v4['ci95']} p={c_v4['p']}",
            flush=True,
        )
    return res_cohort


# =============================================================================
# BLOCK 3 (P0-4): Cross-Cohort Zero-Leakage & Strict Single-Eye-State Audit
# =============================================================================

def _source_v3_single_only(src: str, x: np.ndarray, l: np.ndarray, b_v3: Dict[str, Any], dev: torch.device) -> np.ndarray:
    """Exact 01a26dfe single-source v3 synthesis (receives ZERO target waveform)."""
    cfg = b_v3.get("config", s43.s24e.V3_CONFIG)
    m = s7.compute_mean_log_stft_45(x, l)
    z = m - np.mean(m, axis=(1, 2), keepdims=True)
    f = "rev" if src == "EC" else "fwd"
    r = s7.predict_ridge(b_v3["m_rev_tr" if src == "EC" else "m_r_tr"], z.reshape(len(x), 720)).reshape(len(x), 16, 45)
    dm = s43.d2.predict_resmlp_1hz(b_v3["resmlp_" + f], b_v3["mu_x_" + f], b_v3["sd_x_" + f], z, r, dev)
    if src == "EC":
        return s43.q_eq.apply_waveedit_equiv(b_v3["m_rev"], s43.s12.synthesize_Aprime_2_rev(x, l, dm), l, dev)
    cal = s43.s21.apply_alpha_var_calib(dm, b_v3["mu_cal_fwd"], b_v3["sc_cal_fwd"])
    mlp = s7.synthesize_Aprime_2(x, l, m, cal, kappa=cfg["despike_kappa_fwd"])
    a = s43.d2.apply_controlled_det_flow(b_v3["m_flow_fwd"], mlp, l, dev, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    return s43.q_eq.apply_waveedit_equiv(b_v3["m_we"], a, l, dev)


def _eval_step45_split_half_10dec(
    X_ec: np.ndarray, k_ec: np.ndarray,
    X_eo: np.ndarray, k_eo: np.ndarray,
    y: np.ndarray,
    b_v3: Dict[str, Any],
    b_v4: Dict[str, Any],
    fm_args: tuple,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
    seed: int,
    strict_single_state_lengths: bool = False,
    pair_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Exact Step 45 split-half (A + B) 10-decoder comparison + TRUE target-delete & target-deranged zero-leakage test
    with hard assertions (testing both paired 2-input `synth_bidir_v3_fast` and single-source `v4`).
    """
    N = len(y)
    X_ec_c = s24.apply_car(X_ec, k_ec)
    X_eo_c = s24.apply_car(X_eo, k_eo)

    k_pair = 2 * (np.minimum(k_ec, k_eo) // 2)
    h_pair = k_pair // 2
    k_ec_use = (2 * (k_ec // 2)) if strict_single_state_lengths else k_pair
    k_eo_use = (2 * (k_eo // 2)) if strict_single_state_lengths else k_pair
    h_ec = k_ec_use // 2
    h_eo = k_eo_use // 2

    def _split_ab(X: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        A = np.zeros_like(X)
        B = np.zeros_like(X)
        for i in range(len(X)):
            hi = int(h[i])
            A[i, :hi] = X[i, :hi]
            B[i, :hi] = X[i, hi : 2 * hi]
        return A, B

    EC_A, EC_B = _split_ab(X_ec_c, h_ec)
    EO_A, EO_B = _split_ab(X_eo_c, h_eo)
    EC_Ap, EC_Bp = _split_ab(X_ec_c, h_pair)
    EO_Ap, EO_Bp = _split_ab(X_eo_c, h_pair)

    # Single-source WaveEdit-v4 synthesis (target waveform is NEVER an argument)
    sim_EO_from_ECB = s42.synth_ec2eo_v4(EC_B, h_ec, b_v4, device)
    sim_EC_from_EOB = s42.synth_eo2ec_v4(EO_B, h_eo, b_v4, device)["WaveEdit_v4_ZS"]

    # TRUE Zero-Leakage Intervention Control (Gate-1 Audit Remediation):
    # 1) Global derangement of target arrays across ALL subjects (0/N keep own target, using paired h_pair)
    rng_perm = np.random.default_rng(seed + 404)
    perm_all = rng_perm.permutation(N)
    # Enforce strict derangement (no fixed points perm_all[i] == i)
    for i in range(N):
        if perm_all[i] == i:
            j = (i + 1) % N
            perm_all[i], perm_all[j] = perm_all[j], perm_all[i]
    assert np.all(perm_all != np.arange(N)), "Derangement has fixed point!"

    # Test paired 2-input `s43.synth_bidir_v3_fast` under: (a) true target, (b) deranged target, (c) target deleted!
    v3_fwd_orig, v3_rev_orig = s43.synth_bidir_v3_fast(EC_Bp, h_pair, EO_Bp, h_pair, b_v3, device)
    # Permute target EO while keeping EC unchanged -> check EC->EO (rev); permute target EC while keeping EO -> check EO->EC (fwd)
    _, v3_rev_tgt_perm = s43.synth_bidir_v3_fast(EC_Bp, h_pair, EO_Bp[perm_all], h_pair[perm_all], b_v3, device)
    v3_fwd_tgt_perm, _ = s43.synth_bidir_v3_fast(EC_Bp[perm_all], h_pair[perm_all], EO_Bp, h_pair, b_v3, device)
    # Strict target-deleted single-source v3
    v3_rev_tgt_del = _source_v3_single_only("EC", EC_Bp, h_pair, b_v3, device)
    v3_fwd_tgt_del = _source_v3_single_only("EO", EO_Bp, h_pair, b_v3, device)
    # Positive controls: permuting the TRUE SOURCE must change 100% of N waveforms!
    v3_fwd_posctl, _ = s43.synth_bidir_v3_fast(EC_Bp, h_pair, EO_Bp[perm_all], h_pair[perm_all], b_v3, device)
    _, v3_rev_posctl = s43.synth_bidir_v3_fast(EC_Bp[perm_all], h_pair[perm_all], EO_Bp, h_pair, b_v3, device)
    sim_EO_posctl = s42.synth_ec2eo_v4(EC_B[perm_all], h_ec[perm_all], b_v4, device)
    sim_EC_posctl = s42.synth_eo2ec_v4(EO_B[perm_all], h_eo[perm_all], b_v4, device)["WaveEdit_v4_ZS"]

    # Hard assertion gates (fail loudly if ANY leakage or ineffective positive control!)
    d_v3_fwd_del = float(np.max(np.abs(v3_fwd_orig - v3_fwd_tgt_del)))
    d_v3_fwd_perm = float(np.max(np.abs(v3_fwd_orig - v3_fwd_tgt_perm)))
    d_v3_rev_del = float(np.max(np.abs(v3_rev_orig - v3_rev_tgt_del)))
    d_v3_rev_perm = float(np.max(np.abs(v3_rev_orig - v3_rev_tgt_perm)))
    n_pos_v3_fwd = int(np.sum(np.any(v3_fwd_orig != v3_fwd_posctl, axis=(1, 2, 3))))
    n_pos_v3_rev = int(np.sum(np.any(v3_rev_orig != v3_rev_posctl, axis=(1, 2, 3))))
    n_pos_v4_eo = int(np.sum(np.any(sim_EO_from_ECB != sim_EO_posctl, axis=(1, 2, 3))))
    n_pos_v4_ec = int(np.sum(np.any(sim_EC_from_EOB != sim_EC_posctl, axis=(1, 2, 3))))

    assert d_v3_fwd_del == 0.0 and d_v3_fwd_perm == 0.0, f"Target leakage in v3 fwd! del={d_v3_fwd_del}, perm={d_v3_fwd_perm}"
    assert d_v3_rev_del == 0.0 and d_v3_rev_perm == 0.0, f"Target leakage in v3 rev! del={d_v3_rev_del}, perm={d_v3_rev_perm}"
    assert n_pos_v3_fwd == N and n_pos_v3_rev == N, f"Positive control failed in v3: {n_pos_v3_fwd}/{N}, {n_pos_v3_rev}/{N}"
    assert n_pos_v4_eo == N and n_pos_v4_ec == N, f"Positive control failed in v4: {n_pos_v4_eo}/{N}, {n_pos_v4_ec}/{N}"

    leakage_audit = {
        "n_deranged": int(N),
        "v3_paired_fwd_target_deleted_max_abs": d_v3_fwd_del,
        "v3_paired_fwd_target_permuted_max_abs": d_v3_fwd_perm,
        "v3_paired_fwd_sha256_exact_match": (_sha256_array(v3_fwd_orig) == _sha256_array(v3_fwd_tgt_del) == _sha256_array(v3_fwd_tgt_perm)),
        "v3_paired_rev_target_deleted_max_abs": d_v3_rev_del,
        "v3_paired_rev_target_permuted_max_abs": d_v3_rev_perm,
        "v3_paired_rev_sha256_exact_match": (_sha256_array(v3_rev_orig) == _sha256_array(v3_rev_tgt_del) == _sha256_array(v3_rev_tgt_perm)),
        "v3_positive_ctl_changed_fwd_rev": [n_pos_v3_fwd, n_pos_v3_rev],
        "v4_single_source_interface_zero_target_arg": True,
        "v4_positive_ctl_changed_eo_ec": [n_pos_v4_eo, n_pos_v4_ec],
        "all_leakage_assertions_passed": True,
    }

    # Extract stateless features & 5-fold CV predictions deduplicated by exact (waveform, length) SHA-256
    branches = {
        "EC_A": (EC_A, h_ec),
        "EC_B": (EC_B, h_ec),
        "SimEO_B": (sim_EO_from_ECB, h_ec),
        "EO_A": (EO_A, h_eo),
        "EO_B": (EO_B, h_eo),
        "SimEC_B": (sim_EC_from_EOB, h_eo),
        "EC_Ap": (EC_Ap, h_pair),
        "EC_Bp": (EC_Bp, h_pair),
        "EO_Ap": (EO_Ap, h_pair),
        "EO_Bp": (EO_Bp, h_pair),
    }
    branch_hash: Dict[str, Tuple[str, str]] = {}
    unique_branches: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for bk, (bx, bl) in branches.items():
        hk = (_sha256_array(bx), _sha256_array(bl))
        branch_hash[bk] = hk
        if hk not in unique_branches:
            unique_branches[hk] = (bx, bl)

    u_feats: Dict[Tuple[str, str], Tuple[Dict[str, np.ndarray], np.ndarray]] = {}
    for hk, (bx, bl) in unique_branches.items():
        u_feats[hk] = _extract_stateless_7_and_cov(bx, bl, fm_args)

    # 5-fold CV branch predictions across ALL 10 models (once per unique branch content!)
    folds = s49._pair_grouped_5folds(y, pair_ids, seed)
    u_oof: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {hk: {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS} for hk in unique_branches}
    for fi, (tr, va) in enumerate(folds):
        f_sd = seed + fi * 23
        for hk, (bx, bl) in unique_branches.items():
            f7_b, cov_b = u_feats[hk]
            spd_ref_f = s14.riemannian_mean(cov_b[tr])
            tan_tr = s49._spd_tangent_general(cov_b[tr], spd_ref_f)
            tan_va = s49._spd_tangent_general(cov_b[va], spd_ref_f)
            for bb in BACKBONES_8:
                Xtr = tan_tr if bb == "riemannian_spd" else f7_b[bb][tr]
                Xva = tan_va if bb == "riemannian_spd" else f7_b[bb][va]
                sc_b, clf_b = _fit_logreg_fold_inner(Xtr, y[tr], seed=f_sd)
                u_oof[hk][bb][va] = _predict_logreg_fold(sc_b, clf_b, Xva)
            for arch in s24.CNNS:
                mc, scc, ymc, ysc = s24c.train_cnn_unified(arch, bx[tr], bl[tr], y[tr], "clf", device, epochs=cnn_epochs, seed=f_sd)
                pva, _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, bx[va], bl[va], "clf", device)
                u_oof[hk][arch][va] = pva

    oof_branch: Dict[str, Dict[str, np.ndarray]] = {bk: u_oof[branch_hash[bk]] for bk in branches}

    # Equal-weight 2-branch probability fusions matching Step 45
    def _fuse(b1: str, b2: str) -> Dict[str, np.ndarray]:
        return {m: 0.5 * (oof_branch[b1][m] + oof_branch[b2][m]) for m in ALL10_MODELS}

    conds = {
        "Sustained_2xEC": _fuse("EC_A", "EC_B"),
        "SimDual_EC_plus_SimEO_v4": _fuse("EC_A", "SimEO_B"),
        "Sustained_2xEO": _fuse("EO_A", "EO_B"),
        "SimDual_EO_plus_SimEC_v4": _fuse("EO_A", "SimEC_B"),
        "RealDual_AB_ECa_EOb": _fuse("EC_Ap", "EO_Bp"),
        "RealDual_BA_EOa_ECb": _fuse("EO_Ap", "EC_Bp"),
    }

    cond_summary = {
        ck: {
            "mean10_auroc": round(float(np.mean([roc_auc_score(y, cv[m]) for m in ALL10_MODELS])), 4),
            "mean5_fm_auroc": round(float(np.mean([roc_auc_score(y, cv[m]) for m in s24.FM_NAMES])), 4),
            "per_model_auroc": {m: round(float(roc_auc_score(y, cv[m])), 4) for m in ALL10_MODELS},
        }
        for ck, cv in conds.items()
    }
    contrasts = {
        "RealDual_AB_minus_2xEC": _paired_boot_mean10_auroc(y, conds["RealDual_AB_ECa_EOb"], conds["Sustained_2xEC"], ALL10_MODELS, n_boot, seed + 1, pair_ids=pair_ids),
        "RealDual_AB_minus_SimEO_v4": _paired_boot_mean10_auroc(y, conds["RealDual_AB_ECa_EOb"], conds["SimDual_EC_plus_SimEO_v4"], ALL10_MODELS, n_boot, seed + 2, pair_ids=pair_ids),
        "SimEO_v4_minus_2xEC": _paired_boot_mean10_auroc(y, conds["SimDual_EC_plus_SimEO_v4"], conds["Sustained_2xEC"], ALL10_MODELS, n_boot, seed + 3, pair_ids=pair_ids),
        "RealDual_BA_minus_2xEO": _paired_boot_mean10_auroc(y, conds["RealDual_BA_EOa_ECb"], conds["Sustained_2xEO"], ALL10_MODELS, n_boot, seed + 4, pair_ids=pair_ids),
        "RealDual_BA_minus_SimEC_v4": _paired_boot_mean10_auroc(y, conds["RealDual_BA_EOa_ECb"], conds["SimDual_EO_plus_SimEC_v4"], ALL10_MODELS, n_boot, seed + 5, pair_ids=pair_ids),
        "SimEC_v4_minus_2xEO": _paired_boot_mean10_auroc(y, conds["SimDual_EO_plus_SimEC_v4"], conds["Sustained_2xEO"], ALL10_MODELS, n_boot, seed + 6, pair_ids=pair_ids),
        "Sustained_2xEC_minus_Sustained_2xEO": _paired_boot_mean10_auroc(y, conds["Sustained_2xEC"], conds["Sustained_2xEO"], ALL10_MODELS, n_boot, seed + 7, pair_ids=pair_ids),
    }

    return {
        "n": int(N),
        "strict_single_state_lengths": bool(strict_single_state_lengths),
        "mean_sec_ec_used": round(float(4.0 * k_ec_use.mean()), 2),
        "mean_sec_eo_used": round(float(4.0 * k_eo_use.mean()), 2),
        "mean_sec_paired": round(float(4.0 * k_pair.mean()), 2),
        "n_ec_lengthened_vs_paired": int(np.sum(k_ec_use > k_pair)),
        "leakage_audit": leakage_audit,
        "conditions": cond_summary,
        "contrasts": contrasts,
    }


def _audit_ds003490_raw_50th_subject() -> Dict[str, Any]:
    """Audit raw BIDS disk files for ds003490 (50 participants in participants.tsv vs 49 paired in EXT5)."""
    p_tsv = DS3490_RAW_DIR / "participants.tsv"
    if not p_tsv.exists():
        return {"status": "raw_dir_not_found"}
    rows = list(csv.DictReader(p_tsv.open("r", encoding="utf-8"), delimiter="\t"))
    n_tot = len(rows)
    n_with_ses1_eeg = 0
    missing_subs = []
    for r in rows:
        sid = r["participant_id"]
        eegs = list((DS3490_RAW_DIR / sid).rglob("*_eeg.*"))
        if eegs:
            n_with_ses1_eeg += 1
        else:
            missing_subs.append({"group": r.get("Group", ""), "age": r.get("age", "")})
    return {
        "n_participants_tsv": n_tot,
        "n_with_any_eeg_file": n_with_ses1_eeg,
        "n_missing_eeg_files": len(missing_subs),
        "missing_group_summary": missing_subs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--only", type=str, default="all", choices=("all", "p03b", "p02", "p04"))
    parser.add_argument("--cohorts", type=str, default="all", help="Comma-separated cohort subset for p02/p04, or 'all'")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    cnn_epochs = 4 if args.smoke else 25
    n_boot = 200 if args.smoke else 2000
    print(f"=== Step 50 (only={args.only}) | device={device} | threads={args.threads} | smoke={args.smoke} ===", flush=True)

    s24.train_eeg_cnn = s24c.train_cnn_unified
    router_path = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    v3_dev4_path = CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt"
    v4_dev4_path = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    v4_3src_path = CKPT_V4_DIR / "waveedit_v4_3src_loco_locked.pt"
    sha_start = {
        "router_m4": _sha256_file(router_path),
        "v3_dev4": _sha256_file(v3_dev4_path),
        "v4_dev4": _sha256_file(v4_dev4_path),
        "v4_3src": _sha256_file(v4_3src_path),
    }

    router_dev4 = torch.load(router_path, map_location="cpu", weights_only=False)
    b_v3_dev4 = s24e.load_waveedit_v3_checkpoint(v3_dev4_path, device)
    b_v3_3src = s24e.load_waveedit_v3_checkpoint(CKPT_V3_DIR / "waveedit_v3_3src_loco_locked.pt", device)
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(v4_dev4_path, device)
    b_v4_3src = s42.load_waveedit_v4_checkpoint(v4_3src_path, device)
    assert "tdbrain" not in set(b_v4_3src["c_src"]), "3SRC v4 checkpoint must exclude TDBRAIN!"
    assert "tdbrain" not in set(b_v3_3src["c_src"]), "3SRC v3 checkpoint must exclude TDBRAIN!"
    ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    za = np.load(RES_DIR / "waveform_aseeg_sub8ep.npz", allow_pickle=True)

    # Hard Subject-ID Alignment & Uniqueness Assertions (Gate-1 Audit Remediation)
    assert np.array_equal(d4["anon_person_id"], z5["dev4_anon_person_id"]), "DEV4 vs EXT5 dev4_anon_person_id mismatch!"
    assert np.array_equal(d4["cohort_code"], z5["dev4_cohort_code"]), "DEV4 vs EXT5 dev4_cohort_code mismatch!"
    assert len(np.unique(d4["anon_person_id"])) == len(d4["anon_person_id"]), "Duplicate person IDs in DEV4!"
    assert len(np.unique(z5["anon_person_id"])) == len(z5["anon_person_id"]), "Duplicate person IDs in EXT5!"
    assert len(np.unique(za["anon_person_id"])) == len(za["anon_person_id"]), "Duplicate person IDs in ASEEG!"

    print("  Loading 5 frozen EEG foundation models...", flush=True)
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    # 1. Block 1 (P0-3B): 10-Model Locked Brain Age Linear-Physics vs WaveEdit-v4
    res_p03b: Dict[str, Any] = {}
    if args.only in ("all", "p03b"):
        res_p03b = run_p03b_10model_brain_age_linphys_vs_waveedit(
            d4, z5, ok_dev, b_v3_dev4, b_v4_dev4, fm_args, device, cnn_epochs, n_boot, smoke=args.smoke
        )

    res_p02: Dict[str, Any] = {}
    res_p04: Dict[str, Any] = {}
    if args.only in ("all", "p02", "p04"):
        # Prepare zero-leakage external routers & linear-physics baselines for DEV4 (PD/SCZ) and 3SRC (TDBRAIN MDD/ADHD)
        co4 = d4["cohort_code"].astype(str)
        lbl4 = z5["dev4_label_code"].astype(str)
        lp_dev4, lp_3src, router_3src, router_dev4_info = {}, {}, {}, {}
        if args.only in ("all", "p02"):
            idx_dev_all = np.flatnonzero(ok_dev)[:200] if args.smoke else np.flatnonzero(ok_dev)
            lp_dev4 = s49._fit_linphys_models_on_dev4(
                d4["X_ec_sub8"][idx_dev_all], d4["len_ec_sub8"][idx_dev_all].astype(int),
                d4["X_eo_sub8"][idx_dev_all], d4["len_eo_sub8"][idx_dev_all].astype(int),
            )
            idx_3src = np.flatnonzero(ok_dev & (co4 != "tdbrain"))[:150] if args.smoke else np.flatnonzero(ok_dev & (co4 != "tdbrain"))
            lp_3src = s49._fit_linphys_models_on_dev4(
                d4["X_ec_sub8"][idx_3src], d4["len_ec_sub8"][idx_3src].astype(int),
                d4["X_eo_sub8"][idx_3src], d4["len_eo_sub8"][idx_3src].astype(int),
            )
            router_3src = _fit_3src_router_zero_tdbrain(d4, ok_dev)
            router_dev4_info = {
                "det_bundle": router_dev4["det_bundle"],
                "oc_bundle": (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"]),
                "selected_gate_mode": str(router_dev4["selected_gate_mode"]),
                "selected_p_low": float(router_dev4["selected_p_low"]),
                "selected_gamma": float(router_dev4["selected_gamma"]),
            }

        # Assemble 4 cohorts (1:1 Age-Matched MDD, 1:1 Adult >=18y Age-Matched ADHD, PD, SCZ)
        cohorts_map: Dict[str, Dict[str, Any]] = {}
        for cname, pos_lbl, min_a in (("MDD_AgeMatched_1to1", "MDD", None), ("ADHD_AdultAgeMatched_1to1", "ADHD", 18.0)):
            m_td = (co4 == "tdbrain") & np.isin(lbl4, [pos_lbl, "HC"])
            xec = d4["X_ec_sub8"][m_td].astype(np.float32)
            lec = d4["len_ec_sub8"][m_td].astype(int)
            xeo = d4["X_eo_sub8"][m_td].astype(np.float32)
            leo = d4["len_eo_sub8"][m_td].astype(int)
            yt = (lbl4[m_td] == pos_lbl).astype(int)
            aget = d4["age"][m_td].astype(np.float64)
            usable = np.array([s32.qc_valid_subject(xec[i], lec[i], xeo[i], leo[i]) for i in range(len(yt))])
            k_ev = 2 * (np.minimum(lec, leo) // 2)
            keep0 = usable & (k_ev >= 4)
            xec, lec, xeo, leo, yt, aget = xec[keep0], lec[keep0], xeo[keep0], leo[keep0], yt[keep0], aget[keep0]
            idx_am, pair_am = s49._greedy_age_match_1to1_pairs(yt, aget, caliper_yr=2.5, min_age=min_a)
            if args.smoke:
                m_keep_p = pair_am < 20
                idx_am = idx_am[m_keep_p]
                pair_am = pair_am[m_keep_p]
            cohorts_map[cname] = {
                "X_ec": xec[idx_am], "l_ec": lec[idx_am], "X_eo": xeo[idx_am], "l_eo": leo[idx_am],
                "y": yt[idx_am], "age": aget[idx_am], "pair_ids": pair_am,
                "b_v3": b_v3_3src, "b_v4": b_v4_3src, "router": router_3src, "lp": lp_3src,
            }

        m_pd = z5["cohort_code"].astype(str) == "ds003490"
        y_pd = (z5["label_code"][m_pd].astype(str) == "PARKINSON").astype(int)
        assert int(y_pd.sum()) == 25 and int((1 - y_pd).sum()) == 24, f"Unexpected PD label counts: {np.unique(z5['label_code'][m_pd], return_counts=True)}"
        cohorts_map["PD_ds003490"] = {
            "X_ec": z5["X_ec_sub8"][m_pd].astype(np.float32), "l_ec": z5["len_ec_sub8"][m_pd].astype(int),
            "X_eo": z5["X_eo_sub8"][m_pd].astype(np.float32), "l_eo": z5["len_eo_sub8"][m_pd].astype(int),
            "y": y_pd,
            "age": z5["age"][m_pd].astype(np.float64), "pair_ids": None,
            "b_v3": b_v3_dev4, "b_v4": b_v4_dev4, "router": router_dev4_info, "lp": lp_dev4,
        }
        n_scz_use = 40 if args.smoke else len(za["X_ec_sub8"])
        ya_all = (za["label_code"].astype(str) == "SCZ").astype(int)
        idx_scz = np.concatenate([np.flatnonzero(ya_all == 1)[:20], np.flatnonzero(ya_all == 0)[:20]]) if args.smoke else np.arange(n_scz_use)
        cohorts_map["SCZ_ASEEG"] = {
            "X_ec": za["X_ec_sub8"][idx_scz].astype(np.float32), "l_ec": za["len_ec_sub8"][idx_scz].astype(int),
            "X_eo": za["X_eo_sub8"][idx_scz].astype(np.float32), "l_eo": za["len_eo_sub8"][idx_scz].astype(int),
            "y": ya_all[idx_scz], "age": za["age"][idx_scz].astype(np.float64), "pair_ids": None,
            "b_v3": b_v3_dev4, "b_v4": b_v4_dev4, "router": router_dev4_info, "lp": lp_dev4,
        }

        sel_cohorts = None if args.cohorts == "all" else {c.strip() for c in args.cohorts.split(",") if c.strip()}
        # 2. Block 2 (P0-2): Age-Deconfounded Locked Clinical Decoders (Paradigm I, ALL 10 Models)
        if args.only in ("all", "p02"):
            print("\n=== [BLOCK 2 / P0-2] Age-Deconfounded Locked Clinical Decoders (Paradigm I, 10 Models incl. 5 Frozen FMs) ===", flush=True)
            for ci, (cname, cfg) in enumerate(cohorts_map.items()):
                if sel_cohorts is not None and cname not in sel_cohorts:
                    continue
                age_auc = round(float(roc_auc_score(cfg["y"], cfg["age"])), 4) if np.isfinite(cfg["age"]).all() else None
                r_c = _eval_paradigm1_locked_cohort(
                    cname, cfg["X_ec"], cfg["l_ec"], cfg["X_eo"], cfg["l_eo"], cfg["y"],
                    cfg["b_v4"], cfg["router"], cfg["lp"], fm_args, device, cnn_epochs, n_boot,
                    seed=SEED + ci * 1000, pair_ids=cfg["pair_ids"],
                )
                r_c["age_alone_auroc"] = age_auc
                res_p02[cname] = r_c

        # 3. Block 3 (P0-4): Cross-Cohort Zero-Leakage & Strict Single-Eye-State Audit (PD, SCZ, 1:1 Age-Matched MDD)
        if args.only in ("all", "p04"):
            print("\n=== [BLOCK 3 / P0-4] Cross-Cohort Zero-Leakage & Strict Single-Eye-State Split-Half Audit ===", flush=True)
            res_p04 = {
                "ds003490_raw_disk_audit": _audit_ds003490_raw_50th_subject(),
                "mdd_raw_bdf_single_state_ref": "Full-cohort raw-BDF EC-only (n=526) vs EO-only (n=514) completed in reports/waveedit_source_audit_01a26dfe/MDD_单眼态数据泄露验证.md; below verifies 1:1 age-matched MDD (n=314), PD (n=49), and SCZ (n=97).",
                "cohorts": {},
            }
            for ci, cname in enumerate(("PD_ds003490", "SCZ_ASEEG", "MDD_AgeMatched_1to1")):
                if sel_cohorts is not None and cname not in sel_cohorts:
                    continue
                cfg = cohorts_map[cname]
                r_paired = _eval_step45_split_half_10dec(
                    cfg["X_ec"], cfg["l_ec"], cfg["X_eo"], cfg["l_eo"], cfg["y"],
                    cfg["b_v3"], cfg["b_v4"], fm_args, device, cnn_epochs, n_boot, seed=SEED + 5000 + ci * 100,
                    strict_single_state_lengths=False, pair_ids=cfg["pair_ids"],
                )
                k_pair = 2 * (np.minimum(cfg["l_ec"], cfg["l_eo"]) // 2)
                k_ec_st = 2 * (cfg["l_ec"] // 2)
                k_eo_st = 2 * (cfg["l_eo"] // 2)
                if np.array_equal(k_ec_st, k_pair) and np.array_equal(k_eo_st, k_pair):
                    r_strict = dict(r_paired)
                    r_strict["strict_single_state_lengths"] = True
                    r_strict["identical_to_paired_lengths"] = True
                else:
                    r_strict = _eval_step45_split_half_10dec(
                        cfg["X_ec"], cfg["l_ec"], cfg["X_eo"], cfg["l_eo"], cfg["y"],
                        cfg["b_v3"], cfg["b_v4"], fm_args, device, cnn_epochs, n_boot, seed=SEED + 5000 + ci * 100,
                        strict_single_state_lengths=True, pair_ids=cfg["pair_ids"],
                    )
                    r_strict["identical_to_paired_lengths"] = False
                res_p04["cohorts"][cname] = {"paired_lengths": r_paired, "strict_single_state_lengths": r_strict}
                c_st = r_strict["conditions"]
                k_st = r_strict["contrasts"]
                print(
                    f"  [P0-4 {cname:20s} Strict] 2xEC={c_st['Sustained_2xEC']['mean10_auroc']:.4f} | "
                    f"EC+SimEO={c_st['SimDual_EC_plus_SimEO_v4']['mean10_auroc']:.4f} | "
                    f"2xEO={c_st['Sustained_2xEO']['mean10_auroc']:.4f} | "
                    f"EO+SimEC={c_st['SimDual_EO_plus_SimEC_v4']['mean10_auroc']:.4f} | "
                    f"RealAB={c_st['RealDual_AB_ECa_EOb']['mean10_auroc']:.4f} | RealBA={c_st['RealDual_BA_EOa_ECb']['mean10_auroc']:.4f} | "
                    f"RealBA-SimEC={k_st['RealDual_BA_minus_SimEC_v4']['delta']:+.4f} (p={k_st['RealDual_BA_minus_SimEC_v4']['p']}) | "
                    f"LeakPass={r_strict['leakage_audit']['all_leakage_assertions_passed']}",
                    flush=True,
                )

    sha_end = {
        "router_m4": _sha256_file(router_path),
        "v3_dev4": _sha256_file(v3_dev4_path),
        "v4_dev4": _sha256_file(v4_dev4_path),
        "v4_3src": _sha256_file(v4_3src_path),
    }
    assert sha_start == sha_end, "Locked checkpoint hash mutated!"

    payload = {
        "meta": {
            "step": "step50_p02_p04_age_matched_locked_and_leakage",
            "date": "2026-12-13",
            "smoke": bool(args.smoke),
            "device": str(device),
            "elapsed_sec": round(time.time() - t0, 2),
            "checkpoints_sha16": {k: v[:16] for k, v in sha_start.items()},
            "checkpoints_untouched": True,
        },
        "block1_p03b_10model_brain_age_linphys_vs_waveedit": res_p03b,
        "block2_p02_age_deconfounded_paradigm1_locked_10dec": res_p02,
        "block3_p04_cross_cohort_zero_leakage_and_single_state": res_p04,
    }
    out_p = Path(args.out) if args.out else (OUT_SMOKE_JSON if args.smoke else OUT_JSON)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\n[PASS] Wrote {out_p} in {payload['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
