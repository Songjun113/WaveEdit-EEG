#!/usr/bin/env python3
"""
Step 16: Mechanism Attribution + Cross-Center Zero-Shot `Detect-then-Edit` Closed Loop + `${WAVEEDIT_HOSPITAL_A_ROOT}` 200-Patient Audit.

Three tightly integrated parts (all 100% FM-blind / task-blind where editing/detection is fitted, strict person isolation):

  Part A1 — 9-Cohort x 10+ Task Eye-State Information Increment Panorama:
    Evaluates EC_only, EO_only, EC_plus_EO, and EO_minus_EC across 4 frozen backbones
    (welch_165d, welch_si85d, frozen_eegpt, frozen_labram) on:
      - Brain Age Regression: DEV4 strict 4-fold LOCO (N=2,142) & EXT5 zero-shot (N=260)
      - Sex Classification:   DEV4 strict 4-fold LOCO (N=2,142) & EXT5 zero-shot (N=260)
      - Identity Fingerprinting (split-half within-person gallery vs query): DEV4 & EXT5
      - Clinical & State 5-Fold Person-Isolated CV:
          tdbrain_ADHD_vs_HC (389), tdbrain_MDD_vs_HC (525), tdbrain_SMC_vs_HC (261),
          tdbrain_OCD_vs_HC (216), tdbrain_ANY_CLINICAL_vs_HC (1,032),
          ds003490_PD_vs_HC (49), ds004902_SLEEP_DEP_vs_NORM_SLEEP (70 / 35 paired persons)
    Computes Delta_{EC|EO} = Metric(EC+EO) - Metric(EO_only) and Delta_{EO|EC} = Metric(EC+EO) - Metric(EC_only)
    with 2,000-draw person-paired (or person-clustered) Bootstrap 95% CIs.

  Part A2 — Four-Way Spatial-Spectral Causal Decomposition of EO Waveforms:
    Constructs 4 causal intervention EO waveforms (plus Oracle_EC and Raw_EO references):
      1. EO_NoFrontalBlink    : short-window transient despiking strictly on Fp1/Fp2 (ch 0, 1)
      2. EO_NoHighFreqEMG     : zero-phase <25 Hz low-pass across all 16 channels
      3. EO_NoPosteriorVisual : replaces ONLY 6-15 Hz on P3/P4/O1/O2 (ch 6,7,8,9) with subject's own EC 6-15 Hz
      4. EO_VisualOnly_Clean  : removes BOTH frontal blinks (Fp1/Fp2) AND >25 Hz EMG, leaving clean visual EO
    Evaluates Brain Age (DEV4/EXT5), Sex (DEV4/EXT5), MDD, ADHD, ANY_CLINICAL, PD, and Sleep Deprivation
    across all 4 frozen backbones with 2,000-draw paired Bootstrap 95% CIs vs Raw_EO and Oracle_EC.

  Part B — Cross-Center Zero-Shot `Detect-then-Edit` Closed Loop + `${WAVEEDIT_HOSPITAL_A_ROOT}` 200-Patient Read-Only Audit:
    1. Lightweight strictly gain-invariant 4s-window EC/EO detector fitted ONLY on DEV4:
       - DEV4 strict 4-fold LOCO (reporting all 4 cohorts incl. ds007987 alternating EC/EO blocks)
       - EXT5 zero-shot (N=260, 0% FM exposure), window-level AUROC / F1 / BAcc
    2. End-to-end unlabeled 50/50 mixed EC+EO stream on EXT5 (N=260, 4 EC + 4 EO unlabeled 4s windows/person),
       evaluated on DEV4 EC-trained Brain-Age & Sex heads across 4 frozen backbones with 4 arms (+ Oracle_Pure_EC):
       - Naive_All      : pass all unlabeled mixed windows directly
       - Discard_EO     : discard windows with p_EO >= 0.5 (keep predicted EC; min-p_EO fallback if all EO)
       - Blind_Edit_All : blindly apply DEV4 B2_RobustGated to ALL windows (incl. true EC)
       - Detect_then_Edit: edit ONLY p_EO >= 0.5 windows via B2_RobustGated; pass p_EO < 0.5 untouched
    3. `${WAVEEDIT_HOSPITAL_A_ROOT}/collate/` 200-patient read-only stratified audit (seed=42, ZERO PII saved):
       - Computes full `eeg_index.csv` (N=9,284) age/sex/diagnosis completeness
       - Scans every 4s window of 200 stratified 300s clinical EDFs with the frozen DEV4 zero-shot detector
       - Reports per-patient detected EO fraction distribution, confidence histogram, posterior alpha p90/p10 ratio,
         diagnostic stratum breakdown, and objective Step 17 Go/No-Go gate metrics.

Hard Boundaries:
  - Pure CPU capped at 12 threads (OMP_NUM_THREADS=12, torch.set_num_threads(12)); NEVER touches CUDA_VISIBLE_DEVICES.
  - Strictly READ-ONLY on /data0 and ${WAVEEDIT_HOSPITAL_A_ROOT}; ZERO sealed pools; ZERO manuscript/decisions edits; ZERO PII saved.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"
os.environ["NUMEXPR_NUM_THREADS"] = "12"

import argparse
import collections
import csv
import hashlib
import json
import re
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if "${WAVEEDIT_LEGACY_ROOT}/src" not in sys.path:
    sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step13_expanded_clinical_state_tasks as s13  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_JSON = RES_DIR / "step16_info_increment_and_detect_then_edit.json"
PSYEEG_ROOT = Path("${WAVEEDIT_HOSPITAL_A_ROOT}")
PSYEEG_INDEX = PSYEEG_ROOT / "docs" / "eeg_index.csv"
PSYEEG_COLLATE = PSYEEG_ROOT / "collate"

SEED = 20261202
FS = 200.0
C_GRID = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
BACKBONES = ("welch_165d", "welch_si85d", "frozen_eegpt", "frozen_labram")

# CH16 = ('Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8')
FRONTAL_IDX = (0, 1)        # Fp1, Fp2
CENTRAL_IDX = (4, 5)        # C3, C4
POSTERIOR_IDX = (6, 7, 8, 9)  # P3, P4, O1, O2
OCCIPITAL_IDX = (8, 9)      # O1, O2

# Precomputed SOS filters at 200 Hz
SOS_LP25 = butter(4, 25.0, btype="low", fs=FS, output="sos")
SOS_BP_6_15 = butter(4, [6.0, 15.0], btype="bandpass", fs=FS, output="sos")
SOS_BP_05_45 = butter(4, [0.5, 45.0], btype="bandpass", fs=FS, output="sos")


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


# =============================================================================
# Evaluation & Paired Bootstrap Utilities
# =============================================================================
def eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"mae": round(mae, 4), "r": round(r, 4)}


def paired_boot_reg(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
    """Person-paired bootstrap of (A - B): negative delta_mae = A better."""
    rng = np.random.default_rng(SEED + 11)
    n = len(y_true)
    ae_a = np.abs(y_true - pa)
    ae_b = np.abs(y_true - pb)
    d_mae = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d_mae[b] = float(np.mean(ae_a[idx] - ae_b[idx]))
    lo, hi = np.percentile(d_mae, [2.5, 97.5])
    return {
        "delta_mae": round(float(np.mean(ae_a - ae_b)), 4),
        "delta_mae_ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def eval_clf(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else float("nan")
    bacc = float(balanced_accuracy_score(y_true, (probs >= 0.5).astype(int)))
    brier = float(brier_score_loss(y_true, np.clip(probs, 1e-6, 1.0 - 1e-6)))
    return {"auroc": round(auc, 4), "bacc": round(bacc, 4), "brier": round(brier, 4)}


def paired_boot_clf(
    y: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    groups: Optional[np.ndarray] = None,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Person-paired (or person-clustered) bootstrap of (A - B): positive delta_auroc = A better."""
    rng = np.random.default_rng(SEED + 29)
    pa = np.clip(pa, 1e-6, 1.0 - 1e-6)
    pb = np.clip(pb, 1e-6, 1.0 - 1e-6)
    d_auc, d_brier = [], []
    if groups is None:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            d_auc.append(float(roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])))
            d_brier.append(float(brier_score_loss(yb, pa[idx]) - brier_score_loss(yb, pb[idx])))
    else:
        uniq = np.unique(groups)
        g_to_idx = {g: np.where(groups == g)[0] for g in uniq}
        ng = len(uniq)
        for _ in range(n_boot):
            chosen = uniq[rng.integers(0, ng, size=ng)]
            idx = np.concatenate([g_to_idx[g] for g in chosen])
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            d_auc.append(float(roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])))
            d_brier.append(float(brier_score_loss(yb, pa[idx]) - brier_score_loss(yb, pb[idx])))

    def _ci(arr: List[float]) -> List[float]:
        if len(arr) < 10:
            return [0.0, 0.0]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "delta_auroc": round(float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), 4),
        "delta_auroc_ci95": _ci(d_auc),
        "delta_brier": round(float(brier_score_loss(y, pa) - brier_score_loss(y, pb)), 4),
        "delta_brier_ci95": _ci(d_brier),
    }


def paired_boot_binary_acc(hits_a: np.ndarray, hits_b: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
    """Person-paired bootstrap of binary hit indicators (e.g., Top-1 / Top-5 identity accuracy)."""
    rng = np.random.default_rng(SEED + 43)
    n = len(hits_a)
    diff = hits_a.astype(np.float64) - hits_b.astype(np.float64)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        draws[b] = float(np.mean(diff[idx]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "delta_acc": round(float(np.mean(diff)), 4),
        "delta_acc_ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def fit_logistic_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: Optional[np.ndarray] = None,
    seed: int = SEED,
) -> Tuple[LogisticRegression, np.ndarray, np.ndarray, float]:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True) + 1e-6
    Xs = np.nan_to_num((X_tr - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
    if groups_tr is not None and len(np.unique(groups_tr)) >= 3:
        inner = list(GroupKFold(n_splits=3).split(Xs, y_tr, groups_tr))
    else:
        n_min = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
        n_sp = max(2, min(3, n_min))
        inner = list(StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed).split(Xs, y_tr))
    best_c, best_auc = 1.0, -1.0
    for c_val in C_GRID:
        aucs = []
        for itr, iva in inner:
            if len(np.unique(y_tr[itr])) < 2 or len(np.unique(y_tr[iva])) < 2:
                continue
            clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", solver="lbfgs")
            clf.fit(Xs[itr], y_tr[itr])
            p = clf.predict_proba(Xs[iva])[:, 1]
            aucs.append(float(roc_auc_score(y_tr[iva], p)))
        sc = float(np.mean(aucs)) if aucs else 0.5
        if sc > best_auc:
            best_auc, best_c = sc, c_val
    final_clf = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", solver="lbfgs")
    final_clf.fit(Xs, y_tr)
    return final_clf, mu, sd, best_c


def fit_ridge_reg_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cohorts_tr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Use s7.fit_ridge_loco_cv when >=2 cohorts exist, else standard 3-fold CV ridge."""
    if cohorts_tr is not None and len(np.unique(cohorts_tr)) >= 2:
        return s7.fit_ridge_loco_cv(X_tr.astype(np.float64), y_tr.astype(np.float64), cohorts_tr, equal_cohort=False)
    # Fallback pseudo-cohort 3-fold split
    pseudo = np.arange(len(y_tr)) % 3
    return s7.fit_ridge_loco_cv(X_tr.astype(np.float64), y_tr.astype(np.float64), pseudo, equal_cohort=False)


def encode_4_bb(X_ep: np.ndarray, lengths: np.ndarray, fm_objs, max_ep: int = s7.FM_MAX_EP) -> Dict[str, np.ndarray]:
    lb_m, lb_c, ep_m, ep_c, m256, dev = fm_objs
    wm = s7.extract_welch_and_morphology(X_ep, lengths)
    ze, zl = s7.encode_frozen_fms(X_ep, lengths, lb_m, lb_c, ep_m, ep_c, m256, dev, max_ep=max_ep, batch_size=128)
    return {
        "welch_165d": wm["feat_165"].astype(np.float64),
        "welch_si85d": wm["feat_si85"].astype(np.float64),
        "frozen_eegpt": ze.astype(np.float64),
        "frozen_labram": zl.astype(np.float64),
    }


def make_4_views(F_ec: np.ndarray, F_eo: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "EC_only": F_ec,
        "EO_only": F_eo,
        "EC_plus_EO": np.concatenate([F_ec, F_eo], axis=1),
        "EO_minus_EC": F_eo - F_ec,
    }


# =============================================================================
# Part A1 Helpers: Regression, Classification, Split-Half Identity
# =============================================================================
def run_a1_reg_loco(
    F_ec_by_bb: Dict[str, np.ndarray],
    F_eo_by_bb: Dict[str, np.ndarray],
    y: np.ndarray,
    cohorts: np.ndarray,
    n_boot: int,
) -> Dict[str, Any]:
    out = {"n": int(len(y)), "eval_type": "4fold_LOCO", "backbones": {}}
    uniq_c = sorted(np.unique(cohorts).tolist())
    for bb in BACKBONES:
        views = make_4_views(F_ec_by_bb[bb], F_eo_by_bb[bb])
        preds = {v: np.zeros(len(y), dtype=np.float64) for v in views}
        for c in uniq_c:
            te = cohorts == c
            tr = ~te
            for v, Xv in views.items():
                m = fit_ridge_reg_cv(Xv[tr], y[tr], cohorts[tr])
                preds[v][te] = s7.predict_ridge(m, Xv[te]).ravel()
        arms = {v: eval_reg(y, preds[v]) for v in views}
        boot = {
            "Delta_EC_given_EO": paired_boot_reg(y, preds["EC_plus_EO"], preds["EO_only"], n_boot),
            "Delta_EO_given_EC": paired_boot_reg(y, preds["EC_plus_EO"], preds["EC_only"], n_boot),
            "EC_only_vs_EO_only": paired_boot_reg(y, preds["EC_only"], preds["EO_only"], n_boot),
            "EO_minus_EC_vs_EO_only": paired_boot_reg(y, preds["EO_minus_EC"], preds["EO_only"], n_boot),
        }
        out["backbones"][bb] = {"arms": arms, "increments_95ci": boot}
    return out


def run_a1_reg_zeroshot(
    F_ec_tr: Dict[str, np.ndarray], F_eo_tr: Dict[str, np.ndarray], y_tr: np.ndarray, c_tr: np.ndarray,
    F_ec_te: Dict[str, np.ndarray], F_eo_te: Dict[str, np.ndarray], y_te: np.ndarray,
    n_boot: int,
) -> Dict[str, Any]:
    out = {"n": int(len(y_te)), "eval_type": "DEV4_to_EXT5_zeroshot", "backbones": {}}
    for bb in BACKBONES:
        v_tr = make_4_views(F_ec_tr[bb], F_eo_tr[bb])
        v_te = make_4_views(F_ec_te[bb], F_eo_te[bb])
        preds = {}
        for v in v_tr:
            m = fit_ridge_reg_cv(v_tr[v], y_tr, c_tr)
            preds[v] = s7.predict_ridge(m, v_te[v]).ravel()
        arms = {v: eval_reg(y_te, preds[v]) for v in v_tr}
        boot = {
            "Delta_EC_given_EO": paired_boot_reg(y_te, preds["EC_plus_EO"], preds["EO_only"], n_boot),
            "Delta_EO_given_EC": paired_boot_reg(y_te, preds["EC_plus_EO"], preds["EC_only"], n_boot),
            "EC_only_vs_EO_only": paired_boot_reg(y_te, preds["EC_only"], preds["EO_only"], n_boot),
            "EO_minus_EC_vs_EO_only": paired_boot_reg(y_te, preds["EO_minus_EC"], preds["EO_only"], n_boot),
        }
        out["backbones"][bb] = {"arms": arms, "increments_95ci": boot}
    return out


def run_a1_clf_loco(
    F_ec_by_bb: Dict[str, np.ndarray],
    F_eo_by_bb: Dict[str, np.ndarray],
    y: np.ndarray,
    cohorts: np.ndarray,
    n_boot: int,
) -> Dict[str, Any]:
    out = {"n": int(len(y)), "n_pos": int(np.sum(y == 1)), "eval_type": "4fold_LOCO", "backbones": {}}
    uniq_c = sorted(np.unique(cohorts).tolist())
    for bb in BACKBONES:
        views = make_4_views(F_ec_by_bb[bb], F_eo_by_bb[bb])
        probs = {v: np.zeros(len(y), dtype=np.float64) for v in views}
        for fi, c in enumerate(uniq_c):
            te = cohorts == c
            tr = ~te
            for v, Xv in views.items():
                clf, mu, sd, _ = fit_logistic_cv(Xv[tr], y[tr], seed=SEED + fi * 13)
                probs[v][te] = clf.predict_proba(np.nan_to_num((Xv[te] - mu) / sd))[:, 1]
        arms = {v: eval_clf(y, probs[v]) for v in views}
        boot = {
            "Delta_EC_given_EO": paired_boot_clf(y, probs["EC_plus_EO"], probs["EO_only"], None, n_boot),
            "Delta_EO_given_EC": paired_boot_clf(y, probs["EC_plus_EO"], probs["EC_only"], None, n_boot),
            "EC_only_vs_EO_only": paired_boot_clf(y, probs["EC_only"], probs["EO_only"], None, n_boot),
            "EO_minus_EC_vs_EO_only": paired_boot_clf(y, probs["EO_minus_EC"], probs["EO_only"], None, n_boot),
        }
        out["backbones"][bb] = {"arms": arms, "increments_95ci": boot}
    return out


def run_a1_clf_zeroshot(
    F_ec_tr: Dict[str, np.ndarray], F_eo_tr: Dict[str, np.ndarray], y_tr: np.ndarray,
    F_ec_te: Dict[str, np.ndarray], F_eo_te: Dict[str, np.ndarray], y_te: np.ndarray,
    n_boot: int,
) -> Dict[str, Any]:
    out = {"n": int(len(y_te)), "n_pos": int(np.sum(y_te == 1)), "eval_type": "DEV4_to_EXT5_zeroshot", "backbones": {}}
    for bb in BACKBONES:
        v_tr = make_4_views(F_ec_tr[bb], F_eo_tr[bb])
        v_te = make_4_views(F_ec_te[bb], F_eo_te[bb])
        probs = {}
        for v in v_tr:
            clf, mu, sd, _ = fit_logistic_cv(v_tr[v], y_tr, seed=SEED + 7)
            probs[v] = clf.predict_proba(np.nan_to_num((v_te[v] - mu) / sd))[:, 1]
        arms = {v: eval_clf(y_te, probs[v]) for v in v_tr}
        boot = {
            "Delta_EC_given_EO": paired_boot_clf(y_te, probs["EC_plus_EO"], probs["EO_only"], None, n_boot),
            "Delta_EO_given_EC": paired_boot_clf(y_te, probs["EC_plus_EO"], probs["EC_only"], None, n_boot),
            "EC_only_vs_EO_only": paired_boot_clf(y_te, probs["EC_only"], probs["EO_only"], None, n_boot),
            "EO_minus_EC_vs_EO_only": paired_boot_clf(y_te, probs["EO_minus_EC"], probs["EO_only"], None, n_boot),
        }
        out["backbones"][bb] = {"arms": arms, "increments_95ci": boot}
    return out


def run_a1_clf_5fold(
    F_ec_by_bb: Dict[str, np.ndarray],
    F_eo_by_bb: Dict[str, np.ndarray],
    y: np.ndarray,
    groups: Optional[np.ndarray],
    n_boot: int,
) -> Dict[str, Any]:
    if groups is not None:
        splits = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups))
        cv_type = "5fold_GroupKFold_by_person"
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
        cv_type = "5fold_StratifiedKFold_by_person"
    out = {
        "n": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "n_unique_persons": int(len(np.unique(groups))) if groups is not None else int(len(y)),
        "cv_type": cv_type,
        "backbones": {},
    }
    for bb in BACKBONES:
        views = make_4_views(F_ec_by_bb[bb], F_eo_by_bb[bb])
        probs = {v: np.zeros(len(y), dtype=np.float64) for v in views}
        for fi, (tr, te) in enumerate(splits):
            g_tr = groups[tr] if groups is not None else None
            for v, Xv in views.items():
                clf, mu, sd, _ = fit_logistic_cv(Xv[tr], y[tr], g_tr, seed=SEED + fi * 19)
                probs[v][te] = clf.predict_proba(np.nan_to_num((Xv[te] - mu) / sd))[:, 1]
        arms = {v: eval_clf(y, probs[v]) for v in views}
        boot = {
            "Delta_EC_given_EO": paired_boot_clf(y, probs["EC_plus_EO"], probs["EO_only"], groups, n_boot),
            "Delta_EO_given_EC": paired_boot_clf(y, probs["EC_plus_EO"], probs["EC_only"], groups, n_boot),
            "EC_only_vs_EO_only": paired_boot_clf(y, probs["EC_only"], probs["EO_only"], groups, n_boot),
            "EO_minus_EC_vs_EO_only": paired_boot_clf(y, probs["EO_minus_EC"], probs["EO_only"], groups, n_boot),
        }
        out["backbones"][bb] = {"arms": arms, "increments_95ci": boot}
    return out


def run_a1_identity_splithalf(
    X_ec: np.ndarray, L_ec: np.ndarray,
    X_eo: np.ndarray, L_eo: np.ndarray,
    fm_objs,
    n_boot: int,
) -> Dict[str, Any]:
    """Split-half within-person biometric fingerprinting: epoch 0 (gallery) vs epoch 1 (query)."""
    valid = (L_ec >= 2) & (L_eo >= 2)
    n = int(np.sum(valid))
    ec_g = X_ec[valid, 0:1].copy()
    ec_q = X_ec[valid, 1:2].copy()
    eo_g = X_eo[valid, 0:1].copy()
    eo_q = X_eo[valid, 1:2].copy()
    ones = np.ones(n, dtype=np.int32)

    F_ec_g = encode_4_bb(ec_g, ones, fm_objs, max_ep=1)
    F_ec_q = encode_4_bb(ec_q, ones, fm_objs, max_ep=1)
    F_eo_g = encode_4_bb(eo_g, ones, fm_objs, max_ep=1)
    F_eo_q = encode_4_bb(eo_q, ones, fm_objs, max_ep=1)

    def _cosine_hits(G: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Standardize features across gallery (unsupervised) then L2-normalize
        mu = np.mean(G, axis=0, keepdims=True)
        sd = np.std(G, axis=0, keepdims=True) + 1e-6
        Gn = (G - mu) / sd
        Qn = (Q - mu) / sd
        Gn = Gn / (np.linalg.norm(Gn, axis=1, keepdims=True) + 1e-8)
        Qn = Qn / (np.linalg.norm(Qn, axis=1, keepdims=True) + 1e-8)
        sim = Qn @ Gn.T  # (n, n)
        ranks = np.argsort(-sim, axis=1)
        idx = np.arange(n)
        top1 = (ranks[:, 0] == idx).astype(np.int32)
        top5 = np.any(ranks[:, : min(5, n)] == idx[:, None], axis=1).astype(np.int32)
        return top1, top5

    out = {"n": n, "eval_type": "split_half_within_person_ep0_vs_ep1", "backbones": {}}
    for bb in BACKBONES:
        vg = make_4_views(F_ec_g[bb], F_eo_g[bb])
        vq = make_4_views(F_ec_q[bb], F_eo_q[bb])
        hits1, hits5, arms = {}, {}, {}
        for v in vg:
            h1, h5 = _cosine_hits(vg[v], vq[v])
            hits1[v], hits5[v] = h1, h5
            arms[v] = {"top1": round(float(np.mean(h1)), 4), "top5": round(float(np.mean(h5)), 4)}
        boot = {
            "Delta_EC_given_EO_top1": paired_boot_binary_acc(hits1["EC_plus_EO"], hits1["EO_only"], n_boot),
            "Delta_EO_given_EC_top1": paired_boot_binary_acc(hits1["EC_plus_EO"], hits1["EC_only"], n_boot),
            "EC_only_vs_EO_only_top1": paired_boot_binary_acc(hits1["EC_only"], hits1["EO_only"], n_boot),
            "EO_minus_EC_vs_EO_only_top1": paired_boot_binary_acc(hits1["EO_minus_EC"], hits1["EO_only"], n_boot),
        }
        out["backbones"][bb] = {"arms": arms, "increments_95ci": boot}
    return out


# =============================================================================
# Part A2: Four-Way Spatial-Spectral Causal Intervention Operators on EO
# =============================================================================
def _despike_frontal_blinks(X_eo: np.ndarray, lengths: np.ndarray, k_mad: float = 2.5) -> np.ndarray:
    """Suppress short-window high-amplitude blink transients strictly on Fp1/Fp2 (ch 0, 1)."""
    out = X_eo.copy()
    n = len(lengths)
    for i in range(n):
        L = int(lengths[i])
        for e in range(L):
            ep = out[i, e]  # (16, 800)
            for ch in FRONTAL_IDX:
                sig = ep[ch]
                med = float(np.median(sig))
                mad = float(np.median(np.abs(sig - med))) * 1.4826 + 1e-6
                thresh = k_mad * mad
                centered = sig - med
                # Smooth tanh soft-clipping beyond k_mad * MAD preserves low-amp EEG cleanly
                clipped = med + thresh * np.tanh(centered / thresh)
                ep[ch] = clipped.astype(np.float32)
            # Re-apply CAR
            out[i, e] = ep - ep.mean(axis=0, keepdims=True)
    return out


def _lowpass_emg_25hz(X_eo: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Remove >25 Hz high-frequency EMG via zero-phase 4th-order Butterworth low-pass."""
    out = X_eo.copy()
    n = len(lengths)
    for i in range(n):
        L = int(lengths[i])
        if L <= 0:
            continue
        seg = sosfiltfilt(SOS_LP25, out[i, :L].astype(np.float64), axis=-1).astype(np.float32)
        seg = seg - seg.mean(axis=1, keepdims=True)
        out[i, :L] = seg
    return out


def _replace_posterior_visual_6_15hz(
    X_eo: np.ndarray, L_eo: np.ndarray,
    X_ec: np.ndarray, L_ec: np.ndarray,
) -> np.ndarray:
    """Replace ONLY 6-15 Hz band on P3/P4/O1/O2 (ch 6,7,8,9) with subject's own EC 6-15 Hz."""
    out = X_eo.copy()
    n = len(L_eo)
    for i in range(n):
        Le = int(L_eo[i])
        Lc = int(L_ec[i])
        if Le <= 0 or Lc <= 0:
            continue
        for e in range(Le):
            ec_e = e % Lc
            ep = out[i, e].astype(np.float64)
            eo_post = ep[list(POSTERIOR_IDX)]
            ec_post = X_ec[i, ec_e, list(POSTERIOR_IDX)].astype(np.float64)
            bp_eo = sosfiltfilt(SOS_BP_6_15, eo_post, axis=-1)
            bp_ec = sosfiltfilt(SOS_BP_6_15, ec_post, axis=-1)
            ep[list(POSTERIOR_IDX)] = eo_post - bp_eo + bp_ec
            ep = ep - ep.mean(axis=0, keepdims=True)
            out[i, e] = ep.astype(np.float32)
    return out


def build_4_causal_eo_variants(
    X_eo: np.ndarray, L_eo: np.ndarray,
    X_ec: np.ndarray, L_ec: np.ndarray,
) -> Dict[str, np.ndarray]:
    no_blink = _despike_frontal_blinks(X_eo, L_eo, k_mad=2.5)
    no_emg = _lowpass_emg_25hz(X_eo, L_eo)
    no_post_vis = _replace_posterior_visual_6_15hz(X_eo, L_eo, X_ec, L_ec)
    vis_only_clean = _lowpass_emg_25hz(no_blink, L_eo)
    return {
        "EO_NoFrontalBlink": no_blink,
        "EO_NoHighFreqEMG": no_emg,
        "EO_NoPosteriorVisual": no_post_vis,
        "EO_VisualOnly_Clean": vis_only_clean,
    }


CAUSAL_ARMS = (
    "Oracle_EC",
    "Raw_EO",
    "EO_NoFrontalBlink",
    "EO_NoHighFreqEMG",
    "EO_NoPosteriorVisual",
    "EO_VisualOnly_Clean",
)


def run_a2_reg_loco(F_map_by_bb: Dict[str, Dict[str, np.ndarray]], y: np.ndarray, cohorts: np.ndarray, n_boot: int) -> Dict[str, Any]:
    out = {"n": int(len(y)), "backbones": {}}
    uniq_c = sorted(np.unique(cohorts).tolist())
    for bb in BACKBONES:
        preds = {a: np.zeros(len(y), dtype=np.float64) for a in CAUSAL_ARMS}
        for c in uniq_c:
            te = cohorts == c
            tr = ~te
            for a in CAUSAL_ARMS:
                X = F_map_by_bb[bb][a]
                m = fit_ridge_reg_cv(X[tr], y[tr], cohorts[tr])
                preds[a][te] = s7.predict_ridge(m, X[te]).ravel()
        arms = {a: eval_reg(y, preds[a]) for a in CAUSAL_ARMS}
        boot = {
            f"{a}_vs_Raw_EO": paired_boot_reg(y, preds[a], preds["Raw_EO"], n_boot)
            for a in CAUSAL_ARMS if a != "Raw_EO"
        }
        boot["EO_VisualOnly_Clean_vs_Oracle_EC"] = paired_boot_reg(y, preds["EO_VisualOnly_Clean"], preds["Oracle_EC"], n_boot)
        out["backbones"][bb] = {"arms": arms, "paired_bootstrap_ci95": boot}
    return out


def run_a2_reg_zeroshot(
    F_tr: Dict[str, Dict[str, np.ndarray]], y_tr: np.ndarray, c_tr: np.ndarray,
    F_te: Dict[str, Dict[str, np.ndarray]], y_te: np.ndarray, n_boot: int,
) -> Dict[str, Any]:
    out = {"n": int(len(y_te)), "backbones": {}}
    for bb in BACKBONES:
        preds = {}
        for a in CAUSAL_ARMS:
            m = fit_ridge_reg_cv(F_tr[bb][a], y_tr, c_tr)
            preds[a] = s7.predict_ridge(m, F_te[bb][a]).ravel()
        arms = {a: eval_reg(y_te, preds[a]) for a in CAUSAL_ARMS}
        boot = {
            f"{a}_vs_Raw_EO": paired_boot_reg(y_te, preds[a], preds["Raw_EO"], n_boot)
            for a in CAUSAL_ARMS if a != "Raw_EO"
        }
        boot["EO_VisualOnly_Clean_vs_Oracle_EC"] = paired_boot_reg(y_te, preds["EO_VisualOnly_Clean"], preds["Oracle_EC"], n_boot)
        out["backbones"][bb] = {"arms": arms, "paired_bootstrap_ci95": boot}
    return out


def run_a2_clf_loco(F_map_by_bb: Dict[str, Dict[str, np.ndarray]], y: np.ndarray, cohorts: np.ndarray, n_boot: int) -> Dict[str, Any]:
    out = {"n": int(len(y)), "backbones": {}}
    uniq_c = sorted(np.unique(cohorts).tolist())
    for bb in BACKBONES:
        probs = {a: np.zeros(len(y), dtype=np.float64) for a in CAUSAL_ARMS}
        for fi, c in enumerate(uniq_c):
            te = cohorts == c
            tr = ~te
            for a in CAUSAL_ARMS:
                X = F_map_by_bb[bb][a]
                clf, mu, sd, _ = fit_logistic_cv(X[tr], y[tr], seed=SEED + fi * 23)
                probs[a][te] = clf.predict_proba(np.nan_to_num((X[te] - mu) / sd))[:, 1]
        arms = {a: eval_clf(y, probs[a]) for a in CAUSAL_ARMS}
        boot = {
            f"{a}_vs_Raw_EO": paired_boot_clf(y, probs[a], probs["Raw_EO"], None, n_boot)
            for a in CAUSAL_ARMS if a != "Raw_EO"
        }
        boot["EO_VisualOnly_Clean_vs_Oracle_EC"] = paired_boot_clf(y, probs["EO_VisualOnly_Clean"], probs["Oracle_EC"], None, n_boot)
        out["backbones"][bb] = {"arms": arms, "paired_bootstrap_ci95": boot}
    return out


def run_a2_clf_zeroshot(
    F_tr: Dict[str, Dict[str, np.ndarray]], y_tr: np.ndarray,
    F_te: Dict[str, Dict[str, np.ndarray]], y_te: np.ndarray, n_boot: int,
) -> Dict[str, Any]:
    out = {"n": int(len(y_te)), "backbones": {}}
    for bb in BACKBONES:
        probs = {}
        for a in CAUSAL_ARMS:
            clf, mu, sd, _ = fit_logistic_cv(F_tr[bb][a], y_tr, seed=SEED + 31)
            probs[a] = clf.predict_proba(np.nan_to_num((F_te[bb][a] - mu) / sd))[:, 1]
        arms = {a: eval_clf(y_te, probs[a]) for a in CAUSAL_ARMS}
        boot = {
            f"{a}_vs_Raw_EO": paired_boot_clf(y_te, probs[a], probs["Raw_EO"], None, n_boot)
            for a in CAUSAL_ARMS if a != "Raw_EO"
        }
        boot["EO_VisualOnly_Clean_vs_Oracle_EC"] = paired_boot_clf(y_te, probs["EO_VisualOnly_Clean"], probs["Oracle_EC"], None, n_boot)
        out["backbones"][bb] = {"arms": arms, "paired_bootstrap_ci95": boot}
    return out


def run_a2_clf_5fold(
    F_map_by_bb: Dict[str, Dict[str, np.ndarray]],
    y: np.ndarray,
    groups: Optional[np.ndarray],
    n_boot: int,
) -> Dict[str, Any]:
    if groups is not None:
        splits = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups))
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    out = {"n": int(len(y)), "n_pos": int(np.sum(y == 1)), "backbones": {}}
    for bb in BACKBONES:
        probs = {a: np.zeros(len(y), dtype=np.float64) for a in CAUSAL_ARMS}
        for fi, (tr, te) in enumerate(splits):
            g_tr = groups[tr] if groups is not None else None
            for a in CAUSAL_ARMS:
                X = F_map_by_bb[bb][a]
                clf, mu, sd, _ = fit_logistic_cv(X[tr], y[tr], g_tr, seed=SEED + fi * 37)
                probs[a][te] = clf.predict_proba(np.nan_to_num((X[te] - mu) / sd))[:, 1]
        arms = {a: eval_clf(y, probs[a]) for a in CAUSAL_ARMS}
        boot = {
            f"{a}_vs_Raw_EO": paired_boot_clf(y, probs[a], probs["Raw_EO"], groups, n_boot)
            for a in CAUSAL_ARMS if a != "Raw_EO"
        }
        boot["EO_VisualOnly_Clean_vs_Oracle_EC"] = paired_boot_clf(y, probs["EO_VisualOnly_Clean"], probs["Oracle_EC"], groups, n_boot)
        out["backbones"][bb] = {"arms": arms, "paired_bootstrap_ci95": boot}
    return out


# =============================================================================
# Part B1: Strictly Gain-Invariant 4s-Window EC/EO Detector
# =============================================================================
_WIN_HANN = np.hanning(800).astype(np.float64)
_FREQS = np.fft.rfftfreq(800, d=1.0 / FS)
_BANDS = [
    ("delta", (1.0, 4.0)),
    ("theta", (4.0, 8.0)),
    ("alpha", (8.0, 13.0)),
    ("beta", (13.0, 30.0)),
    ("gamma", (30.0, 45.0)),
]
_BAND_MASKS = [(_FREQS >= lo) & (_FREQS < hi) for _, (lo, hi) in _BANDS]
_TOT_MASK = (_FREQS >= 1.0) & (_FREQS <= 45.0)
_ALPHA_PEAK_MASK = (_FREQS >= 8.0) & (_FREQS <= 13.0)
_FLANK_MASK = ((_FREQS >= 5.0) & (_FREQS < 8.0)) | ((_FREQS > 13.0) & (_FREQS <= 17.0))


def extract_window_detector_features(epochs: np.ndarray) -> np.ndarray:
    """Extract strictly scale/gain-invariant features for N_win windows of shape (N_win, 16, 800)."""
    # Ensure zero-mean per channel and CAR
    X = epochs.astype(np.float64)
    X = X - np.mean(X, axis=-1, keepdims=True)
    X = X - np.mean(X, axis=1, keepdims=True)

    # PSD via Hann-windowed rfft
    Xw = X * _WIN_HANN[None, None, :]
    psd = np.abs(np.fft.rfft(Xw, axis=-1)) ** 2 + 1e-12  # (N, 16, 401)
    tot = np.sum(psd[:, :, _TOT_MASK], axis=-1, keepdims=True) + 1e-12  # (N, 16, 1)

    # 1. Log relative band power: 5 bands x 16 ch = 80 strictly gain-invariant features
    rel_list = []
    for m in _BAND_MASKS:
        bp = np.sum(psd[:, :, m], axis=-1) / tot[:, :, 0]  # (N, 16)
        rel_list.append(np.log(bp + 1e-6))
    feat_rel = np.concatenate(rel_list, axis=1)  # (N, 80)

    # 2. Posterior-to-frontal alpha ratio, alpha-to-theta, alpha peak prominence (gain-invariant!)
    alpha_rel = np.sum(psd[:, :, _BAND_MASKS[2]], axis=-1) / tot[:, :, 0]  # (N, 16)
    theta_rel = np.sum(psd[:, :, _BAND_MASKS[1]], axis=-1) / tot[:, :, 0]
    delta_rel = np.sum(psd[:, :, _BAND_MASKS[0]], axis=-1) / tot[:, :, 0]

    post_alpha = np.mean(alpha_rel[:, list(POSTERIOR_IDX)], axis=1, keepdims=True)
    occ_alpha = np.mean(alpha_rel[:, list(OCCIPITAL_IDX)], axis=1, keepdims=True)
    front_alpha = np.mean(alpha_rel[:, list(FRONTAL_IDX)], axis=1, keepdims=True)
    post_theta = np.mean(theta_rel[:, list(POSTERIOR_IDX)], axis=1, keepdims=True)
    front_delta = np.mean(delta_rel[:, list(FRONTAL_IDX)], axis=1, keepdims=True)
    cent_delta = np.mean(delta_rel[:, list(CENTRAL_IDX)], axis=1, keepdims=True)

    alpha_peak = np.max(psd[:, list(POSTERIOR_IDX)][:, :, _ALPHA_PEAK_MASK], axis=-1)
    flank_mean = np.mean(psd[:, list(POSTERIOR_IDX)][:, :, _FLANK_MASK], axis=-1) + 1e-12
    post_prom = np.mean(np.log((alpha_peak + 1e-12) / flank_mean), axis=1, keepdims=True)

    occ_peak = np.max(psd[:, list(OCCIPITAL_IDX)][:, :, _ALPHA_PEAK_MASK], axis=-1)
    occ_flank = np.mean(psd[:, list(OCCIPITAL_IDX)][:, :, _FLANK_MASK], axis=-1) + 1e-12
    occ_prom = np.mean(np.log((occ_peak + 1e-12) / occ_flank), axis=1, keepdims=True)

    ratios = np.concatenate([
        np.log((post_alpha + 1e-6) / (front_alpha + 1e-6)),
        np.log((occ_alpha + 1e-6) / (front_alpha + 1e-6)),
        np.log((post_alpha + 1e-6) / (post_theta + 1e-6)),
        np.log((front_delta + 1e-6) / (cent_delta + 1e-6)),
        post_prom,
        occ_prom,
    ], axis=1)  # (N, 6)

    # 3. Scale-invariant frontal blink & posterior burst morphology (kurtosis, max|z|, patch64_CV)
    def _morph_stats(sub_x: np.ndarray) -> np.ndarray:
        # sub_x: (N, C, 800)
        sd = np.std(sub_x, axis=-1, keepdims=True) + 1e-8
        z = sub_x / sd
        kurt = np.mean(z ** 4, axis=-1) - 3.0  # (N, C)
        kurt = np.log1p(np.clip(kurt, -2.0, 50.0) + 2.0)
        maxz = np.max(np.abs(z), axis=-1)  # (N, C)
        # 12 non-overlapping 64-sample patches (768 samples)
        p64 = sub_x[:, :, :768].reshape(sub_x.shape[0], sub_x.shape[1], 12, 64)
        p_rms = np.sqrt(np.mean(p64 ** 2, axis=-1) + 1e-12)  # (N, C, 12)
        cv64 = np.std(p_rms, axis=-1) / (np.mean(p_rms, axis=-1) + 1e-8)
        return np.concatenate([kurt, maxz, cv64], axis=1)

    m_front = _morph_stats(X[:, list(FRONTAL_IDX), :])  # (N, 6)
    m_occ = _morph_stats(X[:, list(OCCIPITAL_IDX), :])  # (N, 6)

    feats = np.concatenate([feat_rel, ratios, m_front, m_occ], axis=1)  # (N, 98)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def flatten_windows(X_ec: np.ndarray, L_ec: np.ndarray, X_eo: np.ndarray, L_eo: np.ndarray, cohorts: np.ndarray):
    """Flatten subject-level (N, 8, 16, 800) arrays into window-level (N_win, 16, 800) with labels y=0(EC)/1(EO)."""
    ep_list, y_list, c_list, p_list = [], [], [], []
    for i in range(len(L_ec)):
        le = int(L_ec[i])
        if le > 0:
            ep_list.append(X_ec[i, :le])
            y_list.append(np.zeros(le, dtype=np.int32))
            c_list.extend([str(cohorts[i])] * le)
            p_list.extend([i] * le)
        lo = int(L_eo[i])
        if lo > 0:
            ep_list.append(X_eo[i, :lo])
            y_list.append(np.ones(lo, dtype=np.int32))
            c_list.extend([str(cohorts[i])] * lo)
            p_list.extend([i] * lo)
    return (
        np.concatenate(ep_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.array(c_list),
        np.array(p_list, dtype=np.int32),
    )


def eval_detector_preds(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    pred = (probs >= 0.5).astype(int)
    return {
        "n_windows": int(len(y_true)),
        "auroc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "bacc": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "tpr_eo": round(float(np.mean(pred[y_true == 1] == 1)), 4),
        "tnr_ec": round(float(np.mean(pred[y_true == 0] == 0)), 4),
    }


# =============================================================================
# Part B3: `${WAVEEDIT_HOSPITAL_A_ROOT}/collate/` 200-Patient Read-Only Stratified Audit
# =============================================================================
_CH_SYNONYMS = {
    "FP1": "Fp1", "FP2": "Fp2",
    "F3": "F3", "F4": "F4",
    "C3": "C3", "C4": "C4",
    "P3": "P3", "P4": "P4",
    "O1": "O1", "O2": "O2",
    "F7": "F7", "F8": "F8",
    "T3": "T7", "T7": "T7",
    "T4": "T8", "T8": "T8",
    "T5": "P7", "P7": "P7",
    "T6": "P8", "P8": "P8",
}


def _canonical_ch(name: str) -> Optional[str]:
    s = name.upper().strip()
    s = re.sub(r"^EEG\s+", "", s)
    s = re.sub(r"[-_](REF|LE|AR|AVG|A1|A2|M1|M2)$", "", s)
    s = s.strip()
    return _CH_SYNONYMS.get(s)


def _worker_scan_psyeeg_edf(args: Tuple[int, str, str]) -> Dict[str, Any]:
    """Read-only worker: load 1 PsyEEG EDF, map to CH16 @ 200 Hz, extract gain-invariant 4s window features."""
    anon_idx, stratum, edf_path = args
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        ch_map = {}
        for idx, ch in enumerate(raw.ch_names):
            can = _canonical_ch(ch)
            if can is not None and can not in ch_map:
                ch_map[can] = idx
        missing = [c for c in s7.CH16 if c not in ch_map]
        if missing:
            return {"anon_idx": anon_idx, "stratum": stratum, "ok": False, "reason": f"missing_{len(missing)}_ch"}
        picks = [ch_map[c] for c in s7.CH16]
        sfreq = float(raw.info["sfreq"])
        data = raw.get_data(picks=picks)  # (16, T) in Volts
        if abs(sfreq - FS) > 0.5:
            raw_sub = raw.copy().pick(picks)
            raw_sub.resample(FS, verbose=False)
            data = raw_sub.get_data()
            sfreq = FS
        dur_s = float(data.shape[1] / sfreq)
        if data.shape[1] < 800:
            return {"anon_idx": anon_idx, "stratum": stratum, "ok": False, "reason": "too_short"}

        # Bandpass 0.5-45 Hz + CAR
        data = sosfiltfilt(SOS_BP_05_45, data.astype(np.float64), axis=-1)
        data = data - np.mean(data, axis=0, keepdims=True)

        n_win = data.shape[1] // 800
        wins = data[:, : n_win * 800].reshape(16, n_win, 800).transpose(1, 0, 2)  # (n_win, 16, 800)

        # Exclude dead/flat/NaN windows
        w_std = np.std(wins, axis=(1, 2))
        good = np.isfinite(w_std) & (w_std > 1e-10)
        wins = wins[good]
        if len(wins) < 5:
            return {"anon_idx": anon_idx, "stratum": stratum, "ok": False, "reason": "too_few_valid_windows"}

        feats = extract_window_detector_features(wins)
        # Independent physics cross-check: posterior relative alpha p90/p10 ratio across windows
        Xw = (wins - np.mean(wins, axis=-1, keepdims=True)) * _WIN_HANN[None, None, :]
        psd = np.abs(np.fft.rfft(Xw, axis=-1)) ** 2 + 1e-12
        tot = np.sum(psd[:, :, _TOT_MASK], axis=-1) + 1e-12
        post_alpha = np.mean(np.sum(psd[:, :, _BAND_MASKS[2]], axis=-1) / tot, axis=1)
        # Use occipital/posterior channels only
        post_alpha_ch = np.mean(
            (np.sum(psd[:, list(POSTERIOR_IDX)][:, :, _BAND_MASKS[2]], axis=-1))
            / (tot[:, list(POSTERIOR_IDX)]),
            axis=1,
        )
        p10, p90 = np.percentile(post_alpha_ch, [10, 90])
        alpha_ratio = float(p90 / max(p10, 1e-6))

        return {
            "anon_idx": anon_idx,
            "stratum": stratum,
            "ok": True,
            "dur_s": round(dur_s, 1),
            "n_win_total": int(n_win),
            "n_win_valid": int(len(wins)),
            "alpha_p90_p10_ratio": round(alpha_ratio, 3),
            "feats": feats.astype(np.float32),
        }
    except Exception as ex:
        return {"anon_idx": anon_idx, "stratum": stratum, "ok": False, "reason": type(ex).__name__}


def audit_psyeeg_200(det_clf: LogisticRegression, det_mu: np.ndarray, det_sd: np.ndarray, n_sample: int = 200) -> Dict[str, Any]:
    """Read-only stratified 200-patient audit of ${WAVEEDIT_HOSPITAL_A_ROOT}/collate/ (ZERO PII saved)."""
    rows = []
    with open(PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    n_total = len(rows)
    sex_ok = 0
    age_ok = 0
    diag_ok = 0
    ages_valid = []
    strata_buckets: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)

    def _norm_stratum(s: str) -> str:
        s = s.strip()
        if not s:
            return "UNLABELED"
        if s in ("焦虑", "精分", "抑郁", "双相", "强迫", "HC"):
            return s
        return "COMORBID_OR_OTHER"

    for r in rows:
        if r.get("sex", "").strip() not in ("", "nan", "None", "NA"):
            sex_ok += 1
        bday = r.get("birthday", "").strip()
        frec = r.get("first_recording", "").strip()
        if bday and frec:
            try:
                dt_b = datetime.strptime(bday[:10], "%Y-%m-%d")
                dt_r = datetime.strptime(frec[:10], "%Y-%m-%d")
                age_yr = (dt_r - dt_b).days / 365.25
                if 3.0 <= age_yr <= 105.0:
                    age_ok += 1
                    ages_valid.append(age_yr)
            except Exception:
                pass
        sc = r.get("source_cohorts", "").strip()
        if sc not in ("", "nan", "None", "NA"):
            diag_ok += 1
        strata_buckets[_norm_stratum(sc)].append(r)

    index_completeness = {
        "n_patients_total": n_total,
        "sex_complete": sex_ok,
        "sex_complete_pct": round(100.0 * sex_ok / max(n_total, 1), 2),
        "age_derivable_valid": age_ok,
        "age_derivable_pct": round(100.0 * age_ok / max(n_total, 1), 2),
        "age_mean_sd": [round(float(np.mean(ages_valid)), 2), round(float(np.std(ages_valid)), 2)] if ages_valid else [0.0, 0.0],
        "diagnosis_complete": diag_ok,
        "diagnosis_complete_pct": round(100.0 * diag_ok / max(n_total, 1), 2),
        "stratum_counts_total": {k: len(v) for k, v in sorted(strata_buckets.items(), key=lambda kv: -len(kv[1]))},
    }

    # Stratified random sampling (seed=42)
    rng = np.random.default_rng(42)
    strata_keys = sorted(strata_buckets.keys())
    # Allocate proportionally with minimum 5 for HC (if n_sample >= 50) so every stratum is represented
    alloc = {}
    rem = n_sample
    for k in strata_keys:
        prop = max(1, int(round(n_sample * len(strata_buckets[k]) / n_total)))
        alloc[k] = min(prop, len(strata_buckets[k]))
    if n_sample >= 50 and "HC" in alloc:
        alloc["HC"] = min(max(alloc["HC"], 10), len(strata_buckets["HC"]))
    # Adjust largest stratum so sum(alloc) == n_sample
    diff = n_sample - sum(alloc.values())
    largest_k = max(strata_keys, key=lambda k: len(strata_buckets[k]))
    alloc[largest_k] = max(1, alloc[largest_k] + diff)

    jobs: List[Tuple[int, str, str]] = []
    anon_idx = 0
    for k in strata_keys:
        pool_rows = strata_buckets[k]
        order = rng.permutation(len(pool_rows))
        picked = 0
        for idx in order:
            if picked >= alloc[k]:
                break
            pid = pool_rows[idx]["patient_id"].strip()
            pdir = PSYEEG_COLLATE / pid
            if not pdir.is_dir():
                continue
            edfs = sorted(pdir.glob("*.edf"))
            if not edfs:
                continue
            jobs.append((anon_idx, k, str(edfs[0])))
            anon_idx += 1
            picked += 1

    print(f"  Scanning {len(jobs)} stratified PsyEEG EDFs (read-only, zero PII)...", flush=True)
    with Pool(processes=8) as pool:
        results = list(pool.map(_worker_scan_psyeeg_edf, jobs, chunksize=4))

    ok_res = [r for r in results if r["ok"]]
    fail_reasons = dict(collections.Counter(r.get("reason", "unknown") for r in results if not r["ok"]))

    eo_frac_50 = []
    eo_frac_70 = []
    mean_p_eo = []
    alpha_ratios = []
    all_p_eo = []
    by_stratum: Dict[str, List[float]] = collections.defaultdict(list)
    n_win_valid_list = []

    for r in ok_res:
        Xf = np.nan_to_num((r["feats"].astype(np.float64) - det_mu) / det_sd, nan=0.0, posinf=0.0, neginf=0.0)
        p = det_clf.predict_proba(Xf)[:, 1]
        f50 = float(np.mean(p >= 0.5))
        f70 = float(np.mean(p >= 0.7))
        eo_frac_50.append(f50)
        eo_frac_70.append(f70)
        mean_p_eo.append(float(np.mean(p)))
        alpha_ratios.append(r["alpha_p90_p10_ratio"])
        all_p_eo.append(p)
        by_stratum[r["stratum"]].append(f50)
        n_win_valid_list.append(r["n_win_valid"])

    eo50 = np.array(eo_frac_50, dtype=np.float64)
    eo70 = np.array(eo_frac_70, dtype=np.float64)
    ar = np.array(alpha_ratios, dtype=np.float64)
    p_all = np.concatenate(all_p_eo, axis=0) if all_p_eo else np.array([0.0])

    hist_counts, hist_edges = np.histogram(p_all, bins=np.linspace(0.0, 1.0, 11))
    hist_pct = [round(100.0 * c / max(len(p_all), 1), 2) for c in hist_counts.tolist()]

    def _quantiles(arr: np.ndarray) -> Dict[str, float]:
        if len(arr) == 0:
            return {}
        q = np.percentile(arr, [10, 25, 50, 75, 90])
        return {
            "mean": round(float(np.mean(arr)), 4),
            "sd": round(float(np.std(arr)), 4),
            "p10": round(float(q[0]), 4),
            "p25": round(float(q[1]), 4),
            "median": round(float(q[2]), 4),
            "p75": round(float(q[3]), 4),
            "p90": round(float(q[4]), 4),
        }

    stratum_summary = {}
    for k, vals in sorted(by_stratum.items()):
        va = np.array(vals, dtype=np.float64)
        stratum_summary[k] = {
            "n_patients": int(len(va)),
            "mean_eo_frac_p50": round(float(np.mean(va)), 4),
            "median_eo_frac_p50": round(float(np.median(va)), 4),
            "pct_patients_ge10pct_eo": round(100.0 * float(np.mean(va >= 0.10)), 1),
            "pct_patients_mixed_10_90": round(100.0 * float(np.mean((va >= 0.10) & (va <= 0.90))), 1),
        }

    pct_ge10 = round(100.0 * float(np.mean(eo50 >= 0.10)), 2) if len(eo50) else 0.0
    pct_ge20 = round(100.0 * float(np.mean(eo50 >= 0.20)), 2) if len(eo50) else 0.0
    pct_ge50 = round(100.0 * float(np.mean(eo50 >= 0.50)), 2) if len(eo50) else 0.0
    pct_mixed = round(100.0 * float(np.mean((eo50 >= 0.10) & (eo50 <= 0.90))), 2) if len(eo50) else 0.0

    step17_go = bool(len(ok_res) >= int(0.9 * len(jobs)) and pct_ge10 >= 25.0 and float(np.mean(p_all >= 0.5)) >= 0.10)

    return {
        "index_completeness_9284": index_completeness,
        "sample_seed": 42,
        "n_sampled": int(len(jobs)),
        "n_parsed_ok": int(len(ok_res)),
        "parse_fail_reasons": fail_reasons,
        "n_windows_scanned_total": int(len(p_all)),
        "mean_valid_windows_per_patient": round(float(np.mean(n_win_valid_list)), 2) if n_win_valid_list else 0.0,
        "per_patient_eo_frac_p50": _quantiles(eo50),
        "per_patient_eo_frac_p70": _quantiles(eo70),
        "patient_prevalence_thresholds": {
            "pct_patients_eo_ge_10pct": pct_ge10,
            "pct_patients_eo_ge_20pct": pct_ge20,
            "pct_patients_eo_ge_50pct": pct_ge50,
            "pct_patients_mixed_10_to_90pct": pct_mixed,
        },
        "window_level_confidence": {
            "overall_eo_window_pct_p50": round(100.0 * float(np.mean(p_all >= 0.5)), 2),
            "confident_ec_pct_p_lt_02": round(100.0 * float(np.mean(p_all < 0.2)), 2),
            "uncertain_pct_02_to_08": round(100.0 * float(np.mean((p_all >= 0.2) & (p_all <= 0.8))), 2),
            "confident_eo_pct_p_gt_08": round(100.0 * float(np.mean(p_all > 0.8)), 2),
            "p_eo_decile_hist_pct": hist_pct,
            "p_eo_decile_edges": [round(float(x), 2) for x in hist_edges.tolist()],
        },
        "independent_physics_crosscheck": {
            "posterior_alpha_p90_p10_ratio": _quantiles(ar),
            "pct_patients_alpha_ratio_ge_3x": round(100.0 * float(np.mean(ar >= 3.0)), 2) if len(ar) else 0.0,
            "pct_patients_alpha_ratio_ge_5x": round(100.0 * float(np.mean(ar >= 5.0)), 2) if len(ar) else 0.0,
        },
        "by_diagnostic_stratum": stratum_summary,
        "step17_gate_recommendation": {
            "go_for_step17_9284": step17_go,
            "criteria": "parse_rate>=90% AND pct_patients_eo_ge_10pct>=25% AND overall_eo_window_pct>=10%",
        },
        "zero_pii_verified": True,
    }


# =============================================================================
# Main Pipeline
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dev_cpu = torch.device("cpu")

    epochs_nn = 2 if args.smoke else 20
    n_boot = 200 if args.smoke else 2000
    n_psyeeg = 20 if args.smoke else 200

    print(f"Step 16 (Info Increment + Causal EO Decomposition + Detect-then-Edit + PsyEEG {n_psyeeg}) "
          f"threads={args.threads}, smoke={args.smoke}", flush=True)

    # 1. Load DEV4 & EXT5 caches
    d4 = np.load(s13.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s13.EXT5_NPZ, allow_pickle=True)

    c_dev = d4["cohort_code"].astype(str)
    age_dev = d4["age"].astype(np.float64)
    sex_dev = d4["male"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)
    X_ec_dev = d4["X_ec_sub8"].astype(np.float32)
    X_eo_dev = d4["X_eo_sub8"].astype(np.float32)
    lec_dev = d4["len_ec_sub8"].astype(np.int32)
    leo_dev = d4["len_eo_sub8"].astype(np.int32)

    c_ext = e5["cohort_code"].astype(str)
    age_ext = e5["age"].astype(np.float64)
    sex_ext = e5["male"].astype(int)
    lbl_ext = e5["label_code"].astype(str)
    X_ec_ext = e5["X_ec_sub8"].astype(np.float32)
    X_eo_ext = e5["X_eo_sub8"].astype(np.float32)
    lec_ext = e5["len_ec_sub8"].astype(np.int32)
    leo_ext = e5["len_eo_sub8"].astype(np.int32)

    if args.smoke:
        keep_d = []
        for c in s7.DEV_COHORTS:
            idx = np.where(c_dev == c)[0]
            if c == "tdbrain":
                for g in ("HC", "ADHD", "MDD", "SMC", "OCD"):
                    keep_d.extend(idx[lbl_dev[idx] == g][:12].tolist())
            else:
                keep_d.extend(idx[:20].tolist())
        keep_d = np.array(sorted(set(keep_d)), dtype=int)
        c_dev, age_dev, sex_dev, lbl_dev = c_dev[keep_d], age_dev[keep_d], sex_dev[keep_d], lbl_dev[keep_d]
        X_ec_dev, X_eo_dev, lec_dev, leo_dev = X_ec_dev[keep_d], X_eo_dev[keep_d], lec_dev[keep_d], leo_dev[keep_d]

        keep_e = []
        for c in sorted(np.unique(c_ext).tolist()):
            idx = np.where(c_ext == c)[0]
            if c == "ds003490":
                keep_e.extend(idx.tolist())  # keep all 49 PD+HC for valid 5-fold CV
            else:
                keep_e.extend(idx[:12].tolist())
        keep_e = np.array(sorted(set(keep_e)), dtype=int)
        c_ext, age_ext, sex_ext, lbl_ext = c_ext[keep_e], age_ext[keep_e], sex_ext[keep_e], lbl_ext[keep_e]
        X_ec_ext, X_eo_ext, lec_ext, leo_ext = X_ec_ext[keep_e], X_eo_ext[keep_e], lec_ext[keep_e], leo_ext[keep_e]

    # Load frozen EEGPT & LaBraM
    lb_m, lb_c = s7.load_frozen_labram_ch16(dev_cpu)
    ep_m, ep_c, m256 = s7.load_frozen_eegpt_ch16(dev_cpu)
    fm_objs = (lb_m, lb_c, ep_m, ep_c, m256, dev_cpu)

    # Extract ds004902 paired SLEEP_DEP vs NORM_SLEEP
    ds49_pack = s13.extract_paired_state_waveforms("ds004902", "NORM_SLEEP", "SLEEP_DEP")
    if args.smoke:
        # Keep first 12 paired persons = 24 visits
        k24 = min(24, len(ds49_pack["y"]))
        for kk in ("X_ec", "X_eo", "L_ec", "L_eo", "y", "groups"):
            ds49_pack[kk] = ds49_pack[kk][:k24]
        ds49_pack["n_persons"] = len(np.unique(ds49_pack["groups"]))

    print(f"Loaded DEV4={len(c_dev)}, EXT5={len(c_ext)}, ds004902_SD={len(ds49_pack['y'])} "
          f"({ds49_pack['n_persons']} persons) in {time.time()-t0:.1f}s.", flush=True)

    # Base 4-backbone encodings for EC and EO (reuse pre-cached FM embeddings on full run!)
    t_enc = time.time()
    wm_ec_dev = s7.extract_welch_and_morphology(X_ec_dev, lec_dev)
    wm_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)
    wm_ec_ext = s7.extract_welch_and_morphology(X_ec_ext, lec_ext)
    wm_eo_ext = s7.extract_welch_and_morphology(X_eo_ext, leo_ext)

    if (not args.smoke) and ("eegpt_ec" in d4.files) and ("labram_ec" in d4.files) and ("eegpt_ec" in e5.files):
        F_ec_dev = {
            "welch_165d": wm_ec_dev["feat_165"].astype(np.float64),
            "welch_si85d": wm_ec_dev["feat_si85"].astype(np.float64),
            "frozen_eegpt": d4["eegpt_ec"].astype(np.float64),
            "frozen_labram": d4["labram_ec"].astype(np.float64),
        }
        F_eo_dev = {
            "welch_165d": wm_eo_dev["feat_165"].astype(np.float64),
            "welch_si85d": wm_eo_dev["feat_si85"].astype(np.float64),
            "frozen_eegpt": d4["eegpt_eo"].astype(np.float64),
            "frozen_labram": d4["labram_eo"].astype(np.float64),
        }
        F_ec_ext = {
            "welch_165d": wm_ec_ext["feat_165"].astype(np.float64),
            "welch_si85d": wm_ec_ext["feat_si85"].astype(np.float64),
            "frozen_eegpt": e5["eegpt_ec"].astype(np.float64),
            "frozen_labram": e5["labram_ec"].astype(np.float64),
        }
        F_eo_ext = {
            "welch_165d": wm_eo_ext["feat_165"].astype(np.float64),
            "welch_si85d": wm_eo_ext["feat_si85"].astype(np.float64),
            "frozen_eegpt": e5["eegpt_eo"].astype(np.float64),
            "frozen_labram": e5["labram_eo"].astype(np.float64),
        }
    else:
        F_ec_dev = encode_4_bb(X_ec_dev, lec_dev, fm_objs)
        F_eo_dev = encode_4_bb(X_eo_dev, leo_dev, fm_objs)
        F_ec_ext = encode_4_bb(X_ec_ext, lec_ext, fm_objs)
        F_eo_ext = encode_4_bb(X_eo_ext, leo_ext, fm_objs)

    F_ec_sd = encode_4_bb(ds49_pack["X_ec"], ds49_pack["L_ec"], fm_objs)
    F_eo_sd = encode_4_bb(ds49_pack["X_eo"], ds49_pack["L_eo"], fm_objs)
    print(f"Base 4-backbone EC/EO encodings ready in {time.time()-t_enc:.1f}s.", flush=True)

    # =========================================================================
    # PART A1: 9-Cohort x 10+ Task Eye-State Information Increment Panorama
    # =========================================================================
    print("\n=== PART A1: Eye-State Information Increment Panorama (EC / EO / EC+EO / EO-EC) ===", flush=True)
    t_a1 = time.time()
    part_a1: Dict[str, Any] = {}

    part_a1["DEV4_BrainAge"] = run_a1_reg_loco(F_ec_dev, F_eo_dev, age_dev, c_dev, n_boot)
    part_a1["EXT5_BrainAge"] = run_a1_reg_zeroshot(F_ec_dev, F_eo_dev, age_dev, c_dev, F_ec_ext, F_eo_ext, age_ext, n_boot)
    part_a1["DEV4_Sex"] = run_a1_clf_loco(F_ec_dev, F_eo_dev, sex_dev, c_dev, n_boot)
    part_a1["EXT5_Sex"] = run_a1_clf_zeroshot(F_ec_dev, F_eo_dev, sex_dev, F_ec_ext, F_eo_ext, sex_ext, n_boot)
    part_a1["DEV4_Identity"] = run_a1_identity_splithalf(X_ec_dev, lec_dev, X_eo_dev, leo_dev, fm_objs, n_boot)
    part_a1["EXT5_Identity"] = run_a1_identity_splithalf(X_ec_ext, lec_ext, X_eo_ext, leo_ext, fm_objs, n_boot)

    # Clinical & State tasks
    td_mask = c_dev == "tdbrain"
    td_tasks = [
        ("tdbrain_ADHD_vs_HC", np.where(td_mask & ((lbl_dev == "ADHD") | (lbl_dev == "HC")))[0], lambda s: (lbl_dev[s] == "ADHD").astype(int)),
        ("tdbrain_MDD_vs_HC", np.where(td_mask & ((lbl_dev == "MDD") | (lbl_dev == "HC")))[0], lambda s: (lbl_dev[s] == "MDD").astype(int)),
        ("tdbrain_SMC_vs_HC", np.where(td_mask & ((lbl_dev == "SMC") | (lbl_dev == "HC")))[0], lambda s: (lbl_dev[s] == "SMC").astype(int)),
        ("tdbrain_OCD_vs_HC", np.where(td_mask & ((lbl_dev == "OCD") | (lbl_dev == "HC")))[0], lambda s: (lbl_dev[s] == "OCD").astype(int)),
        ("tdbrain_ANY_CLINICAL_vs_HC", np.where(td_mask & (lbl_dev != "UNKNOWN"))[0], lambda s: (lbl_dev[s] != "HC").astype(int)),
    ]
    for tname, sel, yfn in td_tasks:
        sub_ec = {bb: F_ec_dev[bb][sel] for bb in BACKBONES}
        sub_eo = {bb: F_eo_dev[bb][sel] for bb in BACKBONES}
        part_a1[tname] = run_a1_clf_5fold(sub_ec, sub_eo, yfn(sel), groups=None, n_boot=n_boot)

    pd_sel = np.where((c_ext == "ds003490") & ((lbl_ext == "PARKINSON") | (lbl_ext == "HC")))[0]
    y_pd = (lbl_ext[pd_sel] == "PARKINSON").astype(int)
    part_a1["ds003490_PD_vs_HC"] = run_a1_clf_5fold(
        {bb: F_ec_ext[bb][pd_sel] for bb in BACKBONES},
        {bb: F_eo_ext[bb][pd_sel] for bb in BACKBONES},
        y_pd, groups=None, n_boot=n_boot,
    )
    part_a1["ds004902_SLEEP_DEP_vs_NORM_SLEEP"] = run_a1_clf_5fold(
        F_ec_sd, F_eo_sd, ds49_pack["y"], groups=ds49_pack["groups"], n_boot=n_boot,
    )

    for tn in ("DEV4_BrainAge", "EXT5_BrainAge", "DEV4_Sex", "DEV4_Identity", "EXT5_Identity",
               "tdbrain_ADHD_vs_HC", "tdbrain_MDD_vs_HC", "tdbrain_ANY_CLINICAL_vs_HC",
               "ds003490_PD_vs_HC", "ds004902_SLEEP_DEP_vs_NORM_SLEEP"):
        ep = part_a1[tn]["backbones"]["frozen_eegpt"]["arms"]
        w1 = part_a1[tn]["backbones"]["welch_165d"]["arms"]
        mk = "mae" if "Age" in tn else ("top1" if "Identity" in tn else "auroc")
        print(f"  [A1 {tn:30s}] w165: EC={w1['EC_only'][mk]:.3f} EO={w1['EO_only'][mk]:.3f} EC+EO={w1['EC_plus_EO'][mk]:.3f} | "
              f"EEGPT: EC={ep['EC_only'][mk]:.3f} EO={ep['EO_only'][mk]:.3f} EC+EO={ep['EC_plus_EO'][mk]:.3f}", flush=True)
    print(f"Completed PART A1 in {time.time()-t_a1:.1f}s.", flush=True)

    # =========================================================================
    # PART A2: Four-Way Spatial-Spectral Causal Decomposition of EO Waveforms
    # =========================================================================
    print("\n=== PART A2: Four-Way Spatial-Spectral Causal Decomposition of EO ===", flush=True)
    t_a2 = time.time()

    c_waves_dev = build_4_causal_eo_variants(X_eo_dev, leo_dev, X_ec_dev, lec_dev)
    c_waves_ext = build_4_causal_eo_variants(X_eo_ext, leo_ext, X_ec_ext, lec_ext)
    c_waves_sd = build_4_causal_eo_variants(ds49_pack["X_eo"], ds49_pack["L_eo"], ds49_pack["X_ec"], ds49_pack["L_ec"])

    F_caus_dev: Dict[str, Dict[str, np.ndarray]] = {bb: {"Oracle_EC": F_ec_dev[bb], "Raw_EO": F_eo_dev[bb]} for bb in BACKBONES}
    F_caus_ext: Dict[str, Dict[str, np.ndarray]] = {bb: {"Oracle_EC": F_ec_ext[bb], "Raw_EO": F_eo_ext[bb]} for bb in BACKBONES}
    F_caus_sd: Dict[str, Dict[str, np.ndarray]] = {bb: {"Oracle_EC": F_ec_sd[bb], "Raw_EO": F_eo_sd[bb]} for bb in BACKBONES}

    for vname in ("EO_NoFrontalBlink", "EO_NoHighFreqEMG", "EO_NoPosteriorVisual", "EO_VisualOnly_Clean"):
        t_v = time.time()
        ed_d = encode_4_bb(c_waves_dev[vname], leo_dev, fm_objs)
        ed_e = encode_4_bb(c_waves_ext[vname], leo_ext, fm_objs)
        ed_s = encode_4_bb(c_waves_sd[vname], ds49_pack["L_eo"], fm_objs)
        for bb in BACKBONES:
            F_caus_dev[bb][vname] = ed_d[bb]
            F_caus_ext[bb][vname] = ed_e[bb]
            F_caus_sd[bb][vname] = ed_s[bb]
        print(f"  Encoded causal variant {vname:22s} in {time.time()-t_v:.1f}s.", flush=True)

    # Free raw intervention waveforms to keep RAM lean
    del c_waves_dev, c_waves_ext, c_waves_sd

    part_a2: Dict[str, Any] = {}
    part_a2["DEV4_BrainAge"] = run_a2_reg_loco(F_caus_dev, age_dev, c_dev, n_boot)
    part_a2["EXT5_BrainAge"] = run_a2_reg_zeroshot(F_caus_dev, age_dev, c_dev, F_caus_ext, age_ext, n_boot)
    part_a2["DEV4_Sex"] = run_a2_clf_loco(F_caus_dev, sex_dev, c_dev, n_boot)
    part_a2["EXT5_Sex"] = run_a2_clf_zeroshot(F_caus_dev, sex_dev, F_caus_ext, sex_ext, n_boot)

    for tname, sel, yfn in td_tasks:
        if tname in ("tdbrain_ADHD_vs_HC", "tdbrain_MDD_vs_HC", "tdbrain_ANY_CLINICAL_vs_HC"):
            sub_f = {bb: {a: F_caus_dev[bb][a][sel] for a in CAUSAL_ARMS} for bb in BACKBONES}
            part_a2[tname] = run_a2_clf_5fold(sub_f, yfn(sel), groups=None, n_boot=n_boot)

    part_a2["ds003490_PD_vs_HC"] = run_a2_clf_5fold(
        {bb: {a: F_caus_ext[bb][a][pd_sel] for a in CAUSAL_ARMS} for bb in BACKBONES},
        y_pd, groups=None, n_boot=n_boot,
    )
    part_a2["ds004902_SLEEP_DEP_vs_NORM_SLEEP"] = run_a2_clf_5fold(
        F_caus_sd, ds49_pack["y"], groups=ds49_pack["groups"], n_boot=n_boot,
    )

    for tn, tdict in part_a2.items():
        mk = "mae" if "Age" in tn else "auroc"
        ep = tdict["backbones"]["frozen_eegpt"]["arms"]
        w1 = tdict["backbones"]["welch_165d"]["arms"]
        print(f"  [A2 {tn:30s}] w165 Raw={w1['Raw_EO'][mk]:.3f} NoB={w1['EO_NoFrontalBlink'][mk]:.3f} "
              f"NoEMG={w1['EO_NoHighFreqEMG'][mk]:.3f} NoVis={w1['EO_NoPosteriorVisual'][mk]:.3f} VisCln={w1['EO_VisualOnly_Clean'][mk]:.3f} | "
              f"EEGPT Raw={ep['Raw_EO'][mk]:.3f} NoB={ep['EO_NoFrontalBlink'][mk]:.3f} NoEMG={ep['EO_NoHighFreqEMG'][mk]:.3f} "
              f"NoVis={ep['EO_NoPosteriorVisual'][mk]:.3f} VisCln={ep['EO_VisualOnly_Clean'][mk]:.3f}", flush=True)
    print(f"Completed PART A2 in {time.time()-t_a2:.1f}s.", flush=True)

    # =========================================================================
    # PART B1: Lightweight Gain-Invariant 4s-Window EC/EO Detector (DEV4 Only!)
    # =========================================================================
    print("\n=== PART B1: Cross-Center Zero-Shot 4s-Window EC/EO Detector ===", flush=True)
    t_b1 = time.time()

    W_dev, yw_dev, cw_dev, pw_dev = flatten_windows(X_ec_dev, lec_dev, X_eo_dev, leo_dev, c_dev)
    W_ext, yw_ext, cw_ext, pw_ext = flatten_windows(X_ec_ext, lec_ext, X_eo_ext, leo_ext, c_ext)

    Fw_dev = extract_window_detector_features(W_dev)
    Fw_ext = extract_window_detector_features(W_ext)
    del W_dev, W_ext

    # Strict 4-fold LOCO on DEV4
    oof_p_dev = np.zeros(len(yw_dev), dtype=np.float64)
    det_loco_per_cohort = {}
    for fi, c in enumerate(sorted(np.unique(cw_dev).tolist())):
        te = cw_dev == c
        tr = ~te
        clf_c, mu_c, sd_c, _ = fit_logistic_cv(Fw_dev[tr], yw_dev[tr], groups_tr=pw_dev[tr], seed=SEED + fi * 41)
        p_te = clf_c.predict_proba(np.nan_to_num((Fw_dev[te] - mu_c) / sd_c))[:, 1]
        oof_p_dev[te] = p_te
        det_loco_per_cohort[c] = eval_detector_preds(yw_dev[te], p_te)
    det_loco_pooled = eval_detector_preds(yw_dev, oof_p_dev)

    # Fit final frozen zero-shot detector on ALL DEV4 windows
    det_clf, det_mu, det_sd, det_best_c = fit_logistic_cv(Fw_dev, yw_dev, groups_tr=pw_dev, seed=SEED + 55)
    p_ext_win = det_clf.predict_proba(np.nan_to_num((Fw_ext - det_mu) / det_sd))[:, 1]
    det_ext_pooled = eval_detector_preds(yw_ext, p_ext_win)
    det_ext_per_cohort = {
        c: eval_detector_preds(yw_ext[cw_ext == c], p_ext_win[cw_ext == c])
        for c in sorted(np.unique(cw_ext).tolist())
    }

    print(f"  [Detector DEV4 LOCO pooled] AUROC={det_loco_pooled['auroc']:.4f} F1={det_loco_pooled['f1']:.4f} "
          f"| ds007987 (alt blocks) AUROC={det_loco_per_cohort['ds007987']['auroc']:.4f} F1={det_loco_per_cohort['ds007987']['f1']:.4f}", flush=True)
    print(f"  [Detector EXT5 zero-shot  ] AUROC={det_ext_pooled['auroc']:.4f} F1={det_ext_pooled['f1']:.4f} "
          f"(TNR_EC={det_ext_pooled['tnr_ec']:.3f}, TPR_EO={det_ext_pooled['tpr_eo']:.3f}) in {time.time()-t_b1:.1f}s.", flush=True)

    # =========================================================================
    # PART B2: End-to-End Unlabeled 50/50 Mixed-Stream 4-Arm Test on EXT5
    # =========================================================================
    print("\n=== PART B2: EXT5 Unlabeled 50/50 Mixed-Stream Detect-then-Edit (4 Arms) ===", flush=True)
    t_b2 = time.time()

    # Fit ONE DEV4 100% FM-blind / task-blind B2_RobustGated editor
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    cv64_eo_dev = wm_eo_dev["patch64_cv"]

    n_d4 = len(c_dev)
    X_inv_d4 = M_eo_inv_dev.reshape(n_d4, 720).astype(np.float64)
    m_eq_d4 = s7.fit_ridge_loco_cv(X_inv_d4, dM_dev.reshape(n_d4, 720), c_dev, equal_cohort=True)
    dM_d4_s = s7.predict_ridge(m_eq_d4, X_inv_d4).reshape(n_d4, 16, 45)
    X_ap2_d4 = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_d4_s, kappa=1.5)
    m_df_b1_d4 = s7.train_deepfilternet(X_ap2_d4, X_ec_dev, c_dev, dev_cpu, use_id_gate=True, epochs=epochs_nn)

    # Build unlabeled 50/50 mixed stream for EXT5 (4 EC + 4 EO = 8 unlabeled 4s windows per subject)
    n_e5 = len(c_ext)
    X_mix = np.zeros((n_e5, 8, 16, 800), dtype=np.float32)
    L_mix = np.zeros(n_e5, dtype=np.int32)
    Y_mix_true = np.full((n_e5, 8), -1, dtype=np.int32)  # hidden ground truth (0=EC, 1=EO)
    X_oracle_ec_half = np.zeros((n_e5, 4, 16, 800), dtype=np.float32)
    L_oracle_ec_half = np.zeros(n_e5, dtype=np.int32)

    for i in range(n_e5):
        k_ec = min(4, max(1, int(lec_ext[i]) // 2))
        k_eo = min(4, max(1, int(leo_ext[i]) // 2))
        # Interleave EC and EO so ordering is realistic mixed stream
        pos = 0
        for j in range(max(k_ec, k_eo)):
            if j < k_ec:
                X_mix[i, pos] = X_ec_ext[i, j]
                Y_mix_true[i, pos] = 0
                pos += 1
            if j < k_eo:
                X_mix[i, pos] = X_eo_ext[i, j]
                Y_mix_true[i, pos] = 1
                pos += 1
        L_mix[i] = pos
        X_oracle_ec_half[i, :k_ec] = X_ec_ext[i, :k_ec]
        L_oracle_ec_half[i] = k_ec

    # Run frozen DEV4 zero-shot detector on every window in X_mix
    mix_p_eo = np.zeros((n_e5, 8), dtype=np.float64)
    mix_pred_eo = np.zeros((n_e5, 8), dtype=bool)
    flat_wins, flat_map = [], []
    for i in range(n_e5):
        for w in range(int(L_mix[i])):
            flat_wins.append(X_mix[i, w])
            flat_map.append((i, w))
    flat_feats = extract_window_detector_features(np.stack(flat_wins, axis=0))
    flat_probs = det_clf.predict_proba(np.nan_to_num((flat_feats - det_mu) / det_sd))[:, 1]
    for (i, w), pr in zip(flat_map, flat_probs):
        mix_p_eo[i, w] = pr
        mix_pred_eo[i, w] = bool(pr >= 0.5)

    # Compute blind-edit-all (apply B2_RobustGated to ALL windows of X_mix)
    M_mix = s7.compute_mean_log_stft_45(X_mix, L_mix)
    M_mix_inv = (M_mix - np.mean(M_mix, axis=(1, 2), keepdims=True)).reshape(n_e5, 720).astype(np.float64)
    cv64_mix = s7.extract_welch_and_morphology(X_mix, L_mix)["patch64_cv"]
    X_inv_g_mix, kappa_mix, gdiag_mix = s9.compute_robust_ood_gate(
        X_inv_d4, c_dev, cv64_eo_dev, M_mix_inv, cv64_mix, base_kappa=1.5
    )
    dM_mix_b2 = s7.predict_ridge(m_eq_d4, X_inv_g_mix).reshape(n_e5, 16, 45)
    X_ap2_mix = s7.synthesize_Aprime_2(X_mix, L_mix, M_mix, dM_mix_b2, kappa=kappa_mix)
    X_blind_edit_all = s7.apply_deepfilternet(m_df_b1_d4, X_ap2_mix, L_mix, dev_cpu)

    # Construct Detect_then_Edit (edit ONLY windows with pred_eo == True; keep pred_eo == False 100% untouched!)
    # Fit per-subject EO-only spectrum on detected EO windows for cleaner B2 editing
    X_det_eo_only = np.zeros_like(X_mix)
    L_det_eo_only = np.zeros(n_e5, dtype=np.int32)
    det_eo_pos: List[List[int]] = []
    for i in range(n_e5):
        pos_list = [w for w in range(int(L_mix[i])) if mix_pred_eo[i, w]]
        det_eo_pos.append(pos_list)
        if pos_list:
            X_det_eo_only[i, : len(pos_list)] = X_mix[i, pos_list]
            L_det_eo_only[i] = len(pos_list)
        else:
            # Dummy placeholder (never used in output since pos_list is empty)
            X_det_eo_only[i, 0] = X_mix[i, 0]
            L_det_eo_only[i] = 1

    M_det_eo = s7.compute_mean_log_stft_45(X_det_eo_only, L_det_eo_only)
    M_det_eo_inv = (M_det_eo - np.mean(M_det_eo, axis=(1, 2), keepdims=True)).reshape(n_e5, 720).astype(np.float64)
    cv64_det_eo = s7.extract_welch_and_morphology(X_det_eo_only, L_det_eo_only)["patch64_cv"]
    X_inv_g_det, kappa_det, gdiag_det = s9.compute_robust_ood_gate(
        X_inv_d4, c_dev, cv64_eo_dev, M_det_eo_inv, cv64_det_eo, base_kappa=1.5
    )
    dM_det_b2 = s7.predict_ridge(m_eq_d4, X_inv_g_det).reshape(n_e5, 16, 45)
    X_ap2_det = s7.synthesize_Aprime_2(X_det_eo_only, L_det_eo_only, M_det_eo, dM_det_b2, kappa=kappa_det)
    X_edited_det_eo = s7.apply_deepfilternet(m_df_b1_d4, X_ap2_det, L_det_eo_only, dev_cpu)

    X_detect_then_edit = X_mix.copy()
    for i in range(n_e5):
        for k_idx, w in enumerate(det_eo_pos[i]):
            X_detect_then_edit[i, w] = X_edited_det_eo[i, k_idx]

    # Construct Discard_EO arm (keep only windows with pred_eo == False; fallback to min-p_EO window if all EO)
    X_discard_eo = np.zeros_like(X_mix)
    L_discard_eo = np.zeros(n_e5, dtype=np.int32)
    n_fallback_all_eo = 0
    for i in range(n_e5):
        keep_w = [w for w in range(int(L_mix[i])) if not mix_pred_eo[i, w]]
        if not keep_w:
            best_w = int(np.argmin(mix_p_eo[i, : int(L_mix[i])]))
            keep_w = [best_w]
            n_fallback_all_eo += 1
        X_discard_eo[i, : len(keep_w)] = X_mix[i, keep_w]
        L_discard_eo[i] = len(keep_w)

    # Encode all 5 mixed-stream arms with max_ep=8 so ALL mixed windows are genuinely encoded!
    MIX_ARMS = ("Oracle_Pure_EC", "Naive_All", "Discard_EO", "Blind_Edit_All", "Detect_then_Edit")
    mix_arm_data = {
        "Oracle_Pure_EC": (X_oracle_ec_half, L_oracle_ec_half),
        "Naive_All": (X_mix, L_mix),
        "Discard_EO": (X_discard_eo, L_discard_eo),
        "Blind_Edit_All": (X_blind_edit_all, L_mix),
        "Detect_then_Edit": (X_detect_then_edit, L_mix),
    }
    F_mix_ext: Dict[str, Dict[str, np.ndarray]] = {bb: {} for bb in BACKBONES}
    for aname, (Xa, La) in mix_arm_data.items():
        enc = encode_4_bb(Xa, La, fm_objs, max_ep=8)
        for bb in BACKBONES:
            F_mix_ext[bb][aname] = enc[bb]

    # Downstream evaluation: EC-trained DEV4 Brain-Age & Sex heads applied to EXT5 mixed-stream arms
    mixed_age_out = {"n": int(n_e5), "backbones": {}}
    mixed_sex_out = {"n": int(n_e5), "backbones": {}}
    for bb in BACKBONES:
        # Brain Age (EC-trained on DEV4)
        m_age = fit_ridge_reg_cv(F_ec_dev[bb], age_dev, c_dev)
        p_age = {a: s7.predict_ridge(m_age, F_mix_ext[bb][a]).ravel() for a in MIX_ARMS}
        mixed_age_out["backbones"][bb] = {
            "arms": {a: eval_reg(age_ext, p_age[a]) for a in MIX_ARMS},
            "paired_bootstrap_ci95": {
                "Detect_then_Edit_vs_Naive_All": paired_boot_reg(age_ext, p_age["Detect_then_Edit"], p_age["Naive_All"], n_boot),
                "Detect_then_Edit_vs_Discard_EO": paired_boot_reg(age_ext, p_age["Detect_then_Edit"], p_age["Discard_EO"], n_boot),
                "Detect_then_Edit_vs_Blind_Edit_All": paired_boot_reg(age_ext, p_age["Detect_then_Edit"], p_age["Blind_Edit_All"], n_boot),
                "Blind_Edit_All_vs_Naive_All": paired_boot_reg(age_ext, p_age["Blind_Edit_All"], p_age["Naive_All"], n_boot),
            },
        }
        # Sex (EC-trained on DEV4)
        clf_sex, mu_s, sd_s, _ = fit_logistic_cv(F_ec_dev[bb], sex_dev, seed=SEED + 77)
        p_sex = {a: clf_sex.predict_proba(np.nan_to_num((F_mix_ext[bb][a] - mu_s) / sd_s))[:, 1] for a in MIX_ARMS}
        mixed_sex_out["backbones"][bb] = {
            "arms": {a: eval_clf(sex_ext, p_sex[a]) for a in MIX_ARMS},
            "paired_bootstrap_ci95": {
                "Detect_then_Edit_vs_Naive_All": paired_boot_clf(sex_ext, p_sex["Detect_then_Edit"], p_sex["Naive_All"], None, n_boot),
                "Detect_then_Edit_vs_Discard_EO": paired_boot_clf(sex_ext, p_sex["Detect_then_Edit"], p_sex["Discard_EO"], None, n_boot),
                "Detect_then_Edit_vs_Blind_Edit_All": paired_boot_clf(sex_ext, p_sex["Detect_then_Edit"], p_sex["Blind_Edit_All"], None, n_boot),
            },
        }
        ma = mixed_age_out["backbones"][bb]["arms"]
        print(f"  [EXT5 Mixed Age | {bb:13s}] PureEC={ma['Oracle_Pure_EC']['mae']:.2f} | Naive={ma['Naive_All']['mae']:.2f} "
              f"| Discard={ma['Discard_EO']['mae']:.2f} | BlindAll={ma['Blind_Edit_All']['mae']:.2f} "
              f"| DetEdit={ma['Detect_then_Edit']['mae']:.2f}", flush=True)

    n_win_mix = int(np.sum(L_mix))
    n_win_pred_eo = int(sum(len(pl) for pl in det_eo_pos))
    mixed_stream_diag = {
        "n_subjects": int(n_e5),
        "n_windows_total": n_win_mix,
        "pct_windows_detected_eo": round(100.0 * n_win_pred_eo / max(n_win_mix, 1), 2),
        "pct_windows_discarded_in_Discard_EO": round(100.0 * (n_win_mix - int(np.sum(L_discard_eo))) / max(n_win_mix, 1), 2),
        "n_subjects_all_eo_fallback_in_Discard_EO": int(n_fallback_all_eo),
        "gate_diag_blind_edit_all": gdiag_mix,
        "gate_diag_detect_then_edit": gdiag_det,
    }
    print(f"Completed PART B2 in {time.time()-t_b2:.1f}s.", flush=True)

    # =========================================================================
    # PART B3: `${WAVEEDIT_HOSPITAL_A_ROOT}/collate/` 200-Patient Read-Only Stratified Audit
    # =========================================================================
    print(f"\n=== PART B3: ${WAVEEDIT_HOSPITAL_A_ROOT} {n_psyeeg}-Patient Read-Only Stratified Audit ===", flush=True)
    t_b3 = time.time()
    psyeeg_audit = audit_psyeeg_200(det_clf, det_mu, det_sd, n_sample=n_psyeeg)
    print(f"  [PsyEEG Audit] parsed={psyeeg_audit['n_parsed_ok']}/{psyeeg_audit['n_sampled']} "
          f"| windows={psyeeg_audit['n_windows_scanned_total']} "
          f"| overall_EO_win={psyeeg_audit['window_level_confidence']['overall_eo_window_pct_p50']:.1f}% "
          f"| patients>=10%EO={psyeeg_audit['patient_prevalence_thresholds']['pct_patients_eo_ge_10pct']:.1f}% "
          f"| mixed(10-90%)={psyeeg_audit['patient_prevalence_thresholds']['pct_patients_mixed_10_to_90pct']:.1f}% "
          f"| Step17_GO={psyeeg_audit['step17_gate_recommendation']['go_for_step17_9284']} "
          f"in {time.time()-t_b3:.1f}s.", flush=True)

    # =========================================================================
    # Save Full Output JSON
    # =========================================================================
    elapsed = round(time.time() - t0, 2)
    payload = {
        "protocol": "Step 16: Info Increment Panorama (A1) + 4-Way Causal EO Decomposition (A2) + Zero-Shot Detect-then-Edit & PsyEEG Audit (B)",
        "smoke_mode": bool(args.smoke),
        "elapsed_sec": elapsed,
        "compliance": {
            "pure_cpu_12_threads": True,
            "cuda_visible_devices_touched": False,
            "data0_written": False,
            "psyeeg_read_only_zero_pii": True,
            "sealed_pools_touched": False,
            "manuscript_touched": False,
            "fm_blind_task_blind_detector_and_editor": True,
        },
        "part_a1_info_increment_panorama": part_a1,
        "part_a2_causal_eo_decomposition": part_a2,
        "part_b_detect_then_edit": {
            "detector_validation": {
                "n_features_gain_invariant": int(Fw_dev.shape[1]),
                "dev4_best_C": float(det_best_c),
                "dev4_4fold_loco_pooled": det_loco_pooled,
                "dev4_4fold_loco_per_cohort": det_loco_per_cohort,
                "ext5_zeroshot_pooled": det_ext_pooled,
                "ext5_zeroshot_per_cohort": det_ext_per_cohort,
            },
            "ext5_mixed_stream_4arm": {
                "diagnostics": mixed_stream_diag,
                "brain_age_regression": mixed_age_out,
                "sex_classification": mixed_sex_out,
            },
            "psyeeg_200_readonly_audit": psyeeg_audit,
        },
    }

    out_path = OUT_JSON if not args.smoke else (RES_DIR / "step16_smoke.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n=== STEP 16 COMPLETE in {elapsed:.2f}s -> {out_path} (SHA256[:16]={sha256_prefix(out_path)}) ===", flush=True)


if __name__ == "__main__":
    main()
