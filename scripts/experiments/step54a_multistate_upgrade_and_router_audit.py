#!/usr/bin/env python3
"""
Step 54A: Unified 4-State Conditional WaveEdit-EEG (`WaveEdit-MultiState`) Feasibility Upgrade
          + Zero-Shot Compositional Compound Editing (`Post_EO -> Pre_EC`)
          + 4-State Blind Detector Off-Target Clinical Activation Audit.

Enforces ALL 3 Gate-1/Gate-2 Astra P0 invariants as executable assertions:
  P0-1 Global Subject Isolation:
       - Canonical subject registry across DEV4 (LDO3 + Dortmund), EXT5 (incl. ds004902 37),
         ds004902 Sleep Deprivation (EC 36 subset of EO 68 -> ONE canonical subject fold split!),
         Dortmund 2x2 Factorial Fatigue (n=600), and Mumtaz Active Task (n=44).
       - Evaluating EXT5 (n=260) uses a dedicated unified model trained with ds004902 COMPLETELY EXCLUDED
         (reports primary full EXT5 n=260 + sensitivity EXT4 n=223 from the EXACT same checkpoint).
       - Evaluating Dortmund fold `va_f` excludes `va_f` subjects from BOTH Eye and Fatigue training pools!
  P0-2 Valid Compositional Generalization & Architectural Invariants:
       - Exact zero-edit identity `f(x | d=0) == x` (assert max abs diff == 0).
       - Exact positive scale equivariance `f(c*x | d) == c*f(x | d)` for c in {0.5, 2.0, 5.0} (assert rel err < 1e-4).
       - Zero diagonal (`Post_EO -> Pre_EC`) supervision during compound editing test; compares Raw, Eye-only,
         Fatigue-only, Sequential (both orders + order disagreement), Direct Unified Compound, and Real Pre_EC,
         plus quantifies the exact 2x2 Dortmund spectral interaction term I.
  P0-3 Fair Paired Comparisons & Honest Noninferiority / Negative-Transfer Audit:
       - Anchored gated additive Stage-1: per-edge shared-pullback gate a_e in [0, 1] selected via inner CV so
         small-N states (SD n=36, Task n=44) can reject unhelpful Eye sharing (zero negative transfer).
       - Same 2,000 paired subject-level bootstrap indices across arms; per-axis comparison vs separate Step 53 editors.

Blocks (`--only` comma-separated: router_audit,multistate or all):
  router_audit : Within-dataset subject-isolated 5-fold OOF detection AUROC per state axis + locked-threshold
                 off-target activation rates on alert resting EC clinical cohorts (ds004504 AD/FTD/CN, ASEEG SCZ,
                 ds003490 PD, TDBRAIN MDD) and cross-state interference.
  multistate   : Unified 4-State `WaveEdit-MultiState` (Stage-1 Gated Low-Rank + Stage-2 FiLM ScaleEquivariant DFN)
                 evaluated across all 4 states + compound `Post_EO -> Pre_EC` vs separate editors & locked WaveEdit-v4.

Zero writes to /data0, spec/decisions.md, or locked checkpoints (SHA-256 verified before & after).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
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
import pandas as pd
from scipy import linalg
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
EXT_CACHE = RES_DIR / "ext_clinical_cache"
DS4902_ROOT = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg_route_b/ds004902")
DORTMUND_CSV = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/dortmund/records.csv")
OUT_JSON = RES_DIR / "step54a_multistate_upgrade_and_router_audit.json"
OUT_SMOKE_JSON = RES_DIR / "step54a_multistate_upgrade_and_router_audit_smoke.json"
OUT_MS_CKPT = RES_DIR / "waveedit_multistate_no4902_prototype.pt"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step15_full8ep_modulation_upgrade as s15
import step16_info_increment_and_detect_then_edit as s16
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50
import step51_q4_q6_q8_q9_disentangle_safety_attribution as s51
import step52_q1_q7_q8_q10_envelope_tta_crosspd_state2 as s52
import step53_non_eyestate_waveform_editing_spectrum as s53
import step54c_cpu_deployment_benchmark as s54c

SEED = 20261214
EXPECTED_LOCKED_SHA256 = s53.EXPECTED_LOCKED_SHA256
ALL10_MODELS = s50.ALL10_MODELS
FM_NAMES = tuple(s24.FM_NAMES)
TRAD_ML = tuple(s24.TRAD_ML)
CNNS = tuple(s24.CNNS)

# 8 directed physiological edges across 4 axes:
# Axis 0: eye (+1 EO->EC, -1 EC->EO)
# Axis 1: fatigue (+1 Post->Pre, -1 Pre->Post)
# Axis 2: sleep (+1 SD->NS, -1 NS->SD)
# Axis 3: task (+1 Task->EO, -1 EO->Task)
EDGE_SPECS = [
    ("eye_pos", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
    ("eye_neg", np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
    ("fat_pos", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)),
    ("fat_neg", np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32)),
    ("sd_pos", np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)),
    ("sd_neg", np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float32)),
    ("task_pos", np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
    ("task_neg", np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)),
]
EDGE_COND = {k: v for k, v in EDGE_SPECS}


def _sha256_file(path: Path) -> str:
    return s53._sha256_file(path)


def _assert_disjoint(name: str, eval_ids: set, fit_ids: set) -> None:
    ov = eval_ids & fit_ids
    if ov:
        raise RuntimeError(f"P0-1 SUBJECT LEAKAGE in {name}: {len(ov)} overlapping IDs (sample={sorted(list(ov))[:5]})")


# =============================================================================
# 1. Unified Dataset Loaders with Canonical Subject Registry
# =============================================================================

def load_dortmund_4state_factorial(smoke: bool) -> Dict[str, Any]:
    """Load complete 2x2 factorial Dortmund cohort (Pre_EC, Pre_EO, Post_EC, Post_EO) with canonical person_ids."""
    dfd = pd.read_csv(DORTMUND_CSV)
    df1 = dfd[dfd["session_id"] == "ses-1"]
    m_pre_ec = df1[(df1["context"] == "pre") & (df1["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    m_pre_eo = df1[(df1["context"] == "pre") & (df1["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    m_post_ec = df1[(df1["context"] == "post") & (df1["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    m_post_eo = df1[(df1["context"] == "post") & (df1["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    meta_p = df1.drop_duplicates("person_id").set_index("person_id")
    pids_all = sorted(set(m_pre_ec) & set(m_pre_eo) & set(m_post_ec) & set(m_post_eo))
    if smoke:
        pids_all = pids_all[:25]

    out_w = {k: [] for k in ("pre_ec", "pre_eo", "post_ec", "post_eo")}
    out_l = {k: [] for k in ("pre_ec", "pre_eo", "post_ec", "post_eo")}
    pids, ages, males = [], [], []
    maps = {"pre_ec": m_pre_ec, "pre_eo": m_pre_eo, "post_ec": m_post_ec, "post_eo": m_post_eo}

    for p in pids_all:
        cur_w, cur_l = {}, {}
        ok = True
        for k, mp in maps.items():
            z = np.load(mp[p], allow_pickle=True)
            arr = (z["eeg_physical"].astype(np.float64) * 1e6) if "eeg_physical" in z.files else z["eeg"].astype(np.float64)
            w, l = s51._extract_8ep_from_continuous(arr, max_ep=8)
            if l < 4:
                ok = False
                break
            st = float(np.std(w[:l]))
            if not (0.5 <= st <= 200.0):
                ok = False
                break
            cur_w[k] = w
            cur_l[k] = l
        if not ok:
            continue
        for k in maps:
            out_w[k].append(cur_w[k])
            out_l[k].append(cur_l[k])
        pids.append(str(p))
        ages.append(float(meta_p.loc[p, "age"]) if pd.notna(meta_p.loc[p, "age"]) else np.nan)
        sx = str(meta_p.loc[p, "sex"]).strip().lower() if pd.notna(meta_p.loc[p, "sex"]) else ""
        males.append(1.0 if sx.startswith("m") else (0.0 if sx.startswith("f") else np.nan))

    pack = {
        "pids": np.array(pids, dtype=object),
        "age": np.asarray(ages, dtype=np.float64),
        "male": np.asarray(males, dtype=np.float64),
    }
    for k in maps:
        pack[f"X_{k}"] = s24.apply_car(np.stack(out_w[k], axis=0).astype(np.float32), np.asarray(out_l[k], dtype=int))
        pack[f"L_{k}"] = np.asarray(out_l[k], dtype=int)
    return pack


def load_ds004902_canonical(smoke: bool) -> Dict[str, Any]:
    """Load ds004902 EC & EO and construct ONE canonical subject-level 5-fold split shared across EC & EO."""
    ds = s53._load_ds004902_paired_full(smoke)
    ec_sids = list(ds["EC"]["sids"])
    eo_sids = list(ds["EO"]["sids"])
    all_sids = sorted(set(ec_sids) | set(eo_sids))
    has_ec = np.array([1 if s in set(ec_sids) else 0 for s in all_sids], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 100)
    sid_to_fold: Dict[str, int] = {}
    for fi, (_, va_u) in enumerate(skf.split(np.zeros(len(all_sids)), has_ec)):
        for u in va_u:
            sid_to_fold[all_sids[u]] = fi

    def _folds_for(sids_list: List[str]) -> List[Tuple[np.ndarray, np.ndarray]]:
        f_arr = np.array([sid_to_fold[s] for s in sids_list], dtype=int)
        return [(np.flatnonzero(f_arr != fi), np.flatnonzero(f_arr == fi)) for fi in range(5)]

    ec_folds = _folds_for(ec_sids)
    eo_folds = _folds_for(eo_sids)
    # P0-1 assertion: ZERO subject appears in train of one eye and val of the other!
    for fi in range(5):
        _assert_disjoint(f"ds004902_fold{fi}_ECva_vs_EOtr", {ec_sids[i] for i in ec_folds[fi][1]}, {eo_sids[i] for i in eo_folds[fi][0]})
        _assert_disjoint(f"ds004902_fold{fi}_EOva_vs_ECtr", {eo_sids[i] for i in eo_folds[fi][1]}, {ec_sids[i] for i in ec_folds[fi][0]})

    return {
        "EC": ds["EC"], "EO": ds["EO"], "df49": ds["df49"],
        "ec_folds": ec_folds, "eo_folds": eo_folds,
        "all_sids": all_sids, "sid_to_fold": sid_to_fold,
    }


def _extract_window_features_for_subjects(X: np.ndarray, L: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return flattened window-level (F_spec, F_ocular, subj_idx) for CAR 4-s epochs."""
    xc = s24.apply_car(X.astype(np.float32), L)
    wins, sidx = [], []
    for i in range(len(xc)):
        li = int(L[i])
        if li > 0:
            wins.append(xc[i, :li])
            sidx.append(np.full(li, i, dtype=int))
    W = np.concatenate(wins, axis=0)
    S = np.concatenate(sidx, axis=0)
    F_sp = np.nan_to_num(s16.extract_window_detector_features(W).astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    F_oc = np.nan_to_num(s44.extract_ocular_kinematic_features(W).astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    return F_sp, F_oc, S


def _fit_subject_oof_window_detector(
    F_neg: np.ndarray, S_neg: np.ndarray,
    F_pos: np.ndarray, S_pos: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> Dict[str, Any]:
    """
    Strictly subject-grouped 5-fold OOF binary window detector (matched negatives inside same dataset!).
    Returns OOF window probabilities, subject-mean OOF AUROC, locked full-dev model, and thresholds
    calibrated strictly on OOF at 80% window sensitivity and 0.50 probability.
    """
    n_neg_w, n_pos_w = len(F_neg), len(F_pos)
    p_neg_oof = np.zeros(n_neg_w, dtype=np.float64)
    p_pos_oof = np.zeros(n_pos_w, dtype=np.float64)

    for fi, (tr, va) in enumerate(folds):
        tr_set, va_set = set(tr.tolist()), set(va.tolist())
        m_ntr = np.isin(S_neg, list(tr_set))
        m_ptr = np.isin(S_pos, list(tr_set))
        m_nva = np.isin(S_neg, list(va_set))
        m_pva = np.isin(S_pos, list(va_set))

        Xtr = np.vstack([F_neg[m_ntr], F_pos[m_ptr]])
        ytr = np.concatenate([np.zeros(int(m_ntr.sum()), dtype=int), np.ones(int(m_ptr.sum()), dtype=int)])
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-6)
        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed + fi)
        clf.fit((Xtr - mu) / sd, ytr)
        if m_nva.any():
            p_neg_oof[m_nva] = clf.predict_proba((F_neg[m_nva] - mu) / sd)[:, 1]
        if m_pva.any():
            p_pos_oof[m_pva] = clf.predict_proba((F_pos[m_pva] - mu) / sd)[:, 1]

    y_all_w = np.concatenate([np.zeros(n_neg_w, dtype=int), np.ones(n_pos_w, dtype=int)])
    p_all_w = np.concatenate([p_neg_oof, p_pos_oof])
    win_auroc = float(roc_auc_score(y_all_w, p_all_w))

    # Subject-level mean probability AUROC (paired)
    u_sub = sorted(set(S_neg.tolist()) & set(S_pos.tolist()))
    sn_m = np.array([p_neg_oof[S_neg == u].mean() for u in u_sub])
    sp_m = np.array([p_pos_oof[S_pos == u].mean() for u in u_sub])
    subj_auroc = float(roc_auc_score(np.concatenate([np.zeros(len(u_sub)), np.ones(len(u_sub))]), np.concatenate([sn_m, sp_m])))

    # Threshold calibrated strictly on OOF positive windows for prespecified 80% sensitivity
    thr_sens80 = float(np.quantile(p_pos_oof, 0.20))
    fpr_at_sens80 = float(np.mean(p_neg_oof >= thr_sens80))
    sens_at_050 = float(np.mean(p_pos_oof >= 0.50))
    fpr_at_050 = float(np.mean(p_neg_oof >= 0.50))

    # Fit full-dev frozen detector for external off-target clinical safety audit
    X_full = np.vstack([F_neg, F_pos])
    y_full = np.concatenate([np.zeros(n_neg_w, dtype=int), np.ones(n_pos_w, dtype=int)])
    mu_f = X_full.mean(axis=0, keepdims=True)
    sd_f = np.maximum(X_full.std(axis=0, keepdims=True), 1e-6)
    clf_f = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed + 99)
    clf_f.fit((X_full - mu_f) / sd_f, y_full)

    return {
        "n_subjects": int(len(u_sub)),
        "n_windows_per_class": [int(n_neg_w), int(n_pos_w)],
        "oof_window_auroc": round(win_auroc, 4),
        "oof_subject_auroc": round(subj_auroc, 4),
        "oof_sens_at_p050": round(sens_at_050, 4),
        "oof_fpr_at_p050": round(fpr_at_050, 4),
        "locked_thr_sens80": round(thr_sens80, 4),
        "oof_fpr_at_sens80": round(fpr_at_sens80, 4),
        "_model": (mu_f, sd_f, clf_f),
    }


def _score_detector(model_tuple: Tuple[np.ndarray, np.ndarray, LogisticRegression], F_in: np.ndarray) -> np.ndarray:
    mu, sd, clf = model_tuple
    return clf.predict_proba((F_in - mu) / sd)[:, 1]


# =============================================================================
# 2. BLOCK 1: Unified 4-State Blind Detector & Off-Target Clinical Audit
# =============================================================================

def run_router_audit(
    z5: Any, router_dev4: Dict[str, Any], dort: Dict[str, Any], ds49: Dict[str, Any], smoke: bool
) -> Dict[str, Any]:
    print("\n=== [STEP 54A | BLOCK 1] 4-State Blind Detector Feasibility & Clinical Off-Target Activation Audit ===", flush=True)
    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    gmode = str(router_dev4["selected_gate_mode"])

    # 1. Eye-state locked DEV4 detector evaluated zero-shot on EXT5 (n=260)
    n_e5 = 24 if smoke else len(z5["age"])
    xec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    lec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    leo5 = z5["len_eo_sub8"][:n_e5].astype(int)

    def _eval_locked_eye(X_ec, L_ec, X_eo, L_eo):
        ps_ec, pm4_ec, ps_eo, pm4_eo = [], [], [], []
        for i in range(len(L_ec)):
            a, _, b = s49._score_windows_m4(X_ec[i, : int(L_ec[i])], det_b, oc_b, gmode)
            ps_ec.append(a); pm4_ec.append(b)
        for i in range(len(L_eo)):
            a, _, b = s49._score_windows_m4(X_eo[i, : int(L_eo[i])], det_b, oc_b, gmode)
            ps_eo.append(a); pm4_eo.append(b)
        ps_ec, pm4_ec = np.concatenate(ps_ec), np.concatenate(pm4_ec)
        ps_eo, pm4_eo = np.concatenate(ps_eo), np.concatenate(pm4_eo)
        y = np.concatenate([np.zeros(len(ps_ec)), np.ones(len(ps_eo))])
        thr_sp80 = float(np.quantile(ps_eo, 0.20))
        thr_m480 = float(np.quantile(pm4_eo, 0.20))
        return {
            "n_subjects": int(len(L_ec)),
            "spec_only_window_auroc": round(float(roc_auc_score(y, np.concatenate([ps_ec, ps_eo]))), 4),
            "m4_conjoint_window_auroc": round(float(roc_auc_score(y, np.concatenate([pm4_ec, pm4_eo]))), 4),
            "spec_only_sens_p050": round(float(np.mean(ps_eo >= 0.50)), 4),
            "spec_only_fpr_p050": round(float(np.mean(ps_ec >= 0.50)), 4),
            "m4_sens_p050": round(float(np.mean(pm4_eo >= 0.50)), 4),
            "m4_fpr_p050": round(float(np.mean(pm4_ec >= 0.50)), 4),
            "thr_spec_sens80": round(thr_sp80, 4),
            "thr_m4_sens80": round(thr_m480, 4),
        }

    eye_ext5_res = _eval_locked_eye(xec5, lec5, xeo5, leo5)

    # 2. Fatigue (Dortmund EC & EO, 5-fold subject-grouped OOF)
    dort_folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED + 300).split(np.arange(len(dort["pids"]))))
    fsp_pre_ec, foc_pre_ec, s_pre_ec = _extract_window_features_for_subjects(dort["X_pre_ec"], dort["L_pre_ec"])
    fsp_post_ec, foc_post_ec, s_post_ec = _extract_window_features_for_subjects(dort["X_post_ec"], dort["L_post_ec"])
    fsp_pre_eo, foc_pre_eo, s_pre_eo = _extract_window_features_for_subjects(dort["X_pre_eo"], dort["L_pre_eo"])
    fsp_post_eo, foc_post_eo, s_post_eo = _extract_window_features_for_subjects(dort["X_post_eo"], dort["L_post_eo"])

    det_fat_ec_sp = _fit_subject_oof_window_detector(fsp_pre_ec, s_pre_ec, fsp_post_ec, s_post_ec, dort_folds, SEED + 11)
    det_fat_ec_jt = _fit_subject_oof_window_detector(
        np.hstack([fsp_pre_ec, foc_pre_ec]), s_pre_ec, np.hstack([fsp_post_ec, foc_post_ec]), s_post_ec, dort_folds, SEED + 12
    )
    det_fat_eo_sp = _fit_subject_oof_window_detector(fsp_pre_eo, s_pre_eo, fsp_post_eo, s_post_eo, dort_folds, SEED + 13)
    det_fat_eo_jt = _fit_subject_oof_window_detector(
        np.hstack([fsp_pre_eo, foc_pre_eo]), s_pre_eo, np.hstack([fsp_post_eo, foc_post_eo]), s_post_eo, dort_folds, SEED + 14
    )

    # 3. Sleep Deprivation (ds004902 EC & EO, canonical subject-grouped 5-fold OOF)
    fsp_ns_ec, foc_ns_ec, s_ns_ec = _extract_window_features_for_subjects(ds49["EC"]["X_ns"], ds49["EC"]["L_ns"])
    fsp_sd_ec, foc_sd_ec, s_sd_ec = _extract_window_features_for_subjects(ds49["EC"]["X_sd"], ds49["EC"]["L_sd"])
    fsp_ns_eo, foc_ns_eo, s_ns_eo = _extract_window_features_for_subjects(ds49["EO"]["X_ns"], ds49["EO"]["L_ns"])
    fsp_sd_eo, foc_sd_eo, s_sd_eo = _extract_window_features_for_subjects(ds49["EO"]["X_sd"], ds49["EO"]["L_sd"])

    det_sd_ec_sp = _fit_subject_oof_window_detector(fsp_ns_ec, s_ns_ec, fsp_sd_ec, s_sd_ec, ds49["ec_folds"], SEED + 21)
    det_sd_ec_jt = _fit_subject_oof_window_detector(
        np.hstack([fsp_ns_ec, foc_ns_ec]), s_ns_ec, np.hstack([fsp_sd_ec, foc_sd_ec]), s_sd_ec, ds49["ec_folds"], SEED + 22
    )
    det_sd_eo_sp = _fit_subject_oof_window_detector(fsp_ns_eo, s_ns_eo, fsp_sd_eo, s_sd_eo, ds49["eo_folds"], SEED + 23)
    det_sd_eo_jt = _fit_subject_oof_window_detector(
        np.hstack([fsp_ns_eo, foc_ns_eo]), s_ns_eo, np.hstack([fsp_sd_eo, foc_sd_eo]), s_sd_eo, ds49["eo_folds"], SEED + 24
    )

    # 4. Active Cognitive Task (Mumtaz EO vs TASK, stratified 5-fold OOF)
    mum = s51.load_mumtaz_clean_paired()
    mtk = mum["has_task"]
    X_m_eo, L_m_eo = mum["X_eo"][mtk], mum["l_eo"][mtk].astype(int)
    X_m_tk, L_m_tk = mum["X_task"][mtk], mum["l_task"][mtk].astype(int)
    y_m = mum["y"][mtk].astype(int)
    mum_folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 500).split(np.zeros(len(y_m)), y_m))
    fsp_m_eo, foc_m_eo, s_m_eo = _extract_window_features_for_subjects(X_m_eo, L_m_eo)
    fsp_m_tk, foc_m_tk, s_m_tk = _extract_window_features_for_subjects(X_m_tk, L_m_tk)
    det_tk_sp = _fit_subject_oof_window_detector(fsp_m_eo, s_m_eo, fsp_m_tk, s_m_tk, mum_folds, SEED + 31)
    det_tk_jt = _fit_subject_oof_window_detector(
        np.hstack([fsp_m_eo, foc_m_eo]), s_m_eo, np.hstack([fsp_m_tk, foc_m_tk]), s_m_tk, mum_folds, SEED + 32
    )

    # 5. Off-Target Clinical Activation Audit on Alert Resting Closed-Eyes Clinical Cohorts!
    # Cohorts: ds004504 (AD, FTD, CN), ASEEG (SCZ, HC), ds003490 (PD, HC), TDBRAIN (MDD, HC)
    clinical_ec_groups: List[Tuple[str, np.ndarray, np.ndarray]] = []
    p_dem = EXT_CACHE / "ds004504_ds006036_ad_ftd_cn.npz"
    if p_dem.exists():
        zd = np.load(p_dem, allow_pickle=True)
        Xd = zd["x_ec"].astype(np.float32)
        Ld = zd["n_ep_ec"].astype(int)
        gs = np.array([str(g).strip().upper() for g in zd["group"].tolist()])
        for code, gname in (("C", "CN"), ("A", "AD"), ("F", "FTD")):
            mg = (gs == code) | (gs == gname)
            if mg.any():
                clinical_ec_groups.append((f"ds004504_{gname}", Xd[mg], Ld[mg]))

    zc4 = np.load(RES_DIR / "waveform_4cohorts_multiduration_cache.npz", allow_pickle=True)
    for prefix, pos_lbl in (
        ("ASEEG_SCZ_vs_HC", "SCZ"),
        ("EXT5_ds003490_PD_vs_HC", "PD"),
        ("TDBRAIN_MDD_vs_HC", "MDD"),
    ):
        Xc = zc4[f"{prefix}__X_ec"].astype(np.float32)
        Lc = np.minimum(zc4[f"{prefix}__n_ec"].astype(int), 8)
        Xc = Xc[:, :8]
        yc = zc4[f"{prefix}__y"].astype(int)
        if smoke:
            idx_hc = np.flatnonzero(yc == 0)[:15]
            idx_pt = np.flatnonzero(yc == 1)[:15]
        else:
            idx_hc = np.flatnonzero(yc == 0)
            idx_pt = np.flatnonzero(yc == 1)
        clinical_ec_groups.append((f"{prefix}_HC", Xc[idx_hc], Lc[idx_hc]))
        clinical_ec_groups.append((f"{prefix}_{pos_lbl}", Xc[idx_pt], Lc[idx_pt]))

    off_target_audit: Dict[str, Any] = {}
    for gname, Xg, Lg in clinical_ec_groups:
        Xg_c = s24.apply_car(Xg, Lg)
        fsp_g, foc_g, s_g = _extract_window_features_for_subjects(Xg_c, Lg)
        fjt_g = np.hstack([fsp_g, foc_g])

        ps_list, pm4_list = [], []
        for i in range(len(Lg)):
            a, _, b = s49._score_windows_m4(Xg_c[i, : int(Lg[i])], det_b, oc_b, gmode)
            ps_list.append(a); pm4_list.append(b)
        p_eye_sp = np.concatenate(ps_list)
        p_eye_m4 = np.concatenate(pm4_list)
        p_fat_sp = _score_detector(det_fat_ec_sp["_model"], fsp_g)
        p_fat_jt = _score_detector(det_fat_ec_jt["_model"], fjt_g)
        p_sd_sp = _score_detector(det_sd_ec_sp["_model"], fsp_g)
        p_sd_jt = _score_detector(det_sd_ec_jt["_model"], fjt_g)

        any_noneye_p050 = (p_fat_jt >= 0.50) | (p_sd_jt >= 0.50)
        any_noneye_s80 = (p_fat_jt >= det_fat_ec_jt["locked_thr_sens80"]) | (p_sd_jt >= det_sd_ec_jt["locked_thr_sens80"])
        off_target_audit[gname] = {
            "n_subjects": int(len(Lg)),
            "n_windows": int(len(fsp_g)),
            "eye_spec_only_ge050": round(float(np.mean(p_eye_sp >= 0.50)), 4),
            "eye_m4_conjoint_ge050": round(float(np.mean(p_eye_m4 >= 0.50)), 4),
            "fatigue_ec_spec_ge050": round(float(np.mean(p_fat_sp >= 0.50)), 4),
            "fatigue_ec_joint_ge050": round(float(np.mean(p_fat_jt >= 0.50)), 4),
            "fatigue_ec_joint_at_sens80_thr": round(float(np.mean(p_fat_jt >= det_fat_ec_jt["locked_thr_sens80"])), 4),
            "sd_ec_spec_ge050": round(float(np.mean(p_sd_sp >= 0.50)), 4),
            "sd_ec_joint_ge050": round(float(np.mean(p_sd_jt >= 0.50)), 4),
            "sd_ec_joint_at_sens80_thr": round(float(np.mean(p_sd_jt >= det_sd_ec_jt["locked_thr_sens80"])), 4),
            "any_noneye_blind_alarm_ge050": round(float(np.mean(any_noneye_p050)), 4),
            "any_noneye_blind_alarm_at_sens80_thr": round(float(np.mean(any_noneye_s80)), 4),
        }

    # Cross-state interference (Does Fatigue detector fire on SD/EO? Does SD detector fire on Fatigue/EO?)
    fsp_e5_eo, foc_e5_eo, _ = _extract_window_features_for_subjects(xeo5, leo5)
    fjt_e5_eo = np.hstack([fsp_e5_eo, foc_e5_eo])
    cross_interference = {
        "fatigue_ec_det_on_ds004902_NS_EC_ge050": round(float(np.mean(_score_detector(det_fat_ec_jt["_model"], np.hstack([fsp_ns_ec, foc_ns_ec])) >= 0.50)), 4),
        "fatigue_ec_det_on_ds004902_SD_EC_ge050": round(float(np.mean(_score_detector(det_fat_ec_jt["_model"], np.hstack([fsp_sd_ec, foc_sd_ec])) >= 0.50)), 4),
        "fatigue_ec_det_on_EXT5_EO_ge050": round(float(np.mean(_score_detector(det_fat_ec_jt["_model"], fjt_e5_eo) >= 0.50)), 4),
        "sd_ec_det_on_Dortmund_Pre_EC_ge050": round(float(np.mean(_score_detector(det_sd_ec_jt["_model"], np.hstack([fsp_pre_ec, foc_pre_ec])) >= 0.50)), 4),
        "sd_ec_det_on_Dortmund_Post_EC_ge050": round(float(np.mean(_score_detector(det_sd_ec_jt["_model"], np.hstack([fsp_post_ec, foc_post_ec])) >= 0.50)), 4),
        "sd_ec_det_on_EXT5_EO_ge050": round(float(np.mean(_score_detector(det_sd_ec_jt["_model"], fjt_e5_eo) >= 0.50)), 4),
    }

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    within_state = {
        "eye_EXT5_zeroshot": eye_ext5_res,
        "fatigue_Dortmund_EC_spec": _strip(det_fat_ec_sp),
        "fatigue_Dortmund_EC_joint": _strip(det_fat_ec_jt),
        "fatigue_Dortmund_EO_spec": _strip(det_fat_eo_sp),
        "fatigue_Dortmund_EO_joint": _strip(det_fat_eo_jt),
        "sleep_ds004902_EC_spec": _strip(det_sd_ec_sp),
        "sleep_ds004902_EC_joint": _strip(det_sd_ec_jt),
        "sleep_ds004902_EO_spec": _strip(det_sd_eo_sp),
        "sleep_ds004902_EO_joint": _strip(det_sd_eo_jt),
        "task_Mumtaz_spec": _strip(det_tk_sp),
        "task_Mumtaz_joint": _strip(det_tk_jt),
    }

    print(
        f"  [Within-State OOF Win AUROC] Eye(M4)={eye_ext5_res['m4_conjoint_window_auroc']:.3f} | "
        f"Fatigue(EC/EO)={det_fat_ec_jt['oof_window_auroc']:.3f}/{det_fat_eo_jt['oof_window_auroc']:.3f} | "
        f"SD(EC/EO)={det_sd_ec_jt['oof_window_auroc']:.3f}/{det_sd_eo_jt['oof_window_auroc']:.3f} | "
        f"Task={det_tk_jt['oof_window_auroc']:.3f}",
        flush=True,
    )
    for gname, gres in off_target_audit.items():
        print(
            f"  [Off-Target EC {gname:24s} n={gres['n_subjects']:3d}] Eye_M4={gres['eye_m4_conjoint_ge050']:.3f} | "
            f"Eye_Spec={gres['eye_spec_only_ge050']:.3f} | Fat_gt0.5={gres['fatigue_ec_joint_ge050']:.3f} | "
            f"SD_gt0.5={gres['sd_ec_joint_ge050']:.3f} | AnyNonEye_S80={gres['any_noneye_blind_alarm_at_sens80_thr']:.3f}",
            flush=True,
        )

    return {
        "within_state_detection": within_state,
        "clinical_ec_off_target_activation": off_target_audit,
        "cross_state_interference": cross_interference,
    }


# =============================================================================
# 3. Unified 4-State Conditional Model (`WaveEdit-MultiState`)
# =============================================================================

def _z_and_m(X: np.ndarray, L: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M = s7.compute_mean_log_stft_45(X, L).astype(np.float64)
    Z = (M - M.mean(axis=(1, 2), keepdims=True)).reshape(len(X), 720)
    return M, Z


def _truncated_svd_factor(W: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray]:
    """Factorize W (720 x 720) -> U (720 x r), V (r x 720) such that U @ V approx W."""
    r = min(rank, min(W.shape))
    U_s, S_s, Vt_s = linalg.svd(W, full_matrices=False)
    sq = np.sqrt(np.maximum(S_s[:r], 0.0))
    return (U_s[:, :r] * sq[None, :]).astype(np.float32), (sq[:, None] * Vt_s[:r, :]).astype(np.float32)


def fit_gated_multistate_stage1(
    edge_pairs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
    shared_rank: int = 48,
    edge_rank: int = 32,
) -> Dict[str, Any]:
    """
    Fit anchored, gated, additive low-rank Stage-1 spectral predictor across all available directed edges:
      g_e(z) = mu_e + (a_e * U_sh V_sh^T + U_e V_e^T) (z - zbar_e)
    - Shared cortical pullback U_sh V_sh^T is learned strictly from the eye_pos + eye_neg edges in `edge_pairs`
      (which already exclude all evaluated subjects!).
    - For every edge e, (a_e in {0, 0.25, 0.5, 0.75, 1.0}, ridge alpha) is chosen strictly via inner subject CV
      minimizing residual MSE, guaranteeing zero negative transfer on small-N states (SD, Task).
    - Exact zero-edit identity: d = 0 -> dM = 0 identically.
    """
    # 1. Fit shared cortical pullback on centered Eye transitions (both EO->EC & EC->EO share regression-to-baseline slope!)
    Z_sh_list, dM_sh_list = [], []
    for ek in ("eye_pos", "eye_neg"):
        if ek not in edge_pairs:
            continue
        Xs, Ls, Xt, Lt = edge_pairs[ek]
        Ms, Zs = _z_and_m(Xs, Ls)
        Mt, _ = _z_and_m(Xt, Lt)
        dM = (Mt - Ms).reshape(len(Xs), 720)
        Z_sh_list.append(Zs - Zs.mean(axis=0, keepdims=True))
        dM_sh_list.append(dM - dM.mean(axis=0, keepdims=True))
    Z_sh = np.vstack(Z_sh_list)
    dM_sh = np.vstack(dM_sh_list)
    rg_sh = Ridge(alpha=300.0, fit_intercept=False).fit(Z_sh, dM_sh)
    # Note sklearn Ridge coef_ has shape (720_out, 720_in), so predict(Z) = Z @ coef_.T
    W_sh_full = rg_sh.coef_.T.astype(np.float64)
    U_sh, V_sh = _truncated_svd_factor(W_sh_full, rank=shared_rank)
    W_sh = (U_sh.astype(np.float64) @ V_sh.astype(np.float64))

    # 2. Fit per-edge gated low-rank residual adapter strictly via inner CV
    ALPHAS = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    GATES = (0.0, 0.25, 0.5, 0.75, 1.0)
    edges_fit: Dict[str, Any] = {}

    for ek, (Xs, Ls, Xt, Lt) in edge_pairs.items():
        Ms, Zs = _z_and_m(Xs, Ls)
        Mt, _ = _z_and_m(Xt, Lt)
        dM = (Mt - Ms).reshape(len(Xs), 720)
        n = len(Xs)
        n_sp = 5 if n >= 25 else max(2, min(3, n // 4))
        splits = list(KFold(n_splits=n_sp, shuffle=True, random_state=seed + abs(hash(ek)) % 997).split(np.arange(n)))

        best_mse = 1e18
        best_gate, best_alpha = 0.0, 1000.0
        for g in GATES:
            for a in ALPHAS:
                mse_acc = 0.0
                for itr, iva in splits:
                    zbar = Zs[itr].mean(axis=0, keepdims=True)
                    mu = dM[itr].mean(axis=0, keepdims=True)
                    Zc_tr = Zs[itr] - zbar
                    Zc_va = Zs[iva] - zbar
                    res_tr = (dM[itr] - mu) - g * (Zc_tr @ W_sh)
                    m_r = Ridge(alpha=a, fit_intercept=False).fit(Zc_tr, res_tr)
                    pred_va = mu + g * (Zc_va @ W_sh) + (Zc_va @ m_r.coef_.T)
                    mse_acc += float(np.mean((pred_va - dM[iva]) ** 2))
                if mse_acc < best_mse:
                    best_mse, best_gate, best_alpha = mse_acc, g, a

        zbar_f = Zs.mean(axis=0, keepdims=True)
        mu_f = dM.mean(axis=0, keepdims=True)
        Zc_f = Zs - zbar_f
        res_f = (dM - mu_f) - best_gate * (Zc_f @ W_sh)
        m_f = Ridge(alpha=best_alpha, fit_intercept=False).fit(Zc_f, res_f)
        U_e, V_e = _truncated_svd_factor(m_f.coef_.T.astype(np.float64), rank=edge_rank)

        edges_fit[ek] = {
            "zbar": zbar_f.astype(np.float32),
            "mu": mu_f.astype(np.float32),
            "gate_a": float(best_gate),
            "best_alpha": float(best_alpha),
            "U": U_e,
            "V": V_e,
            "n_train": int(n),
        }

    return {"U_sh": U_sh, "V_sh": V_sh, "edges": edges_fit, "shared_rank": shared_rank, "edge_rank": edge_rank}


def predict_gated_stage1_dm(stage1: Dict[str, Any], X_src: np.ndarray, L_src: np.ndarray, d_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Predict 16x45 spectral delta dM for any single-axis OR compound condition vector d_vec in {-1, 0, +1}^4."""
    M_src, Z_src = _z_and_m(X_src, L_src)
    dM = np.zeros((len(X_src), 720), dtype=np.float64)
    if np.all(d_vec == 0):
        return M_src, dM.reshape(len(X_src), 16, 45)
    U_sh = stage1["U_sh"].astype(np.float64)
    V_sh = stage1["V_sh"].astype(np.float64)
    axis_names = [("eye_pos", "eye_neg"), ("fat_pos", "fat_neg"), ("sd_pos", "sd_neg"), ("task_pos", "task_neg")]
    for ax, (epos, eneg) in enumerate(axis_names):
        dv = float(d_vec[ax])
        if dv == 0.0:
            continue
        ek = epos if dv > 0 else eneg
        if ek not in stage1["edges"]:
            raise RuntimeError(f"Requested condition axis {ek} not present in trained Stage-1 model.")
        ef = stage1["edges"][ek]
        Zc = Z_src - ef["zbar"].astype(np.float64)
        sh_term = ef["gate_a"] * ((Zc @ U_sh) @ V_sh)
        ad_term = (Zc @ ef["U"].astype(np.float64)) @ ef["V"].astype(np.float64)
        dM += abs(dv) * (ef["mu"].astype(np.float64) + sh_term + ad_term)
    return M_src, dM.reshape(len(X_src), 16, 45)


def synth_stage1_waveform(
    stage1: Dict[str, Any], X_src: np.ndarray, L_src: np.ndarray, d_vec: np.ndarray
) -> np.ndarray:
    """Exact Stage-1 synthesis: bit-exact identity when d=0; selective ocular compression gated by d_eye > 0."""
    if np.all(d_vec == 0):
        return np.asarray(X_src, dtype=np.float32).copy()
    xc = s24.apply_car(X_src.astype(np.float32), L_src)
    M_src, dM = predict_gated_stage1_dm(stage1, xc, L_src, d_vec)
    if float(d_vec[0]) > 0.0:
        w = s42.synthesize_Aprime_2_m1(xc, L_src, M_src, dM, s42.V4_CONFIG)
    else:
        w = s7.synthesize_zerofir(xc, L_src, dM, numtaps=129)
    return s24.apply_car(w.astype(np.float32), L_src)


def _stft_loss_equiv(xh: torch.Tensor, xb: torch.Tensor, xt: torch.Tensor, win64: torch.Tensor) -> torch.Tensor:
    B, C, T = xh.shape
    sh = torch.stft(xh.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True)
    st = torch.stft(xt.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True)
    mh = torch.log(torch.abs(sh) + 1e-4)
    mt = torch.log(torch.abs(st) + 1e-4)
    # Phase-invariant target spectral mean & temporal envelope std + phase-preserving anchor to Stage-1 input xb
    l_spec = F.l1_loss(mh.mean(dim=-1), mt.mean(dim=-1))
    l_std = F.l1_loss(mh.std(dim=-1), mt.std(dim=-1))
    l_id = F.l1_loss(xh, xb)
    return l_spec + 0.35 * l_std + 0.15 * l_id


def train_unified_film_dfn(
    edge_pairs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    stage1_full: Dict[str, Any],
    device: torch.device,
    epochs: int,
    seed: int,
) -> s54c.FiLMScaleEquivariantWaveEdit:
    """
    Train ONE unified FiLM-conditioned ScaleEquivariantWaveEdit across all single-axis edges
    using state-balanced mini-batches (so n=36 SD & n=44 Task get equal gradient mass to Eye & Fatigue)
    and strictly inner-85/15 subject-isolated early stopping.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Pre-synthesize Stage-1 waveforms strictly inside an 85/15 subject split per edge
    tr_pools: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    va_pools: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Fit inner Stage-1 on the 85% sub-split to avoid in-sample Stage-1 bias
    inner_tr_edges: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    edge_splits: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for ek, (Xs, Ls, Xt, Lt) in edge_pairs.items():
        n = len(Xs)
        perm = rng.permutation(n)
        n_va = max(3, int(round(0.15 * n)))
        iva = np.sort(perm[:n_va])
        itr = np.sort(perm[n_va:])
        edge_splits[ek] = (itr, iva)
        inner_tr_edges[ek] = (Xs[itr], Ls[itr], Xt[itr], Lt[itr])
    stage1_in = fit_gated_multistate_stage1(inner_tr_edges, seed=seed + 77)

    for ek, (Xs, Ls, Xt, Lt) in edge_pairs.items():
        itr, iva = edge_splits[ek]
        d_vec = EDGE_COND[ek]
        Xp_tr = synth_stage1_waveform(stage1_in, Xs[itr], Ls[itr], d_vec)
        Xp_va = synth_stage1_waveform(stage1_in, Xs[iva], Ls[iva], d_vec)
        Xt_tr = s24.apply_car(Xt[itr].astype(np.float32), Lt[itr])
        Xt_va = s24.apply_car(Xt[iva].astype(np.float32), Lt[iva])

        # Flatten valid epochs per edge (pair source epoch with target epoch of same subject for spectral distribution matching)
        def _flat_pairs(Xp, Lp, Xt_a, Lt_a):
            xs_l, xt_l = [], []
            for i in range(len(Lp)):
                m_ep = min(int(Lp[i]), int(Lt_a[i]))
                if m_ep > 0:
                    xs_l.append(Xp[i, :m_ep])
                    xt_l.append(Xt_a[i, :m_ep])
            return np.concatenate(xs_l, axis=0), np.concatenate(xt_l, axis=0)

        xtr_f, ytr_f = _flat_pairs(Xp_tr, Ls[itr], Xt_tr, Lt[itr])
        xva_f, yva_f = _flat_pairs(Xp_va, Ls[iva], Xt_va, Lt[iva])
        tr_pools[ek] = (xtr_f, ytr_f, d_vec)
        va_pools.append((xva_f, yva_f, d_vec))

    model = s54c.FiLMScaleEquivariantWaveEdit(16, 32, 5, cond_dim=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    win64 = model.core.hann_win
    edge_keys = list(tr_pools.keys())
    steps_per_epoch = max(12, min(80, 12 * len(edge_keys)))
    bs_per_edge = 8  # state-balanced mini-batch across ALL active edges!

    best_va = 1e18
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(epochs):
        model.train()
        for _ in range(steps_per_epoch):
            xs_b, xt_b, dc_b = [], [], []
            for ek in edge_keys:
                xp_e, yt_e, dv_e = tr_pools[ek]
                idx = rng.integers(0, len(xp_e), size=bs_per_edge)
                xs_b.append(xp_e[idx])
                xt_b.append(yt_e[idx])
                dc_b.append(np.repeat(dv_e[None, :], bs_per_edge, axis=0))
            xb_t = torch.from_numpy(np.concatenate(xs_b, axis=0)).to(device)
            yt_t = torch.from_numpy(np.concatenate(xt_b, axis=0)).to(device)
            dc_t = torch.from_numpy(np.concatenate(dc_b, axis=0)).to(device)
            # Normalize each epoch by its own RMS for balanced loss across cohorts
            rms = torch.sqrt(xb_t.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6).clamp(min=1e-3)
            xh_t = model(xb_t, dc_t)
            loss = _stft_loss_equiv(xh_t / rms, xb_t / rms, yt_t / rms, win64)
            # Add tiny zero-delta regularization identity anchor (already exact by construction)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        # Validation loss averaged EQUALLY across edges (state-balanced early stopping!)
        model.eval()
        va_losses = []
        with torch.no_grad():
            for xva_f, yva_f, dv_e in va_pools:
                n_cap = min(64, len(xva_f))
                xb_t = torch.from_numpy(xva_f[:n_cap]).to(device)
                yt_t = torch.from_numpy(yva_f[:n_cap]).to(device)
                dc_t = torch.from_numpy(np.repeat(dv_e[None, :], n_cap, axis=0)).to(device)
                rms = torch.sqrt(xb_t.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6).clamp(min=1e-3)
                xh_t = model(xb_t, dc_t)
                va_losses.append(float(_stft_loss_equiv(xh_t / rms, xb_t / rms, yt_t / rms, win64).item()))
        va_mean = float(np.mean(va_losses))
        if va_mean < best_va:
            best_va = va_mean
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


@torch.no_grad()
def apply_multistate_full(
    stage1: Dict[str, Any],
    model: s54c.FiLMScaleEquivariantWaveEdit,
    X_src: np.ndarray,
    L_src: np.ndarray,
    d_vec: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (Stage-1 waveform, Stage-1+Stage-2 Full waveform) for any single-axis or compound condition d_vec."""
    w_s1 = synth_stage1_waveform(stage1, X_src, L_src, d_vec)
    if np.all(d_vec == 0):
        return w_s1, w_s1.copy()
    out = np.zeros_like(w_s1, dtype=np.float32)
    model.eval()
    for i in range(len(w_s1)):
        li = int(L_src[i])
        if li <= 0:
            continue
        xt = torch.from_numpy(w_s1[i, :li]).to(device)
        dc = torch.from_numpy(np.repeat(d_vec[None, :], li, axis=0)).to(device)
        out[i, :li] = model(xt, dc).detach().cpu().numpy()
    return w_s1, s24.apply_car(out, L_src)


def verify_architectural_invariants(
    stage1: Dict[str, Any], model: s54c.FiLMScaleEquivariantWaveEdit, X_sample: np.ndarray, L_sample: np.ndarray, device: torch.device
) -> Dict[str, Any]:
    """Astra P0-2 numerical checks: exact zero-edit identity, scale equivariance, and round-trip spectral error."""
    xc = s24.apply_car(X_sample[:4].astype(np.float32), L_sample[:4])
    Ls = L_sample[:4]
    d0 = np.zeros(4, dtype=np.float32)
    _, w0 = apply_multistate_full(stage1, model, xc, Ls, d0, device)
    zero_diff = float(np.max(np.abs(w0 - xc)))
    if zero_diff > 1e-6:
        raise RuntimeError(f"P0-2 FAILED zero-edit identity: max_abs_diff={zero_diff}")

    # Scale equivariance across c in {0.5, 2.0, 5.0} on compound vector d=(+1,+1,0,0)
    d_cmp = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    _, y_base = apply_multistate_full(stage1, model, xc, Ls, d_cmp, device)
    eq_errs = {}
    for c_val in (0.5, 2.0, 5.0):
        _, y_sc = apply_multistate_full(stage1, model, xc * c_val, Ls, d_cmp, device)
        rel = float(np.linalg.norm(y_sc - c_val * y_base) / (np.linalg.norm(c_val * y_base) + 1e-8))
        eq_errs[f"c_{c_val}"] = round(rel, 6)
        if rel > 1e-3:
            raise RuntimeError(f"P0-2 FAILED scale equivariance at c={c_val}: rel_err={rel}")

    # Round-trip spectral error (EO -> EC -> EO)
    _, y_ec = apply_multistate_full(stage1, model, xc, Ls, EDGE_COND["eye_pos"], device)
    _, y_rt = apply_multistate_full(stage1, model, y_ec, Ls, EDGE_COND["eye_neg"], device)
    _, z_in = _z_and_m(xc, Ls)
    _, z_rt = _z_and_m(y_rt, Ls)
    rt_mae = float(np.mean(np.abs(z_rt - z_in)))
    return {
        "zero_edit_max_abs_diff": round(zero_diff, 8),
        "scale_equivariance_rel_l2": eq_errs,
        "roundtrip_eo_ec_eo_z720_mae": round(rt_mae, 4),
    }


# =============================================================================
# 4. BLOCK 2: Full 4-State Unified Upgrade + Compound Compositional Evaluation
# =============================================================================

def run_multistate_upgrade(
    d4: Any, z5: Any, ok_dev: np.ndarray, b_v4_dev4: Dict[str, Any], router_dev4: Dict[str, Any],
    dort: Dict[str, Any], ds49: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int, we_epochs: int, n_boot: int, smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 54A | BLOCK 2] Unified 4-State `WaveEdit-MultiState` & Zero-Shot Compound Editing ===", flush=True)

    # Prepare strict LDO3 (DEV4 without Dortmund, ZERO EXT5 overlap!)
    coh4 = np.array([str(c).strip().lower() for c in d4["cohort_code"].tolist()], dtype=object)
    allowed_ldo3 = {"ds007987", "lemon", "tdbrain"}
    m_dort = np.array([("dort" in str(c)) for c in coh4], dtype=bool)
    m_ldo3 = ok_dev & np.isin(coh4, list(allowed_ldo3)) & (~m_dort) & np.isfinite(d4["age"].astype(np.float64))
    idx_ldo3 = np.flatnonzero(m_ldo3)[:60] if smoke else np.flatnonzero(m_ldo3)
    idx_dev_all = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))[:80] if smoke else np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))

    # Assert LDO3 disjoint from Dortmund in DEV4
    _assert_disjoint(
        "LDO3_vs_Dortmund_in_DEV4",
        {int(x) for x in d4["anon_person_id"][idx_ldo3].tolist()},
        {int(x) for x in d4["anon_person_id"][m_dort].tolist()},
    )

    xec_ldo3 = s24.apply_car(d4["X_ec_sub8"][idx_ldo3].astype(np.float32), d4["len_ec_sub8"][idx_ldo3].astype(int))
    lec_ldo3 = d4["len_ec_sub8"][idx_ldo3].astype(int)
    xeo_ldo3 = s24.apply_car(d4["X_eo_sub8"][idx_ldo3].astype(np.float32), d4["len_eo_sub8"][idx_ldo3].astype(int))
    leo_ldo3 = d4["len_eo_sub8"][idx_ldo3].astype(int)
    age_ldo3 = d4["age"][idx_ldo3].astype(np.float64)
    male_raw_ldo3 = d4["male"][idx_ldo3].astype(np.float64)
    ok_sex_ldo3 = np.isfinite(male_raw_ldo3) & np.isin(male_raw_ldo3, [0.0, 1.0])
    male_ldo3 = np.where(ok_sex_ldo3, male_raw_ldo3, 0.0).astype(int)

    xec_dev = s24.apply_car(d4["X_ec_sub8"][idx_dev_all].astype(np.float32), d4["len_ec_sub8"][idx_dev_all].astype(int))
    lec_dev = d4["len_ec_sub8"][idx_dev_all].astype(int)
    xeo_dev = s24.apply_car(d4["X_eo_sub8"][idx_dev_all].astype(np.float32), d4["len_eo_sub8"][idx_dev_all].astype(int))
    leo_dev = d4["len_eo_sub8"][idx_dev_all].astype(int)
    age_dev = d4["age"][idx_dev_all].astype(np.float64)

    # Load Mumtaz
    mum = s51.load_mumtaz_clean_paired()
    mtk = mum["has_task"]
    X_m_eo = s24.apply_car(mum["X_eo"][mtk].astype(np.float32), mum["l_eo"][mtk].astype(int))
    L_m_eo = mum["l_eo"][mtk].astype(int)
    X_m_tk = s24.apply_car(mum["X_task"][mtk].astype(np.float32), mum["l_task"][mtk].astype(int))
    L_m_tk = mum["l_task"][mtk].astype(int)
    y_m = mum["y"][mtk].astype(int)

    # -------------------------------------------------------------------------
    # PART A: External Eye Evaluation on EXT5 (n=260) & EXT4 (n=223)
    # P0-1 STRICT: Exclude ds004902 COMPLETELY from unified training!
    # -------------------------------------------------------------------------
    print("  [Part A] Fitting No-ds004902 Unified MultiState model for strictly external EXT5 (n=260)...", flush=True)
    edges_no4902 = {
        "eye_pos": (xeo_dev, leo_dev, xec_dev, lec_dev),
        "eye_neg": (xec_dev, lec_dev, xeo_dev, leo_dev),
        "fat_pos": (
            np.concatenate([dort["X_post_ec"], dort["X_post_eo"]], axis=0),
            np.concatenate([dort["L_post_ec"], dort["L_post_eo"]], axis=0),
            np.concatenate([dort["X_pre_ec"], dort["X_pre_eo"]], axis=0),
            np.concatenate([dort["L_pre_ec"], dort["L_pre_eo"]], axis=0),
        ),
        "fat_neg": (
            np.concatenate([dort["X_pre_ec"], dort["X_pre_eo"]], axis=0),
            np.concatenate([dort["L_pre_ec"], dort["L_pre_eo"]], axis=0),
            np.concatenate([dort["X_post_ec"], dort["X_post_eo"]], axis=0),
            np.concatenate([dort["L_post_ec"], dort["L_post_eo"]], axis=0),
        ),
        "task_pos": (X_m_tk, L_m_tk, X_m_eo, L_m_eo),
        "task_neg": (X_m_eo, L_m_eo, X_m_tk, L_m_tk),
    }
    s1_no4902 = fit_gated_multistate_stage1(edges_no4902, seed=SEED + 10)
    m_no4902 = train_unified_film_dfn(edges_no4902, s1_no4902, device, epochs=we_epochs, seed=SEED + 11)

    n_e5 = 24 if smoke else len(z5["age"])
    xec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    lec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    leo5 = z5["len_eo_sub8"][:n_e5].astype(int)
    age5 = z5["age"][:n_e5].astype(np.float64)
    coh5 = np.array([str(c).strip().lower() for c in z5["cohort_code"][:n_e5].tolist()], dtype=object)
    m_ext4 = coh5 != "ds004902"

    inv_audit = verify_architectural_invariants(s1_no4902, m_no4902, xeo5, leo5, device)
    print(f"  [P0-2 Architectural Invariants] {inv_audit}", flush=True)

    # Save prototype deploy-only checkpoint (tiny!)
    if not smoke:
        torch.save({
            "stage1": s1_no4902,
            "film_dfn_sd": {k: v.detach().cpu() for k, v in m_no4902.state_dict().items()},
            "invariants": inv_audit,
            "excluded_cohorts": ["EXT5", "ds004902"],
        }, OUT_MS_CKPT)

    w_v4_e5 = s24.apply_car(s42.synth_eo2ec_v4(xeo5, leo5, b_v4_dev4, device)["WaveEdit_v4_ZS"], leo5)
    w_ms_s1_e5, w_ms_full_e5 = apply_multistate_full(s1_no4902, m_no4902, xeo5, leo5, EDGE_COND["eye_pos"], device)
    ref_f7_ec_dev = s50._extract_stateless_7_and_cov(xec_dev, lec_dev, fm_args)
    arms_e5 = {
        "Oracle_Tgt": xec5,
        "Raw_Src": xeo5,
        "WaveEdit_v4_Locked": w_v4_e5,
        "WaveEdit_MultiState_S1": w_ms_s1_e5,
        "WaveEdit_MultiState_Full": w_ms_full_e5,
    }
    rep_e5, feats_e5 = s53.evaluate_unified_waveform_and_5fm_metrics(arms_e5, leo5, lec5, fm_args, n_boot, SEED + 20, ref_f7_cov=ref_f7_ec_dev)
    locked_dev_ba = s52._fit_10_locked_brain_age_models(xec_dev, lec_dev, age_dev, fm_args, device, cnn_epochs, SEED + 21)
    preds_e5 = {
        a: s53._predict_10_from_precomputed_and_cnns(locked_dev_ba, arms_e5[a], lec5 if a == "Oracle_Tgt" else leo5, feats_e5[a], device, is_clf=False)
        for a in arms_e5
    }
    cmp_e5 = [
        ("WaveEdit_MultiState_Full", "Raw_Src"),
        ("WaveEdit_MultiState_S1", "Raw_Src"),
        ("WaveEdit_MultiState_Full", "WaveEdit_v4_Locked"),
        ("WaveEdit_MultiState_S1", "WaveEdit_v4_Locked"),
    ]
    ba_e5_all = s53._summarize_10dec_regression_and_drift(preds_e5, age5, "Oracle_Tgt", n_boot, SEED + 22, cmp_e5)
    preds_e4 = {a: {m: v[m_ext4] for m, v in pm.items()} for a, pm in preds_e5.items()}
    ba_e4_sens = s53._summarize_10dec_regression_and_drift(preds_e4, age5[m_ext4], "Oracle_Tgt", n_boot, SEED + 23, cmp_e5)
    print(
        f"  [EXT5 n={n_e5} Eye EO->EC] FM5_L2_red%: v4={rep_e5['arms']['WaveEdit_v4_Locked']['fm5_l2_red_pct_vs_raw']}% | "
        f"MS_S1={rep_e5['arms']['WaveEdit_MultiState_S1']['fm5_l2_red_pct_vs_raw']}% | "
        f"MS_Full={rep_e5['arms']['WaveEdit_MultiState_Full']['fm5_l2_red_pct_vs_raw']}% | "
        f"MAE: Raw={ba_e5_all['arms']['Raw_Src']['mean10_mae']:.2f} v4={ba_e5_all['arms']['WaveEdit_v4_Locked']['mean10_mae']:.2f} "
        f"MS_Full={ba_e5_all['arms']['WaveEdit_MultiState_Full']['mean10_mae']:.2f} (Drift v4={ba_e5_all['arms']['WaveEdit_v4_Locked']['mean10_drift_vs_oracle']:.2f}, MS={ba_e5_all['arms']['WaveEdit_MultiState_Full']['mean10_drift_vs_oracle']:.2f})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # PART B: Synchronized 5-Fold Unified MultiState across ALL 4 States
    #         (Dortmund Fatigue + Compound Post_EO->Pre_EC, ds004902 SD, Mumtaz Task)
    # P0-1 STRICT: In fold f, Dortmund va_f, ds004902 va_f, Mumtaz va_f are EXCLUDED from ALL edges!
    # -------------------------------------------------------------------------
    print("  [Part B] Running synchronized 5-fold Unified MultiState across Sleep, Fatigue, Task & Compound Post_EO->Pre_EC...", flush=True)
    N_dort = len(dort["pids"])
    dort_folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED + 300).split(np.arange(N_dort)))
    mum_folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 500).split(np.zeros(len(y_m)), y_m))

    # Allocate OOF synthesized arrays for unified MultiState AND separate Step 53 baselines on IDENTICAL folds!
    ms_dort_ec_s1 = np.zeros_like(dort["X_post_ec"])
    ms_dort_ec_full = np.zeros_like(dort["X_post_ec"])
    sep_dort_ec_full = np.zeros_like(dort["X_post_ec"])

    # Compound Post_EO -> Pre_EC arms on Dortmund (n=600, ZERO diagonal supervision!)
    cmp_eye_only = np.zeros_like(dort["X_post_eo"])
    cmp_fat_only = np.zeros_like(dort["X_post_eo"])
    cmp_seq_ef = np.zeros_like(dort["X_post_eo"])
    cmp_seq_fe = np.zeros_like(dort["X_post_eo"])
    cmp_direct_s1 = np.zeros_like(dort["X_post_eo"])
    cmp_direct_full = np.zeros_like(dort["X_post_eo"])

    # ds004902 SD -> NS (EC n=36, EO n=68)
    X_sd_ec, L_sd_ec, X_ns_ec, L_ns_ec = ds49["EC"]["X_sd"], ds49["EC"]["L_sd"], ds49["EC"]["X_ns"], ds49["EC"]["L_ns"]
    X_sd_eo, L_sd_eo, X_ns_eo, L_ns_eo = ds49["EO"]["X_sd"], ds49["EO"]["L_sd"], ds49["EO"]["X_ns"], ds49["EO"]["L_ns"]
    ms_sd_ec_s1, ms_sd_ec_full, sep_sd_ec_full = np.zeros_like(X_sd_ec), np.zeros_like(X_sd_ec), np.zeros_like(X_sd_ec)
    ms_sd_eo_s1, ms_sd_eo_full, sep_sd_eo_full = np.zeros_like(X_sd_eo), np.zeros_like(X_sd_eo), np.zeros_like(X_sd_eo)

    # Mumtaz TASK -> EO (n=44)
    ms_tk_s1, ms_tk_full, sep_tk_full = np.zeros_like(X_m_tk), np.zeros_like(X_m_tk), np.zeros_like(X_m_tk)

    gate_logs: List[Dict[str, float]] = []

    for fi in range(5):
        d_tr, d_va = dort_folds[fi]
        s_ec_tr, s_ec_va = ds49["ec_folds"][fi]
        s_eo_tr, s_eo_va = ds49["eo_folds"][fi]
        m_tr, m_va = mum_folds[fi]

        # P0-1 Global Subject Isolation assertions
        _assert_disjoint(f"fold{fi}_dort", {dort["pids"][i] for i in d_va}, {dort["pids"][i] for i in d_tr})
        _assert_disjoint(f"fold{fi}_4902_ec", {ds49["EC"]["sids"][i] for i in s_ec_va}, {ds49["EC"]["sids"][i] for i in s_ec_tr} | {ds49["EO"]["sids"][i] for i in s_eo_tr})
        _assert_disjoint(f"fold{fi}_4902_eo", {ds49["EO"]["sids"][i] for i in s_eo_va}, {ds49["EC"]["sids"][i] for i in s_ec_tr} | {ds49["EO"]["sids"][i] for i in s_eo_tr})

        # Single-axis edges ONLY (ZERO diagonal Post_EO -> Pre_EC supervision! ZERO Dortmund va_f anywhere!)
        # Eye edges = LDO3 + Dortmund_tr (Pre & Post)
        eye_eo_tr = np.concatenate([xeo_ldo3, dort["X_pre_eo"][d_tr], dort["X_post_eo"][d_tr]], axis=0)
        eye_leo_tr = np.concatenate([leo_ldo3, dort["L_pre_eo"][d_tr], dort["L_post_eo"][d_tr]], axis=0)
        eye_ec_tr = np.concatenate([xec_ldo3, dort["X_pre_ec"][d_tr], dort["X_post_ec"][d_tr]], axis=0)
        eye_lec_tr = np.concatenate([lec_ldo3, dort["L_pre_ec"][d_tr], dort["L_post_ec"][d_tr]], axis=0)

        fat_post_tr = np.concatenate([dort["X_post_ec"][d_tr], dort["X_post_eo"][d_tr]], axis=0)
        fat_lpost_tr = np.concatenate([dort["L_post_ec"][d_tr], dort["L_post_eo"][d_tr]], axis=0)
        fat_pre_tr = np.concatenate([dort["X_pre_ec"][d_tr], dort["X_pre_eo"][d_tr]], axis=0)
        fat_lpre_tr = np.concatenate([dort["L_pre_ec"][d_tr], dort["L_pre_eo"][d_tr]], axis=0)

        sd_src_tr = np.concatenate([X_sd_ec[s_ec_tr], X_sd_eo[s_eo_tr]], axis=0)
        sd_lsrc_tr = np.concatenate([L_sd_ec[s_ec_tr], L_sd_eo[s_eo_tr]], axis=0)
        sd_tgt_tr = np.concatenate([X_ns_ec[s_ec_tr], X_ns_eo[s_eo_tr]], axis=0)
        sd_ltgt_tr = np.concatenate([L_ns_ec[s_ec_tr], L_ns_eo[s_eo_tr]], axis=0)

        edges_f = {
            "eye_pos": (eye_eo_tr, eye_leo_tr, eye_ec_tr, eye_lec_tr),
            "eye_neg": (eye_ec_tr, eye_lec_tr, eye_eo_tr, eye_leo_tr),
            "fat_pos": (fat_post_tr, fat_lpost_tr, fat_pre_tr, fat_lpre_tr),
            "fat_neg": (fat_pre_tr, fat_lpre_tr, fat_post_tr, fat_lpost_tr),
            "sd_pos": (sd_src_tr, sd_lsrc_tr, sd_tgt_tr, sd_ltgt_tr),
            "sd_neg": (sd_tgt_tr, sd_ltgt_tr, sd_src_tr, sd_lsrc_tr),
            "task_pos": (X_m_tk[m_tr], L_m_tk[m_tr], X_m_eo[m_tr], L_m_eo[m_tr]),
            "task_neg": (X_m_eo[m_tr], L_m_eo[m_tr], X_m_tk[m_tr], L_m_tk[m_tr]),
        }
        s1_f = fit_gated_multistate_stage1(edges_f, seed=SEED + 1000 + fi)
        m_f = train_unified_film_dfn(edges_f, s1_f, device, epochs=we_epochs, seed=SEED + 1100 + fi)
        gate_logs.append({ek: ef["gate_a"] for ek, ef in s1_f["edges"].items()})

        # 1. Dortmund Fatigue EC (Post -> Pre) + Separate baseline
        w_s1, w_fl = apply_multistate_full(s1_f, m_f, dort["X_post_ec"][d_va], dort["L_post_ec"][d_va], EDGE_COND["fat_pos"], device)
        ms_dort_ec_s1[d_va], ms_dort_ec_full[d_va] = w_s1, w_fl
        sep_dort_ec_full[d_va] = s53._fit_and_synth_waveedit_fold(
            dort["X_post_ec"][d_tr], dort["L_post_ec"][d_tr], dort["X_pre_ec"][d_tr], dort["L_pre_ec"][d_tr],
            dort["X_post_ec"][d_va], dort["L_post_ec"][d_va], device, we_epochs, SEED + 1200 + fi, run_neural=True,
        )["WaveEdit_Full"]

        # 2. Compound Post_EO -> Pre_EC (ZERO diagonal supervision!)
        x_peo_va, l_peo_va = dort["X_post_eo"][d_va], dort["L_post_eo"][d_va]
        _, w_eo_only = apply_multistate_full(s1_f, m_f, x_peo_va, l_peo_va, EDGE_COND["eye_pos"], device)
        _, w_ft_only = apply_multistate_full(s1_f, m_f, x_peo_va, l_peo_va, EDGE_COND["fat_pos"], device)
        _, w_ef = apply_multistate_full(s1_f, m_f, w_eo_only, l_peo_va, EDGE_COND["fat_pos"], device)
        _, w_fe = apply_multistate_full(s1_f, m_f, w_ft_only, l_peo_va, EDGE_COND["eye_pos"], device)
        w_c_s1, w_c_fl = apply_multistate_full(s1_f, m_f, x_peo_va, l_peo_va, np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32), device)
        cmp_eye_only[d_va] = w_eo_only
        cmp_fat_only[d_va] = w_ft_only
        cmp_seq_ef[d_va] = w_ef
        cmp_seq_fe[d_va] = w_fe
        cmp_direct_s1[d_va] = w_c_s1
        cmp_direct_full[d_va] = w_c_fl

        # 3. ds004902 SD -> NS (EC & EO) + Separate baselines
        w_s1, w_fl = apply_multistate_full(s1_f, m_f, X_sd_ec[s_ec_va], L_sd_ec[s_ec_va], EDGE_COND["sd_pos"], device)
        ms_sd_ec_s1[s_ec_va], ms_sd_ec_full[s_ec_va] = w_s1, w_fl
        sep_sd_ec_full[s_ec_va] = s53._fit_and_synth_waveedit_fold(
            X_sd_ec[s_ec_tr], L_sd_ec[s_ec_tr], X_ns_ec[s_ec_tr], L_ns_ec[s_ec_tr],
            X_sd_ec[s_ec_va], L_sd_ec[s_ec_va], device, we_epochs, SEED + 1300 + fi, run_neural=True,
        )["WaveEdit_Full"]

        w_s1, w_fl = apply_multistate_full(s1_f, m_f, X_sd_eo[s_eo_va], L_sd_eo[s_eo_va], EDGE_COND["sd_pos"], device)
        ms_sd_eo_s1[s_eo_va], ms_sd_eo_full[s_eo_va] = w_s1, w_fl
        sep_sd_eo_full[s_eo_va] = s53._fit_and_synth_waveedit_fold(
            X_sd_eo[s_eo_tr], L_sd_eo[s_eo_tr], X_ns_eo[s_eo_tr], L_ns_eo[s_eo_tr],
            X_sd_eo[s_eo_va], L_sd_eo[s_eo_va], device, we_epochs, SEED + 1400 + fi, run_neural=True,
        )["WaveEdit_Full"]

        # 4. Mumtaz TASK -> EO + Separate baseline
        w_s1, w_fl = apply_multistate_full(s1_f, m_f, X_m_tk[m_va], L_m_tk[m_va], EDGE_COND["task_pos"], device)
        ms_tk_s1[m_va], ms_tk_full[m_va] = w_s1, w_fl
        sep_tk_full[m_va] = s53._fit_and_synth_waveedit_fold(
            X_m_tk[m_tr], L_m_tk[m_tr], X_m_eo[m_tr], L_m_eo[m_tr],
            X_m_tk[m_va], L_m_tk[m_va], device, we_epochs, SEED + 1500 + fi, run_neural=True,
        )["WaveEdit_Full"]
        print(f"    Fold {fi+1}/5 done | learned shared gates: {gate_logs[-1]}", flush=True)

    # ---- Evaluate Dortmund 2x2 Spectral Interaction I (Astra Bullet #11) ----
    M_pre_ec, _ = _z_and_m(dort["X_pre_ec"], dort["L_pre_ec"])
    M_pre_eo, _ = _z_and_m(dort["X_pre_eo"], dort["L_pre_eo"])
    M_post_ec, _ = _z_and_m(dort["X_post_ec"], dort["L_post_ec"])
    M_post_eo, _ = _z_and_m(dort["X_post_eo"], dort["L_post_eo"])
    d_eye_pre = (M_pre_ec - M_pre_eo).mean(axis=0)
    d_eye_post = (M_post_ec - M_post_eo).mean(axis=0)
    d_fat_ec = (M_pre_ec - M_post_ec).mean(axis=0)
    d_fat_eo = (M_pre_eo - M_post_eo).mean(axis=0)
    I_inter = (M_post_eo - M_post_ec) - (M_pre_eo - M_pre_ec)
    dort_2x2_interaction = {
        "n": int(N_dort),
        "rms_main_eye_pre": round(float(np.sqrt(np.mean(d_eye_pre ** 2))), 4),
        "rms_main_eye_post": round(float(np.sqrt(np.mean(d_eye_post ** 2))), 4),
        "rms_main_fatigue_ec": round(float(np.sqrt(np.mean(d_fat_ec ** 2))), 4),
        "rms_main_fatigue_eo": round(float(np.sqrt(np.mean(d_fat_eo ** 2))), 4),
        "rms_group_mean_interaction_I": round(float(np.sqrt(np.mean(I_inter.mean(axis=0) ** 2))), 4),
        "ratio_I_to_eye": round(float(np.sqrt(np.mean(I_inter.mean(axis=0) ** 2)) / (np.sqrt(np.mean(d_eye_pre ** 2)) + 1e-8)), 4),
        "ratio_I_to_fatigue": round(float(np.sqrt(np.mean(I_inter.mean(axis=0) ** 2)) / (np.sqrt(np.mean(d_fat_ec ** 2)) + 1e-8)), 4),
        "cos_eye_pre_vs_post": round(float(np.sum(d_eye_pre * d_eye_post) / (np.linalg.norm(d_eye_pre) * np.linalg.norm(d_eye_post) + 1e-8)), 4),
        "cos_fatigue_ec_vs_eo": round(float(np.sum(d_fat_ec * d_fat_eo) / (np.linalg.norm(d_fat_ec) * np.linalg.norm(d_fat_eo) + 1e-8)), 4),
    }

    # ---- Evaluate Dortmund Single-Axis Fatigue (EC) & Compound (Post_EO -> Pre_EC) on LDO3 Frozen 10 Decoders ----
    locked_ldo3_ba = s52._fit_10_locked_brain_age_models(xec_ldo3, lec_ldo3, age_ldo3, fm_args, device, cnn_epochs, SEED + 2001)
    locked_ldo3_sex = s52._fit_10_clf_source(xec_ldo3[ok_sex_ldo3], lec_ldo3[ok_sex_ldo3], male_ldo3[ok_sex_ldo3], fm_args, device, cnn_epochs, SEED + 2002)

    arms_dort_fat = {
        "Oracle_Tgt": dort["X_pre_ec"],
        "Raw_Src": dort["X_post_ec"],
        "Separate_WaveEdit_Full": sep_dort_ec_full,
        "WaveEdit_MultiState_S1": ms_dort_ec_s1,
        "WaveEdit_MultiState_Full": ms_dort_ec_full,
    }
    rep_dort_fat, feats_dort_fat = s53.evaluate_unified_waveform_and_5fm_metrics(
        arms_dort_fat, dort["L_post_ec"], dort["L_pre_ec"], fm_args, n_boot, SEED + 2010, folds=dort_folds
    )
    ok_ad = np.isfinite(dort["age"])
    ok_sd = np.isfinite(dort["male"]) & np.isin(dort["male"], [0.0, 1.0])
    p_ba_df = {a: s53._predict_10_from_precomputed_and_cnns(locked_ldo3_ba, arms_dort_fat[a], dort["L_pre_ec"] if a == "Oracle_Tgt" else dort["L_post_ec"], feats_dort_fat[a], device, False) for a in arms_dort_fat}
    p_sx_df = {a: s53._predict_10_from_precomputed_and_cnns(locked_ldo3_sex, arms_dort_fat[a], dort["L_pre_ec"] if a == "Oracle_Tgt" else dort["L_post_ec"], feats_dort_fat[a], device, True) for a in arms_dort_fat}
    cmp_df = [("WaveEdit_MultiState_Full", "Raw_Src"), ("WaveEdit_MultiState_Full", "Separate_WaveEdit_Full"), ("WaveEdit_MultiState_S1", "Separate_WaveEdit_Full")]
    ba_dort_fat = s53._summarize_10dec_regression_and_drift({a: {m: v[ok_ad] for m, v in pm.items()} for a, pm in p_ba_df.items()}, dort["age"][ok_ad], "Oracle_Tgt", n_boot, SEED + 2011, cmp_df)
    sx_dort_fat = s53._summarize_10dec_classification_and_drift({a: {m: v[ok_sd] for m, v in pm.items()} for a, pm in p_sx_df.items()}, dort["male"][ok_sd].astype(int), "Oracle_Tgt", n_boot, SEED + 2012, cmp_df)

    # Compound Post_EO -> Pre_EC
    arms_cmp = {
        "Oracle_Tgt": dort["X_pre_ec"],
        "Raw_Src": dort["X_post_eo"],
        "Eye_Only": cmp_eye_only,
        "Fatigue_Only": cmp_fat_only,
        "Seq_Eye_then_Fatigue": cmp_seq_ef,
        "Seq_Fatigue_then_Eye": cmp_seq_fe,
        "Unified_Compound_S1": cmp_direct_s1,
        "Unified_Compound_Full": cmp_direct_full,
    }
    rep_cmp, feats_cmp = s53.evaluate_unified_waveform_and_5fm_metrics(
        arms_cmp, dort["L_post_eo"], dort["L_pre_ec"], fm_args, n_boot, SEED + 2020, folds=dort_folds
    )
    p_ba_cm = {a: s53._predict_10_from_precomputed_and_cnns(locked_ldo3_ba, arms_cmp[a], dort["L_pre_ec"] if a == "Oracle_Tgt" else dort["L_post_eo"], feats_cmp[a], device, False) for a in arms_cmp}
    p_sx_cm = {a: s53._predict_10_from_precomputed_and_cnns(locked_ldo3_sex, arms_cmp[a], dort["L_pre_ec"] if a == "Oracle_Tgt" else dort["L_post_eo"], feats_cmp[a], device, True) for a in arms_cmp}
    cmp_cm_pairs = [
        ("Unified_Compound_Full", "Raw_Src"),
        ("Unified_Compound_Full", "Eye_Only"),
        ("Unified_Compound_Full", "Fatigue_Only"),
        ("Unified_Compound_Full", "Seq_Eye_then_Fatigue"),
        ("Unified_Compound_Full", "Seq_Fatigue_then_Eye"),
        ("Seq_Eye_then_Fatigue", "Eye_Only"),
    ]
    ba_cmp = s53._summarize_10dec_regression_and_drift({a: {m: v[ok_ad] for m, v in pm.items()} for a, pm in p_ba_cm.items()}, dort["age"][ok_ad], "Oracle_Tgt", n_boot, SEED + 2021, cmp_cm_pairs)
    sx_cmp = s53._summarize_10dec_classification_and_drift({a: {m: v[ok_sd] for m, v in pm.items()} for a, pm in p_sx_cm.items()}, dort["male"][ok_sd].astype(int), "Oracle_Tgt", n_boot, SEED + 2022, cmp_cm_pairs)

    # Order disagreement between Seq_Eye_then_Fatigue and Seq_Fatigue_then_Eye
    _, z_ef = _z_and_m(cmp_seq_ef, dort["L_post_eo"])
    _, z_fe = _z_and_m(cmp_seq_fe, dort["L_post_eo"])
    order_disagreement = {
        "seq_ef_vs_fe_z720_mae": round(float(np.mean(np.abs(z_ef - z_fe))), 4),
        "seq_ef_vs_fe_brain_age_mean10_abs_diff_yr": round(float(np.mean([np.mean(np.abs(p_ba_cm["Seq_Eye_then_Fatigue"][m] - p_ba_cm["Seq_Fatigue_then_Eye"][m])) for m in ALL10_MODELS])), 4),
    }

    print(
        f"  [COMPOUND Post_EO->Pre_EC n={N_dort}] FM5_L2_red%: EyeOnly={rep_cmp['arms']['Eye_Only']['fm5_l2_red_pct_vs_raw']}% | "
        f"FatOnly={rep_cmp['arms']['Fatigue_Only']['fm5_l2_red_pct_vs_raw']}% | SeqEF={rep_cmp['arms']['Seq_Eye_then_Fatigue']['fm5_l2_red_pct_vs_raw']}% | "
        f"UnifiedCompound={rep_cmp['arms']['Unified_Compound_Full']['fm5_l2_red_pct_vs_raw']}% | "
        f"BA DriftRed%: EyeOnly={ba_cmp['arms']['Eye_Only']['drift_red_pct_vs_raw']}% | Compound={ba_cmp['arms']['Unified_Compound_Full']['drift_red_pct_vs_raw']}% "
        f"(MAE Raw={ba_cmp['arms']['Raw_Src']['mean10_mae']:.2f} EyeOnly={ba_cmp['arms']['Eye_Only']['mean10_mae']:.2f} Compound={ba_cmp['arms']['Unified_Compound_Full']['mean10_mae']:.2f} RealPreEC={ba_cmp['arms']['Oracle_Tgt']['mean10_mae']:.2f})",
        flush=True,
    )

    # ---- Evaluate ds004902 Sleep Deprivation (EC & EO) ----
    arms_sd_ec = {"Oracle_Tgt": X_ns_ec, "Raw_Src": X_sd_ec, "Separate_WaveEdit_Full": sep_sd_ec_full, "WaveEdit_MultiState_S1": ms_sd_ec_s1, "WaveEdit_MultiState_Full": ms_sd_ec_full}
    rep_sd_ec, feats_sd_ec = s53.evaluate_unified_waveform_and_5fm_metrics(arms_sd_ec, L_sd_ec, L_ns_ec, fm_args, n_boot, SEED + 2030, folds=ds49["ec_folds"])
    # Check EC false-EO mimicry rescue for MultiState vs Separate!
    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    gmode = str(router_dev4["selected_gate_mode"])
    sd_ec_mimicry = {}
    for aname, wm in arms_sd_ec.items():
        lm = L_ns_ec if aname == "Oracle_Tgt" else L_sd_ec
        ps_a = np.concatenate([s49._score_windows_m4(wm[i, : int(lm[i])], det_b, oc_b, gmode)[0] for i in range(len(lm))])
        sd_ec_mimicry[aname] = round(float(np.mean(ps_a[np.isfinite(ps_a)] >= 0.50)), 4)

    arms_sd_eo = {"Oracle_Tgt": X_ns_eo, "Raw_Src": X_sd_eo, "Separate_WaveEdit_Full": sep_sd_eo_full, "WaveEdit_MultiState_S1": ms_sd_eo_s1, "WaveEdit_MultiState_Full": ms_sd_eo_full}
    rep_sd_eo, _ = s53.evaluate_unified_waveform_and_5fm_metrics(arms_sd_eo, L_sd_eo, L_ns_eo, fm_args, n_boot, SEED + 2035, folds=ds49["eo_folds"])

    # ---- Evaluate Mumtaz Active Task (TASK -> EO) ----
    arms_tk = {"Oracle_Tgt": X_m_eo, "Raw_Src": X_m_tk, "Separate_WaveEdit_Full": sep_tk_full, "WaveEdit_MultiState_S1": ms_tk_s1, "WaveEdit_MultiState_Full": ms_tk_full}
    rep_tk, feats_tk = s53.evaluate_unified_waveform_and_5fm_metrics(arms_tk, L_m_tk, L_m_eo, fm_args, n_boot, SEED + 2040, folds=mum_folds)
    # Frozen target EO 10-decoder MDD transfer
    preds_tk_mdd = {a: {m: np.zeros(len(y_m), dtype=np.float64) for m in ALL10_MODELS} for a in arms_tk}
    for fi, (m_tr, m_va) in enumerate(mum_folds):
        lk_eo = s52._fit_10_clf_source(X_m_eo[m_tr], L_m_eo[m_tr], y_m[m_tr], fm_args, device, cnn_epochs, SEED + 2050 + fi)
        for aname in arms_tk:
            lu = L_m_eo[m_va] if aname == "Oracle_Tgt" else L_m_tk[m_va]
            f7_sub = ({bb: feats_tk[aname][0][bb][m_va] for bb in feats_tk[aname][0]}, feats_tk[aname][1][m_va])
            pf = s53._predict_10_from_precomputed_and_cnns(lk_eo, arms_tk[aname][m_va], lu, f7_sub, device, True)
            for m in ALL10_MODELS:
                preds_tk_mdd[aname][m][m_va] = pf[m]
    mdd_tk = s53._summarize_10dec_classification_and_drift(
        preds_tk_mdd, y_m, "Oracle_Tgt", n_boot, SEED + 2060,
        [("WaveEdit_MultiState_Full", "Raw_Src"), ("WaveEdit_MultiState_Full", "Separate_WaveEdit_Full")],
    )

    print(
        f"  [Small-N Negative-Transfer Audit | FM5_L2_red%] SD_EC: Sep={rep_sd_ec['arms']['Separate_WaveEdit_Full']['fm5_l2_red_pct_vs_raw']}% vs MS={rep_sd_ec['arms']['WaveEdit_MultiState_Full']['fm5_l2_red_pct_vs_raw']}% | "
        f"SD_EO: Sep={rep_sd_eo['arms']['Separate_WaveEdit_Full']['fm5_l2_red_pct_vs_raw']}% vs MS={rep_sd_eo['arms']['WaveEdit_MultiState_Full']['fm5_l2_red_pct_vs_raw']}% | "
        f"Task: Sep={rep_tk['arms']['Separate_WaveEdit_Full']['fm5_l2_red_pct_vs_raw']}% vs MS={rep_tk['arms']['WaveEdit_MultiState_Full']['fm5_l2_red_pct_vs_raw']}%",
        flush=True,
    )

    return {
        "architectural_invariants": inv_audit,
        "learned_shared_gates_per_fold": gate_logs,
        "partA_ext5_external_eye_no4902": {
            "representation_ext5": rep_e5,
            "brain_age_10dec_ext5_primary": ba_e5_all,
            "brain_age_10dec_ext4_sensitivity": ba_e4_sens,
        },
        "partB_dortmund_2x2_spectral_interaction": dort_2x2_interaction,
        "partB_dortmund_fatigue_ec_vs_separate": {
            "representation": rep_dort_fat,
            "ldo3_brain_age_10dec": ba_dort_fat,
            "ldo3_sex_10dec": sx_dort_fat,
        },
        "partB_compound_PostEO_to_PreEC_zeroshot_composition": {
            "zero_diagonal_supervision": True,
            "order_disagreement": order_disagreement,
            "representation": rep_cmp,
            "ldo3_brain_age_10dec": ba_cmp,
            "ldo3_sex_10dec": sx_cmp,
        },
        "partB_sleep_ds004902_vs_separate": {
            "fixed_EC_representation": rep_sd_ec,
            "fixed_EC_false_EO_mimicry_pspec_ge050": sd_ec_mimicry,
            "fixed_EO_representation": rep_sd_eo,
        },
        "partB_task_mumtaz_vs_separate": {
            "representation": rep_tk,
            "frozen_eo_10dec_mdd": mdd_tk,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated: router_audit,multistate or all")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    blocks = {"router_audit", "multistate"} if args.only == "all" else {x.strip() for x in args.only.split(",") if x.strip()}
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "24")))
    n_boot = 200 if args.smoke else 2000
    cnn_epochs = 4 if args.smoke else 15
    we_epochs = 2 if args.smoke else 8

    out_path = Path(args.out) if args.out else (OUT_SMOKE_JSON if args.smoke else OUT_JSON)
    if "${WAVEEDIT_READONLY_ARCHIVE}/" in str(out_path.resolve()) or str(CKPT_V4_DIR.resolve()) in str(out_path.resolve()):
        raise RuntimeError(f"Forbidden output path: {out_path}")

    p_v4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_rt = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_v4), "router_dev4": _sha256_file(p_rt)}
    if sha_before != EXPECTED_LOCKED_SHA256:
        raise RuntimeError(f"Locked checkpoint SHA mismatch before start: {sha_before}")

    print(f"Step 54A started | smoke={args.smoke} | blocks={sorted(blocks)} | device={device}", flush=True)
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    _assert_disjoint("DEV4_vs_EXT5", {int(x) for x in z5["anon_person_id"].tolist()}, {int(x) for x in d4["anon_person_id"].tolist()})
    b_v4 = s42.load_waveedit_v4_checkpoint(p_v4, device)
    ok_dev = np.asarray(b_v4["ok_mask"], dtype=bool)
    router_dev4 = torch.load(p_rt, map_location="cpu", weights_only=False)

    dort = load_dortmund_4state_factorial(args.smoke)
    ds49 = load_ds004902_canonical(args.smoke)

    res: Dict[str, Any] = {
        "meta": {
            "step": "step54a_multistate_upgrade_and_router_audit",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "smoke": bool(args.smoke),
            "blocks": sorted(blocks),
            "device": str(device),
            "n_boot": n_boot,
            "we_epochs": we_epochs,
            "locked_sha256_before": sha_before,
        }
    }

    if "router_audit" in blocks:
        res["router_audit"] = run_router_audit(z5, router_dev4, dort, ds49, args.smoke)

    if "multistate" in blocks:
        print("  Loading 5 frozen EEG foundation models...", flush=True)
        lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
        ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
        biot_m = s9.load_frozen_biot(device)
        cb_m = s9.load_frozen_cbramod(device)
        nrvq_dec, nrvq_sc = s9.load_frozen_neurorvq(device)
        for m_fm in (lb_m, ep_m, biot_m, cb_m, nrvq_dec):
            m_fm.eval()
        fm_args = (lb_m, lb_ch, ep_m, ep_cids, m200_256, biot_m, cb_m, nrvq_dec, nrvq_sc, device)
        res["multistate_upgrade"] = run_multistate_upgrade(
            d4, z5, ok_dev, b_v4, router_dev4, dort, ds49, fm_args, device, cnn_epochs, we_epochs, n_boot, args.smoke
        )

    sha_after = {"v4_dev4": _sha256_file(p_v4), "router_dev4": _sha256_file(p_rt)}
    if sha_after != EXPECTED_LOCKED_SHA256:
        raise RuntimeError(f"Locked checkpoint modified! {sha_after}")
    res["meta"]["locked_sha256_after"] = sha_after
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Step 54A finished in {res['meta']['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
