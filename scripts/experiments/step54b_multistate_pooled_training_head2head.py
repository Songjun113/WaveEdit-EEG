#!/usr/bin/env python3
"""
Step 54B: Strict Head-to-Head `Multi-State Pooled Training` vs `Frozen Single-State + WaveEdit-v4`
          Across External Brain-Age, 4 Neuropsychiatric Disease Cohorts, and Unseen 2-Hour Fatigue.

Enforces ALL Astra Gate-1/Gate-2 P0 invariants for fair pooled-training comparisons:
  1. Constant Unique Training Subjects N across arms:
     - `SingleState_Frozen_Raw`: Trained on N subjects' single reference state (N records); zero retraining.
     - `SingleState_Frozen_WaveEdit`: Same frozen single-state model + test-time locked WaveEdit-v4
       (`waveedit_v4_3src_loco_locked.pt` for TDBRAIN MDD/ADHD; `waveedit_v4_dev4_locked.pt` for EXT5/ASEEG -> ZERO leakage!).
     - `MultiState_Pooled_1N_50_50`: Same N unique subjects, each contributing EXACTLY ONE state (50% EC / 50% EO,
       stratified by label/cohort, averaged across 3 random assignment seeds) -> exact same sample count N!
     - `MultiState_Pooled_2N`: Same N unique subjects contributing BOTH EC and EO (2N records), with:
         * Equal participant loss mass (`sample_weight = 0.5` per record so each subject has total weight 1/N in Ridge/LogReg!)
         * Strictly subject-grouped inner CV (`GroupKFold` / `StratifiedGroupKFold` by canonical `pid` -> zero same-person inner leakage!)
         * Equal optimizer update count in CNNs (`epochs_2n = max(1, round(cnn_epochs / 2))` as matched-update arm, plus full-epoch 2N arm!)
     - `MultiState_Pooled_2N_plus_WaveEdit`: Frozen 2N pooled model + test-time WaveEdit-v4 on mismatched state.
  2. Shared 2,000 paired subject-level bootstrap indices across ALL arms per benchmark.

Benchmarks (`--only` comma-separated: b1_ext5,b2_diseases,b3_unseen_fatigue or all):
  b1_ext5          : DEV4 -> EXT5 (n=260) Brain-Age across all 10 decoders (EO MAE, EC MAE, within-subject |pred(EC)-pred(EO)| drift).
  b2_diseases      : 4 paired clinical cohorts (TDBRAIN MDD n=514, TDBRAIN ADHD n=385, ASEEG SCZ n=97, EXT5 ds003490 PD n=49)
                     under strict 5-fold subject-grouped CV across BOTH reference directions (EC-trained -> EO & EO-trained -> EC),
                     quantifying BOTH mismatched-state recovery AND dominant-state dilution from pooling!
  b3_unseen_fatigue: Unseen Deployment State Stress Test — LDO3 (ZERO Dortmund!) EC-only vs Pooled(EC+EO) evaluated on
                     Dortmund 2-Hour Cognitive Fatigue (Post_EC & Post_EO, n=600), testing whether EC+EO pooling protects
                     against an unanticipated physiological state, contrasted with context-triggered Fatigue WaveEdit!

Zero writes to /data0, spec/decisions.md, or locked checkpoints (SHA-256 verified before & after).
"""
from __future__ import annotations

import argparse
from datetime import datetime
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
OUT_JSON = RES_DIR / "step54b_multistate_pooled_training_head2head.json"
OUT_SMOKE_JSON = RES_DIR / "step54b_multistate_pooled_training_head2head_smoke.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step24_xyz_stage1_sota_audit as s24
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50
import step52_q1_q7_q8_q10_envelope_tta_crosspd_state2 as s52
import step53_non_eyestate_waveform_editing_spectrum as s53
import step54a_multistate_upgrade_and_router_audit as s54a

SEED = 20261214
ALL10_MODELS = s50.ALL10_MODELS
BACKBONES_8 = s50.BACKBONES_8
FM_NAMES = tuple(s24.FM_NAMES)
TRAD_ML = tuple(s24.TRAD_ML)
CNNS = tuple(s24.CNNS)

EXPECTED_LOCKED_SHA256 = {
    "v4_dev4": "c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199",
    "v4_3src": "4b13c6417e1d2cef4f7b1142d428c2993336357b3a46b2095e3d888bc8aec79a",
}


def _sha256_file(path: Path) -> str:
    return s53._sha256_file(path)


def _fit_10_reg_fair(
    X_tr: np.ndarray,
    L_tr: np.ndarray,
    y_tr: np.ndarray,
    f7_tr: Dict[str, np.ndarray],
    cov_tr: np.ndarray,
    device: torch.device,
    cnn_epochs: int,
    seed: int,
    groups: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fair 10-decoder regression trainer reusing pre-extracted 7-backbone features + SPD cov.
    - Strictly subject-grouped inner CV when `groups` is supplied (no same-person EC/EO inner split leakage!).
    - Equal participant loss mass via `sample_weight` (so 2N pooled subjects each contribute weight 1, not 2!).
    """
    n = len(y_tr)
    if groups is not None:
        inner_splits = list(GroupKFold(n_splits=5).split(np.arange(n), y_tr, groups))
    else:
        inner_splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.arange(n)))

    inner_tan = []
    for itr, iva in inner_splits:
        ref_i = s14.riemannian_mean(cov_tr[itr])
        inner_tan.append((s49._spd_tangent_general(cov_tr[itr], ref_i), s49._spd_tangent_general(cov_tr[iva], ref_i)))

    spd_ref = s14.riemannian_mean(cov_tr)
    tan_tr = s49._spd_tangent_general(cov_tr, spd_ref)
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    heads_8 = {}
    for bb in BACKBONES_8:
        best_a, best_mae = 100.0, 1e18
        for alpha in (1.0, 10.0, 100.0, 1000.0):
            p_oof = np.zeros(n, dtype=np.float64)
            for fi, (itr, iva) in enumerate(inner_splits):
                x_itr, x_iva = inner_tan[fi] if bb == "riemannian_spd" else (f7_tr[bb][itr], f7_tr[bb][iva])
                sc = StandardScaler().fit(x_itr)
                rg = Ridge(alpha=alpha)
                rg.fit(np.nan_to_num(sc.transform(x_itr)), y_tr[itr], sample_weight=sw[itr])
                p_oof[iva] = rg.predict(np.nan_to_num(sc.transform(x_iva)))
            mae_a = float(np.average(np.abs(p_oof - y_tr), weights=sw))
            if mae_a < best_mae:
                best_mae, best_a = mae_a, alpha
        X_full = tan_tr if bb == "riemannian_spd" else f7_tr[bb]
        sc_f = StandardScaler().fit(X_full)
        rg_f = Ridge(alpha=best_a)
        rg_f.fit(np.nan_to_num(sc_f.transform(X_full)), y_tr, sample_weight=sw)
        heads_8[bb] = (sc_f, rg_f, float(best_a))

    cnns = {}
    for ci, arch in enumerate(CNNS):
        cnns[arch] = s24.train_eeg_cnn(arch, X_tr, L_tr, y_tr, "reg", device, epochs=cnn_epochs, seed=seed + 31 * (ci + 1))

    return {"spd_ref": spd_ref, "heads_8": heads_8, "cnns": cnns}


def _fit_10_clf_fair(
    X_tr: np.ndarray,
    L_tr: np.ndarray,
    y_tr: np.ndarray,
    f7_tr: Dict[str, np.ndarray],
    cov_tr: np.ndarray,
    device: torch.device,
    cnn_epochs: int,
    seed: int,
    groups: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fair 10-decoder binary classifier trainer reusing pre-extracted features.
    - Strictly subject-grouped StratifiedGroupKFold inner CV when `groups` is supplied!
    - Equal participant loss mass via `sample_weight`!
    """
    n = len(y_tr)
    if groups is not None:
        u_g = np.unique(groups)
        n_sp = min(3, len(u_g))
        try:
            inner_splits = list(StratifiedGroupKFold(n_splits=n_sp).split(np.arange(n), y_tr, groups))
        except Exception:
            inner_splits = list(GroupKFold(n_splits=n_sp).split(np.arange(n), y_tr, groups))
    else:
        n_sp = min(3, int(np.min(np.bincount(y_tr))))
        inner_splits = list(StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed).split(np.zeros(n), y_tr)) if n_sp >= 2 else []

    inner_tan = []
    for itr, iva in inner_splits:
        ref_i = s14.riemannian_mean(cov_tr[itr])
        inner_tan.append((s49._spd_tangent_general(cov_tr[itr], ref_i), s49._spd_tangent_general(cov_tr[iva], ref_i)))

    spd_ref = s14.riemannian_mean(cov_tr)
    tan_tr = s49._spd_tangent_general(cov_tr, spd_ref)
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    heads_8 = {}
    for bb in BACKBONES_8:
        best_c, best_auc = 0.1, -1.0
        if inner_splits:
            for c_val in (0.01, 0.1, 1.0):
                p_oof = np.zeros(n, dtype=np.float64)
                for fi, (itr, iva) in enumerate(inner_splits):
                    x_itr, x_iva = inner_tan[fi] if bb == "riemannian_spd" else (f7_tr[bb][itr], f7_tr[bb][iva])
                    sc = StandardScaler().fit(x_itr)
                    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, random_state=seed)
                    clf.fit(np.nan_to_num(sc.transform(x_itr)), y_tr[itr], sample_weight=sw[itr])
                    p_oof[iva] = clf.predict_proba(np.nan_to_num(sc.transform(x_iva)))[:, 1]
                auc_c = float(roc_auc_score(y_tr, p_oof, sample_weight=sw))
                if auc_c > best_auc:
                    best_auc, best_c = auc_c, c_val
        X_full = tan_tr if bb == "riemannian_spd" else f7_tr[bb]
        sc_f = StandardScaler().fit(X_full)
        clf_f = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, random_state=seed)
        clf_f.fit(np.nan_to_num(sc_f.transform(X_full)), y_tr, sample_weight=sw)
        heads_8[bb] = (sc_f, clf_f, float(best_c))

    cnns = {}
    for ci, arch in enumerate(CNNS):
        cnns[arch] = s24.train_eeg_cnn(arch, X_tr, L_tr, y_tr, "clf", device, epochs=cnn_epochs, seed=seed + 31 * (ci + 1))

    return {"spd_ref": spd_ref, "heads_8": heads_8, "cnns": cnns}


def _concat_f7(f7_a: Dict[str, np.ndarray], cov_a: np.ndarray, f7_b: Dict[str, np.ndarray], cov_b: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    return ({bb: np.concatenate([f7_a[bb], f7_b[bb]], axis=0) for bb in f7_a}, np.concatenate([cov_a, cov_b], axis=0))


def _slice_f7(f7_in: Dict[str, np.ndarray], cov_in: np.ndarray, idx: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    return ({bb: f7_in[bb][idx] for bb in f7_in}, cov_in[idx])


def _mix_1n_50_50(
    X_ec: np.ndarray, L_ec: np.ndarray, f7_ec: Dict[str, np.ndarray], cov_ec: np.ndarray,
    X_eo: np.ndarray, L_eo: np.ndarray, f7_eo: Dict[str, np.ndarray], cov_eo: np.ndarray,
    strat_key: np.ndarray, seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """Select EXACTLY ONE state per unique subject (50% EC / 50% EO, stratified by strat_key)."""
    rng = np.random.default_rng(seed)
    n = len(L_ec)
    use_eo = np.zeros(n, dtype=bool)
    for u in np.unique(strat_key):
        idx_u = np.flatnonzero(strat_key == u)
        perm = rng.permutation(idx_u)
        use_eo[perm[: len(perm) // 2]] = True
    X_m = np.where(use_eo[:, None, None, None], X_eo, X_ec)
    L_m = np.where(use_eo, L_eo, L_ec)
    f7_m = {bb: np.where(use_eo[:, None], f7_eo[bb], f7_ec[bb]) for bb in f7_ec}
    cov_m = np.where(use_eo[:, None, None], cov_eo, cov_ec)
    return X_m, L_m, f7_m, cov_m


# =============================================================================
# BENCHMARK 1: DEV4 -> EXT5 (n=260) Brain-Age + Within-Subject EO-EC Drift
# =============================================================================

def run_b1_ext5_brain_age(
    d4: Any, z5: Any, ok_dev: np.ndarray, b_v4_dev4: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 54B | B1] DEV4 -> EXT5 (n=260) Brain-Age: Multi-State Pooled vs Frozen Single-State + WaveEdit-v4 ===", flush=True)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))[:60] if smoke else np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_tr = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_tr = d4["len_eo_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    pid_tr = d4["anon_person_id"][idx_dev].astype(int)
    coh_tr = np.array([str(c) for c in d4["cohort_code"][idx_dev].tolist()])

    n_e5 = 24 if smoke else len(z5["age"])
    xec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    lec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    leo5 = z5["len_eo_sub8"][:n_e5].astype(int)
    age5 = z5["age"][:n_e5].astype(np.float64)

    # Synthesize WaveEdit-v4 EO->EC once (locked DEV4 weights, ZERO EXT5 exposure!)
    w_v4_e5 = s24.apply_car(s42.synth_eo2ec_v4(xeo5, leo5, b_v4_dev4, device)["WaveEdit_v4_ZS"], leo5)

    # Pre-extract 7 stateless backbones + SPD cov ONCE for every array (huge speedup!)
    f7_ec_tr, cov_ec_tr = s50._extract_stateless_7_and_cov(xec_tr, lec_tr, fm_args)
    f7_eo_tr, cov_eo_tr = s50._extract_stateless_7_and_cov(xeo_tr, leo_tr, fm_args)
    f7_ec5, cov_ec5 = s50._extract_stateless_7_and_cov(xec5, lec5, fm_args)
    f7_eo5, cov_eo5 = s50._extract_stateless_7_and_cov(xeo5, leo5, fm_args)
    f7_v45, cov_v45 = s50._extract_stateless_7_and_cov(w_v4_e5, leo5, fm_args)

    # 1. SingleState_EC (N subjects, EC only)
    m_ec = _fit_10_reg_fair(xec_tr, lec_tr, age_tr, f7_ec_tr, cov_ec_tr, device, cnn_epochs, SEED + 10)
    p_ec_on_ec = s53._predict_10_from_precomputed_and_cnns(m_ec, xec5, lec5, (f7_ec5, cov_ec5), device, False)
    p_ec_on_eo = s53._predict_10_from_precomputed_and_cnns(m_ec, xeo5, leo5, (f7_eo5, cov_eo5), device, False)
    p_ec_on_v4 = s53._predict_10_from_precomputed_and_cnns(m_ec, w_v4_e5, leo5, (f7_v45, cov_v45), device, False)

    # 2. MultiState_Pooled_1N_50_50 (N unique subjects, N total records, averaged over 3 random assignments!)
    n_seeds_1n = 1 if smoke else 3
    p_1n_ec_list, p_1n_eo_list, p_1n_v4_list = [], [], []
    for sd_i in range(n_seeds_1n):
        Xm, Lm, f7m, covm = _mix_1n_50_50(xec_tr, lec_tr, f7_ec_tr, cov_ec_tr, xeo_tr, leo_tr, f7_eo_tr, cov_eo_tr, coh_tr, SEED + 20 + sd_i)
        m_1n = _fit_10_reg_fair(Xm, Lm, age_tr, f7m, covm, device, cnn_epochs, SEED + 30 + sd_i)
        p_1n_ec_list.append(s53._predict_10_from_precomputed_and_cnns(m_1n, xec5, lec5, (f7_ec5, cov_ec5), device, False))
        p_1n_eo_list.append(s53._predict_10_from_precomputed_and_cnns(m_1n, xeo5, leo5, (f7_eo5, cov_eo5), device, False))
        p_1n_v4_list.append(s53._predict_10_from_precomputed_and_cnns(m_1n, w_v4_e5, leo5, (f7_v45, cov_v45), device, False))
    p_1n_ec = {m: np.mean([d[m] for d in p_1n_ec_list], axis=0) for m in ALL10_MODELS}
    p_1n_eo = {m: np.mean([d[m] for d in p_1n_eo_list], axis=0) for m in ALL10_MODELS}
    p_1n_v4 = {m: np.mean([d[m] for d in p_1n_v4_list], axis=0) for m in ALL10_MODELS}

    # 3. MultiState_Pooled_2N (N unique subjects x 2 states = 2N records, subject weight 0.5 each, GroupKFold by pid!)
    X_2n = np.concatenate([xec_tr, xeo_tr], axis=0)
    L_2n = np.concatenate([lec_tr, leo_tr], axis=0)
    y_2n = np.concatenate([age_tr, age_tr], axis=0)
    g_2n = np.concatenate([pid_tr, pid_tr], axis=0)
    sw_2n = np.full(len(y_2n), 0.5, dtype=np.float64)
    f7_2n, cov_2n = _concat_f7(f7_ec_tr, cov_ec_tr, f7_eo_tr, cov_eo_tr)
    # 3a. Matched CNN update budget (half epochs) & 3b. Full-epoch 2N (conventional training)
    m_2n_match = _fit_10_reg_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, max(2, cnn_epochs // 2), SEED + 40, groups=g_2n, sample_weight=sw_2n)
    m_2n_full = _fit_10_reg_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, cnn_epochs, SEED + 41, groups=g_2n, sample_weight=sw_2n)

    p_2nm_ec = s53._predict_10_from_precomputed_and_cnns(m_2n_match, xec5, lec5, (f7_ec5, cov_ec5), device, False)
    p_2nm_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_match, xeo5, leo5, (f7_eo5, cov_eo5), device, False)
    p_2nf_ec = s53._predict_10_from_precomputed_and_cnns(m_2n_full, xec5, lec5, (f7_ec5, cov_ec5), device, False)
    p_2nf_eo = s53._predict_10_from_precomputed_and_cnns(m_2n_full, xeo5, leo5, (f7_eo5, cov_eo5), device, False)
    p_2nf_v4 = s53._predict_10_from_precomputed_and_cnns(m_2n_full, w_v4_e5, leo5, (f7_v45, cov_v45), device, False)

    # Summarize BOTH Test-EO performance, Test-EC performance, AND each model's own within-subject |pred(EC) - pred(EO)| drift!
    eo_arms = {
        "Oracle_SingleEC_on_EC": p_ec_on_ec,
        "SingleEC_Frozen_RawEO": p_ec_on_eo,
        "SingleEC_Frozen_WaveEditV4": p_ec_on_v4,
        "Pooled_1N_50_50_RawEO": p_1n_eo,
        "Pooled_1N_50_50_WaveEditV4": p_1n_v4,
        "Pooled_2N_MatchedUpd_RawEO": p_2nm_eo,
        "Pooled_2N_FullEpoch_RawEO": p_2nf_eo,
        "Pooled_2N_FullEpoch_WaveEditV4": p_2nf_v4,
    }
    own_ec_oracle = {
        "Oracle_SingleEC_on_EC": p_ec_on_ec,
        "SingleEC_Frozen_RawEO": p_ec_on_ec,
        "SingleEC_Frozen_WaveEditV4": p_ec_on_ec,
        "Pooled_1N_50_50_RawEO": p_1n_ec,
        "Pooled_1N_50_50_WaveEditV4": p_1n_ec,
        "Pooled_2N_MatchedUpd_RawEO": p_2nm_ec,
        "Pooled_2N_FullEpoch_RawEO": p_2nf_ec,
        "Pooled_2N_FullEpoch_WaveEditV4": p_2nf_ec,
    }
    cmp_eo = [
        ("SingleEC_Frozen_WaveEditV4", "SingleEC_Frozen_RawEO"),
        ("SingleEC_Frozen_WaveEditV4", "Pooled_1N_50_50_RawEO"),
        ("SingleEC_Frozen_WaveEditV4", "Pooled_2N_MatchedUpd_RawEO"),
        ("SingleEC_Frozen_WaveEditV4", "Pooled_2N_FullEpoch_RawEO"),
        ("Pooled_2N_FullEpoch_WaveEditV4", "Pooled_2N_FullEpoch_RawEO"),
        ("Pooled_2N_FullEpoch_RawEO", "SingleEC_Frozen_RawEO"),
    ]
    res_eo = s53._summarize_10dec_regression_and_drift(eo_arms, age5, "Oracle_SingleEC_on_EC", n_boot, SEED + 50, cmp_eo, per_arm_oracle=own_ec_oracle)

    ec_arms = {
        "SingleEC_on_EC": p_ec_on_ec,
        "Pooled_1N_50_50_on_EC": p_1n_ec,
        "Pooled_2N_MatchedUpd_on_EC": p_2nm_ec,
        "Pooled_2N_FullEpoch_on_EC": p_2nf_ec,
    }
    res_ec = s53._summarize_10dec_regression_and_drift(
        ec_arms, age5, "SingleEC_on_EC", n_boot, SEED + 55,
        [("Pooled_1N_50_50_on_EC", "SingleEC_on_EC"), ("Pooled_2N_FullEpoch_on_EC", "SingleEC_on_EC")],
    )

    print(
        f"  [B1 EXT5 n={n_e5} Test-EO MAE / Within-Subj Drift] "
        f"SingleEC_Raw={res_eo['arms']['SingleEC_Frozen_RawEO']['mean10_mae']:.2f}/{res_eo['arms']['SingleEC_Frozen_RawEO']['mean10_drift_vs_oracle']:.2f} | "
        f"SingleEC+V4={res_eo['arms']['SingleEC_Frozen_WaveEditV4']['mean10_mae']:.2f}/{res_eo['arms']['SingleEC_Frozen_WaveEditV4']['mean10_drift_vs_oracle']:.2f} | "
        f"Pool1N={res_eo['arms']['Pooled_1N_50_50_RawEO']['mean10_mae']:.2f}/{res_eo['arms']['Pooled_1N_50_50_RawEO']['mean10_drift_vs_oracle']:.2f} | "
        f"Pool2N_Full={res_eo['arms']['Pooled_2N_FullEpoch_RawEO']['mean10_mae']:.2f}/{res_eo['arms']['Pooled_2N_FullEpoch_RawEO']['mean10_drift_vs_oracle']:.2f} | "
        f"Pool2N+V4={res_eo['arms']['Pooled_2N_FullEpoch_WaveEditV4']['mean10_mae']:.2f}/{res_eo['arms']['Pooled_2N_FullEpoch_WaveEditV4']['mean10_drift_vs_oracle']:.2f}",
        flush=True,
    )
    return {"test_eo_and_within_subject_drift": res_eo, "test_native_ec_dilution_check": res_ec}


# =============================================================================
# BENCHMARK 2: 4 Clinical Disease Cohorts (MDD 514, ADHD 385, SCZ 97, PD 49)
# =============================================================================

def run_b2_four_diseases(
    b_v4_dev4: Dict[str, Any], b_v4_3src: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 54B | B2] 4 Clinical Disease Cohorts: Multi-State Pooled vs Frozen Single-State + WaveEdit-v4 ===", flush=True)
    zc4 = np.load(RES_DIR / "waveform_4cohorts_multiduration_cache.npz", allow_pickle=True)
    # P0-1 STRICT checkpoint mapping: TDBRAIN uses 3SRC (ZERO TDBRAIN); EXT5/ASEEG uses DEV4 (ZERO EXT5/ASEEG)!
    tasks = [
        ("TDBRAIN_MDD_vs_HC", "3src", b_v4_3src),
        ("TDBRAIN_ADHD_vs_HC", "3src", b_v4_3src),
        ("ASEEG_SCZ_vs_HC", "dev4", b_v4_dev4),
        ("EXT5_ds003490_PD_vs_HC", "dev4", b_v4_dev4),
    ]
    out_all: Dict[str, Any] = {}

    for tname, ckpt_tag, b_v4 in tasks:
        X_ec = zc4[f"{tname}__X_ec"][:, :8].astype(np.float32)
        L_ec = np.minimum(zc4[f"{tname}__n_ec"].astype(int), 8)
        X_eo = zc4[f"{tname}__X_eo"][:, :8].astype(np.float32)
        L_eo = np.minimum(zc4[f"{tname}__n_eo"].astype(int), 8)
        y = zc4[f"{tname}__y"].astype(int)
        pids = zc4[f"{tname}__pids"]

        if smoke:
            idx0 = np.flatnonzero(y == 0)[:15]
            idx1 = np.flatnonzero(y == 1)[:15]
            keep = np.sort(np.concatenate([idx0, idx1]))
            X_ec, L_ec, X_eo, L_eo, y, pids = X_ec[keep], L_ec[keep], X_eo[keep], L_eo[keep], y[keep], pids[keep]

        X_ec = s24.apply_car(X_ec, L_ec)
        X_eo = s24.apply_car(X_eo, L_eo)
        N = len(y)

        # Synthesize locked bidirectional WaveEdit-v4 waveforms once (strictly zero-exposure frozen editor!)
        W_eo2ec = s24.apply_car(s42.synth_eo2ec_v4(X_eo, L_eo, b_v4, device)["WaveEdit_v4_ZS"], L_eo)
        W_ec2eo = s24.apply_car(s42.synth_ec2eo_v4(X_ec, L_ec, b_v4, device), L_ec)

        # Pre-extract 7 stateless backbones + SPD cov ONCE for all 4 waveform arrays
        f7_ec, cov_ec = s50._extract_stateless_7_and_cov(X_ec, L_ec, fm_args)
        f7_eo, cov_eo = s50._extract_stateless_7_and_cov(X_eo, L_eo, fm_args)
        f7_eo2ec, cov_eo2ec = s50._extract_stateless_7_and_cov(W_eo2ec, L_eo, fm_args)
        f7_ec2eo, cov_ec2eo = s50._extract_stateless_7_and_cov(W_ec2eo, L_ec, fm_args)

        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 300).split(np.zeros(N), y))
        arm_names = (
            # Test on EO
            "SingleEC_on_RawEO", "SingleEC_on_WaveEdit_EO2EC",
            "SingleEO_Oracle_on_EO",
            "Pooled_1N_50_50_on_EO", "Pooled_2N_on_EO", "Pooled_2N_on_WaveEdit_EO2EC",
            # Test on EC
            "SingleEO_on_RawEC", "SingleEO_on_WaveEdit_EC2EO",
            "SingleEC_Oracle_on_EC",
            "Pooled_1N_50_50_on_EC", "Pooled_2N_on_EC", "Pooled_2N_on_WaveEdit_EC2EO",
        )
        preds = {a: {m: np.zeros(N, dtype=np.float64) for m in ALL10_MODELS} for a in arm_names}

        for fi, (tr, va) in enumerate(folds):
            # Assert zero subject overlap
            s54a._assert_disjoint(f"{tname}_fold{fi}", set(pids[va].tolist()), set(pids[tr].tolist()))

            f7_ec_tr, cov_ec_tr = _slice_f7(f7_ec, cov_ec, tr)
            f7_eo_tr, cov_eo_tr = _slice_f7(f7_eo, cov_eo, tr)
            f7_ec_va, cov_ec_va = _slice_f7(f7_ec, cov_ec, va)
            f7_eo_va, cov_eo_va = _slice_f7(f7_eo, cov_eo, va)
            f7_eo2ec_va, cov_eo2ec_va = _slice_f7(f7_eo2ec, cov_eo2ec, va)
            f7_ec2eo_va, cov_ec2eo_va = _slice_f7(f7_ec2eo, cov_ec2eo, va)

            m_ec = _fit_10_clf_fair(X_ec[tr], L_ec[tr], y[tr], f7_ec_tr, cov_ec_tr, device, cnn_epochs, SEED + 400 + fi)
            m_eo = _fit_10_clf_fair(X_eo[tr], L_eo[tr], y[tr], f7_eo_tr, cov_eo_tr, device, cnn_epochs, SEED + 410 + fi)

            # Pooled 1N (50/50 EC/EO per subject, averaged across 3 random assignments)
            n_sd = 1 if smoke else 3
            p1n_eo_l, p1n_ec_l = [], []
            for sdi in range(n_sd):
                Xm, Lm, f7m, covm = _mix_1n_50_50(X_ec[tr], L_ec[tr], f7_ec_tr, cov_ec_tr, X_eo[tr], L_eo[tr], f7_eo_tr, cov_eo_tr, y[tr], SEED + 420 + 10 * fi + sdi)
                m_1n = _fit_10_clf_fair(Xm, Lm, y[tr], f7m, covm, device, cnn_epochs, SEED + 450 + 10 * fi + sdi)
                p1n_eo_l.append(s53._predict_10_from_precomputed_and_cnns(m_1n, X_eo[va], L_eo[va], (f7_eo_va, cov_eo_va), device, True))
                p1n_ec_l.append(s53._predict_10_from_precomputed_and_cnns(m_1n, X_ec[va], L_ec[va], (f7_ec_va, cov_ec_va), device, True))

            # Pooled 2N (subject-weighted 0.5 + StratifiedGroupKFold by pid!)
            X_2n = np.concatenate([X_ec[tr], X_eo[tr]], axis=0)
            L_2n = np.concatenate([L_ec[tr], L_eo[tr]], axis=0)
            y_2n = np.concatenate([y[tr], y[tr]], axis=0)
            g_2n = np.concatenate([pids[tr], pids[tr]], axis=0)
            sw_2n = np.full(len(y_2n), 0.5, dtype=np.float64)
            f7_2n, cov_2n = _concat_f7(f7_ec_tr, cov_ec_tr, f7_eo_tr, cov_eo_tr)
            m_2n = _fit_10_clf_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, cnn_epochs, SEED + 490 + fi, groups=g_2n, sample_weight=sw_2n)

            fold_preds = {
                "SingleEC_on_RawEO": s53._predict_10_from_precomputed_and_cnns(m_ec, X_eo[va], L_eo[va], (f7_eo_va, cov_eo_va), device, True),
                "SingleEC_on_WaveEdit_EO2EC": s53._predict_10_from_precomputed_and_cnns(m_ec, W_eo2ec[va], L_eo[va], (f7_eo2ec_va, cov_eo2ec_va), device, True),
                "SingleEO_Oracle_on_EO": s53._predict_10_from_precomputed_and_cnns(m_eo, X_eo[va], L_eo[va], (f7_eo_va, cov_eo_va), device, True),
                "Pooled_1N_50_50_on_EO": {m: np.mean([d[m] for d in p1n_eo_l], axis=0) for m in ALL10_MODELS},
                "Pooled_2N_on_EO": s53._predict_10_from_precomputed_and_cnns(m_2n, X_eo[va], L_eo[va], (f7_eo_va, cov_eo_va), device, True),
                "Pooled_2N_on_WaveEdit_EO2EC": s53._predict_10_from_precomputed_and_cnns(m_2n, W_eo2ec[va], L_eo[va], (f7_eo2ec_va, cov_eo2ec_va), device, True),
                "SingleEO_on_RawEC": s53._predict_10_from_precomputed_and_cnns(m_eo, X_ec[va], L_ec[va], (f7_ec_va, cov_ec_va), device, True),
                "SingleEO_on_WaveEdit_EC2EO": s53._predict_10_from_precomputed_and_cnns(m_eo, W_ec2eo[va], L_ec[va], (f7_ec2eo_va, cov_ec2eo_va), device, True),
                "SingleEC_Oracle_on_EC": s53._predict_10_from_precomputed_and_cnns(m_ec, X_ec[va], L_ec[va], (f7_ec_va, cov_ec_va), device, True),
                "Pooled_1N_50_50_on_EC": {m: np.mean([d[m] for d in p1n_ec_l], axis=0) for m in ALL10_MODELS},
                "Pooled_2N_on_EC": s53._predict_10_from_precomputed_and_cnns(m_2n, X_ec[va], L_ec[va], (f7_ec_va, cov_ec_va), device, True),
                "Pooled_2N_on_WaveEdit_EC2EO": s53._predict_10_from_precomputed_and_cnns(m_2n, W_ec2eo[va], L_ec[va], (f7_ec2eo_va, cov_ec2eo_va), device, True),
            }
            for aname, pf in fold_preds.items():
                for m in ALL10_MODELS:
                    preds[aname][m][va] = pf[m]

        eo_subset = {k: preds[k] for k in ("SingleEC_on_RawEO", "SingleEC_on_WaveEdit_EO2EC", "SingleEO_Oracle_on_EO", "Pooled_1N_50_50_on_EO", "Pooled_2N_on_EO", "Pooled_2N_on_WaveEdit_EO2EC")}
        ec_subset = {k: preds[k] for k in ("SingleEO_on_RawEC", "SingleEO_on_WaveEdit_EC2EO", "SingleEC_Oracle_on_EC", "Pooled_1N_50_50_on_EC", "Pooled_2N_on_EC", "Pooled_2N_on_WaveEdit_EC2EO")}
        cmp_eo = [
            ("SingleEC_on_WaveEdit_EO2EC", "SingleEC_on_RawEO"),
            ("Pooled_1N_50_50_on_EO", "SingleEC_on_WaveEdit_EO2EC"),
            ("Pooled_2N_on_EO", "SingleEC_on_WaveEdit_EO2EC"),
            ("Pooled_2N_on_EO", "SingleEO_Oracle_on_EO"),
            ("Pooled_1N_50_50_on_EO", "SingleEO_Oracle_on_EO"),
        ]
        cmp_ec = [
            ("SingleEO_on_WaveEdit_EC2EO", "SingleEO_on_RawEC"),
            ("Pooled_1N_50_50_on_EC", "SingleEO_on_WaveEdit_EC2EO"),
            ("Pooled_2N_on_EC", "SingleEO_on_WaveEdit_EC2EO"),
            ("Pooled_2N_on_EC", "SingleEC_Oracle_on_EC"),
            ("Pooled_1N_50_50_on_EC", "SingleEC_Oracle_on_EC"),
        ]
        res_eo = s53._summarize_10dec_classification_and_drift(eo_subset, y, "SingleEO_Oracle_on_EO", n_boot, SEED + 500, cmp_eo)
        res_ec = s53._summarize_10dec_classification_and_drift(ec_subset, y, "SingleEC_Oracle_on_EC", n_boot, SEED + 510, cmp_ec)
        out_all[tname] = {"n": int(N), "n_pos": int(y.sum()), "editor_ckpt": ckpt_tag, "test_on_EO": res_eo, "test_on_EC": res_ec}
        print(
            f"  [B2 {tname:24s} n={N:3d}] "
            f"Test-EO: EC_Raw={res_eo['arms']['SingleEC_on_RawEO']['mean10_auroc']:.3f} EC+V4={res_eo['arms']['SingleEC_on_WaveEdit_EO2EC']['mean10_auroc']:.3f} "
            f"Pool1N={res_eo['arms']['Pooled_1N_50_50_on_EO']['mean10_auroc']:.3f} Pool2N={res_eo['arms']['Pooled_2N_on_EO']['mean10_auroc']:.3f} (EO_Orc={res_eo['arms']['SingleEO_Oracle_on_EO']['mean10_auroc']:.3f}) | "
            f"Test-EC: EO_Raw={res_ec['arms']['SingleEO_on_RawEC']['mean10_auroc']:.3f} EO+V4={res_ec['arms']['SingleEO_on_WaveEdit_EC2EO']['mean10_auroc']:.3f} "
            f"Pool1N={res_ec['arms']['Pooled_1N_50_50_on_EC']['mean10_auroc']:.3f} Pool2N={res_ec['arms']['Pooled_2N_on_EC']['mean10_auroc']:.3f} (EC_Orc={res_ec['arms']['SingleEC_Oracle_on_EC']['mean10_auroc']:.3f})",
            flush=True,
        )
    return out_all


# =============================================================================
# BENCHMARK 3: Unseen Deployment State Stress Test
#              LDO3 Pooled(EC+EO) vs SingleState_EC on Dortmund 2h Post-Fatigue (n=600)
# =============================================================================

def run_b3_unseen_fatigue_stress(
    d4: Any, ok_dev: np.ndarray, fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [STEP 54B | B3] Unseen Deployment State Stress Test: LDO3 Pooled(EC+EO) on Dortmund 2-Hour Fatigue ===", flush=True)
    dort = s54a.load_dortmund_4state_factorial(smoke)
    coh4 = np.array([str(c).strip().lower() for c in d4["cohort_code"].tolist()], dtype=object)
    allowed_ldo3 = {"ds007987", "lemon", "tdbrain"}
    m_dort = np.array([("dort" in str(c)) for c in coh4], dtype=bool)
    m_ldo3 = ok_dev & np.isin(coh4, list(allowed_ldo3)) & (~m_dort) & np.isfinite(d4["age"].astype(np.float64))
    idx_ldo3 = np.flatnonzero(m_ldo3)[:60] if smoke else np.flatnonzero(m_ldo3)
    s54a._assert_disjoint(
        "B3_LDO3_vs_Dortmund",
        {int(x) for x in d4["anon_person_id"][idx_ldo3].tolist()},
        {int(x) for x in d4["anon_person_id"][m_dort].tolist()},
    )

    xec_l = s24.apply_car(d4["X_ec_sub8"][idx_ldo3].astype(np.float32), d4["len_ec_sub8"][idx_ldo3].astype(int))
    lec_l = d4["len_ec_sub8"][idx_ldo3].astype(int)
    xeo_l = s24.apply_car(d4["X_eo_sub8"][idx_ldo3].astype(np.float32), d4["len_eo_sub8"][idx_ldo3].astype(int))
    leo_l = d4["len_eo_sub8"][idx_ldo3].astype(int)
    age_l = d4["age"][idx_ldo3].astype(np.float64)
    pid_l = d4["anon_person_id"][idx_ldo3].astype(int)
    coh_l = coh4[idx_ldo3]

    f7_ec_l, cov_ec_l = s50._extract_stateless_7_and_cov(xec_l, lec_l, fm_args)
    f7_eo_l, cov_eo_l = s50._extract_stateless_7_and_cov(xeo_l, leo_l, fm_args)

    m_ec = _fit_10_reg_fair(xec_l, lec_l, age_l, f7_ec_l, cov_ec_l, device, cnn_epochs, SEED + 700)
    m_eo = _fit_10_reg_fair(xeo_l, leo_l, age_l, f7_eo_l, cov_eo_l, device, cnn_epochs, SEED + 705)
    X_2n = np.concatenate([xec_l, xeo_l], axis=0)
    L_2n = np.concatenate([lec_l, leo_l], axis=0)
    y_2n = np.concatenate([age_l, age_l], axis=0)
    g_2n = np.concatenate([pid_l, pid_l], axis=0)
    sw_2n = np.full(len(y_2n), 0.5, dtype=np.float64)
    f7_2n, cov_2n = _concat_f7(f7_ec_l, cov_ec_l, f7_eo_l, cov_eo_l)
    m_2n = _fit_10_reg_fair(X_2n, L_2n, y_2n, f7_2n, cov_2n, device, cnn_epochs, SEED + 710, groups=g_2n, sample_weight=sw_2n)

    # Context-triggered Fatigue WaveEdit_Phys (5-fold subject-isolated OOF on Dortmund, strictly labeled as fatigue-trained adapter!)
    N_d = len(dort["pids"])
    dort_folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED + 300).split(np.arange(N_d)))
    w_post_ec_ed = np.zeros_like(dort["X_post_ec"])
    w_post_eo_ed = np.zeros_like(dort["X_post_eo"])
    for fi, (tr, va) in enumerate(dort_folds):
        w_post_ec_ed[va] = s53._fit_and_synth_waveedit_fold(
            dort["X_post_ec"][tr], dort["L_post_ec"][tr], dort["X_pre_ec"][tr], dort["L_pre_ec"][tr],
            dort["X_post_ec"][va], dort["L_post_ec"][va], device, 1, SEED + 720 + fi, run_neural=False,
        )["WaveEdit_Phys"]
        w_post_eo_ed[va] = s53._fit_and_synth_waveedit_fold(
            dort["X_post_eo"][tr], dort["L_post_eo"][tr], dort["X_pre_eo"][tr], dort["L_pre_eo"][tr],
            dort["X_post_eo"][va], dort["L_post_eo"][va], device, 1, SEED + 730 + fi, run_neural=False,
        )["WaveEdit_Phys"]

    ok_ad = np.isfinite(dort["age"])
    age_d = dort["age"][ok_ad]
    out_b3: Dict[str, Any] = {"ldo3_n_train": int(len(idx_ldo3)), "dortmund_n_eval": int(ok_ad.sum())}

    for eye_tag, m_single, x_pre, l_pre, x_post, l_post, w_ed in (
        ("fixed_EC", m_ec, dort["X_pre_ec"], dort["L_pre_ec"], dort["X_post_ec"], dort["L_post_ec"], w_post_ec_ed),
        ("fixed_EO", m_eo, dort["X_pre_eo"], dort["L_pre_eo"], dort["X_post_eo"], dort["L_post_eo"], w_post_eo_ed),
    ):
        f7_pr, cov_pr = s50._extract_stateless_7_and_cov(x_pre, l_pre, fm_args)
        f7_po, cov_po = s50._extract_stateless_7_and_cov(x_post, l_post, fm_args)
        f7_ed, cov_ed = s50._extract_stateless_7_and_cov(w_ed, l_post, fm_args)

        p_ec_pre = s53._predict_10_from_precomputed_and_cnns(m_single, x_pre, l_pre, (f7_pr, cov_pr), device, False)
        p_ec_post = s53._predict_10_from_precomputed_and_cnns(m_single, x_post, l_post, (f7_po, cov_po), device, False)
        p_ec_ed = s53._predict_10_from_precomputed_and_cnns(m_single, w_ed, l_post, (f7_ed, cov_ed), device, False)

        p_2n_pre = s53._predict_10_from_precomputed_and_cnns(m_2n, x_pre, l_pre, (f7_pr, cov_pr), device, False)
        p_2n_post = s53._predict_10_from_precomputed_and_cnns(m_2n, x_post, l_post, (f7_po, cov_po), device, False)
        p_2n_ed = s53._predict_10_from_precomputed_and_cnns(m_2n, w_ed, l_post, (f7_ed, cov_ed), device, False)

        arms = {
            "SingleEC_on_RealPre": {m: v[ok_ad] for m, v in p_ec_pre.items()},
            "SingleEC_on_RawPostFatigue": {m: v[ok_ad] for m, v in p_ec_post.items()},
            "SingleEC_on_FatigueWaveEdit": {m: v[ok_ad] for m, v in p_ec_ed.items()},
            "Pooled_EC_EO_2N_on_RealPre": {m: v[ok_ad] for m, v in p_2n_pre.items()},
            "Pooled_EC_EO_2N_on_RawPostFatigue": {m: v[ok_ad] for m, v in p_2n_post.items()},
            "Pooled_EC_EO_2N_on_FatigueWaveEdit": {m: v[ok_ad] for m, v in p_2n_ed.items()},
        }
        own_orc = {
            "SingleEC_on_RealPre": arms["SingleEC_on_RealPre"],
            "SingleEC_on_RawPostFatigue": arms["SingleEC_on_RealPre"],
            "SingleEC_on_FatigueWaveEdit": arms["SingleEC_on_RealPre"],
            "Pooled_EC_EO_2N_on_RealPre": arms["Pooled_EC_EO_2N_on_RealPre"],
            "Pooled_EC_EO_2N_on_RawPostFatigue": arms["Pooled_EC_EO_2N_on_RealPre"],
            "Pooled_EC_EO_2N_on_FatigueWaveEdit": arms["Pooled_EC_EO_2N_on_RealPre"],
        }
        cmps = [
            ("Pooled_EC_EO_2N_on_RawPostFatigue", "SingleEC_on_RawPostFatigue"),
            ("SingleEC_on_FatigueWaveEdit", "SingleEC_on_RawPostFatigue"),
            ("SingleEC_on_FatigueWaveEdit", "Pooled_EC_EO_2N_on_RawPostFatigue"),
            ("Pooled_EC_EO_2N_on_FatigueWaveEdit", "Pooled_EC_EO_2N_on_RawPostFatigue"),
        ]
        res_f = s53._summarize_10dec_regression_and_drift(arms, age_d, "SingleEC_on_RealPre", n_boot, SEED + 750, cmps, per_arm_oracle=own_orc)
        out_b3[eye_tag] = res_f
        print(
            f"  [B3 Unseen Fatigue {eye_tag}] MAE / FatigueDrift: "
            f"SingleEC_RawPost={res_f['arms']['SingleEC_on_RawPostFatigue']['mean10_mae']:.2f}/{res_f['arms']['SingleEC_on_RawPostFatigue']['mean10_drift_vs_oracle']:.2f} | "
            f"Pool2N(EC+EO)_RawPost={res_f['arms']['Pooled_EC_EO_2N_on_RawPostFatigue']['mean10_mae']:.2f}/{res_f['arms']['Pooled_EC_EO_2N_on_RawPostFatigue']['mean10_drift_vs_oracle']:.2f} | "
            f"SingleEC+FatigueEdit={res_f['arms']['SingleEC_on_FatigueWaveEdit']['mean10_mae']:.2f}/{res_f['arms']['SingleEC_on_FatigueWaveEdit']['mean10_drift_vs_oracle']:.2f} | "
            f"Pool2N+FatigueEdit={res_f['arms']['Pooled_EC_EO_2N_on_FatigueWaveEdit']['mean10_mae']:.2f}/{res_f['arms']['Pooled_EC_EO_2N_on_FatigueWaveEdit']['mean10_drift_vs_oracle']:.2f}",
            flush=True,
        )
    return out_b3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated: b1_ext5,b2_diseases,b3_unseen_fatigue or all")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    blocks = {"b1_ext5", "b2_diseases", "b3_unseen_fatigue"} if args.only == "all" else {x.strip() for x in args.only.split(",") if x.strip()}
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "24")))
    n_boot = 200 if args.smoke else 2000
    cnn_epochs = 4 if args.smoke else 15

    out_path = Path(args.out) if args.out else (OUT_SMOKE_JSON if args.smoke else OUT_JSON)
    if "${WAVEEDIT_READONLY_ARCHIVE}/" in str(out_path.resolve()) or str(CKPT_V4_DIR.resolve()) in str(out_path.resolve()):
        raise RuntimeError(f"Forbidden output path: {out_path}")

    p_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_3src = CKPT_V4_DIR / "waveedit_v4_3src_loco_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src)}
    if sha_before != EXPECTED_LOCKED_SHA256:
        raise RuntimeError(f"Locked checkpoint SHA mismatch before start: {sha_before}")

    print(f"Step 54B started | smoke={args.smoke} | blocks={sorted(blocks)} | device={device}", flush=True)
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    s54a._assert_disjoint("DEV4_vs_EXT5", {int(x) for x in z5["anon_person_id"].tolist()}, {int(x) for x in d4["anon_person_id"].tolist()})
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_dev4, device)
    b_v4_3src = s42.load_waveedit_v4_checkpoint(p_3src, device)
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
            "step": "step54b_multistate_pooled_training_head2head",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "smoke": bool(args.smoke),
            "blocks": sorted(blocks),
            "device": str(device),
            "n_boot": n_boot,
            "cnn_epochs": cnn_epochs,
            "locked_sha256_before": sha_before,
        }
    }
    if "b1_ext5" in blocks:
        res["b1_ext5_brain_age"] = run_b1_ext5_brain_age(d4, z5, ok_dev, b_v4_dev4, fm_args, device, cnn_epochs, n_boot, args.smoke)
    if "b2_diseases" in blocks:
        res["b2_four_diseases"] = run_b2_four_diseases(b_v4_dev4, b_v4_3src, fm_args, device, cnn_epochs, n_boot, args.smoke)
    if "b3_unseen_fatigue" in blocks:
        res["b3_unseen_fatigue"] = run_b3_unseen_fatigue_stress(d4, ok_dev, fm_args, device, cnn_epochs, n_boot, args.smoke)

    sha_after = {"v4_dev4": _sha256_file(p_dev4), "v4_3src": _sha256_file(p_3src)}
    if sha_after != EXPECTED_LOCKED_SHA256:
        raise RuntimeError(f"Locked checkpoint modified! {sha_after}")
    res["meta"]["locked_sha256_after"] = sha_after
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Step 54B finished in {res['meta']['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
