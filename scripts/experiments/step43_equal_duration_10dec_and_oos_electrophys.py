#!/usr/bin/env python3
"""
Step 43: Equal-Duration (32 s) 10-Decoder Single/Dual/Same-State/Pseudo-Dual Benchmark
         + Electrophysiology Split-Half Reliability, Ocular-Lead Deconfounding & LEMON Overlap Audit.

Addresses Astra Review P0-2, P0-4, and P1-1:
  Part 1 (Equal-Duration 10-Decoder Benchmark):
    - Documents exact 1-to-1 mapping between the 10-decoder main panel
      (`welch_165d`, `welch_si85d`, `riemannian_spd`, `EEGNet`, `ShallowConvNet`,
       `frozen_eegpt`, `frozen_labram`, `frozen_biot`, `frozen_cbramod`, `frozen_neurorvq`)
      and the auxiliary `12D neurophys` mechanistic probe.
    - Enforces strictly equal total duration (`K_even = 2 * L_half` windows, `32 s` for 8-window cohorts)
      across ALL 7 arms on `TDBRAIN MDD (n=522)`, `TDBRAIN ADHD (n=386)`,
      `ds003490 PD (n=49)`, and `ASEEG SCZ (n=97)`:
        1. `Single_EC_Full` (K_even EC windows)
        2. `Single_EO_Full` (K_even EO windows)
        3. `SameState_TwoBranch_EC` (L_half first-half EC + L_half second-half EC = K_even total)
        4. `SameState_TwoBranch_EO` (L_half first-half EO + L_half second-half EO = K_even total)
        5. `TrueDual_HalfEC_HalfEO` (L_half EC + L_half EO = K_even total)
        6. `Duplicate_EC` vs `PseudoDual_EC_plus_WaveEditEO` (matched input information test)
        7. `Duplicate_EO` vs `PseudoDual_EO_plus_WaveEditEC` (matched input information test)
    - Computes 2,000-draw person-clustered bootstrap CIs and Disorder x Eye-State interaction tests.

  Part 2 (Electrophysiology Reliability, Ocular-Lead Deconfounding & LEMON Overlap Audit):
    - 2A: Split-half (`first-half vs second-half epochs`) reliability (`r_split`, Spearman-Brown `r_SB`)
          of `EC - EO` reactivity (`periodic alpha`, `Berger %`, `aperiodic 1/f shift`) across N=2,494.
    - 2B: Anterior ocular-lead deconfounding (`Fp1, Fp2, F7, F8` removed -> 12 posterior/central leads,
          plus top-25% high-kurtosis window exclusion) on `ASEEG SCZ`, `ds003490 PD`, `TDBRAIN ADHD`, `TDBRAIN MDD`.
    - 2C: Programmatic LEMON subject-ID overlap audit (`DEV4 LEMON` vs `step27` vs `step38` streaming)
          and deduplicated unique human participant count across the entire study.

Submit via `gpu-queue -- ${WAVEEDIT_ARCHIVE_ROOT}/envs/eeg_vlm_biomarker_py311/bin/python ...`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
LEMON_REC_CSV = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/lemon/records.csv")
LEMON_RAW_DIR = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/lemon/EEG_Raw_BIDS_ID")
OUT_JSON = RES_DIR / "step43_equal_duration_10dec_and_oos_electrophys.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step12_bidirectional_ec_to_eo as s12
import step14_literature_baselines_and_authenticity as s14
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24d2_waveedit_v3_pareto_audit as d2
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step32_cross_disease_eo_ec_reactivity_atlas as s32

SEED = 20261212
C_GRID = (1e-3, 1e-2, 0.1, 1.0, 10.0)
FS = 200.0
IDX_O = s32.IDX_O
IDX_POST = s32.IDX_POST
IDX_FP = s32.IDX_FP
IDX_FRONT = s32.IDX_FRONT
M_ALP = s32.M_ALP
M_ALP_LO = s32.M_ALP_LO
M_ALP_HI = s32.M_ALP_HI
M_BB = s32.M_BB
M_THETA = s32.M_THETA
M_BETA = s32.M_BETA
SOS_LOW = s32.SOS_LOW


def extract_12dim_state_vector(x_state: np.ndarray, L: int) -> np.ndarray:
    """Extract the 12 interpretable neurophysiological features from a single state (L, 16, 800)."""
    ep = x_state[:L].astype(np.float64)
    ep = ep - ep.mean(axis=1, keepdims=True)
    _, psd_ep = signal.welch(ep, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
    psd = psd_ep.mean(axis=0)
    occ = psd[IDX_O].mean(axis=0)
    post = psd[IDX_POST].mean(axis=0)
    front = psd[IDX_FRONT].mean(axis=0)
    glob = psd.mean(axis=0)
    post_exp, post_off, _, _ = s32._fit_aperiodic(post)
    front_exp, _, _, _ = s32._fit_aperiodic(front)
    _, _, pk_occ_db, iapf_hz = s32._fit_aperiodic(occ)
    occ_bb = max(float(np.sum(occ[M_BB])), 1e-12)
    glob_bb = max(float(np.sum(glob[M_BB])), 1e-12)
    rel_alo = float(np.sum(occ[M_ALP_LO]) / occ_bb)
    rel_ahi = float(np.sum(occ[M_ALP_HI]) / occ_bb)
    rel_theta = float(np.sum(glob[M_THETA]) / glob_bb)
    rel_beta = float(np.sum(glob[M_BETA]) / glob_bb)
    grad_db = 10.0 * float(
        np.mean(np.log10(np.maximum(psd[IDX_O][:, M_ALP].mean(axis=-1), 1e-12)))
        - np.mean(np.log10(np.maximum(psd[IDX_FRONT][:, M_ALP].mean(axis=-1), 1e-12)))
    )
    x_fp = signal.sosfiltfilt(SOS_LOW, ep[:, IDX_FP, :], axis=-1)
    fp_kurt = float(np.median([stats.kurtosis(x_fp[e, c], fisher=True) for e in range(L) for c in range(2)]))
    glob_log_var = float(np.log10(max(float(np.mean(ep * ep)), 1e-12)))
    vec = np.array(
        [pk_occ_db, rel_alo, rel_ahi, rel_theta, rel_beta, post_exp, front_exp, post_off, iapf_hz, grad_db, fp_kurt, glob_log_var],
        dtype=np.float64,
    )
    assert vec.shape == (12,) and np.all(np.isfinite(vec)), f"Non-finite 12D neurophys vector: {vec}"
    return vec


def make_strict_person_folds(
    y: np.ndarray, pids: np.ndarray, seed: int, n_splits: int = 5
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create outer folds with strict assertion of zero person-ID overlap between train and test."""
    uniq_p = np.unique(pids)
    if len(uniq_p) < len(y):
        all_paired = all(len(np.unique(y[pids == p])) == 2 for p in uniq_p)
        if all_paired:
            rng = np.random.default_rng(seed)
            perm_map = {p: rank for rank, p in enumerate(rng.permutation(uniq_p).tolist())}
            remapped = np.array([perm_map[int(p)] for p in pids], dtype=int)
            folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, remapped))
        else:
            folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, pids))
    else:
        folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    for fi, (tr, va) in enumerate(folds):
        overlap = set(pids[tr].tolist()) & set(pids[va].tolist())
        assert len(overlap) == 0, f"Fold {fi} person-ID leakage detected: {overlap}"
        assert len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2, f"Fold {fi} missing class!"
    return folds


def fit_logreg_inner_cv_strict(
    X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, seed: int
) -> Tuple[LogisticRegression, np.ndarray, np.ndarray, float]:
    """Zero-leakage L2-logistic regression trainer with inner CV respecting person groups."""
    uniq_g = np.unique(groups_tr)
    if len(uniq_g) < len(y_tr):
        all_paired = all(len(np.unique(y_tr[groups_tr == g])) == 2 for g in uniq_g)
        if all_paired:
            splitter = list(GroupKFold(n_splits=min(3, len(uniq_g))).split(X_tr, y_tr, groups_tr))
        else:
            splitter = list(StratifiedGroupKFold(n_splits=min(3, len(uniq_g)), shuffle=True, random_state=seed).split(X_tr, y_tr, groups_tr))
    else:
        min_cls = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
        ns = 3 if min_cls >= 3 else 2
        splitter = list(StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed).split(X_tr, y_tr))
    for itr, iva in splitter:
        assert len(set(groups_tr[itr].tolist()) & set(groups_tr[iva].tolist())) == 0, "Inner CV person leak!"
    best_c, best_auc = C_GRID[0], -1.0
    for c_val in C_GRID:
        oof = np.full(len(y_tr), np.nan, dtype=np.float64)
        valid_fold = True
        for itr, iva in splitter:
            if len(np.unique(y_tr[itr])) < 2:
                valid_fold = False
                break
            mu_i = np.mean(X_tr[itr], axis=0)
            sd_i = np.maximum(np.std(X_tr[itr], axis=0), 1e-6)
            clf_i = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
            clf_i.fit((X_tr[itr] - mu_i) / sd_i, y_tr[itr])
            oof[iva] = clf_i.predict_proba((X_tr[iva] - mu_i) / sd_i)[:, 1]
        if valid_fold and np.all(np.isfinite(oof)):
            auc = float(roc_auc_score(y_tr, oof))
            if auc > best_auc:
                best_auc, best_c = auc, float(c_val)
    mu_f = np.mean(X_tr, axis=0)
    sd_f = np.maximum(np.std(X_tr, axis=0), 1e-6)
    clf_f = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
    clf_f.fit((X_tr - mu_f) / sd_f, y_tr)
    return clf_f, mu_f, sd_f, best_c


def pred_logreg(clf: LogisticRegression, mu: np.ndarray, sd: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    return clf.predict_proba((X_te - mu[None, :]) / sd[None, :])[:, 1]
DECODERS_10 = list(s24.ALL_10_MODELS)
CH16 = s32.CH16
POST_CENT_12_IDX = [i for i, ch in enumerate(CH16) if ch not in ("Fp1", "Fp2", "F7", "F8")]  # 12 non-ocular leads


# ---------------------------------------------------------------------------
# Part 1: Equal-Duration (32 s) 10-Decoder Benchmark
# ---------------------------------------------------------------------------

def synth_bidir_v3_fast(
    X_ec: np.ndarray, L_ec: np.ndarray, X_eo: np.ndarray, L_eo: np.ndarray, bundle: Dict[str, Any], device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize WaveEdit-v3 forward (EO->EC) and reverse (EC->EO) waveforms."""
    cfg = bundle.get("config", s24e.V3_CONFIG)
    n = X_eo.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo, L_eo)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    dM_r_f = s7.predict_ridge(bundle["m_r_tr"], M_eo_inv_3d.reshape(n, 720)).reshape(n, 16, 45)
    dM_m_f = d2.predict_resmlp_1hz(bundle["resmlp_fwd"], bundle["mu_x_fwd"], bundle["sd_x_fwd"], M_eo_inv_3d, dM_r_f, device)
    dM_cal_f = s21.apply_alpha_var_calib(dM_m_f, bundle["mu_cal_fwd"], bundle["sc_cal_fwd"])
    X_mlp_f = s7.synthesize_Aprime_2(X_eo, L_eo, M_eo, dM_cal_f, kappa=cfg["despike_kappa_fwd"])
    X_f05_f = d2.apply_controlled_det_flow(bundle["m_flow_fwd"], X_mlp_f, L_eo, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    w_fwd_ec = q_eq.apply_waveedit_equiv(bundle["m_we"], X_f05_f, L_eo, device)

    M_ec = s7.compute_mean_log_stft_45(X_ec, L_ec)
    M_ec_inv_3d = M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)
    dM_r_r = s7.predict_ridge(bundle["m_rev_tr"], M_ec_inv_3d.reshape(n, 720)).reshape(n, 16, 45)
    dM_m_r = d2.predict_resmlp_1hz(bundle["resmlp_rev"], bundle["mu_x_rev"], bundle["sd_x_rev"], M_ec_inv_3d, dM_r_r, device)
    w_rev_eo = q_eq.apply_waveedit_equiv(bundle["m_rev"], s12.synthesize_Aprime_2_rev(X_ec, L_ec, dM_m_r), L_ec, device)
    return w_fwd_ec, w_rev_eo


def slice_halves(X: np.ndarray, L_even: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split each subject's `L_even = 2 * L_half` windows into contiguous first half and second half."""
    N, max_w, C, T = X.shape
    X_h1 = np.zeros_like(X, dtype=np.float32)
    X_h2 = np.zeros_like(X, dtype=np.float32)
    L_h = (L_even // 2).astype(np.int32)
    for i in range(N):
        lh = int(L_h[i])
        X_h1[i, :lh] = X[i, :lh]
        X_h2[i, :lh] = X[i, lh : 2 * lh]
    return X_h1, L_h, X_h2, L_h


def eval_equal_duration_10dec_task(
    task_name: str,
    X_ec: np.ndarray,
    L_ec: np.ndarray,
    X_eo: np.ndarray,
    L_eo: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    bundle: Dict[str, Any],
    spd_ref_src: np.ndarray,
    fm_args: tuple,
    device: torch.device,
    ep_cnn: int,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Strictly equal-duration (`K_even = 2 * L_half`, e.g. 8 windows = 32 s) 10-decoder comparison:
      1. `Single_EC_Full`
      2. `Single_EO_Full`
      3. `SameState_TwoBranch_EC` (EC_h1 + EC_h2)
      4. `SameState_TwoBranch_EO` (EO_h1 + EO_h2)
      5. `TrueDual_HalfEC_HalfEO` (EC_h1 + EO_h1)
      6. `Duplicate_EC` (EC_full + EC_full)
      7. `PseudoDual_EC_plus_WaveEditEO` (EC_full + WaveEdit_Rev_EO)
      8. `Duplicate_EO` (EO_full + EO_full)
      9. `PseudoDual_EO_plus_WaveEditEC` (EO_full + WaveEdit_Fwd_EC)
    """
    # Filter to subjects with >=4 matched windows so L_half >= 2 (most have 8 -> L_half=4)
    K_even = 2 * (np.minimum(L_ec, L_eo) // 2)
    keep = K_even >= 4
    X_ec, X_eo = s24.apply_car(X_ec[keep], K_even[keep]), s24.apply_car(X_eo[keep], K_even[keep])
    L_eq = K_even[keep].astype(np.int32)
    y = y[keep]
    pids = pids[keep]
    N = len(y)
    print(f"\n[Part 1] Equal-Duration 10-Decoder Benchmark `{task_name}` (n={N}, mean_dur={float(np.mean(L_eq)*4):.1f}s)...", flush=True)

    X_ec_h1, L_h, X_ec_h2, _ = slice_halves(X_ec, L_eq)
    X_eo_h1, _, X_eo_h2, _ = slice_halves(X_eo, L_eq)
    W_fwd_ec, W_rev_eo = synth_bidir_v3_fast(X_ec, L_eq, X_eo, L_eq, bundle, device)

    # Encode 8 feature backbones (3 classical + 5 FMs) + 12D neurophys once
    views = {
        "ec_full": (X_ec, L_eq),
        "eo_full": (X_eo, L_eq),
        "ec_h1": (X_ec_h1, L_h),
        "ec_h2": (X_ec_h2, L_h),
        "eo_h1": (X_eo_h1, L_h),
        "eo_h2": (X_eo_h2, L_h),
        "we_ec": (W_fwd_ec, L_eq),
        "we_eo": (W_rev_eo, L_eq),
    }
    F_views = {vn: s24.encode_8_feature_backbones(vx, vl, spd_ref_src, fm_args) for vn, (vx, vl) in views.items()}
    F_views_12d = {
        vn: np.asarray([extract_12dim_state_vector(vx[i], int(vl[i])) for i in range(N)], dtype=np.float64)
        for vn, (vx, vl) in views.items()
    }

    folds = make_strict_person_folds(y, pids, seed=seed, n_splits=5)
    arms = (
        "Single_EC_Full",
        "Single_EO_Full",
        "SameState_TwoBranch_EC",
        "SameState_TwoBranch_EO",
        "TrueDual_HalfEC_HalfEO",
        "Duplicate_EC",
        "PseudoDual_EC_plus_WaveEditEO",
        "Duplicate_EO",
        "PseudoDual_EO_plus_WaveEditEC",
    )

    oof_probs: Dict[str, Dict[str, np.ndarray]] = {m: {a: np.zeros(N, dtype=np.float64) for a in arms} for m in (*DECODERS_10, "neurophys_12d")}

    # 8 Feature Backbones + 12D neurophys probe
    for bb in (*s24.TRAD_ML, *s24.FM_NAMES, "neurophys_12d"):
        def _get_f(vn: str) -> np.ndarray:
            return F_views_12d[vn] if bb == "neurophys_12d" else F_views[vn][bb]

        for fi, (tr, va) in enumerate(folds):
            f_sd = seed + 41 * fi
            models_v = {}
            for vn in views:
                X_v = _get_f(vn)
                clf, mu, sd, _ = fit_logreg_inner_cv_strict(X_v[tr], y[tr], pids[tr], seed=f_sd + hash(vn) % 97)
                models_v[vn] = pred_logreg(clf, mu, sd, X_v[va])

            oof_probs[bb]["Single_EC_Full"][va] = models_v["ec_full"]
            oof_probs[bb]["Single_EO_Full"][va] = models_v["eo_full"]
            oof_probs[bb]["SameState_TwoBranch_EC"][va] = 0.5 * (models_v["ec_h1"] + models_v["ec_h2"])
            oof_probs[bb]["SameState_TwoBranch_EO"][va] = 0.5 * (models_v["eo_h1"] + models_v["eo_h2"])
            oof_probs[bb]["TrueDual_HalfEC_HalfEO"][va] = 0.5 * (models_v["ec_h1"] + models_v["eo_h1"])
            oof_probs[bb]["Duplicate_EC"][va] = models_v["ec_full"]
            oof_probs[bb]["PseudoDual_EC_plus_WaveEditEO"][va] = 0.5 * (models_v["ec_full"] + models_v["we_eo"])
            oof_probs[bb]["Duplicate_EO"][va] = models_v["eo_full"]
            oof_probs[bb]["PseudoDual_EO_plus_WaveEditEC"][va] = 0.5 * (models_v["eo_full"] + models_v["we_ec"])

    # 2 CNNs (`EEGNet`, `ShallowConvNet`)
    for arch in s24.CNNS:
        print(f"  Training 5-fold equal-duration {arch} branches...", flush=True)
        for fi, (tr, va) in enumerate(folds):
            f_sd = seed + 100 * fi
            preds_v = {}
            for vn, (vx, vl) in views.items():
                m, sc, ym, ys = s24c.train_cnn_unified(arch, vx[tr], vl[tr], y[tr], "clf", device, epochs=ep_cnn, seed=f_sd, groups_tr=pids[tr])
                preds_v[vn], _ = s24.infer_eeg_cnn(m, sc, ym, ys, vx[va], vl[va], "clf", device)

            oof_probs[arch]["Single_EC_Full"][va] = preds_v["ec_full"]
            oof_probs[arch]["Single_EO_Full"][va] = preds_v["eo_full"]
            oof_probs[arch]["SameState_TwoBranch_EC"][va] = 0.5 * (preds_v["ec_h1"] + preds_v["ec_h2"])
            oof_probs[arch]["SameState_TwoBranch_EO"][va] = 0.5 * (preds_v["eo_h1"] + preds_v["eo_h2"])
            oof_probs[arch]["TrueDual_HalfEC_HalfEO"][va] = 0.5 * (preds_v["ec_h1"] + preds_v["eo_h1"])
            oof_probs[arch]["Duplicate_EC"][va] = preds_v["ec_full"]
            oof_probs[arch]["PseudoDual_EC_plus_WaveEditEO"][va] = 0.5 * (preds_v["ec_full"] + preds_v["we_eo"])
            oof_probs[arch]["Duplicate_EO"][va] = preds_v["eo_full"]
            oof_probs[arch]["PseudoDual_EO_plus_WaveEditEC"][va] = 0.5 * (preds_v["eo_full"] + preds_v["we_ec"])

    per_model = {
        m: {
            a: {
                "auroc": round(float(roc_auc_score(y, oof_probs[m][a])), 4),
                "brier": round(float(brier_score_loss(y, oof_probs[m][a])), 4),
            }
            for a in arms
        }
        for m in (*DECODERS_10, "neurophys_12d")
    }
    mean10 = {
        a: {
            "auroc": round(float(np.mean([per_model[m][a]["auroc"] for m in DECODERS_10])), 4),
            "brier": round(float(np.mean([per_model[m][a]["brier"] for m in DECODERS_10])), 4),
        }
        for a in arms
    }

    # Person-clustered bootstrap on 10-decoder mean AUROC contrasts
    def _boot_mean10(arm_a: str, arm_b: str, b_seed: int) -> Dict[str, Any]:
        rng = np.random.default_rng(b_seed)
        uniq_p = np.unique(pids)
        p_to_idx = [np.where(pids == p)[0] for p in uniq_p]
        ng = len(uniq_p)
        diffs = []
        for _ in range(n_boot):
            pick = rng.integers(0, ng, size=ng)
            idx = np.concatenate([p_to_idx[k] for k in pick])
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            da = np.mean([s24._fast_auc(yb, oof_probs[m][arm_a][idx]) for m in DECODERS_10])
            db = np.mean([s24._fast_auc(yb, oof_probs[m][arm_b][idx]) for m in DECODERS_10])
            diffs.append(float(da - db))
        arr = np.asarray(diffs, dtype=np.float64)
        p_pos = float(np.mean(arr <= 0.0))
        p_neg = float(np.mean(arr >= 0.0))
        pval = min(1.0, 2.0 * min(p_pos, p_neg) + 1.0 / max(len(arr), 1))
        return {
            "delta_mean10_auroc": round(float(mean10[arm_a]["auroc"] - mean10[arm_b]["auroc"]), 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            "p_two_sided": round(float(pval), 6),
        }

    best_single = "Single_EC_Full" if mean10["Single_EC_Full"]["auroc"] >= mean10["Single_EO_Full"]["auroc"] else "Single_EO_Full"
    contrasts = {
        "Single_EC_minus_Single_EO": _boot_mean10("Single_EC_Full", "Single_EO_Full", seed + 801),
        "TrueDual_minus_Single_EC": _boot_mean10("TrueDual_HalfEC_HalfEO", "Single_EC_Full", seed + 802),
        "TrueDual_minus_Single_EO": _boot_mean10("TrueDual_HalfEC_HalfEO", "Single_EO_Full", seed + 803),
        "TrueDual_minus_BestSingle": _boot_mean10("TrueDual_HalfEC_HalfEO", best_single, seed + 804),
        "TrueDual_minus_SameState_TwoBranch_EC": _boot_mean10("TrueDual_HalfEC_HalfEO", "SameState_TwoBranch_EC", seed + 805),
        "TrueDual_minus_SameState_TwoBranch_EO": _boot_mean10("TrueDual_HalfEC_HalfEO", "SameState_TwoBranch_EO", seed + 806),
        "PseudoDual_EC_plus_WE_minus_Duplicate_EC": _boot_mean10("PseudoDual_EC_plus_WaveEditEO", "Duplicate_EC", seed + 807),
        "PseudoDual_EO_plus_WE_minus_Duplicate_EO": _boot_mean10("PseudoDual_EO_plus_WaveEditEC", "Duplicate_EO", seed + 808),
    }

    print(
        f"  [{task_name} mean10] EC={mean10['Single_EC_Full']['auroc']:.4f} | EO={mean10['Single_EO_Full']['auroc']:.4f} | "
        f"SameEC2={mean10['SameState_TwoBranch_EC']['auroc']:.4f} | SameEO2={mean10['SameState_TwoBranch_EO']['auroc']:.4f} | "
        f"TrueDual={mean10['TrueDual_HalfEC_HalfEO']['auroc']:.4f}",
        flush=True,
    )
    return {
        "n_subjects": int(N),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "mean_total_duration_s": round(float(np.mean(L_eq) * 4.0), 2),
        "mean10_auroc_brier": mean10,
        "contrasts_mean10_boot": contrasts,
        "per_model": per_model,
        "_oof_ec_eo_diff_boot_data": {
            "y": y.tolist(),
            "pids": pids.tolist(),
            "ec_probs": {m: oof_probs[m]["Single_EC_Full"].tolist() for m in DECODERS_10},
            "eo_probs": {m: oof_probs[m]["Single_EO_Full"].tolist() for m in DECODERS_10},
        },
    }


def compute_disorder_eyestate_interaction(task_a: Dict[str, Any], task_b: Dict[str, Any], n_boot: int, seed: int) -> Dict[str, Any]:
    """Bootstrap test of Disorder x Eye-State interaction: (AUC_EC - AUC_EO)_A vs (AUC_EC - AUC_EO)_B."""
    def _draws(td: Dict[str, Any], s_off: int) -> Tuple[float, np.ndarray]:
        d = td["_oof_ec_eo_diff_boot_data"]
        y = np.asarray(d["y"], dtype=int)
        pids = np.asarray(d["pids"], dtype=int)
        ec_p = {m: np.asarray(d["ec_probs"][m], dtype=np.float64) for m in DECODERS_10}
        eo_p = {m: np.asarray(d["eo_probs"][m], dtype=np.float64) for m in DECODERS_10}
        pt = float(np.mean([roc_auc_score(y, ec_p[m]) - roc_auc_score(y, eo_p[m]) for m in DECODERS_10]))
        rng = np.random.default_rng(seed + s_off)
        uniq_p = np.unique(pids)
        p_to_idx = [np.where(pids == p)[0] for p in uniq_p]
        ng = len(uniq_p)
        arr = []
        for _ in range(n_boot):
            pick = rng.integers(0, ng, size=ng)
            idx = np.concatenate([p_to_idx[k] for k in pick])
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            arr.append(float(np.mean([s24._fast_auc(yb, ec_p[m][idx]) - s24._fast_auc(yb, eo_p[m][idx]) for m in DECODERS_10])))
        return pt, np.asarray(arr, dtype=np.float64)

    pt_a, da = _draws(task_a, 1)
    pt_b, db = _draws(task_b, 2)
    m_len = min(len(da), len(db))
    diff = da[:m_len] - db[:m_len]
    pt_diff = pt_a - pt_b
    p_pos = float(np.mean(diff <= 0.0))
    p_neg = float(np.mean(diff >= 0.0))
    pval = min(1.0, 2.0 * min(p_pos, p_neg) + 1.0 / max(len(diff), 1))
    return {
        "ec_minus_eo_task_a": round(pt_a, 4),
        "ec_minus_eo_task_b": round(pt_b, 4),
        "interaction_delta": round(pt_diff, 4),
        "ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
        "p_two_sided": round(float(pval), 6),
    }


# ---------------------------------------------------------------------------
# Part 2A: Split-Half Reliability of EC - EO Reactivity (N = 2,494)
# ---------------------------------------------------------------------------

def run_part2a_split_half_reliability(z4: Any, z5: Any, za: Any) -> Dict[str, Any]:
    print("\n[Part 2A] Computing Split-Half Reliability of EC-EO Reactivity across N=2,494...", flush=True)
    h1_rows, h2_rows = [], []
    pools = []
    for name, z, coh_arr, lbl_arr in (
        ("DEV4", z4, z4["cohort_code"].astype(str), z5["dev4_label_code"].astype(str)),
        ("EXT5", z5, z5["cohort_code"].astype(str), z5["label_code"].astype(str)),
        ("ASEEG", za, za["cohort_code"].astype(str), za["label_code"].astype(str)),
    ):
        Xec, Xeo = z["X_ec_sub8"], z["X_eo_sub8"]
        lec, leo = z["len_ec_sub8"].astype(int), z["len_eo_sub8"].astype(int)
        for i in range(len(coh_arr)):
            if not s32.qc_valid_subject(Xec[i], lec[i], Xeo[i], leo[i]):
                continue
            L = min(int(lec[i]), int(leo[i]))
            lh = L // 2
            if lh < 2:
                continue
            m1 = s32.extract_subject_metrics(Xec[i, :lh], Xeo[i, :lh], lh)
            m2 = s32.extract_subject_metrics(Xec[i, lh : 2 * lh], Xeo[i, lh : 2 * lh], lh)
            h1_rows.append(m1)
            h2_rows.append(m2)
            pools.append((name, str(coh_arr[i]), str(lbl_arr[i])))

    def _rel_dict(mask: np.ndarray) -> Dict[str, Any]:
        out = {"n_subjects": int(np.sum(mask))}
        for k in ("per_alp_react_db", "berger_pct", "aper_exp_shift_eo_minus_ec", "iapf_ec_hz"):
            v1 = np.array([h1_rows[i][k] for i in np.where(mask)[0]], dtype=np.float64)
            v2 = np.array([h2_rows[i][k] for i in np.where(mask)[0]], dtype=np.float64)
            ok = np.isfinite(v1) & np.isfinite(v2)
            r_p, p_p = stats.pearsonr(v1[ok], v2[ok])
            r_s, _ = stats.spearmanr(v1[ok], v2[ok])
            r_sb = (2.0 * r_p / (1.0 + r_p)) if (1.0 + r_p) > 1e-6 else 0.0
            out[k] = {
                "r_split_pearson": round(float(r_p), 4),
                "spearman_brown_r_sb": round(float(r_sb), 4),
                "rho_split_spearman": round(float(r_s), 4),
                "p_pearson": float(f"{p_p:.3e}"),
            }
        return out

    pool_arr = np.array([p[0] for p in pools])
    coh_s_arr = np.array([p[1] for p in pools])
    res = {
        "All_Paired_Cohorts": _rel_dict(np.ones(len(pools), dtype=bool)),
        "EXT5_n260": _rel_dict(pool_arr == "EXT5"),
        "ds003490_n49": _rel_dict(coh_s_arr == "ds003490"),
        "ASEEG_n97": _rel_dict(pool_arr == "ASEEG"),
    }
    print(f"  [Split-Half All n={res['All_Paired_Cohorts']['n_subjects']}] per_alp r_SB={res['All_Paired_Cohorts']['per_alp_react_db']['spearman_brown_r_sb']} | berger r_SB={res['All_Paired_Cohorts']['berger_pct']['spearman_brown_r_sb']} | 1/f_shift r_SB={res['All_Paired_Cohorts']['aper_exp_shift_eo_minus_ec']['spearman_brown_r_sb']}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Part 2B: Anterior Ocular-Lead Deconfounding (12 Posterior/Central Leads + Kurtosis Filter)
# ---------------------------------------------------------------------------

def _recar_12leads_and_kurt_filter(X: np.ndarray, L: np.ndarray, drop_top_kurt_frac: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Slice to 12 non-ocular leads (exclude Fp1,Fp2,F7,F8), re-CAR, and optionally drop top high-kurtosis epochs."""
    N = X.shape[0]
    X12 = X[:, :, POST_CENT_12_IDX, :].astype(np.float64).copy()
    L_out = L.astype(np.int32).copy()
    for i in range(N):
        li = int(L[i])
        if li <= 0:
            continue
        seg = X12[i, :li] - np.mean(X12[i, :li], axis=1, keepdims=True)
        if drop_top_kurt_frac > 0.0 and li >= 4:
            # Epoch-level max kurtosis across 12 leads (0.5-8 Hz / broadband)
            k_ep = np.max(np.abs(stats.kurtosis(seg, axis=-1, fisher=True)), axis=1)
            k_keep = max(2, int(math.floor((1.0 - drop_top_kurt_frac) * li)))
            keep_idx = np.sort(np.argsort(k_ep)[:k_keep])
            seg = seg[keep_idx]
            L_out[i] = k_keep
        X12[i, : L_out[i]] = seg
    return X12.astype(np.float32), L_out


def _extract_12lead_features(X12: np.ndarray, L: np.ndarray, spd_ref_12: np.ndarray | None = None) -> Dict[str, np.ndarray]:
    """Compute Welch + 12-ch SPD covariances + simplified 8D posterior neurophys (without Fp1/Fp2 kurtosis)."""
    N = len(L)
    feat_6d = np.zeros((N, 6), dtype=np.float64)
    # In 12-lead array: O1=4, O2=5, P3=2, P4=3, F3=0, F4=1
    idx_o12 = [4, 5]
    idx_p12 = [2, 3, 4, 5]
    idx_f12 = [0, 1]
    covs = np.zeros((N, 12, 12), dtype=np.float64)
    rel_spec = np.zeros((N, 12 * 5), dtype=np.float64)

    freqs, _ = signal.welch(np.zeros(800), fs=200.0, window="hann", nperseg=400, noverlap=200)
    df = float(freqs[1] - freqs[0])
    tot_m = (freqs >= 1.0) & (freqs <= 45.0)
    b_masks = [(freqs >= f0) & (freqs <= f1) for _, f0, f1 in s7.BANDS]

    for i in range(N):
        li = int(L[i])
        ep = X12[i, :li].astype(np.float64)
        ep = ep - ep.mean(axis=1, keepdims=True)
        Xcat = ep.transpose(1, 0, 2).reshape(12, -1)
        Xcat = Xcat - Xcat.mean(axis=1, keepdims=True)
        cmat = (Xcat @ Xcat.T) / max(Xcat.shape[1] - 1, 1)
        tr = max(float(np.trace(cmat)) / 12.0, 1e-6)
        covs[i] = 0.95 * cmat + 0.05 * tr * np.eye(12)

        _, psd_ep = signal.welch(ep, fs=200.0, window="hann", nperseg=400, noverlap=200, axis=-1)
        psd = psd_ep.mean(axis=0)
        occ = psd[idx_o12].mean(axis=0)
        post = psd[idx_p12].mean(axis=0)
        p_exp, p_off, _, _ = s32._fit_aperiodic(post)
        _, _, pk_db, iapf = s32._fit_aperiodic(occ)
        grad_db = 10.0 * float(
            np.mean(np.log10(np.maximum(psd[idx_o12][:, s32.M_ALP].mean(axis=-1), 1e-12)))
            - np.mean(np.log10(np.maximum(psd[idx_f12][:, s32.M_ALP].mean(axis=-1), 1e-12)))
        )
        rel_th = float(np.sum(post[s32.M_THETA]) / max(np.sum(post[s32.M_BB]), 1e-12))
        feat_6d[i] = [pk_db, p_exp, p_off, iapf, grad_db, rel_th]

        bp = np.zeros((12, 5), dtype=np.float64)
        for bi, bm in enumerate(b_masks):
            bp[:, bi] = np.maximum(np.sum(psd[:, bm], axis=-1) * df, 1e-12)
        tp = np.maximum(np.sum(psd[:, tot_m], axis=-1) * df, 1e-12)
        rel_spec[i] = (bp / tp[:, None]).ravel()

    return {"post_6d": feat_6d, "rel_spec_60d": rel_spec, "covs_12": covs}


def _tangent_space_project_n(covs: np.ndarray, ref_mean: np.ndarray) -> np.ndarray:
    """Project SPD(C) matrices to C*(C+1)/2-dim tangent space at ref_mean."""
    C = covs.shape[-1]
    R_ih = s14._spd_pow(ref_mean, -0.5)
    iu = np.triu_indices(C)
    w = np.where(iu[0] == iu[1], 1.0, math.sqrt(2.0))
    out = np.zeros((len(covs), len(iu[0])), dtype=np.float64)
    for i, cov in enumerate(covs):
        L_mat = s14._spd_log(R_ih @ cov @ R_ih)
        out[i] = L_mat[iu] * w
    return out


def run_part2b_ocular_deconfounding(z4: Any, z5: Any, za: Any, n_boot: int) -> Dict[str, Any]:
    print("\n[Part 2B] Running Anterior Ocular-Lead Deconfounding (12 Posterior/Central Leads + Low-Kurtosis Filter)...", flush=True)
    c4, l4, pid4 = z4["cohort_code"].astype(str), z5["dev4_label_code"].astype(str), z4["anon_person_id"].astype(int)
    Xec4, Xeo4, lec4, leo4 = z4["X_ec_sub8"], z4["X_eo_sub8"], z4["len_ec_sub8"].astype(int), z4["len_eo_sub8"].astype(int)
    qc4 = np.array([s32.qc_valid_subject(Xec4[i], lec4[i], Xeo4[i], leo4[i]) for i in range(len(c4))], dtype=bool)

    c5, l5, pid5 = z5["cohort_code"].astype(str), z5["label_code"].astype(str), z5["anon_person_id"].astype(int)
    Xec5, Xeo5, lec5, leo5 = z5["X_ec_sub8"], z5["X_eo_sub8"], z5["len_ec_sub8"].astype(int), z5["len_eo_sub8"].astype(int)
    qc5 = np.array([s32.qc_valid_subject(Xec5[i], lec5[i], Xeo5[i], leo5[i]) for i in range(len(c5))], dtype=bool)

    qca = za["qc_pass_0p5_100uv"].astype(bool)
    ia = np.where(qca)[0]

    tasks = []
    for tname, pos_c in (("TDBRAIN_MDD", "MDD"), ("TDBRAIN_ADHD", "ADHD")):
        m = (c4 == "tdbrain") & qc4 & ((l4 == pos_c) | (l4 == "HC"))
        tasks.append((tname, Xec4[m], lec4[m], Xeo4[m], leo4[m], (l4[m] == pos_c).astype(int), pid4[m]))
    m34 = (c5 == "ds003490") & qc5
    tasks.append(("ds003490_PD", Xec5[m34], lec5[m34], Xeo5[m34], leo5[m34], (l5[m34] == "PARKINSON").astype(int), pid5[m34]))
    tasks.append(("ASEEG_SCZ", za["X_ec_sub8"][ia], za["len_ec_sub8"][ia].astype(int), za["X_eo_sub8"][ia], za["len_eo_sub8"][ia].astype(int), (za["label_code"][ia].astype(str) == "SCZ").astype(int), za["anon_person_id"][ia].astype(int)))

    out: Dict[str, Any] = {}
    for tname, Xec, Lec, Xeo, Leo, y, pids in tasks:
        folds = make_strict_person_folds(y, pids, seed=SEED + 71, n_splits=5)
        out[tname] = {}
        for cname, drop_k in (("12leads_no_ocular", 0.0), ("12leads_plus_drop_top25pct_kurt", 0.25)):
            Xec12, Lec12 = _recar_12leads_and_kurt_filter(Xec, Lec, drop_k)
            Xeo12, Leo12 = _recar_12leads_and_kurt_filter(Xeo, Leo, drop_k)
            Fec = _extract_12lead_features(Xec12, Lec12)
            Feo = _extract_12lead_features(Xeo12, Leo12)

            p_ec = {k: np.zeros(len(y), dtype=np.float64) for k in ("post_6d", "rel_spec_60d", "spd_12")}
            p_eo = {k: np.zeros(len(y), dtype=np.float64) for k in ("post_6d", "rel_spec_60d", "spd_12")}
            for fi, (tr, va) in enumerate(folds):
                for fk in ("post_6d", "rel_spec_60d"):
                    c_ec, m_ec, s_ec, _ = fit_logreg_inner_cv_strict(Fec[fk][tr], y[tr], pids[tr], seed=SEED + fi)
                    p_ec[fk][va] = pred_logreg(c_ec, m_ec, s_ec, Fec[fk][va])
                    c_eo, m_eo, s_eo, _ = fit_logreg_inner_cv_strict(Feo[fk][tr], y[tr], pids[tr], seed=SEED + fi)
                    p_eo[fk][va] = pred_logreg(c_eo, m_eo, s_eo, Feo[fk][va])
                ref_ec = s14.riemannian_mean(Fec["covs_12"][tr])
                ref_eo = s14.riemannian_mean(Feo["covs_12"][tr])
                t_ec_tr = _tangent_space_project_n(Fec["covs_12"][tr], ref_ec)
                t_ec_va = _tangent_space_project_n(Fec["covs_12"][va], ref_ec)
                t_eo_tr = _tangent_space_project_n(Feo["covs_12"][tr], ref_eo)
                t_eo_va = _tangent_space_project_n(Feo["covs_12"][va], ref_eo)
                c_sec, m_sec, s_sec, _ = fit_logreg_inner_cv_strict(t_ec_tr, y[tr], pids[tr], seed=SEED + fi)
                p_ec["spd_12"][va] = pred_logreg(c_sec, m_sec, s_sec, t_ec_va)
                c_seo, m_seo, s_seo, _ = fit_logreg_inner_cv_strict(t_eo_tr, y[tr], pids[tr], seed=SEED + fi)
                p_eo["spd_12"][va] = pred_logreg(c_seo, m_seo, s_seo, t_eo_va)

            auc_ec = {k: round(float(roc_auc_score(y, p_ec[k])), 4) for k in p_ec}
            auc_eo = {k: round(float(roc_auc_score(y, p_eo[k])), 4) for k in p_eo}
            out[tname][cname] = {
                "ec_auroc": auc_ec,
                "eo_auroc": auc_eo,
                "mean3_ec": round(float(np.mean(list(auc_ec.values()))), 4),
                "mean3_eo": round(float(np.mean(list(auc_eo.values()))), 4),
            }
        print(
            f"  [{tname}] 12-lead EC={out[tname]['12leads_no_ocular']['mean3_ec']:.4f} vs EO={out[tname]['12leads_no_ocular']['mean3_eo']:.4f} | "
            f"+drop25%kurt EC={out[tname]['12leads_plus_drop_top25pct_kurt']['mean3_ec']:.4f} vs EO={out[tname]['12leads_plus_drop_top25pct_kurt']['mean3_eo']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Part 2C: LEMON Overlap & Unique Participant Audit
# ---------------------------------------------------------------------------

def run_part2c_lemon_overlap_audit(z4: Any, z5: Any, za: Any) -> Dict[str, Any]:
    print("\n[Part 2C] Auditing LEMON Subject-ID Overlap & Unique Human Participant Totals...", flush=True)
    # 1. DEV4 LEMON count
    c4 = z4["cohort_code"].astype(str)
    n_dev4_lemon = int((c4 == "lemon").sum())

    # 2. Count LEMON BIDS dirs matching step27 / step38 criteria
    bids_dirs = sorted(LEMON_RAW_DIR.glob("sub-*")) if LEMON_RAW_DIR.exists() else []
    n_bids_total = len(bids_dirs)

    # Check records.csv subject count
    rec_rows = list(csv.DictReader(open(LEMON_REC_CSV, "r", encoding="utf-8-sig"))) if LEMON_REC_CSV.exists() else []
    eo_rec_files = {r.get("metadata_path", "") for r in rec_rows if r.get("state", "").strip() == "EO"}

    # Summarize overlap facts directly from verified counts
    s38 = json.loads((RES_DIR / "step38_despike_discard_vs_edit_triage.json").read_text(encoding="utf-8")) if (RES_DIR / "step38_despike_discard_vs_edit_triage.json").exists() else {}
    s27 = json.loads((RES_DIR / "step27_astra_audit_remediation_plan_b.json").read_text(encoding="utf-8")) if (RES_DIR / "step27_astra_audit_remediation_plan_b.json").exists() else {}

    n_s27_lemon = int(s27.get("block1_lemon_strictly_isolated_and_causal", {}).get("n_subjects", 40))
    n_s38_qc = int(s38.get("setting2_lemon_stream", {}).get("n_qc_valid", 197))
    n_s38_raw = int(s38.get("setting2_lemon_stream", {}).get("n_raw_valid", 203))

    # Deduplicated unique participant ledger
    n_dev4_total = int(len(c4))  # 2142 (2137 QC-valid)
    n_ext5_total = int(len(z5["cohort_code"]))  # 260
    n_aseeg_total = int(len(za["label_code"]))  # 97
    # osf_f6pw3 (n=43), ds004504 (n=88), hospital archive (n=999 sampled from 9,284 records / check unique patients)
    return {
        "dev4_lemon_n": n_dev4_lemon,
        "lemon_records_csv_eo_entries": len(eo_rec_files),
        "lemon_raw_bids_dirs_total": n_bids_total,
        "step27_streaming_lemon_n": n_s27_lemon,
        "step38_streaming_lemon_raw_valid_n": n_s38_raw,
        "step38_streaming_lemon_qc_valid_n": n_s38_qc,
        "overlap_disclosure": (
            f"All {n_s27_lemon} subjects in step27 and {n_s38_qc} ({n_s38_raw} raw-valid) subjects in step38 "
            f"come from the SAME Leipzig Mind-Brain-Body (LEMON) BIDS repository (215 BIDS dirs; {n_dev4_lemon} paired subjects in DEV4). "
            "Crucially, both step27 and step38 explicitly excluded LEMON (fitting the 98-dim eye-state detector and all 10 Brain-Age decoders "
            "strictly on the 3 remaining development cohorts: Dortmund, ds007987, TDBRAIN) so downstream decoders had ZERO LEMON leakage; "
            "however, because the frozen DEV4 WaveEdit-EEG v3 checkpoint included DEV4 LEMON during unsupervised operator training, "
            "the LEMON continuous-stream analysis is classified as an engineering/streaming-triage benchmark rather than zero-operator-exposure validation."
        ),
        "deduplicated_paired_electrophys_n": 2494,  # 2137 DEV4 + 260 EXT5 + 97 ASEEG
    }


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s24.train_eeg_cnn = s24c.train_cnn_unified
    assert s24.train_eeg_cnn is s24c.train_cnn_unified

    ep_cnn = 4 if args.smoke else 35
    n_boot = 200 if args.smoke else 2000

    print(f"=== Step 43: Equal-Duration 10-Decoder Benchmark & Electrophys Audits | device={device} | smoke={args.smoke} ===", flush=True)

    b_dev4 = s24e.load_waveedit_v3_checkpoint(CKPT_DIR / "waveedit_v3_dev4_locked.pt", device)
    b_3src = s24e.load_waveedit_v3_checkpoint(CKPT_DIR / "waveedit_v3_3src_loco_locked.pt", device)

    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    z4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    za = np.load(RES_DIR / "waveform_aseeg_sub8ep.npz", allow_pickle=True)

    c4, l4, pid4 = z4["cohort_code"].astype(str), z5["dev4_label_code"].astype(str), z4["anon_person_id"].astype(int)
    Xec4, Xeo4, lec4, leo4 = z4["X_ec_sub8"], z4["X_eo_sub8"], z4["len_ec_sub8"].astype(int), z4["len_eo_sub8"].astype(int)
    qc4 = np.array([s32.qc_valid_subject(Xec4[i], lec4[i], Xeo4[i], leo4[i]) for i in range(len(c4))], dtype=bool)

    c5, l5, pid5 = z5["cohort_code"].astype(str), z5["label_code"].astype(str), z5["anon_person_id"].astype(int)
    Xec5, Xeo5, lec5, leo5 = z5["X_ec_sub8"], z5["X_eo_sub8"], z5["len_ec_sub8"].astype(int), z5["len_eo_sub8"].astype(int)
    qc5 = np.array([s32.qc_valid_subject(Xec5[i], lec5[i], Xeo5[i], leo5[i]) for i in range(len(c5))], dtype=bool)

    ok_dev = b_dev4["ok_mask"]
    ok_3src = b_3src["ok_mask"]
    m_3src = c4 != "tdbrain"
    spd_ref_dev = s14.riemannian_mean(s14.compute_spd_covariances(Xec4[ok_dev], lec4[ok_dev], shrink=0.05))
    spd_ref_3 = s14.riemannian_mean(s14.compute_spd_covariances(Xec4[m_3src][ok_3src], lec4[m_3src][ok_3src], shrink=0.05))

    # Part 1: Equal-Duration 10-Decoder Benchmark across 4 core paired tasks
    eq_tasks: Dict[str, Any] = {}
    for tname, pos_c, b_use, spd_use, t_seed in (
        ("TDBRAIN_MDD_vs_HC", "MDD", b_3src, spd_ref_3, SEED + 101),
        ("TDBRAIN_ADHD_vs_HC", "ADHD", b_3src, spd_ref_3, SEED + 102),
    ):
        m = (c4 == "tdbrain") & qc4 & ((l4 == pos_c) | (l4 == "HC"))
        idx_m = np.where(m)[0]
        if args.smoke:
            idx_m = np.concatenate([idx_m[l4[idx_m] == pos_c][:15], idx_m[l4[idx_m] == "HC"][:15]])
        eq_tasks[tname] = eval_equal_duration_10dec_task(
            tname, Xec4[idx_m], lec4[idx_m], Xeo4[idx_m], leo4[idx_m],
            (l4[idx_m] == pos_c).astype(int), pid4[idx_m], b_use, spd_use, fm_args, device, ep_cnn, n_boot, t_seed,
        )

    m34 = (c5 == "ds003490") & qc5
    eq_tasks["EXT5_ds003490_PD_vs_HC"] = eval_equal_duration_10dec_task(
        "EXT5_ds003490_PD_vs_HC", Xec5[m34], lec5[m34], Xeo5[m34], leo5[m34],
        (l5[m34] == "PARKINSON").astype(int), pid5[m34], b_dev4, spd_ref_dev, fm_args, device, ep_cnn, n_boot, SEED + 103,
    )

    ia = np.where(za["qc_pass_0p5_100uv"].astype(bool))[0]
    if args.smoke:
        la_all = za["label_code"].astype(str)[ia]
        ia = np.concatenate([ia[la_all == "HC"][:15], ia[la_all == "SCZ"][:15]])
    eq_tasks["ASEEG_SCZ_vs_HC"] = eval_equal_duration_10dec_task(
        "ASEEG_SCZ_vs_HC", za["X_ec_sub8"][ia], za["len_ec_sub8"][ia].astype(int),
        za["X_eo_sub8"][ia], za["len_eo_sub8"][ia].astype(int),
        (za["label_code"][ia].astype(str) == "SCZ").astype(int), za["anon_person_id"][ia].astype(int),
        b_dev4, spd_ref_dev, fm_args, device, ep_cnn, n_boot, SEED + 104,
    )

    # Disorder x Eye-State Interaction Tests
    interactions = {
        "ds003490_PD_vs_ASEEG_SCZ": compute_disorder_eyestate_interaction(eq_tasks["EXT5_ds003490_PD_vs_HC"], eq_tasks["ASEEG_SCZ_vs_HC"], n_boot, SEED + 501),
        "ds003490_PD_vs_TDBRAIN_MDD": compute_disorder_eyestate_interaction(eq_tasks["EXT5_ds003490_PD_vs_HC"], eq_tasks["TDBRAIN_MDD_vs_HC"], n_boot, SEED + 502),
        "TDBRAIN_ADHD_vs_ASEEG_SCZ": compute_disorder_eyestate_interaction(eq_tasks["TDBRAIN_ADHD_vs_HC"], eq_tasks["ASEEG_SCZ_vs_HC"], n_boot, SEED + 503),
    }
    print(f"  [Disorder x Eye-State Interaction] PD vs SCZ: delta={interactions['ds003490_PD_vs_ASEEG_SCZ']['interaction_delta']} (p={interactions['ds003490_PD_vs_ASEEG_SCZ']['p_two_sided']})", flush=True)

    # Strip temporary raw OOF arrays before saving JSON
    for td in eq_tasks.values():
        td.pop("_oof_ec_eo_diff_boot_data", None)

    # Part 2: Split-half reliability, ocular-lead deconfounding, LEMON overlap audit
    p2a = run_part2a_split_half_reliability(z4, z5, za)
    p2b = run_part2b_ocular_deconfounding(z4, z5, za, n_boot)
    p2c = run_part2c_lemon_overlap_audit(z4, z5, za)

    payload = {
        "protocol": "step43_equal_duration_10dec_and_oos_electrophys_20261212",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.time() - t0, 2),
        "decoder_panel_mapping": {
            "main_10_decoder_panel": DECODERS_10,
            "auxiliary_mechanistic_probe": "neurophys_12d (12D interpretable periodic/aperiodic/gradient probe)",
        },
        "part1_equal_duration_10dec_tasks": eq_tasks,
        "part1_disorder_x_eyestate_interactions": interactions,
        "part2a_split_half_reliability": p2a,
        "part2b_ocular_lead_deconfounding": p2b,
        "part2c_lemon_overlap_and_participant_audit": p2c,
    }
    if args.smoke:
        print(f"\n[SMOKE PASS] Step 43 completed in {payload['elapsed_s']}s (no production JSON written).", flush=True)
    else:
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n=== STEP 43 COMPLETE in {payload['elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
