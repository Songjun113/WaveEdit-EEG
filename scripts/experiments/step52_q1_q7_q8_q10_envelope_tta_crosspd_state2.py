#!/usr/bin/env python3
"""
Step 52: Atomic Verification Suite Part 2 (Q1, Q7, Q8 External Cross-Center PD, Q9 Longitudinal Variance, Q10 Generalization Beyond Eye State).

Contract: spec/plans/eeg_waveform_editing/q1_q10_atomic_verification_contract_20261214.md

Blocks (`--only` comma-separated: b1,b2,b3,b4 or all):
  b1 [T1-4A | Q7]: 2x2 Spectral x Temporal-Envelope Causal Attribution Ablation on EXT5 (n=260 / adult4 n=211)
      across ALL 10 locked EC brain-age decoders (3 trad + 5 frozen FMs + 2 CNNs):
        - Oracle_EC, Raw_EO
        - M4b_Spec_RawEnv (14D biophysical spectrum + source envelope)
        - M4b_Spec_v4Env (14D biophysical spectrum + WaveEdit-v4 band-envelope dynamics)
        - v4_Spec_RawEnv (WaveEdit-v4 exact mean spectrum applied via stationary zero-phase FIR + source envelope)
        - v4_Spec_ShuffledEnv (WaveEdit-v4 exact mean spectrum with time-shuffled sub-frame envelope destroying alpha spindles)
        - WaveEdit_v4_ZS (Full WaveEdit-v4 spectrum + natural non-stationary envelope)
  b2 [T1-4B & T1-4C | Q7-Q8]:
      (2A) Fair 3-Tier Deployment Competition on EXT5 Brain Age (n=260 / adult4 n=211):
           Tier A (Single-Subject Unlabeled): Raw_EO, SingleSubj_EA, M4b_ZeroFIR, WaveEdit_v4_ZS
           Tier B (Target-Cohort Unlabeled): Cohort_EA (He & Wu 2020), Cohort_Recenter (RPA/Mean),
                  CNN_AdaBN (Li et al. 2018), WaveEdit_v4_plus_Recenter
           Tier C (Labeled Upper Bound): Oracle_EC, MultiState_Joint_EC_EO_Trained
      (2B) Bidirectional External Cross-Center + Cross-State PD Transfer (285 subjects total!):
           ds007526 EC (n=136: 108 PD / 28 HC) <-> ds004584 EO (n=149: 100 PD / 49 HC) across ALL 10 models
           with all 3 Tiers INCLUDING true entropy-minimization CNN_TENT (Wang et al. ICLR 2021, zero target labels!).
           (Explicitly documents site x eye-state confounding as a real deployment transfer benchmark.)
  b3 [T1-5 | Q10]: Second & Third Physiological States Generalization:
      (3A) ds004902 Alert (NS) vs Sleep Deprivation (SD) — STRICTLY FIXED EYE STATE (EO n<=71, EC n<=38):
           * Disjoint halves Half A -> Half B Oldham-deconfounded ladder (SplitHalf ceiling, M0, M1, M4b, M5, M6)
           * Cross-frequency falsification: Theta-Blind (4-8 Hz excised) & Alpha-Blind (7-14 Hz excised)
           * Behavioral vigilance substitutability (PVT, SSS, KSS, PANAS): NS-only vs NS+PredSD vs Real SD
           * Cross-state spectral mimicry audit: do locked DEV4 p_spec vs M4 eye-state detectors misclassify
             sleep-deprived closed-eyes EEG as eyes-open?
      (3B) Dortmund (n=608) Pre vs Post 2-Hour Cognitive Fatigue Battery (strictly fixed EC & fixed EO, person-isolated 5-fold CV, disjoint halves)
      (3C) Mumtaz (deduped n=44: 27 MDD / 17 HC) 3-State Rest (EC/EO) vs Visual Oddball Cognitive TASK disease discriminability & substitutability
  b4 [T2-3 | Q1 & Q9]: Longitudinal Individual Reactivity Stability & Variance Decomposition:
      (4A) Dortmund 5-Year Longitudinal Paired EC+EO (ses-1 vs ses-2, n=208): 5-year test-retest ICC(A,1) & Pearson r
           of within-subject EC->EO reactivity (occipital alpha, 1/f exponent, 1/f offset, periodic peak, SPD, 720D)
           + 5-year cross-session cross-state prediction (ses-1 EO -> ses-2 EC vs M0/M1).
      (4B) PsyEEG Multi-Visit Variance Decomposition (Visit 1 vs Visit 2 across multi-visit patients, zero PII):
           exact random-effects ANOVA within-patient (sigma^2_within) vs between-patient (sigma^2_between) variance
           and ICC(A,1) across Naive_All, Despike_Only, Discard_EO_pspec, Discard_EO_M4, Soft_DtE_pspec, M4_Soft_DtE.

Zero writes to /data0, spec/decisions.md, or locked checkpoints. Zero PII exported.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from datetime import datetime
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")
import numpy as np
import pandas as pd
from scipy import linalg, signal, stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
EXT_CACHE = RES_DIR / "ext_clinical_cache"
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
DS4902_ROOT = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg_route_b/ds004902")
DORTMUND_CSV = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/dortmund/records.csv")
OUT_JSON = RES_DIR / "step52_q1_q7_q8_q10_audit.json"
OUT_SMOKE_JSON = RES_DIR / "step52_q1_q7_q8_q10_audit_smoke.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step17_psyeeg_9284_hospital_deployment as s17
import step24_xyz_stage1_sota_audit as s24
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step25b_xyz_stage2_psyeeg_and_scaling_curve as s25b
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step48_mechanistic_predictability_audit as s48
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step50_p02_p04_age_matched_locked_and_leakage as s50
import step51_q4_q6_q8_q9_disentangle_safety_attribution as s51

SEED = 20261214
FS = 200.0
CH16 = tuple(s7.CH16)
OCC_IDX = [6, 7, 8, 9, 14, 15]
ALL10_MODELS = s50.ALL10_MODELS
BACKBONES_8 = s50.BACKBONES_8


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _icc_a1_and_var_decomp(x1: np.ndarray, x2: np.ndarray) -> Dict[str, Any]:
    """
    Two-way mixed absolute-agreement ICC(A,1) + one-way random-effects variance decomposition
    (sigma2_between, sigma2_within, total_var, within_share) on paired observations (x1, x2).
    """
    a = np.asarray(x1, dtype=np.float64)
    b = np.asarray(x2, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 3:
        return {"n": int(n), "icc_a1": None, "r": None, "sigma2_between": None, "sigma2_within": None}
    M = np.column_stack([a, b])
    k = 2.0
    gm = float(M.mean())
    row_m = M.mean(axis=1)
    col_m = M.mean(axis=0)
    ms_r = float(k * np.sum((row_m - gm) ** 2) / (n - 1))
    ms_c = float(n * np.sum((col_m - gm) ** 2) / (k - 1))
    ms_e = float(np.sum((M - row_m[:, None] - col_m[None, :] + gm) ** 2) / ((n - 1) * (k - 1)))
    denom_a1 = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e) / n)
    icc_a1 = float((ms_r - ms_e) / denom_a1) if denom_a1 > 1e-12 else 0.0

    # One-way random-effects variance decomposition: MSW = mean((a - b)^2 / 2), MSB = k * var(row_m)
    ms_w = float(np.mean(0.5 * (a - b) ** 2))
    sig2_w = ms_w
    sig2_b = max(0.0, (ms_r - ms_w) / k)
    tot = max(sig2_b + sig2_w, 1e-12)
    return {
        "n": int(n),
        "icc_a1": round(icc_a1, 4),
        "r": round(s49._safe_pearsonr(a, b), 4),
        "sigma2_between": round(sig2_b, 4),
        "sigma2_within": round(sig2_w, 4),
        "within_var_share": round(sig2_w / tot, 4),
        "abs_diff_mae": round(float(np.mean(np.abs(a - b))), 4),
    }


# =============================================================================
# Euclidean Alignment (He & Wu 2020), AdaBN (Li et al. 2018), TENT (Wang et al. 2021)
# =============================================================================

def _inv_sqrt_spd(R: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    R_sym = 0.5 * (R + R.T)
    tr = float(np.trace(R_sym)) / R_sym.shape[0]
    R_reg = R_sym + max(eps * tr, 1e-8) * np.eye(R_sym.shape[0])
    ew, ev = linalg.eigh(R_reg)
    ew = np.maximum(ew, 1e-8)
    return (ev @ np.diag(1.0 / np.sqrt(ew)) @ ev.T).astype(np.float64)


def _compute_mean_ea_cov(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Mean channel covariance matrix R_bar across all valid epochs in a cohort (He & Wu 2020)."""
    R_sum = np.zeros((16, 16), dtype=np.float64)
    n_tot = 0
    for i in range(len(X)):
        li = int(L[i])
        for e in range(li):
            w = X[i, e].astype(np.float64)
            w = w - w.mean(axis=0, keepdims=True)
            R_sum += (w @ w.T) / float(w.shape[-1])
            n_tot += 1
    return R_sum / max(n_tot, 1)


def apply_cohort_ea(X: np.ndarray, L: np.ndarray, R_ref: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Cohort-level Euclidean Alignment (unlabeled target cohort cov R_ref^{-1/2} X)."""
    Xc = s24.apply_car(X, L)
    R = _compute_mean_ea_cov(Xc, L) if R_ref is None else R_ref
    W = _inv_sqrt_spd(R).astype(np.float32)
    out = np.zeros_like(Xc, dtype=np.float32)
    for i in range(len(Xc)):
        li = int(L[i])
        if li > 0:
            y = np.einsum("cd,edt->ect", W, Xc[i, :li])
            out[i, :li] = y - y.mean(axis=1, keepdims=True)
    return out, R


def apply_single_subject_ea(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Single-subject zero-cohort Euclidean Alignment: each subject aligned strictly by its OWN covariance R_i^{-1/2} X_i."""
    Xc = s24.apply_car(X, L)
    out = np.zeros_like(Xc, dtype=np.float32)
    for i in range(len(Xc)):
        li = int(L[i])
        if li > 0:
            Ri = np.zeros((16, 16), dtype=np.float64)
            for e in range(li):
                w = Xc[i, e].astype(np.float64)
                Ri += (w @ w.T) / float(w.shape[-1])
            Ri /= float(li)
            Wi = _inv_sqrt_spd(Ri).astype(np.float32)
            y = np.einsum("cd,edt->ect", Wi, Xc[i, :li])
            out[i, :li] = y - y.mean(axis=1, keepdims=True)
    return out


def _collect_cnn_target_tensor(X_ep: np.ndarray, L: np.ndarray, scale: float) -> torch.Tensor:
    chunks = []
    for k in range(len(X_ep)):
        li = int(L[k])
        if li > 0:
            x = X_ep[k, :li].astype(np.float32)
            chunks.append(x - np.mean(x, axis=1, keepdims=True))
    return torch.from_numpy(np.concatenate(chunks, axis=0) / float(scale))


def adapt_cnn_adabn(
    model: nn.Module, scale: float, X_tgt: np.ndarray, L_tgt: np.ndarray, device: torch.device
) -> nn.Module:
    """Textbook AdaBN (Li et al. 2018): recompute BN running mean/var strictly on unlabeled target waveforms (zero labels, zero grad)."""
    m = copy.deepcopy(model).to(device)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.reset_running_stats()
            mod.momentum = None  # exact cumulative average over target cohort
            mod.train()
    xt = _collect_cnn_target_tensor(X_tgt, L_tgt, scale)
    with torch.no_grad():
        for i in range(0, len(xt), 64):
            _ = m.forward_features(xt[i : i + 64].to(device))
    m.eval()
    return m


def adapt_cnn_tent_binary(
    model: nn.Module, scale: float, X_tgt: np.ndarray, L_tgt: np.ndarray, device: torch.device, steps: int = 3, lr: float = 1e-3
) -> nn.Module:
    """
    Textbook TENT (Wang et al. ICLR 2021) for binary classification:
    optimize ONLY BatchNorm affine params (weight/bias) minimizing binary Shannon entropy on unlabeled target waveforms.
    """
    m = copy.deepcopy(model).to(device)
    m.eval()
    params = []
    for p in m.parameters():
        p.requires_grad_(False)
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.train()
            mod.requires_grad_(True)
            if mod.weight is not None:
                params.append(mod.weight)
            if mod.bias is not None:
                params.append(mod.bias)
    if not params:
        return m
    opt = torch.optim.Adam(params, lr=lr)
    xt = _collect_cnn_target_tensor(X_tgt, L_tgt, scale)
    for _ in range(steps):
        for i in range(0, len(xt), 64):
            xb = xt[i : i + 64].to(device)
            if len(xb) < 2:
                continue
            opt.zero_grad()
            logits = m.head(m.forward_features(xb)).squeeze(-1)
            probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
            ent = -(probs * torch.log(probs) + (1.0 - probs) * torch.log(1.0 - probs)).mean()
            ent.backward()
            opt.step()
    m.eval()
    return m


# =============================================================================
# BLOCK 1 (T1-4A | Q7): 2x2 Spectral x Temporal-Envelope Causal Attribution
# =============================================================================

def _transfer_stft_envelope(
    X_spec_src: np.ndarray, X_env_donor: np.ndarray, L: np.ndarray, shuffle_env: bool = False, seed: int = SEED
) -> np.ndarray:
    """
    Uniform STFT-ISTFT spectral x temporal-envelope operator used across ALL 2x2 factorial cells:
      1. Keeps per-subject, per-channel, per-frequency-bin mean STFT magnitude of `X_spec_src`;
      2. Applies the normalized time-varying sub-frame envelope trajectory of `X_env_donor`
         (or time-shuffled frames when `shuffle_env=True` to destroy sub-second alpha spindles);
      3. Applies CAR and runs a second spectral-magnitude projection so post-CAR mean log-STFT
         closely matches `X_spec_src` across every cell!
    """
    rng = np.random.default_rng(seed)
    N, Emax, C, T = X_spec_src.shape
    out = np.zeros_like(X_spec_src, dtype=np.float32)
    nperseg, noverlap = 128, 96
    for i in range(N):
        li = int(L[i])
        if li <= 0:
            continue
        for e in range(li):
            xs = X_spec_src[i, e].astype(np.float64)
            xd = X_env_donor[i, e].astype(np.float64)
            _, _, Zs = signal.stft(xs, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, axis=-1)
            _, _, Zd = signal.stft(xd, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, axis=-1)
            ms = np.abs(Zs)
            md = np.abs(Zd)
            mu_s = np.mean(ms, axis=-1, keepdims=True) + 1e-12
            env_d = md / (np.mean(md, axis=-1, keepdims=True) + 1e-12)
            if shuffle_env:
                perm = rng.permutation(env_d.shape[-1])
                env_d = env_d[:, :, perm]
            Z_new = (mu_s * env_d) * np.exp(1j * np.angle(Zs))
            _, y = signal.istft(Z_new, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, input_onesided=True, time_axis=-1)
            y = y[:, :T]
            y = y - y.mean(axis=0, keepdims=True)
            # Second pass: re-align post-CAR mean magnitude spectrum strictly to mu_s while keeping reconstructed phase & envelope
            _, _, Zy = signal.stft(y, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, axis=-1)
            my = np.abs(Zy)
            scale_f = mu_s / (np.mean(my, axis=-1, keepdims=True) + 1e-12)
            _, y2 = signal.istft((my * scale_f) * np.exp(1j * np.angle(Zy)), fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, input_onesided=True, time_axis=-1)
            y2 = y2[:, :T]
            y2 = y2 - y2.mean(axis=0, keepdims=True)
            out[i, e] = y2.astype(np.float32)
    return out


def _fit_10_locked_brain_age_models(
    X_tr: np.ndarray, L_tr: np.ndarray, y_tr: np.ndarray,
    fm_args: tuple, device: torch.device, cnn_epochs: int, seed: int,
    groups: Optional[np.ndarray] = None,
    apply_inner_cohort_ea: bool = False,
) -> Dict[str, Any]:
    """
    Fit all 10 brain-age models (3 trad + 5 frozen FM Ridge heads + 2 CNNs) strictly on training data.
    Uses person-grouped inner CV (when `groups` is provided, e.g. EC+EO joint training) with strictly
    inner-fold-isolated StandardScaler, Riemannian SPD mean, and (when `apply_inner_cohort_ea=True`)
    strictly inner-train-fold Euclidean Alignment covariance!
    """
    if groups is not None:
        inner_splits = list(GroupKFold(n_splits=5).split(np.arange(len(y_tr)), y_tr, groups))
    else:
        inner_splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.arange(len(y_tr))))

    if apply_inner_cohort_ea:
        # Fit EA covariance strictly inside each inner training fold for inner-CV alpha selection
        inner_feats = []
        for itr, iva in inner_splits:
            X_itr_ea, R_itr = apply_cohort_ea(X_tr[itr], L_tr[itr])
            X_iva_ea, _ = apply_cohort_ea(X_tr[iva], L_tr[iva], R_ref=R_itr)
            f7_i_tr, cov_i_tr = s50._extract_stateless_7_and_cov(X_itr_ea, L_tr[itr], fm_args)
            f7_i_va, cov_i_va = s50._extract_stateless_7_and_cov(X_iva_ea, L_tr[iva], fm_args)
            ref_i = s14.riemannian_mean(cov_i_tr)
            f7_i_tr["riemannian_spd"] = s49._spd_tangent_general(cov_i_tr, ref_i)
            f7_i_va["riemannian_spd"] = s49._spd_tangent_general(cov_i_va, ref_i)
            inner_feats.append((f7_i_tr, f7_i_va))
        X_tr_final, _ = apply_cohort_ea(X_tr, L_tr)
        f7_tr, cov_tr = s50._extract_stateless_7_and_cov(X_tr_final, L_tr, fm_args)
    else:
        X_tr_final = X_tr
        f7_tr, cov_tr = s50._extract_stateless_7_and_cov(X_tr_final, L_tr, fm_args)
        inner_tan = []
        for itr, iva in inner_splits:
            ref_i = s14.riemannian_mean(cov_tr[itr])
            inner_tan.append((s49._spd_tangent_general(cov_tr[itr], ref_i), s49._spd_tangent_general(cov_tr[iva], ref_i)))

    spd_ref = s14.riemannian_mean(cov_tr)
    tan_tr = s49._spd_tangent_general(cov_tr, spd_ref)
    heads_8 = {}
    for bb in BACKBONES_8:
        best_a, best_mae = 100.0, 1e9
        for alpha in (1.0, 10.0, 100.0, 1000.0):
            p_in = np.zeros(len(y_tr), dtype=np.float64)
            for fi, (itr, iva) in enumerate(inner_splits):
                if apply_inner_cohort_ea:
                    x_itr, x_iva = inner_feats[fi][0][bb], inner_feats[fi][1][bb]
                elif bb == "riemannian_spd":
                    x_itr, x_iva = inner_tan[fi]
                else:
                    x_itr, x_iva = f7_tr[bb][itr], f7_tr[bb][iva]
                sc_i = StandardScaler().fit(x_itr)
                m_i = Ridge(alpha=alpha).fit(np.nan_to_num(sc_i.transform(x_itr), nan=0.0), y_tr[itr])
                p_in[iva] = m_i.predict(np.nan_to_num(sc_i.transform(x_iva), nan=0.0))
            mae_i = float(mean_absolute_error(y_tr, p_in))
            if mae_i < best_mae:
                best_mae, best_a = mae_i, alpha
        Xbb = tan_tr if bb == "riemannian_spd" else f7_tr[bb]
        sc = StandardScaler().fit(Xbb)
        Xbb_s = np.nan_to_num(sc.transform(Xbb), nan=0.0, posinf=0.0, neginf=0.0)
        reg = Ridge(alpha=best_a).fit(Xbb_s, y_tr)
        heads_8[bb] = (sc, reg, Xbb.mean(axis=0))
    cnns = {arch: s24c.train_cnn_unified(arch, X_tr_final, L_tr, y_tr, "reg", device, epochs=cnn_epochs, seed=seed) for arch in s24.CNNS}
    return {"spd_ref": spd_ref, "heads_8": heads_8, "cnns": cnns}


def _predict_10_brain_age(
    locked: Dict[str, Any], X_te: np.ndarray, L_te: np.ndarray, fm_args: tuple, device: torch.device,
    cohort_recenter: bool = False, adabn: bool = False
) -> Dict[str, np.ndarray]:
    f7_te, cov_te = s50._extract_stateless_7_and_cov(X_te, L_te, fm_args)
    if cohort_recenter:
        spd_ref_use = s14.riemannian_mean(cov_te)
    else:
        spd_ref_use = locked["spd_ref"]
    tan_te = s49._spd_tangent_general(cov_te, spd_ref_use)
    preds = {}
    for bb in BACKBONES_8:
        sc, reg, mu_tr = locked["heads_8"][bb]
        Xbb = tan_te if bb == "riemannian_spd" else f7_te[bb]
        if cohort_recenter and bb != "riemannian_spd":
            Xbb = Xbb - Xbb.mean(axis=0, keepdims=True) + mu_tr[None, :]
        Xbb_s = np.nan_to_num(sc.transform(Xbb), nan=0.0, posinf=0.0, neginf=0.0)
        preds[bb] = reg.predict(Xbb_s).astype(np.float64)
    for arch in s24.CNNS:
        mc, sc_c, ymc, ysc = locked["cnns"][arch]
        m_use = adapt_cnn_adabn(mc, sc_c, X_te, L_te, device) if adabn else mc
        p, _ = s24.infer_eeg_cnn(m_use, sc_c, ymc, ysc, X_te, L_te, "reg", device)
        preds[arch] = p
    return preds


def run_block1_and_block2a_ext5(
    d4: Any, z5: Any, ok_dev: np.ndarray, b_v4_dev4: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, smoke: bool,
    run_b1: bool, run_b2: bool
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n=== [BLOCK 1 & 2A | Q7] EXT5 2x2 Spectral-Envelope Ablation & 3-Tier Deployment Competition (10 Models) ===", flush=True)
    idx_dev = np.flatnonzero(ok_dev)[:200] if smoke else np.flatnonzero(ok_dev)
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    xeo_tr = s24.apply_car(d4["X_eo_sub8"][idx_dev].astype(np.float32), d4["len_eo_sub8"][idx_dev].astype(int))
    leo_tr = d4["len_eo_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)

    # Fit locked DEV4 EC 10 models once
    locked_ec = _fit_10_locked_brain_age_models(xec_tr, lec_tr, age_tr, fm_args, device, cnn_epochs, SEED + 1)

    # EXT5 test data
    xec5 = s24.apply_car(z5["X_ec_sub8"].astype(np.float32), z5["len_ec_sub8"].astype(int))
    lec5 = z5["len_ec_sub8"].astype(int)
    xeo5 = s24.apply_car(z5["X_eo_sub8"].astype(np.float32), z5["len_eo_sub8"].astype(int))
    leo5 = z5["len_eo_sub8"].astype(int)
    age5 = z5["age"].astype(np.float64)
    coh5 = z5["cohort_code"].astype(str)
    m_a4 = coh5 != "ds003490"

    lp_dev4 = s49._fit_linphys_models_on_dev4(xec_tr, lec_tr, xeo_tr, leo_tr)
    lp_ext5 = s49.synth_linphys_waveforms_eo2ec(xeo5, leo5, lp_dev4)
    w_m4b = lp_ext5["M4b_Biophys14D_ZeroFIR"]
    w_v4 = s42.synth_eo2ec_v4(xeo5, leo5, b_v4_dev4, device)["WaveEdit_v4_ZS"]

    res_b1: Dict[str, Any] = {}
    res_b2a: Dict[str, Any] = {}

    def _summarize_ext5_arms(preds_map: Dict[str, Dict[str, np.ndarray]], pairs: List[Tuple[str, str]]) -> Dict[str, Any]:
        out_s = {}
        for sname, mask in (("all_ext5_n260", np.ones(len(age5), dtype=bool)), ("adult4_n211", m_a4)):
            ys = age5[mask]
            sub_p = {a: {m: v[mask] for m, v in pm.items()} for a, pm in preds_map.items()}
            arm_tbl = {}
            for a, pm in sub_p.items():
                pm_mae = {m: round(float(mean_absolute_error(ys, pm[m])), 3) for m in ALL10_MODELS}
                arm_tbl[a] = {
                    "mean10_mae": round(float(np.mean(list(pm_mae.values()))), 3),
                    "mean5_fm_mae": round(float(np.mean([pm_mae[m] for m in s24.FM_NAMES])), 3),
                    "mean2_cnn_mae": round(float(np.mean([pm_mae[m] for m in s24.CNNS])), 3),
                    "mean3_trad_mae": round(float(np.mean([pm_mae[m] for m in s24.TRAD_ML])), 3),
                    "per_model_mae": pm_mae,
                }
            ct_tbl = {}
            for a1, a2 in pairs:
                if a1 in sub_p and a2 in sub_p:
                    ct_tbl[f"{a1}_minus_{a2}"] = {
                        "all10": s50._paired_boot_mae(ys, sub_p[a1], sub_p[a2], ALL10_MODELS, n_boot, SEED + 41),
                        "fm5": s50._paired_boot_mae(ys, sub_p[a1], sub_p[a2], tuple(s24.FM_NAMES), n_boot, SEED + 42),
                        "cnn2": s50._paired_boot_mae(ys, sub_p[a1], sub_p[a2], tuple(s24.CNNS), n_boot, SEED + 43),
                        "trad3": s50._paired_boot_mae(ys, sub_p[a1], sub_p[a2], tuple(s24.TRAD_ML), n_boot, SEED + 44),
                    }
            out_s[sname] = {"n": int(mask.sum()), "arms": arm_tbl, "contrasts": ct_tbl}
        return out_s

    preds_oracle = _predict_10_brain_age(locked_ec, xec5, lec5, fm_args, device)
    preds_raw = _predict_10_brain_age(locked_ec, xeo5, leo5, fm_args, device)
    preds_m4b = _predict_10_brain_age(locked_ec, w_m4b, leo5, fm_args, device)
    preds_v4 = _predict_10_brain_age(locked_ec, w_v4, leo5, fm_args, device)

    if run_b1:
        # Uniform STFT-ISTFT operator across ALL 2x2 factorial cells (eliminates reconstruction-method confounding!)
        w_desp_eo = lp_ext5["Despike_Only"]
        w_m4b_rawenv_u = _transfer_stft_envelope(w_m4b, w_desp_eo, leo5, shuffle_env=False, seed=SEED + 9)
        w_m4b_v4env = _transfer_stft_envelope(w_m4b, w_v4, leo5, shuffle_env=False, seed=SEED + 10)
        w_v4_rawenv = _transfer_stft_envelope(w_v4, w_desp_eo, leo5, shuffle_env=False, seed=SEED + 11)
        w_v4_v4env_u = _transfer_stft_envelope(w_v4, w_v4, leo5, shuffle_env=False, seed=SEED + 12)
        w_v4_shufenv = _transfer_stft_envelope(w_v4, w_v4, leo5, shuffle_env=True, seed=SEED + 13)

        M_ec5 = s7.compute_mean_log_stft_45(xec5, lec5).astype(np.float64)
        M_m4b = s7.compute_mean_log_stft_45(w_m4b, leo5).astype(np.float64)
        M_v4 = s7.compute_mean_log_stft_45(w_v4, leo5).astype(np.float64)
        phys_chk = {}
        for aname, wx, lx in (
            ("Oracle_EC", xec5, lec5), ("Raw_EO", xeo5, leo5),
            ("M4b_ZeroFIR_Orig", w_m4b, leo5),
            ("M4b_Spec_RawEnv", w_m4b_rawenv_u, leo5), ("M4b_Spec_v4Env", w_m4b_v4env, leo5),
            ("v4_Spec_RawEnv", w_v4_rawenv, leo5), ("v4_Spec_v4Env", w_v4_v4env_u, leo5),
            ("v4_Spec_ShuffledEnv", w_v4_shufenv, leo5),
            ("WaveEdit_v4_ZS", w_v4, leo5),
        ):
            ku, cv = s49._temporal_nonstationarity_stats(wx, lx)
            Ma = s7.compute_mean_log_stft_45(wx, lx).astype(np.float64)
            phys_chk[aname] = {
                "kurt_median": round(ku, 3),
                "cv64_mean": round(cv, 4),
                "spec_mae_to_oracle_ec": round(float(np.mean(np.abs(Ma - M_ec5))), 4),
                "spec_mae_to_m4b": round(float(np.mean(np.abs(Ma - M_m4b))), 4),
                "spec_mae_to_v4": round(float(np.mean(np.abs(Ma - M_v4))), 4),
            }

        preds_b1 = {
            "Oracle_EC": preds_oracle,
            "Raw_EO": preds_raw,
            "M4b_ZeroFIR_Orig": preds_m4b,
            "M4b_Spec_RawEnv": _predict_10_brain_age(locked_ec, w_m4b_rawenv_u, leo5, fm_args, device),
            "M4b_Spec_v4Env": _predict_10_brain_age(locked_ec, w_m4b_v4env, leo5, fm_args, device),
            "v4_Spec_RawEnv": _predict_10_brain_age(locked_ec, w_v4_rawenv, leo5, fm_args, device),
            "v4_Spec_v4Env": _predict_10_brain_age(locked_ec, w_v4_v4env_u, leo5, fm_args, device),
            "v4_Spec_ShuffledEnv": _predict_10_brain_age(locked_ec, w_v4_shufenv, leo5, fm_args, device),
            "WaveEdit_v4_ZS": preds_v4,
        }
        b1_pairs = [
            ("M4b_Spec_v4Env", "M4b_Spec_RawEnv"),
            ("v4_Spec_v4Env", "v4_Spec_RawEnv"),
            ("v4_Spec_v4Env", "v4_Spec_ShuffledEnv"),
            ("WaveEdit_v4_ZS", "v4_Spec_RawEnv"),
            ("WaveEdit_v4_ZS", "v4_Spec_ShuffledEnv"),
            ("v4_Spec_RawEnv", "M4b_Spec_RawEnv"),
            ("WaveEdit_v4_ZS", "M4b_ZeroFIR_Orig"),
        ]
        res_b1 = {"physical_manipulation_check": phys_chk, "subsets": _summarize_ext5_arms(preds_b1, b1_pairs)}
        a4 = res_b1["subsets"]["adult4_n211"]["arms"]
        print(
            f"  [B1 2x2 adult4 All10/5FM/CNN2] M4b+RawEnv={a4['M4b_Spec_RawEnv']['mean10_mae']:.2f}/{a4['M4b_Spec_RawEnv']['mean5_fm_mae']:.2f}/{a4['M4b_Spec_RawEnv']['mean2_cnn_mae']:.2f} | "
            f"M4b+v4Env={a4['M4b_Spec_v4Env']['mean10_mae']:.2f}/{a4['M4b_Spec_v4Env']['mean5_fm_mae']:.2f}/{a4['M4b_Spec_v4Env']['mean2_cnn_mae']:.2f} | "
            f"v4+RawEnv={a4['v4_Spec_RawEnv']['mean10_mae']:.2f}/{a4['v4_Spec_RawEnv']['mean5_fm_mae']:.2f}/{a4['v4_Spec_RawEnv']['mean2_cnn_mae']:.2f} | "
            f"v4+ShufEnv={a4['v4_Spec_ShuffledEnv']['mean10_mae']:.2f}/{a4['v4_Spec_ShuffledEnv']['mean5_fm_mae']:.2f}/{a4['v4_Spec_ShuffledEnv']['mean2_cnn_mae']:.2f} | "
            f"v4Full={a4['WaveEdit_v4_ZS']['mean10_mae']:.2f}/{a4['WaveEdit_v4_ZS']['mean5_fm_mae']:.2f}/{a4['WaveEdit_v4_ZS']['mean2_cnn_mae']:.2f}",
            flush=True,
        )

    if run_b2:
        # Tier A: SingleSubj_EA (train EC aligned per-subject -> test EO aligned per-subject)
        xec_tr_sea = apply_single_subject_ea(xec_tr, lec_tr)
        xeo5_sea = apply_single_subject_ea(xeo5, leo5)
        locked_sea = _fit_10_locked_brain_age_models(xec_tr_sea, lec_tr, age_tr, fm_args, device, cnn_epochs, SEED + 2)
        preds_sea = _predict_10_brain_age(locked_sea, xeo5_sea, leo5, fm_args, device)

        # Tier B: Cohort_EA (inner-fold EA cov for alpha selection, then full-train EA cov -> unlabeled target cohort EA)
        xeo5_cea, _ = apply_cohort_ea(xeo5, leo5)
        locked_cea = _fit_10_locked_brain_age_models(xec_tr, lec_tr, age_tr, fm_args, device, cnn_epochs, SEED + 3, apply_inner_cohort_ea=True)
        preds_cea = _predict_10_brain_age(locked_cea, xeo5_cea, leo5, fm_args, device)

        # Tier B: Cohort_Recenter (8 feature backbones recentered + 2 CNNs AdaBN)
        preds_recenter_adabn = _predict_10_brain_age(locked_ec, xeo5, leo5, fm_args, device, cohort_recenter=True, adabn=True)
        # Tier B: WaveEdit_v4 + Cohort_Recenter + AdaBN
        preds_v4_recenter = _predict_10_brain_age(locked_ec, w_v4, leo5, fm_args, device, cohort_recenter=True, adabn=True)

        # Tier C: Multi-State Joint Supervised Upper Bound (person-grouped inner CV!)
        X_joint = np.concatenate([xec_tr, xeo_tr], axis=0)
        L_joint = np.concatenate([lec_tr, leo_tr], axis=0)
        age_joint = np.concatenate([age_tr, age_tr], axis=0)
        grp_joint = np.concatenate([np.arange(len(age_tr)), np.arange(len(age_tr))], axis=0)
        locked_joint = _fit_10_locked_brain_age_models(X_joint, L_joint, age_joint, fm_args, device, cnn_epochs, SEED + 4, groups=grp_joint)
        preds_joint = _predict_10_brain_age(locked_joint, xeo5, leo5, fm_args, device)

        preds_b2a = {
            "TierA_Raw_EO": preds_raw,
            "TierA_SingleSubj_EA": preds_sea,
            "TierA_M4b_ZeroFIR": preds_m4b,
            "TierA_WaveEdit_v4_ZS": preds_v4,
            "TierB_Cohort_EA": preds_cea,
            "TierB_Cohort_Recenter_AdaBN": preds_recenter_adabn,
            "TierB_WaveEdit_v4_plus_Recenter_AdaBN": preds_v4_recenter,
            "TierC_MultiState_Joint_UpperBound": preds_joint,
            "TierC_Oracle_EC": preds_oracle,
        }
        b2a_pairs = [
            ("TierA_WaveEdit_v4_ZS", "TierA_SingleSubj_EA"),
            ("TierA_WaveEdit_v4_ZS", "TierB_Cohort_EA"),
            ("TierA_WaveEdit_v4_ZS", "TierB_Cohort_Recenter_AdaBN"),
            ("TierB_WaveEdit_v4_plus_Recenter_AdaBN", "TierB_Cohort_Recenter_AdaBN"),
            ("TierA_WaveEdit_v4_ZS", "TierC_MultiState_Joint_UpperBound"),
        ]
        res_b2a = {"subsets": _summarize_ext5_arms(preds_b2a, b2a_pairs)}
        a4 = res_b2a["subsets"]["adult4_n211"]["arms"]
        print(
            f"  [B2A 3-Tier adult4 All10/5FM/CNN2] Raw={a4['TierA_Raw_EO']['mean10_mae']:.2f} | "
            f"SubjEA={a4['TierA_SingleSubj_EA']['mean10_mae']:.2f} | v4ZS={a4['TierA_WaveEdit_v4_ZS']['mean10_mae']:.2f} | "
            f"CohortEA={a4['TierB_Cohort_EA']['mean10_mae']:.2f} | Rec+AdaBN={a4['TierB_Cohort_Recenter_AdaBN']['mean10_mae']:.2f} | "
            f"v4+Rec={a4['TierB_WaveEdit_v4_plus_Recenter_AdaBN']['mean10_mae']:.2f} | JointSup={a4['TierC_MultiState_Joint_UpperBound']['mean10_mae']:.2f}",
            flush=True,
        )

    return res_b1, res_b2a


# =============================================================================
# BLOCK 2B (T1-4C | Q8): 285-Subject Bidirectional Cross-Center PD Transfer
# =============================================================================

def _fit_10_clf_source(
    X_src: np.ndarray, L_src: np.ndarray, y_src: np.ndarray,
    fm_args: tuple, device: torch.device, cnn_epochs: int, seed: int,
    apply_inner_cohort_ea: bool = False,
) -> Dict[str, Any]:
    """Fit all 10 binary source classifiers with strictly inner-fold-isolated SPD reference (and inner EA cov when requested)."""
    n_sp = min(3, int(np.min(np.bincount(y_src))))
    inner_splits = list(StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed).split(np.zeros(len(y_src)), y_src)) if n_sp >= 2 else []

    if apply_inner_cohort_ea:
        inner_feats = []
        for itr, iva in inner_splits:
            X_itr_ea, R_itr = apply_cohort_ea(X_src[itr], L_src[itr])
            X_iva_ea, _ = apply_cohort_ea(X_src[iva], L_src[iva], R_ref=R_itr)
            f7_i_tr, cov_i_tr = s50._extract_stateless_7_and_cov(X_itr_ea, L_src[itr], fm_args)
            f7_i_va, cov_i_va = s50._extract_stateless_7_and_cov(X_iva_ea, L_src[iva], fm_args)
            ref_i = s14.riemannian_mean(cov_i_tr)
            f7_i_tr["riemannian_spd"] = s49._spd_tangent_general(cov_i_tr, ref_i)
            f7_i_va["riemannian_spd"] = s49._spd_tangent_general(cov_i_va, ref_i)
            inner_feats.append((f7_i_tr, f7_i_va))
        X_src_final, _ = apply_cohort_ea(X_src, L_src)
        f7_s, cov_s = s50._extract_stateless_7_and_cov(X_src_final, L_src, fm_args)
    else:
        X_src_final = X_src
        f7_s, cov_s = s50._extract_stateless_7_and_cov(X_src_final, L_src, fm_args)
        inner_tan = []
        for itr, iva in inner_splits:
            ref_i = s14.riemannian_mean(cov_s[itr])
            inner_tan.append((s49._spd_tangent_general(cov_s[itr], ref_i), s49._spd_tangent_general(cov_s[iva], ref_i)))

    spd_ref = s14.riemannian_mean(cov_s)
    tan_s = s49._spd_tangent_general(cov_s, spd_ref)
    heads_8 = {}
    for bb in BACKBONES_8:
        best_c, best_auc = 0.1, -1.0
        if inner_splits:
            for c_val in (0.01, 0.1, 1.0):
                p_in = np.zeros(len(y_src), dtype=np.float64)
                for fi, (itr, iva) in enumerate(inner_splits):
                    if apply_inner_cohort_ea:
                        x_itr, x_iva = inner_feats[fi][0][bb], inner_feats[fi][1][bb]
                    elif bb == "riemannian_spd":
                        x_itr, x_iva = inner_tan[fi]
                    else:
                        x_itr, x_iva = f7_s[bb][itr], f7_s[bb][iva]
                    sc_i = StandardScaler().fit(x_itr)
                    clf_i = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", random_state=seed)
                    clf_i.fit(np.nan_to_num(sc_i.transform(x_itr), nan=0.0), y_src[itr])
                    p_in[iva] = clf_i.predict_proba(np.nan_to_num(sc_i.transform(x_iva), nan=0.0))[:, 1]
                auc_i = float(roc_auc_score(y_src, p_in))
                if auc_i > best_auc:
                    best_auc, best_c = auc_i, c_val
        Xbb = tan_s if bb == "riemannian_spd" else f7_s[bb]
        sc = StandardScaler().fit(Xbb)
        clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced", random_state=seed)
        clf.fit(np.nan_to_num(sc.transform(Xbb), nan=0.0), y_src)
        heads_8[bb] = (sc, clf, Xbb.mean(axis=0))
    cnns = {arch: s24c.train_cnn_unified(arch, X_src_final, L_src, y_src, "clf", device, epochs=cnn_epochs, seed=seed) for arch in s24.CNNS}
    return {"spd_ref": spd_ref, "heads_8": heads_8, "cnns": cnns}


def _predict_10_clf_target(
    locked: Dict[str, Any], X_te: np.ndarray, L_te: np.ndarray, fm_args: tuple, device: torch.device,
    cohort_recenter: bool = False, cnn_tta: str = "none"
) -> Dict[str, np.ndarray]:
    f7_t, cov_t = s50._extract_stateless_7_and_cov(X_te, L_te, fm_args)
    spd_ref_use = s14.riemannian_mean(cov_t) if cohort_recenter else locked["spd_ref"]
    tan_t = s49._spd_tangent_general(cov_t, spd_ref_use)
    preds = {}
    for bb in BACKBONES_8:
        sc, clf, mu_tr = locked["heads_8"][bb]
        Xbb = tan_t if bb == "riemannian_spd" else f7_t[bb]
        if cohort_recenter and bb != "riemannian_spd":
            Xbb = Xbb - Xbb.mean(axis=0, keepdims=True) + mu_tr[None, :]
        preds[bb] = s50._predict_logreg_fold(sc, clf, Xbb)
    for arch in s24.CNNS:
        mc, sc_c, ymc, ysc = locked["cnns"][arch]
        if cnn_tta == "adabn":
            m_use = adapt_cnn_adabn(mc, sc_c, X_te, L_te, device)
        elif cnn_tta == "tent":
            m_use = adapt_cnn_tent_binary(mc, sc_c, X_te, L_te, device, steps=3, lr=1e-3)
        else:
            m_use = mc
        p, _ = s24.infer_eeg_cnn(m_use, sc_c, ymc, ysc, X_te, L_te, "clf", device)
        preds[arch] = p
    return preds


def run_block2b_bidirectional_285_pd(
    d4: Any, ok_dev: np.ndarray, b_v4_dev4: Dict[str, Any],
    fm_args: tuple, device: torch.device, cnn_epochs: int, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 2B / T1-4C | Q8] 285-Subject Bidirectional Cross-Center PD (ds007526 EC <-> ds004584 EO) ===", flush=True)
    z_ec = np.load(EXT_CACHE / "ds007526_ec_pd.npz", allow_pickle=True)
    z_eo = np.load(EXT_CACHE / "ds004584_eo_pd.npz", allow_pickle=True)
    x_ec, l_ec, y_ec = s24.apply_car(z_ec["x"].astype(np.float32), z_ec["n_ep"].astype(int)), z_ec["n_ep"].astype(int), z_ec["y"].astype(int)
    x_eo, l_eo, y_eo = s24.apply_car(z_eo["x"].astype(np.float32), z_eo["n_ep"].astype(int)), z_eo["n_ep"].astype(int), z_eo["y"].astype(int)
    if smoke:
        idx1 = np.concatenate([np.flatnonzero(y_ec == 1)[:20], np.flatnonzero(y_ec == 0)[:15]])
        idx2 = np.concatenate([np.flatnonzero(y_eo == 1)[:20], np.flatnonzero(y_eo == 0)[:15]])
        x_ec, l_ec, y_ec = x_ec[idx1], l_ec[idx1], y_ec[idx1]
        x_eo, l_eo, y_eo = x_eo[idx2], l_eo[idx2], y_eo[idx2]

    idx_dev = np.flatnonzero(ok_dev)[:200] if smoke else np.flatnonzero(ok_dev)
    lp_dev4 = s49._fit_linphys_models_on_dev4(
        d4["X_ec_sub8"][idx_dev], d4["len_ec_sub8"][idx_dev].astype(int),
        d4["X_eo_sub8"][idx_dev], d4["len_eo_sub8"][idx_dev].astype(int),
    )

    out_dirs = {}
    for dtag, x_s, l_s, y_s, x_t, l_t, y_t, is_eo2ec in (
        ("Train_ds007526_EC__Test_ds004584_EO", x_ec, l_ec, y_ec, x_eo, l_eo, y_eo, True),
        ("Train_ds004584_EO__Test_ds007526_EC", x_eo, l_eo, y_eo, x_ec, l_ec, y_ec, False),
    ):
        locked_std = _fit_10_clf_source(x_s, l_s, y_s, fm_args, device, cnn_epochs, SEED + 201)
        # Single-subject EA source model & Cohort EA source model
        x_s_sea = apply_single_subject_ea(x_s, l_s)
        x_t_sea = apply_single_subject_ea(x_t, l_t)
        locked_sea = _fit_10_clf_source(x_s_sea, l_s, y_s, fm_args, device, cnn_epochs, SEED + 202)
        x_t_cea, _ = apply_cohort_ea(x_t, l_t)
        locked_cea = _fit_10_clf_source(x_s, l_s, y_s, fm_args, device, cnn_epochs, SEED + 203, apply_inner_cohort_ea=True)

        if is_eo2ec:
            lp_t = s49.synth_linphys_waveforms_eo2ec(x_t, l_t, lp_dev4)
            w_m4b_t = lp_t["M4b_Biophys14D_ZeroFIR"]
            w_v4_t = s42.synth_eo2ec_v4(x_t, l_t, b_v4_dev4, device)["WaveEdit_v4_ZS"]
        else:
            dM_rev = np.repeat(lp_dev4["mean_dM_rev"], len(y_t), axis=0)
            w_m4b_t = s24.apply_car(s7.synthesize_zerofir(x_t, l_t, dM_rev, numtaps=129), l_t)
            w_v4_t = s42.synth_ec2eo_v4(x_t, l_t, b_v4_dev4, device)

        arms_p = {
            "TierA_Raw": _predict_10_clf_target(locked_std, x_t, l_t, fm_args, device),
            "TierA_SingleSubj_EA": _predict_10_clf_target(locked_sea, x_t_sea, l_t, fm_args, device),
            "TierA_LinPhys_or_BaseA": _predict_10_clf_target(locked_std, w_m4b_t, l_t, fm_args, device),
            "TierA_WaveEdit_v4_ZS": _predict_10_clf_target(locked_std, w_v4_t, l_t, fm_args, device),
            "TierB_Cohort_EA": _predict_10_clf_target(locked_cea, x_t_cea, l_t, fm_args, device),
            "TierB_Cohort_Recenter_AdaBN": _predict_10_clf_target(locked_std, x_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="adabn"),
            "TierB_Cohort_Recenter_TENT": _predict_10_clf_target(locked_std, x_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="tent"),
            "TierB_WaveEdit_v4_plus_Recenter_AdaBN": _predict_10_clf_target(locked_std, w_v4_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="adabn"),
            "TierB_WaveEdit_v4_plus_Recenter_TENT": _predict_10_clf_target(locked_std, w_v4_t, l_t, fm_args, device, cohort_recenter=True, cnn_tta="tent"),
        }

        # Within-target 5-fold CV reference upper bound (Welch+SPD)
        folds_t = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 210).split(np.zeros(len(y_t)), y_t))
        p_intgt = s51._eval_welch_spd_5fold_retrain(x_t, l_t, y_t, folds_t, SEED + 210)

        arm_s = {}
        for aname, pm in arms_p.items():
            aucs = {m: round(float(roc_auc_score(y_t, pm[m])), 4) for m in ALL10_MODELS}
            briers = {m: round(float(brier_score_loss(y_t, pm[m])), 4) for m in ALL10_MODELS}
            ens_p = np.mean([pm[m] for m in ALL10_MODELS], axis=0)
            arm_s[aname] = {
                "mean10_auroc": round(float(np.mean(list(aucs.values()))), 4),
                "mean5_fm_auroc": round(float(np.mean([aucs[m] for m in s24.FM_NAMES])), 4),
                "mean2_cnn_auroc": round(float(np.mean([aucs[m] for m in s24.CNNS])), 4),
                "mean3_trad_auroc": round(float(np.mean([aucs[m] for m in s24.TRAD_ML])), 4),
                "ensemble10_auroc": round(float(roc_auc_score(y_t, ens_p)), 4),
                "mean10_brier": round(float(np.mean(list(briers.values()))), 4),
                "mean_prob": round(float(np.mean(ens_p)), 4),
                "per_model_auroc": aucs,
            }

        cts = {}
        for a1, a2 in (
            ("TierA_WaveEdit_v4_ZS", "TierA_Raw"),
            ("TierB_WaveEdit_v4_plus_Recenter_AdaBN", "TierA_Raw"),
            ("TierB_WaveEdit_v4_plus_Recenter_AdaBN", "TierB_Cohort_Recenter_AdaBN"),
            ("TierB_WaveEdit_v4_plus_Recenter_TENT", "TierB_Cohort_Recenter_TENT"),
            ("TierB_WaveEdit_v4_plus_Recenter_AdaBN", "TierB_Cohort_EA"),
        ):
            cts[f"{a1}_minus_{a2}"] = {
                "all10_auroc": s50._paired_boot_mean10_auroc(y_t, arms_p[a1], arms_p[a2], ALL10_MODELS, n_boot, SEED + 220),
                "cnn2_auroc": s50._paired_boot_mean10_auroc(y_t, arms_p[a1], arms_p[a2], tuple(s24.CNNS), n_boot, SEED + 221),
                "fm5_auroc": s50._paired_boot_mean10_auroc(y_t, arms_p[a1], arms_p[a2], tuple(s24.FM_NAMES), n_boot, SEED + 222),
                "all10_brier": s50._paired_boot_mean10_scalar(arms_p[a1], arms_p[a2], ALL10_MODELS, "brier", y_t, None, n_boot, SEED + 223),
            }

        out_dirs[dtag] = {
            "n_src": int(len(y_s)), "n_tgt": int(len(y_t)),
            "in_target_welch_spd_5fold_ref_auroc": round(float(roc_auc_score(y_t, p_intgt)), 4),
            "note": "Site and eye state are jointly shifted across ds007526 (EC) and ds004584 (EO); evaluates real cross-center deployment transfer.",
            "arms": arm_s, "contrasts": cts,
        }
        print(
            f"  [PD 285 {dtag}] Raw={arm_s['TierA_Raw']['mean10_auroc']:.3f} (Ens {arm_s['TierA_Raw']['ensemble10_auroc']:.3f}) | "
            f"v4ZS={arm_s['TierA_WaveEdit_v4_ZS']['mean10_auroc']:.3f} | CohortEA={arm_s['TierB_Cohort_EA']['mean10_auroc']:.3f} | "
            f"Rec+AdaBN={arm_s['TierB_Cohort_Recenter_AdaBN']['mean10_auroc']:.3f} | Rec+TENT={arm_s['TierB_Cohort_Recenter_TENT']['mean10_auroc']:.3f} | "
            f"v4+Rec+AdaBN={arm_s['TierB_WaveEdit_v4_plus_Recenter_AdaBN']['mean10_auroc']:.3f} (Ens {arm_s['TierB_WaveEdit_v4_plus_Recenter_AdaBN']['ensemble10_auroc']:.3f})",
            flush=True,
        )
    return out_dirs


# =============================================================================
# BLOCK 3 (T1-5 | Q10): Second & Third Physiological States Generalization
# =============================================================================

def _load_ds004902_set_to_16ep(set_path: str, max_ep: int = 16) -> Tuple[np.ndarray, int, Optional[str]]:
    """Load one ds004902 EEGLAB .set file, map exact CH16, resample 500->200 Hz, bandpass 0.5-45 Hz, extract up to 16 4s CAR windows."""
    try:
        raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    except Exception as exc:
        return np.zeros((max_ep, 16, 800), dtype=np.float32), 0, f"{type(exc).__name__}:{str(exc)[:80]}"
    ch_map = {c.upper(): c for c in raw.ch_names}
    alias = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
    picks = []
    for ch in CH16:
        cu = ch.upper()
        if cu in ch_map:
            picks.append(ch_map[cu])
        elif cu in alias and alias[cu] in ch_map:
            picks.append(ch_map[alias[cu]])
        else:
            return np.zeros((max_ep, 16, 800), dtype=np.float32), 0, f"missing_ch:{ch}"
    raw.pick(picks)
    raw.reorder_channels(picks)
    if abs(float(raw.info["sfreq"]) - FS) > 0.5:
        raw.resample(FS, npad="auto", verbose=False)
    raw.filter(0.5, 45.0, fir_design="firwin", verbose=False)
    data = raw.get_data() * 1e6  # V -> uV
    w, l = s51._extract_8ep_from_continuous(data, max_ep=max_ep)
    return w, l, None


def _run_disjoint_half_state_predictability(
    X_s1: np.ndarray, L_s1: np.ndarray,
    X_s2: np.ndarray, L_s2: np.ndarray,
    tag: str, seed: int, smoke: bool
) -> Dict[str, Any]:
    """
    Exact Step-48 Oldham-deconfounded disjoint-half (Half A -> Half B) 5-fold CV predictability ladder
    for ANY paired physiological state pair (State 1 <-> State 2):
      SplitHalf_Ceiling, M0_Null_TargetMean, M1_Group_MeanShift, M4b_Biophys14D, M5_LinearRidge_720D, M6_MLP_720D,
      PLUS Theta-Blind (4-8 Hz excised) & Alpha-Blind (7-14 Hz excised) cross-frequency tests.
    """
    X1a, L1a, X1b, L1b = s51._split_halves(s24.apply_car(X_s1, L_s1), L_s1)
    X2a, L2a, X2b, L2b = s51._split_halves(s24.apply_car(X_s2, L_s2), L_s2)
    N = len(L_s1)

    def _raw_and_z720(X, L):
        M = s7.compute_mean_log_stft_45(X, L).astype(np.float64)
        Z = (M - M.mean(axis=(1, 2), keepdims=True)).reshape(len(X), 720)
        return M, Z

    M1a, Z1a = _raw_and_z720(X1a, L1a)
    M1b, Z1b = _raw_and_z720(X1b, L1b)
    M2a, Z2a = _raw_and_z720(X2a, L2a)
    M2b, Z2b = _raw_and_z720(X2b, L2b)
    bio1a = s48.extract_all_representations(X1a, L1a)["bio14"].astype(np.float64)
    bio2a = s48.extract_all_representations(X2a, L2a)["bio14"].astype(np.float64)

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(kf.split(np.arange(N)))

    out_dir = {}
    for dname, Ma_src, Za_src, Zb_src, Za_tgt, Zb_tgt, bio_src in (
        ("S1_to_S2", M1a, Z1a, Z1b, Z2a, Z2b, bio1a),
        ("S2_to_S1", M2a, Z2a, Z2b, Z1a, Z1b, bio2a),
    ):
        # Disjoint split-half repeatability ceiling of true change (Za_tgt - Za_src) vs (Zb_tgt - Zb_src)
        dA = Za_tgt - Za_src
        dB = Zb_tgt - Zb_src
        ceil_r = float(np.median([s49._safe_pearsonr(dA[:, j], dB[:, j]) for j in range(720)]))

        preds = {k: np.zeros((N, 720), dtype=np.float64) for k in ("M0_Null", "M1_GroupMean", "M4b_Bio14", "M5_Linear720", "M6_MLP720")}
        for fi, (tr, va) in enumerate(folds):
            # M0: constant target mean (Half B train)
            preds["M0_Null"][va] = Zb_tgt[tr].mean(axis=0, keepdims=True)
            # M1: group mean shift
            d_mu = (Zb_tgt[tr] - Za_src[tr]).mean(axis=0, keepdims=True)
            preds["M1_GroupMean"][va] = Za_src[va] + d_mu
            # M4b: 14D biophysical -> dZ (inner-CV alpha strictly inside tr)
            sc4 = StandardScaler().fit(bio_src[tr])
            btr = np.nan_to_num(sc4.transform(bio_src[tr]))
            bva = np.nan_to_num(sc4.transform(bio_src[va]))
            dtr = Zb_tgt[tr] - Za_src[tr]
            best_a4, best_mse4 = 30.0, 1e18
            kf_in = KFold(n_splits=min(4, len(tr)), shuffle=True, random_state=seed + fi)
            for a_c in (1.0, 10.0, 30.0, 100.0, 1000.0):
                p_in = np.zeros_like(dtr)
                for itr, iva in kf_in.split(btr):
                    p_in[iva] = Ridge(alpha=a_c).fit(btr[itr], dtr[itr]).predict(btr[iva])
                mse_c = float(np.mean((dtr - p_in) ** 2))
                if mse_c < best_mse4:
                    best_mse4, best_a4 = mse_c, a_c
            m4 = Ridge(alpha=best_a4).fit(btr, dtr)
            preds["M4b_Bio14"][va] = Za_src[va] + m4.predict(bva)
            # M5: 720D scale-invariant linear ridge -> dZ (inner-CV alpha strictly inside tr)
            best_a5, best_mse5 = 1000.0, 1e18
            for a_c in (10.0, 100.0, 1000.0, 5000.0, 20000.0):
                p_in = np.zeros_like(dtr)
                for itr, iva in kf_in.split(Za_src[tr]):
                    p_in[iva] = Ridge(alpha=a_c).fit(Za_src[tr][itr], dtr[itr]).predict(Za_src[tr][iva])
                mse_c = float(np.mean((dtr - p_in) ** 2))
                if mse_c < best_mse5:
                    best_mse5, best_a5 = mse_c, a_c
            m5 = Ridge(alpha=best_a5).fit(Za_src[tr], dtr)
            preds["M5_Linear720"][va] = Za_src[va] + m5.predict(Za_src[va])
            # M6: Nonlinear 2-layer MLP
            preds["M6_MLP720"][va] = Za_src[va] + s48.fit_predict_mlp(Za_src[tr], Zb_tgt[tr] - Za_src[tr], Za_src[va], seed=seed + fi * 7)

        # Score exact Oldham-deconfounded metrics on disjoint Half B (target) vs Half B (source)
        # Note: dTrue = Zb_tgt - Zb_src; dPred = Y_hat(from Half A) - Za_src (no shared Half B noise!)
        scores = {"split_half_change_r_ceiling": round(ceil_r, 4)}
        dTrue_B = Zb_tgt - Zb_src
        dTrue_var = float(np.sum((dTrue_B - dTrue_B.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
        tgt_var = float(np.sum((Zb_tgt - Zb_tgt.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
        for mname, Yhat in preds.items():
            dPred = Yhat - Za_src
            sse_t = float(np.sum((Zb_tgt - Yhat) ** 2))
            sse_c = float(np.sum((dTrue_B - dPred) ** 2))
            r_t = float(np.median([s49._safe_pearsonr(Yhat[:, j], Zb_tgt[:, j]) for j in range(720)]))
            r_c = float(np.median([s49._safe_pearsonr(dPred[:, j], dTrue_B[:, j]) for j in range(720)]))
            scores[mname] = {
                "R2_target": round(1.0 - sse_t / tgt_var, 4),
                "r_target_median": round(r_t, 4),
                "R2_change": round(1.0 - sse_c / dTrue_var, 4),
                "r_change_median": round(r_c, 4),
            }

        # TRUE Blind Cross-Frequency falsification:
        # Center strictly over `keep_bins` ONLY (NEVER touch excised band before centering!)
        # + person-level refit permutation p-value (handles CV fold overlap rigorously!)
        Z3b = Zb_tgt.reshape(N, 16, 45)
        cf_res = {}
        n_perm = 100 if smoke else 500
        rng_cf = np.random.default_rng(seed + 777)
        for cf_name, exc_slice, tgt_ch, tgt_slice in (
            ("ThetaBlind_4_8Hz", slice(3, 8), list(range(16)), slice(3, 8)),
            ("AlphaBlind_7_14Hz", slice(6, 14), OCC_IDX, slice(7, 13)),
        ):
            keep_bins = [b for b in range(45) if not (exc_slice.start <= b < exc_slice.stop)]
            M_kept = Ma_src[:, :, keep_bins]
            # Scale-invariant centering strictly inside kept non-excised bins!
            X_cf = (M_kept - M_kept.mean(axis=(1, 2), keepdims=True)).reshape(N, -1)
            y_cf = Z3b[:, tgt_ch, tgt_slice].mean(axis=(1, 2))
            # Precompute fold ridge projection matrices H_f = Xva_s @ (Xtr_s^T Xtr_s + aI)^-1 Xtr_s^T for fast exact refit permutation!
            fold_proj = []
            for tr, va in folds:
                sc_c = StandardScaler().fit(X_cf[tr])
                Xtr_s = np.nan_to_num(sc_c.transform(X_cf[tr]), nan=0.0)
                Xva_s = np.nan_to_num(sc_c.transform(X_cf[va]), nan=0.0)
                # Dual kernel ridge identity: Xva (Xtr^T Xtr + aI)^-1 Xtr^T = Xva Xtr^T (Xtr Xtr^T + aI)^-1
                K_tr = Xtr_s @ Xtr_s.T + 100.0 * np.eye(len(tr))
                P_f = (Xva_s @ Xtr_s.T) @ np.linalg.inv(K_tr)
                fold_proj.append((tr, va, P_f))

            def _oof_pred(y_vec: np.ndarray) -> np.ndarray:
                yh = np.zeros(N, dtype=np.float64)
                for tr, va, P_f in fold_proj:
                    mu_y = float(y_vec[tr].mean())
                    yh[va] = mu_y + P_f @ (y_vec[tr] - mu_y)
                return yh

            yhat_cf = _oof_pred(y_cf)
            r_obs = s49._safe_pearsonr(yhat_cf, y_cf)
            ge_cnt = 0
            for _ in range(n_perm):
                y_p = rng_cf.permutation(y_cf)
                if s49._safe_pearsonr(_oof_pred(y_p), y_p) >= r_obs:
                    ge_cnt += 1
            p_perm = (ge_cnt + 1.0) / (n_perm + 1.0)
            cf_res[cf_name] = {"r": round(float(r_obs), 4), "perm_p_one_sided": float(f"{p_perm:.4e}"), "n_perm": int(n_perm)}

        scores["cross_frequency_blind"] = cf_res
        out_dir[dname] = scores
        print(
            f"  [{tag} {dname} n={N}] Ceil r={ceil_r:.3f} | M1 R2_chg={scores['M1_GroupMean']['R2_change']:+.3f} | "
            f"M4b={scores['M4b_Bio14']['R2_change']:+.3f} | M5={scores['M5_Linear720']['R2_change']:+.3f} (r={scores['M5_Linear720']['r_change_median']:.3f}) | "
            f"M6={scores['M6_MLP720']['R2_change']:+.3f} | ThetaBlind r={cf_res['ThetaBlind_4_8Hz']['r']:.3f} | AlphaBlind r={cf_res['AlphaBlind_7_14Hz']['r']:.3f}",
            flush=True,
        )
    return out_dir


def run_block3_second_and_third_states(
    router_dev4: Dict[str, Any], n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 3 / T1-5 | Q10] Second & Third Physiological States (ds004902 Sleep Deprivation, Dortmund Fatigue, Mumtaz Task) ===", flush=True)
    # -------------------------------------------------------------------------
    # 3A. ds004902 Alert (NS) vs Sleep Deprivation (SD) — STRICTLY FIXED EYE STATE
    # -------------------------------------------------------------------------
    df49 = pd.read_csv(DS4902_ROOT / "participants.tsv", sep="\t").set_index("participant_id")
    subs_all = sorted([os.path.basename(p) for p in glob.glob(str(DS4902_ROOT / "sub-*"))])
    if smoke:
        subs_all = subs_all[:20]

    def _load_4902_eye_pair(st_name: str):
        sids_ok, X_ns, L_ns, X_sd, L_sd, skipped = [], [], [], [], [], []
        for s in subs_all:
            f1 = glob.glob(str(DS4902_ROOT / s / "ses-1" / "eeg" / f"*task-{st_name}_eeg.set"))
            f2 = glob.glob(str(DS4902_ROOT / s / "ses-2" / "eeg" / f"*task-{st_name}_eeg.set"))
            if not f1 or not f2:
                continue
            w1, l1, err1 = _load_ds004902_set_to_16ep(f1[0], max_ep=16)
            w2, l2, err2 = _load_ds004902_set_to_16ep(f2[0], max_ep=16)
            if err1 or err2:
                skipped.append({"sub": s, "err1": err1, "err2": err2})
                continue
            if l1 >= 4 and l2 >= 4:
                sids_ok.append(s)
                X_ns.append(w1)
                L_ns.append(l1)
                X_sd.append(w2)
                L_sd.append(l2)
        return sids_ok, np.stack(X_ns, axis=0), np.asarray(L_ns, dtype=int), np.stack(X_sd, axis=0), np.asarray(L_sd, dtype=int), skipped

    sids_eo, X_eo_ns, L_eo_ns, X_eo_sd, L_eo_sd, skip_eo = _load_4902_eye_pair("eyesopen")
    sids_ec, X_ec_ns, L_ec_ns, X_ec_sd, L_ec_sd, skip_ec = _load_4902_eye_pair("eyesclosed")

    ds4902_res: Dict[str, Any] = {
        "n_paired_eo_ns_sd": int(len(sids_eo)),
        "n_skipped_corrupt_eo": int(len(skip_eo)),
        "skipped_eo_details": skip_eo,
        "n_paired_ec_ns_sd": int(len(sids_ec)),
        "n_skipped_corrupt_ec": int(len(skip_ec)),
        "skipped_ec_details": skip_ec,
        "fixed_EO_NS_vs_SD": _run_disjoint_half_state_predictability(X_eo_ns, L_eo_ns, X_eo_sd, L_eo_sd, "ds004902_FixedEO_NS_SD", SEED + 301, smoke),
        "fixed_EC_NS_vs_SD": _run_disjoint_half_state_predictability(X_ec_ns, L_ec_ns, X_ec_sd, L_ec_sd, "ds004902_FixedEC_NS_SD", SEED + 302, smoke),
    }

    # Behavioral vigilance substitutability on ds004902 Fixed-EO (largest N<=71):
    # Can NS-only EEG (or NS + predicted SD EEG) predict SD vigilance/sleepiness, or is Real SD required?
    def _z720_full(X, L):
        M = s7.compute_mean_log_stft_45(s24.apply_car(X, L), L).astype(np.float64)
        return (M - M.mean(axis=(1, 2), keepdims=True)).reshape(len(X), 720)

    Z_ns_eo = _z720_full(X_eo_ns, L_eo_ns)
    Z_sd_eo = _z720_full(X_eo_sd, L_eo_sd)
    vig_res = {}
    for vname, col_sd, col_ns in (
        ("PVT_RT_SD", "PVT_item2_SD", "PVT_item2_NS"),
        ("SSS_Sleepiness_SD", "SSS_SD", "SSS_NS"),
        ("KSS_Sleepiness_SD", "KSS_SD", "KSS_NS"),
        ("PANAS_Pos_SD", "PANAS_P_SD", "PANAS_P_NS"),
    ):
        y_sd_v = np.array([float(df49.loc[s, col_sd]) if (s in df49.index and col_sd in df49.columns) else np.nan for s in sids_eo])
        y_ns_v = np.array([float(df49.loc[s, col_ns]) if (s in df49.index and col_ns in df49.columns) else np.nan for s in sids_eo])
        ok_sd = np.isfinite(y_sd_v)
        ok_delta = np.isfinite(y_sd_v) & np.isfinite(y_ns_v)
        if int(ok_sd.sum()) < 15:
            continue
        idx_v = np.flatnonzero(ok_sd)
        yv = y_sd_v[idx_v]
        Zns_v, Zsd_v = Z_ns_eo[idx_v], Z_sd_eo[idx_v]
        kf_v = KFold(n_splits=5, shuffle=True, random_state=SEED + 310)
        p_ns, p_pred, p_real = np.zeros(len(yv)), np.zeros(len(yv)), np.zeros(len(yv))
        for tr, va in kf_v.split(idx_v):
            # Strictly inner-OOF predicted SD features for training fold (avoids in-sample optimism!)
            Zpred_tr = np.zeros_like(Zns_v[tr])
            kf_in = KFold(n_splits=min(4, len(tr)), shuffle=True, random_state=SEED + 311)
            for itr, iva in kf_in.split(tr):
                op_i = Ridge(alpha=100.0).fit(Zns_v[tr[itr]], Zsd_v[tr[itr]] - Zns_v[tr[itr]])
                Zpred_tr[iva] = Zns_v[tr[iva]] + op_i.predict(Zns_v[tr[iva]])
            op_tr = Ridge(alpha=100.0).fit(Zns_v[tr], Zsd_v[tr] - Zns_v[tr])
            Zpred_va = Zns_v[va] + op_tr.predict(Zns_v[va])
            for arr_tr, arr_va, out_p in (
                (Zns_v[tr], Zns_v[va], p_ns),
                (np.hstack([Zns_v[tr], Zpred_tr]), np.hstack([Zns_v[va], Zpred_va]), p_pred),
                (Zsd_v[tr], Zsd_v[va], p_real),
            ):
                sc_v = StandardScaler().fit(arr_tr)
                rg_v = Ridge(alpha=100.0).fit(sc_v.transform(arr_tr), yv[tr])
                out_p[va] = rg_v.predict(sc_v.transform(arr_va))
        vig_res[vname] = {
            "n": int(len(yv)),
            "NS_only_r": round(s49._safe_pearsonr(p_ns, yv), 4),
            "NS_plus_PredSD_r": round(s49._safe_pearsonr(p_pred, yv), 4),
            "Real_SD_r": round(s49._safe_pearsonr(p_real, yv), 4),
            "NS_only_mae": round(float(mean_absolute_error(yv, p_ns)), 3),
            "NS_plus_PredSD_mae": round(float(mean_absolute_error(yv, p_pred)), 3),
            "Real_SD_mae": round(float(mean_absolute_error(yv, p_real)), 3),
            "n_delta_available": int(ok_delta.sum()),
        }
    ds4902_res["behavioral_vigilance_substitutability"] = vig_res

    # Cross-state spectral mimicry: Does Sleep Deprivation make closed-eyes EEG look "eyes-open" to p_spec vs M4?
    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    gmode = str(router_dev4["selected_gate_mode"])
    mimicry = {}
    for tag_m, Xm, Lm in (("EC_NormalSleep", X_ec_ns, L_ec_ns), ("EC_SleepDeprived", X_ec_sd, L_ec_sd), ("EO_NormalSleep", X_eo_ns, L_eo_ns), ("EO_SleepDeprived", X_eo_sd, L_eo_sd)):
        Xmc = s24.apply_car(Xm, Lm)
        ps_all, po_all, m4_all = [], [], []
        for i in range(len(Xmc)):
            ps, po, pm4 = s49._score_windows_m4(Xmc[i, : int(Lm[i])], det_b, oc_b, gmode)
            ps_all.append(ps)
            po_all.append(po)
            m4_all.append(pm4)
        ps_f, po_f, m4_f = np.concatenate(ps_all), np.concatenate(po_all), np.concatenate(m4_all)
        mimicry[tag_m] = {
            "n_sub": int(len(Xmc)), "n_win": int(len(ps_f)),
            "pspec_ge050": round(float(np.mean(ps_f >= 0.50)), 4),
            "pocular_ge050": round(float(np.mean(po_f >= 0.50)), 4),
            "m4_ge050": round(float(np.mean(m4_f >= 0.50)), 4),
        }
    ds4902_res["sleep_deprivation_eyestate_mimicry_audit"] = mimicry

    # -------------------------------------------------------------------------
    # 3B. Dortmund Pre vs Post 2-Hour Cognitive Fatigue Battery (n=608, fixed EC & fixed EO)
    # -------------------------------------------------------------------------
    dfd = pd.read_csv(DORTMUND_CSV)
    df1 = dfd[dfd["session_id"] == "ses-1"]
    piv_pre_ec = df1[(df1["context"] == "pre") & (df1["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    piv_post_ec = df1[(df1["context"] == "post") & (df1["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    piv_pre_eo = df1[(df1["context"] == "pre") & (df1["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    piv_post_eo = df1[(df1["context"] == "post") & (df1["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    pids_d = sorted(set(piv_pre_ec) & set(piv_post_ec) & set(piv_pre_eo) & set(piv_post_eo))
    if smoke:
        pids_d = pids_d[:40]

    def _load_dort_pair(map_a, map_b, pids_use):
        Xa, La, Xb, Lb = [], [], [], []
        for p in pids_use:
            za_ = np.load(map_a[p], allow_pickle=True)
            zb_ = np.load(map_b[p], allow_pickle=True)
            wa, la = s51._extract_8ep_from_continuous(za_["eeg_physical"] if "eeg_physical" in za_.files else za_["eeg"], max_ep=8)
            wb, lb = s51._extract_8ep_from_continuous(zb_["eeg_physical"] if "eeg_physical" in zb_.files else zb_["eeg"], max_ep=8)
            if la >= 4 and lb >= 4:
                Xa.append(wa); La.append(la); Xb.append(wb); Lb.append(lb)
        return np.stack(Xa, axis=0), np.asarray(La, dtype=int), np.stack(Xb, axis=0), np.asarray(Lb, dtype=int)

    Xd_pre_ec, Ld_pre_ec, Xd_post_ec, Ld_post_ec = _load_dort_pair(piv_pre_ec, piv_post_ec, pids_d)
    Xd_pre_eo, Ld_pre_eo, Xd_post_eo, Ld_post_eo = _load_dort_pair(piv_pre_eo, piv_post_eo, pids_d)
    dort_fatigue = {
        "n_fixed_ec": int(len(Ld_pre_ec)),
        "n_fixed_eo": int(len(Ld_pre_eo)),
        "fixed_EC_Pre_vs_Post_2hBattery": _run_disjoint_half_state_predictability(Xd_pre_ec, Ld_pre_ec, Xd_post_ec, Ld_post_ec, "Dortmund_FixedEC_PrePost", SEED + 321, smoke),
        "fixed_EO_Pre_vs_Post_2hBattery": _run_disjoint_half_state_predictability(Xd_pre_eo, Ld_pre_eo, Xd_post_eo, Ld_post_eo, "Dortmund_FixedEO_PrePost", SEED + 322, smoke),
    }

    # -------------------------------------------------------------------------
    # 3C. Mumtaz 3-State Rest (EC/EO) vs Visual Oddball Cognitive TASK (n=44 MDD/HC)
    # -------------------------------------------------------------------------
    mum = s51.load_mumtaz_clean_paired()
    mtk = mum["has_task"]
    Xec_m, Lec_m = mum["X_ec"][mtk], mum["l_ec"][mtk]
    Xeo_m, Leo_m = mum["X_eo"][mtk], mum["l_eo"][mtk]
    Xtk_m, Ltk_m = mum["X_task"][mtk], mum["l_task"][mtk]
    ym = mum["y"][mtk]
    folds_m = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 333).split(np.zeros(len(ym)), ym))

    # Equal-duration (4+4 epochs = 32s) comparison: 2xEC, 2xEO, 2xTASK, Real_EO+TASK, Real_EC+TASK, EO+PredTASK (feature-level Ridge strictly inside fold)
    p_ec = s51._eval_welch_spd_5fold_retrain(Xec_m, Lec_m, ym, folds_m, SEED + 334)
    p_eo = s51._eval_welch_spd_5fold_retrain(Xeo_m, Leo_m, ym, folds_m, SEED + 334)
    p_tk = s51._eval_welch_spd_5fold_retrain(Xtk_m, Ltk_m, ym, folds_m, SEED + 334)
    # Split-half equal total duration (4 epochs from A + 4 epochs from B)
    Xeo_mA, Leo_mA, Xeo_mB, Leo_mB = s51._split_halves(Xeo_m, Leo_m)
    Xtk_mA, Ltk_mA, Xtk_mB, Ltk_mB = s51._split_halves(Xtk_m, Ltk_m)
    p_2eo = 0.5 * (s51._eval_welch_spd_5fold_retrain(Xeo_mA, Leo_mA, ym, folds_m, SEED + 335) + s51._eval_welch_spd_5fold_retrain(Xeo_mB, Leo_mB, ym, folds_m, SEED + 336))
    p_2tk = 0.5 * (s51._eval_welch_spd_5fold_retrain(Xtk_mA, Ltk_mA, ym, folds_m, SEED + 335) + s51._eval_welch_spd_5fold_retrain(Xtk_mB, Ltk_mB, ym, folds_m, SEED + 336))
    p_eo_tk = 0.5 * (s51._eval_welch_spd_5fold_retrain(Xeo_mA, Leo_mA, ym, folds_m, SEED + 335) + s51._eval_welch_spd_5fold_retrain(Xtk_mB, Ltk_mB, ym, folds_m, SEED + 336))
    mum_pred = _run_disjoint_half_state_predictability(Xeo_m, Leo_m, Xtk_m, Ltk_m, "Mumtaz_EO_vs_TASK", SEED + 339, smoke)

    mumtaz_3state = {
        "n": int(len(ym)), "n_mdd": int(ym.sum()), "n_hc": int((1 - ym).sum()),
        "auroc_full_EC": round(float(roc_auc_score(ym, p_ec)), 4),
        "auroc_full_EO": round(float(roc_auc_score(ym, p_eo)), 4),
        "auroc_full_TASK": round(float(roc_auc_score(ym, p_tk)), 4),
        "equal_dur_2xEO": round(float(roc_auc_score(ym, p_2eo)), 4),
        "equal_dur_2xTASK": round(float(roc_auc_score(ym, p_2tk)), 4),
        "equal_dur_Real_EO_plus_TASK": round(float(roc_auc_score(ym, p_eo_tk)), 4),
        "boot_TASK_vs_EO": s51._paired_boot_diff_1d(ym, p_tk, p_eo, n_boot, SEED + 340),
        "boot_RealDual_vs_2xEO": s51._paired_boot_diff_1d(ym, p_eo_tk, p_2eo, n_boot, SEED + 341),
        "EO_vs_TASK_predictability": mum_pred,
    }

    return {
        "ds004902_sleep_deprivation": ds4902_res,
        "dortmund_cognitive_fatigue": dort_fatigue,
        "mumtaz_rest_vs_cognitive_task": mumtaz_3state,
    }


# =============================================================================
# BLOCK 4 (T2-3 | Q1 & Q9): 5-Year Longitudinal Paired Reactivity ICC &
#                           PsyEEG Multi-Visit Variance Decomposition
# =============================================================================

def _worker_load_psyeeg_visit(task: Tuple[int, str]) -> Dict[str, Any]:
    """Load one PsyEEG EDF via exact Step 17 worker and extract despike/edit-ready features."""
    rec_idx, edf_path = task
    res = s17._worker_load_psyeeg_edf((rec_idx, edf_path))
    if not res["ok"]:
        return {"rec_idx": rec_idx, "ok": False}
    wins = res["wins"].astype(np.float32)
    wins = wins - wins.mean(axis=1, keepdims=True)
    # Subsample up to 16 uniform windows for fast exact Welch/SPD & editing (sufficient for 64s clinical visit)
    sel_idx = np.linspace(0, len(wins) - 1, min(16, len(wins)), dtype=int)
    w_sub = wins[sel_idx]
    f_sp = res["det_feats"][sel_idx].astype(np.float32)
    f_oc = s44.extract_ocular_kinematic_features(w_sub).astype(np.float32)
    return {"rec_idx": rec_idx, "ok": True, "wins": w_sub, "f_spec": f_sp, "f_oc": f_oc}


def run_block4_longitudinal_icc_and_var_decomp(
    d4: Any, ok_dev: np.ndarray, b_v4_dev4: Dict[str, Any], router_dev4: Dict[str, Any],
    device: torch.device, n_boot: int, smoke: bool
) -> Dict[str, Any]:
    print("\n=== [BLOCK 4 / T2-3 | Q1 & Q9] Dortmund 5-Year Paired Reactivity ICC & PsyEEG Multi-Visit Variance Decomposition ===", flush=True)
    # -------------------------------------------------------------------------
    # 4A. Dortmund 5-Year Longitudinal Paired EC + EO (ses-1 pre vs ses-2 pre, n=208)
    # -------------------------------------------------------------------------
    dfd = pd.read_csv(DORTMUND_CSV)
    m_s1_ec = dfd[(dfd["session_id"] == "ses-1") & (dfd["context"] == "pre") & (dfd["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    m_s1_eo = dfd[(dfd["session_id"] == "ses-1") & (dfd["context"] == "pre") & (dfd["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    m_s2_ec = dfd[(dfd["session_id"] == "ses-2") & (dfd["context"] == "pre") & (dfd["state"] == "EC")].set_index("person_id")["signal_path"].to_dict()
    m_s2_eo = dfd[(dfd["session_id"] == "ses-2") & (dfd["context"] == "pre") & (dfd["state"] == "EO")].set_index("person_id")["signal_path"].to_dict()
    pids_5y = sorted(set(m_s1_ec) & set(m_s1_eo) & set(m_s2_ec) & set(m_s2_eo))
    if smoke:
        pids_5y = pids_5y[:30]

    X1_ec, L1_ec, X1_eo, L1_eo, X2_ec, L2_ec, X2_eo, L2_eo = [], [], [], [], [], [], [], []
    for p in pids_5y:
        arrs = []
        ok_p = True
        for mp in (m_s1_ec, m_s1_eo, m_s2_ec, m_s2_eo):
            z = np.load(mp[p], allow_pickle=True)
            w, l = s51._extract_8ep_from_continuous(z["eeg_physical"] if "eeg_physical" in z.files else z["eeg"], max_ep=8)
            if l < 4:
                ok_p = False
                break
            arrs.append((w, l))
        if ok_p:
            X1_ec.append(arrs[0][0]); L1_ec.append(arrs[0][1])
            X1_eo.append(arrs[1][0]); L1_eo.append(arrs[1][1])
            X2_ec.append(arrs[2][0]); L2_ec.append(arrs[2][1])
            X2_eo.append(arrs[3][0]); L2_eo.append(arrs[3][1])
    X1_ec, L1_ec = np.stack(X1_ec), np.asarray(L1_ec, dtype=int)
    X1_eo, L1_eo = np.stack(X1_eo), np.asarray(L1_eo, dtype=int)
    X2_ec, L2_ec = np.stack(X2_ec), np.asarray(L2_ec, dtype=int)
    X2_eo, L2_eo = np.stack(X2_eo), np.asarray(L2_eo, dtype=int)

    # Compute SPD ref & PC1 on ses-1 EC/EO for interpretable 6 features
    N5y = len(L1_ec)
    covs_s1 = s14.compute_spd_covariances(s24.apply_car(X1_ec, L1_ec), L1_ec, shrink=0.05)
    # Normalize traces
    covs_s1_n = np.array([c / max(float(np.trace(c)) / 16.0, 1e-12) for c in covs_s1])
    spd_ref_s1 = s14.riemannian_mean(covs_s1_n)
    M1_ec = s7.compute_mean_log_stft_45(s24.apply_car(X1_ec, L1_ec), L1_ec).astype(np.float64)
    M1_eo = s7.compute_mean_log_stft_45(s24.apply_car(X1_eo, L1_eo), L1_eo).astype(np.float64)
    M2_ec = s7.compute_mean_log_stft_45(s24.apply_car(X2_ec, L2_ec), L2_ec).astype(np.float64)
    M2_eo = s7.compute_mean_log_stft_45(s24.apply_car(X2_eo, L2_eo), L2_eo).astype(np.float64)
    Z1_ec = (M1_ec - M1_ec.mean(axis=(1, 2), keepdims=True)).reshape(N5y, 720)
    Z1_eo = (M1_eo - M1_eo.mean(axis=(1, 2), keepdims=True)).reshape(N5y, 720)
    Z2_ec = (M2_ec - M2_ec.mean(axis=(1, 2), keepdims=True)).reshape(N5y, 720)
    Z2_eo = (M2_eo - M2_eo.mean(axis=(1, 2), keepdims=True)).reshape(N5y, 720)
    pc1 = (Z1_eo - Z1_ec).mean(axis=0)
    pc1 = pc1 / max(float(np.linalg.norm(pc1)), 1e-12)

    f1_ec, _, _ = s51._extract_6_phys_features(X1_ec, L1_ec, spd_ref_s1, pc1)
    f1_eo, _, _ = s51._extract_6_phys_features(X1_eo, L1_eo, spd_ref_s1, pc1)
    f2_ec, _, _ = s51._extract_6_phys_features(X2_ec, L2_ec, spd_ref_s1, pc1)
    f2_eo, _, _ = s51._extract_6_phys_features(X2_eo, L2_eo, spd_ref_s1, pc1)

    icc_5yr = {}
    for fn in f1_ec:
        icc_5yr[fn] = {
            "EC_5yr_retest": _icc_a1_and_var_decomp(f1_ec[fn], f2_ec[fn]),
            "EO_5yr_retest": _icc_a1_and_var_decomp(f1_eo[fn], f2_eo[fn]),
            "Reactivity_EO_minus_EC_5yr_retest": _icc_a1_and_var_decomp(f1_eo[fn] - f1_ec[fn], f2_eo[fn] - f2_ec[fn]),
        }

    # 720D median 5-year reactivity repeatability + 5-year cross-session cross-state prediction (ses-1 EO -> ses-2 EC, person-isolated 5-fold CV)
    d1_720 = Z1_ec - Z1_eo
    d2_720 = Z2_ec - Z2_eo
    med_r_react_5y = float(np.median([s49._safe_pearsonr(d1_720[:, j], d2_720[:, j]) for j in range(720)]))
    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED + 401)
    pred_m1_5y = np.zeros_like(Z2_ec)
    pred_m5_5y = np.zeros_like(Z2_ec)
    for tr, va in kf5.split(np.arange(N5y)):
        pred_m1_5y[va] = Z1_eo[va] + (Z2_ec[tr] - Z1_eo[tr]).mean(axis=0, keepdims=True)
        rg = Ridge(alpha=100.0).fit(Z1_eo[tr], Z2_ec[tr] - Z1_eo[tr])
        pred_m5_5y[va] = Z1_eo[va] + rg.predict(Z1_eo[va])
    dtrue_5y = Z2_ec - Z2_eo
    var_d5y = float(np.sum((dtrue_5y - dtrue_5y.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    var_t5y = float(np.sum((Z2_ec - Z2_ec.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    dort_5y_res = {
        "n_5yr_paired": int(N5y),
        "features_5yr_icc": icc_5yr,
        "720d_reactivity_5yr_median_r": round(med_r_react_5y, 4),
        "cross_5yr_ses1EO_to_ses2EC": {
            "M1_R2_target": round(1.0 - float(np.sum((Z2_ec - pred_m1_5y) ** 2)) / var_t5y, 4),
            "M5_R2_target": round(1.0 - float(np.sum((Z2_ec - pred_m5_5y) ** 2)) / var_t5y, 4),
            "M1_R2_change_vs_ses2_EO": round(1.0 - float(np.sum((dtrue_5y - (pred_m1_5y - Z1_eo)) ** 2)) / var_d5y, 4),
            "M5_R2_change_vs_ses2_EO": round(1.0 - float(np.sum((dtrue_5y - (pred_m5_5y - Z1_eo)) ** 2)) / var_d5y, 4),
            "M5_r_change_median": round(float(np.median([s49._safe_pearsonr((pred_m5_5y - Z1_eo)[:, j], dtrue_5y[:, j]) for j in range(720)])), 4),
        },
    }
    print(
        f"  [Dortmund 5-Yr Longitudinal n={N5y}] 5yr Reactivity ICC: occ_alpha={icc_5yr['occ_alpha_log']['Reactivity_EO_minus_EC_5yr_retest']['icc_a1']:.3f} | "
        f"aper_exp={icc_5yr['aper_exp']['Reactivity_EO_minus_EC_5yr_retest']['icc_a1']:.3f} | "
        f"720D med r={med_r_react_5y:.3f} | 5yr ses1EO->ses2EC M5 R2_chg={dort_5y_res['cross_5yr_ses1EO_to_ses2EC']['M5_R2_change_vs_ses2_EO']:+.3f}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 4B. PsyEEG Multi-Visit Variance Decomposition (Visit 1 vs Visit 2, zero PII)
    # -------------------------------------------------------------------------
    with open(s25b.PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    multi_rows = [r for r in rows if int(r.get("edf_count", "0") or 0) >= 2]
    if smoke:
        multi_rows = multi_rows[:40]
    else:
        # Cap at 500 deterministic multi-visit patients (or all ~1,065 if <=1,200 — let's use ALL multi_rows!)
        pass

    visit_tasks = []
    pair_map = []
    gap_days_list = []
    for anon_i, r in enumerate(multi_rows):
        pdir = s17.PSYEEG_COLLATE / r["patient_id"].strip()
        if not pdir.is_dir():
            continue
        edfs_dated = []
        for ep in pdir.glob("*.edf"):
            m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ep.stem)
            if m_dt:
                try:
                    dt_v = datetime.strptime(m_dt.group(1), "%Y-%m-%d")
                    edfs_dated.append((dt_v, ep))
                except Exception:
                    continue
        if len(edfs_dated) < 2:
            continue
        edfs_dated.sort(key=lambda t: (t[0], t[1].name))
        dt_first, ep_first = edfs_dated[0]
        dt_last, ep_last = edfs_dated[-1]
        gap_d = (dt_last - dt_first).days
        if gap_d <= 0:
            continue  # Require strictly distinct recording dates!
        idx1 = len(visit_tasks)
        visit_tasks.append((idx1, str(ep_first)))
        idx2 = len(visit_tasks)
        visit_tasks.append((idx2, str(ep_last)))
        pair_map.append((anon_i, idx1, idx2, gap_d))
        gap_days_list.append(gap_d)

    with ProcessPoolExecutor(max_workers=12) as ex:
        loaded_v = list(ex.map(_worker_load_psyeeg_visit, visit_tasks, chunksize=8))

    # Fit locked DEV4 EC Brain-Age head (welch_165d + welch_si85d)
    idx_dev = np.flatnonzero(ok_dev)[:200] if smoke else np.flatnonzero(ok_dev)
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    w165_tr = s44._extract_welch165(xec_tr, lec_tr).astype(np.float64)
    sc_w165 = StandardScaler().fit(w165_tr)
    reg_w165 = Ridge(alpha=100.0).fit(sc_w165.transform(w165_tr), age_tr)

    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    mu_s, sd_s, clf_s = det_b
    mu_o, sd_o, clf_o = oc_b
    gmode = str(router_dev4["selected_gate_mode"])
    p_low = float(router_dev4["selected_p_low"])
    gamma = float(router_dev4["selected_gamma"])

    # Filter valid pairs
    valid_pairs = [(i1, i2, gd) for (_, i1, i2, gd) in pair_map if loaded_v[i1]["ok"] and loaded_v[i2]["ok"]]
    # Score 6 strategies per visit: Naive_All, Despike_Only, Discard_EO_pspec, Discard_EO_M4, Soft_DtE_pspec, M4_Soft_DtE
    strats = ("Naive_All", "Despike_Only", "Discard_EO_pspec", "Discard_EO_M4", "Soft_DtE_pspec", "M4_Soft_DtE")
    age_v1 = {st: [] for st in strats}
    age_v2 = {st: [] for st in strats}
    alp_v1 = {st: [] for st in strats}
    alp_v2 = {st: [] for st in strats}

    def _score_one_visit(rec: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
        w_raw = rec["wins"]  # (K, 16, 800)
        K = len(w_raw)
        X1 = w_raw[None, :, :, :]
        L1 = np.array([K], dtype=int)
        w_desp = s24.apply_car(s7.apply_short_window_compression(X1, L1, kappa=1.5), L1)[0]
        w_v4 = s42.synth_eo2ec_v4(X1, L1, b_v4_dev4, device)["WaveEdit_v4_ZS"][0]
        ps = clf_s.predict_proba(np.nan_to_num((rec["f_spec"] - mu_s) / sd_s))[:, 1]
        po = clf_o.predict_proba(np.nan_to_num((rec["f_oc"] - mu_o[None, :]) / sd_o[None, :]))[:, 1]
        pm4 = s44.combine_conjoint_prob(ps, po, gmode)

        def _pred_and_alpha(arr_k: np.ndarray) -> Tuple[float, float]:
            if len(arr_k) == 0:
                return float("nan"), float("nan")
            x_in = arr_k[None, :, :, :].astype(np.float32)
            l_in = np.array([len(arr_k)], dtype=int)
            f165 = s44._extract_welch165(x_in, l_in)
            a_hat = float(reg_w165.predict(sc_w165.transform(f165))[0])
            M = s7.compute_mean_log_stft_45(x_in, l_in)[0]
            alp = float(M[OCC_IDX, 7:13].mean())
            return a_hat, alp

        w_sp = s42.soft_dte_margin_weight(ps, p_low=p_low, gamma=gamma).astype(np.float32)
        w_m4 = s42.soft_dte_margin_weight(pm4, p_low=p_low, gamma=gamma).astype(np.float32)
        mix_sp = (1.0 - w_sp[:, None, None]) * w_desp + w_sp[:, None, None] * w_v4
        mix_sp -= mix_sp.mean(axis=1, keepdims=True)
        mix_m4 = (1.0 - w_m4[:, None, None]) * w_desp + w_m4[:, None, None] * w_v4
        mix_m4 -= mix_m4.mean(axis=1, keepdims=True)

        return {
            "Naive_All": _pred_and_alpha(w_raw),
            "Despike_Only": _pred_and_alpha(w_desp),
            "Discard_EO_pspec": _pred_and_alpha(w_desp[ps < 0.50]),
            "Discard_EO_M4": _pred_and_alpha(w_desp[pm4 < 0.50]),
            "Soft_DtE_pspec": _pred_and_alpha(mix_sp),
            "M4_Soft_DtE": _pred_and_alpha(mix_m4),
        }

    for i1, i2, _ in valid_pairs:
        r1 = _score_one_visit(loaded_v[i1])
        r2 = _score_one_visit(loaded_v[i2])
        for st in strats:
            age_v1[st].append(r1[st][0]); age_v2[st].append(r2[st][0])
            alp_v1[st].append(r1[st][1]); alp_v2[st].append(r2[st][1])

    valid_gaps = [gd for (_, _, gd) in valid_pairs]
    psyeeg_var = {
        "n_multi_visit_pairs_loaded": int(len(valid_pairs)),
        "median_inter_visit_days": round(float(np.median(valid_gaps)), 1) if valid_gaps else None,
        "brain_age_welch165": {},
        "occipital_alpha": {},
    }
    for st in strats:
        a1, a2 = np.asarray(age_v1[st], dtype=np.float64), np.asarray(age_v2[st], dtype=np.float64)
        al1, al2 = np.asarray(alp_v1[st], dtype=np.float64), np.asarray(alp_v2[st], dtype=np.float64)
        psyeeg_var["brain_age_welch165"][st] = _icc_a1_and_var_decomp(a1, a2)
        psyeeg_var["brain_age_welch165"][st]["pair_retention"] = round(float(np.mean(np.isfinite(a1) & np.isfinite(a2))), 4) if len(a1) > 0 else None
        psyeeg_var["occipital_alpha"][st] = _icc_a1_and_var_decomp(al1, al2)

    # Paired bootstrap comparing M4_Soft_DtE vs Naive_All & vs Despike_Only on sigma2_within & sigma2_between
    rng_v = np.random.default_rng(SEED + 450)
    boot_var = {}
    for s_a, s_b in (("M4_Soft_DtE", "Naive_All"), ("M4_Soft_DtE", "Despike_Only"), ("M4_Soft_DtE", "Discard_EO_M4")):
        x1a, x2a = np.asarray(age_v1[s_a]), np.asarray(age_v2[s_a])
        x1b, x2b = np.asarray(age_v1[s_b]), np.asarray(age_v2[s_b])
        ok = np.isfinite(x1a) & np.isfinite(x2a) & np.isfinite(x1b) & np.isfinite(x2b)
        x1a, x2a, x1b, x2b = x1a[ok], x2a[ok], x1b[ok], x2b[ok]
        n_ok = len(x1a)
        if n_ok < 5:
            boot_var[f"{s_a}_minus_{s_b}"] = {"n_common_pairs": int(n_ok), "insufficient_pairs": True}
            continue
        dw, db, dicc = [], [], []
        for _ in range(n_boot):
            idx = rng_v.integers(0, n_ok, n_ok)
            da = _icc_a1_and_var_decomp(x1a[idx], x2a[idx])
            db_ = _icc_a1_and_var_decomp(x1b[idx], x2b[idx])
            if da["sigma2_within"] is None or db_["sigma2_within"] is None:
                continue
            dw.append(da["sigma2_within"] - db_["sigma2_within"])
            db.append(da["sigma2_between"] - db_["sigma2_between"])
            dicc.append(da["icc_a1"] - db_["icc_a1"])
        dw, db, dicc = np.asarray(dw), np.asarray(db), np.asarray(dicc)
        if len(dw) == 0:
            boot_var[f"{s_a}_minus_{s_b}"] = {"n_common_pairs": int(n_ok), "insufficient_pairs": True}
            continue
        boot_var[f"{s_a}_minus_{s_b}"] = {
            "n_common_pairs": int(n_ok),
            "delta_sigma2_within": round(float(np.mean(dw)), 3),
            "ci95_within": [round(float(np.percentile(dw, 2.5)), 3), round(float(np.percentile(dw, 97.5)), 3)],
            "delta_sigma2_between": round(float(np.mean(db)), 3),
            "ci95_between": [round(float(np.percentile(db, 2.5)), 3), round(float(np.percentile(db, 97.5)), 3)],
            "delta_icc": round(float(np.mean(dicc)), 4),
            "ci95_icc": [round(float(np.percentile(dicc, 2.5)), 4), round(float(np.percentile(dicc, 97.5)), 4)],
        }
    psyeeg_var["bootstrap_variance_contrasts"] = boot_var
    ba = psyeeg_var["brain_age_welch165"]
    _f3 = lambda v: "None" if v is None else f"{v:.3f}"
    _f1 = lambda v: "None" if v is None else f"{v:.1f}"
    print(
        f"  [PsyEEG Multi-Visit n={len(valid_pairs)}] BrainAge ICC / sig2_W / sig2_B: "
        f"Naive={_f3(ba['Naive_All']['icc_a1'])}/{_f1(ba['Naive_All']['sigma2_within'])}/{_f1(ba['Naive_All']['sigma2_between'])} | "
        f"Desp={_f3(ba['Despike_Only']['icc_a1'])}/{_f1(ba['Despike_Only']['sigma2_within'])}/{_f1(ba['Despike_Only']['sigma2_between'])} | "
        f"M4Soft={_f3(ba['M4_Soft_DtE']['icc_a1'])}/{_f1(ba['M4_Soft_DtE']['sigma2_within'])}/{_f1(ba['M4_Soft_DtE']['sigma2_between'])} (ret={_f3(ba['M4_Soft_DtE']['pair_retention'])}) | "
        f"DiscM4={_f3(ba['Discard_EO_M4']['icc_a1'])} (ret={_f3(ba['Discard_EO_M4']['pair_retention'])})",
        flush=True,
    )

    return {"dortmund_5yr_longitudinal": dort_5y_res, "psyeeg_multi_visit_variance_decomp": psyeeg_var}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated subset of b1,b2a,b2b,b3,b4 or all")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    blocks = {"b1", "b2a", "b2b", "b3", "b4"} if args.only == "all" else {x.strip() for x in args.only.split(",") if x.strip()}
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    n_boot = 200 if args.smoke else 2000
    cnn_epochs = 4 if args.smoke else 15

    p_v4_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_router_dev4 = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_v4_dev4), "router_dev4": _sha256_file(p_router_dev4)}

    print(f"Step 52 started | smoke={args.smoke} | blocks={sorted(blocks)} | device={device} | n_boot={n_boot}", flush=True)
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    dev_ids = set(int(x) for x in d4["anon_person_id"].tolist())
    ext5_ids = set(int(x) for x in z5["anon_person_id"].tolist())
    assert len(dev_ids & ext5_ids) == 0, "Bare person_id overlap DEV4 vs EXT5!"
    assert len(set(d4["cohort_code"].astype(str).tolist()) & set(z5["cohort_code"].astype(str).tolist())) == 0
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_v4_dev4, device)
    ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)
    router_dev4 = torch.load(p_router_dev4, map_location="cpu", weights_only=False)

    fm_args = None
    if blocks & {"b1", "b2a", "b2b"}:
        print("  Loading 5 frozen EEG foundation models...", flush=True)
        lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
        ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
        biot_m = s9.load_frozen_biot(device)
        cb_m = s9.load_frozen_cbramod(device)
        nrvq_dec, nrvq_sc = s9.load_frozen_neurorvq(device)
        for m_fm in (lb_m, ep_m, biot_m, cb_m, nrvq_dec):
            m_fm.eval()
        fm_args = (lb_m, lb_ch, ep_m, ep_cids, m200_256, biot_m, cb_m, nrvq_dec, nrvq_sc, device)

    result: Dict[str, Any] = {
        "meta": {
            "step": "step52_q1_q7_q8_q10_audit",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "smoke": bool(args.smoke),
            "blocks": sorted(blocks),
            "device": str(device),
            "n_boot": int(n_boot),
            "cnn_epochs": int(cnn_epochs),
            "locked_sha256_before": sha_before,
        }
    }

    if blocks & {"b1", "b2a"}:
        r_b1, r_b2a = run_block1_and_block2a_ext5(
            d4, z5, ok_dev, b_v4_dev4, fm_args, device, cnn_epochs, n_boot, args.smoke,
            run_b1=("b1" in blocks), run_b2=("b2a" in blocks),
        )
        if "b1" in blocks:
            result["b1_t14a_2x2_spectral_envelope_ablation"] = r_b1
        if "b2a" in blocks:
            result["b2a_t14b_ext5_3tier_deployment"] = r_b2a

    if "b2b" in blocks:
        result["b2b_t14c_bidirectional_285_pd"] = run_block2b_bidirectional_285_pd(
            d4, ok_dev, b_v4_dev4, fm_args, device, cnn_epochs, n_boot, args.smoke
        )

    if "b3" in blocks:
        result["b3_t15_second_and_third_states"] = run_block3_second_and_third_states(
            router_dev4, n_boot, args.smoke
        )

    if "b4" in blocks:
        result["b4_t23_longitudinal_icc_and_variance_decomp"] = run_block4_longitudinal_icc_and_var_decomp(
            d4, ok_dev, b_v4_dev4, router_dev4, device, n_boot, args.smoke
        )

    sha_after = {"v4_dev4": _sha256_file(p_v4_dev4), "router_dev4": _sha256_file(p_router_dev4)}
    assert sha_before == sha_after, f"Locked checkpoint modified! {sha_before} vs {sha_after}"
    result["meta"]["locked_sha256_after"] = sha_after
    result["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

    out_path = Path(args.out) if args.out else (OUT_SMOKE_JSON if args.smoke else OUT_JSON)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Step 52 completed in {result['meta']['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
