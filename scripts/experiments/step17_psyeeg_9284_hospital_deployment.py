#!/usr/bin/env python3
"""
Step 17: Large-Scale Real-World Hospital Deployment Validation on `${WAVEEDIT_HOSPITAL_A_ROOT}`
         (9,284 Patients / ~10,350 Visit-1+Visit-2 Clinical EDFs) on GPU via `gpu-queue`.

Pipeline (100% Zero-Shot Source Fitting, ZERO PsyEEG Leakage, ZERO PII Saved):
  - Stage 1 (Zero-Shot Source Models — fitted STRICTLY on public `DEV4 N=2,142`):
      * Step 16 98-dim strictly gain-invariant 4s-window EC/EO detector (`det_clf`).
      * Step 9 `B2_Step9_Lite` (`EEGDeepFilterNet`, 1-ep) & Step 15 `B2_Full8Ep_ModCoh` (`MultiScaleEEGDeepFilterNet`, 8x full-ep).
      * `DEV4` EC-trained Brain-Age Ridge heads across all 4 frozen backbones (`welch_165d`, `welch_si85d`, `frozen_eegpt`, `frozen_labram`).
  - Stage 2 (Read-Only Streaming Scan of `${WAVEEDIT_HOSPITAL_A_ROOT}/collate/` + Batched GPU Feature Extraction):
      * 12-worker parallel EDF parsing (200 Hz `CH16`, 0.5-45 Hz BP + CAR in uV, bad-window rejection).
      * Zero-shot EC/EO detection on ALL valid 4s windows of every recording (~750k+ windows) for full-cohort EO panorama.
      * Batched GPU synthesis & 4-backbone encoding for 5 deployment strategies (+ `Detected_EC_Only` & `Detected_EO_Only` for mixed-state patients):
          1. `Naive_All`               : raw unlabeled mixed recording (hospital status quo)
          2. `Discard_EO`              : drop detected EO windows (`p_EO >= 0.5`; fallback to min-p_EO if all EO)
          3. `Blind_Edit_All`          : blindly apply `B2_Step9_Lite` to ALL windows (incl. clean EC)
          4. `Detect_then_Edit_Lite`   : edit ONLY `p_EO >= 0.5` windows via `B2_Step9_Lite`; pass `p_EO < 0.5` untouched
          5. `Detect_then_Edit_ModCoh` : edit ONLY `p_EO >= 0.5` windows via `B2_Full8Ep_ModCoh`; pass `p_EO < 0.5` untouched
      * Saves strictly anonymous numeric feature cache (`cache/psyeeg_9284_anon_feats.npz`, ZERO PII/IDs/dates/filenames).
  - Stage 3 (Four Clinical Evaluations + 2,000-Draw Person-Paired Bootstrap 95% CIs):
      1. Cross-center zero-shot Brain-Age (`DEV4 EC -> PsyEEG` first visits): overall & high-EO (`>=30%` EO) subgroup.
      2. In-hospital 5-fold person-stratified CV: Brain-Age, Sex, and 5 Psychiatric Diagnosis tasks
         (`Schizophrenia vs Anxiety`, `Schizophrenia vs Depression`, `Bipolar vs Depression`, `Anxiety vs Depression`, `5-Class Macro AUROC`).
      3. Large-N Eye-State Information Increment Audit (`Detected_EC` vs `Detected_EO` vs `EC+EO` on mixed-state patients).
      4. Longitudinal Test-Retest Reliability (`~1,066` multi-visit patients, Visit 1 vs Visit 2):
         Brain-Age ICC(A,1) & `|Pred_V2 - Pred_V1|` MAE + Cross-Visit Identity Retrieval Top-1/Top-5/Cosine.

Hard Boundaries:
  - NEVER sets or mutates `CUDA_VISIBLE_DEVICES` (always launched via `gpu-queue`).
  - Strictly READ-ONLY on `/data0` and `${WAVEEDIT_HOSPITAL_A_ROOT}`; ZERO sealed pools; ZERO PII; ZERO manuscript edits.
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
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn

mne.set_log_level("ERROR")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step15_full8ep_modulation_upgrade as s15  # noqa: E402
import step16_info_increment_and_detect_then_edit as s16  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CACHE_DIR = Path("${WAVEEDIT_WORK_ROOT}/cache")
OUT_JSON = RES_DIR / "step17_psyeeg_9284_hospital_deployment.json"
OUT_CACHE = CACHE_DIR / "psyeeg_9284_anon_feats.npz"

PSYEEG_ROOT = Path("${WAVEEDIT_HOSPITAL_A_ROOT}")
PSYEEG_INDEX = PSYEEG_ROOT / "docs" / "eeg_index.csv"
PSYEEG_COLLATE = PSYEEG_ROOT / "collate"

SEED = 20261202
FS = 200.0
SOS_BP_05_45 = butter(4, [0.5, 45.0], btype="bandpass", fs=FS, output="sos")
BACKBONES = ("welch_165d", "welch_si85d", "frozen_eegpt", "frozen_labram")
STRATEGIES = ("Naive_All", "Discard_EO", "Blind_Edit_All", "Detect_then_Edit_Lite", "Detect_then_Edit_ModCoh")
DIAG_TO_CODE = {"焦虑": 0, "精分": 1, "抑郁": 2, "双相": 3, "强迫": 4, "HC": 5, "COMORBID_OR_OTHER": 6, "UNLABELED": 7}
CODE_TO_DIAG = {v: k for k, v in DIAG_TO_CODE.items()}
DIAG_EN = {0: "Anxiety", 1: "Schizophrenia", 2: "Depression", 3: "Bipolar", 4: "OCD", 5: "HC", 6: "Comorbid_Other", 7: "Unlabeled"}


# ---------------------------------------------------------------------------
# Fast Vectorized GPU Physics: A'-2 Synthesis + Welch 165d/si85d + Frozen FMs
# ---------------------------------------------------------------------------

def build_torch_welch_masks(device: torch.device) -> Dict[str, Any]:
    freqs = torch.fft.rfftfreq(200, d=1.0 / FS, device=device)  # 101 bins (0..100 Hz, 1 Hz/bin)
    bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
    b_masks = [(freqs >= lo) & (freqs < hi) for lo, hi in bands]
    tot_mask = (freqs >= 1.0) & (freqs <= 45.0)
    return {"win200": torch.hann_window(200, device=device), "win64": torch.hann_window(64, device=device), "b_masks": b_masks, "tot_mask": tot_mask}


@torch.no_grad()
def extract_welch_165_si85_torch(wins: torch.Tensor, wm: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized GPU Welch 165D & scale-invariant 85D matching `s7.extract_welch_and_morphology`:
      wins: (K, 16, 800) float32 on GPU -> returns subject-averaged (165,), (85,) float32 numpy.
    """
    K, C, T = wins.shape
    x = wins.reshape(K * C, T)
    S = torch.stft(x, n_fft=200, hop_length=100, win_length=200, window=wm["win200"], return_complex=True)
    # Match scipy welch PSD scaling up to constant factor (log-power is shift-invariant for Ridge)
    P = (S.real.pow(2) + S.imag.pow(2)).reshape(K, C, 101, -1).mean(dim=(0, 3))  # (16, 101)
    tot = P[:, wm["tot_mask"]].sum(dim=-1, keepdim=True).clamp(min=1e-12)  # (16, 1)

    abs_lp = torch.stack([torch.log10(P[:, m].sum(dim=-1).clamp(min=1e-12)) for m in wm["b_masks"]], dim=-1)  # (16, 5)
    rel_bp = torch.stack([P[:, m].sum(dim=-1) / tot[:, 0] for m in wm["b_masks"]], dim=-1)  # (16, 5)
    log_rel = torch.log10(rel_bp.clamp(min=1e-8))  # (16, 5)

    # 5 regional summaries (Frontal, Central, Parietal, Occipital, Temporal) on alpha/theta ratio
    alpha_p = P[:, wm["b_masks"][2]].sum(dim=-1)
    theta_p = P[:, wm["b_masks"][1]].sum(dim=-1).clamp(min=1e-12)
    at_ratio = torch.log10((alpha_p / theta_p).clamp(min=1e-8))
    reg_idx = [[0, 1, 2, 3], [4, 5], [6, 7], [8, 9], [10, 11, 12, 13, 14, 15]]
    reg_at = torch.stack([at_ratio[idx].mean() for idx in reg_idx])  # (5,)

    f_si85 = torch.cat([log_rel.reshape(-1), reg_at], dim=0)  # 80 + 5 = 85
    f_165 = torch.cat([abs_lp.reshape(-1), f_si85], dim=0)     # 80 + 85 = 165
    return f_165.cpu().numpy().astype(np.float32), f_si85.cpu().numpy().astype(np.float32)


@torch.no_grad()
def compute_mean_log_stft45_torch(wins: torch.Tensor, win200: torch.Tensor) -> torch.Tensor:
    """wins: (K, 16, 800) -> (16, 45) mean log-power over 1..45 Hz."""
    K, C, T = wins.shape
    S = torch.stft(wins.reshape(K * C, T), n_fft=200, hop_length=100, win_length=200, window=win200, return_complex=True)
    P = (S.real.pow(2) + S.imag.pow(2))[:, 1:46, :].reshape(K, C, 45, -1)
    return torch.log(P + 1e-12).mean(dim=(0, 3))  # (16, 45)


@torch.no_grad()
def synthesize_Aprime2_torch(
    wins: torch.Tensor,
    dM_hat: torch.Tensor,
    win64: torch.Tensor,
    win200: torch.Tensor,
    kappa: float = 1.5,
) -> torch.Tensor:
    """
    GPU-accelerated A'-2 (`wins`: (K, 16, 800), `dM_hat`: (16, 45)):
      1. Short-window n_fft=64 MAD/tanh transient compression (phase-preserving).
      2. Re-anchored zero-phase spectral shaping (rfft real gain on 1..45 Hz) + CAR.
    """
    K, C, T = wins.shape
    M_in = compute_mean_log_stft45_torch(wins, win200)  # (16, 45)

    # 1. Short-window MAD/tanh compression
    S64 = torch.stft(wins.reshape(K * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True)
    _, Fb, Tf = S64.shape
    S64 = S64.reshape(K, C, Fb, Tf)
    mag = torch.abs(S64)
    phase = S64 / mag.clamp(min=1e-12)
    flat_mag = mag.permute(1, 2, 0, 3).reshape(C, Fb, K * Tf)
    med = torch.median(flat_mag, dim=-1).values.reshape(1, C, Fb, 1)
    mad = (1.4826 * torch.median(torch.abs(flat_mag - med.reshape(C, Fb, 1)), dim=-1).values).clamp(min=1e-6).reshape(1, C, Fb, 1)
    tau = float(kappa) * mad
    mag_c = med + tau * torch.tanh((mag - med) / tau)
    x_c = torch.istft((mag_c * phase).reshape(K * C, Fb, Tf), n_fft=64, hop_length=16, win_length=64, window=win64, length=T).reshape(K, C, T)
    x_c = x_c - x_c.mean(dim=1, keepdim=True)

    # 2. Re-anchored zero-phase spectral shaping (exact real-valued frequency response -> zero phase!)
    M_clean = compute_mean_log_stft45_torch(x_c, win200)
    dM_re = torch.clamp((M_in + dM_hat) - M_clean, -3.0, 3.0)  # (16, 45)
    # Interpolate 1..45 Hz gain onto 800-pt rfft grid (401 bins, 0.25 Hz/bin)
    freqs_rfft = torch.fft.rfftfreq(T, d=1.0 / FS, device=wins.device)  # (401,)
    gain = torch.ones((C, len(freqs_rfft)), device=wins.device, dtype=torch.float32)
    g45 = torch.exp(0.5 * dM_re)  # (16, 45) at 1..45 Hz
    # Linear interpolation for 1..45 Hz
    f_clamped = freqs_rfft.clamp(1.0, 45.0)
    idx0 = torch.floor(f_clamped).long() - 1  # 0..44
    idx1 = (idx0 + 1).clamp(max=44)
    frac = (f_clamped - torch.floor(f_clamped))[None, :]
    g_interp = g45[:, idx0] * (1.0 - frac) + g45[:, idx1] * frac
    in_band = (freqs_rfft >= 1.0) & (freqs_rfft <= 45.0)
    gain[:, in_band] = g_interp[:, in_band]
    X_fft = torch.fft.rfft(x_c, dim=-1)
    x_out = torch.fft.irfft(X_fft * gain[None, :, :], n=T, dim=-1)
    return x_out - x_out.mean(dim=1, keepdim=True)


@torch.no_grad()
def encode_eegpt_labram_gpu(
    wins: torch.Tensor,
    lb_model: nn.Module,
    lb_chans: List[int],
    ep_model: nn.Module,
    ep_cids: torch.Tensor,
    m_200_256_t: torch.Tensor,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched GPU encoding of `(K, 16, 800)` uV windows through frozen EEGPT (512D) & LaBraM (200D)."""
    K = wins.shape[0]
    ep_outs, lb_outs = [], []
    for st in range(0, K, batch_size):
        xb = wins[st : st + batch_size]  # (b, 16, 800) uV
        # LaBraM: uV / 100.0 -> (b, 16, 4, 200)
        xl = (xb / 100.0).reshape(xb.shape[0], 16, 4, 200)
        fl = lb_model.forward_features(xl, input_chans=lb_chans, return_patch_tokens=False)
        lb_outs.append(fl)
        # EEGPT: linear resample 800 -> 1024 via precomputed matrix, / 100.0
        xe = torch.matmul(xb, m_200_256_t) / 100.0  # (b, 16, 1024)
        fe = ep_model(xe, ep_cids)
        if fe.ndim == 3:
            fe = fe.mean(dim=1)
        elif fe.ndim == 4:
            fe = fe.mean(dim=(1, 2))
        ep_outs.append(fe)
    Z_ep = torch.cat(ep_outs, dim=0).cpu().numpy().astype(np.float32)
    Z_lb = torch.cat(lb_outs, dim=0).cpu().numpy().astype(np.float32)
    return Z_ep, Z_lb


# ---------------------------------------------------------------------------
# Parallel Read-Only PsyEEG EDF Worker (ZERO PII Returned!)
# ---------------------------------------------------------------------------

def _worker_load_psyeeg_edf(args: Tuple[int, str]) -> Dict[str, Any]:
    """Read-only worker: parse 1 PsyEEG EDF -> 200 Hz CH16 BP+CAR uV 4s windows + 98-dim detector features."""
    rec_idx, edf_path = args
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        ch_map = {}
        for idx, ch in enumerate(raw.ch_names):
            can = s16._canonical_ch(ch)
            if can is not None and can not in ch_map:
                ch_map[can] = idx
        if any(c not in ch_map for c in s7.CH16):
            return {"rec_idx": rec_idx, "ok": False}
        picks = [ch_map[c] for c in s7.CH16]
        sfreq = float(raw.info["sfreq"])
        if abs(sfreq - FS) > 0.5:
            raw_sub = raw.copy().pick(picks)
            raw_sub.resample(FS, verbose=False)
            data = raw_sub.get_data() * 1e6  # V -> uV
        else:
            data = raw.get_data(picks=picks) * 1e6  # V -> uV

        if data.shape[1] < 800:
            return {"rec_idx": rec_idx, "ok": False}

        data = sosfiltfilt(SOS_BP_05_45, data.astype(np.float64), axis=-1)
        data = data - np.mean(data, axis=0, keepdims=True)

        n_win = data.shape[1] // 800
        wins = data[:, : n_win * 800].reshape(16, n_win, 800).transpose(1, 0, 2)  # (n_win, 16, 800) uV

        w_std = np.std(wins, axis=(1, 2))
        good = np.isfinite(w_std) & (w_std >= 1.0) & (w_std <= 250.0)
        if int(np.sum(good)) < 4:
            good = np.isfinite(w_std) & (w_std > 0.1) & (w_std <= 500.0)
        wins = wins[good]
        if len(wins) < 4:
            return {"rec_idx": rec_idx, "ok": False}

        det_feats = s16.extract_window_detector_features(wins).astype(np.float32)
        return {
            "rec_idx": rec_idx,
            "ok": True,
            "n_win_valid": int(len(wins)),
            "wins": wins.astype(np.float32),
            "det_feats": det_feats,
        }
    except Exception:
        return {"rec_idx": rec_idx, "ok": False}


# ---------------------------------------------------------------------------
# Stage 3 Evaluation Helpers (ICC, Bootstrap, 5-Fold CV)
# ---------------------------------------------------------------------------

def icc_a1(x1: np.ndarray, x2: np.ndarray) -> float:
    """Two-way mixed, single-measure absolute-agreement ICC(A,1) for longitudinal test-retest."""
    Y = np.column_stack([x1, x2]).astype(np.float64)
    n, k = Y.shape
    mean_r = Y.mean(axis=1, keepdims=True)
    mean_c = Y.mean(axis=0, keepdims=True)
    grand = Y.mean()
    msr = k * np.sum((mean_r - grand) ** 2) / max(n - 1, 1)
    msc = n * np.sum((mean_c - grand) ** 2) / max(k - 1, 1)
    mse = np.sum((Y - mean_r - mean_c + grand) ** 2) / max((n - 1) * (k - 1), 1)
    denom = msr + (k - 1) * mse + k * (msc - mse) / max(n, 1)
    return float((msr - mse) / max(denom, 1e-12))


def fit_ridge_fast(X_tr: np.ndarray, y_tr: np.ndarray, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0)) -> Tuple[Ridge, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Xs = np.nan_to_num((X_tr - mu) / sd)
    # 3-fold inner CV
    n = len(y_tr)
    perm = np.arange(n)
    best_a, best_mae = alphas[0], float("inf")
    for a in alphas:
        errs = []
        for f in range(3):
            va = perm[f::3]
            tr = np.setdiff1d(perm, va, assume_unique=True)
            m = Ridge(alpha=a).fit(Xs[tr], y_tr[tr])
            errs.append(float(np.mean(np.abs(y_tr[va] - m.predict(Xs[va])))))
        sc = float(np.mean(errs))
        if sc < best_mae:
            best_mae, best_a = sc, a
    m = Ridge(alpha=best_a).fit(Xs, y_tr)
    return m, mu, sd


def fit_logistic_fast(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = SEED) -> Tuple[LogisticRegression, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Xs = np.nan_to_num((X_tr - mu) / sd)
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300, solver="lbfgs", random_state=seed)
    clf.fit(Xs, y_tr)
    return clf, mu, sd


def paired_boot_mae_fast(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 17)
    diff = np.abs(y_true - pa) - np.abs(y_true - pb)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = diff[idx].mean(axis=1)
    return {"delta_mae": round(float(diff.mean()), 4), "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)]}


def paired_boot_auc_fast(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 29)
    n = len(y_true)
    sq_a = (pa - y_true) ** 2
    sq_b = (pb - y_true) ** 2
    d_auc, d_brier = [], []
    # Fast vectorized Brier + standard AUROC
    idx_all = rng.integers(0, n, size=(n_boot, n))
    d_brier = (sq_a - sq_b)[idx_all].mean(axis=1)
    for b in range(n_boot):
        idx = idx_all[b]
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_auc.append(float(roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])))
    return {
        "delta_auroc": round(float(roc_auc_score(y_true, pa) - roc_auc_score(y_true, pb)), 4),
        "auroc_ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)],
        "delta_brier": round(float(np.mean(sq_a - sq_b)), 4),
        "brier_ci95": [round(float(np.percentile(d_brier, 2.5)), 4), round(float(np.percentile(d_brier, 97.5)), 4)],
    }


def cross_visit_id_retrieval(Z_v1: np.ndarray, Z_v2: np.ndarray) -> Dict[str, float]:
    """Subject-level cosine retrieval matching Visit 2 -> Visit 1 gallery (N ~ 1,066)."""
    a = Z_v1 / np.maximum(np.linalg.norm(Z_v1, axis=1, keepdims=True), 1e-8)
    b = Z_v2 / np.maximum(np.linalg.norm(Z_v2, axis=1, keepdims=True), 1e-8)
    sim = b @ a.T  # (N, N)
    diag = np.diag(sim)
    ranks = np.sum(sim > diag[:, None], axis=1) + 1
    return {
        "top1": round(float(np.mean(ranks == 1)), 4),
        "top5": round(float(np.mean(ranks <= 5)), 4),
        "mean_cos": round(float(np.mean(diag)), 4),
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test on 50 patients (+ 15 multi-visit)")
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU EDF reader workers (default 12)")
    parser.add_argument("--max-win", type=int, default=16, help="Uniformly strided windows/recording for GPU editing (default 16 = 64s)")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_boot = 200 if args.smoke else 2000
    ep_lite = 4 if args.smoke else 20
    ep_8ep = 3 if args.smoke else 12
    print(f"Step 17 (PsyEEG 9,284 Hospital GPU Deployment) device={device}, smoke={args.smoke}, workers={args.workers}, max_win={args.max_win}", flush=True)

    # =========================================================================
    # STAGE 1: ZERO-SHOT SOURCE MODELS (STRICTLY PUBLIC DEV4 N=2,142)
    # =========================================================================
    t_s1 = time.time()
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    if args.smoke:
        kd = s7.subset_for_smoke(c_dev, 25)
        c_dev, age_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], age_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
    N_dev = len(age_dev)

    # 1a. Strictly gain-invariant 98-dim 4s-window EC/EO detector fitted ONLY on DEV4
    ep_w, y_w, _, _ = s16.flatten_windows(X_ec_dev, lec_dev, X_eo_dev, leo_dev, c_dev)
    F_det_dev = s16.extract_window_detector_features(ep_w)
    det_mu = np.mean(F_det_dev, axis=0)
    det_sd = np.maximum(np.std(F_det_dev, axis=0), 1e-6)
    det_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=SEED)
    det_clf.fit(np.nan_to_num((F_det_dev - det_mu) / det_sd), y_w)
    print(f"  [Stage 1a] Fitted DEV4 zero-shot EC/EO detector on {len(y_w)} windows in {time.time()-t_s1:.1f}s.", flush=True)

    # 1b. DEV4 equal-cohort Ridge + B2_Step9_Lite + B2_Full8Ep_ModCoh on GPU
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    X_inv_dev = M_eo_inv_dev.reshape(-1, 720).astype(np.float64)
    m_eq_all = s7.fit_ridge_loco_cv(X_inv_dev, dM_dev.reshape(-1, 720), c_dev, equal_cohort=True)
    dM_eq_dev = s7.predict_ridge(m_eq_all, X_inv_dev).reshape(N_dev, 16, 45)
    X_ap2_dev = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_eq_dev, kappa=1.5)

    # Equal-cohort source reference for B2_RobustGated
    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)
    src_cohs = sorted(set(c_dev.tolist()))
    mus_src = np.stack([np.mean(X_inv_dev[c_dev == c], axis=0) for c in src_cohs], axis=0)
    mu_src_eq = np.mean(mus_src, axis=0)
    sigma_src = float(np.sqrt(np.mean(np.sum((mus_src - mu_src_eq[None, :]) ** 2, axis=1))))
    cv_src_eq = float(np.mean([np.median(W_eo_dev["patch64_cv"][c_dev == c]) for c in src_cohs]))

    m_lite = s7.train_deepfilternet(X_ap2_dev, X_ec_dev, c_dev, device, use_id_gate=True, epochs=ep_lite)
    m_modcoh = s15.train_multiscale_8ep(X_ap2_dev, X_ec_dev, leo_dev, lec_dev, c_dev, device, use_mod_coh=True, epochs=ep_8ep)
    print(f"  [Stage 1b] Trained B2_Step9_Lite & B2_Full8Ep_ModCoh on {device} in {time.time()-t_s1:.1f}s.", flush=True)

    # 1c. Load frozen EEGPT & LaBraM on GPU + fit DEV4 EC Brain-Age Ridge heads
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    m_200_256_t = m_200_256.to(device=device, dtype=torch.float32) if isinstance(m_200_256, torch.Tensor) else torch.from_numpy(np.asarray(m_200_256, dtype=np.float32)).to(device)
    if m_200_256_t.shape[0] != 800 and m_200_256_t.shape[1] == 800:
        m_200_256_t = m_200_256_t.T.contiguous()
    wm = build_torch_welch_masks(device)

    dev_f_ec = {bb: [] for bb in BACKBONES}
    for i in range(N_dev):
        L = int(lec_dev[i])
        wt = torch.from_numpy(X_ec_dev[i, :L].astype(np.float32)).to(device)
        f165, f85 = extract_welch_165_si85_torch(wt, wm)
        zep, zlb = encode_eegpt_labram_gpu(wt[:2], lb_model, lb_chans, ep_model, ep_cids, m_200_256_t)
        dev_f_ec["welch_165d"].append(f165)
        dev_f_ec["welch_si85d"].append(f85)
        dev_f_ec["frozen_eegpt"].append(zep.mean(axis=0))
        dev_f_ec["frozen_labram"].append(zlb.mean(axis=0))
    dev_f_ec = {bb: np.stack(v, axis=0) for bb, v in dev_f_ec.items()}
    dev_age_heads = {bb: s7.fit_ridge_loco_cv(dev_f_ec[bb], age_dev, c_dev, equal_cohort=False) for bb in BACKBONES}
    print(f"  [Stage 1c] Fitted DEV4 EC Brain-Age heads across 4 backbones in {time.time()-t_s1:.1f}s.", flush=True)

    # =========================================================================
    # STAGE 2: STREAMING SCAN OF ${WAVEEDIT_HOSPITAL_A_ROOT}/collate/ (ZERO PII SAVED!)
    # =========================================================================
    t_s2 = time.time()
    records_meta: List[Dict[str, Any]] = []  # kept strictly in RAM, never serialized with paths/IDs!
    with open(PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    def _norm_diag(s: str) -> int:
        s = s.strip()
        if not s:
            return DIAG_TO_CODE["UNLABELED"]
        if s in DIAG_TO_CODE:
            return DIAG_TO_CODE[s]
        return DIAG_TO_CODE["COMORBID_OR_OTHER"]

    rng = np.random.default_rng(SEED)
    if args.smoke:
        # Pick 50 stratified patients (preferring >=15 multi-visit for longitudinal smoke)
        multi_rows = [r for r in rows if int(r.get("edf_count", "0") or 0) >= 2]
        single_rows = [r for r in rows if int(r.get("edf_count", "0") or 0) == 1]
        sel_rows = multi_rows[:20] + single_rows[:30]
    else:
        sel_rows = rows

    for anon_pid, r in enumerate(sel_rows):
        pid_str = r["patient_id"].strip()
        pdir = PSYEEG_COLLATE / pid_str
        if not pdir.is_dir():
            continue
        edfs = sorted(pdir.glob("*.edf"))
        if not edfs:
            continue
        sex_raw = r.get("sex", "").strip()
        male = 1 if sex_raw in ("男", "M", "1", "Male", "male") else (0 if sex_raw in ("女", "F", "0", "Female", "female") else -1)
        diag_c = _norm_diag(r.get("source_cohorts", ""))
        bday_s = r.get("birthday", "").strip()
        dt_b = None
        if bday_s:
            try:
                dt_b = datetime.strptime(bday_s[:10], "%Y-%m-%d")
            except Exception:
                dt_b = None

        # Visit 1 (earliest) + Visit 2 (latest, if multi-visit)
        chosen_edfs = [(0, edfs[0])]
        if len(edfs) >= 2:
            chosen_edfs.append((1, edfs[-1]))
        for v_idx, ep_path in chosen_edfs:
            age_yr = -1.0
            if dt_b is not None:
                m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ep_path.stem)
                if m_dt:
                    try:
                        dt_r = datetime.strptime(m_dt.group(1), "%Y-%m-%d")
                        a_val = (dt_r - dt_b).days / 365.25
                        if 3.0 <= a_val <= 105.0:
                            age_yr = float(a_val)
                    except Exception:
                        pass
            records_meta.append({
                "rec_idx": len(records_meta),
                "anon_pid": anon_pid,
                "visit_idx": v_idx,
                "age": age_yr,
                "male": male,
                "diag": diag_c,
                "edf_path": str(ep_path),
            })

    N_rec = len(records_meta)
    print(f"  [Stage 2] Queued {N_rec} EDF visits across {len(sel_rows)} patients (Visit 1 + Visit 2). Scanning...", flush=True)

    # First pass (chunked parallel I/O -> GPU): estimate unlabeled PsyEEG EO site statistics for B2_RobustGated
    # using a deterministic 200-recording unlabeled pilot (ZERO labels, ZERO target EC, ZERO FM!)
    pilot_stride = max(1, N_rec // 200)
    pilot_indices = list(range(0, N_rec, pilot_stride))[:200]
    pilot_M_eo_inv, pilot_cv64 = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_worker_load_psyeeg_edf, [(i, records_meta[i]["edf_path"]) for i in pilot_indices]):
            if not res["ok"]:
                continue
            p_eo = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
            eo_m = p_eo >= 0.5
            if int(np.sum(eo_m)) < 2:
                continue
            w_eo = res["wins"][eo_m][:8]
            wt = torch.from_numpy(w_eo).to(device)
            M_eo = compute_mean_log_stft45_torch(wt, wm["win200"]).cpu().numpy()
            pilot_M_eo_inv.append((M_eo - np.mean(M_eo)).reshape(-1))
            p64 = w_eo[:, :, :768].reshape(w_eo.shape[0], 16, 12, 64).std(axis=-1)
            pilot_cv64.append(float(np.median(p64.std(axis=-1) / (p64.mean(axis=-1) + 1e-6))))

    if len(pilot_M_eo_inv) >= 5:
        mu_psy_eo = np.mean(np.stack(pilot_M_eo_inv, axis=0), axis=0)
        delta_mu_psy = mu_psy_eo - mu_src_eq
        d_spec_psy = float(np.linalg.norm(delta_mu_psy))
        n_p_eo = float(len(pilot_M_eo_inv))
        alpha_spec_psy = min(0.5, (n_p_eo / (n_p_eo + 30.0)) * max(0.0, 1.0 - sigma_src / max(d_spec_psy, 1e-8)))
        cv_psy_med = float(np.median(pilot_cv64))
        r_cv_psy = cv_src_eq / max(cv_psy_med, 1e-4)
        r_eff_psy = 1.0 if abs(r_cv_psy - 1.0) <= 0.10 else (r_cv_psy - 0.10 if r_cv_psy > 1.10 else r_cv_psy + 0.10)
        kappa_psy = float(np.clip(1.5 * r_eff_psy, 1.2, 2.0))
    else:
        delta_mu_psy = np.zeros_like(mu_src_eq)
        alpha_spec_psy, kappa_psy, d_spec_psy = 0.0, 1.5, 0.0
    print(f"  [Stage 2] Unlabeled PsyEEG B2_RobustGated params (n_pilot={len(pilot_M_eo_inv)}): alpha_spec={alpha_spec_psy:.3f}, kappa={kappa_psy:.3f}", flush=True)

    # Pre-allocate strictly anonymous arrays
    bb_dims = {"welch_165d": 165, "welch_si85d": 85, "frozen_eegpt": 512, "frozen_labram": 200}
    valid_mask = np.zeros(N_rec, dtype=bool)
    n_win_valid_arr = np.zeros(N_rec, dtype=np.int16)
    eo_frac_arr = np.zeros(N_rec, dtype=np.float32)
    conf_ec_frac_arr = np.zeros(N_rec, dtype=np.float32)
    conf_eo_frac_arr = np.zeros(N_rec, dtype=np.float32)
    discard_fb_arr = np.zeros(N_rec, dtype=bool)
    has_mixed_arr = np.zeros(N_rec, dtype=bool)

    feats_strat = {st: {bb: np.zeros((N_rec, bb_dims[bb]), dtype=np.float32) for bb in BACKBONES} for st in STRATEGIES}
    feats_det_ec = {bb: np.zeros((N_rec, bb_dims[bb]), dtype=np.float32) for bb in BACKBONES}
    feats_det_eo = {bb: np.zeros((N_rec, bb_dims[bb]), dtype=np.float32) for bb in BACKBONES}

    chunk_size = 256
    n_done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ch_st in range(0, N_rec, chunk_size):
            ch_ed = min(ch_st + chunk_size, N_rec)
            tasks = [(i, records_meta[i]["edf_path"]) for i in range(ch_st, ch_ed)]
            for res in ex.map(_worker_load_psyeeg_edf, tasks):
                ri = res["rec_idx"]
                if not res["ok"]:
                    continue
                wins_all = res["wins"]  # (W, 16, 800) uV
                W_tot = len(wins_all)
                p_eo_all = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
                valid_mask[ri] = True
                n_win_valid_arr[ri] = W_tot
                eo_frac_arr[ri] = float(np.mean(p_eo_all >= 0.5))
                conf_ec_frac_arr[ri] = float(np.mean(p_eo_all < 0.2))
                conf_eo_frac_arr[ri] = float(np.mean(p_eo_all > 0.8))

                # Uniformly strided representative subsample (max_win=16 -> 64s covering full recording)
                if W_tot > args.max_win:
                    sel = np.linspace(0, W_tot - 1, args.max_win, dtype=int)
                else:
                    sel = np.arange(W_tot, dtype=int)
                w_sub = wins_all[sel]
                p_sub = p_eo_all[sel]
                is_eo = p_sub >= 0.5
                is_ec = ~is_eo
                K = len(w_sub)

                wt_raw = torch.from_numpy(w_sub).to(device)  # (K, 16, 800)
                # Compute recording-level M_inv -> dM_hat via DEV4 m_eq_all + unlabeled PsyEEG B2 gate
                M_sub = compute_mean_log_stft45_torch(wt_raw, wm["win200"]).cpu().numpy()
                x_inv_sub = (M_sub - np.mean(M_sub)).reshape(1, 720).astype(np.float64)
                x_inv_gated = x_inv_sub - alpha_spec_psy * delta_mu_psy[None, :]
                dM_hat_np = s7.predict_ridge(m_eq_all, x_inv_gated).reshape(16, 45).astype(np.float32)
                dM_hat_t = torch.from_numpy(dM_hat_np).to(device)

                # GPU synthesis: A'-2 -> B2_Step9_Lite & B2_Full8Ep_ModCoh
                wt_ap2 = synthesize_Aprime2_torch(wt_raw, dM_hat_t, wm["win64"], wm["win200"], kappa=kappa_psy)
                with torch.no_grad():
                    wt_lite = m_lite(wt_ap2)[0]
                    wt_mod = m_modcoh(wt_ap2)[0]

                # Per-window FM embeddings for Raw, Lite, ModCoh (single batched GPU pass per stream!)
                z_ep_raw, z_lb_raw = encode_eegpt_labram_gpu(wt_raw, lb_model, lb_chans, ep_model, ep_cids, m_200_256_t)
                z_ep_lite, z_lb_lite = encode_eegpt_labram_gpu(wt_lite, lb_model, lb_chans, ep_model, ep_cids, m_200_256_t)
                z_ep_mod, z_lb_mod = encode_eegpt_labram_gpu(wt_mod, lb_model, lb_chans, ep_model, ep_cids, m_200_256_t)

                # Construct 5 strategy window sets & features
                # 1. Naive_All
                f165_n, f85_n = extract_welch_165_si85_torch(wt_raw, wm)
                feats_strat["Naive_All"]["welch_165d"][ri] = f165_n
                feats_strat["Naive_All"]["welch_si85d"][ri] = f85_n
                feats_strat["Naive_All"]["frozen_eegpt"][ri] = z_ep_raw.mean(axis=0)
                feats_strat["Naive_All"]["frozen_labram"][ri] = z_lb_raw.mean(axis=0)

                # 2. Discard_EO
                if int(np.sum(is_ec)) > 0:
                    ec_idx = np.where(is_ec)[0]
                else:
                    discard_fb_arr[ri] = True
                    ec_idx = np.array([int(np.argmin(p_sub))], dtype=int)
                f165_d, f85_d = extract_welch_165_si85_torch(wt_raw[ec_idx], wm)
                feats_strat["Discard_EO"]["welch_165d"][ri] = f165_d
                feats_strat["Discard_EO"]["welch_si85d"][ri] = f85_d
                feats_strat["Discard_EO"]["frozen_eegpt"][ri] = z_ep_raw[ec_idx].mean(axis=0)
                feats_strat["Discard_EO"]["frozen_labram"][ri] = z_lb_raw[ec_idx].mean(axis=0)

                # 3. Blind_Edit_All (B2_Step9_Lite applied to ALL windows)
                f165_b, f85_b = extract_welch_165_si85_torch(wt_lite, wm)
                feats_strat["Blind_Edit_All"]["welch_165d"][ri] = f165_b
                feats_strat["Blind_Edit_All"]["welch_si85d"][ri] = f85_b
                feats_strat["Blind_Edit_All"]["frozen_eegpt"][ri] = z_ep_lite.mean(axis=0)
                feats_strat["Blind_Edit_All"]["frozen_labram"][ri] = z_lb_lite.mean(axis=0)

                # 4. Detect_then_Edit_Lite (EC untouched, EO edited by Lite)
                eo_mask_t = torch.from_numpy(is_eo).to(device)[:, None, None]
                wt_dte_lite = torch.where(eo_mask_t, wt_lite, wt_raw)
                f165_dl, f85_dl = extract_welch_165_si85_torch(wt_dte_lite, wm)
                feats_strat["Detect_then_Edit_Lite"]["welch_165d"][ri] = f165_dl
                feats_strat["Detect_then_Edit_Lite"]["welch_si85d"][ri] = f85_dl
                feats_strat["Detect_then_Edit_Lite"]["frozen_eegpt"][ri] = np.where(is_eo[:, None], z_ep_lite, z_ep_raw).mean(axis=0)
                feats_strat["Detect_then_Edit_Lite"]["frozen_labram"][ri] = np.where(is_eo[:, None], z_lb_lite, z_lb_raw).mean(axis=0)

                # 5. Detect_then_Edit_ModCoh (EC untouched, EO edited by ModCoh)
                wt_dte_mod = torch.where(eo_mask_t, wt_mod, wt_raw)
                f165_dm, f85_dm = extract_welch_165_si85_torch(wt_dte_mod, wm)
                feats_strat["Detect_then_Edit_ModCoh"]["welch_165d"][ri] = f165_dm
                feats_strat["Detect_then_Edit_ModCoh"]["welch_si85d"][ri] = f85_dm
                feats_strat["Detect_then_Edit_ModCoh"]["frozen_eegpt"][ri] = np.where(is_eo[:, None], z_ep_mod, z_ep_raw).mean(axis=0)
                feats_strat["Detect_then_Edit_ModCoh"]["frozen_labram"][ri] = np.where(is_eo[:, None], z_lb_mod, z_lb_raw).mean(axis=0)

                # Mixed-state Detected_EC_Only vs Detected_EO_Only (when >=4 EC and >=4 EO windows in recording)
                ec_all_idx = np.where(p_eo_all < 0.5)[0]
                eo_all_idx = np.where(p_eo_all >= 0.5)[0]
                if len(ec_all_idx) >= 4 and len(eo_all_idx) >= 4:
                    has_mixed_arr[ri] = True
                    # Use up to 8 EC and 8 EO windows
                    ec_pick = ec_all_idx[np.linspace(0, len(ec_all_idx) - 1, min(8, len(ec_all_idx)), dtype=int)]
                    eo_pick = eo_all_idx[np.linspace(0, len(eo_all_idx) - 1, min(8, len(eo_all_idx)), dtype=int)]
                    wt_ec_only = torch.from_numpy(wins_all[ec_pick]).to(device)
                    wt_eo_only = torch.from_numpy(wins_all[eo_pick]).to(device)
                    f165_ec, f85_ec = extract_welch_165_si85_torch(wt_ec_only, wm)
                    f165_eo, f85_eo = extract_welch_165_si85_torch(wt_eo_only, wm)
                    zep_ec, zlb_ec = encode_eegpt_labram_gpu(wt_ec_only, lb_model, lb_chans, ep_model, ep_cids, m_200_256_t)
                    zep_eo, zlb_eo = encode_eegpt_labram_gpu(wt_eo_only, lb_model, lb_chans, ep_model, ep_cids, m_200_256_t)
                    feats_det_ec["welch_165d"][ri], feats_det_ec["welch_si85d"][ri] = f165_ec, f85_ec
                    feats_det_ec["frozen_eegpt"][ri], feats_det_ec["frozen_labram"][ri] = zep_ec.mean(axis=0), zlb_ec.mean(axis=0)
                    feats_det_eo["welch_165d"][ri], feats_det_eo["welch_si85d"][ri] = f165_eo, f85_eo
                    feats_det_eo["frozen_eegpt"][ri], feats_det_eo["frozen_labram"][ri] = zep_eo.mean(axis=0), zlb_eo.mean(axis=0)

                n_done += 1
            if (ch_ed % 1024 == 0) or (ch_ed == N_rec):
                print(f"  [Stage 2] Processed {ch_ed}/{N_rec} visits (valid={int(valid_mask.sum())}, mixed={int(has_mixed_arr.sum())}) in {time.time()-t_s2:.1f}s.", flush=True)

    # Filter to valid visits & save strictly anonymous numeric cache (ZERO PII!)
    vm = valid_mask
    anon_pid = np.array([records_meta[i]["anon_pid"] for i in range(N_rec)], dtype=np.int32)[vm]
    visit_idx = np.array([records_meta[i]["visit_idx"] for i in range(N_rec)], dtype=np.int8)[vm]
    age_arr = np.array([records_meta[i]["age"] for i in range(N_rec)], dtype=np.float32)[vm]
    male_arr = np.array([records_meta[i]["male"] for i in range(N_rec)], dtype=np.int8)[vm]
    diag_arr = np.array([records_meta[i]["diag"] for i in range(N_rec)], dtype=np.int8)[vm]
    n_win_v = n_win_valid_arr[vm]
    eo_frac = eo_frac_arr[vm]
    conf_ec = conf_ec_frac_arr[vm]
    conf_eo = conf_eo_frac_arr[vm]
    discard_fb = discard_fb_arr[vm]
    has_mixed = has_mixed_arr[vm]

    feats_strat = {st: {bb: feats_strat[st][bb][vm] for bb in BACKBONES} for st in STRATEGIES}
    feats_det_ec = {bb: feats_det_ec[bb][vm] for bb in BACKBONES}
    feats_det_eo = {bb: feats_det_eo[bb][vm] for bb in BACKBONES}

    if not args.smoke:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        save_dict = {
            "anon_pid": anon_pid, "visit_idx": visit_idx, "age": age_arr, "male": male_arr, "diag_code": diag_arr,
            "n_win_valid": n_win_v, "eo_frac": eo_frac, "conf_ec_frac": conf_ec, "conf_eo_frac": conf_eo,
            "discard_fallback": discard_fb, "has_mixed": has_mixed,
        }
        for st in STRATEGIES:
            for bb in BACKBONES:
                save_dict[f"{st}__{bb}"] = feats_strat[st][bb]
        for bb in BACKBONES:
            save_dict[f"det_ec__{bb}"] = feats_det_ec[bb]
            save_dict[f"det_eo__{bb}"] = feats_det_eo[bb]
        np.savez_compressed(OUT_CACHE, **save_dict)
        print(f"  [Stage 2] Saved anonymous cache {OUT_CACHE} ({OUT_CACHE.stat().st_size} bytes, ZERO PII).", flush=True)

    # =========================================================================
    # STAGE 3: FOUR LARGE-SCALE HOSPITAL EVALUATIONS (+ 2,000 BOOTSTRAP CIs)
    # =========================================================================
    t_s3 = time.time()
    v0 = visit_idx == 0  # First-visit patients (~9,284)
    eo_v0 = eo_frac[v0]

    eo_panorama = {
        "n_visits_parsed": int(len(anon_pid)),
        "n_first_visit_patients": int(np.sum(v0)),
        "total_valid_4s_windows": int(np.sum(n_win_v)),
        "mean_windows_per_visit": round(float(np.mean(n_win_v)), 1),
        "first_visit_eo_frac_mean": round(float(np.mean(eo_v0)), 4),
        "first_visit_eo_frac_median": round(float(np.median(eo_v0)), 4),
        "first_visit_eo_frac_iqr": [round(float(np.percentile(eo_v0, 25)), 4), round(float(np.percentile(eo_v0, 75)), 4)],
        "first_visit_eo_frac_p90": round(float(np.percentile(eo_v0, 90)), 4),
        "pct_patients_ge10_eo": round(float(100.0 * np.mean(eo_v0 >= 0.10)), 2),
        "pct_patients_ge20_eo": round(float(100.0 * np.mean(eo_v0 >= 0.20)), 2),
        "pct_patients_ge30_eo": round(float(100.0 * np.mean(eo_v0 >= 0.30)), 2),
        "pct_patients_mixed_10_90": round(float(100.0 * np.mean((eo_v0 >= 0.10) & (eo_v0 <= 0.90))), 2),
        "discard_eo_fallback_patients": int(np.sum(discard_fb[v0])),
        "discard_eo_mean_dropped_pct": round(float(100.0 * np.mean(eo_v0)), 2),
        "n_mixed_state_patients_ge4ec_ge4eo": int(np.sum(has_mixed & v0)),
        "by_diagnosis_en": {
            DIAG_EN[dc]: {
                "n": int(np.sum(v0 & (diag_arr == dc))),
                "mean_eo_frac": round(float(np.mean(eo_frac[v0 & (diag_arr == dc)])), 4) if int(np.sum(v0 & (diag_arr == dc))) > 0 else 0.0,
                "pct_ge30_eo": round(float(100.0 * np.mean(eo_frac[v0 & (diag_arr == dc)] >= 0.30)), 2) if int(np.sum(v0 & (diag_arr == dc))) > 0 else 0.0,
            }
            for dc in sorted(DIAG_EN.keys())
        },
    }

    # --- Eval 1: Cross-Center Zero-Shot Brain-Age (DEV4 EC -> PsyEEG First Visits) ---
    m_age_v0 = v0 & (age_arr > 0)
    y_age_v0 = age_arr[m_age_v0].astype(np.float64)
    high_eo_sub = eo_frac[m_age_v0] >= 0.30
    eval1_zs_age: Dict[str, Any] = {"n_all": int(len(y_age_v0)), "n_high_eo_ge30": int(np.sum(high_eo_sub)), "backbones": {}}
    for bb in BACKBONES:
        preds = {st: s7.predict_ridge(dev_age_heads[bb], feats_strat[st][bb][m_age_v0]) for st in STRATEGIES}
        all_res = {st: {"mae": round(float(np.mean(np.abs(y_age_v0 - preds[st]))), 4), "r": round(float(np.corrcoef(y_age_v0, preds[st])[0, 1]), 4)} for st in STRATEGIES}
        all_boot = {
            "DtE_Lite_vs_Naive": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_Lite"], preds["Naive_All"], n_boot),
            "DtE_ModCoh_vs_Naive": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_ModCoh"], preds["Naive_All"], n_boot),
            "DtE_Lite_vs_Discard": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_Lite"], preds["Discard_EO"], n_boot),
            "DtE_Lite_vs_Blind": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_Lite"], preds["Blind_Edit_All"], n_boot),
            "DtE_ModCoh_vs_Lite": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_ModCoh"], preds["Detect_then_Edit_Lite"], n_boot),
        }
        hi_res, hi_boot = {}, {}
        if int(np.sum(high_eo_sub)) >= 10:
            yh = y_age_v0[high_eo_sub]
            hi_res = {st: {"mae": round(float(np.mean(np.abs(yh - preds[st][high_eo_sub]))), 4), "r": round(float(np.corrcoef(yh, preds[st][high_eo_sub])[0, 1]), 4)} for st in STRATEGIES}
            hi_boot = {
                "DtE_Lite_vs_Naive": paired_boot_mae_fast(yh, preds["Detect_then_Edit_Lite"][high_eo_sub], preds["Naive_All"][high_eo_sub], n_boot),
                "DtE_ModCoh_vs_Naive": paired_boot_mae_fast(yh, preds["Detect_then_Edit_ModCoh"][high_eo_sub], preds["Naive_All"][high_eo_sub], n_boot),
                "DtE_Lite_vs_Discard": paired_boot_mae_fast(yh, preds["Detect_then_Edit_Lite"][high_eo_sub], preds["Discard_EO"][high_eo_sub], n_boot),
            }
        eval1_zs_age["backbones"][bb] = {"all": all_res, "all_boot": all_boot, "high_eo_ge30": hi_res, "high_eo_boot": hi_boot}

    # --- Eval 2: In-Hospital 5-Fold Person-Stratified CV (Age, Sex, 5 Psych Tasks) ---
    eval2_inhosp: Dict[str, Any] = {}

    # 2a. In-hospital Brain-Age 5-fold CV
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    age_bins = np.clip(np.floor(y_age_v0 / 15.0).astype(int), 0, 5)
    splits_age = list(skf5.split(np.zeros(len(y_age_v0)), age_bins))
    eval2_inhosp["brain_age"] = {"n": int(len(y_age_v0)), "backbones": {}}
    for bb in BACKBONES:
        preds = {st: np.zeros(len(y_age_v0), dtype=np.float64) for st in STRATEGIES}
        for itr, ite in splits_age:
            for st in STRATEGIES:
                X = feats_strat[st][bb][m_age_v0]
                m, mu, sd = fit_ridge_fast(X[itr], y_age_v0[itr])
                preds[st][ite] = m.predict(np.nan_to_num((X[ite] - mu) / sd))
        res = {st: {"mae": round(float(np.mean(np.abs(y_age_v0 - preds[st]))), 4), "r": round(float(np.corrcoef(y_age_v0, preds[st])[0, 1]), 4)} for st in STRATEGIES}
        boot = {
            "DtE_Lite_vs_Naive": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_Lite"], preds["Naive_All"], n_boot),
            "DtE_ModCoh_vs_Naive": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_ModCoh"], preds["Naive_All"], n_boot),
            "DtE_Lite_vs_Discard": paired_boot_mae_fast(y_age_v0, preds["Detect_then_Edit_Lite"], preds["Discard_EO"], n_boot),
        }
        eval2_inhosp["brain_age"]["backbones"][bb] = {"arms": res, "boot": boot}

    # 2b. In-hospital Sex 5-fold CV
    m_sex_v0 = v0 & (male_arr >= 0)
    y_sex_v0 = male_arr[m_sex_v0].astype(int)
    splits_sex = list(skf5.split(np.zeros(len(y_sex_v0)), y_sex_v0))
    eval2_inhosp["sex"] = {"n": int(len(y_sex_v0)), "backbones": {}}
    for bb in BACKBONES:
        probs = {st: np.zeros(len(y_sex_v0), dtype=np.float64) for st in STRATEGIES}
        for itr, ite in splits_sex:
            for st in STRATEGIES:
                X = feats_strat[st][bb][m_sex_v0]
                clf, mu, sd = fit_logistic_fast(X[itr], y_sex_v0[itr])
                probs[st][ite] = clf.predict_proba(np.nan_to_num((X[ite] - mu) / sd))[:, 1]
        res = {st: {"auroc": round(float(roc_auc_score(y_sex_v0, probs[st])), 4), "brier": round(float(brier_score_loss(y_sex_v0, probs[st])), 4)} for st in STRATEGIES}
        boot = {
            "DtE_Lite_vs_Naive": paired_boot_auc_fast(y_sex_v0, probs["Detect_then_Edit_Lite"], probs["Naive_All"], n_boot),
            "DtE_ModCoh_vs_Naive": paired_boot_auc_fast(y_sex_v0, probs["Detect_then_Edit_ModCoh"], probs["Naive_All"], n_boot),
            "DtE_Lite_vs_Discard": paired_boot_auc_fast(y_sex_v0, probs["Detect_then_Edit_Lite"], probs["Discard_EO"], n_boot),
        }
        eval2_inhosp["sex"]["backbones"][bb] = {"arms": res, "boot": boot}

    # 2c. 4 Pairwise Major Psychiatric Diagnosis Tasks + 5-Class Macro AUROC
    psych_pairs = [
        ("Schizophrenia_vs_Anxiety", 1, 0),
        ("Schizophrenia_vs_Depression", 1, 2),
        ("Bipolar_vs_Depression", 3, 2),
        ("Anxiety_vs_Depression", 0, 2),
    ]
    for tname, pos_c, neg_c in psych_pairs:
        tm = v0 & ((diag_arr == pos_c) | (diag_arr == neg_c))
        yt = (diag_arr[tm] == pos_c).astype(int)
        if min(int(np.sum(yt == 0)), int(np.sum(yt == 1))) < 5:
            continue
        sp = list(skf5.split(np.zeros(len(yt)), yt))
        eval2_inhosp[tname] = {"n": int(len(yt)), "n_pos": int(np.sum(yt == 1)), "n_neg": int(np.sum(yt == 0)), "backbones": {}}
        for bb in BACKBONES:
            probs = {st: np.zeros(len(yt), dtype=np.float64) for st in STRATEGIES}
            for itr, ite in sp:
                for st in STRATEGIES:
                    X = feats_strat[st][bb][tm]
                    clf, mu, sd = fit_logistic_fast(X[itr], yt[itr])
                    probs[st][ite] = clf.predict_proba(np.nan_to_num((X[ite] - mu) / sd))[:, 1]
            res = {st: {"auroc": round(float(roc_auc_score(yt, probs[st])), 4), "brier": round(float(brier_score_loss(yt, probs[st])), 4)} for st in STRATEGIES}
            boot = {
                "DtE_Lite_vs_Naive": paired_boot_auc_fast(yt, probs["Detect_then_Edit_Lite"], probs["Naive_All"], n_boot),
                "DtE_ModCoh_vs_Naive": paired_boot_auc_fast(yt, probs["Detect_then_Edit_ModCoh"], probs["Naive_All"], n_boot),
                "DtE_Lite_vs_Discard": paired_boot_auc_fast(yt, probs["Detect_then_Edit_Lite"], probs["Discard_EO"], n_boot),
            }
            eval2_inhosp[tname]["backbones"][bb] = {"arms": res, "boot": boot}

    # 5-Class Macro AUROC ({Anxiety=0, Schizophrenia=1, Depression=2, Bipolar=3, OCD=4})
    m5c = v0 & (diag_arr >= 0) & (diag_arr <= 4)
    y5c = diag_arr[m5c].astype(int)
    if len(np.unique(y5c)) == 5 and min(int(np.sum(y5c == c)) for c in range(5)) >= 5:
        sp5 = list(skf5.split(np.zeros(len(y5c)), y5c))
        eval2_inhosp["Psych_5Class_Macro"] = {"n": int(len(y5c)), "backbones": {}}
        for bb in BACKBONES:
            probs5 = {st: np.zeros((len(y5c), 5), dtype=np.float64) for st in STRATEGIES}
            for itr, ite in sp5:
                for st in STRATEGIES:
                    X = feats_strat[st][bb][m5c]
                    mu = np.mean(X[itr], axis=0)
                    sd = np.maximum(np.std(X[itr], axis=0), 1e-6)
                    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300, solver="lbfgs", random_state=SEED)
                    clf.fit(np.nan_to_num((X[itr] - mu) / sd), y5c[itr])
                    probs5[st][ite] = clf.predict_proba(np.nan_to_num((X[ite] - mu) / sd))
            res5 = {st: {"macro_auroc": round(float(roc_auc_score(y5c, probs5[st], multi_class="ovr", average="macro")), 4)} for st in STRATEGIES}
            eval2_inhosp["Psych_5Class_Macro"]["backbones"][bb] = {"arms": res5}

    # --- Eval 3: Large-N Eye-State Information Increment Audit (Mixed-State Patients) ---
    m_mix = v0 & has_mixed
    eval3_info: Dict[str, Any] = {"n_mixed_patients": int(np.sum(m_mix)), "tasks": {}}
    if int(np.sum(m_mix)) >= 25:
        # 3a. Brain-Age
        ma = m_mix & (age_arr > 0)
        ya = age_arr[ma].astype(np.float64)
        ab = np.clip(np.floor(ya / 15.0).astype(int), 0, 5)
        spa = list(skf5.split(np.zeros(len(ya)), ab))
        eval3_info["tasks"]["brain_age"] = {"n": int(len(ya)), "backbones": {}}
        for bb in BACKBONES:
            Xec, Xeo = feats_det_ec[bb][ma], feats_det_eo[bb][ma]
            Xboth = np.hstack([Xec, Xeo])
            pa_map = {k: np.zeros(len(ya)) for k in ("EC_only", "EO_only", "EC_plus_EO")}
            for itr, ite in spa:
                for k, Xm in (("EC_only", Xec), ("EO_only", Xeo), ("EC_plus_EO", Xboth)):
                    m, mu, sd = fit_ridge_fast(Xm[itr], ya[itr])
                    pa_map[k][ite] = m.predict(np.nan_to_num((Xm[ite] - mu) / sd))
            eval3_info["tasks"]["brain_age"]["backbones"][bb] = {
                "EC_only_mae": round(float(np.mean(np.abs(ya - pa_map["EC_only"]))), 4),
                "EO_only_mae": round(float(np.mean(np.abs(ya - pa_map["EO_only"]))), 4),
                "EC_plus_EO_mae": round(float(np.mean(np.abs(ya - pa_map["EC_plus_EO"]))), 4),
                "delta_EC_given_EO": paired_boot_mae_fast(ya, pa_map["EC_plus_EO"], pa_map["EO_only"], n_boot),
                "delta_EO_given_EC": paired_boot_mae_fast(ya, pa_map["EC_plus_EO"], pa_map["EC_only"], n_boot),
            }
        # 3b. Sex & Schizophrenia vs Anxiety
        for tn, mask_cond, y_fn in (
            ("sex", m_mix & (male_arr >= 0), lambda m: male_arr[m].astype(int)),
            ("Schizophrenia_vs_Anxiety", m_mix & ((diag_arr == 1) | (diag_arr == 0)), lambda m: (diag_arr[m] == 1).astype(int)),
            ("Schizophrenia_vs_Depression", m_mix & ((diag_arr == 1) | (diag_arr == 2)), lambda m: (diag_arr[m] == 1).astype(int)),
        ):
            yt = y_fn(mask_cond)
            if min(int(np.sum(yt == 0)), int(np.sum(yt == 1))) < 5:
                continue
            spt = list(skf5.split(np.zeros(len(yt)), yt))
            eval3_info["tasks"][tn] = {"n": int(len(yt)), "backbones": {}}
            for bb in BACKBONES:
                Xec, Xeo = feats_det_ec[bb][mask_cond], feats_det_eo[bb][mask_cond]
                Xboth = np.hstack([Xec, Xeo])
                pt_map = {k: np.zeros(len(yt)) for k in ("EC_only", "EO_only", "EC_plus_EO")}
                for itr, ite in spt:
                    for k, Xm in (("EC_only", Xec), ("EO_only", Xeo), ("EC_plus_EO", Xboth)):
                        clf, mu, sd = fit_logistic_fast(Xm[itr], yt[itr])
                        pt_map[k][ite] = clf.predict_proba(np.nan_to_num((Xm[ite] - mu) / sd))[:, 1]
                eval3_info["tasks"][tn]["backbones"][bb] = {
                    "EC_only_auc": round(float(roc_auc_score(yt, pt_map["EC_only"])), 4),
                    "EO_only_auc": round(float(roc_auc_score(yt, pt_map["EO_only"])), 4),
                    "EC_plus_EO_auc": round(float(roc_auc_score(yt, pt_map["EC_plus_EO"])), 4),
                    "delta_EC_given_EO": paired_boot_auc_fast(yt, pt_map["EC_plus_EO"], pt_map["EO_only"], n_boot),
                    "delta_EO_given_EC": paired_boot_auc_fast(yt, pt_map["EC_plus_EO"], pt_map["EC_only"], n_boot),
                }

    # --- Eval 4: Longitudinal Test-Retest Reliability (Visit 1 vs Visit 2) ---
    pid_to_v = collections.defaultdict(dict)
    for idx_i in range(len(anon_pid)):
        pid_to_v[int(anon_pid[idx_i])][int(visit_idx[idx_i])] = idx_i
    pair_v1, pair_v2 = [], []
    for p_id, vd in sorted(pid_to_v.items()):
        if 0 in vd and 1 in vd:
            pair_v1.append(vd[0])
            pair_v2.append(vd[1])
    pair_v1 = np.array(pair_v1, dtype=int)
    pair_v2 = np.array(pair_v2, dtype=int)
    eval4_long: Dict[str, Any] = {"n_paired_patients": int(len(pair_v1)), "backbones": {}}
    if len(pair_v1) >= 10:
        for bb in BACKBONES:
            # Zero-shot DEV4 EC Brain-Age head stability across Visit 1 vs Visit 2
            p1_map = {st: s7.predict_ridge(dev_age_heads[bb], feats_strat[st][bb][pair_v1]) for st in STRATEGIES}
            p2_map = {st: s7.predict_ridge(dev_age_heads[bb], feats_strat[st][bb][pair_v2]) for st in STRATEGIES}
            arm_l = {}
            for st in STRATEGIES:
                diff_v = np.abs(p2_map[st] - p1_map[st])
                id_ret = cross_visit_id_retrieval(feats_strat[st][bb][pair_v1], feats_strat[st][bb][pair_v2])
                arm_l[st] = {
                    "age_icc_a1": round(icc_a1(p1_map[st], p2_map[st]), 4),
                    "age_visit_abs_diff_mae": round(float(np.mean(diff_v)), 4),
                    "id_top1": id_ret["top1"],
                    "id_top5": id_ret["top5"],
                    "id_mean_cos": id_ret["mean_cos"],
                }
            # Paired bootstrap on |Pred_V2 - Pred_V1| (zero-target consistency!)
            zeros = np.zeros(len(pair_v1), dtype=np.float64)
            boot_l = {
                "DtE_Lite_vs_Naive_visit_mae": paired_boot_mae_fast(zeros, p2_map["Detect_then_Edit_Lite"] - p1_map["Detect_then_Edit_Lite"], p2_map["Naive_All"] - p1_map["Naive_All"], n_boot),
                "DtE_ModCoh_vs_Naive_visit_mae": paired_boot_mae_fast(zeros, p2_map["Detect_then_Edit_ModCoh"] - p1_map["Detect_then_Edit_ModCoh"], p2_map["Naive_All"] - p1_map["Naive_All"], n_boot),
                "DtE_Lite_vs_Discard_visit_mae": paired_boot_mae_fast(zeros, p2_map["Detect_then_Edit_Lite"] - p1_map["Detect_then_Edit_Lite"], p2_map["Discard_EO"] - p1_map["Discard_EO"], n_boot),
            }
            eval4_long["backbones"][bb] = {"arms": arm_l, "boot_visit_mae": boot_l}

    out = {
        "protocol": "step17_psyeeg_9284_hospital_deployment_20261202",
        "smoke": bool(args.smoke),
        "device": str(device),
        "n_boot": int(n_boot),
        "elapsed_sec": round(time.time() - t0, 2),
        "b2_psyeeg_unlabeled_gate": {"n_pilot_eo": len(pilot_M_eo_inv), "alpha_spec": round(alpha_spec_psy, 4), "kappa": round(kappa_psy, 4), "d_spec": round(d_spec_psy, 4)},
        "eo_prevalence_panorama": eo_panorama,
        "eval1_zeroshot_brain_age": eval1_zs_age,
        "eval2_inhospital_5fold_cv": eval2_inhosp,
        "eval3_large_n_info_increment": eval3_info,
        "eval4_longitudinal_retest": eval4_long,
    }
    if not args.smoke:
        RES_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size} bytes) in {out['elapsed_sec']}s.", flush=True)
    else:
        print(f"SMOKE TEST PASSED in {out['elapsed_sec']}s (JSON/cache not overwritten).", flush=True)

    # Concise console summary
    print("\n================ STEP 17 SUMMARY ================", flush=True)
    print(f"Parsed visits={eo_panorama['n_visits_parsed']}, first_visit={eo_panorama['n_first_visit_patients']}, windows={eo_panorama['total_valid_4s_windows']}, mean_EO={eo_panorama['first_visit_eo_frac_mean']*100:.1f}%, >=30%EO={eo_panorama['pct_patients_ge30_eo']}%, mixed={eo_panorama['n_mixed_state_patients_ge4ec_ge4eo']}", flush=True)
    print("--- Eval 1: Zero-Shot Brain-Age (ALL / High-EO >=30%) ---", flush=True)
    for bb in BACKBONES:
        e1 = eval1_zs_age["backbones"][bb]
        a = e1["all"]
        h = e1["high_eo_ge30"]
        b_a = e1["all_boot"]
        b_h = e1["high_eo_boot"]
        print(f"  [{bb:13s}] ALL: Naive={a['Naive_All']['mae']:.2f} Disc={a['Discard_EO']['mae']:.2f} Blind={a['Blind_Edit_All']['mae']:.2f} DtE_L={a['Detect_then_Edit_Lite']['mae']:.2f} DtE_M={a['Detect_then_Edit_ModCoh']['mae']:.2f} | L_vs_N={b_a['DtE_Lite_vs_Naive']['delta_mae']:+.3f}{b_a['DtE_Lite_vs_Naive']['ci95']} M_vs_N={b_a['DtE_ModCoh_vs_Naive']['delta_mae']:+.3f}{b_a['DtE_ModCoh_vs_Naive']['ci95']}", flush=True)
        if h:
            print(f"  [{bb:13s}] HI30: Naive={h['Naive_All']['mae']:.2f} Disc={h['Discard_EO']['mae']:.2f} DtE_L={h['Detect_then_Edit_Lite']['mae']:.2f} DtE_M={h['Detect_then_Edit_ModCoh']['mae']:.2f} | L_vs_N={b_h['DtE_Lite_vs_Naive']['delta_mae']:+.3f}{b_h['DtE_Lite_vs_Naive']['ci95']} M_vs_N={b_h['DtE_ModCoh_vs_Naive']['delta_mae']:+.3f}{b_h['DtE_ModCoh_vs_Naive']['ci95']}", flush=True)
    print(f"--- Eval 4: Longitudinal Retest (N={eval4_long['n_paired_patients']}) ---", flush=True)
    for bb in BACKBONES:
        if bb in eval4_long["backbones"]:
            al = eval4_long["backbones"][bb]["arms"]
            bl = eval4_long["backbones"][bb]["boot_visit_mae"]
            print(f"  [{bb:13s}] ICC: Naive={al['Naive_All']['age_icc_a1']:.3f} Disc={al['Discard_EO']['age_icc_a1']:.3f} DtE_L={al['Detect_then_Edit_Lite']['age_icc_a1']:.3f} DtE_M={al['Detect_then_Edit_ModCoh']['age_icc_a1']:.3f} | vMAE L_vs_N={bl['DtE_Lite_vs_Naive_visit_mae']['delta_mae']:+.3f}{bl['DtE_Lite_vs_Naive_visit_mae']['ci95']} | ID_T1: N={al['Naive_All']['id_top1']*100:.1f}% L={al['Detect_then_Edit_Lite']['id_top1']*100:.1f}% M={al['Detect_then_Edit_ModCoh']['id_top1']*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
