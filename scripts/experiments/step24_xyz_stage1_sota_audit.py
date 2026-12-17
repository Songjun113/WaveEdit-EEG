#!/usr/bin/env python3
"""
Step 24 (Stage 1 Core SOTA Audit): X=10 Downstream Models x Y=12 (+ Oracle) Methods x 4 Core Tasks
                                   + SPD Covariance Manifold Audit + Individual-Level IAF/Peak r.

Implements the pre-registered Stage 1 benchmark defined in:
  `spec/plans/eeg_waveform_editing/xyz_master_benchmark_plan_20261204.md`

Dimensions:
  - X = 10 Downstream Models across all 3 generations of EEG modeling:
      Traditional ML (3): `welch_165d`, `welch_si85d`, `riemannian_spd`
      Classic 200 Hz CNNs (2): `EEGNet`, `ShallowConvNet` (trained on source-protocol waveforms, `.eval()` on targets)
      Frozen EEG FMs (5): `frozen_eegpt`, `frozen_labram`, `frozen_biot`, `frozen_cbramod`, `frozen_neurorvq`
  - Y = 12 (+ Oracle) Progressive Baselines (L0 -> L1 -> L2 -> L3):
      L0 Raw (1): `Raw_Mismatched`
      L1 Artifact Removal (3): `FastICA_EOG`, `ASR`, `Despike_Only`
      L2 Feature / Retrain (3): `ComBat_Patched`, `Feat_MeanShift`, `Mixed_Retrain` (upper bound when retraining allowed)
      L3 Waveform Synthesis / Editing (5): `Base_A_Stationary`, `1D_CycleGAN`, `VQ_VAE`, `BandGated_CFM`,
                                           `WaveEdit_ZS` / `WaveEdit_B2`
      Upper Bound: `Oracle_Target`
  - 4 Core Stage 1 Tasks:
      1. `Z6_EXT5_AGE`: Zero-exposure EXT5 Brain Age (`N=260`, `EO -> EC`, MAE + r + BH-FDR)
      2. `Z7_EXT5_ID`: Zero-exposure EXT5 Biometric Identity Retrieval (`N=260`, `EO -> EC`, Top-1 across all 10 models)
      3. `Z2_SLEEP`: Zero-exposure `ds004902` Sleep Deprivation (`70` visits / `35` paired persons, `EO -> EC`, AUROC + Brier)
      4. `Z4_ADHD_BIDIR`: `TDBRAIN ADHD vs HC` (`n=389`, 3-source LOCO editor, BOTH `EO -> EC` & `EC -> EO`, AUROC + Brier)
  - Physical & Manifold Audits (`EXT5 N=260`):
      - SPD Covariance Manifold Distance (Log-Euclidean distance to Oracle EC & nearest-neighbor distance ratio to DEV4 EC)
      - Individual-level cross-subject Pearson r (IAF, occipital periodic alpha peak height, occipital-frontal alpha gradient)

Hard Boundaries:
  - NEVER touches or hardcodes `CUDA_VISIBLE_DEVICES` (always launched via `gpu-queue`).
  - ZERO writes to `/data0`; ZERO sealed pools; ZERO PII; strict subject/cohort isolation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Prevent OpenBLAS/MKL 64-thread futex thrashing on tiny 16x16 matrices (ASR/FastICA/SPD)!
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

warnings.filterwarnings("ignore")

import numpy as np
from scipy import linalg, signal, stats
from sklearn.decomposition import FastICA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if "${WAVEEDIT_LEGACY_ROOT}/src" not in sys.path:
    sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step12_bidirectional_ec_to_eo as s12  # noqa: E402
import step13_expanded_clinical_state_tasks as s13  # noqa: E402
import step14_literature_baselines_and_authenticity as s14  # noqa: E402
import step15_full8ep_modulation_upgrade as s15  # noqa: E402
import step20a_patch_step15_and_step18 as s20a  # noqa: E402
import step20b_patch_step14_and_step19 as s20b  # noqa: E402
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21  # noqa: E402
import step23_visual_cortex_neurophysiology_audit as s23  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_JSON = RES_DIR / "step24_xyz_stage1_sota_audit.json"

SEED = 20261204
FS = 200.0
FM_NAMES = ("frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq")
TRAD_ML = ("welch_165d", "welch_si85d", "riemannian_spd")
CNNS = ("EEGNet", "ShallowConvNet")
ALL_10_MODELS = (*TRAD_ML, *CNNS, *FM_NAMES)
WAVEFORM_COMPETITORS = (
    "Raw_Mismatched",
    "FastICA_EOG",
    "ASR",
    "Despike_Only",
    "Base_A_Stationary",
    "1D_CycleGAN",
    "VQ_VAE",
    "Standalone_CFM",
)


# ===========================================================================
# 1. Statistical Helpers (Paired/Cluster Bootstrap + Monte Carlo p-Floor + BH-FDR)
# ===========================================================================

def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / float(i + 1)
        running_min = min(running_min, val)
        q[order[i]] = min(1.0, max(0.0, running_min))
    return [round(float(x), 6) for x in q]


def _mc_two_sided_p(diffs: np.ndarray) -> float:
    b = len(diffs)
    if b == 0:
        return 1.0
    c_lo = int(np.sum(diffs <= 0.0))
    c_hi = int(np.sum(diffs >= 0.0))
    return min(1.0, float(2 * min(c_lo, c_hi) + 1) / float(b + 1))


def paired_boot_diff(err_a: np.ndarray, err_b: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    """Paired bootstrap of mean(err_a - err_b). Negative => a has LOWER error than b."""
    d = np.asarray(err_a, dtype=np.float64) - np.asarray(err_b, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = np.mean(d[idx], axis=1)
    pval = _mc_two_sided_p(bd)
    return {
        "delta": round(float(np.mean(d)), 4),
        "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
        "p_boot": round(pval, 6),
    }


def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC (identical to sklearn roc_auc_score to <1e-12, 20x faster in bootstrap)."""
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(p)
    return float((np.sum(ranks[y == 1]) - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def paired_boot_clf_auc_brier(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
    groups: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Paired (or person-cluster when groups is provided) bootstrap of AUROC and Brier differences."""
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    sq_diff = (p_a - y) ** 2 - (p_b - y) ** 2
    rng = np.random.default_rng(seed)
    d_auc, d_brier = [], []
    if groups is not None:
        uniq_g = np.unique(groups)
        g_to_idx = [np.where(groups == g)[0] for g in uniq_g]
        ng = len(uniq_g)
        for _ in range(n_boot):
            pick = rng.integers(0, ng, size=ng)
            idx = np.concatenate([g_to_idx[k] for k in pick])
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            d_auc.append(_fast_auc(yb, p_a[idx]) - _fast_auc(yb, p_b[idx]))
            d_brier.append(float(np.mean(sq_diff[idx])))
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            d_auc.append(_fast_auc(yb, p_a[idx]) - _fast_auc(yb, p_b[idx]))
            d_brier.append(float(np.mean(sq_diff[idx])))
    d_auc = np.asarray(d_auc, dtype=np.float64)
    d_brier = np.asarray(d_brier, dtype=np.float64)
    auc_diff = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b))
    brier_diff = float(brier_score_loss(y, p_a) - brier_score_loss(y, p_b))
    return {
        "delta_auc": round(auc_diff, 4),
        "auc_ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)] if len(d_auc) else [0.0, 0.0],
        "p_auc": round(_mc_two_sided_p(d_auc), 6),
        "delta_brier": round(brier_diff, 4),
        "brier_ci95": [round(float(np.percentile(d_brier, 2.5)), 4), round(float(np.percentile(d_brier, 97.5)), 4)] if len(d_brier) else [0.0, 0.0],
        "p_brier": round(_mc_two_sided_p(d_brier), 6),
    }


def apply_car(X: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(len(lengths)):
        L = int(lengths[i])
        if L > 0:
            x = X[i, :L].astype(np.float32)
            out[i, :L] = x - np.mean(x, axis=1, keepdims=True)
    return out


# ===========================================================================
# 2. L1 Classical Artifact Removal Baselines (`FastICA_EOG` & `ASR`)
# ===========================================================================

def apply_fastica_eog(X_ep: np.ndarray, lengths: np.ndarray, fp_idx: Tuple[int, int] = (0, 1)) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Classical clinical 16-ch FastICA automatic ocular artifact removal:
      - Concatenates subject's valid 4-s CAR epochs (rank <= 15), runs FastICA(n_components=15),
      - Automatically zeroes out up to 2 components strongly correlated with frontal Fp1/Fp2 (|r| >= 0.45)
        that exhibit ocular burst morphology (excess kurtosis >= 1.5 OR 1-4 Hz power ratio >= 0.30),
      - Reconstructs clean 16-ch waveform and enforces CAR. Zero target-EC leakage.
    """
    N = X_ep.shape[0]
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    n_removed_total = 0
    n_subj_mod = 0
    n_exc = 0
    for i in range(N):
        L = int(lengths[i])
        if L <= 0:
            continue
        x = X_ep[i, :L].astype(np.float64)
        x = x - np.mean(x, axis=1, keepdims=True)
        X_cat = np.transpose(x, (1, 0, 2)).reshape(16, -1)
        T_tot = X_cat.shape[1]
        if T_tot < 200 or np.std(X_cat) < 1e-8:
            X_out[i, :L] = x.astype(np.float32)
            continue
        fp0 = X_cat[fp_idx[0]]
        fp1 = X_cat[fp_idx[1]]
        fp_avg = 0.5 * (fp0 + fp1)
        try:
            ica = FastICA(n_components=15, whiten="unit-variance", max_iter=250, tol=1e-3, random_state=SEED + i)
            S = ica.fit_transform(X_cat.T)
            scores = []
            for k in range(S.shape[1]):
                sk = S[:, k]
                sd = np.std(sk)
                if sd < 1e-10:
                    continue
                r0 = abs(float(np.corrcoef(sk, fp0)[0, 1])) if np.std(fp0) > 1e-10 else 0.0
                r1 = abs(float(np.corrcoef(sk, fp1)[0, 1])) if np.std(fp1) > 1e-10 else 0.0
                ra = abs(float(np.corrcoef(sk, fp_avg)[0, 1])) if np.std(fp_avg) > 1e-10 else 0.0
                rmax = max(r0, r1, ra)
                kurt = float(stats.kurtosis(sk, fisher=True))
                freqs, psd = signal.welch(sk, fs=FS, nperseg=min(256, T_tot))
                low_ratio = float(np.sum(psd[(freqs >= 0.5) & (freqs <= 4.5)]) / (np.sum(psd[(freqs >= 0.5) & (freqs <= 40.0)]) + 1e-12))
                if rmax >= 0.45 and (kurt >= 1.5 or low_ratio >= 0.30):
                    scores.append((rmax, k))
            scores.sort(reverse=True)
            rem_idx = [k for _, k in scores[:2]]
            if rem_idx:
                S[:, rem_idx] = 0.0
                n_removed_total += len(rem_idx)
                n_subj_mod += 1
            X_rec = ica.inverse_transform(S).T
            X_rec = X_rec.reshape(16, L, 800).transpose(1, 0, 2)
            X_rec = X_rec - np.mean(X_rec, axis=1, keepdims=True)
            X_out[i, :L] = X_rec.astype(np.float32)
        except Exception:
            n_exc += 1
            X_out[i, :L] = x.astype(np.float32)
    diag = {
        "mean_ics_removed_per_subj": round(float(n_removed_total) / max(1, N), 4),
        "frac_subjects_modified": round(float(n_subj_mod) / max(1, N), 4),
        "n_exceptions": int(n_exc),
    }
    return X_out, diag


def apply_asr_canonical(
    X_ep: np.ndarray, lengths: np.ndarray, k_sd: float = 5.0, maxdims: float = 0.66
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Canonical single-subject Artifact Subspace Reconstruction (Mullen et al. 2015 / Kothe & Jung 2016):
      - Calibrates clean reference covariance M_ref and per-component RMS median+k_sd*MAD on each
        subject's OWN cleanest 35% of 0.5-s sub-windows (immune to cross-cohort gain scaling, zero target leakage).
      - Enforces canonical `maxdims=0.66` (`min_keep = max(2, int(round((1-maxdims)*16))) = 5`), so
        severe ocular burst windows are ALWAYS reconstructed instead of passed through uncleaned!
    """
    win = 100
    hop = 50
    hann = np.hanning(win).astype(np.float64)[None, :]
    min_keep = max(2, int(round((1.0 - maxdims) * 16)))
    N = X_ep.shape[0]
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    n_win_tot = 0
    n_win_mod = 0

    for i in range(N):
        L = int(lengths[i])
        if L <= 0:
            continue
        x = X_ep[i, :L].astype(np.float64)
        x = x - np.mean(x, axis=1, keepdims=True)

        # Collect all 0.5-s non-overlapping sub-windows from this subject's recording
        sw_list, sw_rms = [], []
        for e in range(L):
            for s in range(0, 800, win):
                sw = x[e, :, s : s + win]
                sw_list.append(sw)
                sw_rms.append(float(np.sqrt(np.mean(sw * sw))))
        n_sw = len(sw_list)
        if n_sw < 4:
            X_out[i, :L] = x.astype(np.float32)
            continue
        order = np.argsort(sw_rms)
        n_clean = max(3, int(round(0.35 * n_sw)))
        clean_sw = [sw_list[k] for k in order[:n_clean]]

        covs_c = np.stack([(sw @ sw.T) / float(win) for sw in clean_sw], axis=0)
        M_ref = np.median(covs_c, axis=0)
        M_ref = 0.5 * (M_ref + M_ref.T) + 1e-5 * np.eye(16)
        eigvals, V_ref = np.linalg.eigh(M_ref)
        eigvals = np.maximum(eigvals, 1e-6)
        M_sqrt = V_ref @ np.diag(np.sqrt(eigvals)) @ V_ref.T

        proj_rms = np.asarray([np.sqrt(np.mean((V_ref.T @ sw) ** 2, axis=1) + 1e-12) for sw in clean_sw], dtype=np.float64)
        med = np.median(proj_rms, axis=0)
        mad = np.maximum(1.4826 * np.median(np.abs(proj_rms - med[None, :]), axis=0), 1e-4)
        thresh_ref = (med + k_sd * mad) ** 2

        for e in range(L):
            xe = x[e]
            rec = np.zeros_like(xe)
            wsum = np.zeros((1, 800), dtype=np.float64)
            for s in range(0, 800 - win + 1, hop):
                n_win_tot += 1
                seg = xe[:, s : s + win]
                C_seg = (seg @ seg.T) / float(win)
                C_seg = 0.5 * (C_seg + C_seg.T) + 1e-6 * np.eye(16)
                evals, evecs = np.linalg.eigh(C_seg)
                proj_sq = (evecs.T @ V_ref) ** 2
                t_seg = proj_sq @ thresh_ref
                keep = evals <= t_seg
                if np.all(keep):
                    seg_clean = seg
                else:
                    n_win_mod += 1
                    if int(np.sum(keep)) < min_keep:
                        # Canonical maxdims clamp: keep smallest `min_keep` eigencomponents, clean the rest
                        keep_idx = np.argsort(evals)[:min_keep]
                        Vk = evecs[:, keep_idx]
                    else:
                        Vk = evecs[:, keep]
                    R = M_sqrt @ np.linalg.pinv(Vk.T @ M_sqrt, rcond=1e-3) @ Vk.T
                    seg_clean = R @ seg
                rec[:, s : s + win] += seg_clean * hann
                wsum[:, s : s + win] += hann
            mask_z = wsum[0] < 1e-8
            if np.any(mask_z):
                rec[:, mask_z] = xe[:, mask_z]
                wsum[:, mask_z] = 1.0
            out_e = rec / wsum
            out_e = out_e - np.mean(out_e, axis=0, keepdims=True)
            X_out[i, e] = out_e.astype(np.float32)

    diag = {"asr_modified_window_frac": round(float(n_win_mod) / max(1, n_win_tot), 4)}
    return X_out, diag


# ===========================================================================
# 3. L3 Baselines: VQ-VAE (Family 4) & Standalone STFT OT-CFM (Family 5)
# ===========================================================================

class VQVAEEyeStateEditor(nn.Module):
    """
    Intro Family 4 baseline: Disentangled Latent / Discrete Codebook 1D VQ-VAE waveform editor.
    Trained on full 8-epoch tr_sub/va_sub split with early stopping & dead-code restart for full parity.
    """
    def __init__(self, n_ch: int = 16, hidden: int = 64, codebook_size: int = 256, beta: float = 0.25):
        super().__init__()
        self.hidden = hidden
        self.codebook_size = codebook_size
        self.beta = beta
        self.enc = nn.Sequential(
            nn.Conv1d(n_ch, hidden, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
        )
        self.codebook = nn.Embedding(codebook_size, hidden)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.25)
        self.state_emb = nn.Embedding(2, hidden)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, n_ch, kernel_size=5, padding=2),
        )

    def quantize(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, D, T = z_e.shape
        flat = z_e.permute(0, 2, 1).reshape(-1, D)
        cb = self.codebook.weight
        dists = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + cb.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * flat @ cb.t()
        )
        idx = torch.argmin(dists, dim=1)
        z_q = self.codebook(idx).view(B, T, D).permute(0, 2, 1)
        loss_vq = F.mse_loss(z_q.detach(), z_e) * self.beta + F.mse_loss(z_q, z_e.detach())
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, loss_vq, idx

    def forward(self, x: torch.Tensor, target_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x - x.mean(dim=1, keepdim=True)
        z_e = self.enc(x)
        z_q, loss_vq, idx = self.quantize(z_e)
        cond = self.state_emb(target_state).unsqueeze(-1)
        y = self.dec(z_q + cond)
        y = y - y.mean(dim=1, keepdim=True)
        return y, loss_vq, idx


def _mr_stft_mag_loss(y: torch.Tensor, t: torch.Tensor, wins: Dict[int, torch.Tensor]) -> torch.Tensor:
    B, C, T = y.shape
    loss = torch.tensor(0.0, device=y.device)
    for n_fft, win in wins.items():
        hop = n_fft // 4
        sy = torch.abs(torch.stft(y.reshape(B * C, T), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True))
        st = torch.abs(torch.stft(t.reshape(B * C, T), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True))
        my = torch.log(sy.mean(dim=-1) + 1e-4)
        mt = torch.log(st.mean(dim=-1) + 1e-4)
        loss = loss + F.l1_loss(my, mt)
    return loss / float(len(wins))


def train_vqvae_editor(
    X_eo_s: np.ndarray,
    leo_s: np.ndarray,
    X_ec_s: np.ndarray,
    lec_s: np.ndarray,
    c_s: np.ndarray,
    tr_sub: np.ndarray,
    va_sub: np.ndarray,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 64,
) -> Tuple[VQVAEEyeStateEditor, float, float]:
    """Train bidirectional VQ-VAE on full 8-epoch tr_sub/va_sub split with early stopping & dead-code reset."""
    torch.manual_seed(SEED + 404)
    rng = np.random.default_rng(SEED + 404)
    eo_tr, ec_tr, _, cs_tr = s15.build_8ep_paired_tensors(X_eo_s[tr_sub], X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub])
    eo_va, ec_va, _, _ = s15.build_8ep_paired_tensors(X_eo_s[va_sub], X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub])
    scale = max(float(np.median(np.std(ec_tr, axis=-1)) * 2.0), 1.0)

    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr == c))) for c in sorted(set(cs_tr.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr], dtype=np.float64)
    tr_w /= tr_w.sum()

    va_idx = rng.choice(len(eo_va), size=min(512, len(eo_va)), replace=False)
    eo_va_t = torch.from_numpy((eo_va[va_idx] / scale).astype(np.float32)).to(device)
    ec_va_t = torch.from_numpy((ec_va[va_idx] / scale).astype(np.float32)).to(device)

    model = VQVAEEyeStateEditor(n_ch=16, hidden=64, codebook_size=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    wins = {64: torch.hann_window(64, device=device), 128: torch.hann_window(128, device=device), 256: torch.hann_window(256, device=device)}
    steps_per_ep = max(1, min(len(eo_tr) // batch_size, 140))

    best_vl, best_sd = float("inf"), copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        model.train()
        usage = torch.zeros(model.codebook_size, device=device)
        last_ze = None
        for _ in range(steps_per_ep):
            bi = rng.choice(len(eo_tr), size=min(batch_size, len(eo_tr)), replace=False, p=tr_w)
            eo = torch.from_numpy((eo_tr[bi] / scale).astype(np.float32)).to(device)
            ec = torch.from_numpy((ec_tr[bi] / scale).astype(np.float32)).to(device)
            st_ec = torch.ones(len(bi), dtype=torch.long, device=device)
            st_eo = torch.zeros(len(bi), dtype=torch.long, device=device)
            rec_ec, vq1, idx1 = model(ec, st_ec)
            rec_eo, vq2, idx2 = model(eo, st_eo)
            tr_ec, vq3, idx3 = model(eo, st_ec)
            tr_eo, vq4, idx4 = model(ec, st_eo)
            for ix in (idx1, idx2, idx3, idx4):
                usage.scatter_add_(0, ix, torch.ones_like(ix, dtype=torch.float32))
            loss_rec = F.l1_loss(rec_ec, ec) + F.l1_loss(rec_eo, eo)
            loss_tr = _mr_stft_mag_loss(tr_ec, ec, wins) + _mr_stft_mag_loss(tr_eo, eo, wins)
            loss = loss_rec + 0.8 * loss_tr + 0.5 * (vq1 + vq2 + vq3 + vq4)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_ze = model.enc(ec).detach().permute(0, 2, 1).reshape(-1, model.hidden)
        sched.step()
        # Dead-code restart from active encoder latents (prevents codebook collapse!)
        if ep < epochs - 1 and last_ze is not None:
            dead = torch.where(usage < 1.0)[0]
            if len(dead) > 0:
                with torch.no_grad():
                    pick = torch.randint(0, len(last_ze), (len(dead),), device=device)
                    model.codebook.weight.data[dead] = last_ze[pick] + 0.01 * torch.randn_like(last_ze[pick])
        model.eval()
        v_losses = []
        with torch.no_grad():
            for st in range(0, len(va_idx), batch_size):
                ed = min(st + batch_size, len(va_idx))
                ste = torch.ones(ed - st, dtype=torch.long, device=device)
                sto = torch.zeros(ed - st, dtype=torch.long, device=device)
                re_c, _, _ = model(ec_va_t[st:ed], ste)
                re_o, _, _ = model(eo_va_t[st:ed], sto)
                te_c, _, _ = model(eo_va_t[st:ed], ste)
                te_o, _, _ = model(ec_va_t[st:ed], sto)
                vl = (F.l1_loss(re_c, ec_va_t[st:ed]) + F.l1_loss(re_o, eo_va_t[st:ed])
                      + 0.8 * (_mr_stft_mag_loss(te_c, ec_va_t[st:ed], wins) + _mr_stft_mag_loss(te_o, eo_va_t[st:ed], wins)))
                v_losses.append(float(vl.item()))
        vm = float(np.mean(v_losses))
        if vm < best_vl:
            best_vl = vm
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    # Measure held-out codebook perplexity on va_sub
    with torch.no_grad():
        counts = torch.zeros(model.codebook_size, device=device)
        for st in range(0, len(va_idx), batch_size):
            ed = min(st + batch_size, len(va_idx))
            _, _, ix = model(eo_va_t[st:ed], torch.ones(ed - st, dtype=torch.long, device=device))
            counts.scatter_add_(0, ix, torch.ones_like(ix, dtype=torch.float32))
        probs = counts / (counts.sum() + 1e-12)
        perp = float(torch.exp(-torch.sum(probs * torch.log(probs + 1e-12))).item())
    return model, scale, round(perp, 2)


@torch.no_grad()
def apply_vqvae_editor(
    model: VQVAEEyeStateEditor, scale: float, X_ep: np.ndarray, lengths: np.ndarray, target_state_int: int, device: torch.device
) -> np.ndarray:
    N = X_ep.shape[0]
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    for i in range(0, N, 32):
        j = min(i + 32, N)
        chunks, offs = [], [0]
        for k in range(i, j):
            L = int(lengths[k])
            if L > 0:
                x = X_ep[k, :L].astype(np.float32)
                chunks.append(x - np.mean(x, axis=1, keepdims=True))
            offs.append(offs[-1] + L)
        if not chunks:
            continue
        xb = torch.from_numpy(np.concatenate(chunks, axis=0) / scale).to(device)
        st = torch.full((len(xb),), target_state_int, dtype=torch.long, device=device)
        yh, _, _ = model(xb, st)
        yh_np = (yh.cpu().numpy() * scale).astype(np.float32)
        for il, k in enumerate(range(i, j)):
            L = int(lengths[k])
            if L > 0:
                X_out[k, :L] = yh_np[offs[il] : offs[il + 1]]
    return X_out


class StandaloneSTFTCFM(nn.Module):
    """
    Independent Intro Family 5 baseline: Standalone Conditional Flow Matching directly on 3-47 Hz
    STFT log-magnitudes (n_fft=64 bins 1..15 -> 16*15=240 channels x 51 frames), ZERO WaveEdit dependency.
    """
    def __init__(self, n_ch_f: int = 240, hidden: int = 96):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.in_conv = nn.Conv1d(2 * n_ch_f, hidden, kernel_size=5, padding=2)
        self.b1 = nn.Sequential(nn.GroupNorm(8, hidden), nn.GELU(), nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, dilation=1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, hidden), nn.GELU(), nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2))
        self.b3 = nn.Sequential(nn.GroupNorm(8, hidden), nn.GELU(), nn.Conv1d(hidden, hidden, kernel_size=5, padding=8, dilation=4))
        self.out_conv = nn.Conv1d(hidden, n_ch_f, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, u_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(torch.cat([u_t, cond], dim=1))
        te = self.t_mlp(t).unsqueeze(-1)
        h = h + 0.5 * self.b1(h + te)
        h = h + 0.5 * self.b2(h + te)
        h = h + 0.5 * self.b3(h + te)
        return self.out_conv(F.gelu(h))


@torch.no_grad()
def _stft_logmag_15(x: torch.Tensor, win64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    B, C, T = x.shape
    S = torch.stft(x.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True)
    _, Fb, Tf = S.shape
    S = S.reshape(B, C, Fb, Tf)
    M = torch.log(torch.abs(S[:, :, 1:16, :]) + 1e-4).reshape(B, C * 15, Tf)
    return S, M


def train_standalone_stft_cfm(
    X_src_s: np.ndarray,
    X_tgt_s: np.ndarray,
    L_src_s: np.ndarray,
    L_tgt_s: np.ndarray,
    c_s: np.ndarray,
    tr_sub: np.ndarray,
    va_sub: np.ndarray,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 64,
    seed: int = SEED + 505,
) -> StandaloneSTFTCFM:
    """Train independent OT-CFM directly mapping raw source STFT log-mag -> target STFT log-mag."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    win64 = torch.hann_window(64, device=device)
    X_tr, T_tr, _, cs_tr = s15.build_8ep_paired_tensors(X_src_s[tr_sub], X_tgt_s[tr_sub], L_src_s[tr_sub], L_tgt_s[tr_sub], c_s[tr_sub])
    X_va, T_va, _, _ = s15.build_8ep_paired_tensors(X_src_s[va_sub], X_tgt_s[va_sub], L_src_s[va_sub], L_tgt_s[va_sub], c_s[va_sub])

    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr == c))) for c in sorted(set(cs_tr.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr], dtype=np.float64)
    tr_w /= tr_w.sum()

    va_idx = rng.choice(len(X_va), size=min(512, len(X_va)), replace=False)
    X_va_t = torch.from_numpy(X_va[va_idx]).to(device)
    T_va_t = torch.from_numpy(T_va[va_idx]).to(device)

    model = StandaloneSTFTCFM(n_ch_f=240, hidden=96).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    steps_per_ep = max(1, min(len(X_tr) // batch_size, 140))
    best_vl, best_sd = float("inf"), copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(len(X_tr), size=min(batch_size, len(X_tr)), replace=False, p=tr_w)
            xb = torch.from_numpy(X_tr[bi]).to(device)
            tb = torch.from_numpy(T_tr[bi]).to(device)
            _, M0 = _stft_logmag_15(xb, win64)
            _, M1 = _stft_logmag_15(tb, win64)
            # Center per-epoch mean log-mag so flow is gain-invariant across sites
            m_ref = M0.mean(dim=(1, 2), keepdim=True)
            u0 = M0 - m_ref
            u1 = M1 - m_ref
            z0 = u0 + 0.15 * torch.randn_like(u0)
            t = torch.rand((len(bi), 1), device=device)
            u_t = (1.0 - t.unsqueeze(-1)) * z0 + t.unsqueeze(-1) * u1
            v_pred = model(u_t, t, u0)
            loss = F.mse_loss(v_pred, u1 - z0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        v_losses = []
        with torch.no_grad():
            for st in range(0, len(va_idx), batch_size):
                ed = min(st + batch_size, len(va_idx))
                _, M0v = _stft_logmag_15(X_va_t[st:ed], win64)
                _, M1v = _stft_logmag_15(T_va_t[st:ed], win64)
                mr = M0v.mean(dim=(1, 2), keepdim=True)
                u0v, u1v = M0v - mr, M1v - mr
                tv = torch.full((ed - st, 1), 0.5, device=device)
                v_losses.append(float(F.mse_loss(model(0.5 * (u0v + u1v), tv, u0v), u1v - u0v).item()))
        vm = float(np.mean(v_losses))
        if vm < best_vl:
            best_vl = vm
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    return model


@torch.no_grad()
def apply_standalone_stft_cfm(
    model: StandaloneSTFTCFM, X_ep: np.ndarray, lengths: np.ndarray, device: torch.device, n_steps: int = 8
) -> np.ndarray:
    model.eval()
    win64 = torch.hann_window(64, device=device)
    N, _, C, T = X_ep.shape
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    gen = torch.Generator(device=device)
    gen.manual_seed(SEED + 509)
    for i in range(N):
        L = int(lengths[i])
        if L <= 0:
            continue
        x = X_ep[i, :L].astype(np.float32)
        x = x - np.mean(x, axis=1, keepdims=True)
        xb = torch.from_numpy(x).to(device)
        S, M0 = _stft_logmag_15(xb, win64)
        mr = M0.mean(dim=(1, 2), keepdim=True)
        u0 = M0 - mr
        u = u0 + 0.15 * torch.randn(u0.shape, generator=gen, device=device, dtype=u0.dtype)
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0_v = torch.full((L, 1), s * dt, device=device)
            tm_v = torch.full((L, 1), (s + 0.5) * dt, device=device)
            v0 = model(u, t0_v, u0)
            vm = model(u + 0.5 * dt * v0, tm_v, u0)
            u = u + dt * vm
        delta = torch.clamp(u - u0, -2.5, 2.5).reshape(L, C, 15, -1)
        S_mod = S.clone()
        S_mod[:, :, 1:16, :] = S[:, :, 1:16, :] * torch.exp(delta)
        y = torch.istft(S_mod.reshape(L * C, 33, -1), n_fft=64, hop_length=16, win_length=64, window=win64, length=T).reshape(L, C, T)
        y = y - y.mean(dim=1, keepdim=True)
        X_out[i, :L] = y.cpu().numpy().astype(np.float32)
    return X_out


# ===========================================================================
# 4. Classic End-to-End 200 Hz Waveform CNNs (`X4: EEGNet`, `X5: ShallowConvNet`)
# ===========================================================================

class EEGNet200Hz(nn.Module):
    """200 Hz-rescaled EEGNet (Lawhern et al., 2018; 0.5-s temporal kernel=100, mean+std temporal readout)."""
    def __init__(self, n_ch: int = 16, F1: int = 8, D: int = 2, dropout: float = 0.25):
        super().__init__()
        F2 = F1 * D
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 100), padding=(0, 50), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, kernel_size=(n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F2, F2, kernel_size=(1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(F2 * 2, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block2(self.block1(x.unsqueeze(1)))
        h = h.squeeze(2)
        return torch.cat([h.mean(dim=-1), h.std(dim=-1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x)).squeeze(-1)


class ShallowConvNet200Hz(nn.Module):
    """200 Hz-rescaled ShallowConvNet (Schirrmeister et al., 2017; 0.1-s kernel=20, 0.3-s/0.06-s pool=60/12)."""
    def __init__(self, n_ch: int = 16, n_filt: int = 40, dropout: float = 0.25):
        super().__init__()
        self.temp = nn.Conv2d(1, n_filt, kernel_size=(1, 20), bias=False)
        self.spat = nn.Conv2d(n_filt, n_filt, kernel_size=(n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filt)
        self.pool = nn.AvgPool2d(kernel_size=(1, 60), stride=(1, 12))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(n_filt * 2, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.spat(self.temp(x.unsqueeze(1))))
        h = torch.log(torch.clamp(self.pool(h * h), min=1e-6))
        h = self.drop(h).squeeze(2)
        return torch.cat([h.mean(dim=-1), h.std(dim=-1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x)).squeeze(-1)


def _flatten_subject_epochs(X: np.ndarray, lengths: np.ndarray, y: np.ndarray, max_ep: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(len(lengths)):
        L = min(max_ep, int(lengths[i]))
        if L > 0:
            xi = X[i, :L].astype(np.float32)
            xi = xi - np.mean(xi, axis=1, keepdims=True)
            xs.append(xi)
            ys.append(np.full(L, y[i], dtype=np.float32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def train_eeg_cnn(
    arch: str,
    X_tr: np.ndarray,
    L_tr: np.ndarray,
    y_tr: np.ndarray,
    task_type: str,
    device: torch.device,
    epochs: int = 25,
    seed: int = SEED,
    max_ep: int = 4,
    groups_tr: np.ndarray | None = None,
) -> Tuple[nn.Module, float, float, float]:
    """
    Train EEGNet or ShallowConvNet strictly on source-protocol training subjects with
    internal 15% subject/group-level validation split for early stopping (zero test leakage).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    if groups_tr is not None:
        uniq_g = np.unique(groups_tr)
        perm_g = rng.permutation(uniq_g)
        nv_g = max(2, int(round(0.15 * len(uniq_g))))
        va_g = set(perm_g[:nv_g].tolist())
        va_idx = np.array([i for i in range(n) if groups_tr[i] in va_g], dtype=int)
        tr_idx = np.array([i for i in range(n) if groups_tr[i] not in va_g], dtype=int)
    else:
        perm = rng.permutation(n)
        nv = max(4, int(round(0.15 * n)))
        va_idx, tr_idx = perm[:nv], perm[nv:]
        if task_type == "clf" and len(np.unique(y_tr[va_idx])) < 2:
            p0 = rng.permutation(np.where(y_tr == 0)[0])
            p1 = rng.permutation(np.where(y_tr == 1)[0])
            nv0, nv1 = max(1, int(round(0.15 * len(p0)))), max(1, int(round(0.15 * len(p1))))
            va_idx = np.concatenate([p0[:nv0], p1[:nv1]])
            tr_idx = np.concatenate([p0[nv0:], p1[nv1:]])

    x_tr_f, y_tr_f = _flatten_subject_epochs(X_tr[tr_idx], L_tr[tr_idx], y_tr[tr_idx], max_ep=max_ep)
    x_va_f, y_va_f = _flatten_subject_epochs(X_tr[va_idx], L_tr[va_idx], y_tr[va_idx], max_ep=max_ep)

    scale = max(float(np.median(np.std(x_tr_f, axis=-1))), 1e-3)
    x_tr_t = torch.from_numpy(x_tr_f / scale).to(device)
    x_va_t = torch.from_numpy(x_va_f / scale).to(device)

    y_mu, y_sd = (float(np.mean(y_tr[tr_idx])), max(float(np.std(y_tr[tr_idx])), 1.0)) if task_type == "reg" else (0.0, 1.0)
    y_tr_t = torch.from_numpy(((y_tr_f - y_mu) / y_sd).astype(np.float32)).to(device)
    y_va_t = torch.from_numpy(((y_va_f - y_mu) / y_sd).astype(np.float32)).to(device)

    model = (EEGNet200Hz(16) if arch == "EEGNet" else ShallowConvNet200Hz(16)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    pos_w = None
    if task_type == "clf":
        n_pos = max(1.0, float(np.sum(y_tr_f > 0.5)))
        n_neg = max(1.0, float(np.sum(y_tr_f <= 0.5)))
        pos_w = torch.tensor([n_neg / n_pos], device=device)

    best_vl = float("inf")
    best_sd = copy.deepcopy(model.state_dict())
    bs = min(128, max(16, len(x_tr_t) // 8))

    for _ in range(epochs):
        model.train()
        p = rng.permutation(len(x_tr_t))
        for s in range(0, len(x_tr_t), bs):
            bi = p[s : s + bs]
            if len(bi) < 4:
                continue
            opt.zero_grad()
            out = model(x_tr_t[bi])
            if task_type == "reg":
                loss = F.smooth_l1_loss(out, y_tr_t[bi])
            else:
                loss = F.binary_cross_entropy_with_logits(out, y_tr_t[bi], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vo = model(x_va_t)
            if task_type == "reg":
                vl = float(F.l1_loss(vo, y_va_t).item())
            else:
                vl = float(F.binary_cross_entropy_with_logits(vo, y_va_t).item())
        if vl < best_vl:
            best_vl = vl
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    return model, scale, y_mu, y_sd


@torch.no_grad()
def infer_eeg_cnn(
    model: nn.Module, scale: float, y_mu: float, y_sd: float, X_ep: np.ndarray, lengths: np.ndarray, task_type: str, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched subject-level (predictions, mean penultimate embeddings) in strict `.eval()` mode."""
    model.eval()
    N = X_ep.shape[0]
    preds = np.zeros(N, dtype=np.float64)
    embs_list: List[np.ndarray | None] = [None] * N
    for i in range(0, N, 64):
        j = min(i + 64, N)
        chunks, offs = [], [0]
        for k in range(i, j):
            L = int(lengths[k])
            if L > 0:
                x = X_ep[k, :L].astype(np.float32)
                chunks.append(x - np.mean(x, axis=1, keepdims=True))
            offs.append(offs[-1] + L)
        if not chunks:
            continue
        xt = torch.from_numpy(np.concatenate(chunks, axis=0) / scale).to(device)
        feat = model.forward_features(xt)
        out = model.head(feat).squeeze(-1)
        out_np = out.cpu().numpy().astype(np.float64)
        feat_np = feat.cpu().numpy().astype(np.float64)
        for il, k in enumerate(range(i, j)):
            s0, s1 = offs[il], offs[il + 1]
            if s1 > s0:
                mean_logit = float(np.mean(out_np[s0:s1]))
                if task_type == "reg":
                    preds[k] = mean_logit * y_sd + y_mu
                else:
                    preds[k] = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, mean_logit)))))
                embs_list[k] = np.mean(feat_np[s0:s1], axis=0)
    D = next(e.shape[0] for e in embs_list if e is not None)
    embs = np.stack([e if e is not None else np.zeros(D, dtype=np.float64) for e in embs_list], axis=0)
    return preds, embs


# ===========================================================================
# 5. SPD Covariance Manifold Audit & Individual-Level IAF / Peak Height r
# ===========================================================================

def _trace_norm_covs(covs: np.ndarray) -> np.ndarray:
    tr = np.maximum(np.trace(covs, axis1=1, axis2=2), 1e-8)
    return covs / tr[:, None, None]


def compute_spd_manifold_audit(
    X_cand: np.ndarray,
    L_cand: np.ndarray,
    X_oracle_ec: np.ndarray,
    L_oracle_ec: np.ndarray,
    log_ref_dev_ec: np.ndarray,
    d_real_holdout_med: float,
    log_ref_dev_ec_norm: np.ndarray,
    d_real_holdout_norm_med: float,
) -> Dict[str, float]:
    """
    Trust-Gated (npj Digital Medicine 2026) style SPD Covariance Manifold Audit (full + trace-normalized):
      1. Paired subject-level Log-Euclidean distance d_LE(Sigma_cand_i, Sigma_oracle_ec_i)
      2. Nearest-neighbor Log-Euclidean distance to real DEV4 EC manifold normalized by held-out real EXT5 EC.
      3. Both raw-scale AND trace-normalized (`C / trace(C)`) versions reported to separate spatial geometry from global gain.
    """
    cov_c = s14.compute_spd_covariances(X_cand, L_cand, shrink=0.05)
    cov_o = s14.compute_spd_covariances(X_oracle_ec, L_oracle_ec, shrink=0.05)
    n = len(cov_c)
    log_c = np.stack([s14._spd_log(cov_c[i]) for i in range(n)], axis=0).reshape(n, -1)
    log_o = np.stack([s14._spd_log(cov_o[i]) for i in range(n)], axis=0).reshape(n, -1)

    paired_d = np.linalg.norm(log_c - log_o, axis=1)
    dmat = np.sqrt(np.maximum(np.sum(log_c ** 2, axis=1, keepdims=True) + np.sum(log_ref_dev_ec ** 2, axis=1, keepdims=True).T - 2.0 * (log_c @ log_ref_dev_ec.T), 0.0))
    nn_d = np.min(dmat, axis=1)

    cov_cn, cov_on = _trace_norm_covs(cov_c), _trace_norm_covs(cov_o)
    log_cn = np.stack([s14._spd_log(cov_cn[i]) for i in range(n)], axis=0).reshape(n, -1)
    log_on = np.stack([s14._spd_log(cov_on[i]) for i in range(n)], axis=0).reshape(n, -1)
    paired_dn = np.linalg.norm(log_cn - log_on, axis=1)
    dmat_n = np.sqrt(np.maximum(np.sum(log_cn ** 2, axis=1, keepdims=True) + np.sum(log_ref_dev_ec_norm ** 2, axis=1, keepdims=True).T - 2.0 * (log_cn @ log_ref_dev_ec_norm.T), 0.0))
    nn_dn = np.min(dmat_n, axis=1)

    return {
        "paired_le_dist_mean": round(float(np.mean(paired_d)), 4),
        "nn_manifold_dist_mean": round(float(np.mean(nn_d)), 4),
        "nn_dist_ratio_vs_real_ec": round(float(np.median(nn_d) / max(d_real_holdout_med, 1e-8)), 4),
        "paired_le_dist_norm_mean": round(float(np.mean(paired_dn)), 4),
        "nn_dist_ratio_norm_vs_real_ec": round(float(np.median(nn_dn) / max(d_real_holdout_norm_med, 1e-8)), 4),
    }


def compute_individual_neurophys_r(X_cand: np.ndarray, L_cand: np.ndarray, X_ec: np.ndarray, L_ec: np.ndarray) -> Dict[str, float]:
    """
    Individual-level (cross-subject) Pearson r & MAE on canonical visual-cortex markers:
      - Occipital periodic alpha peak height (dB)
      - Individual Alpha Peak Frequency (IAF, Hz, 7-14 Hz argmax on detrended log-PSD) + edge-hit fraction
      - Occipital-to-frontal alpha gradient (dB)
    """
    L_match = np.minimum(L_cand, L_ec)
    valid = L_match > 0

    def _extract_iaf_peak_grad(X: np.ndarray, L: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        N = X.shape[0]
        iaf = np.zeros(N, dtype=np.float64)
        peak_db = np.zeros(N, dtype=np.float64)
        grad_db = np.zeros(N, dtype=np.float64)
        o_idx = (8, 9)
        f_idx = (0, 1, 2, 3)
        n_edge = 0
        n_val = 0
        for i in range(N):
            li = int(L[i])
            if li <= 0:
                continue
            n_val += 1
            x = X[i, :li].astype(np.float64)
            x = x - np.mean(x, axis=1, keepdims=True)
            freqs, psd = signal.welch(x, fs=FS, nperseg=400, noverlap=200, axis=-1)
            psd_m = np.mean(psd, axis=0)
            log_o = 10.0 * np.log10(np.mean(psd_m[list(o_idx)], axis=0) + 1e-12)
            log_f = 10.0 * np.log10(np.mean(psd_m[list(f_idx)], axis=0) + 1e-12)
            bg_m = ((freqs >= 2.0) & (freqs <= 6.0)) | ((freqs >= 16.0) & (freqs <= 35.0))
            lf = np.log10(freqs[bg_m])
            slope, intercept = np.polyfit(lf, log_o[bg_m], 1)
            a_m = (freqs >= 7.0) & (freqs <= 14.0)
            detrended = log_o[a_m] - (slope * np.log10(freqs[a_m]) + intercept)
            best_k = int(np.argmax(detrended))
            f_pk = float(freqs[a_m][best_k])
            if f_pk <= 7.01 or f_pk >= 13.99:
                n_edge += 1
            iaf[i] = f_pk
            peak_db[i] = float(detrended[best_k])
            al_m = (freqs >= 8.0) & (freqs <= 13.0)
            grad_db[i] = float(np.mean(log_o[al_m]) - np.mean(log_f[al_m]))
        return iaf, peak_db, grad_db, float(n_edge) / max(1, n_val)

    iaf_c, pk_c, gr_c, edge_c = _extract_iaf_peak_grad(X_cand, L_match)
    iaf_o, pk_o, gr_o, edge_o = _extract_iaf_peak_grad(X_ec, L_match)

    def _safe_r(a, b):
        av, bv = a[valid], b[valid]
        return round(float(stats.pearsonr(av, bv)[0]), 4) if (len(av) >= 3 and np.std(av) > 1e-8 and np.std(bv) > 1e-8) else 0.0

    return {
        "iaf_subject_r": _safe_r(iaf_c, iaf_o),
        "iaf_mae_hz": round(float(np.mean(np.abs(iaf_c[valid] - iaf_o[valid]))), 4),
        "iaf_edge_hit_frac": round(edge_c, 4),
        "iaf_oracle_edge_hit_frac": round(edge_o, 4),
        "periodic_alpha_peak_subject_r": _safe_r(pk_c, pk_o),
        "periodic_alpha_peak_mae_db": round(float(np.mean(np.abs(pk_c[valid] - pk_o[valid]))), 4),
        "occ_front_grad_subject_r": _safe_r(gr_c, gr_o),
        "occ_front_grad_mae_db": round(float(np.mean(np.abs(gr_c[valid] - gr_o[valid]))), 4),
    }


# ===========================================================================
# 6. Helper: Synthesize Stationary Base A + Encode All 8 Feature Backbones
# ===========================================================================

def synthesize_baseline_A(X_src: np.ndarray, lengths: np.ndarray, dM_hat: np.ndarray) -> np.ndarray:
    """
    Stationary log-STFT amplitude scaling with reused source phase (Intro Family 1).
    `compute_mean_log_stft_45` returns ln(|Z|), so exact amplitude gain is exp(dM_hat) (NOT exp(0.5*dM)).
    """
    N = X_src.shape[0]
    X_out = np.zeros_like(X_src, dtype=np.float32)
    win = signal.windows.hann(128, sym=False)
    for i in range(N):
        L = int(lengths[i])
        if L <= 0:
            continue
        x = X_src[i, :L].astype(np.float64)
        x = x - np.mean(x, axis=1, keepdims=True)
        f, _, Z = signal.stft(x, fs=FS, window=win, nperseg=128, noverlap=96, axis=-1)
        gain = np.ones((16, len(f)), dtype=np.float64)
        f_grid = np.arange(1.0, 46.0)
        for ch in range(16):
            dm_interp = np.interp(f, f_grid, dM_hat[i, ch], left=0.0, right=0.0)
            dm_interp[(f < 1.0) | (f > 45.0)] = 0.0
            gain[ch] = np.exp(np.clip(dm_interp, -2.5, 2.5))
        Z_mod = Z * gain[None, :, :, None]
        _, y = signal.istft(Z_mod, fs=FS, window=win, nperseg=128, noverlap=96, time_axis=-1, freq_axis=-2)
        y = y[:, :, :800]
        y = y - np.mean(y, axis=1, keepdims=True)
        X_out[i, :L] = y.astype(np.float32)
    return X_out


def encode_8_feature_backbones(
    X_ep: np.ndarray, lengths: np.ndarray, spd_ref_mean: np.ndarray, fm_args: tuple
) -> Dict[str, np.ndarray]:
    """Encode Welch165, WelchSI85, Riemannian SPD tangent (136D), and all 5 Frozen FMs."""
    feats = s21.encode_all7_exact(X_ep, lengths, *fm_args)
    covs = s14.compute_spd_covariances(X_ep, lengths, shrink=0.05)
    feats["riemannian_spd"] = s14.tangent_space_project(covs, spd_ref_mean).astype(np.float64)
    return feats


def fit_binary_logreg_cv(
    X_tr: np.ndarray, y_tr: np.ndarray, seed: int, groups_tr: np.ndarray | None = None
) -> Tuple[LogisticRegression, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Xs = (X_tr - mu[None, :]) / sd[None, :]
    if groups_tr is not None and len(np.unique(groups_tr)) >= 3:
        splitter = list(GroupKFold(n_splits=3).split(Xs, y_tr, groups_tr))
    else:
        min_cls = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
        ns = 3 if min_cls >= 3 else 2
        splitter = list(StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed).split(Xs, y_tr))
    best_c, best_auc = 0.1, -1.0
    for c in (1e-3, 1e-2, 0.1, 1.0, 10.0):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for ti, vi in splitter:
            clf = LogisticRegression(C=c, max_iter=500, class_weight="balanced", random_state=seed)
            clf.fit(Xs[ti], y_tr[ti])
            oof[vi] = clf.predict_proba(Xs[vi])[:, 1]
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best_auc:
            best_auc, best_c = auc, c
    clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced", random_state=seed)
    clf.fit(Xs, y_tr)
    return clf, mu, sd


def pred_binary_logreg(clf: LogisticRegression, mu: np.ndarray, sd: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    return clf.predict_proba((X_te - mu[None, :]) / sd[None, :])[:, 1]


# ===========================================================================
# 7. Fit Source Waveform Editors Bundle (Reusable for DEV4 & 3-Source LOCO!)
# ===========================================================================

def train_waveedit_8ep_noacf(
    X_in_tr: np.ndarray,
    X_tgt_tr: np.ndarray,
    L_in_tr: np.ndarray,
    L_tgt_tr: np.ndarray,
    c_tr: np.ndarray,
    X_in_va: np.ndarray,
    X_tgt_va: np.ndarray,
    L_in_va: np.ndarray,
    L_tgt_va: np.ndarray,
    c_va: np.ndarray,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 64,
    seed: int = SEED,
) -> nn.Module:
    """
    Exact single-model trainer for `WaveEdit` (`MultiScaleEEGDeepFilterNet` + `ModCoh_NoACF`,
    identical architecture, loss & schedule to `step20a` champion, 3.5x faster & reusable for both directions).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X_tr_all, T_tr_all, _, cs_tr_all = s15.build_8ep_paired_tensors(X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr)
    X_va_all, T_va_all, _, _ = s15.build_8ep_paired_tensors(X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va)

    uniq_c = sorted(set(cs_tr_all.tolist()))
    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr_all == c))) for c in uniq_c}
    tr_w = np.array([w_map[c] for c in cs_tr_all], dtype=np.float64)
    tr_w /= tr_w.sum()

    steps_per_ep = max(1, min(len(X_tr_all) // batch_size, 140))
    va_eval_idx = rng.choice(len(X_va_all), size=min(512, len(X_va_all)), replace=False)
    X_va_t = torch.from_numpy(X_va_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_va_all[va_eval_idx]).to(device)

    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    model = s15.MultiScaleEEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(len(X_tr_all), size=min(batch_size, len(X_tr_all)), replace=False, p=tr_w)
            xb = torch.from_numpy(X_tr_all[bi]).to(device)
            tb = torch.from_numpy(T_tr_all[bi]).to(device)
            opt.zero_grad()
            x_hat, S_hat, S_cons, S_in = model(xb)
            loss = s7.physical_loss_with_id_preservation(x_hat, xb, tb, S_hat, S_cons, S_in, windows, use_id_loss=True)
            loss = loss + s20a.mod_coh_loss_configurable(x_hat, tb, win64, use_acf=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        v_losses = []
        with torch.no_grad():
            for st in range(0, len(va_eval_idx), batch_size):
                ed = min(st + batch_size, len(va_eval_idx))
                xh, sh, sc, si = model(X_va_t[st:ed])
                vl = s7.physical_loss_with_id_preservation(xh, X_va_t[st:ed], T_va_t[st:ed], sh, sc, si, windows, use_id_loss=True)
                v_losses.append(float(vl.item()))
        vm = float(np.mean(v_losses))
        if vm < best_val:
            best_val = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def fit_all_waveform_editors(
    X_eo_s: np.ndarray,
    X_ec_s: np.ndarray,
    leo_s: np.ndarray,
    lec_s: np.ndarray,
    c_s: np.ndarray,
    device: torch.device,
    ep_8ep: int,
    ep_gan: int,
    ep_vq: int,
    ep_cfm: int,
    fit_reverse: bool = False,
) -> Dict[str, Any]:
    """
    Fits ALL source-only waveform editors & ASR reference strictly on source cohorts (zero leakage):
      - `ASR` reference on clean source EC (and clean source EO if `fit_reverse`)
      - Upstream equal-cohort Ridge + `Arm1_VarCalib` + `8Ep_ModCoh_NoACF` (`WaveEdit_Final_Arm1`)
      - `BandGated_CFM` (`Arm2`)
      - `1D_CycleGAN` (`G_eo2ec` & `G_ec2eo`)
      - `VQ_VAE` (`EO->EC` & `EC->EO`)
      - Reverse `WaveEdit_Rev` (`EC -> EO`, unified 8-epoch `MultiScaleEEGDeepFilterNet + ModCoh_NoACF`)
    """
    M_ec = s7.compute_mean_log_stft_45(X_ec_s, lec_s)
    M_eo = s7.compute_mean_log_stft_45(X_eo_s, leo_s)
    M_eo_inv = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_ec_inv = M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)
    dM = (M_ec - M_eo).astype(np.float64)
    W_eo = s7.extract_welch_and_morphology(X_eo_s, leo_s)

    # Strict tr_sub / va_sub split FIRST (zero upstream Ridge val_sub leakage)
    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    for c in sorted(set(c_s.tolist())):
        idx = rng.permutation(np.where(c_s == c)[0])
        nv = max(1, int(round(0.15 * len(idx))))
        va_l.extend(idx[:nv].tolist())
        tr_l.extend(idx[nv:].tolist())
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)

    m_eq_tr = s7.fit_ridge_loco_cv(M_eo_inv[tr_sub].reshape(-1, 720), dM[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_tr_pred = s7.predict_ridge(m_eq_tr, M_eo_inv[tr_sub].reshape(-1, 720)).reshape(len(tr_sub), 16, 45)
    dM_va_pred = s7.predict_ridge(m_eq_tr, M_eo_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    mu_cal, scale_cal = s21.fit_alpha_var_calib(dM[tr_sub], dM_tr_pred)

    # Train WaveEdit_Final (`8Ep_ModCoh_NoACF`) strictly on tr_sub/va_sub
    X_ap2_tr_raw = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], dM_tr_pred, kappa=1.5)
    X_ap2_va_raw = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], dM_va_pred, kappa=1.5)
    m_arm0 = train_waveedit_8ep_noacf(
        X_ap2_tr_raw, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_ap2_va_raw, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=ep_8ep, seed=SEED,
    )

    # Train Arm2 BandGated_CFM strictly on Arm1 tr_sub
    dM_tr_cal = s21.apply_alpha_var_calib(dM_tr_pred, mu_cal, scale_cal)
    dM_va_cal = s21.apply_alpha_var_calib(dM_va_pred, mu_cal, scale_cal)
    X_ap2_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], dM_tr_cal, kappa=1.5)
    X_ap2_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], dM_va_cal, kappa=1.5)
    X_a1_tr = s7.apply_deepfilternet(m_arm0, X_ap2_tr, leo_s[tr_sub], device)
    X_a1_va = s7.apply_deepfilternet(m_arm0, X_ap2_va, leo_s[va_sub], device)
    X_f_tr, T_f_tr, _, cs_tr = s15.build_8ep_paired_tensors(X_a1_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub])
    X_f_va, T_f_va, _, _ = s15.build_8ep_paired_tensors(X_a1_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub])
    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr == c))) for c in sorted(set(cs_tr.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr], dtype=np.float64)
    tr_w /= tr_w.sum()
    m_cfm = s21.train_band_gated_cfm(X_f_tr, T_f_tr, X_f_va, T_f_va, tr_w, device, epochs=ep_cfm)

    # Full-source Ridge for test-time inference
    m_eq_all = s7.fit_ridge_loco_cv(M_eo_inv.reshape(-1, 720), dM.reshape(-1, 720), c_s, equal_cohort=True)

    # Fit independent L3 baselines strictly on source cohorts (1D CycleGAN, 8-ep VQ-VAE, Standalone STFT OT-CFM)
    G_eo2ec, G_ec2eo, gan_scale = s20b.train_cyclegan_patched(X_eo_s, leo_s, X_ec_s, lec_s, device, epochs=ep_gan)
    vq_model, vq_scale, vq_perp = train_vqvae_editor(X_eo_s, leo_s, X_ec_s, lec_s, c_s, tr_sub, va_sub, device, epochs=ep_vq)
    m_scfm_fwd = train_standalone_stft_cfm(X_eo_s, X_ec_s, leo_s, lec_s, c_s, tr_sub, va_sub, device, epochs=ep_cfm, seed=SEED + 505)

    bundle = {
        "m_eq_all": m_eq_all,
        "mu_cal": mu_cal,
        "scale_cal": scale_cal,
        "m_arm0": m_arm0,
        "m_cfm": m_cfm,
        "m_scfm_fwd": m_scfm_fwd,
        "G_eo2ec": G_eo2ec,
        "G_ec2eo": G_ec2eo,
        "gan_scale": gan_scale,
        "vq_model": vq_model,
        "vq_scale": vq_scale,
        "vq_perplexity": vq_perp,
        "M_eo_inv_src": M_eo_inv.reshape(-1, 720),
        "M_ec_inv_src": M_ec_inv.reshape(-1, 720),
        "c_src": c_s,
        "patch64_cv_eo_src": W_eo["patch64_cv"],
    }

    if fit_reverse:
        # Strict zero-leakage reverse EC -> EO Ridge + unified 8-epoch WaveEdit_Rev + Standalone Reverse CFM
        dM_rev = (-dM).astype(np.float64)
        m_eq_rev_tr = s7.fit_ridge_loco_cv(M_ec_inv[tr_sub].reshape(-1, 720), dM_rev[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
        dM_rev_tr = s7.predict_ridge(m_eq_rev_tr, M_ec_inv[tr_sub].reshape(-1, 720)).reshape(len(tr_sub), 16, 45)
        dM_rev_va = s7.predict_ridge(m_eq_rev_tr, M_ec_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
        X_ap2_rev_tr = s12.synthesize_Aprime_2_rev(X_ec_s[tr_sub], lec_s[tr_sub], dM_rev_tr)
        X_ap2_rev_va = s12.synthesize_Aprime_2_rev(X_ec_s[va_sub], lec_s[va_sub], dM_rev_va)
        m_rev = train_waveedit_8ep_noacf(
            X_ap2_rev_tr, X_eo_s[tr_sub], lec_s[tr_sub], leo_s[tr_sub], c_s[tr_sub],
            X_ap2_rev_va, X_eo_s[va_sub], lec_s[va_sub], leo_s[va_sub], c_s[va_sub],
            device, epochs=ep_8ep, seed=SEED + 12,
        )
        m_eq_rev_all = s7.fit_ridge_loco_cv(M_ec_inv.reshape(-1, 720), dM_rev.reshape(-1, 720), c_s, equal_cohort=True)
        m_scfm_rev = train_standalone_stft_cfm(X_ec_s, X_eo_s, lec_s, leo_s, c_s, tr_sub, va_sub, device, epochs=ep_cfm, seed=SEED + 506)
        bundle["m_eq_rev"] = m_eq_rev_all
        bundle["m_rev"] = m_rev
        bundle["m_scfm_rev"] = m_scfm_rev
    return bundle


def synthesize_all_eo2ec_arms(
    X_eo_tgt: np.ndarray, leo_tgt: np.ndarray, c_tgt: np.ndarray, bundle: Dict[str, Any], device: torch.device, site_split_b2: bool = True
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Generate all 11 waveform-level arms (8 independent competitors + WaveEdit_ZS + WaveEdit_B2 + WaveEdit_Plus_CFM)."""
    N = X_eo_tgt.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo_tgt, leo_tgt)
    M_eo_inv = (M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)).reshape(N, 720)
    W_eo = s7.extract_welch_and_morphology(X_eo_tgt, leo_tgt)

    dM_zs = s7.predict_ridge(bundle["m_eq_all"], M_eo_inv).reshape(N, 16, 45)
    dM_zs_cal = s21.apply_alpha_var_calib(dM_zs, bundle["mu_cal"], bundle["scale_cal"])
    X_ap2_zs = s7.synthesize_Aprime_2(X_eo_tgt, leo_tgt, M_eo, dM_zs_cal, kappa=1.5)
    w_zs = s7.apply_deepfilternet(bundle["m_arm0"], X_ap2_zs, leo_tgt, device)

    # SiteB2 (unlabeled target-site EO OOD gate — reported separately from strict single-subject ZS!)
    X_ap2_b2 = np.zeros_like(X_eo_tgt)
    cohs = sorted(set(c_tgt.tolist())) if site_split_b2 else ["ALL"]
    for ec in cohs:
        em = (c_tgt == ec) if site_split_b2 else np.ones(N, dtype=bool)
        X_inv_g, ke, _ = s9.compute_robust_ood_gate(
            bundle["M_eo_inv_src"], bundle["c_src"], bundle["patch64_cv_eo_src"],
            M_eo_inv[em], W_eo["patch64_cv"][em], base_kappa=1.5,
        )
        dM_e = s21.apply_alpha_var_calib(
            s7.predict_ridge(bundle["m_eq_all"], X_inv_g).reshape(int(np.sum(em)), 16, 45),
            bundle["mu_cal"], bundle["scale_cal"],
        )
        X_ap2_b2[em] = s7.synthesize_Aprime_2(X_eo_tgt[em], leo_tgt[em], M_eo[em], dM_e, kappa=ke)
    w_b2 = s7.apply_deepfilternet(bundle["m_arm0"], X_ap2_b2, leo_tgt, device)
    w_we_cfm = s21.apply_band_gated_cfm_8step(bundle["m_cfm"], w_zs, leo_tgt, device, n_steps=8)

    w_ica, ica_diag = apply_fastica_eog(X_eo_tgt, leo_tgt)
    w_asr, asr_diag = apply_asr_canonical(X_eo_tgt, leo_tgt, k_sd=5.0, maxdims=0.66)
    w_scfm = apply_standalone_stft_cfm(bundle["m_scfm_fwd"], X_eo_tgt, leo_tgt, device, n_steps=8)

    arms = {
        "Raw_Mismatched": apply_car(X_eo_tgt, leo_tgt),
        "FastICA_EOG": w_ica,
        "ASR": w_asr,
        "Despike_Only": apply_car(s7.apply_short_window_compression(X_eo_tgt, leo_tgt, kappa=1.5), leo_tgt),
        "Base_A_Stationary": synthesize_baseline_A(X_eo_tgt, leo_tgt, dM_zs_cal),
        "1D_CycleGAN": s20b.apply_cyclegan_patched(bundle["G_eo2ec"], bundle["gan_scale"], X_eo_tgt, leo_tgt, device),
        "VQ_VAE": apply_vqvae_editor(bundle["vq_model"], bundle["vq_scale"], X_eo_tgt, leo_tgt, 1, device),
        "Standalone_CFM": w_scfm,
        "WaveEdit_ZS": w_zs,
        "WaveEdit_B2": w_b2,
        "WaveEdit_Plus_CFM": w_we_cfm,
    }
    diags = {"fastica": ica_diag, "asr": asr_diag, "vqvae_codebook_perplexity": bundle["vq_perplexity"]}
    return arms, diags


def synthesize_all_ec2eo_arms(
    X_ec_tgt: np.ndarray, lec_tgt: np.ndarray, bundle: Dict[str, Any], device: torch.device
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Generate all 10 waveform-level arms for reverse EC -> EO evaluation (including Standalone_CFM)."""
    N = X_ec_tgt.shape[0]
    M_ec = s7.compute_mean_log_stft_45(X_ec_tgt, lec_tgt)
    M_ec_inv = (M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)).reshape(N, 720)
    dM_rev = s7.predict_ridge(bundle["m_eq_rev"], M_ec_inv).reshape(N, 16, 45)
    X_ap2_zs = s12.synthesize_Aprime_2_rev(X_ec_tgt, lec_tgt, dM_rev)
    w_zs = s7.apply_deepfilternet(bundle["m_rev"], X_ap2_zs, lec_tgt, device)

    X_inv_g, _ = s12.compute_robust_ec_ood_gate(bundle["M_ec_inv_src"], bundle["c_src"], M_ec_inv)
    dM_b2 = s7.predict_ridge(bundle["m_eq_rev"], X_inv_g).reshape(N, 16, 45)
    w_b2 = s7.apply_deepfilternet(bundle["m_rev"], s12.synthesize_Aprime_2_rev(X_ec_tgt, lec_tgt, dM_b2), lec_tgt, device)

    w_ica, ica_diag = apply_fastica_eog(X_ec_tgt, lec_tgt)
    w_asr, asr_diag = apply_asr_canonical(X_ec_tgt, lec_tgt, k_sd=5.0, maxdims=0.66)
    w_scfm = apply_standalone_stft_cfm(bundle["m_scfm_rev"], X_ec_tgt, lec_tgt, device, n_steps=8)

    arms = {
        "Raw_Mismatched": apply_car(X_ec_tgt, lec_tgt),
        "FastICA_EOG": w_ica,
        "ASR": w_asr,
        "Despike_Only": apply_car(s7.apply_short_window_compression(X_ec_tgt, lec_tgt, kappa=1.5), lec_tgt),
        "Base_A_Stationary": synthesize_baseline_A(X_ec_tgt, lec_tgt, dM_rev),
        "1D_CycleGAN": s20b.apply_cyclegan_patched(bundle["G_ec2eo"], bundle["gan_scale"], X_ec_tgt, lec_tgt, device),
        "VQ_VAE": apply_vqvae_editor(bundle["vq_model"], bundle["vq_scale"], X_ec_tgt, lec_tgt, 0, device),
        "Standalone_CFM": w_scfm,
        "WaveEdit_ZS": w_zs,
        "WaveEdit_B2": w_b2,
    }
    diags = {"fastica": ica_diag, "asr": asr_diag, "vqvae_codebook_perplexity": bundle["vq_perplexity"]}
    return arms, diags


# ===========================================================================
# 8. Task Runner: 5-Fold Binary Classification across ALL 10 Models x 12+Oracle
# ===========================================================================

def eval_5fold_classification_all10(
    X_tgt_oracle: np.ndarray,
    L_tgt_oracle: np.ndarray,
    arms_waves: Dict[str, np.ndarray],
    L_src_eval: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    F_oracle: Dict[str, np.ndarray],
    F_arms: Dict[str, Dict[str, np.ndarray]],
    F_src_dev_tgt: Dict[str, np.ndarray],
    F_src_dev_mis: Dict[str, np.ndarray],
    X_src_dev_tgt: np.ndarray,
    L_src_dev_tgt: np.ndarray,
    X_src_dev_mis: np.ndarray,
    L_src_dev_mis: np.ndarray,
    device: torch.device,
    cnn_epochs: int,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Runs 5-fold CV (GroupKFold if groups is given, else StratifiedKFold) for ALL 10 models:
      - `Oracle_Target`, all waveform arms (`Raw_Mismatched`, `FastICA_EOG`, `ASR`, `Despike_Only`,
        `Base_A_Stationary`, `1D_CycleGAN`, `VQ_VAE`, [`BandGated_CFM`], `WaveEdit_ZS`, `WaveEdit_B2`),
      - `ComBat_Patched` (source-fitted), `Feat_MeanShift` (source-fitted),
      - `Mixed_Retrain` (trained on fold_tr Target + fold_tr Raw_Mismatched pooled!).
    """
    N = len(y)
    if groups is not None:
        splits = list(GroupKFold(n_splits=5).split(np.zeros(N), y, groups))
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(N), y))

    arm_names = ["Oracle_Target", *arms_waves.keys(), "ComBat_Patched", "Feat_MeanShift", "Mixed_Retrain"]
    results: Dict[str, Any] = {}

    # A. 8 Feature Backbones (`welch_165d`, `welch_si85d`, `riemannian_spd` + 5 Frozen FMs)
    for bb in (*TRAD_ML, *FM_NAMES):
        oof_p = {a: np.zeros(N, dtype=np.float64) for a in arm_names}
        cb_params = s20b.fit_combat_patched(F_src_dev_tgt[bb], F_src_dev_mis[bb])
        ms_shift = np.mean(F_src_dev_tgt[bb] - F_src_dev_mis[bb], axis=0)
        F_cb = s20b.apply_combat_patched(F_arms["Raw_Mismatched"][bb], cb_params)
        F_ms = F_arms["Raw_Mismatched"][bb] + ms_shift[None, :]

        for fi, (ti, vi) in enumerate(splits):
            g_tr = groups[ti] if groups is not None else None
            clf_tgt, mu_t, sd_t = fit_binary_logreg_cv(F_oracle[bb][ti], y[ti], seed + fi, groups_tr=g_tr)
            oof_p["Oracle_Target"][vi] = pred_binary_logreg(clf_tgt, mu_t, sd_t, F_oracle[bb][vi])
            for a in arms_waves:
                oof_p[a][vi] = pred_binary_logreg(clf_tgt, mu_t, sd_t, F_arms[a][bb][vi])
            oof_p["ComBat_Patched"][vi] = pred_binary_logreg(clf_tgt, mu_t, sd_t, F_cb[vi])
            oof_p["Feat_MeanShift"][vi] = pred_binary_logreg(clf_tgt, mu_t, sd_t, F_ms[vi])

            # Mixed-protocol retrained upper bound (subject-grouped inner CV so EC/EO copies never split!)
            X_mix = np.concatenate([F_oracle[bb][ti], F_arms["Raw_Mismatched"][bb][ti]], axis=0)
            y_mix = np.concatenate([y[ti], y[ti]], axis=0)
            g_mix = np.concatenate([g_tr, g_tr], axis=0) if g_tr is not None else np.concatenate([np.arange(len(ti)), np.arange(len(ti))], axis=0)
            clf_mix, mu_m, sd_m = fit_binary_logreg_cv(X_mix, y_mix, seed + 100 + fi, groups_tr=g_mix)
            oof_p["Mixed_Retrain"][vi] = pred_binary_logreg(clf_mix, mu_m, sd_m, F_arms["Raw_Mismatched"][bb][vi])

        res_bb = {
            a: {
                "auroc": round(float(roc_auc_score(y, oof_p[a])), 4),
                "brier": round(float(brier_score_loss(y, oof_p[a])), 4),
            }
            for a in arm_names
        }
        vs_comp = {}
        for comp in (*WAVEFORM_COMPETITORS, "ComBat_Patched", "Feat_MeanShift"):
            if comp in oof_p:
                vs_comp[f"WaveEdit_ZS_vs_{comp}"] = paired_boot_clf_auc_brier(y, oof_p["WaveEdit_ZS"], oof_p[comp], n_boot=n_boot, seed=seed, groups=groups)
        results[bb] = {"arms": res_bb, "boot": vs_comp}

    # B. 2 Classic End-to-End 200 Hz CNNs (`EEGNet`, `ShallowConvNet`) — ALL 12+Oracle arms populated!
    for arch in CNNS:
        oof_p = {a: np.zeros(N, dtype=np.float64) for a in arm_names}
        for fi, (ti, vi) in enumerate(splits):
            g_tr = groups[ti] if groups is not None else None
            m_t, sc_t, _, _ = train_eeg_cnn(arch, X_tgt_oracle[ti], L_tgt_oracle[ti], y[ti], "clf", device, epochs=cnn_epochs, seed=seed + fi, groups_tr=g_tr)
            oof_p["Oracle_Target"][vi], _ = infer_eeg_cnn(m_t, sc_t, 0.0, 1.0, X_tgt_oracle[vi], L_tgt_oracle[vi], "clf", device)
            raw_vi_emb = None
            for a, wa in arms_waves.items():
                p_a, e_a = infer_eeg_cnn(m_t, sc_t, 0.0, 1.0, wa[vi], L_src_eval[vi], "clf", device)
                oof_p[a][vi] = p_a
                if a == "Raw_Mismatched":
                    raw_vi_emb = e_a
            # Penultimate embedding ComBat & MeanShift fitted STRICTLY on source cohorts (same mean-logit sigmoid pooling as infer_eeg_cnn!)
            _, e_dev_tgt = infer_eeg_cnn(m_t, sc_t, 0.0, 1.0, X_src_dev_tgt, L_src_dev_tgt, "clf", device)
            _, e_dev_mis = infer_eeg_cnn(m_t, sc_t, 0.0, 1.0, X_src_dev_mis, L_src_dev_mis, "clf", device)
            w_head = m_t.head.weight.detach().cpu().numpy().reshape(-1)
            b_head = float(m_t.head.bias.detach().cpu().numpy().reshape(-1)[0])
            cb_p = s20b.fit_combat_patched(e_dev_tgt, e_dev_mis)
            e_cb = s20b.apply_combat_patched(raw_vi_emb, cb_p)
            e_ms = raw_vi_emb + np.mean(e_dev_tgt - e_dev_mis, axis=0)[None, :]
            oof_p["ComBat_Patched"][vi] = 1.0 / (1.0 + np.exp(-np.clip(e_cb @ w_head + b_head, -30.0, 30.0)))
            oof_p["Feat_MeanShift"][vi] = 1.0 / (1.0 + np.exp(-np.clip(e_ms @ w_head + b_head, -30.0, 30.0)))

            # Mixed-retrained CNN upper bound (subject-grouped early-stopping split!)
            X_mix = np.concatenate([X_tgt_oracle[ti], arms_waves["Raw_Mismatched"][ti]], axis=0)
            L_mix = np.concatenate([L_tgt_oracle[ti], L_src_eval[ti]], axis=0)
            y_mix = np.concatenate([y[ti], y[ti]], axis=0)
            g_mix = np.concatenate([g_tr, g_tr], axis=0) if g_tr is not None else np.concatenate([np.arange(len(ti)), np.arange(len(ti))], axis=0)
            m_m, sc_m, _, _ = train_eeg_cnn(arch, X_mix, L_mix, y_mix, "clf", device, epochs=cnn_epochs, seed=seed + 200 + fi, groups_tr=g_mix)
            oof_p["Mixed_Retrain"][vi], _ = infer_eeg_cnn(m_m, sc_m, 0.0, 1.0, arms_waves["Raw_Mismatched"][vi], L_src_eval[vi], "clf", device)

        res_c = {
            a: {"auroc": round(float(roc_auc_score(y, oof_p[a])), 4), "brier": round(float(brier_score_loss(y, oof_p[a])), 4)}
            for a in arm_names
        }
        vs_comp = {}
        for comp in (*WAVEFORM_COMPETITORS, "ComBat_Patched", "Feat_MeanShift"):
            if comp in oof_p:
                vs_comp[f"WaveEdit_ZS_vs_{comp}"] = paired_boot_clf_auc_brier(y, oof_p["WaveEdit_ZS"], oof_p[comp], n_boot=n_boot, seed=seed, groups=groups)
        results[arch] = {"arms": res_c, "boot": vs_comp}

    return results


# ===========================================================================
# 9. Main Orchestrator
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (~1-2 min) verifying zero shape/NaN errors.")
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto", help="Compute device (use cpu for lightweight smoke checks).")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cpu" if args.device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== Step 24 Stage 1 X=10 x Y=12 x 4-Task SOTA Audit | device={device} | smoke={args.smoke} ===", flush=True)

    ep_8ep = 2 if args.smoke else 8
    ep_gan = 2 if args.smoke else 12
    ep_vq = 2 if args.smoke else 12
    ep_cfm = 2 if args.smoke else 20
    ep_cnn = 4 if args.smoke else 25
    n_boot = 200 if args.smoke else 2000

    # Load all 5 frozen FMs once in strict .eval()
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
        assert not m_fm.training
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    # Load DEV4 & EXT5 + explicit dataset-separation & alignment assertions!
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    pid_dev = d4["anon_person_id"].astype(int)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)

    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    # Strict runtime isolation & alignment guards (M1 / Minor 9)
    assert len(lbl_dev) == len(c_dev), f"dev4_label_code length {len(lbl_dev)} != DEV4 N={len(c_dev)}"
    assert len(set(c_dev.tolist()) & set(c_ext.tolist())) == 0, "Cohort overlap between DEV4 and EXT5!"
    assert "ds004902" not in set(c_dev.tolist()), "ds004902 leaked into DEV4!"
    td_mask_all = c_dev == "tdbrain"
    assert int(np.sum(lbl_dev[td_mask_all] == "ADHD")) > 0 and int(np.sum(lbl_dev[td_mask_all] == "HC")) > 0, "TDBRAIN label misalignment!"

    if args.smoke:
        keep_d = []
        for c in sorted(set(c_dev.tolist())):
            ic = np.where(c_dev == c)[0]
            if c == "tdbrain":
                for g in ("HC", "ADHD"):
                    keep_d.extend(ic[lbl_dev[ic] == g][:18].tolist())
            else:
                keep_d.extend(ic[:20].tolist())
        kd = np.array(sorted(set(keep_d)), dtype=int)
        ke = s7.subset_for_smoke(c_ext, 10)
        c_dev, age_dev, pid_dev, lbl_dev = c_dev[kd], age_dev[kd], pid_dev[kd], lbl_dev[kd]
        X_ec_dev, X_eo_dev, lec_dev, leo_dev = X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext = c_ext[ke], age_ext[ke]
        X_ec_ext, X_eo_ext, lec_ext, leo_ext = X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    print(f"[Data] DEV4 N={len(age_dev)} | EXT5 N={len(age_ext)}", flush=True)

    # Fit SPD Riemannian reference mean strictly on DEV4 EC (raw & trace-normalized)
    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev, lec_dev, shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_dev[i]) for i in range(len(cov_ec_dev))], axis=0).reshape(len(cov_ec_dev), -1)
    cov_ec_dev_n = _trace_norm_covs(cov_ec_dev)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_dev_n[i]) for i in range(len(cov_ec_dev_n))], axis=0).reshape(len(cov_ec_dev_n), -1)

    # -----------------------------------------------------------------------
    # PART 1: Fit Full-DEV4 Waveform Editors -> Evaluate EXT5 (Z6 Age + Z7 ID + Manifold/Neurophys)
    # -----------------------------------------------------------------------
    print("\n[Part 1] Fitting ALL DEV4 source editors (WaveEdit, Standalone_CFM, BandGated_CFM, CycleGAN, VQ-VAE)...", flush=True)
    t1 = time.time()
    bundle_dev4 = fit_all_waveform_editors(
        X_eo_dev, X_ec_dev, leo_dev, lec_dev, c_dev, device,
        ep_8ep=ep_8ep, ep_gan=ep_gan, ep_vq=ep_vq, ep_cfm=ep_cfm, fit_reverse=False,
    )
    print(f"  DEV4 editors fitted in {time.time() - t1:.1f}s (VQ-VAE perplexity={bundle_dev4['vq_perplexity']}).", flush=True)

    print("[Part 1] Synthesizing all 11 waveform arms on EXT5...", flush=True)
    waves_ext, diag_ext = synthesize_all_eo2ec_arms(X_eo_ext, leo_ext, c_ext, bundle_dev4, device, site_split_b2=True)
    print(f"  EXT5 baseline diagnostics: {diag_ext}", flush=True)

    # Encode all 8 feature backbones (3 ML + 5 FMs)
    print("[Part 1] Encoding 8 feature backbones on DEV4 & EXT5...", flush=True)
    F_ec_dev = encode_8_feature_backbones(X_ec_dev, lec_dev, spd_ref_dev, fm_args)
    F_eo_dev = encode_8_feature_backbones(X_eo_dev, leo_dev, spd_ref_dev, fm_args)
    F_ec_ext = encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_arms_ext = {k: encode_8_feature_backbones(w, leo_ext, spd_ref_dev, fm_args) for k, w in waves_ext.items()}

    # Z6_EXT5: Brain Age across ALL 10 Models x 12+Oracle Methods (Strict Zero-Shot WaveEdit_ZS Primary!)
    print("[Part 1] Evaluating Z6_EXT5 Brain Age across all 10 models...", flush=True)
    z6_age: Dict[str, Any] = {}
    z7_id: Dict[str, Any] = {}

    for bb in (*TRAD_ML, *FM_NAMES):
        m_age = s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev, c_dev, equal_cohort=False)
        cb_p = s20b.fit_combat_patched(F_ec_dev[bb], F_eo_dev[bb])
        f_cb = s20b.apply_combat_patched(F_arms_ext["Raw_Mismatched"][bb], cb_p)
        f_ms = F_arms_ext["Raw_Mismatched"][bb] + np.mean(F_ec_dev[bb] - F_eo_dev[bb], axis=0)[None, :]
        m_mix = s7.fit_ridge_loco_cv(
            np.concatenate([F_ec_dev[bb], F_eo_dev[bb]], axis=0),
            np.concatenate([age_dev, age_dev], axis=0),
            np.concatenate([c_dev, c_dev], axis=0),
            equal_cohort=False,
        )
        preds = {
            "Oracle_Target": s7.predict_ridge(m_age, F_ec_ext[bb]),
            **{k: s7.predict_ridge(m_age, F_arms_ext[k][bb]) for k in waves_ext},
            "ComBat_Patched": s7.predict_ridge(m_age, f_cb),
            "Feat_MeanShift": s7.predict_ridge(m_age, f_ms),
            "Mixed_Retrain": s7.predict_ridge(m_mix, F_arms_ext["Raw_Mismatched"][bb]),
        }
        arms_m = {
            k: {
                "mae": round(float(np.mean(np.abs(pv - age_ext))), 4),
                "r": round(float(np.corrcoef(pv, age_ext)[0, 1]), 4) if np.std(pv) > 1e-8 else 0.0,
            }
            for k, pv in preds.items()
        }
        comps = [*WAVEFORM_COMPETITORS, "ComBat_Patched", "Feat_MeanShift"]
        boot_d = {}
        pvals = []
        for comp in comps:
            res_b = paired_boot_diff(np.abs(preds["WaveEdit_ZS"] - age_ext), np.abs(preds[comp] - age_ext), n_boot=n_boot, seed=SEED)
            boot_d[f"WaveEdit_ZS_vs_{comp}"] = res_b
            pvals.append(res_b["p_boot"])
        for comp, qv in zip(comps, bh_fdr(pvals)):
            boot_d[f"WaveEdit_ZS_vs_{comp}"]["q_fdr_within_model"] = qv
        z6_age[bb] = {"arms": arms_m, "boot": boot_d}

        z7_id[bb] = {
            **{k: s7.id_retrieval(F_arms_ext[k][bb], F_ec_ext[bb]) for k in waves_ext},
            "ComBat_Patched": s7.id_retrieval(f_cb, F_ec_ext[bb]),
            "Feat_MeanShift": s7.id_retrieval(f_ms, F_ec_ext[bb]),
        }

    # Classic 200 Hz CNNs (`EEGNet`, `ShallowConvNet`) on Z6_EXT5 & Z7_EXT5
    for arch in CNNS:
        print(f"  Training {arch} on DEV4 EC (and Mixed_Retrain upper bound)...", flush=True)
        m_ec, sc_ec, ym_ec, ys_ec = train_eeg_cnn(arch, X_ec_dev, lec_dev, age_dev, "reg", device, epochs=ep_cnn, seed=SEED)
        p_ec_ext, e_ec_ext = infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, X_ec_ext, lec_ext, "reg", device)
        _, e_ec_dev = infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, X_ec_dev, lec_dev, "reg", device)
        _, e_eo_dev = infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, X_eo_dev, leo_dev, "reg", device)

        preds = {"Oracle_Target": p_ec_ext}
        embs_ext = {}
        for k, w in waves_ext.items():
            pk, ek = infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, w, leo_ext, "reg", device)
            preds[k] = pk
            embs_ext[k] = ek

        w_head = m_ec.head.weight.detach().cpu().numpy().reshape(-1)
        b_head = float(m_ec.head.bias.detach().cpu().numpy().reshape(-1)[0])
        cb_p = s20b.fit_combat_patched(e_ec_dev, e_eo_dev)
        e_cb = s20b.apply_combat_patched(embs_ext["Raw_Mismatched"], cb_p)
        e_ms = embs_ext["Raw_Mismatched"] + np.mean(e_ec_dev - e_eo_dev, axis=0)[None, :]
        preds["ComBat_Patched"] = (e_cb @ w_head + b_head) * ys_ec + ym_ec
        preds["Feat_MeanShift"] = (e_ms @ w_head + b_head) * ys_ec + ym_ec

        # Mixed_Retrain CNN upper bound (subject-grouped early-stopping split!)
        g_mix_dev = np.concatenate([np.arange(len(age_dev)), np.arange(len(age_dev))], axis=0)
        m_mix, sc_m, ym_m, ys_m = train_eeg_cnn(
            arch,
            np.concatenate([X_ec_dev, X_eo_dev], axis=0),
            np.concatenate([lec_dev, leo_dev], axis=0),
            np.concatenate([age_dev, age_dev], axis=0),
            "reg", device, epochs=ep_cnn, seed=SEED + 55, groups_tr=g_mix_dev,
        )
        preds["Mixed_Retrain"], _ = infer_eeg_cnn(m_mix, sc_m, ym_m, ys_m, waves_ext["Raw_Mismatched"], leo_ext, "reg", device)

        arms_m = {
            k: {
                "mae": round(float(np.mean(np.abs(pv - age_ext))), 4),
                "r": round(float(np.corrcoef(pv, age_ext)[0, 1]), 4) if np.std(pv) > 1e-8 else 0.0,
            }
            for k, pv in preds.items()
        }
        comps = [*WAVEFORM_COMPETITORS, "ComBat_Patched", "Feat_MeanShift"]
        boot_d = {}
        pvals = []
        for comp in comps:
            res_b = paired_boot_diff(np.abs(preds["WaveEdit_ZS"] - age_ext), np.abs(preds[comp] - age_ext), n_boot=n_boot, seed=SEED)
            boot_d[f"WaveEdit_ZS_vs_{comp}"] = res_b
            pvals.append(res_b["p_boot"])
        for comp, qv in zip(comps, bh_fdr(pvals)):
            boot_d[f"WaveEdit_ZS_vs_{comp}"]["q_fdr_within_model"] = qv
        z6_age[arch] = {"arms": arms_m, "boot": boot_d}

        z7_id[arch] = {
            **{k: s7.id_retrieval(embs_ext[k], e_ec_ext) for k in waves_ext},
            "ComBat_Patched": s7.id_retrieval(e_cb, e_ec_ext),
            "Feat_MeanShift": s7.id_retrieval(e_ms, e_ec_ext),
        }

    # Global BH-FDR across ALL 10 models x all 10 competitors (100 tests!)
    global_keys, global_p = [], []
    for bb in ALL_10_MODELS:
        for k_b, v_b in z6_age[bb]["boot"].items():
            global_keys.append((bb, k_b))
            global_p.append(v_b["p_boot"])
    for (bb, k_b), qg in zip(global_keys, bh_fdr(global_p)):
        z6_age[bb]["boot"][k_b]["q_fdr_global_100"] = qg

    # Physical & SPD Manifold Audit on EXT5 (N=260, both raw and trace-normalized!)
    print("[Part 1] Running SPD Covariance Manifold Audit & Individual-Level IAF/Peak r on EXT5...", flush=True)
    cov_ec_ext = s14.compute_spd_covariances(X_ec_ext, lec_ext, shrink=0.05)
    log_ec_ext = np.stack([s14._spd_log(cov_ec_ext[i]) for i in range(len(cov_ec_ext))], axis=0).reshape(len(cov_ec_ext), -1)
    d_real_med = float(np.median(np.min(np.sqrt(np.maximum(
        np.sum(log_ec_ext ** 2, axis=1, keepdims=True) + np.sum(log_ref_dev_ec ** 2, axis=1, keepdims=True).T - 2.0 * (log_ec_ext @ log_ref_dev_ec.T), 0.0
    )), axis=1)))
    cov_ec_ext_n = _trace_norm_covs(cov_ec_ext)
    log_ec_ext_n = np.stack([s14._spd_log(cov_ec_ext_n[i]) for i in range(len(cov_ec_ext_n))], axis=0).reshape(len(cov_ec_ext_n), -1)
    d_real_norm_med = float(np.median(np.min(np.sqrt(np.maximum(
        np.sum(log_ec_ext_n ** 2, axis=1, keepdims=True) + np.sum(log_ref_dev_ec_norm ** 2, axis=1, keepdims=True).T - 2.0 * (log_ec_ext_n @ log_ref_dev_ec_norm.T), 0.0
    )), axis=1)))

    manifold_and_indiv = {}
    for k, w in waves_ext.items():
        manifold_and_indiv[k] = {
            "spd_manifold": compute_spd_manifold_audit(w, leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med),
            "individual_neurophys": compute_individual_neurophys_r(w, leo_ext, X_ec_ext, lec_ext),
        }

    # -----------------------------------------------------------------------
    # PART 2: Z2_SLEEP (`ds004902` Sleep Deprivation, Zero-Exposure EC-Required, EO -> EC)
    # -----------------------------------------------------------------------
    print("\n[Part 2] Evaluating Z2_SLEEP (`ds004902` Sleep Deprivation, 0/5 FM exposure, EO -> EC)...", flush=True)
    slp = s13.extract_paired_state_waveforms("ds004902", "NORM_SLEEP", "SLEEP_DEP")
    X_ec_slp, L_ec_slp = slp["X_ec"], slp["L_ec"]
    X_eo_slp, L_eo_slp = slp["X_eo"], slp["L_eo"]
    y_slp, g_slp = slp["y"].astype(int), slp["groups"].astype(int)
    c_slp = np.array(["ds004902"] * len(y_slp))
    waves_slp, diag_slp = synthesize_all_eo2ec_arms(X_eo_slp, L_eo_slp, c_slp, bundle_dev4, device, site_split_b2=False)
    F_ec_slp = encode_8_feature_backbones(X_ec_slp, L_ec_slp, spd_ref_dev, fm_args)
    F_arms_slp = {k: encode_8_feature_backbones(w, L_eo_slp, spd_ref_dev, fm_args) for k, w in waves_slp.items()}
    z2_sleep = eval_5fold_classification_all10(
        X_ec_slp, L_ec_slp, waves_slp, L_eo_slp, y_slp, g_slp,
        F_ec_slp, F_arms_slp, F_ec_dev, F_eo_dev,
        X_ec_dev, lec_dev, X_eo_dev, leo_dev,
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 202,
    )

    # -----------------------------------------------------------------------
    # PART 3: Z4_ADHD_BIDIR (`TDBRAIN ADHD vs HC`, 3-Source LOCO Editor, EO->EC AND EC->EO!)
    # -----------------------------------------------------------------------
    print("\n[Part 3] Fitting 3-Source LOCO Editors (dortmund+lemon+ds007987) for TDBRAIN ADHD Bidirectional...", flush=True)
    m_3src = c_dev != "tdbrain"
    bundle_3src = fit_all_waveform_editors(
        X_eo_dev[m_3src], X_ec_dev[m_3src], leo_dev[m_3src], lec_dev[m_3src], c_dev[m_3src], device,
        ep_8ep=ep_8ep, ep_gan=ep_gan, ep_vq=ep_vq, ep_cfm=ep_cfm, fit_reverse=True,
    )
    cov_3src_ec = s14.compute_spd_covariances(X_ec_dev[m_3src], lec_dev[m_3src], shrink=0.05)
    spd_ref_3src = s14.riemannian_mean(cov_3src_ec)
    F_3src_ec = encode_8_feature_backbones(X_ec_dev[m_3src], lec_dev[m_3src], spd_ref_3src, fm_args)
    F_3src_eo = encode_8_feature_backbones(X_eo_dev[m_3src], leo_dev[m_3src], spd_ref_3src, fm_args)

    m_adhd = (c_dev == "tdbrain") & ((lbl_dev == "ADHD") | (lbl_dev == "HC"))
    X_ec_ad, L_ec_ad = X_ec_dev[m_adhd], lec_dev[m_adhd]
    X_eo_ad, L_eo_ad = X_eo_dev[m_adhd], leo_dev[m_adhd]
    y_ad = (lbl_dev[m_adhd] == "ADHD").astype(int)
    pid_ad = pid_dev[m_adhd]
    n_uniq_ad = int(len(np.unique(pid_ad)))
    g_ad = pid_ad if n_uniq_ad < len(y_ad) else None
    c_ad = np.array(["tdbrain"] * len(y_ad))
    print(f"  TDBRAIN ADHD vs HC: n={len(y_ad)} (unique_persons={n_uniq_ad}, ADHD={int(y_ad.sum())}, HC={int((1-y_ad).sum())})", flush=True)

    # 3A. Forward EO -> EC (Train EC -> Test EO)
    print("  [Part 3A] Evaluating TDBRAIN ADHD Forward (Train EC -> Test EO)...", flush=True)
    waves_ad_fwd, diag_ad_fwd = synthesize_all_eo2ec_arms(X_eo_ad, L_eo_ad, c_ad, bundle_3src, device, site_split_b2=False)
    F_ec_ad = encode_8_feature_backbones(X_ec_ad, L_ec_ad, spd_ref_3src, fm_args)
    F_arms_ad_fwd = {k: encode_8_feature_backbones(w, L_eo_ad, spd_ref_3src, fm_args) for k, w in waves_ad_fwd.items()}
    z4_adhd_fwd = eval_5fold_classification_all10(
        X_ec_ad, L_ec_ad, waves_ad_fwd, L_eo_ad, y_ad, g_ad,
        F_ec_ad, F_arms_ad_fwd, F_3src_ec, F_3src_eo,
        X_ec_dev[m_3src], lec_dev[m_3src], X_eo_dev[m_3src], leo_dev[m_3src],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 301,
    )

    # 3B. Reverse EC -> EO (Train EO -> Test EC)
    print("  [Part 3B] Evaluating TDBRAIN ADHD Reverse (Train EO -> Test EC)...", flush=True)
    waves_ad_rev, diag_ad_rev = synthesize_all_ec2eo_arms(X_ec_ad, L_ec_ad, bundle_3src, device)
    F_eo_ad = encode_8_feature_backbones(X_eo_ad, L_eo_ad, spd_ref_3src, fm_args)
    F_arms_ad_rev = {k: encode_8_feature_backbones(w, L_ec_ad, spd_ref_3src, fm_args) for k, w in waves_ad_rev.items()}
    z4_adhd_rev = eval_5fold_classification_all10(
        X_eo_ad, L_eo_ad, waves_ad_rev, L_ec_ad, y_ad, g_ad,
        F_eo_ad, F_arms_ad_rev, F_3src_eo, F_3src_ec,
        X_eo_dev[m_3src], leo_dev[m_3src], X_ec_dev[m_3src], lec_dev[m_3src],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 302,
    )

    # -----------------------------------------------------------------------
    # PART 4: Automated Pre-Registered SOTA Go/No-Go Scorecard (STRICT Single-Subject WaveEdit_ZS!)
    # -----------------------------------------------------------------------
    n_waveedit_zs_rank1_z6 = 0
    n_waveedit_zs_fdr_sig_vs_raw_z6 = 0
    z6_leaderboard = {}
    for bb in ALL_10_MODELS:
        arms = z6_age[bb]["arms"]
        # Strict single-subject parity pool: ONLY WaveEdit_ZS vs 8 independent zero-shot competitors!
        pool_zs = {k: arms[k]["mae"] for k in (*WAVEFORM_COMPETITORS, "WaveEdit_ZS")}
        best_zs_k = min(pool_zs, key=pool_zs.get)
        if best_zs_k == "WaveEdit_ZS":
            n_waveedit_zs_rank1_z6 += 1
        if z6_age[bb]["boot"]["WaveEdit_ZS_vs_Raw_Mismatched"]["q_fdr_global_100"] < 0.05 and arms["WaveEdit_ZS"]["mae"] < arms["Raw_Mismatched"]["mae"]:
            n_waveedit_zs_fdr_sig_vs_raw_z6 += 1
        z6_leaderboard[bb] = {
            "best_zs_waveform_method": best_zs_k,
            "best_zs_mae": pool_zs[best_zs_k],
            "WaveEdit_ZS_mae": arms["WaveEdit_ZS"]["mae"],
            "WaveEdit_B2_mae": arms["WaveEdit_B2"]["mae"],
            "WaveEdit_Plus_CFM_mae": arms["WaveEdit_Plus_CFM"]["mae"],
            "Raw_mae": arms["Raw_Mismatched"]["mae"],
            "FastICA_mae": arms["FastICA_EOG"]["mae"],
            "ASR_mae": arms["ASR"]["mae"],
            "Despike_mae": arms["Despike_Only"]["mae"],
            "Base_A_mae": arms["Base_A_Stationary"]["mae"],
            "CycleGAN_mae": arms["1D_CycleGAN"]["mae"],
            "VQ_VAE_mae": arms["VQ_VAE"]["mae"],
            "Standalone_CFM_mae": arms["Standalone_CFM"]["mae"],
            "ComBat_mae": arms["ComBat_Patched"]["mae"],
            "Feat_MS_mae": arms["Feat_MeanShift"]["mae"],
            "Mixed_Retrain_mae": arms["Mixed_Retrain"]["mae"],
            "Oracle_EC_mae": arms["Oracle_Target"]["mae"],
        }

    gate_sota_8of10 = n_waveedit_zs_rank1_z6 >= 8
    gate_cnns_pass = all(
        z6_age[c]["arms"]["WaveEdit_ZS"]["mae"] < min(z6_age[c]["arms"][comp]["mae"] for comp in WAVEFORM_COMPETITORS)
        for c in CNNS
    )
    we_spd = manifold_and_indiv["WaveEdit_ZS"]["spd_manifold"]["paired_le_dist_mean"]
    gen_best_spd = min(manifold_and_indiv[g]["spd_manifold"]["paired_le_dist_mean"] for g in ("Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM"))
    we_spd_n = manifold_and_indiv["WaveEdit_ZS"]["spd_manifold"]["paired_le_dist_norm_mean"]
    gen_best_spd_n = min(manifold_and_indiv[g]["spd_manifold"]["paired_le_dist_norm_mean"] for g in ("Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM"))
    gate_manifold_pass = (we_spd <= gen_best_spd) and (we_spd_n <= gen_best_spd_n)

    verdict = {
        "primary_reference_arm": "WaveEdit_ZS (strict single-subject zero-shot parity)",
        "n_waveedit_zs_rank1_on_z6_ext5_of_10": n_waveedit_zs_rank1_z6,
        "n_waveedit_zs_fdr_sig_vs_raw_of_10": n_waveedit_zs_fdr_sig_vs_raw_z6,
        "gate_1_zs_sota_ge_8_of_10": gate_sota_8of10,
        "gate_2_zs_classic_cnns_pass": gate_cnns_pass,
        "gate_3_zs_spd_manifold_best_of_gen_raw_and_norm": gate_manifold_pass,
        "overall_stage1_pass": bool(gate_sota_8of10 and gate_cnns_pass and gate_manifold_pass),
        "recommended_action": (
            "PASS -> Freeze WaveEdit & proceed to Stage 2 (full 10x12x8 + scaling + osf_f6pw3 confirmation)"
            if (gate_sota_8of10 and gate_cnns_pass and gate_manifold_pass)
            else "TRIGGER WaveEdit-v2 UPGRADE (Spatial-Spectral Mixing + L_SPD / Subject-FiLM) targeting failed gates"
        ),
    }

    payload = {
        "protocol": "step24_xyz_stage1_sota_audit_20261204_opus_remediated",
        "smoke": bool(args.smoke),
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "dimensions": {
            "X_models": list(ALL_10_MODELS),
            "Y_methods": ["Oracle_Target", *waves_ext.keys(), "ComBat_Patched", "Feat_MeanShift", "Mixed_Retrain"],
            "Z_stage1_tasks": ["Z6_EXT5_AGE", "Z7_EXT5_ID", "Z2_SLEEP_EO2EC", "Z4_ADHD_EO2EC", "Z4_ADHD_EC2EO"],
        },
        "baseline_activity_diagnostics": {
            "ext5": diag_ext,
            "z2_sleep": diag_slp,
            "z4_adhd_fwd": diag_ad_fwd,
            "z4_adhd_rev": diag_ad_rev,
            "tdbrain_adhd_unique_persons": n_uniq_ad,
            "tdbrain_adhd_n_rows": int(len(y_ad)),
        },
        "z6_leaderboard_summary": z6_leaderboard,
        "stage1_verdict": verdict,
        "z6_ext5_brain_age_all10": z6_age,
        "z7_ext5_identity_all10": z7_id,
        "ext5_manifold_and_individual_neurophys": manifold_and_indiv,
        "z2_ds004902_sleep_dep_all10": z2_sleep,
        "z4_tdbrain_adhd_eo2ec_all10": z4_adhd_fwd,
        "z4_tdbrain_adhd_ec2eo_all10": z4_adhd_rev,
    }

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RES_DIR / ("step24_xyz_stage1_sota_audit_smoke.json" if args.smoke else "step24_xyz_stage1_sota_audit.json")
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== DONE in {time.time() - t0:.1f}s -> {out_p} ===", flush=True)
    print(f"STAGE 1 VERDICT: {json.dumps(verdict, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
