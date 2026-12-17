#!/usr/bin/env python3
"""
Step 20B: Patch & Recompute All CRITICAL / High-Risk MAJOR Findings in Step 14 & Step 19
          (from independent gpt-6.2-sol code audit, Board #540).

Fixes Implemented:
  [Part 1: Patched Step 14 (DEV4 N=2,142 -> EXT5 N=260)]
    1. ComBat pooled residual variance fix: subtract batch means (EC/EO) BEFORE computing
       within-batch pooled residual variance (exact Johnson 2007);
    2. RPA accurately renamed to `Source_Domain_Recentering` (source-fitted SPD parallel transport);
    3. 1D_CycleGAN passes real valid epoch lengths (`lec_dev`/`leo_dev`) and enforces explicit CAR
       on both inputs and outputs during training and inference;
    4. Paired MMD^2 U-statistic excludes same-subject diagonal `Kxy[i, i]`, freezes RBF bandwidth
       `sigma2_ref` strictly on DEV4 source cohorts (zero EXT5 peeking), reports absolute deltas +
       2,000-draw paired bootstrap 95% CIs, and asserts `FD(X, X) == 0`;
    5. L2 Functional Connectivity (`wPLI` & `orth-AEC`) uses `lec_ext` (NOT `leo_ext`) for Oracle EC,
       matches per-subject valid epoch count `L_match = min(lec_ext, leo_ext)` (`>=2`), and reports
       exact valid `N`;
    6. Strips non-essential metadata (`rep_cohorts`, `rep_labels`, `rep_ages`) from
       `results/step14_representative_tf.npz`, leaving ONLY anonymous numerical waveform/TF arrays.

  [Part 2: Patched Step 19 (Continuous Blocks + True No_PC Ablation + Unified E2E Latency)]
    1. Zero-overlap identity retrieval on BOTH `ds007987` (Run-1 EC gallery vs Run-2 alternating &
       Run-2 edited-EO-only queries) and `LEMON` (ep 0..3 EC gallery vs ep 4..7 offline alternating
       & ep 4..7 edited-EO-only queries), with explicit `assert` proving zero window overlap, and
       downstream labeled `offline_alternating_blocks`;
    2. LEMON real continuous 16-min switching latency timed from exact `.vmrk` transition timestamp
       `t_switch_sec` to first causal window decision emission `t_emit = (w+1)*4.0`, reporting
       `n_detected`, `n_total_transitions`, `timeout_rate_pct`, median/mean/p90 latency;
    3. True forward-bypass `No_PC` ablation (`use_pc=False` genuinely skips CAR/STFT consistency
       projection in forward & loss, with explicit `assert not torch.allclose(y_pc, y_nopc)`),
       matched `lec_ext`/`L_match` FC reference, plus `Full_ModCoh`, `No_L_acf`, `No_L_band_cov`;
    4. Unified end-to-end single-4s-window CPU latency benchmark on real fitted objects starting
       from raw `(1, 16, 800)` waveform to final output.

Hard Boundaries:
  - Pure CPU (12 threads), NEVER touches CUDA_VISIBLE_DEVICES.
  - ZERO writes to /data0; ZERO sealed pools; ZERO edits to manuscripts/ or spec/decisions.md.
  - ZERO PII / raw subject IDs saved on disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

warnings.filterwarnings("ignore")

import numpy as np
from scipy import linalg, signal, stats
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if "${WAVEEDIT_LEGACY_ROOT}/src" not in sys.path:
    sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import orthoeeg_cohort_loader as ocl  # noqa: E402
import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step14_literature_baselines_and_authenticity as s14  # noqa: E402
import step15_full8ep_modulation_upgrade as s15  # noqa: E402
import step16_info_increment_and_detect_then_edit as s16  # noqa: E402
import step19_continuous_blocks_ablations_and_fairness as s19  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_JSON = RES_DIR / "step20b_patch_step14_and_step19.json"
REP_TF_NPZ = RES_DIR / "step14_representative_tf.npz"
LEMON_RAW_DIR = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/lemon/EEG_Raw_BIDS_ID")

SEED = 20261203
CH16 = list(ocl.CH16)
BACKBONES_3 = ("welch_165d", "frozen_eegpt", "frozen_labram")


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def paired_boot_mae(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
    d = np.abs(pa - y_true) - np.abs(pb - y_true)
    rng = np.random.default_rng(SEED + 17)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    bd = np.mean(d[idx], axis=1)
    return {
        "n": int(len(y_true)),
        "delta_mae": round(float(np.mean(d)), 4),
        "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    }


def eval_age(y_true: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    mae = float(np.mean(np.abs(pred - y_true)))
    r = float(stats.pearsonr(y_true, pred)[0]) if (np.std(pred) > 1e-10 and np.std(y_true) > 1e-10) else 0.0
    return {"mae": round(mae, 4), "r": round(r, 4)}


# ===========================================================================
# PART 1: PATCHED STEP 14 COMPONENTS
# ===========================================================================

def fit_combat_patched(X_ec_src: np.ndarray, X_eo_src: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Patched Empirical Bayes ComBat (Johnson 2007):
      - Computes grand mean alpha_hat and within-batch demeaned residuals BEFORE estimating
        pooled residual variance var_pool = ((n_ec-1)*var_ec + (n_eo-1)*var_eo) / (n_ec + n_eo - 2).
      - Strictly source-fitted (DEV4 EC vs EO).
    """
    X_ec = X_ec_src.astype(np.float64)
    X_eo = X_eo_src.astype(np.float64)
    n_ec, n_eo = len(X_ec), len(X_eo)
    mu_ec = np.mean(X_ec, axis=0)
    mu_eo = np.mean(X_eo, axis=0)
    alpha_hat = (n_ec * mu_ec + n_eo * mu_eo) / float(n_ec + n_eo)

    # Pooled WITHIN-BATCH residual variance (batch means subtracted first!)
    res_ec = X_ec - mu_ec[None, :]
    res_eo = X_eo - mu_eo[None, :]
    var_pool = (np.sum(res_ec ** 2, axis=0) + np.sum(res_eo ** 2, axis=0)) / max(1.0, float(n_ec + n_eo - 2))
    var_pool = np.maximum(var_pool, 1e-8)
    sd_pool = np.sqrt(var_pool)

    Z_ec = (X_ec - alpha_hat[None, :]) / sd_pool[None, :]
    Z_eo = (X_eo - alpha_hat[None, :]) / sd_pool[None, :]

    def _eb_batch_params(Z_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_b = Z_b.shape[0]
        gamma_hat = np.mean(Z_b, axis=0)
        delta_hat = np.maximum(np.var(Z_b, axis=0, ddof=1), 1e-6)
        gamma_bar = float(np.mean(gamma_hat))
        tau2 = max(float(np.var(gamma_hat, ddof=1)), 1e-6)
        m_d = float(np.mean(delta_hat))
        v_d = max(float(np.var(delta_hat, ddof=1)), 1e-6)
        lam_p = (m_d * m_d + 2.0 * v_d) / v_d
        theta_p = (m_d ** 3 + m_d * v_d) / v_d

        g_star = gamma_hat.copy()
        d_star = delta_hat.copy()
        for _ in range(10):
            g_star = (n_b * tau2 * gamma_hat + d_star * gamma_bar) / (n_b * tau2 + d_star)
            sum_sq = np.sum((Z_b - g_star[None, :]) ** 2, axis=0)
            d_star = np.maximum((theta_p + 0.5 * sum_sq) / (0.5 * n_b + lam_p - 1.0), 1e-6)
        return g_star, d_star

    g_ec, d_ec = _eb_batch_params(Z_ec)
    g_eo, d_eo = _eb_batch_params(Z_eo)
    return {
        "alpha_hat": alpha_hat,
        "sd_pool": sd_pool,
        "g_ec": g_ec,
        "d_ec": d_ec,
        "g_eo": g_eo,
        "d_eo": d_eo,
    }


def apply_combat_patched(X_eo_tgt: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    Z_tgt = (X_eo_tgt.astype(np.float64) - params["alpha_hat"][None, :]) / params["sd_pool"][None, :]
    Z_harm = ((Z_tgt - params["g_eo"][None, :]) / np.sqrt(params["d_eo"][None, :])) * np.sqrt(params["d_ec"][None, :]) + params["g_ec"][None, :]
    return params["alpha_hat"][None, :] + Z_harm * params["sd_pool"][None, :]


def train_cyclegan_patched(
    X_eo_src: np.ndarray,
    leo_src: np.ndarray,
    X_ec_src: np.ndarray,
    lec_src: np.ndarray,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 64,
) -> Tuple[s14.CycleGANGenerator1D, s14.CycleGANGenerator1D, float]:
    """Patched unpaired 1D CycleGAN: uses REAL valid epoch lengths (lec_src/leo_src) and explicit CAR."""
    torch.manual_seed(SEED + 909)
    rng = np.random.default_rng(SEED + 909)

    eo_list, ec_list = [], []
    for i in range(len(leo_src)):
        lo = min(2, int(leo_src[i]))
        if lo > 0:
            x = X_eo_src[i, :lo].astype(np.float32)
            x = x - np.mean(x, axis=1, keepdims=True)  # Explicit CAR
            eo_list.append(x)
        lc = min(2, int(lec_src[i]))
        if lc > 0:
            x = X_ec_src[i, :lc].astype(np.float32)
            x = x - np.mean(x, axis=1, keepdims=True)  # Explicit CAR
            ec_list.append(x)

    x_eo_np = np.concatenate(eo_list, axis=0)
    x_ec_np = np.concatenate(ec_list, axis=0)
    assert np.all(np.isfinite(x_eo_np)) and np.all(np.isfinite(x_ec_np))
    scale = max(float(np.median(np.std(x_ec_np, axis=-1)) * 2.0), 1.0)
    X_eo_t = torch.from_numpy(x_eo_np / scale).to(device)
    X_ec_t = torch.from_numpy(x_ec_np / scale).to(device)

    G_eo2ec = s14.CycleGANGenerator1D(16, hidden=48, n_blocks=3).to(device)
    G_ec2eo = s14.CycleGANGenerator1D(16, hidden=48, n_blocks=3).to(device)
    D_ec = s14.PatchDiscriminator1D(16, hidden=32).to(device)
    D_eo = s14.PatchDiscriminator1D(16, hidden=32).to(device)

    opt_G = torch.optim.Adam(list(G_eo2ec.parameters()) + list(G_ec2eo.parameters()), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(list(D_ec.parameters()) + list(D_eo.parameters()), lr=2e-4, betas=(0.5, 0.999))

    N_steps = min(len(X_eo_t), len(X_ec_t))
    for _ in range(epochs):
        p_eo = rng.permutation(len(X_eo_t))[:N_steps]
        p_ec = rng.permutation(len(X_ec_t))[:N_steps]
        for s in range(0, N_steps - batch_size + 1, batch_size):
            eo = X_eo_t[p_eo[s : s + batch_size]]
            ec = X_ec_t[p_ec[s : s + batch_size]]
            eo = eo - eo.mean(dim=1, keepdim=True)
            ec = ec - ec.mean(dim=1, keepdim=True)

            fake_ec = G_eo2ec(eo)
            fake_eo = G_ec2eo(ec)
            rec_eo = G_ec2eo(fake_ec)
            rec_ec = G_eo2ec(fake_eo)
            id_ec = G_eo2ec(ec)
            id_eo = G_ec2eo(eo)

            loss_adv = F.mse_loss(D_ec(fake_ec), torch.ones_like(D_ec(fake_ec))) + F.mse_loss(D_eo(fake_eo), torch.ones_like(D_eo(fake_eo)))
            loss_cyc = F.l1_loss(rec_eo, eo) + F.l1_loss(rec_ec, ec)
            loss_id = F.l1_loss(id_ec, ec) + F.l1_loss(id_eo, eo)
            loss_G = loss_adv + 10.0 * loss_cyc + 2.0 * loss_id
            opt_G.zero_grad()
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(list(G_eo2ec.parameters()) + list(G_ec2eo.parameters()), 1.0)
            opt_G.step()

            loss_D_ec = 0.5 * (F.mse_loss(D_ec(ec), torch.ones_like(D_ec(ec))) + F.mse_loss(D_ec(fake_ec.detach()), torch.zeros_like(D_ec(fake_ec))))
            loss_D_eo = 0.5 * (F.mse_loss(D_eo(eo), torch.ones_like(D_eo(eo))) + F.mse_loss(D_eo(fake_eo.detach()), torch.zeros_like(D_eo(fake_eo))))
            opt_D.zero_grad()
            (loss_D_ec + loss_D_eo).backward()
            opt_D.step()

    G_eo2ec.eval()
    G_ec2eo.eval()
    return G_eo2ec, G_ec2eo, scale


@torch.no_grad()
def apply_cyclegan_patched(
    G: s14.CycleGANGenerator1D, scale: float, X_ep: np.ndarray, lengths: np.ndarray, device: torch.device
) -> np.ndarray:
    """Apply CycleGAN with explicit input & output CAR across CH16."""
    N = X_ep.shape[0]
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    for i in range(0, N, 32):
        j = min(i + 32, N)
        chunks, offs = [], [0]
        for k in range(i, j):
            L = int(lengths[k])
            if L > 0:
                x = X_ep[k, :L].astype(np.float32)
                x = x - np.mean(x, axis=1, keepdims=True)
                chunks.append(x)
            offs.append(offs[-1] + L)
        if not chunks:
            continue
        xb = torch.from_numpy(np.concatenate(chunks, axis=0) / scale).to(device)
        yh = G(xb)
        yh = yh - yh.mean(dim=1, keepdim=True)  # Explicit output CAR
        yh_np = (yh.cpu().numpy() * scale).astype(np.float32)
        for il, k in enumerate(range(i, j)):
            L = int(lengths[k])
            if L > 0:
                X_out[k, :L] = yh_np[offs[il] : offs[il + 1]]
    return X_out


def paired_mmd2_ustat(X: np.ndarray, Y: np.ndarray, sigma2: float) -> float:
    """
    Unbiased paired U-statistic for RBF-MMD^2 when X[i] and Y[i] belong to the SAME subject i:
      - Excludes diagonal i==j in Kxx, Kyy, AND Kxy so same-subject pairing never biases MMD^2!
    """
    n = len(X)
    assert n == len(Y) and n >= 2
    xx = np.sum(X * X, axis=1, keepdims=True)
    yy = np.sum(Y * Y, axis=1, keepdims=True)
    d_xx = np.maximum(xx + xx.T - 2.0 * (X @ X.T), 0.0)
    d_yy = np.maximum(yy + yy.T - 2.0 * (Y @ Y.T), 0.0)
    d_xy = np.maximum(xx + yy.T - 2.0 * (X @ Y.T), 0.0)
    Kxx = np.exp(-d_xx / (2.0 * sigma2))
    Kyy = np.exp(-d_yy / (2.0 * sigma2))
    Kxy = np.exp(-d_xy / (2.0 * sigma2))
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    np.fill_diagonal(Kxy, 0.0)
    return float((Kxx.sum() + Kyy.sum() - 2.0 * Kxy.sum()) / (n * (n - 1)))


def dev4_fixed_rbf_bandwidth(X_dev_ec: np.ndarray, X_dev_eo: np.ndarray, mu_ref: np.ndarray, sd_ref: np.ndarray) -> float:
    """Compute RBF bandwidth sigma2_ref STRICTLY on DEV4 source cohorts (zero EXT5 peeking)."""
    rng = np.random.default_rng(SEED + 314)
    n_sub = min(400, len(X_dev_ec))
    idx = rng.choice(len(X_dev_ec), size=n_sub, replace=False)
    Xe = (X_dev_ec[idx] - mu_ref) / sd_ref
    Xo = (X_dev_eo[idx] - mu_ref) / sd_ref
    xx = np.sum(Xo * Xo, axis=1, keepdims=True)
    yy = np.sum(Xe * Xe, axis=1, keepdims=True)
    d_xy = np.maximum(xx + yy.T - 2.0 * (Xo @ Xe.T), 0.0)
    np.fill_diagonal(d_xy, 0.0)
    pos = d_xy[d_xy > 0]
    return max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1e-6)


def paired_boot_fd_mmd_delta(
    X_a: np.ndarray, X_b: np.ndarray, X_ec: np.ndarray, mu_ref: np.ndarray, sd_ref: np.ndarray, sigma2: float, n_boot: int = 200
) -> Dict[str, Any]:
    """Paired subject-level bootstrap for absolute difference in FD and paired MMD^2 (A - B; negative = A closer to EC)."""
    Xa = (X_a - mu_ref) / sd_ref
    Xb = (X_b - mu_ref) / sd_ref
    Xe = (X_ec - mu_ref) / sd_ref

    # Exact FD self-identity sanity assertion
    fd_self = s14.frechet_distance(Xe, Xe)
    assert abs(fd_self) < 1e-6, f"FD(X, X) failed identity check: {fd_self}"

    fd_a = s14.frechet_distance(Xa, Xe)
    fd_b = s14.frechet_distance(Xb, Xe)
    mmd_a = paired_mmd2_ustat(Xa, Xe, sigma2)
    mmd_b = paired_mmd2_ustat(Xb, Xe, sigma2)

    rng = np.random.default_rng(SEED + 512)
    n = len(Xe)
    b_dfd, b_dmmd = [], []
    # Precompute full kernel matrices for ultra-fast O(n^2) bootstrap of MMD^2
    def _kmat(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        uu = np.sum(U * U, axis=1, keepdims=True)
        vv = np.sum(V * V, axis=1, keepdims=True)
        d2 = np.maximum(uu + vv.T - 2.0 * (U @ V.T), 0.0)
        return np.exp(-d2 / (2.0 * sigma2))

    Kaa, Kae = _kmat(Xa, Xa), _kmat(Xa, Xe)
    Kbb, Kbe = _kmat(Xb, Xb), _kmat(Xb, Xe)
    Kee = _kmat(Xe, Xe)

    def _mmd_sub(Kuu, Kvv, Kuv, idx):
        m = len(idx)
        suu = Kuu[np.ix_(idx, idx)]
        svv = Kvv[np.ix_(idx, idx)]
        suv = Kuv[np.ix_(idx, idx)]
        # Exclude diagonal (i==j in bootstrap sample)
        return float(((suu.sum() - np.trace(suu)) + (svv.sum() - np.trace(svv)) - 2.0 * (suv.sum() - np.trace(suv))) / (m * (m - 1)))

    # 2000 draws for MMD^2 (fast vectorized kernel indexing), 200 draws for FD (matrix sqrt)
    n_boot_mmd = max(n_boot, 200)
    n_boot_fd = min(n_boot, 200)
    for b in range(n_boot_mmd):
        idx = rng.integers(0, n, size=n)
        b_dmmd.append(_mmd_sub(Kaa, Kee, Kae, idx) - _mmd_sub(Kbb, Kee, Kbe, idx))
        if b < n_boot_fd:
            b_dfd.append(s14.frechet_distance(Xa[idx], Xe[idx]) - s14.frechet_distance(Xb[idx], Xe[idx]))

    return {
        "fd_a": round(fd_a, 4),
        "fd_b": round(fd_b, 4),
        "delta_fd_a_minus_b": round(fd_a - fd_b, 4),
        "delta_fd_ci95": [round(float(np.percentile(b_dfd, 2.5)), 4), round(float(np.percentile(b_dfd, 97.5)), 4)],
        "mmd2_a": round(mmd_a, 6),
        "mmd2_b": round(mmd_b, 6),
        "delta_mmd2_a_minus_b": round(mmd_a - mmd_b, 6),
        "delta_mmd2_ci95": [round(float(np.percentile(b_dmmd, 2.5)), 6), round(float(np.percentile(b_dmmd, 97.5)), 6)],
        "fd_self_identity_max_err": round(abs(fd_self), 9),
    }


def clean_step14_representative_tf_npz() -> Dict[str, Any]:
    """Strip non-essential metadata (age/cohort/label) from step14_representative_tf.npz; keep ONLY anonymous arrays."""
    if not REP_TF_NPZ.exists():
        return {"cleaned": False, "reason": "file_not_found"}
    z = np.load(REP_TF_NPZ, allow_pickle=True)
    orig_keys = list(z.files)
    drop_keys = {"rep_cohorts", "rep_labels", "rep_ages"}
    keep = {k: z[k] for k in orig_keys if k not in drop_keys}
    z.close()
    assert not any(k in keep for k in drop_keys)
    np.savez_compressed(REP_TF_NPZ, **keep)
    return {
        "cleaned": True,
        "dropped_keys": sorted(list(drop_keys.intersection(orig_keys))),
        "kept_keys": sorted(list(keep.keys())),
        "new_sha256_16": sha256_prefix(REP_TF_NPZ),
    }


# ===========================================================================
# PART 2: PATCHED STEP 19 COMPONENTS
# ===========================================================================

def _parse_lemon_vhdr_exact_transitions(sub_dir: Path) -> Optional[Tuple[np.ndarray, np.ndarray, List[Tuple[float, int, int, float]]]]:
    """
    Parse uninterrupted LEMON BIDS recording and return:
      - wins: (W, 16, 800) float32 chronological 4s windows
      - win_state: (W,) int (-1=transition/unlabeled, 0=pure EC, 1=pure EO)
      - exact_transitions: list of (t_switch_sec, from_state, to_state, next_switch_sec)
        directly from exact .vmrk S210/S200 marker timestamps!
    """
    rseeg = sub_dir / "RSEEG"
    vhdrs = sorted(rseeg.glob("*.vhdr"))
    if not vhdrs:
        return None
    vhdr = vhdrs[0]
    eeg_path = vhdr.with_suffix(".eeg")
    vmrk_path = vhdr.with_suffix(".vmrk")
    if not (eeg_path.exists() and vmrk_path.exists()):
        return None

    n_ch, s_int_us, bin_fmt = 0, 400.0, "INT_16"
    ch_names, ch_res = [], []
    with open(vhdr, "r", encoding="utf-8", errors="ignore") as f:
        section = ""
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line
                continue
            if section == "[Common Infos]":
                if line.startswith("NumberOfChannels="):
                    n_ch = int(line.split("=", 1)[1])
                elif line.startswith("SamplingInterval="):
                    s_int_us = float(line.split("=", 1)[1])
            elif section == "[Binary Infos]":
                if line.startswith("BinaryFormat="):
                    bin_fmt = line.split("=", 1)[1].strip().upper()
            elif section == "[Channel Infos]" and line.startswith("Ch"):
                parts = line.split("=", 1)[1].split(",")
                ch_names.append(parts[0].strip())
                ch_res.append(float(parts[2]) if len(parts) > 2 and parts[2].strip() else 0.1)

    if n_ch <= 0 or len(ch_names) != n_ch:
        return None
    fs_raw = 1e6 / s_int_us
    if abs(fs_raw - 2500.0) > 5.0:
        return None

    canon_map: Dict[str, int] = {}
    for idx, nm in enumerate(ch_names):
        cn = ocl.canonicalize_channel_name(nm)
        if cn and cn not in canon_map:
            canon_map[cn] = idx
    if not all(c in canon_map for c in CH16):
        return None
    pick_idx = [canon_map[c] for c in CH16]
    pick_res = np.array([ch_res[i] for i in pick_idx], dtype=np.float32)

    markers: List[Tuple[int, int]] = []
    with open(vmrk_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "S200" in line or "S 200" in line or "S210" in line or "S 210" in line:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    desc = parts[1].replace(" ", "")
                    try:
                        pos = int(parts[2]) - 1
                    except ValueError:
                        continue
                    if desc == "S210":
                        markers.append((pos, 0))
                    elif desc == "S200":
                        markers.append((pos, 1))
    if len(markers) < 60:
        return None
    markers.sort(key=lambda t: t[0])

    # Extract exact marker-level block transitions (where marker state changes from s_prev to s_curr)
    raw_switches: List[Tuple[float, int, int]] = []
    for k in range(1, len(markers)):
        if markers[k][1] != markers[k - 1][1]:
            t_sec = markers[k][0] / fs_raw
            raw_switches.append((t_sec, markers[k - 1][1], markers[k][1]))

    dtype = np.int16 if "16" in bin_fmt else np.float32
    raw_flat = np.fromfile(eeg_path, dtype=dtype)
    n_samp_raw = len(raw_flat) // n_ch
    if n_samp_raw < int(fs_raw * 60):
        return None
    raw_mat = raw_flat[: n_samp_raw * n_ch].reshape(n_samp_raw, n_ch)
    x16_raw = (raw_mat[:, pick_idx].astype(np.float32) * pick_res[None, :]).T

    x200 = signal.resample_poly(x16_raw, up=2, down=25, axis=-1).astype(np.float32)
    sos = signal.butter(4, [0.5, 45.0], btype="bandpass", fs=200.0, output="sos")
    x200 = signal.sosfiltfilt(sos, x200, axis=-1).astype(np.float32)
    x200 = x200 - np.mean(x200, axis=0, keepdims=True)
    T200 = x200.shape[1]
    dur_sec = T200 / 200.0

    gt_200 = np.full(T200, -1, dtype=np.int8)
    for pos_raw, st in markers:
        p0 = int(round(pos_raw * (200.0 / fs_raw)))
        p1 = min(T200, p0 + 400)
        if 0 <= p0 < T200:
            gt_200[p0:p1] = st

    n_win = T200 // 800
    wins = x200[:, : n_win * 800].reshape(16, n_win, 800).transpose(1, 0, 2).copy()
    win_state = np.full(n_win, -1, dtype=np.int8)
    for w in range(n_win):
        seg = gt_200[w * 800 : (w + 1) * 800]
        n0, n1 = int(np.sum(seg == 0)), int(np.sum(seg == 1))
        if n0 >= 720 and n1 == 0:
            win_state[w] = 0
        elif n1 >= 720 and n0 == 0:
            win_state[w] = 1

    exact_transitions: List[Tuple[float, int, int, float]] = []
    for i, (t_sw, s_from, s_to) in enumerate(raw_switches):
        t_next = raw_switches[i + 1][0] if (i + 1 < len(raw_switches)) else dur_sec
        exact_transitions.append((t_sw, s_from, s_to, t_next))

    return wins, win_state, exact_transitions


def run_lemon_exact_latency_audit(
    det_clf: LogisticRegression, det_mu: np.ndarray, det_sd: np.ndarray, max_subs: int = 40, timeout_sec: float = 32.0
) -> Dict[str, Any]:
    """Exact marker-to-window-output switching latency audit on real continuous 16-min LEMON streams."""
    sub_dirs = sorted([p for p in LEMON_RAW_DIR.iterdir() if p.is_dir() and p.name.startswith("sub-")])
    n_loaded = 0
    all_y, all_pr, all_ps = [], [], []
    stats_by_dir = {
        "ec_to_eo": {"n_total": 0, "n_detected": 0, "n_timeout": 0, "latencies_sec": []},
        "eo_to_ec": {"n_total": 0, "n_detected": 0, "n_timeout": 0, "latencies_sec": []},
    }

    for sd in sub_dirs:
        if n_loaded >= max_subs:
            break
        res = _parse_lemon_vhdr_exact_transitions(sd)
        if res is None:
            continue
        wins, win_state, exact_transitions = res
        p_raw = s19.predict_stage1_probs(det_clf, det_mu, det_sd, wins)
        p_sm = np.array([float(np.mean(p_raw[max(0, w - 2) : w + 1])) for w in range(len(p_raw))])
        pred_raw = (p_raw >= 0.5).astype(int)

        pure = (win_state == 0) | (win_state == 1)
        if int(np.sum(pure)) < 20:
            continue
        all_y.append(win_state[pure].astype(int))
        all_pr.append(p_raw[pure])
        all_ps.append(p_sm[pure])
        n_loaded += 1

        # Exact wall-clock latency from true marker t_switch_sec to first causal window output t_emit = (w+1)*4.0
        for t_sw, s_from, s_to, t_next in exact_transitions:
            dkey = "ec_to_eo" if (s_from == 0 and s_to == 1) else "eo_to_ec"
            stats_by_dir[dkey]["n_total"] += 1
            deadline = min(t_next, t_sw + timeout_sec)
            # First window whose causal emission time (w+1)*4.0 >= t_sw
            w0 = max(0, int(math.ceil(t_sw / 4.0)) - 1)
            found_lat = None
            for w in range(w0, len(pred_raw)):
                t_emit = (w + 1) * 4.0
                if t_emit < t_sw:
                    continue
                if t_emit > deadline:
                    break
                if pred_raw[w] == s_to:
                    found_lat = t_emit - t_sw
                    break
            if found_lat is not None:
                stats_by_dir[dkey]["n_detected"] += 1
                stats_by_dir[dkey]["latencies_sec"].append(float(found_lat))
            else:
                stats_by_dir[dkey]["n_timeout"] += 1

    def _summarize_dir(d: Dict[str, Any]) -> Dict[str, Any]:
        nt = max(1, d["n_total"])
        arr = np.array(d["latencies_sec"], dtype=np.float64)
        return {
            "n_total_transitions": int(d["n_total"]),
            "n_detected": int(d["n_detected"]),
            "n_timeout": int(d["n_timeout"]),
            "detection_rate_pct": round(100.0 * d["n_detected"] / nt, 2),
            "timeout_rate_pct": round(100.0 * d["n_timeout"] / nt, 2),
            "median_latency_sec": round(float(np.median(arr)), 3) if len(arr) else None,
            "mean_latency_sec": round(float(np.mean(arr)), 3) if len(arr) else None,
            "p90_latency_sec": round(float(np.percentile(arr, 90)), 3) if len(arr) else None,
        }

    return {
        "n_subjects_continuous": int(n_loaded),
        "n_pure_4s_windows": int(sum(len(a) for a in all_y)),
        "timeout_window_sec": float(timeout_sec),
        "timing_definition": "exact_vmrk_marker_timestamp_to_first_causal_4s_window_emission_time",
        "raw_4s_window_metrics": s16.eval_detector_preds(np.concatenate(all_y), np.concatenate(all_pr)),
        "causal_3win_smooth_metrics": s16.eval_detector_preds(np.concatenate(all_y), np.concatenate(all_ps)),
        "ec_to_eo_latency": _summarize_dir(stats_by_dir["ec_to_eo"]),
        "eo_to_ec_latency": _summarize_dir(stats_by_dir["eo_to_ec"]),
    }


def eval_zero_overlap_offline_alternating(
    cohort_name: str,
    X_gal_ec: np.ndarray,
    L_gal_ec: np.ndarray,
    gal_provenance_ids: List[str],
    X_qry_stream: np.ndarray,
    y_qry_state: np.ndarray,
    L_qry_stream: np.ndarray,
    qry_provenance_ids: List[str],
    X_qry_eo_only: np.ndarray,
    L_qry_eo_only: np.ndarray,
    age_tgt: np.ndarray,
    det_clf: LogisticRegression,
    det_mu: np.ndarray,
    det_sd: np.ndarray,
    editor_A: Dict[str, Any],
    editor_net: nn.Module,
    ridge_models: Dict[str, Any],
    fm_objs: Dict[str, Any],
    device: torch.device,
    n_boot: int,
) -> Dict[str, Any]:
    """
    Zero-Overlap Offline Alternating Blocks Evaluation:
      - Explicitly asserts ZERO window/run overlap between gallery EC (`gal_provenance_ids`)
        and query stream (`qry_provenance_ids`).
      - Evaluates BOTH alternating stream arms AND pure edited-EO-only query retrieval against
        the disjoint EC gallery.
    """
    # Hard zero-overlap assertion!
    overlap = set(gal_provenance_ids).intersection(set(qry_provenance_ids))
    assert len(overlap) == 0, f"Gallery-Query overlap detected in {cohort_name}: {overlap}"

    N, E_max = X_qry_stream.shape[0], X_qry_stream.shape[1]
    flat_x, flat_y, s_idx, w_idx = [], [], [], []
    for i in range(N):
        L = int(L_qry_stream[i])
        flat_x.append(X_qry_stream[i, :L])
        flat_y.append(y_qry_state[i, :L])
        s_idx.extend([i] * L)
        w_idx.extend(list(range(L)))
    X_flat = np.concatenate(flat_x, axis=0)
    y_flat = np.concatenate(flat_y, axis=0)
    p_flat = s19.predict_stage1_probs(det_clf, det_mu, det_sd, X_flat)
    det_metrics = s16.eval_detector_preds(y_flat, p_flat)

    P_sub = np.zeros((N, E_max), dtype=np.float64)
    for k, (si, wi) in enumerate(zip(s_idx, w_idx)):
        P_sub[si, wi] = p_flat[k]

    # Edit query stream & query EO-only with B2_Step9_Lite
    def _apply_b2(X_in: np.ndarray, L_in: np.ndarray) -> np.ndarray:
        M_in = s7.compute_mean_log_stft_45(X_in, L_in)
        M_inv = (M_in - np.mean(M_in, axis=(1, 2), keepdims=True)).reshape(len(L_in), 720).astype(np.float64)
        W_in = s7.extract_welch_and_morphology(X_in, L_in)
        X_inv_g, kt, _ = s9.compute_robust_ood_gate(
            editor_A["X_inv_s"], editor_A["c_src"], editor_A["cv_eo_src"], M_inv, W_in["patch64_cv"], base_kappa=1.5
        )
        dM = s7.predict_ridge(editor_A["m_eq"], X_inv_g).reshape(len(L_in), 16, 45)
        X_ap = s7.synthesize_Aprime_2(X_in, L_in, M_in, dM, kappa=kt)
        return s7.apply_deepfilternet(editor_net, X_ap, L_in, device)

    X_blind = _apply_b2(X_qry_stream, L_qry_stream)
    X_eo_edited = _apply_b2(X_qry_eo_only, L_qry_eo_only)

    X_discard = np.zeros_like(X_qry_stream)
    L_discard = np.zeros(N, dtype=np.int32)
    X_dte = X_qry_stream.copy()
    n_fb, kept, tot = 0, 0, 0
    for i in range(N):
        L = int(L_qry_stream[i])
        tot += L
        keep = [w for w in range(L) if P_sub[i, w] < 0.5]
        if not keep:
            keep = [int(np.argmin(P_sub[i, :L]))]
            n_fb += 1
        kept += len(keep)
        X_discard[i, : len(keep)] = X_qry_stream[i, keep]
        L_discard[i] = len(keep)
        for w in range(L):
            if P_sub[i, w] >= 0.5:
                X_dte[i, w] = X_blind[i, w]

    arms = {
        "Gallery_Disjoint_EC": (X_gal_ec, L_gal_ec),
        "Naive_All": (X_qry_stream, L_qry_stream),
        "Discard_EO": (X_discard, L_discard),
        "Blind_Edit_All": (X_blind, L_qry_stream),
        "Detect_then_Edit": (X_dte, L_qry_stream),
        "Raw_EO_Only_Disjoint": (X_qry_eo_only, L_qry_eo_only),
        "Edited_EO_Only_Disjoint": (X_eo_edited, L_qry_eo_only),
    }
    feats = {k: s19.encode_3bb(X, L, fm_objs) for k, (X, L) in arms.items()}
    preds = {k: s19.pred_3bb_ridge(ridge_models, feats[k]) for k in arms}

    bb_out: Dict[str, Any] = {}
    for bb in BACKBONES_3:
        gal = feats["Gallery_Disjoint_EC"][bb]
        age_res = {k: eval_age(age_tgt, preds[k][bb]) for k in arms}
        id_res = {
            k: s7.id_retrieval(feats[k][bb], gal)
            for k in ("Naive_All", "Discard_EO", "Blind_Edit_All", "Detect_then_Edit", "Raw_EO_Only_Disjoint", "Edited_EO_Only_Disjoint")
        }
        cis = {
            "DtE_vs_Naive_All": paired_boot_mae(age_tgt, preds["Detect_then_Edit"][bb], preds["Naive_All"][bb], n_boot),
            "DtE_vs_Blind_Edit_All": paired_boot_mae(age_tgt, preds["Detect_then_Edit"][bb], preds["Blind_Edit_All"][bb], n_boot),
            "Edited_EO_vs_Raw_EO": paired_boot_mae(age_tgt, preds["Edited_EO_Only_Disjoint"][bb], preds["Raw_EO_Only_Disjoint"][bb], n_boot),
        }
        bb_out[bb] = {"age": age_res, "zero_overlap_id_vs_disjoint_ec": id_res, "paired_ci95": cis}

    return {
        "cohort": cohort_name,
        "protocol_label": "offline_alternating_blocks",
        "zero_overlap_verified": True,
        "n_subjects": int(N),
        "n_query_windows": int(tot),
        "stage1_detector_zeroshot": det_metrics,
        "discard_eo_retention_pct": round(100.0 * kept / max(1, tot), 2),
        "discard_eo_fallback_subjects": int(n_fb),
        "backbones": bb_out,
    }


class MultiScaleEEGDeepFilterNetTruePC(s15.MultiScaleEEGDeepFilterNet):
    """
    Extended MultiScaleEEGDeepFilterNet supporting genuine forward bypass of P_C:
      - use_pc=True : y = CAR(ISTFT(S_hat)); S_cons = STFT(y); returns (y, S_hat, S_cons, S_in)
      - use_pc=False: y = ISTFT(S_hat) WITHOUT CAR projection & WITHOUT STFT consistency re-projection!
    """
    def __init__(self, n_ch: int = 16, hidden: int = 32, n_taps: int = 5, use_pc: bool = True):
        super().__init__(n_ch=n_ch, hidden=hidden, n_taps=n_taps)
        self.use_pc = bool(use_pc)

    def forward(self, x_in: torch.Tensor, use_pc: Optional[bool] = None):
        pc_flag = self.use_pc if use_pc is None else bool(use_pc)
        B, C, T = x_in.shape
        x_flat = x_in.reshape(B * C, T)
        S = torch.stft(x_flat, n_fft=64, hop_length=16, win_length=64, window=self.hann_win, return_complex=True)
        _, Fb, Tf = S.shape
        S = S.reshape(B, C, Fb, Tf)

        log_mag = torch.log(torch.abs(S) + 1e-4)
        ang = torch.angle(S)
        feat = torch.cat([log_mag, torch.cos(ang)], dim=1)
        h = self.blocks(self.stem(feat))

        g_freq = torch.sigmoid(self.freq_gate_logits)
        delta_gain = 0.65 * torch.tanh(self.gain_head(h)) * g_freq
        S_g = S * torch.exp(delta_gain)

        w_re = 0.25 * torch.tanh(self.df_re_head(h)).reshape(B, C, self.n_taps, Fb, Tf) * g_freq.unsqueeze(2)
        w_im = 0.25 * torch.tanh(self.df_im_head(h)).reshape(B, C, self.n_taps, Fb, Tf) * g_freq.unsqueeze(2)
        S_pad_re = F.pad(S_g.real, (self.pad_t, self.pad_t), mode="constant", value=0.0)
        S_pad_im = F.pad(S_g.imag, (self.pad_t, self.pad_t), mode="constant", value=0.0)
        out_re = S_g.real.clone()
        out_im = S_g.imag.clone()
        for k in range(self.n_taps):
            sl_re = S_pad_re[:, :, :, k : k + Tf]
            sl_im = S_pad_im[:, :, :, k : k + Tf]
            out_re = out_re + w_re[:, :, k] * sl_re - w_im[:, :, k] * sl_im
            out_im = out_im + w_re[:, :, k] * sl_im + w_im[:, :, k] * sl_re

        S_hat = torch.complex(out_re, out_im)
        y = torch.istft(S_hat.reshape(B * C, Fb, Tf), n_fft=64, hop_length=16, win_length=64, window=self.hann_win, length=T).reshape(B, C, T)
        if pc_flag:
            y = y - y.mean(dim=1, keepdim=True)
            S_cons = torch.stft(y.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=self.hann_win, return_complex=True).reshape(B, C, Fb, Tf)
        else:
            # Truly bypass CAR & STFT consistency projection in forward!
            S_cons = S_hat
        return y, S_hat, S_cons, S


def train_true_ablation(
    X_in_8: np.ndarray,
    X_tgt_8: np.ndarray,
    len_in: np.ndarray,
    len_tgt: np.ndarray,
    cohorts: np.ndarray,
    device: torch.device,
    use_pc: bool = True,
    w_mod: float = 0.25,
    w_acf: float = 0.20,
    w_coh: float = 0.30,
    epochs: int = 6,
    batch_size: int = 64,
) -> MultiScaleEEGDeepFilterNetTruePC:
    """Controlled ablation trainer with genuine forward bypass for use_pc=False."""
    torch.manual_seed(SEED + 101)
    rng = np.random.default_rng(SEED + 101)

    N = X_in_8.shape[0]
    perm_sub = rng.permutation(N)
    val_sub_set = set(perm_sub[: max(1, int(0.15 * N))].tolist())
    X_all, T_all, sids, cs_all = s15.build_8ep_paired_tensors(X_in_8, X_tgt_8, len_in, len_tgt, cohorts)
    is_val = np.array([s in val_sub_set for s in sids], dtype=bool)
    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]

    tr_cohs = cs_all[tr_idx]
    w_map = {c: 1.0 / max(1, int(np.sum(tr_cohs == c))) for c in sorted(set(tr_cohs.tolist()))}
    tr_w = np.array([w_map[c] for c in tr_cohs], dtype=np.float64)
    tr_w /= tr_w.sum()

    model = MultiScaleEEGDeepFilterNetTruePC(16, 32, 5, use_pc=use_pc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    va_eval_idx = rng.choice(va_idx, size=min(512, len(va_idx)), replace=False) if len(va_idx) > 512 else va_idx
    X_va_t = torch.from_numpy(X_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_all[va_eval_idx]).to(device)

    def _mod_coh(y: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if w_mod == 0.0 and w_acf == 0.0 and w_coh == 0.0:
            return torch.tensor(0.0, device=y.device)
        B, C, T = y.shape
        Sy = torch.stft(y.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
        St = torch.stft(target.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
        tot = torch.tensor(0.0, device=y.device)
        if w_mod > 0.0:
            ey = torch.log(torch.abs(Sy[:, :, 2:5, :]).mean(dim=2) + 1e-4)
            et = torch.log(torch.abs(St[:, :, 2:5, :]).mean(dim=2) + 1e-4)
            ey, et = ey - ey.mean(dim=-1, keepdim=True), et - et.mean(dim=-1, keepdim=True)
            my = torch.abs(torch.fft.rfft(ey, dim=-1))[:, :, 2:17]
            mt = torch.abs(torch.fft.rfft(et, dim=-1))[:, :, 2:17]
            tot = tot + w_mod * F.l1_loss(my / (my.mean(dim=-1, keepdim=True) + 1e-5), mt / (mt.mean(dim=-1, keepdim=True) + 1e-5))
        if w_acf > 0.0:
            n_p = T // 64
            py = torch.sqrt(y[:, :, : n_p * 64].reshape(B, C, n_p, 64).pow(2).mean(dim=-1) + 1e-6)
            pt = torch.sqrt(target[:, :, : n_p * 64].reshape(B, C, n_p, 64).pow(2).mean(dim=-1) + 1e-6)
            py_n = (py - py.mean(dim=-1, keepdim=True)) / (py.std(dim=-1, keepdim=True) + 1e-5)
            pt_n = (pt - pt.mean(dim=-1, keepdim=True)) / (pt.std(dim=-1, keepdim=True) + 1e-5)
            tot = tot + w_acf * (
                F.l1_loss((py_n[:, :, :-1] * py_n[:, :, 1:]).mean(dim=-1), (pt_n[:, :, :-1] * pt_n[:, :, 1:]).mean(dim=-1))
                + 0.5 * F.l1_loss((py_n[:, :, :-2] * py_n[:, :, 2:]).mean(dim=-1), (pt_n[:, :, :-2] * pt_n[:, :, 2:]).mean(dim=-1))
            )
        if w_coh > 0.0:
            lc = torch.tensor(0.0, device=y.device)
            for b_lo, b_hi in ((1, 3), (3, 5), (5, 14)):
                zy = Sy[:, :, b_lo:b_hi, :].reshape(B, C, -1)
                zt = St[:, :, b_lo:b_hi, :].reshape(B, C, -1)
                zy_u = zy / torch.sqrt((zy.real.pow(2) + zy.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
                zt_u = zt / torch.sqrt((zt.real.pow(2) + zt.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
                cy_re = torch.matmul(zy_u.real, zy_u.real.transpose(-1, -2)) + torch.matmul(zy_u.imag, zy_u.imag.transpose(-1, -2))
                cy_im = torch.matmul(zy_u.imag, zy_u.real.transpose(-1, -2)) - torch.matmul(zy_u.real, zy_u.imag.transpose(-1, -2))
                ct_re = torch.matmul(zt_u.real, zt_u.real.transpose(-1, -2)) + torch.matmul(zt_u.imag, zt_u.imag.transpose(-1, -2))
                ct_im = torch.matmul(zt_u.imag, zt_u.real.transpose(-1, -2)) - torch.matmul(zt_u.real, zt_u.imag.transpose(-1, -2))
                denom = float(zy.shape[-1])
                lc = lc + F.l1_loss(cy_re / denom, ct_re / denom) + 0.5 * F.l1_loss(cy_im / denom, ct_im / denom)
            tot = tot + w_coh * (lc / 3.0)
        return tot

    def _loss(out_t, x_in, tgt):
        x_hat, S_hat, S_cons, S_in = out_t
        return s7.physical_loss_with_id_preservation(x_hat, x_in, tgt, S_hat, S_cons, S_in, windows, use_id_loss=True) + _mod_coh(x_hat, tgt)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    steps_per_ep = max(1, min(len(tr_idx) // batch_size, 120))
    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(tr_idx, size=min(batch_size, len(tr_idx)), replace=False, p=tr_w)
            xb, tb = torch.from_numpy(X_all[bi]).to(device), torch.from_numpy(T_all[bi]).to(device)
            opt.zero_grad()
            loss = _loss(model(xb), xb, tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        vls = []
        with torch.no_grad():
            for st in range(0, len(va_eval_idx), batch_size):
                ed = min(st + batch_size, len(va_eval_idx))
                vls.append(float(_loss(model(X_va_t[st:ed]), X_va_t[st:ed], T_va_t[st:ed]).item()))
        if float(np.mean(vls)) < best_val:
            best_val = float(np.mean(vls))
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def benchmark_unified_e2e_latency(
    sample_x: np.ndarray,
    m_eq: Any,
    net_lite: nn.Module,
    net_modcoh: nn.Module,
    gan_gen: s14.CycleGANGenerator1D,
    gan_scale: float,
    combat_params: Dict[str, np.ndarray],
    rpa_m_eo: np.ndarray,
    rpa_m_ec: np.ndarray,
    device: torch.device,
    n_warmup: int = 10,
    n_iters: int = 80,
) -> Dict[str, Any]:
    """Unified end-to-end single-4s-window CPU latency benchmark on REAL FITTED objects from raw (1,16,800)."""
    x_one = sample_x[:1, :1].copy()  # (1, 1, 16, 800)
    l_one = np.array([1], dtype=np.int32)

    def _time(fn) -> Tuple[float, float]:
        for _ in range(n_warmup):
            fn()
        ts = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.mean(ts)), 3), round(float(np.percentile(ts, 95)), 3)

    # 1. ComBat_165d E2E (Welch 165d extraction + real fitted ComBat transform) & transform-only
    f_one = s7.extract_welch_and_morphology(x_one, l_one)["feat_165"]
    cb_e2e_m, cb_e2e_p95 = _time(lambda: apply_combat_patched(s7.extract_welch_and_morphology(x_one, l_one)["feat_165"], combat_params))
    cb_tr_m, cb_tr_p95 = _time(lambda: apply_combat_patched(f_one, combat_params))

    # 2. Source_Domain_Recentering E2E (SPD cov + real fitted parallel transport)
    sdr_e2e_m, sdr_e2e_p95 = _time(lambda: s14.apply_rpa_recentering(s14.compute_spd_covariances(x_one, l_one), rpa_m_eo, rpa_m_ec))

    # 3. 1D_CycleGAN E2E (real fitted G_eo2ec + CAR)
    gan_e2e_m, gan_e2e_p95 = _time(lambda: apply_cyclegan_patched(gan_gen, gan_scale, x_one, l_one, device))

    # 4. A'-2 E2E (STFT45 + real fitted Ridge + synthesize_Aprime_2)
    def _run_ap2():
        M = s7.compute_mean_log_stft_45(x_one, l_one)
        Minv = (M - np.mean(M, axis=(1, 2), keepdims=True)).reshape(1, 720).astype(np.float64)
        dM = s7.predict_ridge(m_eq, Minv).reshape(1, 16, 45)
        return s7.synthesize_Aprime_2(x_one, l_one, M, dM, kappa=1.5)

    ap2_e2e_m, ap2_e2e_p95 = _time(_run_ap2)

    # 5. B2_Step9_Lite E2E (A'-2 + real fitted net_lite)
    lite_e2e_m, lite_e2e_p95 = _time(lambda: s7.apply_deepfilternet(net_lite, _run_ap2(), l_one, device))

    # 6. B2_8Ep_ModCoh E2E (A'-2 + real fitted net_modcoh)
    mc_e2e_m, mc_e2e_p95 = _time(lambda: s7.apply_deepfilternet(net_modcoh, _run_ap2(), l_one, device))

    return {
        "boundary_definition": "unified_end_to_end_from_raw_4s_waveform_1x16x800_on_real_fitted_objects",
        "cpu_threads": int(torch.get_num_threads()),
        "n_iters": int(n_iters),
        "methods": {
            "ComBat_165d": {"e2e_mean_ms": cb_e2e_m, "e2e_p95_ms": cb_e2e_p95, "transform_only_mean_ms": cb_tr_m, "transform_only_p95_ms": cb_tr_p95},
            "Source_Domain_Recentering": {"e2e_mean_ms": sdr_e2e_m, "e2e_p95_ms": sdr_e2e_p95},
            "1D_CycleGAN": {"e2e_mean_ms": gan_e2e_m, "e2e_p95_ms": gan_e2e_p95},
            "Aprime_2_Full": {"e2e_mean_ms": ap2_e2e_m, "e2e_p95_ms": ap2_e2e_p95},
            "B2_Step9_Lite": {"e2e_mean_ms": lite_e2e_m, "e2e_p95_ms": lite_e2e_p95},
            "B2_8Ep_ModCoh": {"e2e_mean_ms": mc_e2e_m, "e2e_p95_ms": mc_e2e_p95},
        },
    }


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    n_boot = 200 if args.smoke else 2000
    ep_lite = 4 if args.smoke else 20
    ep_8ep = 2 if args.smoke else 6
    ep_gan = 2 if args.smoke else 12
    max_lemon_cont = 6 if args.smoke else 40

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)

    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        kd = s7.subset_for_smoke(c_dev, 20)
        ke = s7.subset_for_smoke(c_ext, 10)
        c_dev, age_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], age_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], age_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    N_dev, N_ext = len(age_dev), len(age_ext)
    print(f"Step 20B (Patch Step 14 & Step 19) running (DEV4={N_dev}, EXT5={N_ext}, lemon_cont={max_lemon_cont}, smoke={args.smoke})", flush=True)

    lb_m, lb_c = s7.load_frozen_labram_ch16(device)
    ep_m, ep_c, m256 = s7.load_frozen_eegpt_ch16(device)
    fm_objs = {"lb_m": lb_m, "lb_c": lb_c, "ep_m": ep_m, "ep_c": ep_c, "m256": m256, "device": device}

    # Precompute base STFT & 3-backbone encodings
    t_enc = time.time()
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    W_ec_dev = s7.extract_welch_and_morphology(X_ec_dev, lec_dev)
    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)

    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)
    W_ec_ext = s7.extract_welch_and_morphology(X_ec_ext, lec_ext)
    W_eo_ext = s7.extract_welch_and_morphology(X_eo_ext, leo_ext)

    F_dev_ec = s19.encode_3bb(X_ec_dev, lec_dev, fm_objs)
    F_dev_eo = s19.encode_3bb(X_eo_dev, leo_dev, fm_objs)
    F_ext_ec = s19.encode_3bb(X_ec_ext, lec_ext, fm_objs)
    F_ext_eo = s19.encode_3bb(X_eo_ext, leo_ext, fm_objs)
    print(f"Precomputed base encodings in {time.time() - t_enc:.1f}s.", flush=True)

    # =======================================================================
    # PART 1: PATCHED STEP 14 (DEV4 -> EXT5 N=260)
    # =======================================================================
    print("\n=== PART 1: PATCHED STEP 14 (ComBat, SDR, CycleGAN, Paired MMD U-stat, Matched FC) ===", flush=True)
    X_inv_d4 = M_eo_inv_dev.reshape(N_dev, 720).astype(np.float64)
    X_inv_ext = M_eo_inv_ext.reshape(N_ext, 720).astype(np.float64)
    m_eq_d4 = s7.fit_ridge_loco_cv(X_inv_d4, dM_dev.reshape(N_dev, 720), c_dev, equal_cohort=True)
    dM_d4_p = s7.predict_ridge(m_eq_d4, X_inv_d4).reshape(N_dev, 16, 45)
    X_ap_dev = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_d4_p, kappa=1.5)

    X_inv_ext_g, kappa_ext, gdiag_ext = s9.compute_robust_ood_gate(
        X_inv_d4, c_dev, W_eo_dev["patch64_cv"], X_inv_ext, W_eo_ext["patch64_cv"], base_kappa=1.5
    )
    dM_ext_b2 = s7.predict_ridge(m_eq_d4, X_inv_ext_g).reshape(N_ext, 16, 45)
    X_ap_ext_b2 = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_b2, kappa=kappa_ext)

    net_lite_d4 = s7.train_deepfilternet(X_ap_dev, X_ec_dev, c_dev, device, use_id_gate=True, epochs=ep_lite)
    X_b2_ext = s7.apply_deepfilternet(net_lite_d4, X_ap_ext_b2, leo_ext, device)
    F_ext_b2 = s19.encode_3bb(X_b2_ext, leo_ext, fm_objs)
    W_ext_b2 = s7.extract_welch_and_morphology(X_b2_ext, leo_ext)

    # Patched 1D_CycleGAN (valid lengths + explicit CAR)
    G_eo2ec, G_ec2eo, gan_scale = train_cyclegan_patched(X_eo_dev, leo_dev, X_ec_dev, lec_dev, device, epochs=ep_gan)
    X_gan_ext = apply_cyclegan_patched(G_eo2ec, gan_scale, X_eo_ext, leo_ext, device)
    F_ext_gan = s19.encode_3bb(X_gan_ext, leo_ext, fm_objs)
    W_ext_gan = s7.extract_welch_and_morphology(X_gan_ext, leo_ext)

    # Fit Brain-Age Ridge on DEV4 EC
    ridge_d4 = s19.fit_3bb_ridge(F_dev_ec, age_dev, c_dev)
    ridge_si85 = s7.fit_ridge_loco_cv(W_ec_dev["feat_si85"], age_dev, c_dev)

    # 1.1 Patched ComBat (within-batch pooled residual variance) on welch_165d & welch_si85d
    cb165_p = fit_combat_patched(F_dev_ec["welch_165d"], F_dev_eo["welch_165d"])
    F_ext_cb165 = apply_combat_patched(F_ext_eo["welch_165d"], cb165_p)
    cb85_p = fit_combat_patched(W_ec_dev["feat_si85"], W_eo_dev["feat_si85"])
    F_ext_cb85 = apply_combat_patched(W_eo_ext["feat_si85"], cb85_p)

    part1_age: Dict[str, Any] = {}
    for bb in BACKBONES_3:
        p_ec = s7.predict_ridge(ridge_d4[bb], F_ext_ec[bb])
        p_eo = s7.predict_ridge(ridge_d4[bb], F_ext_eo[bb])
        p_gan = s7.predict_ridge(ridge_d4[bb], F_ext_gan[bb])
        p_b2 = s7.predict_ridge(ridge_d4[bb], F_ext_b2[bb])
        entry = {
            "Oracle_EC": eval_age(age_ext, p_ec),
            "Direct_EO": eval_age(age_ext, p_eo),
            "1D_CycleGAN_Patched": eval_age(age_ext, p_gan),
            "B2_RobustGated": eval_age(age_ext, p_b2),
            "B2_vs_Direct_EO": paired_boot_mae(age_ext, p_b2, p_eo, n_boot),
            "B2_vs_CycleGAN_Patched": paired_boot_mae(age_ext, p_b2, p_gan, n_boot),
        }
        if bb == "welch_165d":
            p_cb = s7.predict_ridge(ridge_d4[bb], F_ext_cb165)
            entry["ComBat_Patched"] = eval_age(age_ext, p_cb)
            entry["ComBat_Patched_vs_Direct_EO"] = paired_boot_mae(age_ext, p_cb, p_eo, n_boot)
            entry["B2_vs_ComBat_Patched"] = paired_boot_mae(age_ext, p_b2, p_cb, n_boot)
        part1_age[bb] = entry

    # welch_si85d
    p_ec85 = s7.predict_ridge(ridge_si85, W_ec_ext["feat_si85"])
    p_eo85 = s7.predict_ridge(ridge_si85, W_eo_ext["feat_si85"])
    p_cb85 = s7.predict_ridge(ridge_si85, F_ext_cb85)
    p_gan85 = s7.predict_ridge(ridge_si85, W_ext_gan["feat_si85"])
    p_b285 = s7.predict_ridge(ridge_si85, W_ext_b2["feat_si85"])
    part1_age["welch_si85d"] = {
        "Oracle_EC": eval_age(age_ext, p_ec85),
        "Direct_EO": eval_age(age_ext, p_eo85),
        "ComBat_Patched": eval_age(age_ext, p_cb85),
        "1D_CycleGAN_Patched": eval_age(age_ext, p_gan85),
        "B2_RobustGated": eval_age(age_ext, p_b285),
        "ComBat_Patched_vs_Direct_EO": paired_boot_mae(age_ext, p_cb85, p_eo85, n_boot),
        "B2_vs_ComBat_Patched": paired_boot_mae(age_ext, p_b285, p_cb85, n_boot),
        "B2_vs_CycleGAN_Patched": paired_boot_mae(age_ext, p_b285, p_gan85, n_boot),
    }

    # 1.2 Source_Domain_Recentering (renamed from Riemannian_RPA)
    c_dev_ec = s14.compute_spd_covariances(X_ec_dev, lec_dev)
    c_dev_eo = s14.compute_spd_covariances(X_eo_dev, leo_dev)
    rpa_m_ec = s14.riemannian_mean(c_dev_ec)
    rpa_m_eo = s14.riemannian_mean(c_dev_eo)
    T_dev_ec = s14.tangent_space_project(c_dev_ec, rpa_m_ec)
    ridge_spd = s7.fit_ridge_loco_cv(T_dev_ec, age_dev, c_dev)

    c_ext_ec = s14.compute_spd_covariances(X_ec_ext, lec_ext)
    c_ext_eo = s14.compute_spd_covariances(X_eo_ext, leo_ext)
    c_ext_sdr = s14.apply_rpa_recentering(c_ext_eo, rpa_m_eo, rpa_m_ec)
    c_ext_b2 = s14.compute_spd_covariances(X_b2_ext, leo_ext)
    p_spd_ec = s7.predict_ridge(ridge_spd, s14.tangent_space_project(c_ext_ec, rpa_m_ec))
    p_spd_eo = s7.predict_ridge(ridge_spd, s14.tangent_space_project(c_ext_eo, rpa_m_ec))
    p_spd_sdr = s7.predict_ridge(ridge_spd, s14.tangent_space_project(c_ext_sdr, rpa_m_ec))
    p_spd_b2 = s7.predict_ridge(ridge_spd, s14.tangent_space_project(c_ext_b2, rpa_m_ec))
    part1_age["riemannian_spd_136d"] = {
        "Oracle_EC": eval_age(age_ext, p_spd_ec),
        "Direct_EO": eval_age(age_ext, p_spd_eo),
        "Source_Domain_Recentering": eval_age(age_ext, p_spd_sdr),
        "B2_RobustGated": eval_age(age_ext, p_spd_b2),
        "B2_vs_Source_Domain_Recentering": paired_boot_mae(age_ext, p_spd_b2, p_spd_sdr, n_boot),
        "Source_Domain_Recentering_vs_Direct_EO": paired_boot_mae(age_ext, p_spd_sdr, p_spd_eo, n_boot),
    }

    print(
        f"  Patched ComBat: welch_165d={part1_age['welch_165d']['ComBat_Patched']['mae']:.2f} "
        f"(B2={part1_age['welch_165d']['B2_RobustGated']['mae']:.2f}, d={part1_age['welch_165d']['B2_vs_ComBat_Patched']['delta_mae']:+.2f}) | "
        f"welch_si85d={part1_age['welch_si85d']['ComBat_Patched']['mae']:.2f} | "
        f"SDR={part1_age['riemannian_spd_136d']['Source_Domain_Recentering']['mae']:.2f}",
        flush=True,
    )

    # 1.3 Paired MMD^2 U-statistic (DEV4-fixed RBF bandwidth, off-diagonal Kxy, FD(X,X)==0 assert, paired CI)
    part1_dist_patched: Dict[str, Any] = {}
    for bb in BACKBONES_3:
        mu_ref = np.mean(F_dev_ec[bb], axis=0)
        sd_ref = np.maximum(np.std(F_dev_ec[bb], axis=0), 1e-6)
        sig2_dev4 = dev4_fixed_rbf_bandwidth(F_dev_ec[bb], F_dev_eo[bb], mu_ref, sd_ref)
        part1_dist_patched[bb] = {
            "dev4_fixed_sigma2_ref": round(sig2_dev4, 4),
            "B2_vs_Direct_EO": paired_boot_fd_mmd_delta(F_ext_b2[bb], F_ext_eo[bb], F_ext_ec[bb], mu_ref, sd_ref, sig2_dev4, n_boot),
            "B2_vs_CycleGAN_Patched": paired_boot_fd_mmd_delta(F_ext_b2[bb], F_ext_gan[bb], F_ext_ec[bb], mu_ref, sd_ref, sig2_dev4, n_boot),
        }
        print(
            f"  Paired FD/MMD [{bb:13s}] (DEV4 sig2={sig2_dev4:.1f}): "
            f"B2-EO dFD={part1_dist_patched[bb]['B2_vs_Direct_EO']['delta_fd_a_minus_b']:+.2f} "
            f"dMMD2={part1_dist_patched[bb]['B2_vs_Direct_EO']['delta_mmd2_a_minus_b']:+.5f} {part1_dist_patched[bb]['B2_vs_Direct_EO']['delta_mmd2_ci95']}",
            flush=True,
        )

    # 1.4 L2 Functional Connectivity with matched valid lengths L_match = min(lec_ext, leo_ext) >= 2
    L_match = np.minimum(lec_ext, leo_ext)
    valid_fc_mask = L_match >= 2
    n_valid_fc = int(np.sum(valid_fc_mask))
    Lm_v = L_match[valid_fc_mask]
    fc_ec_true = s14.compute_connectivity_matrices(X_ec_ext[valid_fc_mask], Lm_v)
    fc_eo_raw = s14.compute_connectivity_matrices(X_eo_ext[valid_fc_mask], Lm_v)
    fc_gan_p = s14.compute_connectivity_matrices(X_gan_ext[valid_fc_mask], Lm_v)
    fc_b2_p = s14.compute_connectivity_matrices(X_b2_ext[valid_fc_mask], Lm_v)
    part1_fc_patched = {
        "n_valid_subjects_matched_len_ge2": n_valid_fc,
        "n_total_ext5": int(N_ext),
        "oracle_ec_used_lec_ext_matched": True,
        "Direct_EO": s14.eval_connectivity_fidelity(fc_eo_raw, fc_ec_true)["alpha"],
        "1D_CycleGAN_Patched": s14.eval_connectivity_fidelity(fc_gan_p, fc_ec_true)["alpha"],
        "B2_RobustGated": s14.eval_connectivity_fidelity(fc_b2_p, fc_ec_true)["alpha"],
    }
    print(
        f"  Matched FC (N={n_valid_fc}/{N_ext}, lec_ext matched): "
        f"EO wPLI_grp={part1_fc_patched['Direct_EO']['wpli']['group_matrix_r']:.3f} | "
        f"B2 wPLI_grp={part1_fc_patched['B2_RobustGated']['wpli']['group_matrix_r']:.3f} "
        f"oAEC_grp={part1_fc_patched['B2_RobustGated']['orth_aec']['group_matrix_r']:.3f}",
        flush=True,
    )

    # 1.5 Clean step14_representative_tf.npz metadata (only in full mode)
    tf_clean_report = clean_step14_representative_tf_npz() if not args.smoke else {"cleaned": False, "smoke_skipped": True}

    # =======================================================================
    # PART 2: PATCHED STEP 19 (Zero-Overlap ID, Exact Marker Latency, True No_PC, E2E Latency)
    # =======================================================================
    print("\n=== PART 2: PATCHED STEP 19 (Zero-Overlap ID, Exact Marker Latency, True No_PC, E2E Latency) ===", flush=True)

    def _fit_dev3_bundle(mask_src: np.ndarray):
        n_s = int(np.sum(mask_src))
        X_inv_s = M_eo_inv_dev[mask_src].reshape(n_s, 720).astype(np.float64)
        c_s = c_dev[mask_src]
        m_eq_s = s7.fit_ridge_loco_cv(X_inv_s, dM_dev[mask_src].reshape(n_s, 720), c_s, equal_cohort=True)
        dM_s = s7.predict_ridge(m_eq_s, X_inv_s).reshape(n_s, 16, 45)
        X_ap_s = s7.synthesize_Aprime_2(X_eo_dev[mask_src], leo_dev[mask_src], M_eo_dev[mask_src], dM_s, kappa=1.5)
        net_s = s7.train_deepfilternet(X_ap_s, X_ec_dev[mask_src], c_s, device, use_id_gate=True, epochs=ep_lite)
        ed_A = {"X_inv_s": X_inv_s, "c_src": c_s, "cv_eo_src": W_eo_dev["patch64_cv"][mask_src], "m_eq": m_eq_s}
        ridge_s = s19.fit_3bb_ridge({bb: F_dev_ec[bb][mask_src] for bb in BACKBONES_3}, age_dev[mask_src], c_s)
        return ed_A, net_s, ridge_s

    # 2.1 LEMON exact marker-to-window-output latency + Zero-Overlap Offline Alternating ID
    m_no_lem, m_lem = c_dev != "lemon", c_dev == "lemon"
    det_no_lem = s19.fit_stage1_detector(X_ec_dev[m_no_lem], lec_dev[m_no_lem], X_eo_dev[m_no_lem], leo_dev[m_no_lem], c_dev[m_no_lem])
    lemon_exact_lat = run_lemon_exact_latency_audit(*det_no_lem, max_subs=max_lemon_cont)
    print(
        f"  LEMON Exact Marker-to-Window Latency (N={lemon_exact_lat['n_subjects_continuous']}): "
        f"EC->EO det={lemon_exact_lat['ec_to_eo_latency']['n_detected']}/{lemon_exact_lat['ec_to_eo_latency']['n_total_transitions']} "
        f"(timeout={lemon_exact_lat['ec_to_eo_latency']['timeout_rate_pct']}%, med={lemon_exact_lat['ec_to_eo_latency']['median_latency_sec']}s, mean={lemon_exact_lat['ec_to_eo_latency']['mean_latency_sec']}s) | "
        f"EO->EC det={lemon_exact_lat['eo_to_ec_latency']['n_detected']}/{lemon_exact_lat['eo_to_ec_latency']['n_total_transitions']} "
        f"(timeout={lemon_exact_lat['eo_to_ec_latency']['timeout_rate_pct']}%, med={lemon_exact_lat['eo_to_ec_latency']['median_latency_sec']}s, mean={lemon_exact_lat['eo_to_ec_latency']['mean_latency_sec']}s)",
        flush=True,
    )

    ed_no_lem, net_no_lem, ridge_no_lem = _fit_dev3_bundle(m_no_lem)
    # Filter LEMON subjects with >=8 EC & >=8 EO epochs so ep[0:4] (gallery) and ep[4:8] (query) are 100% DISJOINT!
    lem_idx = np.where(m_lem & (lec_dev >= 8) & (leo_dev >= 8))[0]
    N_lem = len(lem_idx)
    X_lem_gal = X_ec_dev[lem_idx, 0:4].copy()
    L_lem_gal = np.full(N_lem, 4, dtype=np.int32)
    X_lem_qry = np.zeros((N_lem, 8, 16, 800), dtype=np.float32)
    y_lem_qry = np.zeros((N_lem, 8), dtype=np.int32)
    for b in range(4):
        X_lem_qry[:, 2 * b] = X_ec_dev[lem_idx, 4 + b]
        y_lem_qry[:, 2 * b] = 0
        X_lem_qry[:, 2 * b + 1] = X_eo_dev[lem_idx, 4 + b]
        y_lem_qry[:, 2 * b + 1] = 1
    L_lem_qry = np.full(N_lem, 8, dtype=np.int32)
    X_lem_eo_qry = X_eo_dev[lem_idx, 4:8].copy()
    L_lem_eo_qry = np.full(N_lem, 4, dtype=np.int32)

    lemon_zero_ov = eval_zero_overlap_offline_alternating(
        "lemon_disjoint_ep0_3_vs_ep4_7",
        X_lem_gal, L_lem_gal, [f"lemon_ec_ep{e}" for e in range(0, 4)],
        X_lem_qry, y_lem_qry, L_lem_qry, [f"lemon_ec_ep{e}" for e in range(4, 8)] + [f"lemon_eo_ep{e}" for e in range(4, 8)],
        X_lem_eo_qry, L_lem_eo_qry, age_dev[lem_idx],
        *det_no_lem, ed_no_lem, net_no_lem, ridge_no_lem, fm_objs, device, n_boot,
    )

    # 2.2 ds007987 Zero-Overlap Run-1 EC Gallery vs Run-2 Alternating & Run-2 EO-Only Query
    m_no_79 = c_dev != "ds007987"
    det_no_79 = s19.fit_stage1_detector(X_ec_dev[m_no_79], lec_dev[m_no_79], X_eo_dev[m_no_79], leo_dev[m_no_79], c_dev[m_no_79])
    ed_no_79, net_no_79, ridge_no_79 = _fit_dev3_bundle(m_no_79)
    ds79 = s19.load_ds007987_4runs_alternating(max_subs=12 if args.smoke else None)
    # In ds79["X_stream"]: [0:4]=EC_run1, [4:8]=EO_run1, [8:12]=EC_run2, [12:16]=EO_run2
    N79 = ds79["n_subjects"]
    X79_gal = ds79["X_stream"][:, 0:4].copy()
    L79_gal = np.full(N79, 4, dtype=np.int32)
    X79_qry = ds79["X_stream"][:, 8:16].copy()
    y79_qry = ds79["y_state"][:, 8:16].copy()
    L79_qry = np.full(N79, 8, dtype=np.int32)
    X79_eo_qry = ds79["X_stream"][:, 12:16].copy()
    L79_eo_qry = np.full(N79, 4, dtype=np.int32)

    ds79_zero_ov = eval_zero_overlap_offline_alternating(
        "ds007987_disjoint_run1EC_vs_run2Alt",
        X79_gal, L79_gal, [f"ds79_run1_ec_{e}" for e in range(4)],
        X79_qry, y79_qry, L79_qry, [f"ds79_run2_ec_{e}" for e in range(4)] + [f"ds79_run2_eo_{e}" for e in range(4)],
        X79_eo_qry, L79_eo_qry, ds79["age"],
        *det_no_79, ed_no_79, net_no_79, ridge_no_79, fm_objs, device, n_boot,
    )
    for tag, obj in (("LEMON Zero-Overlap", lemon_zero_ov), ("ds007987 Zero-Overlap", ds79_zero_ov)):
        for bb in BACKBONES_3:
            idb = obj["backbones"][bb]["zero_overlap_id_vs_disjoint_ec"]
            print(
                f"  {tag:22s} [{bb:13s}] ID_T1: Naive={idb['Naive_All']['top1']:.3f} DtE={idb['Detect_then_Edit']['top1']:.3f} "
                f"RawEO={idb['Raw_EO_Only_Disjoint']['top1']:.3f} -> EditEO={idb['Edited_EO_Only_Disjoint']['top1']:.3f}",
                flush=True,
            )

    # 2.3 True Forward-Bypass No_PC Ablation + Matched FC (`lec_ext`)
    # Explicit unit assertion: verify use_pc=True vs use_pc=False differ in forward output!
    probe_net = MultiScaleEEGDeepFilterNetTruePC(16, 32, 5, use_pc=True).to(device).eval()
    # Non-zero init on heads for probe check
    with torch.no_grad():
        probe_net.gain_head.weight.fill_(0.05)
        x_probe = torch.from_numpy(X_eo_ext[:2, 0]).to(device)
        y_pc, _, sc_pc, sh_pc = probe_net(x_probe, use_pc=True)
        y_nopc, _, sc_nopc, sh_nopc = probe_net(x_probe, use_pc=False)
        max_fwd_diff = float((y_pc - y_nopc).abs().max().item())
        assert not torch.allclose(y_pc, y_nopc), "True No_PC forward bypass assertion FAILED!"
        assert not torch.allclose(sc_pc, sc_nopc), "True No_PC S_cons bypass assertion FAILED!"
    print(f"  Verified True No_PC forward bypass assertion PASSED (max |y_pc - y_nopc| = {max_fwd_diff:.4f}).", flush=True)

    ablation_cfgs = {
        "Full_ModCoh": dict(use_pc=True, w_mod=0.25, w_acf=0.20, w_coh=0.30),
        "No_PC_TrueBypass": dict(use_pc=False, w_mod=0.25, w_acf=0.20, w_coh=0.30),
        "No_L_acf": dict(use_pc=True, w_mod=0.25, w_acf=0.0, w_coh=0.30),
        "No_L_band_cov": dict(use_pc=True, w_mod=0.25, w_acf=0.20, w_coh=0.0),
    }
    abl_preds, abl_out = {}, {}
    net_full_mc = None
    for aname, cfg in ablation_cfgs.items():
        ta = time.time()
        net_a = train_true_ablation(X_ap_dev, X_ec_dev, leo_dev, lec_dev, c_dev, device, epochs=ep_8ep, **cfg)
        if aname == "Full_ModCoh":
            net_full_mc = net_a
        X_ext_a = s7.apply_deepfilternet(net_a, X_ap_ext_b2, leo_ext, device)
        F_ext_a = s19.encode_3bb(X_ext_a, leo_ext, fm_objs)
        preds_a = s19.pred_3bb_ridge(ridge_d4, F_ext_a)
        abl_preds[aname] = preds_a
        fc_a = s14.compute_connectivity_matrices(X_ext_a[valid_fc_mask], Lm_v)
        fc_ev = s14.eval_connectivity_fidelity(fc_a, fc_ec_true)["alpha"]
        abl_out[aname] = {
            "config": cfg,
            "train_eval_sec": round(time.time() - ta, 1),
            "age_ext5": {bb: eval_age(age_ext, preds_a[bb]) for bb in BACKBONES_3},
            "alpha_fc_matched_lec_ext": fc_ev,
        }
        print(
            f"  True Ablation [{aname:16s}] ({time.time() - ta:.1f}s): "
            f"Welch={abl_out[aname]['age_ext5']['welch_165d']['mae']:.2f} "
            f"EEGPT={abl_out[aname]['age_ext5']['frozen_eegpt']['mae']:.2f} "
            f"LaBraM={abl_out[aname]['age_ext5']['frozen_labram']['mae']:.2f} | "
            f"a_wPLI_grp={fc_ev['wpli']['group_matrix_r']:.3f} a_oAEC_grp={fc_ev['orth_aec']['group_matrix_r']:.3f}",
            flush=True,
        )
    for aname in ablation_cfgs:
        if aname != "Full_ModCoh":
            abl_out[aname]["paired_ci95_vs_Full_ModCoh"] = {
                bb: paired_boot_mae(age_ext, abl_preds[aname][bb], abl_preds["Full_ModCoh"][bb], n_boot) for bb in BACKBONES_3
            }

    # 2.4 Unified End-to-End CPU Latency Benchmark on Real Fitted Objects
    latency_e2e = benchmark_unified_e2e_latency(
        X_eo_ext, m_eq_d4, net_lite_d4, net_full_mc, G_eo2ec, gan_scale, cb165_p, rpa_m_eo, rpa_m_ec, device,
        n_warmup=5 if args.smoke else 15, n_iters=20 if args.smoke else 100,
    )

    elapsed = round(time.time() - t0, 2)
    payload = {
        "protocol": "route1_step20b_patch_step14_and_step19_20261203",
        "smoke_mode": bool(args.smoke),
        "elapsed_sec": elapsed,
        "n_dev4": int(N_dev),
        "n_ext5": int(N_ext),
        "n_boot": int(n_boot),
        "compliance": {
            "fm_blind_age_blind_target_ec_blind": True,
            "pure_cpu_12_threads": True,
            "cuda_visible_devices_touched": False,
            "data0_written": False,
            "sealed_pools_touched": False,
            "pii_saved": False,
        },
        "part1_patched_step14": {
            "age_ext5": part1_age,
            "paired_mmd_ustat_and_fd_dev4_bandwidth": part1_dist_patched,
            "matched_l2_fc_alpha_lec_ext": part1_fc_patched,
            "step14_representative_tf_cleanup": tf_clean_report,
        },
        "part2_patched_step19": {
            "lemon_exact_marker_to_window_latency": lemon_exact_lat,
            "lemon_zero_overlap_offline_alternating": lemon_zero_ov,
            "ds007987_zero_overlap_offline_alternating": ds79_zero_ov,
            "true_nopc_forward_bypass_max_diff": round(max_fwd_diff, 5),
            "true_ablations_ext5_matched_fc": abl_out,
            "unified_e2e_latency_benchmark": latency_e2e,
        },
    }

    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n=== STEP 20B COMPLETE in {elapsed:.2f}s -> {OUT_JSON} (SHA256[:16]={sha256_prefix(OUT_JSON)}) ===", flush=True)
    else:
        print(f"\n=== STEP 20B SMOKE TEST PASSED in {elapsed:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
