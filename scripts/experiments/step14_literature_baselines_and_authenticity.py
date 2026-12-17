#!/usr/bin/env python3
"""Step 14: Literature Baselines (ComBat, Riemannian RPA, Unpaired 1D CycleGAN) + 5-Layer Target Modality Authenticity.

Evaluates on the exact locked zero-shot split DEV4 (N=2,142) -> EXT5 (N=260, 0% FM pretraining exposure),
100% FM-blind / age-blind / target-EC-blind, pure CPU (12 threads), ZERO GPU/CUDA_VISIBLE_DEVICES touch,
ZERO /data0 writes, ZERO sealed pools, ZERO PII saved.

Part 1 — Literature Baselines (with 2,000-draw person-paired Bootstrap 95% CI):
  - ComBat (Empirical Bayes protocol harmonization on welch_165d & welch_si85d; Jaramillo-Jimenez 2024)
  - Riemannian_RPA (Affine-invariant SPD covariance geometric-mean recentering + tangent-space Ridge; Mellot 2023)
  - Unpaired 1D_CycleGAN (1D-Conv ResNet Generators + PatchGAN Discriminators trained unpaired on DEV4; Lin/Kwon 2022)
  compared head-to-head against Oracle_EC, Direct_EO, Feat_MeanShift, Baseline_A, A'-2, A'+B, B2_RobustGated.

Part 2 — 5-Layer Target Modality Authenticity Certification on EXT5 (N=260):
  - L1 Morphology: Berger O1/O2 dir acc, O1/O2 MAE, IAF MAE, 80D topo_r, median uV RMS err, kurtosis, patch64_CV.
  - L2 Functional Connectivity: 16x16 upper-tri pure-phase wPLI & orthogonalized envelope orth-AEC (theta/alpha/beta)
       Pearson r, Spearman rho, MAE vs Oracle_EC + saves 3 anonymous representative subjects' spectrograms/waveforms
       to results/step14_representative_tf.npz.
  - L3 Independent Modality Turing Test: DEV4-trained independent EC-vs-EO classifiers (Welch_165D, Frozen EEGPT,
       Frozen LaBraM) -> Modality Flip Rate (%), plus Fréchet Distance (FD) & RBF-MMD shrinkage toward Oracle_EC.
  - L4 Individual Fingerprint Fidelity: Welch_165D, Frozen EEGPT, Frozen LaBraM cross-state ID Top-1 / Top-5.
  - L5 Bidirectional Cycle Consistency (EO -> EC -> EO on EXT5): round-trip spectral r, O1/O2 MAE, FM cosine & ID Top-1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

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

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
DEV4_NPZ = RES_DIR / "waveform_4cohort_sub8ep.npz"
EXT5_NPZ = RES_DIR / "waveform_5ext_sub8ep.npz"
OUT_JSON = RES_DIR / "step14_literature_baselines_and_authenticity.json"
OUT_TF_NPZ = RES_DIR / "step14_representative_tf.npz"

SEED = 20261201
O1_O2_IDX = [8, 9]
BACKBONES = ("welch_165d", "welch_si85d", "frozen_eegpt", "frozen_labram")
WAVE_ARMS = ("Direct_EO", "Baseline_A", "1D_CycleGAN", "Aprime_2_Full", "Aprime_plus_B_DeepFilt", "B2_RobustGated")
CONN_BANDS = [("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0)]


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


# ---------------------------------------------------------------------------
# Literature Baseline 1: Empirical Bayes ComBat (Protocol Harmonization)
# ---------------------------------------------------------------------------

def fit_apply_combat_protocol(X_ec_src: np.ndarray, X_eo_src: np.ndarray, X_eo_tgt: np.ndarray) -> np.ndarray:
    """Empirical Bayes ComBat treating protocol (EC vs EO) as batch variable strictly on source cohorts,
    harmonizing zero-shot target EO features into the EC reference batch (Johnson 2007 / Jaramillo-Jimenez 2024).
    """
    X_all = np.vstack([X_ec_src, X_eo_src]).astype(np.float64)
    n_ec, n_eo = len(X_ec_src), len(X_eo_src)
    d = X_all.shape[1]

    alpha_hat = np.mean(X_all, axis=0)
    var_pool = np.maximum(np.var(X_all, axis=0, ddof=1), 1e-8)
    sd_pool = np.sqrt(var_pool)

    Z_ec = (X_ec_src - alpha_hat) / sd_pool
    Z_eo = (X_eo_src - alpha_hat) / sd_pool
    Z_tgt = (X_eo_tgt - alpha_hat) / sd_pool

    def _eb_batch_params(Z_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_b = Z_b.shape[0]
        gamma_hat = np.mean(Z_b, axis=0)
        delta_hat = np.maximum(np.var(Z_b, axis=0, ddof=1), 1e-6)
        # Empirical Bayes prior hyperparameters across features
        gamma_bar = float(np.mean(gamma_hat))
        tau2 = max(float(np.var(gamma_hat, ddof=1)), 1e-6)
        m_d = float(np.mean(delta_hat))
        v_d = max(float(np.var(delta_hat, ddof=1)), 1e-6)
        lam_p = (m_d * m_d + 2.0 * v_d) / v_d
        theta_p = (m_d ** 3 + m_d * v_d) / v_d

        # Iterative EB posterior mode (5 iterations converges to <1e-7)
        g_star = gamma_hat.copy()
        d_star = delta_hat.copy()
        for _ in range(8):
            g_star = (n_b * tau2 * gamma_hat + d_star * gamma_bar) / (n_b * tau2 + d_star)
            sum_sq = np.sum((Z_b - g_star[None, :]) ** 2, axis=0)
            d_star = np.maximum((theta_p + 0.5 * sum_sq) / (0.5 * n_b + lam_p - 1.0), 1e-6)
        return g_star, d_star

    g_ec, d_ec = _eb_batch_params(Z_ec)
    g_eo, d_eo = _eb_batch_params(Z_eo)

    # Map EO -> EC reference batch
    Z_harm = ((Z_tgt - g_eo[None, :]) / np.sqrt(d_eo[None, :])) * np.sqrt(d_ec[None, :]) + g_ec[None, :]
    return alpha_hat[None, :] + Z_harm * sd_pool[None, :]


# ---------------------------------------------------------------------------
# Literature Baseline 2: Riemannian SPD Covariance + RPA Recentering (Mellot 2023)
# ---------------------------------------------------------------------------

def _spd_pow(M: np.ndarray, p: float) -> np.ndarray:
    S = 0.5 * (M + M.T)
    vals, vecs = linalg.eigh(S)
    vals = np.maximum(vals, 1e-7)
    return (vecs * (vals ** p)) @ vecs.T


def _spd_log(M: np.ndarray) -> np.ndarray:
    S = 0.5 * (M + M.T)
    vals, vecs = linalg.eigh(S)
    return (vecs * np.log(np.maximum(vals, 1e-7))) @ vecs.T


def _spd_exp(M: np.ndarray) -> np.ndarray:
    S = 0.5 * (M + M.T)
    vals, vecs = linalg.eigh(S)
    return (vecs * np.exp(np.clip(vals, -20.0, 20.0))) @ vecs.T


def compute_spd_covariances(X_ep: np.ndarray, lengths: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    """Compute regularized 16x16 SPD spatial covariance per subject (CAR epochs, Ledoit-style shrinkage)."""
    N = X_ep.shape[0]
    C = 16
    covs = np.zeros((N, C, C), dtype=np.float64)
    eye = np.eye(C, dtype=np.float64)
    for i in range(N):
        L = int(lengths[i])
        ep = X_ep[i, :L].astype(np.float64)
        ep = ep - np.mean(ep, axis=1, keepdims=True)
        # Concatenate epochs along time -> (16, L*800)
        x = ep.transpose(1, 0, 2).reshape(C, -1)
        x = x - np.mean(x, axis=1, keepdims=True)
        S = (x @ x.T) / max(1, x.shape[1] - 1)
        tr = max(float(np.trace(S)) / C, 1e-6)
        covs[i] = (1.0 - shrink) * S + shrink * tr * eye
    return covs


def riemannian_mean(covs: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """Affine-invariant Karcher/Fréchet mean on SPD(16) manifold."""
    M = np.mean(covs, axis=0)
    for _ in range(n_iter):
        M_ih = _spd_pow(M, -0.5)
        M_h = _spd_pow(M, 0.5)
        J = np.mean([_spd_log(M_ih @ C @ M_ih) for C in covs], axis=0)
        M = M_h @ _spd_exp(J) @ M_h
        if np.linalg.norm(J, ord="fro") < 1e-5:
            break
    return 0.5 * (M + M.T)


def tangent_space_project(covs: np.ndarray, ref_mean: np.ndarray) -> np.ndarray:
    """Project SPD(16) matrices to 136-dim tangent space at ref_mean."""
    R_ih = _spd_pow(ref_mean, -0.5)
    iu = np.triu_indices(16)
    w = np.where(iu[0] == iu[1], 1.0, math.sqrt(2.0))
    out = np.zeros((len(covs), len(iu[0])), dtype=np.float64)
    for i, C in enumerate(covs):
        L_mat = _spd_log(R_ih @ C @ R_ih)
        out[i] = L_mat[iu] * w
    return out


def apply_rpa_recentering(covs_eo: np.ndarray, mean_eo_src: np.ndarray, mean_ec_src: np.ndarray) -> np.ndarray:
    """Affine-invariant RPA parallel recentering from EO source manifold mean to EC source manifold mean."""
    A = _spd_pow(mean_ec_src, 0.5) @ _spd_pow(mean_eo_src, -0.5)
    out = np.empty_like(covs_eo)
    for i, C in enumerate(covs_eo):
        M = A @ C @ A.T
        out[i] = 0.5 * (M + M.T)
    return out


# ---------------------------------------------------------------------------
# Literature Baseline 3: Unpaired 1D CycleGAN (Lin 2022 / Kwon 2022 paradigm)
# ---------------------------------------------------------------------------

class ResBlock1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=5, padding=2),
            nn.InstanceNorm1d(ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(ch, ch, kernel_size=5, padding=2),
            nn.InstanceNorm1d(ch, affine=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class CycleGANGenerator1D(nn.Module):
    def __init__(self, n_ch: int = 16, hidden: int = 48, n_blocks: int = 3):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(n_ch, hidden, kernel_size=7, padding=3),
            nn.InstanceNorm1d(hidden, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm1d(hidden, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res = nn.Sequential(*[ResBlock1D(hidden) for _ in range(n_blocks)])
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm1d(hidden, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden, n_ch, kernel_size=7, padding=3),
        )
        nn.init.normal_(self.dec[-1].weight, std=0.01)
        nn.init.zeros_(self.dec[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dec(self.res(self.enc(x)))
        out = x + h
        return out - out.mean(dim=1, keepdim=True)


class PatchDiscriminator1D(nn.Module):
    def __init__(self, n_ch: int = 16, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, hidden, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, stride=2, padding=2),
            nn.InstanceNorm1d(hidden * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden * 2, hidden * 4, kernel_size=5, stride=2, padding=2),
            nn.InstanceNorm1d(hidden * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden * 4, 1, kernel_size=5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_unpaired_1d_cyclegan(
    X_eo_src: np.ndarray, X_ec_src: np.ndarray, device: torch.device, epochs: int = 12, batch_size: int = 64,
) -> Tuple[CycleGANGenerator1D, CycleGANGenerator1D, float]:
    """Train unpaired 1D CycleGAN strictly on source waveforms (EO & EC shuffled independently; 100% FM/age-blind)."""
    torch.manual_seed(SEED + 909)
    rng = np.random.default_rng(SEED + 909)
    # Use first 2 epochs per source subject for fast, rich unpaired distribution coverage
    x_eo_np = X_eo_src[:, :2].reshape(-1, 16, 800).astype(np.float32)
    x_ec_np = X_ec_src[:, :2].reshape(-1, 16, 800).astype(np.float32)
    scale = float(np.median(np.std(x_ec_np, axis=-1)) * 2.0)
    scale = max(scale, 1.0)
    X_eo_t = torch.from_numpy(x_eo_np / scale).to(device)
    X_ec_t = torch.from_numpy(x_ec_np / scale).to(device)

    G_eo2ec = CycleGANGenerator1D(16, hidden=48, n_blocks=3).to(device)
    G_ec2eo = CycleGANGenerator1D(16, hidden=48, n_blocks=3).to(device)
    D_ec = PatchDiscriminator1D(16, hidden=32).to(device)
    D_eo = PatchDiscriminator1D(16, hidden=32).to(device)

    opt_G = torch.optim.Adam(list(G_eo2ec.parameters()) + list(G_ec2eo.parameters()), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(list(D_ec.parameters()) + list(D_eo.parameters()), lr=2e-4, betas=(0.5, 0.999))

    N = len(X_eo_t)
    for _ in range(epochs):
        p_eo = rng.permutation(N)
        p_ec = rng.permutation(N)  # Strictly UNPAIRED!
        for s in range(0, N - batch_size + 1, batch_size):
            eo = X_eo_t[p_eo[s : s + batch_size]]
            ec = X_ec_t[p_ec[s : s + batch_size]]

            # 1. Generators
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
            opt_G.zero_grad(); loss_G.backward()
            torch.nn.utils.clip_grad_norm_(list(G_eo2ec.parameters()) + list(G_ec2eo.parameters()), 2.0)
            opt_G.step()

            # 2. Discriminators
            d_ec_r = D_ec(ec)
            d_ec_f = D_ec(fake_ec.detach())
            d_eo_r = D_eo(eo)
            d_eo_f = D_eo(fake_eo.detach())
            loss_D = 0.5 * (
                F.mse_loss(d_ec_r, torch.ones_like(d_ec_r)) + F.mse_loss(d_ec_f, torch.zeros_like(d_ec_f))
                + F.mse_loss(d_eo_r, torch.ones_like(d_eo_r)) + F.mse_loss(d_eo_f, torch.zeros_like(d_eo_f))
            )
            opt_D.zero_grad(); loss_D.backward()
            torch.nn.utils.clip_grad_norm_(list(D_ec.parameters()) + list(D_eo.parameters()), 2.0)
            opt_D.step()

    G_eo2ec.eval(); G_ec2eo.eval()
    return G_eo2ec, G_ec2eo, scale


@torch.inference_mode()
def apply_cyclegan(G: nn.Module, scale: float, X_ep: np.ndarray, lengths: np.ndarray, device: torch.device) -> np.ndarray:
    N = X_ep.shape[0]
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    for i in range(0, N, 32):
        j = min(N, i + 32)
        chunks, offs = [], [0]
        for k in range(i, j):
            L = int(lengths[k])
            ep = X_ep[k, :L].astype(np.float32)
            ep = ep - ep.mean(axis=1, keepdims=True)
            chunks.append(ep / scale)
            offs.append(offs[-1] + L)
        xb = torch.from_numpy(np.concatenate(chunks, axis=0)).to(device)
        yh = (G(xb).cpu().numpy() * scale).astype(np.float32)
        for il, k in enumerate(range(i, j)):
            L = int(lengths[k])
            X_out[k, :L] = yh[offs[il] : offs[il + 1]]
    return X_out


# ---------------------------------------------------------------------------
# Layer 2 Authenticity: 16x16 Pure-Phase wPLI & Orthogonalized Envelope orth-AEC
# ---------------------------------------------------------------------------

def compute_connectivity_matrices(X_ep: np.ndarray, lengths: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute 120-edge upper-tri wPLI and orthogonalized AEC (Hipp 2012) per subject for theta/alpha/beta."""
    N = X_ep.shape[0]
    iu = np.triu_indices(16, 1)
    n_edges = len(iu[0])
    win = signal.windows.hann(800, sym=False)
    fft_f = np.fft.rfftfreq(800, d=1.0 / 200.0)
    sos_map = {bn: signal.butter(4, [f0, f1], btype="band", fs=200.0, output="sos") for bn, f0, f1 in CONN_BANDS}
    bin_map = {bn: np.where((fft_f >= f0) & (fft_f < f1))[0] for bn, f0, f1 in CONN_BANDS}

    out = {bn: {"wpli": np.zeros((N, n_edges), dtype=np.float64), "orth_aec": np.zeros((N, n_edges), dtype=np.float64)} for bn, _, _ in CONN_BANDS}

    for i in range(N):
        L = int(lengths[i])
        ep = X_ep[i, :L].astype(np.float64)
        ep = ep - np.mean(ep, axis=1, keepdims=True)
        Xf = np.fft.rfft(ep * win[None, None, :], axis=2)  # (L, 16, F)

        for bn, _, _ in CONN_BANDS:
            # 1. Pure-phase wPLI
            Xb = Xf[:, :, bin_map[bn]]
            Im = np.einsum("ecb,edb->bcde", Xb, np.conj(Xb)).imag
            wp = (np.abs(Im.sum(axis=3)) / (np.abs(Im).sum(axis=3) + 1e-20)).mean(axis=0)
            out[bn]["wpli"][i] = wp[iu]

            # 2. Orthogonalized amplitude envelope correlation (Hipp 2012)
            xb = signal.sosfiltfilt(sos_map[bn], ep, axis=-1)
            Z = signal.hilbert(xb, axis=-1)[:, :, 80:-80]  # (L, 16, 640) trim edges
            # Concatenate across epochs for stable envelope correlation -> (16, L*640)
            Zc = Z.transpose(1, 0, 2).reshape(16, -1)
            mag = np.abs(Zc)
            log_mag = np.log(mag + 1e-8)
            lm_c = log_mag - log_mag.mean(axis=1, keepdims=True)
            lm_n = np.maximum(np.linalg.norm(lm_c, axis=1, keepdims=True), 1e-12)
            unit_conj = np.conj(Zc) / np.maximum(mag, 1e-12)

            aec_mat = np.zeros((16, 16), dtype=np.float64)
            for ci in range(16):
                # Orthogonalize all channels j wrt ci: Im(Z_j * conj(Z_i)/|Z_i|)
                y_orth = np.abs(np.imag(Zc * unit_conj[ci : ci + 1, :]))
                ly = np.log(y_orth + 1e-8)
                ly_c = ly - ly.mean(axis=1, keepdims=True)
                ly_n = np.maximum(np.linalg.norm(ly_c, axis=1), 1e-12)
                r_row = (ly_c @ lm_c[ci]) / (ly_n * lm_n[ci, 0])
                aec_mat[ci, :] = r_row
            aec_sym = 0.5 * (aec_mat + aec_mat.T)
            out[bn]["orth_aec"][i] = aec_sym[iu]
    return out


def eval_connectivity_fidelity(conn_pred: Dict[str, Dict[str, np.ndarray]], conn_true: Dict[str, Dict[str, np.ndarray]]) -> dict[str, Any]:
    res = {}
    for bn, _, _ in CONN_BANDS:
        res[bn] = {}
        for metric in ("wpli", "orth_aec"):
            P, T = conn_pred[bn][metric], conn_true[bn][metric]
            # Per-subject matrix correlation (averaged across subjects) + group-mean matrix correlation + edge MAE
            sub_r = [float(stats.pearsonr(P[i], T[i])[0]) for i in range(len(P)) if np.std(P[i]) > 1e-9 and np.std(T[i]) > 1e-9]
            sub_rho = [float(stats.spearmanr(P[i], T[i])[0]) for i in range(len(P)) if np.std(P[i]) > 1e-9 and np.std(T[i]) > 1e-9]
            grp_r = float(stats.pearsonr(P.mean(axis=0), T.mean(axis=0))[0])
            res[bn][metric] = {
                "subject_mean_r": round(float(np.mean(sub_r)), 4),
                "subject_mean_rho": round(float(np.mean(sub_rho)), 4),
                "group_matrix_r": round(grp_r, 4),
                "edge_mae": round(float(np.mean(np.abs(P - T))), 4),
            }
    return res


# ---------------------------------------------------------------------------
# Layer 3 Authenticity: Fréchet Distance (FD) & Unbiased RBF-MMD
# ---------------------------------------------------------------------------

def frechet_distance(X: np.ndarray, Y: np.ndarray, eps: float = 1e-4) -> float:
    mu_x, mu_y = np.mean(X, axis=0), np.mean(Y, axis=0)
    sx = np.cov(X, rowvar=False) + eps * np.eye(X.shape[1])
    sy = np.cov(Y, rowvar=False) + eps * np.eye(Y.shape[1])
    sxh = _spd_pow(sx, 0.5)
    covmean = _spd_pow(sxh @ sy @ sxh, 0.5)
    fd = float(np.sum((mu_x - mu_y) ** 2) + np.trace(sx + sy - 2.0 * covmean))
    return max(fd, 0.0)


def rbf_mmd2(X: np.ndarray, Y: np.ndarray, sigma2: float | None = None) -> float:
    """Unbiased RBF-MMD^2 with median heuristic bandwidth."""
    n, m = len(X), len(Y)
    xx = np.sum(X * X, axis=1, keepdims=True)
    yy = np.sum(Y * Y, axis=1, keepdims=True)
    d_xx = np.maximum(xx + xx.T - 2.0 * (X @ X.T), 0.0)
    d_yy = np.maximum(yy + yy.T - 2.0 * (Y @ Y.T), 0.0)
    d_xy = np.maximum(xx + yy.T - 2.0 * (X @ Y.T), 0.0)
    if sigma2 is None:
        med = float(np.median(d_xy[d_xy > 0])) if np.any(d_xy > 0) else 1.0
        sigma2 = max(med, 1e-6)
    Kxx = np.exp(-d_xx / (2.0 * sigma2))
    Kyy = np.exp(-d_yy / (2.0 * sigma2))
    Kxy = np.exp(-d_xy / (2.0 * sigma2))
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    return float(Kxx.sum() / (n * (n - 1)) + Kyy.sum() / (m * (m - 1)) - 2.0 * Kxy.mean())


def compute_dist_metrics(X_cand: np.ndarray, X_ec: np.ndarray, mu_ref: np.ndarray, sd_ref: np.ndarray, sigma2_ref: float) -> dict[str, float]:
    Xc = (X_cand - mu_ref) / sd_ref
    Xe = (X_ec - mu_ref) / sd_ref
    return {
        "frechet_distance": round(frechet_distance(Xc, Xe), 4),
        "rbf_mmd2": round(rbf_mmd2(Xc, Xe, sigma2=sigma2_ref), 6),
    }


def paired_boot_mae(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000) -> dict[str, Any]:
    diff = np.abs(pa - y_true) - np.abs(pb - y_true)
    rng = np.random.default_rng(SEED + 714)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    bd = np.mean(diff[idx], axis=1)
    return {
        "delta_mae": round(float(np.mean(diff)), 4),
        "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(12)
    dev_cpu = torch.device("cpu")
    epochs_df = 2 if args.smoke else 20
    epochs_gan = 2 if args.smoke else 12
    n_boot = 200 if args.smoke else 2000

    d4 = np.load(DEV4_NPZ, allow_pickle=True)
    e5 = np.load(EXT5_NPZ, allow_pickle=True)

    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)

    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    lbl_ext = e5["label_code"].astype(str)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        kd = s7.subset_for_smoke(c_dev, 20)
        ke = s7.subset_for_smoke(c_ext, 10)
        c_dev, age_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], age_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext, lbl_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], age_ext[ke], lbl_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    N_dev, N_ext = len(age_dev), len(age_ext)
    print(f"Step 14 (Literature Baselines + 5-Layer Authenticity) running (DEV4={N_dev}, EXT5={N_ext}, smoke={args.smoke})", flush=True)

    lb_m, lb_c = s7.load_frozen_labram_ch16(dev_cpu)
    ep_m, ep_c, m256 = s7.load_frozen_eegpt_ch16(dev_cpu)

    def encode_all(X_ep, lengths):
        wm = s7.extract_welch_and_morphology(X_ep, lengths)
        ze, zl = s7.encode_frozen_fms(X_ep, lengths, lb_m, lb_c, ep_m, ep_c, m256, dev_cpu, max_ep=s7.FM_MAX_EP, batch_size=128)
        return wm, {"welch_165d": wm["feat_165"], "welch_si85d": wm["feat_si85"], "frozen_eegpt": ze, "frozen_labram": zl}

    # 1. Precompute DEV4 & EXT5 baseline features
    t1 = time.time()
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    M_ec_inv_dev = M_ec_dev - np.mean(M_ec_dev, axis=(1, 2), keepdims=True)
    dM_fwd_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    dM_rev_dev = (M_eo_dev - M_ec_dev).astype(np.float64)

    M_ec_ext = s7.compute_mean_log_stft_45(X_ec_ext, lec_ext)
    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)

    W_ec_dev, F_ec_dev = encode_all(X_ec_dev, lec_dev)
    W_eo_dev, F_eo_dev = encode_all(X_eo_dev, leo_dev)
    W_ec_ext, F_ec_ext = encode_all(X_ec_ext, lec_ext)
    W_eo_ext, F_eo_ext = encode_all(X_eo_ext, leo_ext)
    print(f"Precomputed DEV4 & EXT5 base encodings in {time.time() - t1:.1f}s.", flush=True)

    # 2. Fit all forward EO -> EC waveform editors strictly on DEV4 (100% FM-blind / age-blind)
    X_inv_s = M_eo_inv_dev.reshape(N_dev, 720).astype(np.float64)
    X_inv_t = M_eo_inv_ext.reshape(N_ext, 720).astype(np.float64)
    m_eq = s7.fit_ridge_loco_cv(X_inv_s, dM_fwd_dev.reshape(N_dev, 720), c_dev, equal_cohort=True)
    dM_s = s7.predict_ridge(m_eq, X_inv_s).reshape(N_dev, 16, 45)
    dM_t = s7.predict_ridge(m_eq, X_inv_t).reshape(N_ext, 16, 45)

    X_baseA = s9.synthesize_baseline_A(X_eo_ext, leo_ext, dM_t)
    X_ap2_s = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_s, kappa=1.5)
    X_ap2_t = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_t, kappa=1.5)

    print("Training DEV4 A'+B, B1/B2_RobustGated, and Unpaired 1D_CycleGAN...", flush=True)
    m_df_base = s7.train_deepfilternet(X_ap2_s, X_ec_dev, c_dev, dev_cpu, use_id_gate=False, epochs=epochs_df)
    m_df_b1 = s7.train_deepfilternet(X_ap2_s, X_ec_dev, c_dev, dev_cpu, use_id_gate=True, epochs=epochs_df)
    X_apB_t = s7.apply_deepfilternet(m_df_base, X_ap2_t, leo_ext, dev_cpu)

    X_inv_g, kappa_t, gdiag = s9.compute_robust_ood_gate(X_inv_s, c_dev, W_eo_dev["patch64_cv"], X_inv_t, W_eo_ext["patch64_cv"], base_kappa=1.5)
    dM_b2 = s7.predict_ridge(m_eq, X_inv_g).reshape(N_ext, 16, 45)
    X_ap2_b2 = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_b2, kappa=kappa_t)
    X_b2_t = s7.apply_deepfilternet(m_df_b1, X_ap2_b2, leo_ext, dev_cpu)

    G_eo2ec, G_ec2eo, gan_scale = train_unpaired_1d_cyclegan(X_eo_dev, X_ec_dev, dev_cpu, epochs=epochs_gan)
    X_gan_t = apply_cyclegan(G_eo2ec, gan_scale, X_eo_ext, leo_ext, dev_cpu)

    wave_arms_map = {
        "Direct_EO": X_eo_ext,
        "Baseline_A": X_baseA,
        "1D_CycleGAN": X_gan_t,
        "Aprime_2_Full": X_ap2_t,
        "Aprime_plus_B_DeepFilt": X_apB_t,
        "B2_RobustGated": X_b2_t,
    }

    W_ext_arms: Dict[str, Dict[str, np.ndarray]] = {"Direct_EO": W_eo_ext}
    F_ext_arms: Dict[str, Dict[str, np.ndarray]] = {"Direct_EO": F_eo_ext}
    for aname in ("Baseline_A", "1D_CycleGAN", "Aprime_2_Full", "Aprime_plus_B_DeepFilt", "B2_RobustGated"):
        W_ext_arms[aname], F_ext_arms[aname] = encode_all(wave_arms_map[aname], leo_ext)

    # 3. Part 1: Literature Baselines Brain-Age Evaluation on EXT5 (Frozen DEV4 EC Models)
    print("\n=== PART 1: LITERATURE BASELINES (DEV4 -> EXT5 Brain-Age) ===", flush=True)
    age_models = {bb: s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev, c_dev, equal_cohort=False) for bb in BACKBONES}
    src_shifts = {bb: np.mean(F_ec_dev[bb] - F_eo_dev[bb], axis=0) for bb in BACKBONES}

    part1_age: dict[str, Any] = {}
    for bb in BACKBONES:
        m = age_models[bb]
        preds = {
            "Oracle_EC": s7.predict_ridge(m, F_ec_ext[bb]),
            "Direct_EO": s7.predict_ridge(m, F_eo_ext[bb]),
            "Feat_MeanShift": s7.predict_ridge(m, F_eo_ext[bb] + src_shifts[bb]),
        }
        if bb in ("welch_165d", "welch_si85d"):
            F_combat = fit_apply_combat_protocol(F_ec_dev[bb], F_eo_dev[bb], F_eo_ext[bb])
            preds["ComBat"] = s7.predict_ridge(m, F_combat)
        for aname in ("Baseline_A", "1D_CycleGAN", "Aprime_2_Full", "Aprime_plus_B_DeepFilt", "B2_RobustGated"):
            preds[aname] = s7.predict_ridge(m, F_ext_arms[aname][bb])

        p_ec = preds["Oracle_EC"]
        met = {k: s7.eval_age(age_ext, p, p_ec) for k, p in preds.items()}
        boot = {
            "B2_vs_Direct_EO": paired_boot_mae(age_ext, preds["B2_RobustGated"], preds["Direct_EO"], n_boot),
            "B2_vs_Feat_MeanShift": paired_boot_mae(age_ext, preds["B2_RobustGated"], preds["Feat_MeanShift"], n_boot),
            "B2_vs_1D_CycleGAN": paired_boot_mae(age_ext, preds["B2_RobustGated"], preds["1D_CycleGAN"], n_boot),
            "1D_CycleGAN_vs_Direct_EO": paired_boot_mae(age_ext, preds["1D_CycleGAN"], preds["Direct_EO"], n_boot),
        }
        if "ComBat" in preds:
            boot["B2_vs_ComBat"] = paired_boot_mae(age_ext, preds["B2_RobustGated"], preds["ComBat"], n_boot)
            boot["ComBat_vs_Direct_EO"] = paired_boot_mae(age_ext, preds["ComBat"], preds["Direct_EO"], n_boot)
        part1_age[bb] = {"arms": met, "paired_bootstrap_ci95": boot}
        cb_str = f" ComBat={met['ComBat']['mae']:.2f}" if "ComBat" in met else ""
        print(
            f"  [{bb:13s}] EC={met['Oracle_EC']['mae']:.2f} EO={met['Direct_EO']['mae']:.2f} MS={met['Feat_MeanShift']['mae']:.2f}"
            f"{cb_str} CycleGAN={met['1D_CycleGAN']['mae']:.2f} A'2={met['Aprime_2_Full']['mae']:.2f} B2={met['B2_RobustGated']['mae']:.2f} "
            f"(B2 vs GAN: {boot['B2_vs_1D_CycleGAN']['delta_mae']:+.2f} {boot['B2_vs_1D_CycleGAN']['ci95']})",
            flush=True,
        )

    # Literature Baseline 2: Riemannian SPD Covariance + RPA Recentering
    print("  Computing Riemannian SPD covariances & RPA recentering...", flush=True)
    cov_ec_dev = compute_spd_covariances(X_ec_dev, lec_dev)
    cov_eo_dev = compute_spd_covariances(X_eo_dev, leo_dev)
    mean_ec_spd = riemannian_mean(cov_ec_dev)
    mean_eo_spd = riemannian_mean(cov_eo_dev)

    T_ec_dev = tangent_space_project(cov_ec_dev, mean_ec_spd)
    m_riem = s7.fit_ridge_loco_cv(T_ec_dev, age_dev, c_dev, equal_cohort=False)

    cov_ec_ext = compute_spd_covariances(X_ec_ext, lec_ext)
    cov_eo_ext = compute_spd_covariances(X_eo_ext, leo_ext)
    cov_rpa_ext = apply_rpa_recentering(cov_eo_ext, mean_eo_spd, mean_ec_spd)
    cov_gan_ext = compute_spd_covariances(X_gan_t, leo_ext)
    cov_b2_ext = compute_spd_covariances(X_b2_t, leo_ext)

    riem_preds = {
        "Oracle_EC": s7.predict_ridge(m_riem, tangent_space_project(cov_ec_ext, mean_ec_spd)),
        "Direct_EO": s7.predict_ridge(m_riem, tangent_space_project(cov_eo_ext, mean_ec_spd)),
        "Riemannian_RPA": s7.predict_ridge(m_riem, tangent_space_project(cov_rpa_ext, mean_ec_spd)),
        "1D_CycleGAN": s7.predict_ridge(m_riem, tangent_space_project(cov_gan_ext, mean_ec_spd)),
        "B2_RobustGated": s7.predict_ridge(m_riem, tangent_space_project(cov_b2_ext, mean_ec_spd)),
    }
    riem_met = {k: s7.eval_age(age_ext, p, riem_preds["Oracle_EC"]) for k, p in riem_preds.items()}
    riem_boot = {
        "B2_vs_Direct_EO": paired_boot_mae(age_ext, riem_preds["B2_RobustGated"], riem_preds["Direct_EO"], n_boot),
        "B2_vs_Riemannian_RPA": paired_boot_mae(age_ext, riem_preds["B2_RobustGated"], riem_preds["Riemannian_RPA"], n_boot),
        "RPA_vs_Direct_EO": paired_boot_mae(age_ext, riem_preds["Riemannian_RPA"], riem_preds["Direct_EO"], n_boot),
        "B2_vs_1D_CycleGAN": paired_boot_mae(age_ext, riem_preds["B2_RobustGated"], riem_preds["1D_CycleGAN"], n_boot),
    }
    part1_age["riemannian_spd_136d"] = {"arms": riem_met, "paired_bootstrap_ci95": riem_boot}
    print(
        f"  [riemann_136d ] EC={riem_met['Oracle_EC']['mae']:.2f} EO={riem_met['Direct_EO']['mae']:.2f} "
        f"RPA={riem_met['Riemannian_RPA']['mae']:.2f} CycleGAN={riem_met['1D_CycleGAN']['mae']:.2f} B2={riem_met['B2_RobustGated']['mae']:.2f} "
        f"(B2 vs RPA: {riem_boot['B2_vs_Riemannian_RPA']['delta_mae']:+.2f} {riem_boot['B2_vs_Riemannian_RPA']['ci95']})",
        flush=True,
    )

    # 4. Part 2: 5-Layer Target Modality Authenticity Certification on EXT5
    print("\n=== PART 2: 5-LAYER TARGET MODALITY AUTHENTICITY (EXT5 N={}) ===".format(N_ext), flush=True)

    # L1: Morphology
    l1_morph = {
        "Oracle_EC": {
            "kurtosis_mean": round(float(np.mean(W_ec_ext["kurtosis"])), 4),
            "patch64_cv_mean": round(float(np.mean(W_ec_ext["patch64_cv"])), 4),
        }
    }
    for aname in WAVE_ARMS:
        l1_morph[aname] = s7.morph_and_g1(W_ext_arms[aname], W_eo_ext, W_ec_ext)

    # L2: Functional Connectivity (wPLI & orth-AEC) + Representative TF Arrays (3 anonymous subjects)
    print("  Computing L2 Functional Connectivity (wPLI & orth-AEC)...", flush=True)
    conn_ec = compute_connectivity_matrices(X_ec_ext, lec_ext)
    l2_conn = {}
    for aname in WAVE_ARMS:
        conn_a = compute_connectivity_matrices(wave_arms_map[aname], leo_ext)
        l2_conn[aname] = eval_connectivity_fidelity(conn_a, conn_ec)
        print(
            f"    L2 [{aname:22s}] alpha wPLI_r={l2_conn[aname]['alpha']['wpli']['subject_mean_r']:.3f} (grp={l2_conn[aname]['alpha']['wpli']['group_matrix_r']:.3f}) | "
            f"alpha orthAEC_r={l2_conn[aname]['alpha']['orth_aec']['subject_mean_r']:.3f} (grp={l2_conn[aname]['alpha']['orth_aec']['group_matrix_r']:.3f})",
            flush=True,
        )

    # Save 3 anonymous representative subjects (1 young ds007615, 1 older ds007176, 1 PD ds003490)
    rep_idxs = []
    for want_c, want_lbl in [("ds007615", "HC"), ("ds007176", "HC"), ("ds003490", "PARKINSON")]:
        cands = np.where((c_ext == want_c) & (lbl_ext == want_lbl))[0]
        if len(cands) > 0:
            rep_idxs.append(int(cands[0]))
    if len(rep_idxs) < 3:
        rep_idxs = list(range(min(3, N_ext)))

    def _stft_logpow(x_16_800: np.ndarray) -> np.ndarray:
        _, _, Z = signal.stft(x_16_800.astype(np.float64), fs=200.0, window="hann", nperseg=128, noverlap=96, axis=-1)
        return np.log10(np.abs(Z[:, 1:30, :]) ** 2 + 1e-10).astype(np.float32)  # (16, 29 [1.5..45Hz], T_f)

    tf_save = {
        "rep_cohorts": np.array([c_ext[i] for i in rep_idxs]),
        "rep_labels": np.array([lbl_ext[i] for i in rep_idxs]),
        "rep_ages": np.array([age_ext[i] for i in rep_idxs], dtype=np.float32),
        "rep_o1o2_wave_raw_eo": np.stack([X_eo_ext[i, 0, O1_O2_IDX] for i in rep_idxs], axis=0).astype(np.float32),
        "rep_o1o2_wave_cyclegan": np.stack([X_gan_t[i, 0, O1_O2_IDX] for i in rep_idxs], axis=0).astype(np.float32),
        "rep_o1o2_wave_b2": np.stack([X_b2_t[i, 0, O1_O2_IDX] for i in rep_idxs], axis=0).astype(np.float32),
        "rep_o1o2_wave_oracle_ec": np.stack([X_ec_ext[i, 0, O1_O2_IDX] for i in rep_idxs], axis=0).astype(np.float32),
        "rep_tf_raw_eo": np.stack([_stft_logpow(X_eo_ext[i, 0]) for i in rep_idxs], axis=0),
        "rep_tf_cyclegan": np.stack([_stft_logpow(X_gan_t[i, 0]) for i in rep_idxs], axis=0),
        "rep_tf_b2": np.stack([_stft_logpow(X_b2_t[i, 0]) for i in rep_idxs], axis=0),
        "rep_tf_oracle_ec": np.stack([_stft_logpow(X_ec_ext[i, 0]) for i in rep_idxs], axis=0),
    }
    if not args.smoke:
        np.savez_compressed(OUT_TF_NPZ, **tf_save)

    # L3: Independent Modality Turing Test + FD & RBF-MMD Shrinkage
    print("  Running L3 Independent Modality Turing Test & FD/MMD...", flush=True)
    l3_turing: dict[str, Any] = {}
    for bb in ("welch_165d", "frozen_eegpt", "frozen_labram"):
        X_tr = np.vstack([F_ec_dev[bb], F_eo_dev[bb]])
        y_tr = np.concatenate([np.ones(N_dev, dtype=int), np.zeros(N_dev, dtype=int)])  # 1=EC, 0=EO
        mu_t, sd_t = np.mean(X_tr, axis=0), np.maximum(np.std(X_tr, axis=0), 1e-6)
        clf_eye = LogisticRegression(C=0.1, max_iter=500, solver="lbfgs", random_state=SEED)
        clf_eye.fit((X_tr - mu_t) / sd_t, y_tr)

        # Fixed bandwidth from Direct_EO vs Oracle_EC for fair MMD comparison
        Xeo_s = (F_eo_ext[bb] - mu_t) / sd_t
        Xec_s = (F_ec_ext[bb] - mu_t) / sd_t
        d_xy = np.maximum(np.sum(Xeo_s**2, axis=1, keepdims=True) + np.sum(Xec_s**2, axis=1, keepdims=True).T - 2.0 * (Xeo_s @ Xec_s.T), 0.0)
        sig2 = max(float(np.median(d_xy[d_xy > 0])), 1e-6)

        bb_l3 = {
            "Oracle_EC_true_ec_rate": round(float(np.mean(clf_eye.predict((F_ec_ext[bb] - mu_t) / sd_t) == 1)), 4),
            "Oracle_EC_mean_p_ec": round(float(np.mean(clf_eye.predict_proba((F_ec_ext[bb] - mu_t) / sd_t)[:, 1])), 4),
            "arms": {},
        }
        fd_eo = None
        mmd_eo = None
        for aname in WAVE_ARMS:
            Xa = F_ext_arms[aname][bb]
            probs = clf_eye.predict_proba((Xa - mu_t) / sd_t)[:, 1]
            flip = float(np.mean(probs >= 0.5))
            dm = compute_dist_metrics(Xa, F_ec_ext[bb], mu_t, sd_t, sig2)
            if aname == "Direct_EO":
                fd_eo, mmd_eo = dm["frechet_distance"], dm["rbf_mmd2"]
            bb_l3["arms"][aname] = {
                "modality_flip_rate_to_ec": round(flip, 4),
                "mean_p_ec": round(float(np.mean(probs)), 4),
                "frechet_distance": dm["frechet_distance"],
                "fd_reduction_pct": round(100.0 * (fd_eo - dm["frechet_distance"]) / max(fd_eo, 1e-8), 2),
                "rbf_mmd2": dm["rbf_mmd2"],
                "mmd2_reduction_pct": round(100.0 * (mmd_eo - dm["rbf_mmd2"]) / max(abs(mmd_eo), 1e-8), 2),
            }
        l3_turing[bb] = bb_l3
        print(
            f"    L3 [{bb:13s}] EC_rate={bb_l3['Oracle_EC_true_ec_rate']*100:.1f}% | Flip%: EO={bb_l3['arms']['Direct_EO']['modality_flip_rate_to_ec']*100:.1f}% "
            f"GAN={bb_l3['arms']['1D_CycleGAN']['modality_flip_rate_to_ec']*100:.1f}% B2={bb_l3['arms']['B2_RobustGated']['modality_flip_rate_to_ec']*100:.1f}% | "
            f"FD_red%: GAN={bb_l3['arms']['1D_CycleGAN']['fd_reduction_pct']:+.1f}% B2={bb_l3['arms']['B2_RobustGated']['fd_reduction_pct']:+.1f}% | "
            f"MMD_red%: GAN={bb_l3['arms']['1D_CycleGAN']['mmd2_reduction_pct']:+.1f}% B2={bb_l3['arms']['B2_RobustGated']['mmd2_reduction_pct']:+.1f}%",
            flush=True,
        )

    # L4: Individual Fingerprint Fidelity (Cross-State ID Retrieval Top-1 / Top-5)
    l4_id = {}
    for aname in WAVE_ARMS:
        l4_id[aname] = {
            bb: s7.id_retrieval(F_ext_arms[aname][bb], F_ec_ext[bb])
            for bb in ("welch_165d", "frozen_eegpt", "frozen_labram")
        }
        print(
            f"    L4 ID [{aname:22s}] Welch T1={l4_id[aname]['welch_165d']['top1']*100:.1f}% | "
            f"EEGPT T1/T5={l4_id[aname]['frozen_eegpt']['top1']*100:.1f}%/{l4_id[aname]['frozen_eegpt']['top5']*100:.1f}% | "
            f"LaBraM T1/T5={l4_id[aname]['frozen_labram']['top1']*100:.1f}%/{l4_id[aname]['frozen_labram']['top5']*100:.1f}%",
            flush=True,
        )

    # L5: Bidirectional Cycle Consistency (EO -> EC -> EO on EXT5)
    print("  Running L5 Bidirectional Cycle Consistency (EO -> EC -> EO on EXT5)...", flush=True)
    # Fit reverse EC -> EO equal-cohort Ridge + Zero-phase FIR strictly on DEV4
    X_ec_inv_s = M_ec_inv_dev.reshape(N_dev, 720).astype(np.float64)
    m_rev_eq = s7.fit_ridge_loco_cv(X_ec_inv_s, dM_rev_dev.reshape(N_dev, 720), c_dev, equal_cohort=True)

    # Apply reverse operator to B2_RobustGated's edited pseudo-EC -> reconstructed EO
    M_b2_ext = s7.compute_mean_log_stft_45(X_b2_t, leo_ext)
    M_b2_inv = (M_b2_ext - np.mean(M_b2_ext, axis=(1, 2), keepdims=True)).reshape(N_ext, 720).astype(np.float64)
    dM_rev_b2 = s7.predict_ridge(m_rev_eq, M_b2_inv).reshape(N_ext, 16, 45)
    X_cyc_b2 = s7.synthesize_zerofir(X_b2_t, leo_ext, dM_rev_b2, numtaps=129)

    # Also 1D_CycleGAN's own EO -> EC -> EO cycle
    X_cyc_gan = apply_cyclegan(G_ec2eo, gan_scale, X_gan_t, leo_ext, dev_cpu)

    l5_cycle = {}
    for nm, X_rt in [("B2_RobustGated_Cycle", X_cyc_b2), ("1D_CycleGAN_Cycle", X_cyc_gan)]:
        W_rt, F_rt = encode_all(X_rt, leo_ext)
        topo_rs = [float(stats.pearsonr(W_rt["log80"][i], W_eo_ext["log80"][i])[0]) for i in range(N_ext)]
        cos_ep = float(np.mean(np.sum(F_rt["frozen_eegpt"] * F_eo_ext["frozen_eegpt"], axis=1) / np.maximum(np.linalg.norm(F_rt["frozen_eegpt"], axis=1) * np.linalg.norm(F_eo_ext["frozen_eegpt"], axis=1), 1e-12)))
        cos_lb = float(np.mean(np.sum(F_rt["frozen_labram"] * F_eo_ext["frozen_labram"], axis=1) / np.maximum(np.linalg.norm(F_rt["frozen_labram"], axis=1) * np.linalg.norm(F_eo_ext["frozen_labram"], axis=1), 1e-12)))
        l5_cycle[nm] = {
            "roundtrip_80d_topo_r": round(float(np.mean(topo_rs)), 4),
            "roundtrip_o1o2_logp_mae": round(float(np.mean(np.abs(W_rt["log_p_o1o2"] - W_eo_ext["log_p_o1o2"]))), 4),
            "roundtrip_eegpt_cos_to_eo": round(cos_ep, 4),
            "roundtrip_labram_cos_to_eo": round(cos_lb, 4),
            "roundtrip_id_welch165": s7.id_retrieval(F_rt["welch_165d"], F_eo_ext["welch_165d"]),
            "roundtrip_id_eegpt": s7.id_retrieval(F_rt["frozen_eegpt"], F_eo_ext["frozen_eegpt"]),
            "roundtrip_id_labram": s7.id_retrieval(F_rt["frozen_labram"], F_eo_ext["frozen_labram"]),
        }
        print(
            f"    L5 [{nm:22s}] 80D_r={l5_cycle[nm]['roundtrip_80d_topo_r']:.4f} | O1O2_MAE={l5_cycle[nm]['roundtrip_o1o2_logp_mae']:.4f} | "
            f"EEGPT_cos={cos_ep:.4f} ID_T1={l5_cycle[nm]['roundtrip_id_eegpt']['top1']*100:.1f}% | LaBraM_cos={cos_lb:.4f} ID_T1={l5_cycle[nm]['roundtrip_id_labram']['top1']*100:.1f}%",
            flush=True,
        )

    out = {
        "protocol": "route1_step14_literature_baselines_and_authenticity_20261202",
        "smoke_mode": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_dev4": N_dev,
        "n_ext5": N_ext,
        "compliance": {
            "fm_blind_age_blind_target_ec_blind": True,
            "pure_cpu_12_threads": True,
            "cuda_visible_devices_touched": False,
            "data0_written": False,
            "sealed_pools_touched": False,
            "pii_saved": False,
        },
        "b2_gate_diag_ext5": gdiag,
        "part1_literature_baselines_ext5_age": part1_age,
        "part2_authenticity_5layers_ext5": {
            "L1_morphology": l1_morph,
            "L2_functional_connectivity": l2_conn,
            "L3_independent_modality_turing_test": l3_turing,
            "L4_individual_fingerprint_id": l4_id,
            "L5_bidirectional_cycle_consistency": l5_cycle,
        },
        "representative_tf_npz": str(OUT_TF_NPZ) if not args.smoke else "skipped_in_smoke",
    }
    if not args.smoke:
        out["representative_tf_sha256_16"] = sha256_prefix(OUT_TF_NPZ)
        OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== STEP 14 COMPLETE in {out['elapsed_sec']}s -> {OUT_JSON} (SHA256[:16]={sha256_prefix(OUT_JSON)}) | TF_NPZ={out['representative_tf_sha256_16']} ===")
    else:
        print(f"\n=== STEP 14 SMOKE TEST PASSED in {out['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
