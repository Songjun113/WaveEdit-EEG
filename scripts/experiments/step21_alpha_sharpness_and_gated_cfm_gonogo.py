#!/usr/bin/env python3
"""
Step 21 (Go/No-Go): Alpha Peak Sharpness Variance Calibration (`Arm1_VarCalib`)
                    + Band-Gated 6-15 Hz OT Conditional Flow Matching (`Arm2_BandGated_CFM`)
                    vs Step 20A Champion `Arm0_NoACF_Base` (`DEV4 N=2,142 -> EXT5 N=260`).

Scientific Goal (`exploratory_post_upgrade_eval`):
  Test whether we can fix two remaining visual/morphological gaps of `Arm0_NoACF_Base`:
    1. Alpha peak height flatness caused by Ridge regression-to-the-mean shrinkage ->
       `Arm1_VarCalib`: closed-form, mean-preserving variance/sharpness calibration fitted STRICTLY on
       `DEV4 tr_sub` ONLY on 6-15 Hz: `scale = clip(std_true / (std_pred + 1e-6), 1.0, 1.8)`.
    2. Under-modulated 0.5-1.5s alpha spindle waxing/waning texture ->
       `Arm2_BandGated_CFM`: lightweight OT Conditional Flow Matching velocity network operating
       STRICTLY inside 6-15 Hz (STFT n_fft=64 bins 2..4); <6 Hz and >=15.6 Hz are 100% untouched
       from `Arm1`; 8-step midpoint ODE with fixed seed + differentiable STFT consistency P_C + CAR.

Evaluations (2,000-Draw Person-Paired Bootstrap 95% CIs, both Strict ZeroShot & SiteB2):
  1. Alpha sharpness & spindle texture: 8-13 Hz peak height MAE (dB), 8-13 Hz envelope CV MAE,
     0.5-4 Hz modulation-spectrum L1 error, and `lec_ext`-matched `alpha wPLI / orth-AEC grp_r`.
  2. All 7 frozen backbones (`welch_165d`, `welch_si85d`, `EEGPT`, `LaBraM`, `BIOT`, `CBraMod`, `NeuroRVQ`)
     Brain-Age MAE + 5-FM Identity Retrieval Top-1/Top-5 + single-4s-window CPU E2E latency (ms/epoch).
  3. Explicit automated `PASS / KILL` verdict for `Arm1` & `Arm2` vs `Arm0`, plus 3 anonymous `EXT5`
     representative subjects exported to `results/step21_representative_tf.npz` (strictly numeric, ZERO PII).

Hard Boundaries:
  - NEVER sets or mutates `CUDA_VISIBLE_DEVICES` (launched via `gpu-queue`).
  - 100% FM-blind, age-blind, target-EC-blind; strict zero-leakage `tr_sub/va_sub` upstream Ridge.
  - All 5 frozen FMs explicitly `.eval()` with finite & shape assertions; ZERO `/data0` writes; ZERO PII.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
from scipy import signal
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step15_full8ep_modulation_upgrade as s15  # noqa: E402
import step17_psyeeg_9284_hospital_deployment as s17  # noqa: E402
import step20a_patch_step15_and_step18 as s20a  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_JSON = RES_DIR / "step21_alpha_sharpness_and_gated_cfm_gonogo.json"
OUT_NPZ = RES_DIR / "step21_representative_tf.npz"

SEED = 20261203
FS = 200.0
POST_IDX = (6, 7, 8, 9)  # P3, P4, O1, O2
FM_NAMES = ("frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq")
BACKBONES = ("welch_165d", "welch_si85d", *FM_NAMES)
BB_DIMS = {"welch_165d": 165, "welch_si85d": 85, "frozen_eegpt": 512, "frozen_labram": 200, "frozen_biot": 256, "frozen_cbramod": 200, "frozen_neurorvq": 512}


# ---------------------------------------------------------------------------
# Arm 1: Closed-Form 6-15 Hz Variance/Sharpness Calibration (DEV4 tr_sub ONLY)
# ---------------------------------------------------------------------------

def fit_alpha_var_calib(dM_true_tr: np.ndarray, dM_pred_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit closed-form mean-preserving variance calibration strictly on DEV4 tr_sub for 6-15 Hz (indices 5..14 of 1..45 Hz):
      `dM_cal[:, c, f] = mu_p[c, f] + scale[c, f] * (dM_pred[:, c, f] - mu_p[c, f])`
      where `scale[c, f] = clip(std(dM_true) / (std(dM_pred) + 1e-6), 1.0, 1.8)` inside 6-15 Hz, else 1.0.
    """
    mu_p = np.mean(dM_pred_tr, axis=0)  # (16, 45)
    sd_t = np.std(dM_true_tr, axis=0)
    sd_p = np.std(dM_pred_tr, axis=0)
    scale = np.ones((16, 45), dtype=np.float64)
    # 1..45 Hz -> index k corresponds to (k + 1) Hz; 6..15 Hz is indices 5..14 (inclusive)
    scale[:, 5:15] = np.clip(sd_t[:, 5:15] / (sd_p[:, 5:15] + 1e-6), 1.0, 1.8)
    return mu_p, scale


def apply_alpha_var_calib(dM_pred: np.ndarray, mu_p: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return mu_p[None, :, :] + scale[None, :, :] * (dM_pred - mu_p[None, :, :])


# ---------------------------------------------------------------------------
# Arm 2: Band-Gated 6-15 Hz OT Conditional Flow Matching (Spindle Envelope)
# ---------------------------------------------------------------------------

class BandGatedAlphaCFM(nn.Module):
    """
    Lightweight OT Conditional Flow Matching velocity network operating STRICTLY on 6-15 Hz
    (STFT n_fft=64 bins 2, 3, 4 -> 3 freq bins x 16 ch = 48 channels over Tf=51 time frames):
      - Takes current zero-mean log-envelope `u_t` (B, 48, 51), condition `cond = E_arm1` (B, 48, 51),
        and scalar flow time `t in [0, 1]`.
      - Predicts velocity `v_theta(u_t, t, cond)` of shape `(B, 48, 51)` with zero-mean temporal projection
        (so mean band energy is preserved and only 0.5-1.5s spindle waxing/waning is modulated!).
    """
    def __init__(self, n_ch_f: int = 48, hidden: int = 64):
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
        # u_t, cond: (B, 48, Tf); t: (B, 1)
        h = self.in_conv(torch.cat([u_t, cond], dim=1))
        te = self.t_mlp(t).unsqueeze(-1)  # (B, hidden, 1)
        h = h + 0.5 * self.b1(h + te)
        h = h + 0.5 * self.b2(h + te)
        h = h + 0.5 * self.b3(h + te)
        v = self.out_conv(F.gelu(h))
        return v - v.mean(dim=-1, keepdim=True)


@torch.no_grad()
def extract_alpha_log_env(x: torch.Tensor, win64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(B, 16, 800) -> S64 (B, 16, 33, Tf), log-mag of bins 2..4 reshaped to (B, 48, Tf)."""
    B, C, T = x.shape
    S = torch.stft(x.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True)
    _, Fb, Tf = S.shape
    S = S.reshape(B, C, Fb, Tf)
    E = torch.log(torch.abs(S[:, :, 2:5, :]) + 1e-4).reshape(B, C * 3, Tf)
    return S, E


def train_band_gated_cfm(
    X_arm1_tr: np.ndarray,
    T_ec_tr: np.ndarray,
    X_arm1_va: np.ndarray,
    T_ec_va: np.ndarray,
    tr_w: np.ndarray,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 64,
) -> BandGatedAlphaCFM:
    """Train BandGatedAlphaCFM strictly on DEV4 tr_sub paired (Arm1, True_EC) 6-15 Hz log-envelopes."""
    torch.manual_seed(SEED + 31)
    rng = np.random.default_rng(SEED + 31)
    win64 = torch.hann_window(64, device=device)
    model = BandGatedAlphaCFM(n_ch_f=48, hidden=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    va_idx = rng.choice(len(X_arm1_va), size=min(512, len(X_arm1_va)), replace=False)
    X_va_t = torch.from_numpy(X_arm1_va[va_idx]).to(device)
    T_va_t = torch.from_numpy(T_ec_va[va_idx]).to(device)

    steps_per_ep = max(1, min(len(X_arm1_tr) // batch_size, 140))
    best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())
    sigma_noise = 0.15

    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(len(X_arm1_tr), size=min(batch_size, len(X_arm1_tr)), replace=False, p=tr_w)
            xb = torch.from_numpy(X_arm1_tr[bi]).to(device)
            tb = torch.from_numpy(T_ec_tr[bi]).to(device)
            _, E0 = extract_alpha_log_env(xb, win64)
            _, E1 = extract_alpha_log_env(tb, win64)
            u0 = E0 - E0.mean(dim=-1, keepdim=True)
            u1 = E1 - E1.mean(dim=-1, keepdim=True)
            eps = torch.randn_like(u0)
            eps = eps - eps.mean(dim=-1, keepdim=True)
            z0 = u0 + sigma_noise * eps
            t = torch.rand((xb.shape[0], 1), device=device)
            u_t = (1.0 - t.unsqueeze(-1)) * z0 + t.unsqueeze(-1) * u1
            v_target = u1 - z0

            opt.zero_grad()
            v_pred = model(u_t, t, E0)
            loss = F.mse_loss(v_pred, v_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        v_losses = []
        with torch.no_grad():
            for st in range(0, len(va_idx), batch_size):
                ed = min(st + batch_size, len(va_idx))
                _, E0v = extract_alpha_log_env(X_va_t[st:ed], win64)
                _, E1v = extract_alpha_log_env(T_va_t[st:ed], win64)
                u0v = E0v - E0v.mean(dim=-1, keepdim=True)
                u1v = E1v - E1v.mean(dim=-1, keepdim=True)
                tv = torch.full((ed - st, 1), 0.5, device=device)
                uv = 0.5 * (u0v + u1v)
                v_losses.append(float(F.mse_loss(model(uv, tv, E0v), u1v - u0v).item()))
        vm = float(np.mean(v_losses))
        if vm < best_val:
            best_val = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def apply_band_gated_cfm_8step(
    cfm_model: BandGatedAlphaCFM,
    X_arm1: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
    n_steps: int = 8,
) -> np.ndarray:
    """
    8-step midpoint ODE sampling strictly inside 6-15 Hz (bins 2..4 of n_fft=64 STFT):
      - `<6 Hz` (bins 0..1) and `>=15.6 Hz` (bins 5..32) are 100% preserved from `Arm1`!
      - Enforces differentiable STFT-consistency projection P_C (`ISTFT -> CAR -> STFT -> ISTFT -> CAR`).
    """
    cfm_model.eval()
    win64 = torch.hann_window(64, device=device)
    N, E_max, C, T = X_arm1.shape
    X_out = np.zeros_like(X_arm1, dtype=np.float32)
    gen = torch.Generator(device=device)
    gen.manual_seed(SEED + 99)

    for i in range(N):
        L = int(lengths[i])
        xb = torch.from_numpy(X_arm1[i, :L].astype(np.float32)).to(device)
        S, E0 = extract_alpha_log_env(xb, win64)  # S: (L, 16, 33, Tf), E0: (L, 48, Tf)
        u0 = E0 - E0.mean(dim=-1, keepdim=True)
        eps = torch.randn(u0.shape, generator=gen, device=device, dtype=u0.dtype)
        eps = eps - eps.mean(dim=-1, keepdim=True)
        u = u0 + 0.15 * eps

        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0_v = torch.full((L, 1), s * dt, device=device)
            tm_v = torch.full((L, 1), (s + 0.5) * dt, device=device)
            v0 = cfm_model(u, t0_v, E0)
            u_mid = u + 0.5 * dt * v0
            vm = cfm_model(u_mid, tm_v, E0)
            u = u + dt * vm

        delta_env = torch.clamp(u - u0, -0.7, 0.7).reshape(L, C, 3, -1)
        S_mod = S.clone()
        # STRICTLY gate 6-15 Hz (bins 2, 3, 4); bins 0..1 and 5..32 100% untouched!
        S_mod[:, :, 2:5, :] = S[:, :, 2:5, :] * torch.exp(delta_env)

        # Differentiable STFT-consistency projection P_C + CAR
        y = torch.istft(S_mod.reshape(L * C, 33, -1), n_fft=64, hop_length=16, win_length=64, window=win64, length=T).reshape(L, C, T)
        y = y - y.mean(dim=1, keepdim=True)
        S_cons = torch.stft(y.reshape(L * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(L, C, 33, -1)
        y_cons = torch.istft(S_cons.reshape(L * C, 33, -1), n_fft=64, hop_length=16, win_length=64, window=win64, length=T).reshape(L, C, T)
        y_cons = y_cons - y_cons.mean(dim=1, keepdim=True)
        X_out[i, :L] = y_cons.cpu().numpy().astype(np.float32)
    return X_out


# ---------------------------------------------------------------------------
# Eval 1 Metrics: Alpha Peak Height (dB), CV_alpha_env, 0.5-4 Hz ModSpec, wPLI/orth-AEC
# ---------------------------------------------------------------------------

def compute_alpha_sharpness_and_spindle_metrics(X: np.ndarray, lengths: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-subject morphology metrics targeting alpha peak sharpness & 0.5-1.5s spindle modulation."""
    N = X.shape[0]
    peak_db = np.zeros(N, dtype=np.float64)
    cv_alpha_env = np.zeros(N, dtype=np.float64)
    mod_spec = np.zeros((N, 15), dtype=np.float64)  # 0.49..3.92 Hz normalized modulation spectrum

    freqs_w, _ = signal.welch(np.zeros(800), fs=FS, window="hann", nperseg=400, noverlap=200)
    alp_m = (freqs_w >= 8.0) & (freqs_w <= 13.0)
    flank_m = ((freqs_w >= 5.0) & (freqs_w < 7.5)) | ((freqs_w > 13.5) & (freqs_w <= 17.0))

    for i in range(N):
        L = int(lengths[i])
        ep = X[i, :L].astype(np.float64)
        ep = ep - np.mean(ep, axis=1, keepdims=True)
        # 1. 8-13 Hz posterior alpha peak height above flanks (dB)
        _, psd = signal.welch(ep[:, list(POST_IDX), :], fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
        psd_m = np.mean(psd, axis=(0, 1))  # (201,)
        pk = float(np.max(psd_m[alp_m]))
        fl = float(np.mean(psd_m[flank_m]))
        peak_db[i] = 10.0 * math.log10(max(pk, 1e-12) / max(fl, 1e-12))

        # 2. 8-13 Hz alpha envelope CV & 0.5-4 Hz modulation spectrum (n_fft=64, hop=16 -> 12.5 Hz frame rate)
        _, _, Z64 = signal.stft(ep[:, list(POST_IDX), :], fs=FS, window="hann", nperseg=64, noverlap=48, axis=-1)
        env = np.mean(np.abs(Z64[:, :, 2:5, :]), axis=2)  # (L, 4, Tf=51)
        cv_per = np.std(env, axis=-1) / np.maximum(np.mean(env, axis=-1), 1e-6)
        cv_alpha_env[i] = float(np.mean(cv_per))

        log_env = np.log(env + 1e-4)
        log_env = log_env - np.mean(log_env, axis=-1, keepdims=True)
        ms = np.abs(np.fft.rfft(log_env, axis=-1))[:, :, 2:17]  # (L, 4, 15)
        ms = ms / np.maximum(np.mean(ms, axis=-1, keepdims=True), 1e-6)
        mod_spec[i] = np.mean(ms, axis=(0, 1))

    return {"peak_db": peak_db, "cv_alpha_env": cv_alpha_env, "mod_spec": mod_spec}


def compute_alpha_wpli_orth_aec_matched(X_ed: np.ndarray, X_ec: np.ndarray, len_ed: np.ndarray, len_ec: np.ndarray) -> Dict[str, float]:
    """`lec_ext`-matched alpha (8-13 Hz) 16x16 wPLI & orthogonalized AEC group matrix correlation."""
    N = X_ed.shape[0]
    sos_a = signal.butter(4, [8.0, 13.0], btype="bandpass", fs=FS, output="sos")
    triu = np.triu_indices(16, k=1)

    def _conn_mats(X_arr: np.ndarray, lens: np.ndarray):
        wpli_list, aec_list = [], []
        for i in range(N):
            L = int(lens[i])
            if L < 2:
                continue
            ep = signal.sosfiltfilt(sos_a, X_arr[i, :L].astype(np.float64), axis=-1)
            an = signal.hilbert(ep, axis=-1)  # (L, 16, 800) complex
            # wPLI across (L * T)
            an_f = an.transpose(1, 0, 2).reshape(16, -1)  # (16, M)
            # Subsample step 2 for fast exactness
            an_s = an_f[:, ::2]
            cross_im = np.imag(an_s[:, None, :] * np.conj(an_s[None, :, :]))  # (16, 16, M/2)
            num = np.abs(np.mean(cross_im, axis=-1))
            den = np.maximum(np.mean(np.abs(cross_im), axis=-1), 1e-12)
            wpli_list.append((num / den)[triu])

            # Symmetric orthogonalized AEC
            aec_m = np.zeros((16, 16), dtype=np.float64)
            env = np.abs(an_s)
            for c1 in range(16):
                e1 = env[c1]
                e1c = e1 - e1.mean()
                n1 = np.linalg.norm(e1c) + 1e-12
                for c2 in range(c1 + 1, 16):
                    # Orthogonalize c2 w.r.t. c1
                    y_orth = np.abs(np.imag(an_s[c2] * np.conj(an_s[c1]) / np.maximum(np.abs(an_s[c1]), 1e-12)))
                    yc = y_orth - y_orth.mean()
                    r12 = float(np.dot(e1c, yc) / (n1 * (np.linalg.norm(yc) + 1e-12)))
                    x_orth = np.abs(np.imag(an_s[c1] * np.conj(an_s[c2]) / np.maximum(np.abs(an_s[c2]), 1e-12)))
                    xc = x_orth - x_orth.mean()
                    e2c = env[c2] - env[c2].mean()
                    r21 = float(np.dot(e2c, xc) / ((np.linalg.norm(e2c) + 1e-12) * (np.linalg.norm(xc) + 1e-12)))
                    aec_m[c1, c2] = 0.5 * (r12 + r21)
            aec_list.append(aec_m[triu])
        return np.mean(wpli_list, axis=0), np.mean(aec_list, axis=0)

    matched_l = np.minimum(len_ed, len_ec)
    w_ed, a_ed = _conn_mats(X_ed, matched_l)
    w_ec, a_ec = _conn_mats(X_ec, matched_l)
    return {
        "alpha_wpli_grp_r": round(float(np.corrcoef(w_ed, w_ec)[0, 1]), 4),
        "alpha_orth_aec_grp_r": round(float(np.corrcoef(a_ed, a_ec)[0, 1]), 4),
    }


def encode_all7_exact(
    X: np.ndarray, lengths: np.ndarray,
    lb_model: nn.Module, lb_chans: List[int], ep_model: nn.Module, ep_cids: torch.Tensor, m_200_256: np.ndarray,
    biot_model: nn.Module, cbramod_model: nn.Module, nrvq_dec: nn.Module, nrvq_scale: float,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Exact Step 9/15 feature extraction across ALL 7 frozen backbones (EEGPT matches s7 natively!)."""
    W = s7.extract_welch_and_morphology(X, lengths)
    Z_ep, Z_lb = s7.encode_frozen_fms(X, lengths, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    # 3 additional FMs on GPU
    N = X.shape[0]
    Z_biot = np.zeros((N, 256), dtype=np.float32)
    Z_cb = np.zeros((N, 200), dtype=np.float32)
    Z_nrvq = np.zeros((N, 512), dtype=np.float32)
    with torch.no_grad():
        for i in range(N):
            L = min(int(lengths[i]), s7.FM_MAX_EP)
            blk = X[i, :L].astype(np.float32)
            xb = torch.from_numpy(s9.ch16_to_biot_bipolar(blk)).to(device)
            Z_biot[i] = biot_model(xb, return_features=True)["features"].mean(dim=0).cpu().numpy()
            xc = torch.from_numpy(((blk - blk.mean(axis=1, keepdims=True)) / 100.0).astype(np.float32)).to(device)
            fc = cbramod_model(xc, return_features=True)["features"]
            if fc.ndim == 4:
                fc = fc.mean(dim=(1, 2))
            elif fc.ndim == 3:
                fc = fc.mean(dim=1)
            Z_cb[i] = fc.mean(dim=0).cpu().numpy()
            xn = torch.from_numpy(s9.ch16_to_tracka19_car(blk, nrvq_scale)).to(device)
            ls = nrvq_dec.encode_zpre(xn)
            Z_nrvq[i] = torch.cat([lk.mean(dim=(2, 3)) for lk in ls], dim=-1).mean(dim=0).cpu().numpy()

    out = {
        "welch_165d": W["feat_165"].astype(np.float32),
        "welch_si85d": W["feat_si85"].astype(np.float32),
        "frozen_eegpt": Z_ep.astype(np.float32),
        "frozen_labram": Z_lb.astype(np.float32),
        "frozen_biot": Z_biot,
        "frozen_cbramod": Z_cb,
        "frozen_neurorvq": Z_nrvq,
    }
    for bb, arr in out.items():
        assert arr.shape == (N, BB_DIMS[bb]) and np.all(np.isfinite(arr)), f"Invalid {bb}: {arr.shape}"
    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_boot = 200 if args.smoke else 2000
    ep_8ep = 3 if args.smoke else 10
    ep_cfm = 3 if args.smoke else 10
    print(f"Step 21 (Alpha Sharpness + Band-Gated 6-15 Hz CFM Go/No-Go) device={device}, smoke={args.smoke}", flush=True)

    # Load ALL 5 frozen FMs & explicitly enforce .eval()
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
        assert not m_fm.training
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        kd = s7.subset_for_smoke(c_dev, 25)
        ke = s7.subset_for_smoke(c_ext, 12)
        c_dev, age_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], age_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], age_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]
    N_dev, N_ext = len(age_dev), len(age_ext)

    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)
    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)
    W_eo_ext = s7.extract_welch_and_morphology(X_eo_ext, leo_ext)

    # 1. Strict zero-leakage tr_sub / va_sub split FIRST
    rng = np.random.default_rng(SEED)
    tr_list, va_list = [], []
    for c in sorted(set(c_dev.tolist())):
        idx = rng.permutation(np.where(c_dev == c)[0])
        nv = max(1, int(round(0.15 * len(idx))))
        va_list.extend(idx[:nv].tolist())
        tr_list.extend(idx[nv:].tolist())
    tr_sub = np.array(sorted(tr_list), dtype=int)
    va_sub = np.array(sorted(va_list), dtype=int)
    assert len(set(tr_sub.tolist()) & set(va_sub.tolist())) == 0

    # Upstream equal-cohort Ridge fitted STRICTLY on tr_sub
    X_inv_tr = M_eo_inv_dev[tr_sub].reshape(-1, 720).astype(np.float64)
    Y_dm_tr = dM_dev[tr_sub].reshape(-1, 720).astype(np.float64)
    m_eq_tr = s7.fit_ridge_loco_cv(X_inv_tr, Y_dm_tr, c_dev[tr_sub], equal_cohort=True)
    dM_tr_pred = s7.predict_ridge(m_eq_tr, X_inv_tr).reshape(len(tr_sub), 16, 45)
    dM_va_pred = s7.predict_ridge(m_eq_tr, M_eo_inv_dev[va_sub].reshape(-1, 720).astype(np.float64)).reshape(len(va_sub), 16, 45)

    # Fit Arm 1 variance calibration STRICTLY on DEV4 tr_sub!
    mu_cal, scale_cal = fit_alpha_var_calib(dM_dev[tr_sub], dM_tr_pred)
    print(f"  [Fit] Arm1 6-15 Hz var-calib mean scale={float(scale_cal[:, 5:15].mean()):.3f} (max={float(scale_cal[:, 5:15].max()):.3f})", flush=True)

    # Train Arm 0 (`8Ep_ModCoh_NoACF`) strictly on tr_sub/va_sub
    models_tr = s20a.train_patched_step15_triplet(
        X_eo_dev, X_ec_dev, leo_dev, lec_dev, M_eo_dev, M_eo_inv_dev, dM_dev, c_dev,
        device, epochs_8ep=ep_8ep, epochs_lite=4,
    )
    m_arm0 = models_tr["8Ep_ModCoh_NoACF"]

    # Synthesize Arm1 outputs on tr_sub & va_sub to train Arm 2 (`BandGatedAlphaCFM`) strictly on tr_sub!
    dM_tr_cal = apply_alpha_var_calib(dM_tr_pred, mu_cal, scale_cal)
    dM_va_cal = apply_alpha_var_calib(dM_va_pred, mu_cal, scale_cal)
    X_ap2_tr_cal = s7.synthesize_Aprime_2(X_eo_dev[tr_sub], leo_dev[tr_sub], M_eo_dev[tr_sub], dM_tr_cal, kappa=1.5)
    X_ap2_va_cal = s7.synthesize_Aprime_2(X_eo_dev[va_sub], leo_dev[va_sub], M_eo_dev[va_sub], dM_va_cal, kappa=1.5)
    X_arm1_tr_8 = s7.apply_deepfilternet(m_arm0, X_ap2_tr_cal, leo_dev[tr_sub], device)
    X_arm1_va_8 = s7.apply_deepfilternet(m_arm0, X_ap2_va_cal, leo_dev[va_sub], device)

    X_a1_tr_flat, T_ec_tr_flat, _, cs_tr_flat = s15.build_8ep_paired_tensors(X_arm1_tr_8, X_ec_dev[tr_sub], leo_dev[tr_sub], lec_dev[tr_sub], c_dev[tr_sub])
    X_a1_va_flat, T_ec_va_flat, _, _ = s15.build_8ep_paired_tensors(X_arm1_va_8, X_ec_dev[va_sub], leo_dev[va_sub], lec_dev[va_sub], c_dev[va_sub])
    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr_flat == c))) for c in sorted(set(cs_tr_flat.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr_flat], dtype=np.float64)
    tr_w /= tr_w.sum()

    t_cfm = time.time()
    m_cfm = train_band_gated_cfm(X_a1_tr_flat, T_ec_tr_flat, X_a1_va_flat, T_ec_va_flat, tr_w, device, epochs=ep_cfm)
    print(f"  [Fit] Trained Arm2 BandGatedAlphaCFM (6-15 Hz OT-CFM) in {time.time()-t_cfm:.1f}s.", flush=True)

    # Full-DEV4 upstream Ridge for test-time EXT5 inference
    X_inv_all = M_eo_inv_dev.reshape(-1, 720).astype(np.float64)
    X_inv_ext = M_eo_inv_ext.reshape(-1, 720).astype(np.float64)
    m_eq_all = s7.fit_ridge_loco_cv(X_inv_all, dM_dev.reshape(-1, 720), c_dev, equal_cohort=True)

    # Synthesize BOTH ZeroShot (alpha=0, kappa=1.5) & SiteB2 on EXT5 for Arm0, Arm1, Arm2
    dM_ext_zs = s7.predict_ridge(m_eq_all, X_inv_ext).reshape(N_ext, 16, 45)
    dM_ext_zs_cal = apply_alpha_var_calib(dM_ext_zs, mu_cal, scale_cal)
    X_ap2_zs_0 = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_zs, kappa=1.5)
    X_ap2_zs_1 = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_zs_cal, kappa=1.5)

    X_ap2_b2_0 = np.zeros_like(X_eo_ext)
    X_ap2_b2_1 = np.zeros_like(X_eo_ext)
    for ec in s7.EXT_COHORTS:
        em = c_ext == ec
        X_inv_e_g, ke, _ = s9.compute_robust_ood_gate(X_inv_all, c_dev, W_eo_dev["patch64_cv"], X_inv_ext[em], W_eo_ext["patch64_cv"][em], base_kappa=1.5)
        dM_e0 = s7.predict_ridge(m_eq_all, X_inv_e_g).reshape(int(np.sum(em)), 16, 45)
        dM_e1 = apply_alpha_var_calib(dM_e0, mu_cal, scale_cal)
        X_ap2_b2_0[em] = s7.synthesize_Aprime_2(X_eo_ext[em], leo_ext[em], M_eo_ext[em], dM_e0, kappa=ke)
        X_ap2_b2_1[em] = s7.synthesize_Aprime_2(X_eo_ext[em], leo_ext[em], M_eo_ext[em], dM_e1, kappa=ke)

    waves_ext: Dict[str, np.ndarray] = {}
    for pref, x0_in, x1_in in (("ZeroShot", X_ap2_zs_0, X_ap2_zs_1), ("SiteB2", X_ap2_b2_0, X_ap2_b2_1)):
        w0 = s7.apply_deepfilternet(m_arm0, x0_in, leo_ext, device)
        w1 = s7.apply_deepfilternet(m_arm0, x1_in, leo_ext, device)
        w2 = apply_band_gated_cfm_8step(m_cfm, w1, leo_ext, device, n_steps=8)
        waves_ext[f"{pref}_Arm0_NoACF_Base"] = w0
        waves_ext[f"{pref}_Arm1_VarCalib"] = w1
        waves_ext[f"{pref}_Arm2_BandGated_CFM"] = w2

    # Encode DEV4 EC/EO & EXT5 EC/EO + all 6 edited arms across ALL 7 frozen backbones (exact s7 EEGPT!)
    F_ec_dev = encode_all7_exact(X_ec_dev, lec_dev, *fm_args)
    F_eo_dev = encode_all7_exact(X_eo_dev, leo_dev, *fm_args)
    F_ec_ext = encode_all7_exact(X_ec_ext, lec_ext, *fm_args)
    F_eo_ext = encode_all7_exact(X_eo_ext, leo_ext, *fm_args)
    F_ed_ext = {k: encode_all7_exact(v, leo_ext, *fm_args) for k, v in waves_ext.items()}

    # Eval 1: Alpha Sharpness, Spindle Modulation, & lec_ext-matched Connectivity
    sp_ec = compute_alpha_sharpness_and_spindle_metrics(X_ec_ext, lec_ext)
    sp_eo = compute_alpha_sharpness_and_spindle_metrics(X_eo_ext, leo_ext)
    morph_eval: Dict[str, Any] = {
        "Oracle_EC": {
            "peak_db_mean": round(float(np.mean(sp_ec["peak_db"])), 3),
            "cv_alpha_env_mean": round(float(np.mean(sp_ec["cv_alpha_env"])), 4),
        },
        "Direct_EO": {
            "peak_db_mae": round(float(np.mean(np.abs(sp_eo["peak_db"] - sp_ec["peak_db"]))), 3),
            "cv_alpha_env_mae": round(float(np.mean(np.abs(sp_eo["cv_alpha_env"] - sp_ec["cv_alpha_env"]))), 4),
            "mod_spec_l1": round(float(np.mean(np.abs(sp_eo["mod_spec"] - sp_ec["mod_spec"]))), 4),
            **compute_alpha_wpli_orth_aec_matched(X_eo_ext, X_ec_ext, leo_ext, lec_ext),
        },
    }
    sp_arms = {}
    for k, w in waves_ext.items():
        sp_k = compute_alpha_sharpness_and_spindle_metrics(w, leo_ext)
        sp_arms[k] = sp_k
        morph_eval[k] = {
            "peak_db_mean": round(float(np.mean(sp_k["peak_db"])), 3),
            "peak_db_mae": round(float(np.mean(np.abs(sp_k["peak_db"] - sp_ec["peak_db"]))), 3),
            "cv_alpha_env_mean": round(float(np.mean(sp_k["cv_alpha_env"])), 4),
            "cv_alpha_env_mae": round(float(np.mean(np.abs(sp_k["cv_alpha_env"] - sp_ec["cv_alpha_env"]))), 4),
            "mod_spec_l1": round(float(np.mean(np.abs(sp_k["mod_spec"] - sp_ec["mod_spec"]))), 4),
            **compute_alpha_wpli_orth_aec_matched(w, X_ec_ext, leo_ext, lec_ext),
        }

    # Paired bootstrap on sharpness & spindle texture (Arm1/Arm2 vs Arm0)
    morph_boot = {}
    for pref in ("ZeroShot", "SiteB2"):
        k0, k1, k2 = f"{pref}_Arm0_NoACF_Base", f"{pref}_Arm1_VarCalib", f"{pref}_Arm2_BandGated_CFM"
        for tag, ka in ((f"{pref}_Arm1_vs_Arm0", k1), (f"{pref}_Arm2_vs_Arm0", k2)):
            morph_boot[tag] = {
                "peak_db_mae": s17.paired_boot_mae_fast(sp_ec["peak_db"], sp_arms[ka]["peak_db"], sp_arms[k0]["peak_db"], n_boot),
                "cv_alpha_env_mae": s17.paired_boot_mae_fast(sp_ec["cv_alpha_env"], sp_arms[ka]["cv_alpha_env"], sp_arms[k0]["cv_alpha_env"], n_boot),
                "mod_spec_l1": s17.paired_boot_mae_fast(
                    np.zeros(N_ext),
                    np.mean(np.abs(sp_arms[ka]["mod_spec"] - sp_ec["mod_spec"]), axis=1),
                    np.mean(np.abs(sp_arms[k0]["mod_spec"] - sp_ec["mod_spec"]), axis=1),
                    n_boot,
                ),
            }

    # Eval 2: All 7 Frozen Backbones Brain-Age MAE + 5-FM Identity Retrieval + CPU E2E Latency
    age_eval: Dict[str, Any] = {}
    for bb in BACKBONES:
        m_age = s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev, c_dev, equal_cohort=False)
        f_ms = F_eo_ext[bb] + np.mean(F_ec_dev[bb] - F_eo_dev[bb], axis=0)[None, :]
        preds = {
            "Oracle_EC": s7.predict_ridge(m_age, F_ec_ext[bb]),
            "Direct_EO": s7.predict_ridge(m_age, F_eo_ext[bb]),
            "Feat_MeanShift": s7.predict_ridge(m_age, f_ms),
            **{k: s7.predict_ridge(m_age, F_ed_ext[k][bb]) for k in waves_ext},
        }
        res = {k: {"mae": round(float(np.mean(np.abs(age_ext - pv))), 4), "r": round(float(np.corrcoef(age_ext, pv)[0, 1]), 4)} for k, pv in preds.items()}
        boot = {}
        for pref in ("ZeroShot", "SiteB2"):
            k0, k1, k2 = f"{pref}_Arm0_NoACF_Base", f"{pref}_Arm1_VarCalib", f"{pref}_Arm2_BandGated_CFM"
            boot[f"{pref}_Arm1_vs_Arm0"] = s17.paired_boot_mae_fast(age_ext, preds[k1], preds[k0], n_boot)
            boot[f"{pref}_Arm2_vs_Arm0"] = s17.paired_boot_mae_fast(age_ext, preds[k2], preds[k0], n_boot)
            boot[f"{pref}_Arm2_vs_DirectEO"] = s17.paired_boot_mae_fast(age_ext, preds[k2], preds["Direct_EO"], n_boot)
            boot[f"{pref}_Arm1_vs_DirectEO"] = s17.paired_boot_mae_fast(age_ext, preds[k1], preds["Direct_EO"], n_boot)
        age_eval[bb] = {"arms": res, "boot2000": boot}

    id_eval: Dict[str, Any] = {
        "Direct_EO": {fm: s7.id_retrieval(F_eo_ext[fm], F_ec_ext[fm]) for fm in FM_NAMES},
        **{k: {fm: s7.id_retrieval(F_ed_ext[k][fm], F_ec_ext[fm]) for fm in FM_NAMES} for k in waves_ext},
    }

    # Single-4s-window CPU E2E latency benchmark (100 windows on CPU)
    m_arm0_cpu = copy.deepcopy(m_arm0).to("cpu").eval()
    m_cfm_cpu = copy.deepcopy(m_cfm).to("cpu").eval()
    x_bench = X_eo_ext[:10, :1].copy()
    l_bench = np.ones(10, dtype=int)
    m_bench = M_eo_ext[:10].copy()
    dm_bench = dM_ext_zs[:10].copy()
    t_b0 = time.perf_counter()
    for _ in range(5):
        xa = s7.synthesize_Aprime_2(x_bench, l_bench, m_bench, dm_bench, kappa=1.5)
        w0_b = s7.apply_deepfilternet(m_arm0_cpu, xa, l_bench, torch.device("cpu"))
    lat_arm0_ms = (time.perf_counter() - t_b0) * 1000.0 / 50.0
    t_b2 = time.perf_counter()
    for _ in range(5):
        xa = s7.synthesize_Aprime_2(x_bench, l_bench, m_bench, apply_alpha_var_calib(dm_bench, mu_cal, scale_cal), kappa=1.5)
        w1_b = s7.apply_deepfilternet(m_arm0_cpu, xa, l_bench, torch.device("cpu"))
        _ = apply_band_gated_cfm_8step(m_cfm_cpu, w1_b, l_bench, torch.device("cpu"), n_steps=8)
    lat_arm2_ms = (time.perf_counter() - t_b2) * 1000.0 / 50.0

    # Eval 3: Automated PASS / KILL Decision Gate (SiteB2 primary)
    def _verdict(arm_tag: str, k_arm: str, k_base: str) -> Dict[str, Any]:
        mb = morph_boot[arm_tag]
        imp_peak = mb["peak_db_mae"]["ci95"][1] < 0.0
        imp_cv = mb["cv_alpha_env_mae"]["ci95"][1] < 0.0
        imp_mod = mb["mod_spec_l1"]["ci95"][1] < 0.0
        any_morph_sig = bool(imp_peak or imp_cv or imp_mod)

        age_reg = {}
        for bb in ("welch_165d", "frozen_eegpt", "frozen_labram"):
            bci = age_eval[bb]["boot2000"][arm_tag]["ci95"]
            age_reg[bb] = bool(bci[0] > 0.0)
        no_age_reg = not any(age_reg.values())

        aec_drop = morph_eval[k_arm]["alpha_orth_aec_grp_r"] - morph_eval[k_base]["alpha_orth_aec_grp_r"]
        conn_ok = bool(aec_drop >= -0.05)

        ep_id_drop = id_eval[k_arm]["frozen_eegpt"]["top1"] - id_eval[k_base]["frozen_eegpt"]["top1"]
        lb_id_drop = id_eval[k_arm]["frozen_labram"]["top1"] - id_eval[k_base]["frozen_labram"]["top1"]
        id_ok = bool(ep_id_drop >= -0.02 and lb_id_drop >= -0.02)

        passed = bool(any_morph_sig and no_age_reg and conn_ok and id_ok)
        return {
            "verdict": "PASS" if passed else "KILL",
            "any_morph_sig_gain": any_morph_sig,
            "sig_peak_db": imp_peak, "sig_cv_alpha_env": imp_cv, "sig_mod_spec": imp_mod,
            "no_core_age_regression": no_age_reg, "age_regression_flags": age_reg,
            "conn_orth_aec_delta": round(float(aec_drop), 4), "conn_ok": conn_ok,
            "id_eegpt_delta": round(float(ep_id_drop), 4), "id_labram_delta": round(float(lb_id_drop), 4), "id_ok": id_ok,
        }

    verdicts = {
        "SiteB2_Arm1_VarCalib_vs_Arm0": _verdict("SiteB2_Arm1_vs_Arm0", "SiteB2_Arm1_VarCalib", "SiteB2_Arm0_NoACF_Base"),
        "SiteB2_Arm2_BandGated_CFM_vs_Arm0": _verdict("SiteB2_Arm2_vs_Arm0", "SiteB2_Arm2_BandGated_CFM", "SiteB2_Arm0_NoACF_Base"),
        "ZeroShot_Arm1_VarCalib_vs_Arm0": _verdict("ZeroShot_Arm1_vs_Arm0", "ZeroShot_Arm1_VarCalib", "ZeroShot_Arm0_NoACF_Base"),
        "ZeroShot_Arm2_BandGated_CFM_vs_Arm0": _verdict("ZeroShot_Arm2_vs_Arm0", "ZeroShot_Arm2_BandGated_CFM", "ZeroShot_Arm0_NoACF_Base"),
    }

    # Export 3 anonymous representative EXT5 subjects (strictly numeric waveforms & TF arrays, ZERO PII/ages/cohorts!)
    if not args.smoke:
        # Pick 3 subjects spanning low/mid/high true EC alpha peak sharpness (purely anonymous indices)
        order_pk = np.argsort(sp_ec["peak_db"])
        rep_idx = [int(order_pk[int(0.25 * N_ext)]), int(order_pk[int(0.50 * N_ext)]), int(order_pk[int(0.85 * N_ext)])]
        def _tf_o1o2(X_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            tfs = []
            for ri in rep_idx:
                ep = X_arr[ri, 0, [8, 9], :].astype(np.float64)  # O1, O2 first 4s epoch
                f_ax, t_ax, Z = signal.stft(ep, fs=FS, window="hann", nperseg=128, noverlap=112, axis=-1)
                fm = (f_ax >= 1.0) & (f_ax <= 40.0)
                tfs.append(np.mean(10.0 * np.log10(np.abs(Z[:, fm, :]) ** 2 + 1e-12), axis=0))
            return np.stack(tfs, axis=0).astype(np.float32), f_ax[fm].astype(np.float32), t_ax.astype(np.float32)

        tf_eo, f_hz, t_s = _tf_o1o2(X_eo_ext)
        tf_a0, _, _ = _tf_o1o2(waves_ext["SiteB2_Arm0_NoACF_Base"])
        tf_a1, _, _ = _tf_o1o2(waves_ext["SiteB2_Arm1_VarCalib"])
        tf_a2, _, _ = _tf_o1o2(waves_ext["SiteB2_Arm2_BandGated_CFM"])
        tf_ec, _, _ = _tf_o1o2(X_ec_ext)
        np.savez_compressed(
            OUT_NPZ,
            wave_raw_eo=X_eo_ext[rep_idx, 0, :, :].astype(np.float32),
            wave_arm0=waves_ext["SiteB2_Arm0_NoACF_Base"][rep_idx, 0, :, :].astype(np.float32),
            wave_arm1=waves_ext["SiteB2_Arm1_VarCalib"][rep_idx, 0, :, :].astype(np.float32),
            wave_arm2=waves_ext["SiteB2_Arm2_BandGated_CFM"][rep_idx, 0, :, :].astype(np.float32),
            wave_oracle_ec=X_ec_ext[rep_idx, 0, :, :].astype(np.float32),
            tf_raw_eo=tf_eo, tf_arm0=tf_a0, tf_arm1=tf_a1, tf_arm2=tf_a2, tf_oracle_ec=tf_ec,
            freqs_hz=f_hz, times_s=t_s,
        )

    out = {
        "protocol": "step21_alpha_sharpness_and_gated_cfm_gonogo_20261203",
        "eval_tier": "exploratory_post_upgrade_eval",
        "smoke": bool(args.smoke),
        "device": str(device),
        "n_dev": N_dev, "n_ext": N_ext, "n_boot": int(n_boot),
        "elapsed_sec": round(time.time() - t0, 2),
        "arm1_var_calib_6_15hz_mean_scale": round(float(scale_cal[:, 5:15].mean()), 4),
        "arm2_cfm_params": int(sum(p.numel() for p in m_cfm.parameters())),
        "cpu_e2e_latency_ms_per_epoch": {"Arm0_NoACF_Base": round(lat_arm0_ms, 2), "Arm2_BandGated_CFM": round(lat_arm2_ms, 2)},
        "eval1_morphology_and_connectivity": morph_eval,
        "eval1_morph_boot2000": morph_boot,
        "eval2_brain_age_7backbones": age_eval,
        "eval2_id_retrieval_5fm": id_eval,
        "eval3_gonogo_verdicts": verdicts,
    }
    payload = json.dumps(out, indent=2)
    assert not re.search(r"\.edf|patient_id|birthday", payload, re.IGNORECASE)
    if not args.smoke:
        RES_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(payload, encoding="utf-8")
        print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size} B) & {OUT_NPZ} ({OUT_NPZ.stat().st_size} B) in {out['elapsed_sec']}s.", flush=True)
    else:
        print(f"SMOKE TEST PASSED in {out['elapsed_sec']}s.", flush=True)

    print("\n================ STEP 21 GO/NO-GO SUMMARY (EXT5 N=%d) ================" % N_ext, flush=True)
    print(f"Latency (CPU E2E): Arm0={lat_arm0_ms:.2f} ms/ep | Arm2_CFM={lat_arm2_ms:.2f} ms/ep ({out['arm2_cfm_params']} CFM params)", flush=True)
    for k in ("Direct_EO", "SiteB2_Arm0_NoACF_Base", "SiteB2_Arm1_VarCalib", "SiteB2_Arm2_BandGated_CFM", "ZeroShot_Arm0_NoACF_Base", "ZeroShot_Arm1_VarCalib", "ZeroShot_Arm2_BandGated_CFM"):
        mv = morph_eval[k]
        print(f"  Morph [{k:27s}] peak_dB_MAE={mv['peak_db_mae']:.3f} cv_env_MAE={mv['cv_alpha_env_mae']:.4f} mod_L1={mv['mod_spec_l1']:.4f} | wPLI={mv['alpha_wpli_grp_r']:.3f} orthAEC={mv['alpha_orth_aec_grp_r']:.3f}", flush=True)
    for bb in BACKBONES:
        a = age_eval[bb]["arms"]
        b = age_eval[bb]["boot2000"]
        print(
            f"  Age   [{bb:15s}] EO={a['Direct_EO']['mae']:.2f} MS={a['Feat_MeanShift']['mae']:.2f} | "
            f"B2: A0={a['SiteB2_Arm0_NoACF_Base']['mae']:.2f} A1={a['SiteB2_Arm1_VarCalib']['mae']:.2f} A2={a['SiteB2_Arm2_BandGated_CFM']['mae']:.2f} "
            f"(A1-A0={b['SiteB2_Arm1_vs_Arm0']['delta_mae']:+.3f}{b['SiteB2_Arm1_vs_Arm0']['ci95']} A2-A0={b['SiteB2_Arm2_vs_Arm0']['delta_mae']:+.3f}{b['SiteB2_Arm2_vs_Arm0']['ci95']})",
            flush=True,
        )
    print("  --- Verdicts ---", flush=True)
    for vk, vv in verdicts.items():
        print(f"  {vk:36s}: {vv['verdict']} (morph_sig={vv['any_morph_sig_gain']} [pk={vv['sig_peak_db']}, cv={vv['sig_cv_alpha_env']}, mod={vv['sig_mod_spec']}], age_ok={vv['no_core_age_regression']}, conn_ok={vv['conn_ok']} [{vv['conn_orth_aec_delta']:+.4f}], id_ok={vv['id_ok']} [ep={vv['id_eegpt_delta']:+.4f}, lb={vv['id_labram_delta']:+.4f}])", flush=True)


if __name__ == "__main__":
    main()
