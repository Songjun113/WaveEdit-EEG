#!/usr/bin/env python3
"""
Step 15: Full-8-Epoch Training (8x Data) + Multi-Scale Dilated Time-Frequency Residual Blocks
         + Temporal Modulation-Spectrum & Band-Specific Spatial Coherence Loss Upgrade (Go/No-Go).

Scientific Goal:
  Test whether upgrading our 100% FM-blind / task-blind waveform editor along three pure-physics axes:
    1. 8x training data scaling: train on ALL cached epochs per subject (up to 8 epochs = ~17,000 paired 4s
       waveforms vs 1 epoch in Step 6/7/9);
    2. Multi-scale dilated time-frequency residual blocks (dilation = 1, 2, 4; temporal receptive field
       ~2.32s covering full alpha spindles & blink recovery) with frequency-selective ID gate + P_C;
    3. Two pure-physics losses (100% FM-blind, age-blind):
       - `L_mod_acf`: 0.5-4 Hz alpha-envelope temporal modulation spectrum + 64-sample cross-patch lag-1/2 ACF;
       - `L_band_cov`: band-specific (delta/theta, alpha, beta/gamma) 16x16 Hermitian spatial coherence/covariance;
  closes the remaining `EXT5 frozen_eegpt` MAE gap vs `Feat_MeanShift` (+0.82 yr in Step 9) while maintaining
  or improving performance across ALL 7 frozen backbones (`welch_165d`, `welch_si85d`, `EEGPT`, `LaBraM`,
  `BIOT`, `CBraMod`, `NeuroRVQ`) on `DEV4 (2,142)` and `EXT5 (260)`.

Controlled Ablation Arms (all using identical conservative `B2_RobustGated` unlabeled target-EO gate):
  - `Oracle_EC`, `Direct_EO`, `Feat_MeanShift`
  - `B2_Step9_Lite`: Step 9 1-epoch `EEGDeepFilterNet(use_id_gate=True)` + base loss (exact reference)
  - `B2_Full8Ep_BaseLoss`: 8-epoch full data + `MultiScaleEEGDeepFilterNet` + Step 7 base loss (isolates data + dilated arch)
  - `B2_Full8Ep_ModCoh`: 8-epoch full data + `MultiScaleEEGDeepFilterNet` + `L_mod_acf` + `L_band_cov` (full upgrade)

Hard Boundaries:
  - Pure CPU capped at 12 threads (`--threads 12`), NEVER touches `CUDA_VISIBLE_DEVICES`.
  - ZERO writes to `/data0`; ZERO sealed pools; ZERO edits to `manuscripts/` or `spec/decisions.md`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402

OUT_JSON = Path("${WAVEEDIT_WORK_ROOT}/results/step15_full8ep_modulation_upgrade.json")
SEED = 20261202
FM_NAMES = ("frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq")
BACKBONES = ("welch_165d", "welch_si85d", *FM_NAMES)
METHODS = ("B2_Step9_Lite", "B2_Full8Ep_BaseLoss", "B2_Full8Ep_ModCoh")
AGE_ARMS = ("Oracle_EC", "Direct_EO", "Feat_MeanShift", *METHODS)


# ---------------------------------------------------------------------------
# Multi-Scale Dilated Time-Frequency Residual DeepFilterNet (RF ~ 2.32s)
# ---------------------------------------------------------------------------

class DilatedTFResBlock(nn.Module):
    def __init__(self, ch: int, dilation_t: int):
        super().__init__()
        pad_t = 2 * dilation_t
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=(3, 5), padding=(1, pad_t), dilation=(1, dilation_t))
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=(3, 3), padding=(1, 1))
        self.gn2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = F.gelu(self.gn2(self.conv2(h)))
        return x + 0.5 * h


class MultiScaleEEGDeepFilterNet(nn.Module):
    """
    Upgraded 100% FM-blind complex DeepFilterNet:
      - 3-stage multi-scale dilated TF residual stack (dilation_t = 1, 2, 4 -> ~2.32s temporal RF)
      - Learnable frequency-selective identity-preserving gate g_freq (1..14 Hz open, >=15 Hz protected)
      - Differentiable STFT-consistency projection P_C (ISTFT -> CAR -> STFT) inside forward
    """
    def __init__(self, n_ch: int = 16, hidden: int = 32, n_taps: int = 5):
        super().__init__()
        self.n_ch = n_ch
        self.n_taps = n_taps
        self.pad_t = n_taps // 2
        self.stem = nn.Sequential(
            nn.Conv2d(2 * n_ch, hidden, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedTFResBlock(hidden, dilation_t=1),
            DilatedTFResBlock(hidden, dilation_t=2),
            DilatedTFResBlock(hidden, dilation_t=4),
        )
        self.gain_head = nn.Conv2d(hidden, n_ch, kernel_size=1)
        self.df_re_head = nn.Conv2d(hidden, n_ch * n_taps, kernel_size=1)
        self.df_im_head = nn.Conv2d(hidden, n_ch * n_taps, kernel_size=1)
        for h in (self.gain_head, self.df_re_head, self.df_im_head):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

        # Frequency-selective ID-preserving gate (n_fft=64 @ 200Hz -> 3.125 Hz/bin)
        init_logits = torch.full((1, n_ch, 33, 1), -2.5)
        init_logits[:, :, 0:5, :] = 1.7    # 0..12.5 Hz (delta/blink/theta/alpha) -> ~0.85
        init_logits[:, :, 5, :] = -0.6     # 15.6 Hz transition -> ~0.35
        self.freq_gate_logits = nn.Parameter(init_logits)
        self.register_buffer("hann_win", torch.hann_window(64))

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        B, C, T = x_in.shape
        x_flat = x_in.reshape(B * C, T)
        S = torch.stft(x_flat, n_fft=64, hop_length=16, win_length=64, window=self.hann_win, return_complex=True)
        _, Fb, Tf = S.shape
        S = S.reshape(B, C, Fb, Tf)

        log_mag = torch.log(torch.abs(S) + 1e-4)
        ang = torch.angle(S)
        feat = torch.cat([log_mag, torch.cos(ang)], dim=1)
        h = self.blocks(self.stem(feat))

        g_freq = torch.sigmoid(self.freq_gate_logits)  # (1, C, 33, 1)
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
        y = torch.istft(S_hat.reshape(B * C, Fb, Tf), n_fft=64, hop_length=16, win_length=64, window=self.hann_win, length=T)
        y = y.reshape(B, C, T)
        y = y - y.mean(dim=1, keepdim=True)
        S_cons = torch.stft(y.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=self.hann_win, return_complex=True).reshape(B, C, Fb, Tf)
        return y, S_hat, S_cons, S


# ---------------------------------------------------------------------------
# Pure-Physics Modulation-Spectrum + Band-Specific Spatial Coherence Losses
# ---------------------------------------------------------------------------

def modulation_and_coherence_loss(y: torch.Tensor, target: torch.Tensor, win64: torch.Tensor) -> torch.Tensor:
    """
    100% FM-blind, task-blind physical losses targeting temporal envelope dynamics & inter-channel coherence:
      1. `L_mod`: 0.5-4 Hz alpha-envelope modulation spectrum (waxing/waning alpha spindle dynamics).
      2. `L_acf`: 64-sample patch RMS lag-1 & lag-2 temporal autocorrelation (cross-patch continuity).
      3. `L_band_cov`: band-specific (delta/theta, alpha, beta/gamma) 16x16 Hermitian spatial coherence.
    """
    B, C, T = y.shape
    Sy = torch.stft(y.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
    St = torch.stft(target.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)

    # 1. 0.5-4 Hz alpha-envelope modulation spectrum (alpha bins 2..4 = 6.25..12.5 Hz; frame fs = 12.5 Hz)
    ey = torch.log(torch.abs(Sy[:, :, 2:5, :]).mean(dim=2) + 1e-4)  # (B, C, Tf=51)
    et = torch.log(torch.abs(St[:, :, 2:5, :]).mean(dim=2) + 1e-4)
    ey = ey - ey.mean(dim=-1, keepdim=True)
    et = et - et.mean(dim=-1, keepdim=True)
    my = torch.abs(torch.fft.rfft(ey, dim=-1))[:, :, 2:17]  # ~0.49..3.92 Hz modulation
    mt = torch.abs(torch.fft.rfft(et, dim=-1))[:, :, 2:17]
    my = my / (my.mean(dim=-1, keepdim=True) + 1e-5)
    mt = mt / (mt.mean(dim=-1, keepdim=True) + 1e-5)
    l_mod = F.l1_loss(my, mt)

    # 2. 64-sample cross-patch RMS lag-1 & lag-2 autocorrelation (12 patches of 64 samples)
    n_p = T // 64
    py = torch.sqrt(y[:, :, : n_p * 64].reshape(B, C, n_p, 64).pow(2).mean(dim=-1) + 1e-6)
    pt = torch.sqrt(target[:, :, : n_p * 64].reshape(B, C, n_p, 64).pow(2).mean(dim=-1) + 1e-6)
    py_n = (py - py.mean(dim=-1, keepdim=True)) / (py.std(dim=-1, keepdim=True) + 1e-5)
    pt_n = (pt - pt.mean(dim=-1, keepdim=True)) / (pt.std(dim=-1, keepdim=True) + 1e-5)
    acf1_y = (py_n[:, :, :-1] * py_n[:, :, 1:]).mean(dim=-1)
    acf1_t = (pt_n[:, :, :-1] * pt_n[:, :, 1:]).mean(dim=-1)
    acf2_y = (py_n[:, :, :-2] * py_n[:, :, 2:]).mean(dim=-1)
    acf2_t = (pt_n[:, :, :-2] * pt_n[:, :, 2:]).mean(dim=-1)
    l_acf = F.l1_loss(acf1_y, acf1_t) + 0.5 * F.l1_loss(acf2_y, acf2_t)

    # 3. Band-specific 16x16 Hermitian spatial coherence (delta/theta: 1..2, alpha: 3..4, beta/gamma: 5..13)
    l_coh = torch.tensor(0.0, device=y.device)
    for b_lo, b_hi in ((1, 3), (3, 5), (5, 14)):
        zy = Sy[:, :, b_lo:b_hi, :].reshape(B, C, -1)
        zt = St[:, :, b_lo:b_hi, :].reshape(B, C, -1)
        ny = torch.sqrt((zy.real.pow(2) + zy.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
        nt = torch.sqrt((zt.real.pow(2) + zt.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
        zy_u = zy / ny
        zt_u = zt / nt
        # Hermitian cross-spectral coherence matrix: (B, C, C)
        cy_re = torch.matmul(zy_u.real, zy_u.real.transpose(-1, -2)) + torch.matmul(zy_u.imag, zy_u.imag.transpose(-1, -2))
        cy_im = torch.matmul(zy_u.imag, zy_u.real.transpose(-1, -2)) - torch.matmul(zy_u.real, zy_u.imag.transpose(-1, -2))
        ct_re = torch.matmul(zt_u.real, zt_u.real.transpose(-1, -2)) + torch.matmul(zt_u.imag, zt_u.imag.transpose(-1, -2))
        ct_im = torch.matmul(zt_u.imag, zt_u.real.transpose(-1, -2)) - torch.matmul(zt_u.real, zt_u.imag.transpose(-1, -2))
        denom = float(zy.shape[-1])
        l_coh = l_coh + F.l1_loss(cy_re / denom, ct_re / denom) + 0.5 * F.l1_loss(cy_im / denom, ct_im / denom)
    l_coh = l_coh / 3.0
    return 0.25 * l_mod + 0.20 * l_acf + 0.30 * l_coh


def build_8ep_paired_tensors(
    X_in_8: np.ndarray,
    X_tgt_8: np.ndarray,
    len_in: np.ndarray,
    len_tgt: np.ndarray,
    cohorts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten all available paired epochs (up to 8 per subject) while tracking subject index & equal-cohort weights."""
    xs, ts, sids, cs = [], [], [], []
    for i in range(X_in_8.shape[0]):
        L = min(int(len_in[i]), int(len_tgt[i]))
        for e in range(L):
            xs.append(X_in_8[i, e])
            ts.append(X_tgt_8[i, e])
            sids.append(i)
            cs.append(cohorts[i])
    return np.stack(xs, axis=0).astype(np.float32), np.stack(ts, axis=0).astype(np.float32), np.array(sids, dtype=int), np.array(cs)


def train_multiscale_8ep(
    X_in_8: np.ndarray,
    X_tgt_8: np.ndarray,
    len_in: np.ndarray,
    len_tgt: np.ndarray,
    cohorts: np.ndarray,
    device: torch.device,
    use_mod_coh: bool = True,
    epochs: int = 12,
    batch_size: int = 64,
) -> MultiScaleEEGDeepFilterNet:
    """Train MultiScaleEEGDeepFilterNet on ALL 8 epochs (person-grouped 85/15 val split, equal-cohort weights)."""
    torch.manual_seed(SEED + (101 if use_mod_coh else 55))
    rng = np.random.default_rng(SEED + (101 if use_mod_coh else 55))

    N = X_in_8.shape[0]
    perm_sub = rng.permutation(N)
    n_val_sub = max(1, int(0.15 * N))
    val_sub_set = set(perm_sub[:n_val_sub].tolist())

    X_all, T_all, sids, cs_all = build_8ep_paired_tensors(X_in_8, X_tgt_8, len_in, len_tgt, cohorts)
    is_val = np.array([s in val_sub_set for s in sids], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]

    # Equal-cohort sampling weights on training epochs
    tr_cohs = cs_all[tr_idx]
    uniq_c = sorted(set(tr_cohs.tolist()))
    w_map = {c: 1.0 / max(1, int(np.sum(tr_cohs == c))) for c in uniq_c}
    tr_w = np.array([w_map[c] for c in tr_cohs], dtype=np.float64)
    tr_w /= tr_w.sum()

    model = MultiScaleEEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    if len(va_idx) > 512:
        va_eval_idx = rng.choice(va_idx, size=512, replace=False)
    else:
        va_eval_idx = va_idx
    X_va_t = torch.from_numpy(X_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_all[va_eval_idx]).to(device)

    def _batch_loss(out_tuple: tuple[torch.Tensor, ...], x_in: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        x_hat, S_hat, S_cons, S_in = out_tuple
        base = s7.physical_loss_with_id_preservation(x_hat, x_in, tgt, S_hat, S_cons, S_in, windows, use_id_loss=True)
        if use_mod_coh:
            return base + modulation_and_coherence_loss(x_hat, tgt, win64)
        return base

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    steps_per_ep = max(1, min(len(tr_idx) // batch_size, 120))  # 6 ep x 120 x 64 = 46,080 waveforms (~4 full passes over 8x data)

    for ep in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(tr_idx, size=min(batch_size, len(tr_idx)), replace=False, p=tr_w)
            xb = torch.from_numpy(X_all[bi]).to(device)
            tb = torch.from_numpy(T_all[bi]).to(device)
            opt.zero_grad()
            yb = model(xb)
            loss = _batch_loss(yb, xb, tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for st in range(0, len(va_eval_idx), batch_size):
                ed = min(st + batch_size, len(va_eval_idx))
                yv = model(X_va_t[st:ed])
                val_losses.append(float(_batch_loss(yv, X_va_t[st:ed], T_va_t[st:ed]).item()))
        v_mean = float(np.mean(val_losses))
        if v_mean < best_val:
            best_val = v_mean
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (<=20 dev / <=12 ext per cohort)")
    parser.add_argument("--threads", type=int, default=12, help="Pure CPU threads (default 12)")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    epochs_lite = 4 if args.smoke else 20
    epochs_8ep = 3 if args.smoke else 6
    n_boot = 200 if args.smoke else 2000
    print(f"Step 15 (Full-8Ep + MultiScale Dilated + Mod/Coh Upgrade) pure CPU (threads={args.threads}, smoke={args.smoke}, ep_lite={epochs_lite}, ep_8ep={epochs_8ep})", flush=True)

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
        ke = s7.subset_for_smoke(c_ext, 12)
        c_dev, age_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], age_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], age_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    N_dev, N_ext = len(age_dev), len(age_ext)

    # Load ALL 5 frozen FMs (strictly read-only, pure CPU)
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    t1 = time.time()
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)

    M_ec_ext = s7.compute_mean_log_stft_45(X_ec_ext, lec_ext)
    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)

    W_ec_dev = s7.extract_welch_and_morphology(X_ec_dev, lec_dev)
    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)
    W_ec_ext = s7.extract_welch_and_morphology(X_ec_ext, lec_ext)
    W_eo_ext = s7.extract_welch_and_morphology(X_eo_ext, leo_ext)

    Z_ec_dev = s9.encode_all_5_fms(X_ec_dev, lec_dev, *fm_args)
    Z_eo_dev = s9.encode_all_5_fms(X_eo_dev, leo_dev, *fm_args)
    Z_ec_ext = s9.encode_all_5_fms(X_ec_ext, lec_ext, *fm_args)
    Z_eo_ext = s9.encode_all_5_fms(X_eo_ext, leo_ext, *fm_args)
    print(f"Precomputed STFT + Welch + ALL 5 Frozen FMs (dev={N_dev}, ext={N_ext}) in {time.time()-t1:.1f}s.", flush=True)

    pooled_age_dev = {bb: {a: np.zeros(N_dev, dtype=np.float64) for a in AGE_ARMS} for bb in BACKBONES}
    per_cohort_dev: dict[str, Any] = {}

    # =========================================================================
    # PART A: STRICT 4-COHORT DEV LOCO
    # =========================================================================
    for tgt_c in s7.DEV_COHORTS:
        tc = time.time()
        src_m, tgt_m = c_dev != tgt_c, c_dev == tgt_c
        c_src = c_dev[src_m]
        n_t = int(np.sum(tgt_m))

        X_inv_s = M_eo_inv_dev[src_m].reshape(-1, 720).astype(np.float64)
        X_inv_t = M_eo_inv_dev[tgt_m].reshape(-1, 720).astype(np.float64)
        Y_dm_s = dM_dev[src_m].reshape(-1, 720)
        m_eq = s7.fit_ridge_loco_cv(X_inv_s, Y_dm_s, c_src, equal_cohort=True)
        dM_eq_s = s7.predict_ridge(m_eq, X_inv_s).reshape(int(np.sum(src_m)), 16, 45)

        # Synthesize A'-2 on ALL 8 epochs of source subjects (8x training data!)
        X_ap2_s = s7.synthesize_Aprime_2(X_eo_dev[src_m], leo_dev[src_m], M_eo_dev[src_m], dM_eq_s, kappa=1.5)

        # Conservative B2_RobustGated target input (100% FM/age/target-EC blind!)
        X_inv_t_gated, kappa_t, gate_diag = s9.compute_robust_ood_gate(
            X_inv_s, c_src, W_eo_dev["patch64_cv"][src_m], X_inv_t, W_eo_dev["patch64_cv"][tgt_m], base_kappa=1.5
        )
        dM_eq_t_b2 = s7.predict_ridge(m_eq, X_inv_t_gated).reshape(n_t, 16, 45)
        X_ap2_t_b2 = s7.synthesize_Aprime_2(X_eo_dev[tgt_m], leo_dev[tgt_m], M_eo_dev[tgt_m], dM_eq_t_b2, kappa=kappa_t)

        # 1. Step 9 Lite reference (1-epoch EEGDeepFilterNet)
        m_lite = s7.train_deepfilternet(X_ap2_s, X_ec_dev[src_m], c_src, device, use_id_gate=True, epochs=epochs_lite)
        # 2. Full-8Ep + MultiScale Dilated + Base Loss (ablation)
        m_8ep_base = train_multiscale_8ep(X_ap2_s, X_ec_dev[src_m], leo_dev[src_m], lec_dev[src_m], c_src, device, use_mod_coh=False, epochs=epochs_8ep)
        # 3. Full-8Ep + MultiScale Dilated + Modulation & Coherence Loss (full upgrade)
        m_8ep_mod = train_multiscale_8ep(X_ap2_s, X_ec_dev[src_m], leo_dev[src_m], lec_dev[src_m], c_src, device, use_mod_coh=True, epochs=epochs_8ep)

        wave_map = {
            "B2_Step9_Lite": s7.apply_deepfilternet(m_lite, X_ap2_t_b2, leo_dev[tgt_m], device),
            "B2_Full8Ep_BaseLoss": s7.apply_deepfilternet(m_8ep_base, X_ap2_t_b2, leo_dev[tgt_m], device),
            "B2_Full8Ep_ModCoh": s7.apply_deepfilternet(m_8ep_mod, X_ap2_t_b2, leo_dev[tgt_m], device),
        }

        W_ec_t = {k: v[tgt_m] for k, v in W_ec_dev.items()}
        W_eo_t = {k: v[tgt_m] for k, v in W_eo_dev.items()}
        W_m, Z_m = {}, {}
        morph_out = {
            "Oracle_EC": {"kurtosis_mean": round(float(np.mean(W_ec_t["kurtosis"])), 4), "patch64_cv_mean": round(float(np.mean(W_ec_t["patch64_cv"])), 4)},
            "Direct_EO": s7.morph_and_g1(W_eo_t, W_eo_t, W_ec_t),
        }
        id_out = {
            "Direct_EO": {
                "welch165": s7.id_retrieval(W_eo_t["feat_165"], W_ec_t["feat_165"]),
                **{fm: s7.id_retrieval(Z_eo_dev[fm][tgt_m], Z_ec_dev[fm][tgt_m]) for fm in FM_NAMES},
            }
        }
        for mn in METHODS:
            W_m[mn] = s7.extract_welch_and_morphology(wave_map[mn], leo_dev[tgt_m])
            Z_m[mn] = s9.encode_all_5_fms(wave_map[mn], leo_dev[tgt_m], *fm_args)
            morph_out[mn] = s7.morph_and_g1(W_m[mn], W_eo_t, W_ec_t)
            id_out[mn] = {
                "welch165": s7.id_retrieval(W_m[mn]["feat_165"], W_ec_t["feat_165"]),
                **{fm: s7.id_retrieval(Z_m[mn][fm], Z_ec_dev[fm][tgt_m]) for fm in FM_NAMES},
            }

        bb_data = {
            "welch_165d": (W_ec_dev["feat_165"][src_m], W_eo_dev["feat_165"][src_m], W_ec_t["feat_165"], W_eo_t["feat_165"], {mn: W_m[mn]["feat_165"] for mn in METHODS}),
            "welch_si85d": (W_ec_dev["feat_si85"][src_m], W_eo_dev["feat_si85"][src_m], W_ec_t["feat_si85"], W_eo_t["feat_si85"], {mn: W_m[mn]["feat_si85"] for mn in METHODS}),
            **{fm: (Z_ec_dev[fm][src_m], Z_eo_dev[fm][src_m], Z_ec_dev[fm][tgt_m], Z_eo_dev[fm][tgt_m], {mn: Z_m[mn][fm] for mn in METHODS}) for fm in FM_NAMES},
        }
        g3_c = {}
        for bb, (F_ec_s, F_eo_s, F_ec_t, F_eo_t, F_m_dict) in bb_data.items():
            m_age = s7.fit_ridge_loco_cv(F_ec_s, age_dev[src_m], c_src, equal_cohort=False)
            F_ms = F_eo_t + np.mean(F_ec_s - F_eo_s, axis=0)[None, :]
            preds = {
                "Oracle_EC": s7.predict_ridge(m_age, F_ec_t),
                "Direct_EO": s7.predict_ridge(m_age, F_eo_t),
                "Feat_MeanShift": s7.predict_ridge(m_age, F_ms),
                **{mn: s7.predict_ridge(m_age, F_m_dict[mn]) for mn in METHODS},
            }
            for ak, pv in preds.items():
                pooled_age_dev[bb][ak][tgt_m] = pv
            g3_c[bb] = {ak: s7.eval_age(age_dev[tgt_m], preds[ak], preds["Oracle_EC"]) for ak in AGE_ARMS}

        per_cohort_dev[tgt_c] = {"n": n_t, "b2_gate_diag": gate_diag, "morph_g1": morph_out, "id_g2": id_out, "gate3": g3_c}
        print(
            f"  [DEV4 {tgt_c:8s} n={n_t:4d}, {time.time()-tc:6.1f}s] "
            f"EEGPT: Lite={g3_c['frozen_eegpt']['B2_Step9_Lite']['mae']:.2f} 8EpBase={g3_c['frozen_eegpt']['B2_Full8Ep_BaseLoss']['mae']:.2f} 8EpMod={g3_c['frozen_eegpt']['B2_Full8Ep_ModCoh']['mae']:.2f} | "
            f"LaBraM: Lite={g3_c['frozen_labram']['B2_Step9_Lite']['mae']:.2f} 8EpMod={g3_c['frozen_labram']['B2_Full8Ep_ModCoh']['mae']:.2f} | "
            f"NRVQ: Lite={g3_c['frozen_neurorvq']['B2_Step9_Lite']['mae']:.2f} 8EpMod={g3_c['frozen_neurorvq']['B2_Full8Ep_ModCoh']['mae']:.2f}",
            flush=True,
        )

    # =========================================================================
    # PART B: ONE-SHOT LOCKED EXT5 BLIND TEST (N=260)
    # =========================================================================
    t_ext = time.time()
    X_inv_all = M_eo_inv_dev.reshape(-1, 720).astype(np.float64)
    X_inv_ext = M_eo_inv_ext.reshape(-1, 720).astype(np.float64)
    m_eq_all = s7.fit_ridge_loco_cv(X_inv_all, dM_dev.reshape(-1, 720), c_dev, equal_cohort=True)
    dM_eq_all = s7.predict_ridge(m_eq_all, X_inv_all).reshape(N_dev, 16, 45)
    X_ap2_all = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_eq_all, kappa=1.5)

    m_lite_all = s7.train_deepfilternet(X_ap2_all, X_ec_dev, c_dev, device, use_id_gate=True, epochs=epochs_lite)
    m_8ep_base_all = train_multiscale_8ep(X_ap2_all, X_ec_dev, leo_dev, lec_dev, c_dev, device, use_mod_coh=False, epochs=epochs_8ep)
    m_8ep_mod_all = train_multiscale_8ep(X_ap2_all, X_ec_dev, leo_dev, lec_dev, c_dev, device, use_mod_coh=True, epochs=epochs_8ep)

    X_ap2_ext_b2 = np.zeros_like(X_eo_ext)
    ext_gate_diags: dict[str, dict[str, float]] = {}
    for ec in s7.EXT_COHORTS:
        em = c_ext == ec
        n_e = int(np.sum(em))
        X_inv_e_gated, ke, gd = s9.compute_robust_ood_gate(
            X_inv_all, c_dev, W_eo_dev["patch64_cv"], X_inv_ext[em], W_eo_ext["patch64_cv"][em], base_kappa=1.5
        )
        ext_gate_diags[ec] = gd
        dM_e_b2 = s7.predict_ridge(m_eq_all, X_inv_e_gated).reshape(n_e, 16, 45)
        X_ap2_ext_b2[em] = s7.synthesize_Aprime_2(X_eo_ext[em], leo_ext[em], M_eo_ext[em], dM_e_b2, kappa=ke)

    wave_ext = {
        "B2_Step9_Lite": s7.apply_deepfilternet(m_lite_all, X_ap2_ext_b2, leo_ext, device),
        "B2_Full8Ep_BaseLoss": s7.apply_deepfilternet(m_8ep_base_all, X_ap2_ext_b2, leo_ext, device),
        "B2_Full8Ep_ModCoh": s7.apply_deepfilternet(m_8ep_mod_all, X_ap2_ext_b2, leo_ext, device),
    }
    W_ext_m, Z_ext_m = {}, {}
    for mn in METHODS:
        W_ext_m[mn] = s7.extract_welch_and_morphology(wave_ext[mn], leo_ext)
        Z_ext_m[mn] = s9.encode_all_5_fms(wave_ext[mn], leo_ext, *fm_args)

    ext_bb_data = {
        "welch_165d": (W_ec_dev["feat_165"], W_eo_dev["feat_165"], W_ec_ext["feat_165"], W_eo_ext["feat_165"], {mn: W_ext_m[mn]["feat_165"] for mn in METHODS}),
        "welch_si85d": (W_ec_dev["feat_si85"], W_eo_dev["feat_si85"], W_ec_ext["feat_si85"], W_eo_ext["feat_si85"], {mn: W_ext_m[mn]["feat_si85"] for mn in METHODS}),
        **{fm: (Z_ec_dev[fm], Z_eo_dev[fm], Z_ec_ext[fm], Z_eo_ext[fm], {mn: Z_ext_m[mn][fm] for mn in METHODS}) for fm in FM_NAMES},
    }
    pooled_age_ext = {bb: {} for bb in BACKBONES}
    for bb, (F_ec_s, F_eo_s, F_ec_e, F_eo_e, F_m_dict) in ext_bb_data.items():
        m_age = s7.fit_ridge_loco_cv(F_ec_s, age_dev, c_dev, equal_cohort=False)
        F_ms = F_eo_e + np.mean(F_ec_s - F_eo_s, axis=0)[None, :]
        pooled_age_ext[bb] = {
            "Oracle_EC": s7.predict_ridge(m_age, F_ec_e),
            "Direct_EO": s7.predict_ridge(m_age, F_eo_e),
            "Feat_MeanShift": s7.predict_ridge(m_age, F_ms),
            **{mn: s7.predict_ridge(m_age, F_m_dict[mn]) for mn in METHODS},
        }

    ext5_per_cohort = {}
    for ec in s7.EXT_COHORTS:
        em = c_ext == ec
        W_ec_e = {k: v[em] for k, v in W_ec_ext.items()}
        W_eo_e = {k: v[em] for k, v in W_eo_ext.items()}
        ext5_per_cohort[ec] = {
            "n": int(np.sum(em)),
            "b2_gate_diag": ext_gate_diags[ec],
            "morph_g1": {
                "Oracle_EC": {"kurtosis_mean": round(float(np.mean(W_ec_e["kurtosis"])), 4), "patch64_cv_mean": round(float(np.mean(W_ec_e["patch64_cv"])), 4)},
                "Direct_EO": s7.morph_and_g1(W_eo_e, W_eo_e, W_ec_e),
                **{mn: s7.morph_and_g1({k: v[em] for k, v in W_ext_m[mn].items()}, W_eo_e, W_ec_e) for mn in METHODS},
            },
            "id_g2": {
                "Direct_EO": {
                    "welch165": s7.id_retrieval(W_eo_e["feat_165"], W_ec_e["feat_165"]),
                    **{fm: s7.id_retrieval(Z_eo_ext[fm][em], Z_ec_ext[fm][em]) for fm in FM_NAMES},
                },
                **{
                    mn: {
                        "welch165": s7.id_retrieval(W_ext_m[mn]["feat_165"][em], W_ec_e["feat_165"]),
                        **{fm: s7.id_retrieval(Z_ext_m[mn][fm][em], Z_ec_ext[fm][em]) for fm in FM_NAMES},
                    }
                    for mn in METHODS
                },
            },
            "gate3": {bb: {ak: s7.eval_age(age_ext[em], pooled_age_ext[bb][ak][em], pooled_age_ext[bb]["Oracle_EC"][em]) for ak in AGE_ARMS} for bb in BACKBONES},
        }
    print(f"Finished ONE-SHOT EXT5 Blind Test (N={N_ext}) in {time.time()-t_ext:.1f}s.", flush=True)

    # =========================================================================
    # SUMMARIES + 2,000-DRAW PAIRED BOOTSTRAP 95% CIs
    # =========================================================================
    def summarize_split(per_c: dict, pooled_age: dict, y_true: np.ndarray, cohs: list[str]) -> dict[str, Any]:
        macro_morph = {}
        for mn in ("Direct_EO", *METHODS):
            row = {
                "kurtosis": round(float(np.mean([per_c[c]["morph_g1"][mn]["kurtosis_mean"] for c in cohs])), 3),
                "patch64_cv": round(float(np.mean([per_c[c]["morph_g1"][mn]["patch64_cv_mean"] for c in cohs])), 3),
                "topo_r": round(float(np.nanmean([per_c[c]["morph_g1"][mn]["wholebrain_80d_topo_r"] for c in cohs])), 4),
                "med_rms_err": round(float(np.mean([per_c[c]["morph_g1"][mn]["uv_rms_rel_err_median"] for c in cohs])), 4),
            }
            for fm in FM_NAMES:
                short = fm.replace("frozen_", "")
                row[f"id_{short}_t1"] = round(float(np.mean([per_c[c]["id_g2"][mn][fm]["top1"] for c in cohs])), 4)
                row[f"id_{short}_t5"] = round(float(np.mean([per_c[c]["id_g2"][mn][fm]["top5"] for c in cohs])), 4)
            macro_morph[mn] = row

        g3_sum = {}
        for bb in BACKBONES:
            pa = pooled_age[bb]
            res = {ak: s7.eval_age(y_true, pa[ak], pa["Oracle_EC"]) for ak in AGE_ARMS}
            drop = res["Direct_EO"]["mae"] - res["Oracle_EC"]["mae"]
            for ak in ("Feat_MeanShift", *METHODS):
                res[ak]["pct_drop_recovered"] = round(float(100.0 * (res["Direct_EO"]["mae"] - res[ak]["mae"]) / drop), 1) if drop > 0.05 else None
            boot = {
                "ModCoh_vs_DirectEO": s7.paired_boot_mae(y_true, pa["B2_Full8Ep_ModCoh"], pa["Direct_EO"], n_boot),
                "ModCoh_vs_FeatMS": s7.paired_boot_mae(y_true, pa["B2_Full8Ep_ModCoh"], pa["Feat_MeanShift"], n_boot),
                "ModCoh_vs_Step9Lite": s7.paired_boot_mae(y_true, pa["B2_Full8Ep_ModCoh"], pa["B2_Step9_Lite"], n_boot),
                "ModCoh_vs_8EpBase": s7.paired_boot_mae(y_true, pa["B2_Full8Ep_ModCoh"], pa["B2_Full8Ep_BaseLoss"], n_boot),
                "8EpBase_vs_Step9Lite": s7.paired_boot_mae(y_true, pa["B2_Full8Ep_BaseLoss"], pa["B2_Step9_Lite"], n_boot),
                "8EpBase_vs_DirectEO": s7.paired_boot_mae(y_true, pa["B2_Full8Ep_BaseLoss"], pa["Direct_EO"], n_boot),
                "8EpBase_vs_FeatMS": s7.paired_boot_mae(y_true, pa["B2_Full8Ep_BaseLoss"], pa["Feat_MeanShift"], n_boot),
            }
            g3_sum[bb] = {"pooled": res, "boot2000": boot}
        return {"morph_and_id_macro": macro_morph, "gate3": g3_sum}

    dev4_sum = summarize_split(per_cohort_dev, pooled_age_dev, age_dev, s7.DEV_COHORTS)
    ext5_sum = summarize_split(ext5_per_cohort, pooled_age_ext, age_ext, s7.EXT_COHORTS)

    out = {
        "protocol": "step15_full8ep_modulation_upgrade_20261202",
        "smoke": bool(args.smoke),
        "threads": int(args.threads),
        "epochs_lite": int(epochs_lite),
        "epochs_8ep": int(epochs_8ep),
        "n_boot": int(n_boot),
        "elapsed_sec": round(time.time() - t0, 2),
        "dev4_n": N_dev,
        "ext5_n": N_ext,
        "backbones": list(BACKBONES),
        "methods": list(METHODS),
        "dev4_summary": dev4_sum,
        "ext5_summary": ext5_sum,
        "dev4_per_cohort": per_cohort_dev,
        "ext5_per_cohort": ext5_per_cohort,
    }
    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size} bytes) in {out['elapsed_sec']}s.", flush=True)
    else:
        print(f"SMOKE TEST PASSED in {out['elapsed_sec']}s (JSON not overwritten).", flush=True)

    def _fmt_rec(v):
        return f"{v:+.0f}%" if v is not None else "n/a"

    for tag, sm in (("DEV4 LOCO", dev4_sum), ("EXT5 BLIND", ext5_sum)):
        print(f"\n================ {tag} ================", flush=True)
        for mn, mv in sm["morph_and_id_macro"].items():
            print(
                f"  {mn:22s}: kurt={mv['kurtosis']:5.2f} cv64={mv['patch64_cv']:.3f} | "
                f"ID T1: EEGPT={mv['id_eegpt_t1']*100:4.1f}% LaBraM={mv['id_labram_t1']*100:4.1f}% "
                f"BIOT={mv['id_biot_t1']*100:4.1f}% CBraMod={mv['id_cbramod_t1']*100:4.1f}% NRVQ={mv['id_neurorvq_t1']*100:4.1f}%",
                flush=True,
            )
        for bb in BACKBONES:
            p = sm["gate3"][bb]["pooled"]
            b = sm["gate3"][bb]["boot2000"]
            print(
                f"  Gate3 [{bb:15s}] EC={p['Oracle_EC']['mae']:.2f} | EO={p['Direct_EO']['mae']:.2f} | MS={p['Feat_MeanShift']['mae']:.2f}({_fmt_rec(p['Feat_MeanShift']['pct_drop_recovered'])}) | "
                f"Step9Lite={p['B2_Step9_Lite']['mae']:.2f}({_fmt_rec(p['B2_Step9_Lite']['pct_drop_recovered'])}) | "
                f"8EpBase={p['B2_Full8Ep_BaseLoss']['mae']:.2f}({_fmt_rec(p['B2_Full8Ep_BaseLoss']['pct_drop_recovered'])}) | "
                f"8EpModCoh={p['B2_Full8Ep_ModCoh']['mae']:.2f}({p['B2_Full8Ep_ModCoh']['r']:.3f},{_fmt_rec(p['B2_Full8Ep_ModCoh']['pct_drop_recovered'])})",
                flush=True,
            )
            print(
                f"    Boot: Mod_vs_EO={b['ModCoh_vs_DirectEO']['delta_mae']:+.3f}{b['ModCoh_vs_DirectEO']['ci95']} | "
                f"Mod_vs_MS={b['ModCoh_vs_FeatMS']['delta_mae']:+.3f}{b['ModCoh_vs_FeatMS']['ci95']} | "
                f"Mod_vs_Lite={b['ModCoh_vs_Step9Lite']['delta_mae']:+.3f}{b['ModCoh_vs_Step9Lite']['ci95']} | "
                f"Mod_vs_8EpBase={b['ModCoh_vs_8EpBase']['delta_mae']:+.3f}{b['ModCoh_vs_8EpBase']['ci95']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
