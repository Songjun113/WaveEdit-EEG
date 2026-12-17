#!/usr/bin/env python3
"""
Step 24D2 (Pareto-Optimal WaveEdit-v3 Ablation across BOTH Z6 EXT5 Brain Age AND Z4 TDBRAIN ADHD + SPD/Neurophys/ID):

Why did `v3_B_DetFlow+DFN` in Step 24D hit 8/10 Rank-1 on Z6 EXT5 Brain Age, yet lose on:
  - Trace-normalized SPD manifold (2.676 vs WEv2 2.391 & Base_A 2.617),
  - Individual IAF_r (0.413 vs 0.535), Occ-Front Gr_r (0.515 vs 0.631), and Z7 ID_welch (18.5% vs 31.1%),
  - Risk of over-shrinking pathology on TDBRAIN ADHD (just like sCFM lost 10/10 to WEv2!)?

Root-cause diagnosis: `n_fft=64` (3.125 Hz coarse bins) without a fine 1 Hz subject anchor smears
the 1 Hz-resolved IAF peak and shrinks individual spectral deviations toward the DEV4 population mean.

Tests 5 clean, 100% FM-blind / label-blind / EXT5-blind candidates on BOTH EXT5 (10 models + SPD + Neurophys + ID)
AND TDBRAIN ADHD Forward (3-source LOCO, 10 models, matching Step 24C splits identically!):
  1. `v3_1_ResMLP1Hz+DFN`       : Despike + Fine 1 Hz Nonlinear ResMLP (720->720) + VarCalib + Equiv EMA DFN (NO coarse flow)
  2. `v3_2_AP2_Flow05+DFN`      : A'-2 (1 Hz Ridge) + 0.50-damped Residual DetFlow + Equiv EMA DFN
  3. `v3_3_ResMLP_OrthoFlow+DFN`: Despike + Fine 1 Hz ResMLP + Frequency-Orthogonal Non-Stationary Flow
                                  (ZERO subject-mean shift in <15.6 Hz to protect 1 Hz IAF/ID/SPD; nonlinear frame dynamics
                                   in <15.6 Hz + 0.65 nonlinear residual in 15.6-47 Hz) + Equiv EMA DFN
  4. `v3_4_ResMLP_Flow05+DFN`   : Despike + Fine 1 Hz ResMLP + 0.50-damped Residual DetFlow + Equiv EMA DFN
  5. `v3_5_FullDetFlow+DFN`     : Step 24D `v3_B` control (to verify directly whether unconstrained DetFlow loses ADHD!)
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step15_full8ep_modulation_upgrade as s15
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24d_waveedit_v3_ablation as s24d

SEED = 20261204
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
STEP24C_JSON = RES_DIR / "step24c_xyz_stage1_waveedit_v2_locked.json"


# ===========================================================================
# 1. Fine 1 Hz (16x45 = 720) Residual Nonlinear Spectral Operator (ResMLP)
# ===========================================================================

class ResidualSpectral1HzMLP(nn.Module):
    """
    Fine 1 Hz-resolution (16 ch x 45 bins = 720) nonlinear residual predictor of subject-level
    spectral shift dM_i = dM_ridge_i + f_psi(M_src_inv_i).
    Zero-initialized output head guarantees smooth residual departure from regularized LOCO Ridge!
    """
    def __init__(self, dim: int = 720, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(x))


def fit_resmlp_1hz(
    M_inv: np.ndarray,
    dM_true: np.ndarray,
    dM_ridge_oof: np.ndarray,
    c_arr: np.ndarray,
    tr_sub: np.ndarray,
    va_sub: np.ndarray,
    device: torch.device,
    epochs: int = 120,
    seed: int = SEED + 801,
):
    """Fit nonlinear residual on fine 1 Hz (720-dim) spectra with cohort balancing & va_sub early stopping."""
    torch.manual_seed(seed)
    X_all = M_inv.reshape(len(M_inv), 720).astype(np.float32)
    res_all = (dM_true - dM_ridge_oof).reshape(len(M_inv), 720).astype(np.float32)

    mu_x = X_all[tr_sub].mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_all[tr_sub].std(axis=0, keepdims=True), 1e-4)
    X_tr = torch.from_numpy((X_all[tr_sub] - mu_x) / sd_x).to(device)
    Y_tr = torch.from_numpy(res_all[tr_sub]).to(device)
    X_va = torch.from_numpy((X_all[va_sub] - mu_x) / sd_x).to(device)
    Y_va = torch.from_numpy(res_all[va_sub]).to(device)

    w_map = {c: 1.0 / max(1, int(np.sum(c_arr[tr_sub] == c))) for c in sorted(set(c_arr[tr_sub].tolist()))}
    w_tr = np.array([w_map[c] for c in c_arr[tr_sub]], dtype=np.float32)
    w_tr = w_tr / float(np.mean(w_tr))
    w_tr_t = torch.from_numpy(w_tr[:, None]).to(device)

    model = ResidualSpectral1HzMLP(720, hidden=256, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_vl, best_sd = float("inf"), copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(X_tr)
        loss = torch.mean(w_tr_t * F.smooth_l1_loss(pred, Y_tr, beta=0.35, reduction="none"))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = float(F.smooth_l1_loss(model(X_va), Y_va, beta=0.35).item())
        if vl < best_vl:
            best_vl = vl
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    return model, mu_x.astype(np.float32), sd_x.astype(np.float32)


@torch.no_grad()
def predict_resmlp_1hz(model, mu_x, sd_x, M_inv: np.ndarray, dM_ridge: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    X = ((M_inv.reshape(len(M_inv), 720).astype(np.float32) - mu_x) / sd_x)
    res = model(torch.from_numpy(X).to(device)).cpu().numpy().reshape(len(M_inv), 16, 45)
    return (dM_ridge + np.clip(res, -1.0, 1.0)).astype(np.float64)


# ===========================================================================
# 2. Calibrated & Frequency-Orthogonal Deterministic STFT Flow Application
# ===========================================================================

@torch.no_grad()
def apply_controlled_det_flow(
    model: s24.StandaloneSTFTCFM,
    X_ep: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
    mode: str = "damped_05",  # "full", "damped_05", "ortho_low_hi065"
    n_steps: int = 8,
) -> np.ndarray:
    """
    Deterministic zero-noise STFT OT-Flow with explicit physical frequency/mean control:
      - `full`: standard 1.0x delta on bins 1..15 (3.125-47 Hz)
      - `damped_05`: 0.50x residual delta on bins 1..15
      - `ortho_low_hi065`:
          * bins 1..4 (3.125-12.5 Hz, theta/alpha): STRICTLY ZERO SUBJECT-MEAN across all epochs & frames
            (delta_low -= mean_{e,tau}(delta_low)), scaled by 0.70 -> pure non-stationary transient adaptation
            with ZERO distortion to the fine 1 Hz subject IAF peak, occipital-frontal gradient, or biometric ID!
          * bins 5..15 (15.6-47 Hz, beta/gamma): 0.65x nonlinear frame-by-frame residual -> cleans EO muscle/saccade
            and adapts high-frequency brain-age beta/gamma signatures!
    """
    model.eval()
    win64 = torch.hann_window(64, device=device)
    N, _, C, T = X_ep.shape
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    for i in range(N):
        L = int(lengths[i])
        if L <= 0:
            continue
        x = X_ep[i, :L].astype(np.float32)
        x = x - np.mean(x, axis=1, keepdims=True)
        xb = torch.from_numpy(x).to(device)
        S, M0 = s24._stft_logmag_15(xb, win64)
        mr = M0.mean(dim=(1, 2), keepdim=True)
        u0 = M0 - mr
        u = u0.clone()
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0_v = torch.full((L, 1), s * dt, device=device)
            tm_v = torch.full((L, 1), (s + 0.5) * dt, device=device)
            v0 = model(u, t0_v, u0)
            vm = model(u + 0.5 * dt * v0, tm_v, u0)
            u = u + dt * vm
        delta = torch.clamp(u - u0, -2.5, 2.5).reshape(L, C, 15, -1)  # f_idx 0..14 -> STFT bins 1..15

        if mode == "damped_05":
            delta = 0.50 * delta
        elif mode == "bandsplit_hi050":
            # Strictly non-overlapping frequency-band decomposition:
            #   bins 1..4 (3.125-12.5 Hz): 0.00x (owned exclusively by 1 Hz ResMLP + <15.6 Hz Complex DFN!)
            #   bins 5..15 (15.625-46.875 Hz): 0.50x (nonlinear beta/gamma non-stationary burst residual!)
            d_low = torch.zeros_like(delta[:, :, 0:4, :])
            d_hi = 0.50 * delta[:, :, 4:15, :]
            delta = torch.cat([d_low, d_hi], dim=2)
        elif mode == "ortho_low_hi065":
            # f_idx 0..3 -> bins 1..4 (3.125, 6.25, 9.375, 12.5 Hz): zero subject-mean!
            d_low = delta[:, :, 0:4, :]
            d_low = 0.70 * (d_low - d_low.mean(dim=(0, 3), keepdim=True))
            # f_idx 4..14 -> bins 5..15 (15.6..47 Hz): bounded nonlinear residual
            d_hi = 0.65 * delta[:, :, 4:15, :]
            delta = torch.cat([d_low, d_hi], dim=2)
        elif mode != "full":
            raise ValueError(mode)

        S_mod = S.clone()
        S_mod[:, :, 1:16, :] = S[:, :, 1:16, :] * torch.exp(delta)
        y = torch.istft(S_mod.reshape(L * C, 33, -1), n_fft=64, hop_length=16, win_length=64, window=win64, length=T).reshape(L, C, T)
        y = y - y.mean(dim=1, keepdim=True)
        X_out[i, :L] = y.cpu().numpy().astype(np.float32)
    return X_out


# ===========================================================================
# 3. Fit & Synthesize All 5 WaveEdit-v3 Pareto Candidates on Any Source Pool
# ===========================================================================

def fit_v3_bundle(X_eo_raw, X_ec_raw, leo_raw, lec_raw, c_raw, pid_raw, device, tag: str):
    ok = s24c.rail_qc_subject_mask(X_eo_raw, leo_raw, X_ec_raw, lec_raw, max_std=100.0, min_std=0.5)
    X_eo_s, X_ec_s, leo_s, lec_s, c_s, pid_s = X_eo_raw[ok], X_ec_raw[ok], leo_raw[ok], lec_raw[ok], c_raw[ok], pid_raw[ok]
    print(f"  [{tag}] Rail-QC kept {len(c_s)}/{len(c_raw)} source subjects.", flush=True)

    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    for c in sorted(set(c_s.tolist())):
        ic = np.where(c_s == c)[0]
        up = rng.permutation(np.unique(pid_s[ic]))
        va_p = set(up[: max(1, int(round(0.15 * len(up))))].tolist())
        for ii in ic:
            (va_l if int(pid_s[ii]) in va_p else tr_l).append(int(ii))
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)

    M_ec_s = s7.compute_mean_log_stft_45(X_ec_s, lec_s)
    M_eo_s = s7.compute_mean_log_stft_45(X_eo_s, leo_s)
    M_eo_inv_s = M_eo_s - np.mean(M_eo_s, axis=(1, 2), keepdims=True)
    dM_s = (M_ec_s - M_eo_s).astype(np.float64)

    # Ridge front-end (exact Step 24C)
    m_ridge_tr = s7.fit_ridge_loco_cv(M_eo_inv_s[tr_sub].reshape(-1, 720), dM_s[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_r_tr = s7.predict_ridge(m_ridge_tr, M_eo_inv_s[tr_sub].reshape(-1, 720)).reshape(len(tr_sub), 16, 45)
    dM_r_va = s7.predict_ridge(m_ridge_tr, M_eo_inv_s[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    mu_cal_r, sc_cal_r = s21.fit_alpha_var_calib(dM_s[tr_sub], dM_r_tr)
    m_ridge_all = s7.fit_ridge_loco_cv(M_eo_inv_s.reshape(-1, 720), dM_s.reshape(-1, 720), c_s, equal_cohort=True)

    # Fine 1 Hz Nonlinear ResMLP front-end (trained on residual dM - dM_ridge!)
    dM_r_oof = np.zeros_like(dM_s)
    dM_r_oof[tr_sub] = dM_r_tr
    dM_r_oof[va_sub] = dM_r_va
    resmlp, mu_x, sd_x = fit_resmlp_1hz(M_eo_inv_s, dM_s, dM_r_oof, c_s, tr_sub, va_sub, device, epochs=120, seed=SEED + 801)
    dM_mlp_tr = predict_resmlp_1hz(resmlp, mu_x, sd_x, M_eo_inv_s[tr_sub], dM_r_tr, device)
    dM_mlp_va = predict_resmlp_1hz(resmlp, mu_x, sd_x, M_eo_inv_s[va_sub], dM_r_va, device)
    mu_cal_m, sc_cal_m = s21.fit_alpha_var_calib(dM_s[tr_sub], dM_mlp_tr)

    # Synthesize tr/va front-ends
    X_ap2_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo_s[tr_sub], dM_r_tr, kappa=1.5)
    X_ap2_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo_s[va_sub], dM_r_va, kappa=1.5)
    X_mlp_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo_s[tr_sub], dM_mlp_tr, kappa=1.5)
    X_mlp_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo_s[va_sub], dM_mlp_va, kappa=1.5)
    X_dsp_s = s24.apply_car(s7.apply_short_window_compression(X_eo_s, leo_s, kappa=1.5), leo_s)

    # 1. v3_1: ResMLP1Hz + Equiv EMA DFN (no coarse flow!)
    m_dfn_v31 = s24c.train_waveedit_v2_equiv_ema(
        X_mlp_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_mlp_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=12, ema_decay=0.99, is_reverse=False, seed=SEED + 811,
    )

    # 2. v3_2: A'-2 + 0.50*DetFlow + Equiv EMA DFN
    n_tr, n_va = len(tr_sub), len(va_sub)
    m_flow_ap2 = s24.train_standalone_stft_cfm(
        np.concatenate([X_ap2_tr, X_ap2_va]), np.concatenate([X_ec_s[tr_sub], X_ec_s[va_sub]]),
        np.concatenate([leo_s[tr_sub], leo_s[va_sub]]), np.concatenate([lec_s[tr_sub], lec_s[va_sub]]),
        np.concatenate([c_s[tr_sub], c_s[va_sub]]), np.arange(n_tr), np.arange(n_tr, n_tr + n_va),
        device, epochs=18, seed=SEED + 812,
    )
    X_ap2f05_tr = apply_controlled_det_flow(m_flow_ap2, X_ap2_tr, leo_s[tr_sub], device, mode="damped_05")
    X_ap2f05_va = apply_controlled_det_flow(m_flow_ap2, X_ap2_va, leo_s[va_sub], device, mode="damped_05")
    m_dfn_v32 = s24c.train_waveedit_v2_equiv_ema(
        X_ap2f05_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_ap2f05_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=12, ema_decay=0.99, is_reverse=False, seed=SEED + 813,
    )

    # 3 & 4. Shared residual flow on ResMLP1Hz -> OrthoFlow (`v3_3`) and Damped 0.50 (`v3_4`)
    m_flow_mlp = s24.train_standalone_stft_cfm(
        np.concatenate([X_mlp_tr, X_mlp_va]), np.concatenate([X_ec_s[tr_sub], X_ec_s[va_sub]]),
        np.concatenate([leo_s[tr_sub], leo_s[va_sub]]), np.concatenate([lec_s[tr_sub], lec_s[va_sub]]),
        np.concatenate([c_s[tr_sub], c_s[va_sub]]), np.arange(n_tr), np.arange(n_tr, n_tr + n_va),
        device, epochs=18, seed=SEED + 814,
    )
    X_orth_tr = apply_controlled_det_flow(m_flow_mlp, X_mlp_tr, leo_s[tr_sub], device, mode="ortho_low_hi065")
    X_orth_va = apply_controlled_det_flow(m_flow_mlp, X_mlp_va, leo_s[va_sub], device, mode="ortho_low_hi065")
    m_dfn_v33 = s24c.train_waveedit_v2_equiv_ema(
        X_orth_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_orth_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=12, ema_decay=0.99, is_reverse=False, seed=SEED + 815,
    )
    X_mf05_tr = apply_controlled_det_flow(m_flow_mlp, X_mlp_tr, leo_s[tr_sub], device, mode="damped_05")
    X_mf05_va = apply_controlled_det_flow(m_flow_mlp, X_mlp_va, leo_s[va_sub], device, mode="damped_05")
    m_dfn_v34 = s24c.train_waveedit_v2_equiv_ema(
        X_mf05_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_mf05_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=12, ema_decay=0.99, is_reverse=False, seed=SEED + 816,
    )

    # 5. Control: v3_5 (Step 24D `v3_B`: Despike + Full DetFlow + DFN)
    m_flow_dsp = s24.train_standalone_stft_cfm(X_dsp_s, X_ec_s, leo_s, lec_s, c_s, tr_sub, va_sub, device, epochs=18, seed=SEED + 817)
    X_fl_tr = apply_controlled_det_flow(m_flow_dsp, X_dsp_s[tr_sub], leo_s[tr_sub], device, mode="full")
    X_fl_va = apply_controlled_det_flow(m_flow_dsp, X_dsp_s[va_sub], leo_s[va_sub], device, mode="full")
    m_dfn_v35 = s24c.train_waveedit_v2_equiv_ema(
        X_fl_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_fl_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=12, ema_decay=0.99, is_reverse=False, seed=SEED + 818,
    )

    return {
        "ok": ok,
        "m_ridge_all": m_ridge_all, "mu_cal_r": mu_cal_r, "sc_cal_r": sc_cal_r,
        "resmlp": resmlp, "mu_x": mu_x, "sd_x": sd_x, "mu_cal_m": mu_cal_m, "sc_cal_m": sc_cal_m,
        "m_dfn_v31": m_dfn_v31,
        "m_flow_ap2": m_flow_ap2, "m_dfn_v32": m_dfn_v32,
        "m_flow_mlp": m_flow_mlp, "m_dfn_v33": m_dfn_v33, "m_dfn_v34": m_dfn_v34,
        "m_flow_dsp": m_flow_dsp, "m_dfn_v35": m_dfn_v35,
    }


def synth_v3_bundle(X_eo: np.ndarray, L_eo: np.ndarray, b: dict, device: torch.device) -> dict:
    M_eo = s7.compute_mean_log_stft_45(X_eo, L_eo)
    M_eo_inv = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    dM_r = s7.predict_ridge(b["m_ridge_all"], M_eo_inv.reshape(len(L_eo), 720)).reshape(len(L_eo), 16, 45)
    dM_r_cal = s21.apply_alpha_var_calib(dM_r, b["mu_cal_r"], b["sc_cal_r"])
    dM_m = predict_resmlp_1hz(b["resmlp"], b["mu_x"], b["sd_x"], M_eo_inv, dM_r, device)
    dM_m_cal = s21.apply_alpha_var_calib(dM_m, b["mu_cal_m"], b["sc_cal_m"])

    X_ap2 = s7.synthesize_Aprime_2(X_eo, L_eo, M_eo, dM_r_cal, kappa=1.5)
    X_mlp = s7.synthesize_Aprime_2(X_eo, L_eo, M_eo, dM_m_cal, kappa=1.5)
    X_dsp = s24.apply_car(s7.apply_short_window_compression(X_eo, L_eo, kappa=1.5), L_eo)

    w_v31 = q_eq.apply_waveedit_equiv(b["m_dfn_v31"], X_mlp, L_eo, device)
    w_v32 = q_eq.apply_waveedit_equiv(b["m_dfn_v32"], apply_controlled_det_flow(b["m_flow_ap2"], X_ap2, L_eo, device, mode="damped_05"), L_eo, device)
    w_v33 = q_eq.apply_waveedit_equiv(b["m_dfn_v33"], apply_controlled_det_flow(b["m_flow_mlp"], X_mlp, L_eo, device, mode="ortho_low_hi065"), L_eo, device)
    w_v34 = q_eq.apply_waveedit_equiv(b["m_dfn_v34"], apply_controlled_det_flow(b["m_flow_mlp"], X_mlp, L_eo, device, mode="damped_05"), L_eo, device)
    w_v35 = q_eq.apply_waveedit_equiv(b["m_dfn_v35"], apply_controlled_det_flow(b["m_flow_dsp"], X_dsp, L_eo, device, mode="full"), L_eo, device)
    return {
        "v3_1_ResMLP1Hz": w_v31,
        "v3_2_AP2_Fl05": w_v32,
        "v3_3_OrthoFlow": w_v33,
        "v3_4_MLP_Fl05": w_v34,
        "v3_5_FullFlow": w_v35,
    }


def eval_adhd_fast_all10(X_ec, L_ec, waves_cands, L_eo, y, groups, F_ec, F_cands, device, seed=SEED + 301):
    """Exact same 5-fold splits & classifiers as Step 24C `eval_5fold_classification_all10` (no bootstrap for speed)."""
    n = len(y)
    if groups is not None and len(np.unique(groups)) < n:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(n), y, groups))
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(n), y))

    cnames = list(waves_cands.keys())
    out = {}
    for bb in s24.FEAT_BACKBONES:
        probs = {k: np.zeros(n, dtype=np.float64) for k in cnames}
        for tr, te in folds:
            clf = s24.fit_logreg_cv(F_ec[bb][tr], y[tr], groups[tr] if groups is not None else None)
            for k in cnames:
                probs[k][te] = s24.predict_proba_clf(clf, F_cands[k][bb][te])
        out[bb] = {k: float(roc_auc_score(y, probs[k])) for k in cnames}

    for arch in s24.CNNS:
        probs = {k: np.zeros(n, dtype=np.float64) for k in cnames}
        for fi, (tr, te) in enumerate(folds):
            m, sc, ym, ys = s24c.train_cnn_unified(arch, X_ec[tr], L_ec[tr], y[tr], "clf", device, epochs=25, seed=seed + 100 * fi, groups_tr=(groups[tr] if groups is not None else None))
            for k in cnames:
                pk, _ = s24.infer_eeg_cnn(m, sc, ym, ys, waves_cands[k][te], L_eo[te], "clf", device)
                probs[k][te] = pk
        out[arch] = {k: float(roc_auc_score(y, probs[k])) for k in cnames}
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s24c_ref = json.loads(STEP24C_JSON.read_text(encoding="utf-8"))
    print(f"=== Step 24D2: Pareto-Optimal WaveEdit-v3 Audit (EXT5 10-Model + SPD/ID/Neurophys + TDBRAIN ADHD 10-Model) | device={device} ===", flush=True)

    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, age_dev, pid_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64), d4["anon_person_id"].astype(int)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)
    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    # PART 1: DEV4 -> EXT5 (Brain Age + SPD + Neurophys + ID)
    print("\n[Part 1] Fitting 5 WaveEdit-v3 Pareto Candidates on DEV4 (equal Rail-QC)...", flush=True)
    b_dev = fit_v3_bundle(X_eo_dev, X_ec_dev, leo_dev, lec_dev, c_dev, pid_dev, device, "DEV4")
    ok_dev = b_dev["ok"]
    cands_ext = synth_v3_bundle(X_eo_ext, leo_ext, b_dev, device)

    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev[ok_dev], lec_dev[ok_dev], shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_dev[i]) for i in range(len(cov_ec_dev))], axis=0).reshape(len(cov_ec_dev), -1)
    cov_ec_dev_n = s24._trace_norm_covs(cov_ec_dev)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_dev_n[i]) for i in range(len(cov_ec_dev_n))], axis=0).reshape(len(cov_ec_dev_n), -1)
    cov_ec_ext = s14.compute_spd_covariances(X_ec_ext, lec_ext, shrink=0.05)
    log_ec_ext = np.stack([s14._spd_log(cov_ec_ext[i]) for i in range(len(cov_ec_ext))], axis=0).reshape(len(cov_ec_ext), -1)
    d_real_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext**2,1,keepdims=True)+np.sum(log_ref_dev_ec**2,1,keepdims=True).T-2*(log_ec_ext@log_ref_dev_ec.T),0)),axis=1)))
    cov_ec_ext_n = s24._trace_norm_covs(cov_ec_ext)
    log_ec_ext_n = np.stack([s14._spd_log(cov_ec_ext_n[i]) for i in range(len(cov_ec_ext_n))], axis=0).reshape(len(cov_ec_ext_n), -1)
    d_real_norm_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext_n**2,1,keepdims=True)+np.sum(log_ref_dev_ec_norm**2,1,keepdims=True).T-2*(log_ec_ext_n@log_ref_dev_ec_norm.T),0)),axis=1)))

    F_ec_s = s24.encode_8_feature_backbones(X_ec_dev[ok_dev], lec_dev[ok_dev], spd_ref_dev, fm_args)
    F_ec_ext = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_cands_ext = {k: s24.encode_8_feature_backbones(w, leo_ext, spd_ref_dev, fm_args) for k, w in cands_ext.items()}
    m_eg, sc_e, ym_e, ys_e = s24c.train_cnn_unified("EEGNet", X_ec_dev[ok_dev], lec_dev[ok_dev], age_dev[ok_dev], "reg", device, epochs=35, seed=SEED, groups_tr=pid_dev[ok_dev])
    m_sc, sc_s, ym_s, ys_s = s24c.train_cnn_unified("ShallowConvNet", X_ec_dev[ok_dev], lec_dev[ok_dev], age_dev[ok_dev], "reg", device, epochs=25, seed=SEED, groups_tr=pid_dev[ok_dev])

    cnames = list(cands_ext.keys())
    print("\n=== 1. Z6 EXT5 BRAIN AGE MAE (vs Step 24C Ref) ===")
    print(f"{'Model':15s} | {'Orac':>5s} | {'sCFM':>5s} | {'WEv2':>5s} | " + " | ".join(f"{k[:11]:>11s}" for k in cnames))
    print("-" * 108)
    win_z6 = {k: 0 for k in cnames}
    for bb in s24.ALL_10_MODELS:
        ref = s24c_ref["z6_leaderboard_summary"][bb]
        b3 = min(ref[k] for k in ("Raw_mae", "FastICA_mae", "ASR_mae", "Despike_mae", "Base_A_mae", "CycleGAN_mae", "VQ_VAE_mae", "Standalone_CFM_mae"))
        vals = {}
        if bb in ("EEGNet", "ShallowConvNet"):
            m_c, sc_c, ym_c, ys_c = (m_eg, sc_e, ym_e, ys_e) if bb == "EEGNet" else (m_sc, sc_s, ym_s, ys_s)
            for k in cnames:
                pk, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, cands_ext[k], leo_ext, "reg", device)
                vals[k] = float(np.mean(np.abs(pk - age_ext)))
        else:
            m_age = s7.fit_ridge_loco_cv(F_ec_s[bb], age_dev[ok_dev], c_dev[ok_dev], equal_cohort=False)
            for k in cnames:
                vals[k] = float(np.mean(np.abs(s7.predict_ridge(m_age, F_cands_ext[k][bb]) - age_ext)))
        for k, v in vals.items():
            if v < b3:
                win_z6[k] += 1
        print(f"{bb:15s} | {ref['Oracle_EC_mae']:5.2f} | {ref['Standalone_CFM_mae']:5.2f} | {ref['WaveEdit_ZS_mae']:5.2f} | " + " | ".join(f"{vals[k]:11.2f}" for k in cnames))
    print("Z6 Rank-1 Wins vs ALL 8 Step 24C 3rd-Party Competitors:", win_z6)

    print("\n=== 2. EXT5 SPD MANIFOLD (Gate 3 Ref: Base_A 2.941/n=2.617, sCFM 2.911/n=2.783, WEv2 2.669/n=2.391) & NEUROPHYS & Z7 ID ===")
    for k in cnames:
        w = cands_ext[k]
        sp = s24.compute_spd_manifold_audit(w, leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med)
        np_d = s24.compute_individual_neurophys_r(w, leo_ext, X_ec_ext, lec_ext)
        id_w = round(s7.id_retrieval(F_cands_ext[k]["welch_165d"], F_ec_ext["welch_165d"])["top1"] * 100, 1)
        id_s = round(s7.id_retrieval(F_cands_ext[k]["riemannian_spd"], F_ec_ext["riemannian_spd"])["top1"] * 100, 1)
        id_e = round(s7.id_retrieval(F_cands_ext[k]["frozen_eegpt"], F_ec_ext["frozen_eegpt"])["top1"] * 100, 1)
        id_l = round(s7.id_retrieval(F_cands_ext[k]["frozen_labram"], F_ec_ext["frozen_labram"])["top1"] * 100, 1)
        g3 = (sp["paired_le_dist_mean"] < 2.911) and (sp["paired_le_dist_norm_mean"] < 2.617)
        print(f"  {k:16s} | G3={str(g3):5s} | SPD={sp['paired_le_dist_mean']:.3f}(n={sp['paired_le_dist_norm_mean']:.3f}) NN={sp['nn_dist_ratio_vs_real_ec']:.3f}(n={sp['nn_dist_ratio_norm_vs_real_ec']:.3f}) | IAF_r={np_d['iaf_subject_r']:.3f} Pk_r={np_d['periodic_alpha_peak_subject_r']:.3f} Gr_r={np_d['occ_front_grad_subject_r']:.3f} | ID={id_w}/{id_s}/{id_e}/{id_l}%")

    # PART 2: TDBRAIN ADHD Forward (3-Source LOCO, ALL 10 Models!)
    print("\n[Part 2] Fitting 3-Source LOCO Editors & Evaluating Z4 TDBRAIN ADHD Forward (EO->EC, ALL 10 Models)...", flush=True)
    m_3src = c_dev != "tdbrain"
    b_3src = fit_v3_bundle(X_eo_dev[m_3src], X_ec_dev[m_3src], leo_dev[m_3src], lec_dev[m_3src], c_dev[m_3src], pid_dev[m_3src], device, "3SRC")
    ok_3 = b_3src["ok"]
    spd_ref_3 = s14.riemannian_mean(s14.compute_spd_covariances(X_ec_dev[m_3src][ok_3], lec_dev[m_3src][ok_3], shrink=0.05))

    m_adhd = (c_dev == "tdbrain") & ((lbl_dev == "ADHD") | (lbl_dev == "HC"))
    X_ec_ad, L_ec_ad, X_eo_ad, L_eo_ad = X_ec_dev[m_adhd], lec_dev[m_adhd], X_eo_dev[m_adhd], leo_dev[m_adhd]
    y_ad, pid_ad = (lbl_dev[m_adhd] == "ADHD").astype(int), pid_dev[m_adhd]
    g_ad = pid_ad if len(np.unique(pid_ad)) < len(y_ad) else None

    cands_ad = synth_v3_bundle(X_eo_ad, L_eo_ad, b_3src, device)
    F_ec_ad = s24.encode_8_feature_backbones(X_ec_ad, L_ec_ad, spd_ref_3, fm_args)
    F_cands_ad = {k: s24.encode_8_feature_backbones(w, L_eo_ad, spd_ref_3, fm_args) for k, w in cands_ad.items()}
    ad_res = eval_adhd_fast_all10(X_ec_ad, L_ec_ad, cands_ad, L_eo_ad, y_ad, g_ad, F_ec_ad, F_cands_ad, device, seed=SEED + 301)

    print("\n=== 3. Z4 TDBRAIN ADHD FORWARD (EO->EC) AUROC (vs Step 24C Ref) ===")
    print(f"{'Model':15s} | {'Orac':>5s} | {'Raw':>5s} | {'sCFM':>5s} | {'WEv2':>5s} | " + " | ".join(f"{k[:11]:>11s}" for k in cnames))
    print("-" * 116)
    win_ad_scfm = {k: 0 for k in cnames}
    for bb in s24.ALL_10_MODELS:
        ref = s24c_ref["z4_tdbrain_adhd_fwd"][bb]["arms"]
        for k in cnames:
            if ad_res[bb][k] > ref["Standalone_CFM"]["auroc"]:
                win_ad_scfm[k] += 1
        print(f"{bb:15s} | {ref['Oracle_Target']['auroc']:5.3f} | {ref['Raw_Mismatched']['auroc']:5.3f} | {ref['Standalone_CFM']['auroc']:5.3f} | {ref['WaveEdit_ZS']['auroc']:5.3f} | " + " | ".join(f"{ad_res[bb][k]:11.3f}" for k in cnames))
    print("ADHD Fwd Wins vs Standalone_CFM:", win_ad_scfm)
    print(f"DONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
