#!/usr/bin/env python3
"""
Step 24D (First-Principles Unified Architecture Ablation: WaveEdit-v3):

Why did `Step 24C` (fair rail-QC parity) split ALL 10 models cleanly between ONLY two methods:
  - `WaveEdit-v2` won 10/10 vs Raw/FastICA/ASR/Despike/Base_A/CycleGAN/VQ_VAE, 10/10 vs sCFM on TDBRAIN ADHD,
    and #1 unanimous sweep on SPD Manifold, IAF/Peak/Grad r, and Biometric ID;
  - `Standalone_CFM` (`sCFM`) beat `WaveEdit-v2` on 6/10 EXT5 Brain Age models (welch_165d, riemannian_spd,
    EEGNet, ShallowConvNet, BIOT, CBraMod) because `sCFM` learns a NONLINEAR multi-channel 3-47 Hz
    spectral-temporal operator from 17,000 epochs, whereas `WaveEdit-v2`'s front-end was LINEAR Ridge (720->720)
    and its DeepFilterNet froze >=15.6 Hz magnitude via `g_freq ~= 0.05` + `loss_hi_env`!

Tests TWO clean, 100% FM-blind / age-blind / EXT5-blind `WaveEdit-v3` candidates on exact Step 24C Rail-QC data:
  - `v3_A` (Decoupled Mag/Phase Gates + Wider MultiScaleDFN):
      Keeps A'-2 front-end, separates `g_mag` (learnable across full 0-47 Hz, max |dg|=1.2) from `g_phase`
      (locked <15.6 Hz to protect biometric phase fingerprints), drops `loss_hi_env` (keeps `loss_hi_phase`),
      hidden=64, Scale-Equivariant + Weight-EMA.
  - `v3_B` (Unified Deterministic Spectral-Flow + Consistency-Constrained Complex DeepFilter):
      Stage 1: Ocular despiking (`kappa=1.5`) + Deterministic (zero-noise!) Nonlinear Multi-Channel STFT
               OT-Flow Front-End (1-47 Hz, 8-step midpoint ODE with zero random noise -> exact deterministic
               nonlinear spectral-temporal target!), replacing Linear Ridge!
      Stage 2: Scale-Equivariant Consistency-Constrained Complex DeepFilterNet (phase-locked <15.6 Hz,
               ModCoh_NoACF, STFT consistency P_C, CAR, Weight-EMA) refining phase, coherence & morphology!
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
from sklearn.model_selection import StratifiedKFold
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
import step20a_patch_step15_and_step18 as s20a
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_diag_eegnet_and_ema as d_eg
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c

SEED = 20261204
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
STEP24C_JSON = RES_DIR / "step24c_xyz_stage1_waveedit_v2_locked.json"


# ===========================================================================
# Candidate v3_A: Decoupled Magnitude (0-47 Hz) / Phase (<15.6 Hz) DeepFilterNet
# ===========================================================================

class WaveEditV3DecoupledNet(nn.Module):
    """
    Scale-Equivariant Multi-Scale DeepFilterNet with DECOUPLED magnitude and phase gates:
      - `g_mag`: active across full 0-47 Hz (bins 0..15) so nonlinear cross-channel/cross-frequency
        spectral adaptation is NOT bottlenecked by linear Ridge in beta/gamma or alpha!
      - `g_phase`: strictly locked to <15.6 Hz (bins 0..5) so >=15.6 Hz individual phase fingerprints
        remain untouched!
      - Exact input-RMS scale equivariance + differentiable STFT consistency projection P_C + CAR.
    """
    def __init__(self, n_ch: int = 16, hidden: int = 64, n_taps: int = 5):
        super().__init__()
        self.n_ch = n_ch
        self.n_taps = n_taps
        self.pad_t = n_taps // 2
        self.in_conv = nn.Sequential(
            nn.Conv2d(2 * n_ch, hidden, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.b1 = nn.Sequential(nn.Conv2d(hidden, hidden, kernel_size=(3, 5), padding=(1, 2), dilation=(1, 1)), nn.GroupNorm(8, hidden), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv2d(hidden, hidden, kernel_size=(3, 5), padding=(1, 4), dilation=(1, 2)), nn.GroupNorm(8, hidden), nn.GELU())
        self.b3 = nn.Sequential(nn.Conv2d(hidden, hidden, kernel_size=(3, 5), padding=(1, 8), dilation=(1, 4)), nn.GroupNorm(8, hidden), nn.GELU())
        self.gain_head = nn.Conv2d(hidden, n_ch, kernel_size=1)
        self.df_re_head = nn.Conv2d(hidden, n_ch * n_taps, kernel_size=1)
        self.df_im_head = nn.Conv2d(hidden, n_ch * n_taps, kernel_size=1)
        for h in (self.gain_head, self.df_re_head, self.df_im_head):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

        # Decoupled gates!
        mag_init = torch.full((1, n_ch, 33, 1), -2.5)
        mag_init[:, :, 0:16, :] = 1.2  # 0..47 Hz active for nonlinear magnitude editing!
        self.mag_gate_logit = nn.Parameter(mag_init)

        ph_init = torch.full((1, n_ch, 33, 1), -3.0)
        ph_init[:, :, 0:5, :] = 1.7    # 0..12.5 Hz phase filtering
        ph_init[:, :, 5:6, :] = -0.6   # 15.6 Hz transition
        self.phase_gate_logit = nn.Parameter(ph_init)
        self.register_buffer("hann64", torch.hann_window(64))

    def forward(self, x_in: torch.Tensor):
        B, C, T = x_in.shape
        rms = torch.sqrt(x_in.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6).clamp(min=1e-3)
        xn = x_in / rms
        S = torch.stft(xn.reshape(B * C, T), n_fft=64, hop_length=16, window=self.hann64, return_complex=True)
        _, F_bins, T_f = S.shape
        S = S.reshape(B, C, F_bins, T_f)

        log_mag = torch.log(S.abs() + 1e-6)
        med_lm = torch.median(log_mag, dim=-1, keepdim=True).values
        feat = torch.cat([log_mag - log_mag.mean(dim=(2, 3), keepdim=True), log_mag - med_lm], dim=1)
        h = self.in_conv(feat)
        h = h + 0.5 * self.b1(h)
        h = h + 0.5 * self.b2(h)
        h = h + 0.5 * self.b3(h)

        g_mag = torch.sigmoid(self.mag_gate_logit)
        g_ph = torch.sigmoid(self.phase_gate_logit)
        dg = 1.2 * torch.tanh(self.gain_head(h)) * g_mag
        S_g = S * torch.exp(dg)

        w_re = 0.22 * torch.tanh(self.df_re_head(h)).reshape(B, C, self.n_taps, F_bins, T_f)
        w_im = 0.22 * torch.tanh(self.df_im_head(h)).reshape(B, C, self.n_taps, F_bins, T_f)
        S_re_pad = F.pad(S_g.real, (self.pad_t, self.pad_t, 0, 0), mode="reflect")
        S_im_pad = F.pad(S_g.imag, (self.pad_t, self.pad_t, 0, 0), mode="reflect")
        S_u_re = S_re_pad.unfold(dimension=-1, size=self.n_taps, step=1).permute(0, 1, 4, 2, 3)
        S_u_im = S_im_pad.unfold(dimension=-1, size=self.n_taps, step=1).permute(0, 1, 4, 2, 3)
        df_re = (w_re * S_u_re - w_im * S_u_im).sum(dim=2)
        df_im = (w_re * S_u_im + w_im * S_u_re).sum(dim=2)
        S_hat = S_g + g_ph * torch.complex(df_re, df_im)

        xh_n = torch.istft(S_hat.reshape(B * C, F_bins, T_f), n_fft=64, hop_length=16, window=self.hann64, length=T).reshape(B, C, T)
        xh_n = xh_n - xh_n.mean(dim=1, keepdim=True)
        S_cons = torch.stft(xh_n.reshape(B * C, T), n_fft=64, hop_length=16, window=self.hann64, return_complex=True).reshape(B, C, F_bins, T_f)
        return xh_n * rms, S_hat, S_cons, S, rms


def train_v3_decoupled(
    X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr,
    X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va,
    device, epochs=14, batch_size=64, ema_decay=0.99, drop_hi_env=True, seed=SEED,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X_tr_all, T_tr_all, _, cs_tr_all = s15.build_8ep_paired_tensors(X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr)
    X_va_all, T_va_all, _, _ = s15.build_8ep_paired_tensors(X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va)

    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr_all == c))) for c in sorted(set(cs_tr_all.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr_all], dtype=np.float64)
    tr_w /= tr_w.sum()

    steps_per_ep = max(1, min(len(X_tr_all) // batch_size, 150))
    va_eval_idx = rng.choice(len(X_va_all), size=min(1024, len(X_va_all)), replace=False)
    X_va_t, T_va_t = torch.from_numpy(X_va_all[va_eval_idx]).to(device), torch.from_numpy(T_va_all[va_eval_idx]).to(device)
    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    def _loss(xh_n, xb_n, tb_n, sh_n, sc_n, si_n):
        base = s7.physical_loss_with_id_preservation(xh_n, xb_n, tb_n, sh_n, sc_n, si_n, windows, use_id_loss=False)
        # Keep spatial correlation & >=15.6 Hz PHASE fingerprint, but do NOT pin >=15.6 Hz envelope to linear Ridge!
        def _corr16(x):
            xc = x - x.mean(dim=-1, keepdim=True)
            xn = xc / torch.sqrt((xc * xc).sum(dim=-1, keepdim=True) + 1e-6)
            return torch.bmm(xn, xn.transpose(1, 2))
        l_cov = F.l1_loss(_corr16(xh_n), _corr16(xb_n))
        Sh_hi, Si_hi = sc_n[:, :, 5:16, :], si_n[:, :, 5:16, :]
        cos_p = (Sh_hi.real * Si_hi.real + Sh_hi.imag * Si_hi.imag) / (Sh_hi.abs() * Si_hi.abs() + 1e-6)
        l_hi_p = torch.mean(1.0 - cos_p)
        l_hi_e = torch.tensor(0.0, device=xh_n.device) if drop_hi_env else F.l1_loss(torch.log(Sh_hi.abs() + 1e-5), torch.log(Si_hi.abs() + 1e-5))
        return base + 0.15 * l_cov + 0.20 * l_hi_p + 0.15 * l_hi_e + s20a.mod_coh_loss_configurable(xh_n, tb_n, win64, use_acf=False)

    model = WaveEditV3DecoupledNet(n_ch=16, hidden=64, n_taps=5).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())

    step_cnt = 0
    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(len(X_tr_all), size=min(batch_size, len(X_tr_all)), replace=False, p=tr_w)
            xb, tb = torch.from_numpy(X_tr_all[bi]).to(device), torch.from_numpy(T_tr_all[bi]).to(device)
            opt.zero_grad()
            xh, sh_n, sc_n, si_n, rms = model(xb)
            loss = _loss(xh / rms, xb / rms, tb / rms, sh_n, sc_n, si_n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step_cnt += 1
            d = min(ema_decay, (1.0 + step_cnt) / (10.0 + step_cnt))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)
        sched.step()
        ema_model.eval()
        vls = []
        with torch.no_grad():
            for st in range(0, len(va_eval_idx), batch_size):
                ed = min(st + batch_size, len(va_eval_idx))
                xh, sh_n, sc_n, si_n, rms = ema_model(X_va_t[st:ed])
                vls.append(float(_loss(xh / rms, X_va_t[st:ed] / rms, T_va_t[st:ed] / rms, sh_n, sc_n, si_n).item()))
        if float(np.mean(vls)) < best_val:
            best_val = float(np.mean(vls))
            best_state = copy.deepcopy(ema_model.state_dict())
    ema_model.load_state_dict(best_state)
    ema_model.eval()
    return ema_model


# ===========================================================================
# Candidate v3_B: Deterministic Zero-Noise Nonlinear Spectral-Flow Front-End + Complex DeepFilter
# ===========================================================================

@torch.no_grad()
def apply_deterministic_stft_flow(
    model: s24.StandaloneSTFTCFM, X_ep: np.ndarray, lengths: np.ndarray, device: torch.device, n_steps: int = 8
) -> np.ndarray:
    """
    Deterministic (ZERO random noise!) 8-step midpoint ODE spectral-temporal transport (3-47 Hz),
    followed by ISTFT + CAR + consistency re-projection. Preserves exact subject phase & determinism!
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
        u = u0.clone()  # ZERO random noise -> deterministic exact conditional mean trajectory!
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


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s24c_ref = json.loads(STEP24C_JSON.read_text(encoding="utf-8"))
    print(f"=== Step 24D: Unified WaveEdit-v3 Ablation (v3_A vs v3_B vs v3_B_PureDetFlow) | device={device} ===", flush=True)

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

    # Exact same Rail-QC & person-grouped tr_sub/va_sub split as Step 24C!
    ok_dev = s24c.rail_qc_subject_mask(X_eo_dev, leo_dev, X_ec_dev, lec_dev, max_std=100.0, min_std=0.5)
    X_eo_s, X_ec_s, leo_s, lec_s, c_s, pid_s = X_eo_dev[ok_dev], X_ec_dev[ok_dev], leo_dev[ok_dev], lec_dev[ok_dev], c_dev[ok_dev], pid_dev[ok_dev]

    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    for c in sorted(set(c_s.tolist())):
        ic = np.where(c_s == c)[0]
        up = rng.permutation(np.unique(pid_s[ic]))
        va_p = set(up[: max(1, int(round(0.15 * len(up))))].tolist())
        for ii in ic:
            (va_l if int(pid_s[ii]) in va_p else tr_l).append(int(ii))
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)

    # 1. Fit v3_A (A'-2 front-end + WaveEditV3DecoupledNet)
    print("[1/3] Training v3_A (A'-2 + Decoupled 0-47Hz Mag / <15.6Hz Phase DeepFilterNet)...", flush=True)
    M_ec_s = s7.compute_mean_log_stft_45(X_ec_s, lec_s)
    M_eo_s = s7.compute_mean_log_stft_45(X_eo_s, leo_s)
    M_eo_inv_s = M_eo_s - np.mean(M_eo_s, axis=(1, 2), keepdims=True)
    dM_s = (M_ec_s - M_eo_s).astype(np.float64)
    m_eq_tr = s7.fit_ridge_loco_cv(M_eo_inv_s[tr_sub].reshape(-1, 720), dM_s[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_tr = s7.predict_ridge(m_eq_tr, M_eo_inv_s[tr_sub].reshape(-1, 720)).reshape(len(tr_sub), 16, 45)
    dM_va = s7.predict_ridge(m_eq_tr, M_eo_inv_s[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    mu_cal, scale_cal = s21.fit_alpha_var_calib(dM_s[tr_sub], dM_tr)
    m_eq_all = s7.fit_ridge_loco_cv(M_eo_inv_s.reshape(-1, 720), dM_s.reshape(-1, 720), c_s, equal_cohort=True)

    X_ap2_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo_s[tr_sub], dM_tr, kappa=1.5)
    X_ap2_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo_s[va_sub], dM_va, kappa=1.5)
    m_v3a = train_v3_decoupled(X_ap2_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub], X_ap2_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub], device, epochs=14, seed=SEED)

    # 2. Fit v3_B: Deterministic Nonlinear Spectral-Flow Front-End (on despiked EO!) + Complex DeepFilter Back-End!
    print("[2/3] Training v3_B (Despike + Deterministic Nonlinear Spectral-Flow Front-End + Complex DeepFilter)...", flush=True)
    X_eo_dsp_s = s24.apply_car(s7.apply_short_window_compression(X_eo_s, leo_s, kappa=1.5), leo_s)
    m_flow_dsp = s24.train_standalone_stft_cfm(X_eo_dsp_s, X_ec_s, leo_s, lec_s, c_s, tr_sub, va_sub, device, epochs=20, seed=SEED + 701)
    # Apply deterministic zero-noise flow on tr_sub & va_sub -> train consistency-constrained Complex DeepFilter back-end!
    X_fl_tr = apply_deterministic_stft_flow(m_flow_dsp, X_eo_dsp_s[tr_sub], leo_s[tr_sub], device, n_steps=8)
    X_fl_va = apply_deterministic_stft_flow(m_flow_dsp, X_eo_dsp_s[va_sub], leo_s[va_sub], device, n_steps=8)
    m_v3b_df = s24c.train_waveedit_v2_equiv_ema(
        X_fl_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_fl_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=12, ema_decay=0.99, is_reverse=False, seed=SEED + 702,
    )
    # Also test v3_C: 50/50 blend (or residual flow starting from A'-2 instead of raw despike!)
    m_flow_ap2 = s24.train_standalone_stft_cfm(
        np.concatenate([X_ap2_tr, X_ap2_va]), np.concatenate([X_ec_s[tr_sub], X_ec_s[va_sub]]),
        np.concatenate([leo_s[tr_sub], leo_s[va_sub]]), np.concatenate([lec_s[tr_sub], lec_s[va_sub]]),
        np.concatenate([c_s[tr_sub], c_s[va_sub]]),
        np.arange(len(tr_sub)), np.arange(len(tr_sub), len(tr_sub) + len(va_sub)),
        device, epochs=20, seed=SEED + 703,
    )
    X_ap2fl_tr = apply_deterministic_stft_flow(m_flow_ap2, X_ap2_tr, leo_s[tr_sub], device, n_steps=8)
    X_ap2fl_va = apply_deterministic_stft_flow(m_flow_ap2, X_ap2_va, leo_s[va_sub], device, n_steps=8)
    m_v3c_df = s24c.train_waveedit_v2_equiv_ema(
        X_ap2fl_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_ap2fl_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=12, ema_decay=0.99, is_reverse=False, seed=SEED + 704,
    )

    # Synthesize on EXT5 (strict single-subject zero-shot!)
    print("[3/3] Evaluating v3_A, v3_B_FlowOnly, v3_B_Full, v3_C_Full across ALL 10 models + SPD + Neurophys + ID...", flush=True)
    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = (M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)).reshape(len(age_ext), 720)
    dM_ext_cal = s21.apply_alpha_var_calib(s7.predict_ridge(m_eq_all, M_eo_inv_ext).reshape(len(age_ext), 16, 45), mu_cal, scale_cal)
    X_ap2_ext = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_cal, kappa=1.5)
    X_eo_dsp_ext = s24.apply_car(s7.apply_short_window_compression(X_eo_ext, leo_ext, kappa=1.5), leo_ext)

    w_v3b_fl = apply_deterministic_stft_flow(m_flow_dsp, X_eo_dsp_ext, leo_ext, device, n_steps=8)
    w_v3c_fl = apply_deterministic_stft_flow(m_flow_ap2, X_ap2_ext, leo_ext, device, n_steps=8)
    cands_ext = {
        "v3_A_DecoupledDFN": q_eq.apply_waveedit_equiv(m_v3a, X_ap2_ext, leo_ext, device),
        "v3_B_DetFlowOnly": w_v3b_fl,
        "v3_B_DetFlow+DFN": q_eq.apply_waveedit_equiv(m_v3b_df, w_v3b_fl, leo_ext, device),
        "v3_C_AP2+DetFlow": w_v3c_fl,
        "v3_C_AP2+DetFlow+DFN": q_eq.apply_waveedit_equiv(m_v3c_df, w_v3c_fl, leo_ext, device),
    }

    cov_ec_dev = s14.compute_spd_covariances(X_ec_s, lec_s, shrink=0.05)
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

    F_ec_s = s24.encode_8_feature_backbones(X_ec_s, lec_s, spd_ref_dev, fm_args)
    F_ec_ext = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_cands = {k: s24.encode_8_feature_backbones(w, leo_ext, spd_ref_dev, fm_args) for k, w in cands_ext.items()}

    m_eg, sc_e, ym_e, ys_e = s24c.train_cnn_unified("EEGNet", X_ec_s, lec_s, age_dev[ok_dev], "reg", device, epochs=35, seed=SEED, groups_tr=pid_s)
    m_sc, sc_s, ym_s, ys_s = s24c.train_cnn_unified("ShallowConvNet", X_ec_s, lec_s, age_dev[ok_dev], "reg", device, epochs=25, seed=SEED, groups_tr=pid_s)

    print("\n=== Z6 EXT5 BRAIN AGE MAE COMPARISON (Step 24C Ref vs WaveEdit-v3 Candidates) ===")
    print(f"{'Model':15s} | {'Orac':>5s} | {'sCFM':>5s} | {'WEv2':>5s} | {'v3A_DF':>6s} | {'v3B_Fl':>6s} | {'v3B_Fu':>6s} | {'v3C_Fl':>6s} | {'v3C_Fu':>6s}")
    print("-" * 86)
    win_counts = {k: 0 for k in cands_ext}
    for bb in s24.ALL_10_MODELS:
        ref = s24c_ref["z6_leaderboard_summary"][bb]
        b3 = min(ref[k] for k in ("Raw_mae", "FastICA_mae", "ASR_mae", "Despike_mae", "Base_A_mae", "CycleGAN_mae", "VQ_VAE_mae", "Standalone_CFM_mae"))
        vals = {}
        if bb in ("EEGNet", "ShallowConvNet"):
            m_c, sc_c, ym_c, ys_c = (m_eg, sc_e, ym_e, ys_e) if bb == "EEGNet" else (m_sc, sc_s, ym_s, ys_s)
            for k, w in cands_ext.items():
                pk, _ = s24.infer_eeg_cnn(m_c, sc_c, ym_c, ys_c, w, leo_ext, "reg", device)
                vals[k] = float(np.mean(np.abs(pk - age_ext)))
        else:
            m_age = s7.fit_ridge_loco_cv(F_ec_s[bb], age_dev[ok_dev], c_s, equal_cohort=False)
            for k in cands_ext:
                vals[k] = float(np.mean(np.abs(s7.predict_ridge(m_age, F_cands[k][bb]) - age_ext)))
        for k, v in vals.items():
            if v < b3:
                win_counts[k] += 1
        print(f"{bb:15s} | {ref['Oracle_EC_mae']:5.2f} | {ref['Standalone_CFM_mae']:5.2f} | {ref['WaveEdit_ZS_mae']:5.2f} | {vals['v3_A_DecoupledDFN']:6.2f} | {vals['v3_B_DetFlowOnly']:6.2f} | {vals['v3_B_DetFlow+DFN']:6.2f} | {vals['v3_C_AP2+DetFlow']:6.2f} | {vals['v3_C_AP2+DetFlow+DFN']:6.2f}")

    print("\nRank-1 Wins vs ALL 8 Step 24C 3rd-Party Competitors (incl. sCFM!):", win_counts)
    print("\n=== EXT5 SPD MANIFOLD, NEUROPHYS & Z7 ID (welch / spd / eegpt / labram) ===")
    for k, w in cands_ext.items():
        sp = s24.compute_spd_manifold_audit(w, leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med)
        np_d = s24.compute_individual_neurophys_r(w, leo_ext, X_ec_ext, lec_ext)
        id_w = round(s7.id_retrieval(F_cands[k]["welch_165d"], F_ec_ext["welch_165d"])["top1"] * 100, 1)
        id_s = round(s7.id_retrieval(F_cands[k]["riemannian_spd"], F_ec_ext["riemannian_spd"])["top1"] * 100, 1)
        id_e = round(s7.id_retrieval(F_cands[k]["frozen_eegpt"], F_ec_ext["frozen_eegpt"])["top1"] * 100, 1)
        id_l = round(s7.id_retrieval(F_cands[k]["frozen_labram"], F_ec_ext["frozen_labram"])["top1"] * 100, 1)
        print(f"  {k:22s} | SPD={sp['paired_le_dist_mean']:.3f}(n={sp['paired_le_dist_norm_mean']:.3f}) NN={sp['nn_dist_ratio_vs_real_ec']:.3f}(n={sp['nn_dist_ratio_norm_vs_real_ec']:.3f}) | IAF_r={np_d['iaf_subject_r']:.3f} Pk_r={np_d['periodic_alpha_peak_subject_r']:.3f} Gr_r={np_d['occ_front_grad_subject_r']:.3f} | ID(w/s/ep/lb)={id_w}/{id_s}/{id_e}/{id_l}%")
    print(f"DONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
