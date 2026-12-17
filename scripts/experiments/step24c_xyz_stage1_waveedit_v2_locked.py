#!/usr/bin/env python3
"""
Step 24C (Locked Stage 1 Official Benchmark — WaveEdit-v2 vs ALL 10 Models x 12+Oracle Methods x 4 Core Tasks):

Incorporates the 3 verified, domain-universal upgrades from Step 24B ablations (applied with 100% parity):
  1. Fair Training-Time Rail-Saturation QC (`0.5 <= epoch_std <= 100 uV`, removing 5 corrupted >10,000 uV
     DEV4 subjects = 0.23%) applied EQUALLY to ALL trained waveform editors (`WaveEdit-v2`, `Base_A`,
     `1D_CycleGAN`, `VQ_VAE`, `Standalone_CFM`, `WaveEdit_Plus_CFM`).
  2. `WaveEdit-v2`: Exact Input-RMS Scale-Equivariant `MultiScaleEEGDeepFilterNet` (`f(c*x) == c*f(x)`)
     + Weight-EMA (`decay=0.99`, 12 epochs) + Artifact-Free Reverse (`EC -> EO`: `w_kurt=0, w_cv=0`).
  3. Converged `EEGNet200HzRobust` (per-epoch RMS standardization + oscillation-preserving `AvgPool(1,2)->(1,4)`
     + log-power readout -> EXT5 Oracle MAE ~11.2 yr / r=0.77, TDBRAIN ADHD Oracle AUROC ~0.81).

Evaluates STRICT single-subject zero-shot `WaveEdit_ZS` as the primary reference for ALL paired/cluster
bootstrap tests, global 100-test BH-FDR, and all 3 pre-registered Stage 1 Go/No-Go Gates.
NEVER touches CUDA_VISIBLE_DEVICES; launched via `gpu-queue`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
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

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step12_bidirectional_ec_to_eo as s12
import step13_expanded_clinical_state_tasks as s13
import step14_literature_baselines_and_authenticity as s14
import step15_full8ep_modulation_upgrade as s15
import step20a_patch_step15_and_step18 as s20a
import step20b_patch_step14_and_step19 as s20b
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_diag_eegnet_and_ema as d_eg
import step24b_qc_equivariant_check as q_eq

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
SEED = 20261204
_ORIG_TRAIN_EEG_CNN = s24.train_eeg_cnn


def rail_qc_subject_mask(X_eo: np.ndarray, leo: np.ndarray, X_ec: np.ndarray, lec: np.ndarray, max_std: float = 100.0, min_std: float = 0.5) -> np.ndarray:
    """Subject-level rail-saturation QC mask strictly from source waveform amplitude (zero labels/test)."""
    n = len(leo)
    ok = np.ones(n, dtype=bool)
    for i in range(n):
        lo, lc = int(leo[i]), int(lec[i])
        if lo <= 0 or lc <= 0:
            ok[i] = False
            continue
        xeo, xec = X_eo[i, :lo], X_ec[i, :lc]
        if not (np.all(np.isfinite(xeo)) and np.all(np.isfinite(xec))):
            ok[i] = False
            continue
        seo = np.std(xeo, axis=(1, 2))
        sec = np.std(xec, axis=(1, 2))
        if float(np.max(seo)) > max_std or float(np.max(sec)) > max_std or float(np.min(seo)) < min_std or float(np.min(sec)) < min_std:
            ok[i] = False
    return ok


def train_waveedit_v2_equiv_ema(
    X_in_tr: np.ndarray, X_tgt_tr: np.ndarray, L_in_tr: np.ndarray, L_tgt_tr: np.ndarray, c_tr: np.ndarray,
    X_in_va: np.ndarray, X_tgt_va: np.ndarray, L_in_va: np.ndarray, L_tgt_va: np.ndarray, c_va: np.ndarray,
    device: torch.device, epochs: int = 12, batch_size: int = 64, ema_decay: float = 0.99,
    is_reverse: bool = False, seed: int = SEED,
) -> q_eq.ScaleEquivariantWaveEdit:
    """Scale-Equivariant MultiScaleEEGDeepFilterNet + Weight-EMA (artifact-free loss when is_reverse=True)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X_tr_raw, T_tr_raw, _, cs_tr_raw = s15.build_8ep_paired_tensors(X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr)
    X_va_raw, T_va_raw, _, cs_va_raw = s15.build_8ep_paired_tensors(X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va)
    X_tr_all, T_tr_all, cs_tr_all, n_drop_tr = q_eq.filter_rail_outliers(X_tr_raw, T_tr_raw, cs_tr_raw)
    X_va_all, T_va_all, _, n_drop_va = q_eq.filter_rail_outliers(X_va_raw, T_va_raw, cs_va_raw)
    # Note: subject-level rail_qc_subject_mask already removed rail-saturated subjects identically for ALL editors;
    # log any post-A'-2 epoch drops transparently (typically 0).
    if n_drop_tr or n_drop_va:
        print(f"    [WaveEdit post-A'2 outlier check] dropped tr={n_drop_tr}, va={n_drop_va}", flush=True)

    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr_all == c))) for c in sorted(set(cs_tr_all.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr_all], dtype=np.float64)
    tr_w /= tr_w.sum()

    steps_per_ep = max(1, min(len(X_tr_all) // batch_size, 140))
    va_eval_idx = rng.choice(len(X_va_all), size=min(1024, len(X_va_all)), replace=False)
    X_va_t = torch.from_numpy(X_va_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_va_all[va_eval_idx]).to(device)

    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    def _loss_fn(xh_n, xb_n, tb_n, sh_n, sc_n, si_n):
        if not is_reverse:
            return (
                s7.physical_loss_with_id_preservation(xh_n, xb_n, tb_n, sh_n, sc_n, si_n, windows, use_id_loss=True)
                + s20a.mod_coh_loss_configurable(xh_n, tb_n, win64, use_acf=False)
            )
        # Artifact-free reverse EC -> EO loss: ZERO kurtosis/CV blink hallucination!
        B, C, T = xh_n.shape
        xh_f, xt_f = xh_n.reshape(B * C, T), tb_n.reshape(B * C, T)
        l_mr = 0.0
        for nfft, win in windows.items():
            hop = nfft // 4
            mb = int(round(45.0 * nfft / 200.0)) + 1
            mh = torch.stft(xh_f, n_fft=nfft, hop_length=hop, window=win, return_complex=True).abs()[:, 1:mb, :].mean(dim=-1)
            mt = torch.stft(xt_f, n_fft=nfft, hop_length=hop, window=win, return_complex=True).abs()[:, 1:mb, :].mean(dim=-1)
            l_mr = l_mr + F.l1_loss(torch.log(mh + 1e-5), torch.log(mt + 1e-5))
        l_mr = l_mr / float(len(windows))
        l_rms = F.l1_loss(torch.log(torch.sqrt((xh_n * xh_n).mean(dim=-1) + 1e-6)), torch.log(torch.sqrt((tb_n * tb_n).mean(dim=-1) + 1e-6)))
        l_cons = torch.mean(torch.abs(sh_n - sc_n) ** 2) / (torch.mean(torch.abs(sh_n) ** 2).detach() + 1e-6)
        def _corr16(x):
            xc = x - x.mean(dim=-1, keepdim=True)
            xn = xc / torch.sqrt((xc * xc).sum(dim=-1, keepdim=True) + 1e-6)
            return torch.bmm(xn, xn.transpose(1, 2))
        l_cov = F.l1_loss(_corr16(xh_n), _corr16(xb_n))
        Sh_hi, Si_hi = sc_n[:, :, 5:16, :], si_n[:, :, 5:16, :]
        l_hi_e = F.l1_loss(torch.log(Sh_hi.abs() + 1e-5), torch.log(Si_hi.abs() + 1e-5))
        cos_p = (Sh_hi.real * Si_hi.real + Sh_hi.imag * Si_hi.imag) / (Sh_hi.abs() * Si_hi.abs() + 1e-6)
        l_hi_p = torch.mean(1.0 - cos_p)
        return l_mr + 0.5 * l_rms + 0.1 * l_cons + 0.20 * l_cov + 0.15 * l_hi_e + 0.15 * l_hi_p + s20a.mod_coh_loss_configurable(xh_n, tb_n, win64, use_acf=False)

    model = q_eq.ScaleEquivariantWaveEdit(n_ch=16, hidden=32, n_taps=5).to(device)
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
            loss = _loss_fn(xh / rms, xb / rms, tb / rms, sh_n, sc_n, si_n)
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
                vls.append(float(_loss_fn(xh / rms, X_va_t[st:ed] / rms, T_va_t[st:ed] / rms, sh_n, sc_n, si_n).item()))
        vm = float(np.mean(vls))
        if vm < best_val:
            best_val = vm
            best_state = copy.deepcopy(ema_model.state_dict())

    ema_model.load_state_dict(best_state)
    ema_model.eval()
    return ema_model


def train_cnn_unified(
    arch: str, X_tr: np.ndarray, L_tr: np.ndarray, y_tr: np.ndarray, task_type: str,
    device: torch.device, epochs: int = 35, seed: int = SEED, groups_tr: np.ndarray | None = None,
) -> Tuple[nn.Module, float, float, float]:
    """Unified trainer using converged EEGNet200HzRobust + ShallowConvNet200Hz with group-safe early stopping."""
    if arch == "ShallowConvNet":
        return _ORIG_TRAIN_EEG_CNN("ShallowConvNet", X_tr, L_tr, y_tr, task_type, device, epochs=min(25, epochs), seed=seed, groups_tr=groups_tr)
    # Converged EEGNet200HzRobust with group-safe early stopping
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    if groups_tr is not None:
        ug = rng.permutation(np.unique(groups_tr))
        va_g = set(ug[: max(2, int(round(0.15 * len(ug))))].tolist())
        va_idx = np.array([i for i in range(n) if groups_tr[i] in va_g], dtype=int)
        tr_idx = np.array([i for i in range(n) if groups_tr[i] not in va_g], dtype=int)
    else:
        perm = rng.permutation(n)
        nv = max(4, int(round(0.15 * n)))
        va_idx, tr_idx = perm[:nv], perm[nv:]
        if task_type == "clf" and len(np.unique(y_tr[va_idx])) < 2:
            p0, p1 = rng.permutation(np.where(y_tr == 0)[0]), rng.permutation(np.where(y_tr == 1)[0])
            va_idx = np.concatenate([p0[: max(1, int(0.15 * len(p0)))], p1[: max(1, int(0.15 * len(p1)))]])
            tr_idx = np.concatenate([p0[max(1, int(0.15 * len(p0))) :], p1[max(1, int(0.15 * len(p1))) :]])

    x_tr_f, y_tr_f = s24._flatten_subject_epochs(X_tr[tr_idx], L_tr[tr_idx], y_tr[tr_idx], max_ep=4)
    x_va_f, y_va_f = s24._flatten_subject_epochs(X_tr[va_idx], L_tr[va_idx], y_tr[va_idx], max_ep=4)
    scale = 1.0
    x_tr_t, x_va_t = torch.from_numpy(x_tr_f).to(device), torch.from_numpy(x_va_f).to(device)
    y_mu, y_sd = (float(np.mean(y_tr[tr_idx])), max(float(np.std(y_tr[tr_idx])), 1.0)) if task_type == "reg" else (0.0, 1.0)
    y_tr_t = torch.from_numpy(((y_tr_f - y_mu) / y_sd).astype(np.float32)).to(device)
    y_va_t = torch.from_numpy(((y_va_f - y_mu) / y_sd).astype(np.float32)).to(device)

    model = d_eg.EEGNet200HzRobust(16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    pos_w = torch.tensor([max(1.0, float(np.sum(y_tr_f <= 0.5))) / max(1.0, float(np.sum(y_tr_f > 0.5)))], device=device) if task_type == "clf" else None

    best_vl, best_sd = float("inf"), copy.deepcopy(model.state_dict())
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
            loss = F.smooth_l1_loss(out, y_tr_t[bi]) if task_type == "reg" else F.binary_cross_entropy_with_logits(out, y_tr_t[bi], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vo = model(x_va_t)
            vl = float((F.l1_loss(vo, y_va_t) if task_type == "reg" else F.binary_cross_entropy_with_logits(vo, y_va_t)).item())
        if vl < best_vl:
            best_vl = vl
            best_sd = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_sd)
    model.eval()
    return model, scale, y_mu, y_sd


def fit_all_editors_fair_qc(
    X_eo_raw: np.ndarray, X_ec_raw: np.ndarray, leo_raw: np.ndarray, lec_raw: np.ndarray, c_raw: np.ndarray,
    pid_raw: np.ndarray,
    device: torch.device, ep_we: int, ep_gan: int, ep_vq: int, ep_cfm: int, fit_reverse: bool = False,
) -> Dict[str, Any]:
    """Applies IDENTICAL rail-saturation QC equally to ALL trained waveform editors + person-grouped tr_sub/va_sub."""
    ok = rail_qc_subject_mask(X_eo_raw, leo_raw, X_ec_raw, lec_raw, max_std=100.0, min_std=0.5)
    n_drop = int((~ok).sum())
    X_eo_s, X_ec_s, leo_s, lec_s, c_s, pid_s = X_eo_raw[ok], X_ec_raw[ok], leo_raw[ok], lec_raw[ok], c_raw[ok], pid_raw[ok]
    print(f"  [Fair Rail-QC] Kept {len(c_s)}/{len(c_raw)} source subjects ({n_drop} rail-saturated dropped equally for ALL editors & harmonizers).", flush=True)

    M_ec = s7.compute_mean_log_stft_45(X_ec_s, lec_s)
    M_eo = s7.compute_mean_log_stft_45(X_eo_s, leo_s)
    M_eo_inv = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_ec_inv = M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)
    dM = (M_ec - M_eo).astype(np.float64)
    W_eo = s7.extract_welch_and_morphology(X_eo_s, leo_s)

    # Person-isolated per-cohort 85/15 split (zero person overlap between tr_sub and va_sub!)
    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    for c in sorted(set(c_s.tolist())):
        ic = np.where(c_s == c)[0]
        up = rng.permutation(np.unique(pid_s[ic]))
        nv_p = max(1, int(round(0.15 * len(up))))
        va_p = set(up[:nv_p].tolist())
        for idx_i in ic:
            if int(pid_s[idx_i]) in va_p:
                va_l.append(int(idx_i))
            else:
                tr_l.append(int(idx_i))
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)
    assert len(set(pid_s[tr_sub].tolist()) & set(pid_s[va_sub].tolist())) == 0, "Person overlap in tr_sub/va_sub!"

    m_eq_tr = s7.fit_ridge_loco_cv(M_eo_inv[tr_sub].reshape(-1, 720), dM[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_tr = s7.predict_ridge(m_eq_tr, M_eo_inv[tr_sub].reshape(-1, 720)).reshape(len(tr_sub), 16, 45)
    dM_va = s7.predict_ridge(m_eq_tr, M_eo_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    mu_cal, scale_cal = s21.fit_alpha_var_calib(dM[tr_sub], dM_tr)

    X_ap2_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], dM_tr, kappa=1.5)
    X_ap2_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], dM_va, kappa=1.5)
    m_we = train_waveedit_v2_equiv_ema(
        X_ap2_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_ap2_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=ep_we, ema_decay=0.99, is_reverse=False, seed=SEED,
    )

    # WaveEdit_Plus_CFM ablation strictly on tr_sub
    X_a1_tr = q_eq.apply_waveedit_equiv(m_we, s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], s21.apply_alpha_var_calib(dM_tr, mu_cal, scale_cal), kappa=1.5), leo_s[tr_sub], device)
    X_a1_va = q_eq.apply_waveedit_equiv(m_we, s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], s21.apply_alpha_var_calib(dM_va, mu_cal, scale_cal), kappa=1.5), leo_s[va_sub], device)
    X_f_tr, T_f_tr, _, cs_tr = s15.build_8ep_paired_tensors(X_a1_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub])
    X_f_va, T_f_va, _, _ = s15.build_8ep_paired_tensors(X_a1_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub])
    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr == c))) for c in sorted(set(cs_tr.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr], dtype=np.float64)
    tr_w /= tr_w.sum()
    m_cfm = s21.train_band_gated_cfm(X_f_tr, T_f_tr, X_f_va, T_f_va, tr_w, device, epochs=ep_cfm)

    # Full-source Ridge + ALL 3 independent generative competitors on the EXACT SAME clean source data!
    m_eq_all = s7.fit_ridge_loco_cv(M_eo_inv.reshape(-1, 720), dM.reshape(-1, 720), c_s, equal_cohort=True)
    G_eo2ec, G_ec2eo, gan_scale = s20b.train_cyclegan_patched(X_eo_s, leo_s, X_ec_s, lec_s, device, epochs=ep_gan)
    vq_model, vq_scale, vq_perp = s24.train_vqvae_editor(X_eo_s, leo_s, X_ec_s, lec_s, c_s, tr_sub, va_sub, device, epochs=ep_vq)
    m_scfm_fwd = s24.train_standalone_stft_cfm(X_eo_s, X_ec_s, leo_s, lec_s, c_s, tr_sub, va_sub, device, epochs=ep_cfm, seed=SEED + 505)

    bundle = {
        "ok_mask": ok,
        "n_rail_qc_dropped": n_drop,
        "m_eq_all": m_eq_all, "mu_cal": mu_cal, "scale_cal": scale_cal,
        "m_we": m_we, "m_cfm": m_cfm, "m_scfm_fwd": m_scfm_fwd,
        "G_eo2ec": G_eo2ec, "G_ec2eo": G_ec2eo, "gan_scale": gan_scale,
        "vq_model": vq_model, "vq_scale": vq_scale, "vq_perplexity": vq_perp,
        "M_eo_inv_src": M_eo_inv.reshape(-1, 720), "M_ec_inv_src": M_ec_inv.reshape(-1, 720),
        "c_src": c_s, "patch64_cv_eo_src": W_eo["patch64_cv"],
    }

    if fit_reverse:
        dM_rev = (-dM).astype(np.float64)
        m_rev_tr = s7.fit_ridge_loco_cv(M_ec_inv[tr_sub].reshape(-1, 720), dM_rev[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
        X_ap2_r_tr = s12.synthesize_Aprime_2_rev(X_ec_s[tr_sub], lec_s[tr_sub], s7.predict_ridge(m_rev_tr, M_ec_inv[tr_sub].reshape(-1, 720)).reshape(len(tr_sub), 16, 45))
        X_ap2_r_va = s12.synthesize_Aprime_2_rev(X_ec_s[va_sub], lec_s[va_sub], s7.predict_ridge(m_rev_tr, M_ec_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45))
        m_rev = train_waveedit_v2_equiv_ema(
            X_ap2_r_tr, X_eo_s[tr_sub], lec_s[tr_sub], leo_s[tr_sub], c_s[tr_sub],
            X_ap2_r_va, X_eo_s[va_sub], lec_s[va_sub], leo_s[va_sub], c_s[va_sub],
            device, epochs=ep_we, ema_decay=0.99, is_reverse=True, seed=SEED + 12,
        )
        bundle["m_eq_rev"] = s7.fit_ridge_loco_cv(M_ec_inv.reshape(-1, 720), dM_rev.reshape(-1, 720), c_s, equal_cohort=True)
        bundle["m_rev"] = m_rev
        bundle["m_scfm_rev"] = s24.train_standalone_stft_cfm(X_ec_s, X_eo_s, lec_s, leo_s, c_s, tr_sub, va_sub, device, epochs=ep_cfm, seed=SEED + 506)
    return bundle


def synth_eo2ec_v2(X_eo_tgt, leo_tgt, c_tgt, bundle, device, site_split_b2=True):
    N = X_eo_tgt.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo_tgt, leo_tgt)
    M_eo_inv = (M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)).reshape(N, 720)
    W_eo = s7.extract_welch_and_morphology(X_eo_tgt, leo_tgt)
    dM_zs = s7.predict_ridge(bundle["m_eq_all"], M_eo_inv).reshape(N, 16, 45)
    dM_zs_cal = s21.apply_alpha_var_calib(dM_zs, bundle["mu_cal"], bundle["scale_cal"])
    w_zs = q_eq.apply_waveedit_equiv(bundle["m_we"], s7.synthesize_Aprime_2(X_eo_tgt, leo_tgt, M_eo, dM_zs_cal, kappa=1.5), leo_tgt, device)

    X_ap2_b2 = np.zeros_like(X_eo_tgt)
    cohs = sorted(set(c_tgt.tolist())) if site_split_b2 else ["ALL"]
    for ec in cohs:
        em = (c_tgt == ec) if site_split_b2 else np.ones(N, dtype=bool)
        X_inv_g, ke, _ = s9.compute_robust_ood_gate(bundle["M_eo_inv_src"], bundle["c_src"], bundle["patch64_cv_eo_src"], M_eo_inv[em], W_eo["patch64_cv"][em], base_kappa=1.5)
        dM_e = s21.apply_alpha_var_calib(s7.predict_ridge(bundle["m_eq_all"], X_inv_g).reshape(int(np.sum(em)), 16, 45), bundle["mu_cal"], bundle["scale_cal"])
        X_ap2_b2[em] = s7.synthesize_Aprime_2(X_eo_tgt[em], leo_tgt[em], M_eo[em], dM_e, kappa=ke)
    w_b2 = q_eq.apply_waveedit_equiv(bundle["m_we"], X_ap2_b2, leo_tgt, device)
    w_we_cfm = s21.apply_band_gated_cfm_8step(bundle["m_cfm"], w_zs, leo_tgt, device, n_steps=8)
    w_ica, ica_d = s24.apply_fastica_eog(X_eo_tgt, leo_tgt)
    w_asr, asr_d = s24.apply_asr_canonical(X_eo_tgt, leo_tgt, k_sd=5.0, maxdims=0.66)
    w_scfm = s24.apply_standalone_stft_cfm(bundle["m_scfm_fwd"], X_eo_tgt, leo_tgt, device, n_steps=8)
    arms = {
        "Raw_Mismatched": s24.apply_car(X_eo_tgt, leo_tgt),
        "FastICA_EOG": w_ica,
        "ASR": w_asr,
        "Despike_Only": s24.apply_car(s7.apply_short_window_compression(X_eo_tgt, leo_tgt, kappa=1.5), leo_tgt),
        "Base_A_Stationary": s24.synthesize_baseline_A(X_eo_tgt, leo_tgt, dM_zs_cal),
        "1D_CycleGAN": s20b.apply_cyclegan_patched(bundle["G_eo2ec"], bundle["gan_scale"], X_eo_tgt, leo_tgt, device),
        "VQ_VAE": s24.apply_vqvae_editor(bundle["vq_model"], bundle["vq_scale"], X_eo_tgt, leo_tgt, 1, device),
        "Standalone_CFM": w_scfm,
        "WaveEdit_ZS": w_zs,
        "WaveEdit_B2": w_b2,
        "WaveEdit_Plus_CFM": w_we_cfm,
    }
    return arms, {"fastica": ica_d, "asr": asr_d, "vqvae_codebook_perplexity": bundle["vq_perplexity"], "n_rail_qc_dropped": bundle["n_rail_qc_dropped"]}


def synth_ec2eo_v2(X_ec_tgt, lec_tgt, bundle, device):
    N = X_ec_tgt.shape[0]
    M_ec = s7.compute_mean_log_stft_45(X_ec_tgt, lec_tgt)
    M_ec_inv = (M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)).reshape(N, 720)
    dM_rev = s7.predict_ridge(bundle["m_eq_rev"], M_ec_inv).reshape(N, 16, 45)
    w_zs = q_eq.apply_waveedit_equiv(bundle["m_rev"], s12.synthesize_Aprime_2_rev(X_ec_tgt, lec_tgt, dM_rev), lec_tgt, device)
    X_inv_g, _ = s12.compute_robust_ec_ood_gate(bundle["M_ec_inv_src"], bundle["c_src"], M_ec_inv)
    w_b2 = q_eq.apply_waveedit_equiv(bundle["m_rev"], s12.synthesize_Aprime_2_rev(X_ec_tgt, lec_tgt, s7.predict_ridge(bundle["m_eq_rev"], X_inv_g).reshape(N, 16, 45)), lec_tgt, device)
    w_ica, ica_d = s24.apply_fastica_eog(X_ec_tgt, lec_tgt)
    w_asr, asr_d = s24.apply_asr_canonical(X_ec_tgt, lec_tgt, k_sd=5.0, maxdims=0.66)
    w_scfm = s24.apply_standalone_stft_cfm(bundle["m_scfm_rev"], X_ec_tgt, lec_tgt, device, n_steps=8)
    arms = {
        "Raw_Mismatched": s24.apply_car(X_ec_tgt, lec_tgt),
        "FastICA_EOG": w_ica,
        "ASR": w_asr,
        "Despike_Only": s24.apply_car(s7.apply_short_window_compression(X_ec_tgt, lec_tgt, kappa=1.5), lec_tgt),
        "Base_A_Stationary": s24.synthesize_baseline_A(X_ec_tgt, lec_tgt, dM_rev),
        "1D_CycleGAN": s20b.apply_cyclegan_patched(bundle["G_ec2eo"], bundle["gan_scale"], X_ec_tgt, lec_tgt, device),
        "VQ_VAE": s24.apply_vqvae_editor(bundle["vq_model"], bundle["vq_scale"], X_ec_tgt, lec_tgt, 0, device),
        "Standalone_CFM": w_scfm,
        "WaveEdit_ZS": w_zs,
        "WaveEdit_B2": w_b2,
    }
    return arms, {"fastica": ica_d, "asr": asr_d, "vqvae_codebook_perplexity": bundle["vq_perplexity"], "n_rail_qc_dropped": bundle["n_rail_qc_dropped"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 24C: Locked Stage 1 WaveEdit-v2 SOTA Audit | device={device} | smoke={args.smoke} ===", flush=True)

    # Monkey-patch s24.train_eeg_cnn so eval_5fold_classification_all10 uses converged EEGNet200HzRobust!
    s24.train_eeg_cnn = train_cnn_unified

    ep_we = 2 if args.smoke else 12
    ep_gan = 2 if args.smoke else 12
    ep_vq = 2 if args.smoke else 12
    ep_cfm = 2 if args.smoke else 20
    ep_cnn = 4 if args.smoke else 35
    n_boot = 200 if args.smoke else 2000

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
    c_dev, age_dev, pid_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64), d4["anon_person_id"].astype(int)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)
    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    assert len(lbl_dev) == len(c_dev)
    assert len(set(c_dev.tolist()) & set(c_ext.tolist())) == 0
    assert "ds004902" not in set(c_dev.tolist())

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

    ok_dev_pre = rail_qc_subject_mask(X_eo_dev, leo_dev, X_ec_dev, lec_dev, max_std=100.0, min_std=0.5)
    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev[ok_dev_pre], lec_dev[ok_dev_pre], shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_dev[i]) for i in range(len(cov_ec_dev))], axis=0).reshape(len(cov_ec_dev), -1)
    cov_ec_dev_n = s24._trace_norm_covs(cov_ec_dev)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_dev_n[i]) for i in range(len(cov_ec_dev_n))], axis=0).reshape(len(cov_ec_dev_n), -1)

    # PART 1: DEV4 -> EXT5 (same rail-QC mask applied equally to ALL editors AND feature harmonizers!)
    print("\n[Part 1] Fitting ALL DEV4 editors (equal rail-QC parity)...", flush=True)
    t1 = time.time()
    bundle_dev4 = fit_all_editors_fair_qc(X_eo_dev, X_ec_dev, leo_dev, lec_dev, c_dev, pid_dev, device, ep_we, ep_gan, ep_vq, ep_cfm, fit_reverse=False)
    ok_dev = bundle_dev4["ok_mask"]
    print(f"  DEV4 editors fitted in {time.time() - t1:.1f}s (VQ-VAE perplexity={bundle_dev4['vq_perplexity']}).", flush=True)

    waves_ext, diag_ext = synth_eo2ec_v2(X_eo_ext, leo_ext, c_ext, bundle_dev4, device, site_split_b2=True)
    print(f"  EXT5 diagnostics: {diag_ext}", flush=True)
    F_ec_dev = s24.encode_8_feature_backbones(X_ec_dev, lec_dev, spd_ref_dev, fm_args)
    F_eo_dev = s24.encode_8_feature_backbones(X_eo_dev, leo_dev, spd_ref_dev, fm_args)
    F_ec_ext = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_arms_ext = {k: s24.encode_8_feature_backbones(w, leo_ext, spd_ref_dev, fm_args) for k, w in waves_ext.items()}

    z6_age, z7_id = {}, {}
    comps = [*s24.WAVEFORM_COMPETITORS, "ComBat_Patched", "Feat_MeanShift"]
    for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
        m_age = s7.fit_ridge_loco_cv(F_ec_dev[bb][ok_dev], age_dev[ok_dev], c_dev[ok_dev], equal_cohort=False)
        cb_p = s20b.fit_combat_patched(F_ec_dev[bb][ok_dev], F_eo_dev[bb][ok_dev])
        f_cb = s20b.apply_combat_patched(F_arms_ext["Raw_Mismatched"][bb], cb_p)
        f_ms = F_arms_ext["Raw_Mismatched"][bb] + np.mean(F_ec_dev[bb][ok_dev] - F_eo_dev[bb][ok_dev], axis=0)[None, :]
        m_mix = s7.fit_ridge_loco_cv(
            np.concatenate([F_ec_dev[bb][ok_dev], F_eo_dev[bb][ok_dev]]),
            np.concatenate([age_dev[ok_dev], age_dev[ok_dev]]),
            np.concatenate([c_dev[ok_dev], c_dev[ok_dev]]),
            equal_cohort=False,
        )
        preds = {
            "Oracle_Target": s7.predict_ridge(m_age, F_ec_ext[bb]),
            **{k: s7.predict_ridge(m_age, F_arms_ext[k][bb]) for k in waves_ext},
            "ComBat_Patched": s7.predict_ridge(m_age, f_cb),
            "Feat_MeanShift": s7.predict_ridge(m_age, f_ms),
            "Mixed_Retrain": s7.predict_ridge(m_mix, F_arms_ext["Raw_Mismatched"][bb]),
        }
        arms_m = {k: {"mae": round(float(np.mean(np.abs(pv - age_ext))), 4), "r": round(float(np.corrcoef(pv, age_ext)[0, 1]), 4) if np.std(pv) > 1e-8 else 0.0} for k, pv in preds.items()}
        boot_d, pvals = {}, []
        for comp in comps:
            rb = s24.paired_boot_diff(np.abs(preds["WaveEdit_ZS"] - age_ext), np.abs(preds[comp] - age_ext), n_boot=n_boot, seed=SEED)
            boot_d[f"WaveEdit_ZS_vs_{comp}"] = rb
            pvals.append(rb["p_boot"])
        for comp, qv in zip(comps, s24.bh_fdr(pvals)):
            boot_d[f"WaveEdit_ZS_vs_{comp}"]["q_fdr_within_model"] = qv
        z6_age[bb] = {"arms": arms_m, "boot": boot_d}
        z7_id[bb] = {**{k: s7.id_retrieval(F_arms_ext[k][bb], F_ec_ext[bb]) for k in waves_ext}, "ComBat_Patched": s7.id_retrieval(f_cb, F_ec_ext[bb]), "Feat_MeanShift": s7.id_retrieval(f_ms, F_ec_ext[bb])}

    for arch in s24.CNNS:
        print(f"  Training {arch} on DEV4 EC (and Mixed_Retrain upper bound, person-grouped + fair rail-QC)...", flush=True)
        m_ec, sc_ec, ym_ec, ys_ec = train_cnn_unified(arch, X_ec_dev[ok_dev], lec_dev[ok_dev], age_dev[ok_dev], "reg", device, epochs=ep_cnn, seed=SEED, groups_tr=pid_dev[ok_dev])
        p_ec_ext, e_ec_ext = s24.infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, X_ec_ext, lec_ext, "reg", device)
        _, e_ec_dev = s24.infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, X_ec_dev[ok_dev], lec_dev[ok_dev], "reg", device)
        _, e_eo_dev = s24.infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, X_eo_dev[ok_dev], leo_dev[ok_dev], "reg", device)
        preds = {"Oracle_Target": p_ec_ext}
        embs_ext = {}
        for k, w in waves_ext.items():
            preds[k], embs_ext[k] = s24.infer_eeg_cnn(m_ec, sc_ec, ym_ec, ys_ec, w, leo_ext, "reg", device)
        w_h, b_h = m_ec.head.weight.detach().cpu().numpy().reshape(-1), float(m_ec.head.bias.detach().cpu().numpy().reshape(-1)[0])
        cb_p = s20b.fit_combat_patched(e_ec_dev, e_eo_dev)
        e_cb = s20b.apply_combat_patched(embs_ext["Raw_Mismatched"], cb_p)
        e_ms = embs_ext["Raw_Mismatched"] + np.mean(e_ec_dev - e_eo_dev, axis=0)[None, :]
        preds["ComBat_Patched"] = (e_cb @ w_h + b_h) * ys_ec + ym_ec
        preds["Feat_MeanShift"] = (e_ms @ w_h + b_h) * ys_ec + ym_ec
        g_mix_dev = np.concatenate([pid_dev[ok_dev], pid_dev[ok_dev]], axis=0)
        m_mix, sc_m, ym_m, ys_m = train_cnn_unified(
            arch,
            np.concatenate([X_ec_dev[ok_dev], X_eo_dev[ok_dev]]),
            np.concatenate([lec_dev[ok_dev], leo_dev[ok_dev]]),
            np.concatenate([age_dev[ok_dev], age_dev[ok_dev]]),
            "reg", device, epochs=ep_cnn, seed=SEED + 55, groups_tr=g_mix_dev,
        )
        preds["Mixed_Retrain"], _ = s24.infer_eeg_cnn(m_mix, sc_m, ym_m, ys_m, waves_ext["Raw_Mismatched"], leo_ext, "reg", device)
        arms_m = {k: {"mae": round(float(np.mean(np.abs(pv - age_ext))), 4), "r": round(float(np.corrcoef(pv, age_ext)[0, 1]), 4) if np.std(pv) > 1e-8 else 0.0} for k, pv in preds.items()}
        boot_d, pvals = {}, []
        for comp in comps:
            rb = s24.paired_boot_diff(np.abs(preds["WaveEdit_ZS"] - age_ext), np.abs(preds[comp] - age_ext), n_boot=n_boot, seed=SEED)
            boot_d[f"WaveEdit_ZS_vs_{comp}"] = rb
            pvals.append(rb["p_boot"])
        for comp, qv in zip(comps, s24.bh_fdr(pvals)):
            boot_d[f"WaveEdit_ZS_vs_{comp}"]["q_fdr_within_model"] = qv
        z6_age[arch] = {"arms": arms_m, "boot": boot_d}
        z7_id[arch] = {**{k: s7.id_retrieval(embs_ext[k], e_ec_ext) for k in waves_ext}, "ComBat_Patched": s7.id_retrieval(e_cb, e_ec_ext), "Feat_MeanShift": s7.id_retrieval(e_ms, e_ec_ext)}

    g_keys, g_p = [], []
    for bb in s24.ALL_10_MODELS:
        for kb, vb in z6_age[bb]["boot"].items():
            g_keys.append((bb, kb))
            g_p.append(vb["p_boot"])
    for (bb, kb), qg in zip(g_keys, s24.bh_fdr(g_p)):
        z6_age[bb]["boot"][kb]["q_fdr_global_100"] = qg

    cov_ec_ext = s14.compute_spd_covariances(X_ec_ext, lec_ext, shrink=0.05)
    log_ec_ext = np.stack([s14._spd_log(cov_ec_ext[i]) for i in range(len(cov_ec_ext))], axis=0).reshape(len(cov_ec_ext), -1)
    d_real_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext**2,1,keepdims=True)+np.sum(log_ref_dev_ec**2,1,keepdims=True).T-2*(log_ec_ext@log_ref_dev_ec.T),0)),axis=1)))
    cov_ec_ext_n = s24._trace_norm_covs(cov_ec_ext)
    log_ec_ext_n = np.stack([s14._spd_log(cov_ec_ext_n[i]) for i in range(len(cov_ec_ext_n))], axis=0).reshape(len(cov_ec_ext_n), -1)
    d_real_norm_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext_n**2,1,keepdims=True)+np.sum(log_ref_dev_ec_norm**2,1,keepdims=True).T-2*(log_ec_ext_n@log_ref_dev_ec_norm.T),0)),axis=1)))
    manifold_and_indiv = {
        k: {
            "spd_manifold": s24.compute_spd_manifold_audit(w, leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med),
            "individual_neurophys": s24.compute_individual_neurophys_r(w, leo_ext, X_ec_ext, lec_ext),
        }
        for k, w in waves_ext.items()
    }

    # PART 2: Z2_SLEEP (`ds004902`)
    print("\n[Part 2] Evaluating Z2_SLEEP (`ds004902`, GroupKFold + Cluster Bootstrap)...", flush=True)
    slp = s13.extract_paired_state_waveforms("ds004902", "NORM_SLEEP", "SLEEP_DEP")
    X_ec_slp, L_ec_slp, X_eo_slp, L_eo_slp = slp["X_ec"], slp["L_ec"], slp["X_eo"], slp["L_eo"]
    y_slp, g_slp = slp["y"].astype(int), slp["groups"].astype(int)
    waves_slp, diag_slp = synth_eo2ec_v2(X_eo_slp, L_eo_slp, np.array(["ds004902"] * len(y_slp)), bundle_dev4, device, site_split_b2=False)
    F_ec_slp = s24.encode_8_feature_backbones(X_ec_slp, L_ec_slp, spd_ref_dev, fm_args)
    F_arms_slp = {k: s24.encode_8_feature_backbones(w, L_eo_slp, spd_ref_dev, fm_args) for k, w in waves_slp.items()}
    z2_sleep = s24.eval_5fold_classification_all10(
        X_ec_slp, L_ec_slp, waves_slp, L_eo_slp, y_slp, g_slp,
        F_ec_slp, F_arms_slp,
        {k: v[ok_dev] for k, v in F_ec_dev.items()},
        {k: v[ok_dev] for k, v in F_eo_dev.items()},
        X_ec_dev[ok_dev], lec_dev[ok_dev], X_eo_dev[ok_dev], leo_dev[ok_dev],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 202,
    )

    # PART 3: Z4_ADHD Bidirectional (`TDBRAIN`, 3-source LOCO, equal rail-QC parity!)
    print("\n[Part 3] Fitting 3-Source LOCO Editors (equal rail-QC parity) for TDBRAIN ADHD Bidirectional...", flush=True)
    m_3src = c_dev != "tdbrain"
    bundle_3src = fit_all_editors_fair_qc(X_eo_dev[m_3src], X_ec_dev[m_3src], leo_dev[m_3src], lec_dev[m_3src], c_dev[m_3src], pid_dev[m_3src], device, ep_we, ep_gan, ep_vq, ep_cfm, fit_reverse=True)
    ok_3src = bundle_3src["ok_mask"]
    spd_ref_3 = s14.riemannian_mean(s14.compute_spd_covariances(X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], shrink=0.05))
    F_3_ec = s24.encode_8_feature_backbones(X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], spd_ref_3, fm_args)
    F_3_eo = s24.encode_8_feature_backbones(X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src], spd_ref_3, fm_args)

    m_adhd = (c_dev == "tdbrain") & ((lbl_dev == "ADHD") | (lbl_dev == "HC"))
    X_ec_ad, L_ec_ad, X_eo_ad, L_eo_ad = X_ec_dev[m_adhd], lec_dev[m_adhd], X_eo_dev[m_adhd], leo_dev[m_adhd]
    y_ad, pid_ad = (lbl_dev[m_adhd] == "ADHD").astype(int), pid_dev[m_adhd]
    n_uniq_ad = int(len(np.unique(pid_ad)))
    g_ad = pid_ad if n_uniq_ad < len(y_ad) else None
    print(f"  TDBRAIN ADHD vs HC: n={len(y_ad)} (unique_persons={n_uniq_ad})", flush=True)

    print("  [Part 3A] TDBRAIN ADHD Forward (EO -> EC)...", flush=True)
    waves_ad_fwd, diag_ad_fwd = synth_eo2ec_v2(X_eo_ad, L_eo_ad, np.array(["tdbrain"] * len(y_ad)), bundle_3src, device, site_split_b2=False)
    F_ec_ad = s24.encode_8_feature_backbones(X_ec_ad, L_ec_ad, spd_ref_3, fm_args)
    F_arms_ad_fwd = {k: s24.encode_8_feature_backbones(w, L_eo_ad, spd_ref_3, fm_args) for k, w in waves_ad_fwd.items()}
    z4_adhd_fwd = s24.eval_5fold_classification_all10(
        X_ec_ad, L_ec_ad, waves_ad_fwd, L_eo_ad, y_ad, g_ad,
        F_ec_ad, F_arms_ad_fwd, F_3_ec, F_3_eo,
        X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 301,
    )

    print("  [Part 3B] TDBRAIN ADHD Reverse (EC -> EO)...", flush=True)
    waves_ad_rev, diag_ad_rev = synth_ec2eo_v2(X_ec_ad, L_ec_ad, bundle_3src, device)
    F_eo_ad = s24.encode_8_feature_backbones(X_eo_ad, L_eo_ad, spd_ref_3, fm_args)
    F_arms_ad_rev = {k: s24.encode_8_feature_backbones(w, L_ec_ad, spd_ref_3, fm_args) for k, w in waves_ad_rev.items()}
    z4_adhd_rev = s24.eval_5fold_classification_all10(
        X_eo_ad, L_eo_ad, waves_ad_rev, L_ec_ad, y_ad, g_ad,
        F_eo_ad, F_arms_ad_rev, F_3_eo, F_3_ec,
        X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src], X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 302,
    )

    # PART 4: Automated Pre-Registered SOTA Go/No-Go Scorecard (STRICT Single-Subject WaveEdit_ZS!)
    n_rank1, n_fdr_raw = 0, 0
    z6_lb = {}
    for bb in s24.ALL_10_MODELS:
        arms = z6_age[bb]["arms"]
        pool = {k: arms[k]["mae"] for k in (*s24.WAVEFORM_COMPETITORS, "WaveEdit_ZS")}
        best_k = min(pool, key=pool.get)
        if best_k == "WaveEdit_ZS":
            n_rank1 += 1
        if z6_age[bb]["boot"]["WaveEdit_ZS_vs_Raw_Mismatched"]["q_fdr_global_100"] < 0.05 and arms["WaveEdit_ZS"]["mae"] < arms["Raw_Mismatched"]["mae"]:
            n_fdr_raw += 1
        z6_lb[bb] = {
            "best_zs_waveform_method": best_k, "best_zs_mae": pool[best_k],
            "WaveEdit_ZS_mae": arms["WaveEdit_ZS"]["mae"], "WaveEdit_B2_mae": arms["WaveEdit_B2"]["mae"],
            "WaveEdit_Plus_CFM_mae": arms["WaveEdit_Plus_CFM"]["mae"], "Raw_mae": arms["Raw_Mismatched"]["mae"],
            "FastICA_mae": arms["FastICA_EOG"]["mae"], "ASR_mae": arms["ASR"]["mae"], "Despike_mae": arms["Despike_Only"]["mae"],
            "Base_A_mae": arms["Base_A_Stationary"]["mae"], "CycleGAN_mae": arms["1D_CycleGAN"]["mae"],
            "VQ_VAE_mae": arms["VQ_VAE"]["mae"], "Standalone_CFM_mae": arms["Standalone_CFM"]["mae"],
            "ComBat_mae": arms["ComBat_Patched"]["mae"], "Feat_MS_mae": arms["Feat_MeanShift"]["mae"],
            "Mixed_Retrain_mae": arms["Mixed_Retrain"]["mae"], "Oracle_EC_mae": arms["Oracle_Target"]["mae"],
        }

    gate1 = n_rank1 >= 8
    gate2 = all(z6_age[c]["arms"]["WaveEdit_ZS"]["mae"] < min(z6_age[c]["arms"][comp]["mae"] for comp in s24.WAVEFORM_COMPETITORS) for c in s24.CNNS)
    we_spd = manifold_and_indiv["WaveEdit_ZS"]["spd_manifold"]["paired_le_dist_mean"]
    gen_spd = min(manifold_and_indiv[g]["spd_manifold"]["paired_le_dist_mean"] for g in ("Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM"))
    we_spdn = manifold_and_indiv["WaveEdit_ZS"]["spd_manifold"]["paired_le_dist_norm_mean"]
    gen_spdn = min(manifold_and_indiv[g]["spd_manifold"]["paired_le_dist_norm_mean"] for g in ("Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM"))
    gate3 = (we_spd <= gen_spd) and (we_spdn <= gen_spdn)

    verdict = {
        "primary_reference_arm": "WaveEdit_ZS (WaveEdit-v2: Fair Rail-QC + Scale-Equivariant + Weight-EMA)",
        "n_waveedit_zs_rank1_on_z6_ext5_of_10": n_rank1,
        "n_waveedit_zs_fdr_sig_vs_raw_of_10": n_fdr_raw,
        "gate_1_zs_sota_ge_8_of_10": gate1,
        "gate_2_zs_classic_cnns_pass": gate2,
        "gate_3_zs_spd_manifold_best_of_gen_raw_and_norm": gate3,
        "overall_stage1_pass": bool(gate1 and gate2 and gate3),
        "recommended_action": "PASS -> Freeze WaveEdit-v2 & proceed to Stage 2 (full 10x12x8 + scaling + osf_f6pw3 confirmation)" if (gate1 and gate2 and gate3) else "HOLD / INSPECT FAILED GATE",
    }

    payload = {
        "protocol": "step24c_xyz_stage1_waveedit_v2_locked_20261204",
        "eval_tier": "stage1_v2_model_lock_eval (strict zero-tuning confirmation reserved for Stage 2: osf_f6pw3 + untouched Z1/Z3/Z5/Z8)",
        "smoke": bool(args.smoke),
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "dimensions": {
            "X_models": list(s24.ALL_10_MODELS),
            "Y_methods": ["Oracle_Target", *waves_ext.keys(), "ComBat_Patched", "Feat_MeanShift", "Mixed_Retrain"],
            "Z_stage1_tasks": ["Z6_EXT5_AGE", "Z7_EXT5_ID", "Z2_SLEEP_EO2EC", "Z4_ADHD_EO2EC", "Z4_ADHD_EC2EO"],
        },
        "baseline_activity_diagnostics": {
            "ext5": diag_ext, "z2_sleep": diag_slp, "z4_adhd_fwd": diag_ad_fwd, "z4_adhd_rev": diag_ad_rev,
            "tdbrain_adhd_unique_persons": n_uniq_ad, "tdbrain_adhd_n_rows": int(len(y_ad)),
        },
        "z6_leaderboard_summary": z6_lb,
        "stage1_verdict": verdict,
        "z6_ext5_brain_age_all10": z6_age,
        "z7_ext5_identity_all10": z7_id,
        "ext5_manifold_and_individual_neurophys": manifold_and_indiv,
        "z2_ds004902_sleep_dep_all10": z2_sleep,
        "z4_tdbrain_adhd_eo2ec_all10": z4_adhd_fwd,
        "z4_tdbrain_adhd_ec2eo_all10": z4_adhd_rev,
    }

    out_p = RES_DIR / ("step24c_xyz_stage1_waveedit_v2_locked_smoke.json" if args.smoke else "step24c_xyz_stage1_waveedit_v2_locked.json")
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== DONE in {time.time() - t0:.1f}s -> {out_p} ===", flush=True)
    print(f"STAGE 1 VERDICT: {json.dumps(verdict, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
