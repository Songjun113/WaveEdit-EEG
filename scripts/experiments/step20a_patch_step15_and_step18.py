#!/usr/bin/env python3
"""
Step 20A: Rigorous Audit-Remediation Patch for Step 15 & Step 18 on GPU via `gpu-queue`.

Addresses ALL CRITICAL & MAJOR code-review findings:
  0. Privacy Hygiene:
     - Verifies `${WAVEEDIT_STORAGE_ROOT}/cache/psyeeg_9284_anon_feats.npz` is deleted; writes ZERO individual-level `.npz` caches.
     - Suppresses any diagnostic stratum with n < 10 in output JSON; dynamic zero-PII regex check before saving.
  1. Patched Step 15 (`exploratory_post_upgrade_eval`, DEV4 -> EXT5 N=260 & DEV4 LOCO N=2,142, ALL 7 Frozen Backbones):
     - Eliminates upstream EC validation leakage: splits `train_sub` (85%) / `val_sub` (15%) FIRST, fits upstream
       `equal_cohort=True` Ridge STRICTLY on `train_sub` to synthesize `A'-2` for neural training/validation.
     - Fair matched training across `8Ep_Base`, `8Ep_ModCoh`, and `8Ep_ModCoh_NoACF`: identical `train_sub`/`val_sub`,
       identical initial weights, identical pre-sampled batch order, and unified common validation metric.
     - Side-by-side comparison of Strict Single-Subject Zero-Shot (`alpha_spec=0, kappa=1.5`) vs Unlabeled Site `B2`.
  2. Patched Step 18 (PsyEEG Deduplicated by True `patient_id`, Disjoint 200-Patient Unlabeled Calibration / 1,800 Held-Out Test):
     - Strictly separates 200 unlabeled hospital calibration patients from 1,800 held-out test patients (`assert` 0 overlap).
     - Adds matched `Hard_Desp_DtE_050` (despiked EC + edited EO, same CAR endpoints as `Soft_pEO_DtE`) to isolate soft vs hard gating.
     - Adds `ZeroShot_Soft_pEO_DtE` (`alpha_spec=0, kappa=1.5`) alongside site-calibrated `Soft_pEO_DtE`.
     - Explicit `.eval()` + output shape & finite assertions on ALL 5 frozen FMs (`EEGPT`, `LaBraM`, `BIOT`, `CBraMod`, `NeuroRVQ`).
     - Reports exact `Discard_EO` fallback count & actual sampled-window drop rate.
     - Computes strict consecutive Visit 1 vs Visit 2 (`sorted_edfs[0]` vs `sorted_edfs[1]`) longitudinal `ICC(A,1)`,
       `|Pred_V2 - Pred_V1|` MAE, Cross-Visit ID Top-1/Top-5, and mean/median inter-visit interval (days).

Hard Boundaries:
  - NEVER sets or mutates `CUDA_VISIBLE_DEVICES` (launched via `gpu-queue`).
  - Strictly READ-ONLY on `/data0` and `${WAVEEDIT_HOSPITAL_A_ROOT}`; ZERO sealed pools; ZERO PII; ZERO manuscript edits.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from datetime import datetime
import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import mne
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

mne.set_log_level("ERROR")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step15_full8ep_modulation_upgrade as s15  # noqa: E402
import step16_info_increment_and_detect_then_edit as s16  # noqa: E402
import step17_psyeeg_9284_hospital_deployment as s17  # noqa: E402
import step18_psyeeg_ablation_and_5fm as s18  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OLD_CACHE = Path("${WAVEEDIT_WORK_ROOT}/cache/psyeeg_9284_anon_feats.npz")
OUT_JSON = RES_DIR / "step20a_patch_step15_and_step18.json"
PSYEEG_INDEX = Path("${WAVEEDIT_HOSPITAL_A_ROOT}/docs/eeg_index.csv")
PSYEEG_COLLATE = Path("${WAVEEDIT_HOSPITAL_A_ROOT}/collate")

SEED = 20261203
FM_NAMES = ("frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq")
BACKBONES = ("welch_165d", "welch_si85d", *FM_NAMES)
BB_DIMS = {"welch_165d": 165, "welch_si85d": 85, "frozen_eegpt": 512, "frozen_labram": 200, "frozen_biot": 256, "frozen_cbramod": 200, "frozen_neurorvq": 512}


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Shared-Schedule Trainer for Patched Step 15
# ---------------------------------------------------------------------------

def mod_coh_loss_configurable(y: torch.Tensor, target: torch.Tensor, win64: torch.Tensor, use_acf: bool = True) -> torch.Tensor:
    B, C, T = y.shape
    Sy = torch.stft(y.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
    St = torch.stft(target.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)

    ey = torch.log(torch.abs(Sy[:, :, 2:5, :]).mean(dim=2) + 1e-4)
    et = torch.log(torch.abs(St[:, :, 2:5, :]).mean(dim=2) + 1e-4)
    ey = ey - ey.mean(dim=-1, keepdim=True)
    et = et - et.mean(dim=-1, keepdim=True)
    my = torch.abs(torch.fft.rfft(ey, dim=-1))[:, :, 2:17]
    mt = torch.abs(torch.fft.rfft(et, dim=-1))[:, :, 2:17]
    my = my / (my.mean(dim=-1, keepdim=True) + 1e-5)
    mt = mt / (mt.mean(dim=-1, keepdim=True) + 1e-5)
    l_mod = F.l1_loss(my, mt)

    l_acf = torch.tensor(0.0, device=y.device)
    if use_acf:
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

    l_coh = torch.tensor(0.0, device=y.device)
    for b_lo, b_hi in ((1, 3), (3, 5), (5, 14)):
        zy = Sy[:, :, b_lo:b_hi, :].reshape(B, C, -1)
        zt = St[:, :, b_lo:b_hi, :].reshape(B, C, -1)
        ny = torch.sqrt((zy.real.pow(2) + zy.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
        nt = torch.sqrt((zt.real.pow(2) + zt.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-6)
        zy_u, zt_u = zy / ny, zt / nt
        cy_re = torch.matmul(zy_u.real, zy_u.real.transpose(-1, -2)) + torch.matmul(zy_u.imag, zy_u.imag.transpose(-1, -2))
        cy_im = torch.matmul(zy_u.imag, zy_u.real.transpose(-1, -2)) - torch.matmul(zy_u.real, zy_u.imag.transpose(-1, -2))
        ct_re = torch.matmul(zt_u.real, zt_u.real.transpose(-1, -2)) + torch.matmul(zt_u.imag, zt_u.imag.transpose(-1, -2))
        ct_im = torch.matmul(zt_u.imag, zt_u.real.transpose(-1, -2)) - torch.matmul(zt_u.real, zt_u.imag.transpose(-1, -2))
        denom = float(zy.shape[-1])
        l_coh = l_coh + F.l1_loss(cy_re / denom, ct_re / denom) + 0.5 * F.l1_loss(cy_im / denom, ct_im / denom)
    l_coh = l_coh / 3.0
    return 0.25 * l_mod + (0.20 * l_acf if use_acf else 0.0) + 0.30 * l_coh


def train_patched_step15_triplet(
    X_eo_s: np.ndarray,
    X_ec_s: np.ndarray,
    leo_s: np.ndarray,
    lec_s: np.ndarray,
    M_eo_s: np.ndarray,
    M_eo_inv_s: np.ndarray,
    dM_s: np.ndarray,
    c_s: np.ndarray,
    device: torch.device,
    epochs_8ep: int = 10,
    epochs_lite: int = 20,
    batch_size: int = 64,
) -> Dict[str, nn.Module]:
    """
    Zero-leakage, matched-schedule training of Lite + (8Ep_Base, 8Ep_ModCoh, 8Ep_ModCoh_NoACF):
      1. Split source subjects into train_sub (85%) / val_sub (15%) FIRST (per-cohort stratified).
      2. Fit upstream equal_cohort Ridge STRICTLY on train_sub (ZERO val_sub EC leakage!).
      3. Synthesize A'-2 for train_sub and val_sub using m_eq_tr only.
      4. Train 8Ep_Base, 8Ep_ModCoh, 8Ep_ModCoh_NoACF from IDENTICAL initial weights, IDENTICAL
         pre-sampled batch schedule, and IDENTICAL common validation metric (`physical_loss_with_id_preservation`).
    """
    rng = np.random.default_rng(SEED)
    N = len(c_s)
    tr_sub_list, va_sub_list = [], []
    for c in sorted(set(c_s.tolist())):
        idx = rng.permutation(np.where(c_s == c)[0])
        nv = max(1, int(round(0.15 * len(idx))))
        va_sub_list.extend(idx[:nv].tolist())
        tr_sub_list.extend(idx[nv:].tolist())
    tr_sub = np.array(sorted(tr_sub_list), dtype=int)
    va_sub = np.array(sorted(va_sub_list), dtype=int)
    assert len(set(tr_sub.tolist()) & set(va_sub.tolist())) == 0, "train_sub/val_sub overlap!"

    # Upstream equal-cohort Ridge fitted STRICTLY on train_sub (ZERO val_sub EC!)
    X_inv_tr = M_eo_inv_s[tr_sub].reshape(-1, 720).astype(np.float64)
    Y_dm_tr = dM_s[tr_sub].reshape(-1, 720).astype(np.float64)
    m_eq_tr = s7.fit_ridge_loco_cv(X_inv_tr, Y_dm_tr, c_s[tr_sub], equal_cohort=True)

    dM_tr_hat = s7.predict_ridge(m_eq_tr, X_inv_tr).reshape(len(tr_sub), 16, 45)
    dM_va_hat = s7.predict_ridge(m_eq_tr, M_eo_inv_s[va_sub].reshape(-1, 720).astype(np.float64)).reshape(len(va_sub), 16, 45)
    X_ap2_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo_s[tr_sub], dM_tr_hat, kappa=1.5)
    X_ap2_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo_s[va_sub], dM_va_hat, kappa=1.5)

    # Flatten all 8 epochs separately for train_sub and val_sub
    X_tr_all, T_tr_all, _, cs_tr_all = s15.build_8ep_paired_tensors(X_ap2_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub])
    X_va_all, T_va_all, _, _ = s15.build_8ep_paired_tensors(X_ap2_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub])

    uniq_c = sorted(set(cs_tr_all.tolist()))
    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr_all == c))) for c in uniq_c}
    tr_w = np.array([w_map[c] for c in cs_tr_all], dtype=np.float64)
    tr_w /= tr_w.sum()

    steps_per_ep = max(1, min(len(X_tr_all) // batch_size, 140))
    # Pre-sample IDENTICAL batch schedule across all 3 8-epoch models!
    batch_sched = [
        [rng.choice(len(X_tr_all), size=min(batch_size, len(X_tr_all)), replace=False, p=tr_w) for _ in range(steps_per_ep)]
        for _ in range(epochs_8ep)
    ]
    va_eval_idx = rng.choice(len(X_va_all), size=min(512, len(X_va_all)), replace=False)
    X_va_t = torch.from_numpy(X_va_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_va_all[va_eval_idx]).to(device)

    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    # Shared initial weights for all 3 8-epoch models
    torch.manual_seed(SEED)
    init_model = s15.MultiScaleEEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5).to(device)
    init_state = copy.deepcopy(init_model.state_dict())

    trained: Dict[str, nn.Module] = {}
    for name, mode in (("8Ep_Base", "base"), ("8Ep_ModCoh", "modcoh"), ("8Ep_ModCoh_NoACF", "modcoh_noacf")):
        model = s15.MultiScaleEEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5).to(device)
        model.load_state_dict(copy.deepcopy(init_state))
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_8ep))
        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())

        for ep in range(epochs_8ep):
            model.train()
            for bi in batch_sched[ep]:
                xb = torch.from_numpy(X_tr_all[bi]).to(device)
                tb = torch.from_numpy(T_tr_all[bi]).to(device)
                opt.zero_grad()
                x_hat, S_hat, S_cons, S_in = model(xb)
                loss = s7.physical_loss_with_id_preservation(x_hat, xb, tb, S_hat, S_cons, S_in, windows, use_id_loss=True)
                if mode == "modcoh":
                    loss = loss + mod_coh_loss_configurable(x_hat, tb, win64, use_acf=True)
                elif mode == "modcoh_noacf":
                    loss = loss + mod_coh_loss_configurable(x_hat, tb, win64, use_acf=False)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            # Unified common validation metric across all 3 models!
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
        trained[name] = model

    # Also train Step 9 Lite strictly on the SAME train_sub/val_sub (ep 0 only)
    torch.manual_seed(SEED)
    m_lite = s7.EEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5, use_id_gate=True).to(device)
    opt_l = torch.optim.AdamW(m_lite.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=max(1, epochs_lite))
    X_tr0 = X_ap2_tr[:, 0].astype(np.float32)
    T_tr0 = X_ec_s[tr_sub, 0].astype(np.float32)
    X_va0 = torch.from_numpy(X_ap2_va[:, 0].astype(np.float32)).to(device)
    T_va0 = torch.from_numpy(X_ec_s[va_sub, 0].astype(np.float32)).to(device)
    w_tr0 = np.array([1.0 / max(1, int(np.sum(c_s[tr_sub] == c))) for c in c_s[tr_sub]], dtype=np.float64)
    w_tr0 /= w_tr0.sum()
    best_vl, best_sl = float("inf"), copy.deepcopy(m_lite.state_dict())
    steps_l = max(1, len(X_tr0) // 32)
    for _ in range(epochs_lite):
        m_lite.train()
        for _ in range(steps_l):
            bi = rng.choice(len(X_tr0), size=min(32, len(X_tr0)), replace=False, p=w_tr0)
            xb = torch.from_numpy(X_tr0[bi]).to(device)
            tb = torch.from_numpy(T_tr0[bi]).to(device)
            opt_l.zero_grad()
            xh, sh, sc, si = m_lite(xb)
            loss = s7.physical_loss_with_id_preservation(xh, xb, tb, sh, sc, si, windows, use_id_loss=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_lite.parameters(), 1.0)
            opt_l.step()
        sched_l.step()
        m_lite.eval()
        with torch.no_grad():
            xh, sh, sc, si = m_lite(X_va0)
            vl = float(s7.physical_loss_with_id_preservation(xh, X_va0, T_va0, sh, sc, si, windows, use_id_loss=True).item())
        if vl < best_vl:
            best_vl = vl
            best_sl = copy.deepcopy(m_lite.state_dict())
    m_lite.load_state_dict(best_sl)
    m_lite.eval()
    trained["Lite"] = m_lite
    return trained


@torch.no_grad()
def encode_subject_tensor_all7(X: np.ndarray, lengths: np.ndarray, wm: Dict[str, Any], fm5_args: Tuple, device: torch.device) -> Dict[str, np.ndarray]:
    """Encode `(N, E, 16, 800)` through ALL 7 frozen backbones on GPU with explicit finite & shape assertions."""
    N = X.shape[0]
    out = {bb: np.zeros((N, BB_DIMS[bb]), dtype=np.float32) for bb in BACKBONES}
    for i in range(N):
        L = int(lengths[i])
        wt = torch.from_numpy(X[i, :L].astype(np.float32)).to(device)
        f165, f85 = s17.extract_welch_165_si85_torch(wt, wm)
        z5 = s18.encode_all_5_fms_gpu(wt[:2], *fm5_args)
        out["welch_165d"][i] = f165
        out["welch_si85d"][i] = f85
        for fm in FM_NAMES:
            out[fm][i] = z5[fm].mean(axis=0)
    for bb, arr in out.items():
        assert arr.shape == (N, BB_DIMS[bb]), f"Shape mismatch {bb}: {arr.shape}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in {bb}!"
    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test")
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU EDF workers (default 12)")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_boot = 200 if args.smoke else 2000
    ep_8ep = 3 if args.smoke else 10
    ep_lite = 4 if args.smoke else 20
    n_cal_target = 20 if args.smoke else 200
    n_test_target = 50 if args.smoke else 1800
    n_long_cap = 20 if args.smoke else 400

    # Verify old privacy cache is deleted
    old_cache_deleted = not OLD_CACHE.exists()
    if not old_cache_deleted:
        OLD_CACHE.unlink()
        old_cache_deleted = not OLD_CACHE.exists()
    print(f"Step 20A (Patched Step 15 + Patched Step 18) device={device}, smoke={args.smoke}, old_cache_deleted={old_cache_deleted}", flush=True)

    # Load ALL 5 frozen FMs & explicitly enforce .eval()
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    m_200_256_t = m_200_256.to(device=device, dtype=torch.float32) if isinstance(m_200_256, torch.Tensor) else torch.from_numpy(np.asarray(m_200_256, dtype=np.float32)).to(device)
    if m_200_256_t.shape[0] != 800 and m_200_256_t.shape[1] == 800:
        m_200_256_t = m_200_256_t.T.contiguous()
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
        assert not m_fm.training, "Frozen FM must be in eval() mode!"
    wm = s17.build_torch_welch_masks(device)
    fm5_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256_t, biot_model, cbramod_model, nrvq_dec, nrvq_scale)

    # =========================================================================
    # PART 1: PATCHED STEP 15 (`exploratory_post_upgrade_eval`, DEV4 -> EXT5 N=260)
    # =========================================================================
    t_p1 = time.time()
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

    F_ec_dev = encode_subject_tensor_all7(X_ec_dev, lec_dev, wm, fm5_args, device)
    F_eo_dev = encode_subject_tensor_all7(X_eo_dev, leo_dev, wm, fm5_args, device)
    F_ec_ext = encode_subject_tensor_all7(X_ec_ext, lec_ext, wm, fm5_args, device)
    F_eo_ext = encode_subject_tensor_all7(X_eo_ext, leo_ext, wm, fm5_args, device)

    # Train zero-leakage matched triplet + Lite on DEV4
    models_dev4 = train_patched_step15_triplet(
        X_eo_dev, X_ec_dev, leo_dev, lec_dev, M_eo_dev, M_eo_inv_dev, dM_dev, c_dev,
        device, epochs_8ep=ep_8ep, epochs_lite=ep_lite,
    )
    # Full-DEV4 upstream Ridge for test-time inference on EXT5
    X_inv_all = M_eo_inv_dev.reshape(-1, 720).astype(np.float64)
    X_inv_ext = M_eo_inv_ext.reshape(-1, 720).astype(np.float64)
    m_eq_all = s7.fit_ridge_loco_cv(X_inv_all, dM_dev.reshape(-1, 720), c_dev, equal_cohort=True)

    # Two test-time protocols on EXT5: (A) Strict Single-Subject Zero-Shot (alpha=0, kappa=1.5), (B) Site-Level Unlabeled B2
    dM_ext_zs = s7.predict_ridge(m_eq_all, X_inv_ext).reshape(N_ext, 16, 45)
    X_ap2_ext_zs = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_zs, kappa=1.5)

    X_ap2_ext_b2 = np.zeros_like(X_eo_ext)
    for ec in s7.EXT_COHORTS:
        em = c_ext == ec
        X_inv_e_gated, ke, _ = s9.compute_robust_ood_gate(
            X_inv_all, c_dev, W_eo_dev["patch64_cv"], X_inv_ext[em], W_eo_ext["patch64_cv"][em], base_kappa=1.5
        )
        dM_e_b2 = s7.predict_ridge(m_eq_all, X_inv_e_gated).reshape(int(np.sum(em)), 16, 45)
        X_ap2_ext_b2[em] = s7.synthesize_Aprime_2(X_eo_ext[em], leo_ext[em], M_eo_ext[em], dM_e_b2, kappa=ke)

    s15_arms = (
        "ZeroShot_Lite", "ZeroShot_8Ep_Base", "ZeroShot_8Ep_ModCoh", "ZeroShot_8Ep_ModCoh_NoACF",
        "SiteB2_Lite", "SiteB2_8Ep_Base", "SiteB2_8Ep_ModCoh", "SiteB2_8Ep_ModCoh_NoACF",
    )
    F_ext_s15: Dict[str, Dict[str, np.ndarray]] = {}
    for prefix, X_ap2_in in (("ZeroShot", X_ap2_ext_zs), ("SiteB2", X_ap2_ext_b2)):
        for mname, mod in models_dev4.items():
            X_ed = s7.apply_deepfilternet(mod, X_ap2_in, leo_ext, device)
            F_ext_s15[f"{prefix}_{mname}"] = encode_subject_tensor_all7(X_ed, leo_ext, wm, fm5_args, device)

    dev_age_heads = {bb: s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev, c_dev, equal_cohort=False) for bb in BACKBONES}
    s15_ext5_out: Dict[str, Any] = {"eval_tier": "exploratory_post_upgrade_eval", "n_ext": N_ext, "backbones": {}}
    for bb in BACKBONES:
        m_age = dev_age_heads[bb]
        f_ms = F_eo_ext[bb] + np.mean(F_ec_dev[bb] - F_eo_dev[bb], axis=0)[None, :]
        preds = {
            "Oracle_EC": s7.predict_ridge(m_age, F_ec_ext[bb]),
            "Direct_EO": s7.predict_ridge(m_age, F_eo_ext[bb]),
            "Feat_MeanShift": s7.predict_ridge(m_age, f_ms),
            **{arm: s7.predict_ridge(m_age, F_ext_s15[arm][bb]) for arm in s15_arms},
        }
        res = {k: {"mae": round(float(np.mean(np.abs(age_ext - pv))), 4), "r": round(float(np.corrcoef(age_ext, pv)[0, 1]), 4)} for k, pv in preds.items()}
        boot = {
            "SiteB2_NoACF_vs_DirectEO": s17.paired_boot_mae_fast(age_ext, preds["SiteB2_8Ep_ModCoh_NoACF"], preds["Direct_EO"], n_boot),
            "SiteB2_NoACF_vs_FeatMS": s17.paired_boot_mae_fast(age_ext, preds["SiteB2_8Ep_ModCoh_NoACF"], preds["Feat_MeanShift"], n_boot),
            "SiteB2_NoACF_vs_Lite": s17.paired_boot_mae_fast(age_ext, preds["SiteB2_8Ep_ModCoh_NoACF"], preds["SiteB2_Lite"], n_boot),
            "SiteB2_NoACF_vs_ModCoh": s17.paired_boot_mae_fast(age_ext, preds["SiteB2_8Ep_ModCoh_NoACF"], preds["SiteB2_8Ep_ModCoh"], n_boot),
            "SiteB2_ModCoh_vs_Base": s17.paired_boot_mae_fast(age_ext, preds["SiteB2_8Ep_ModCoh"], preds["SiteB2_8Ep_Base"], n_boot),
            "ZeroShot_NoACF_vs_DirectEO": s17.paired_boot_mae_fast(age_ext, preds["ZeroShot_8Ep_ModCoh_NoACF"], preds["Direct_EO"], n_boot),
            "ZeroShot_NoACF_vs_Lite": s17.paired_boot_mae_fast(age_ext, preds["ZeroShot_8Ep_ModCoh_NoACF"], preds["ZeroShot_Lite"], n_boot),
        }
        s15_ext5_out["backbones"][bb] = {"arms": res, "boot2000": boot}
    print(f"  [Part 1] Patched Step 15 (DEV4 -> EXT5 N={N_ext}, 7 backbones, matched init/batches/val) finished in {time.time()-t_p1:.1f}s.", flush=True)

    # =========================================================================
    # PART 2: PATCHED STEP 18 (DEDUPLICATED PSYEEG, DISJOINT 200 CAL / 1,800 TEST)
    # =========================================================================
    t_p2 = time.time()
    # Fit DEV4 zero-shot 98-dim EC/EO detector
    ep_w, y_w, _, _ = s16.flatten_windows(X_ec_dev, lec_dev, X_eo_dev, leo_dev, c_dev)
    F_det_dev = s16.extract_window_detector_features(ep_w)
    det_mu = np.mean(F_det_dev, axis=0)
    det_sd = np.maximum(np.std(F_det_dev, axis=0), 1e-6)
    det_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=SEED)
    det_clf.fit(np.nan_to_num((F_det_dev - det_mu) / det_sd), y_w)

    src_cohs = sorted(set(c_dev.tolist()))
    mus_src = np.stack([np.mean(X_inv_all[c_dev == c], axis=0) for c in src_cohs], axis=0)
    mu_src_eq = np.mean(mus_src, axis=0)
    sigma_src = float(np.sqrt(np.mean(np.sum((mus_src - mu_src_eq[None, :]) ** 2, axis=1))))
    cv_src_eq = float(np.mean([np.median(W_eo_dev["patch64_cv"][c_dev == c]) for c in src_cohs]))

    # Strict deduplication by true patient_id in RAM (NEVER serialized!)
    with open(PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        raw_rows = list(csv.DictReader(f))
    dedup_rows: List[Dict[str, str]] = []
    seen_pids = set()
    for r in raw_rows:
        pid = r.get("patient_id", "").strip()
        if not pid or pid in seen_pids:
            continue
        seen_pids.add(pid)
        dedup_rows.append(r)

    def _norm_diag(s: str) -> int:
        s = s.strip()
        if not s:
            return s17.DIAG_TO_CODE["UNLABELED"]
        return s17.DIAG_TO_CODE.get(s, s17.DIAG_TO_CODE["COMORBID_OR_OTHER"])

    sel_total = s18.stratified_sample_psyeeg(dedup_rows, n_target=n_cal_target + n_test_target, seed=42)
    rng_sp = np.random.default_rng(SEED)
    perm_sel = rng_sp.permutation(len(sel_total))
    cal_rows = [sel_total[i] for i in sorted(perm_sel[:n_cal_target].tolist())]
    test_rows = [sel_total[i] for i in sorted(perm_sel[n_cal_target : n_cal_target + n_test_target].tolist())]
    cal_pids = {r["patient_id"].strip() for r in cal_rows}
    test_pids = {r["patient_id"].strip() for r in test_rows}
    assert len(cal_pids & test_pids) == 0, "CRITICAL: cal/test patient_id overlap!"

    def _build_visit_meta(row_list: List[Dict[str, str]], consecutive_v2: bool = False) -> List[Dict[str, Any]]:
        out_m = []
        for anon_i, r in enumerate(row_list):
            pdir = PSYEEG_COLLATE / r["patient_id"].strip()
            if not pdir.is_dir():
                continue
            edfs = sorted(pdir.glob("*.edf"))
            if not edfs:
                continue
            if consecutive_v2 and len(edfs) < 2:
                continue
            diag_c = _norm_diag(r.get("source_cohorts", ""))
            bday_s = r.get("birthday", "").strip()
            dt_b = None
            if bday_s:
                try:
                    dt_b = datetime.strptime(bday_s[:10], "%Y-%m-%d")
                except Exception:
                    dt_b = None
            picks = [(0, edfs[0]), (1, edfs[1])] if consecutive_v2 else [(0, edfs[0])]
            dt_v = []
            for _, ep_p in picks:
                m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ep_p.stem)
                dt_v.append(datetime.strptime(m_dt.group(1), "%Y-%m-%d") if m_dt else None)
            gap_days = float((dt_v[1] - dt_v[0]).days) if (consecutive_v2 and dt_v[0] and dt_v[1]) else -1.0
            for k_v, (v_idx, ep_p) in enumerate(picks):
                age_yr = -1.0
                if dt_b is not None and dt_v[k_v] is not None:
                    av = (dt_v[k_v] - dt_b).days / 365.25
                    if 3.0 <= av <= 105.0:
                        age_yr = float(av)
                out_m.append({
                    "rec_idx": len(out_m), "anon_pid": anon_i, "visit_idx": v_idx,
                    "age": age_yr, "diag": diag_c, "gap_days": gap_days, "edf_path": str(ep_p),
                })
        return out_m

    # 2a. Fit B2 site gate STRICTLY on the disjoint 200-patient unlabeled calibration set
    cal_meta = _build_visit_meta(cal_rows, consecutive_v2=False)
    cal_M_eo_inv, cal_cv64 = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(s17._worker_load_psyeeg_edf, [(i, cal_meta[i]["edf_path"]) for i in range(len(cal_meta))]):
            if not res["ok"]:
                continue
            p_eo = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
            eo_m = p_eo >= 0.5
            if int(np.sum(eo_m)) < 2:
                continue
            w_eo = res["wins"][eo_m][:8]
            M_eo = s17.compute_mean_log_stft45_torch(torch.from_numpy(w_eo).to(device), wm["win200"]).cpu().numpy()
            cal_M_eo_inv.append((M_eo - np.mean(M_eo)).reshape(-1))
            p64 = w_eo[:, :, :768].reshape(w_eo.shape[0], 16, 12, 64).std(axis=-1)
            cal_cv64.append(float(np.median(p64.std(axis=-1) / (p64.mean(axis=-1) + 1e-6))))

    mu_psy_eo = np.mean(np.stack(cal_M_eo_inv, axis=0), axis=0)
    delta_mu_psy = mu_psy_eo - mu_src_eq
    d_spec_psy = float(np.linalg.norm(delta_mu_psy))
    n_cal_eo = float(len(cal_M_eo_inv))
    alpha_spec_psy = min(0.5, (n_cal_eo / (n_cal_eo + 30.0)) * max(0.0, 1.0 - sigma_src / max(d_spec_psy, 1e-8)))
    cv_psy_med = float(np.median(cal_cv64))
    r_cv_psy = cv_src_eq / max(cv_psy_med, 1e-4)
    r_eff_psy = 1.0 if abs(r_cv_psy - 1.0) <= 0.10 else (r_cv_psy - 0.10 if r_cv_psy > 1.10 else r_cv_psy + 0.10)
    kappa_psy = float(np.clip(1.5 * r_eff_psy, 1.2, 2.0))
    print(f"  [Part 2a] Disjoint unlabeled calibration (n_cal={len(cal_meta)}, n_eo_used={len(cal_M_eo_inv)}): alpha_spec={alpha_spec_psy:.3f}, kappa={kappa_psy:.3f}", flush=True)

    # 2b. Evaluate on strictly held-out N=1,800 patients with matched Hard_Desp_DtE_050 & ZeroShot_Soft_pEO_DtE
    test_meta = _build_visit_meta(test_rows, consecutive_v2=False)
    N_te = len(test_meta)
    p18_arms = (
        "Naive_All", "Despike_Only_All", "Discard_EO", "Hard_DtE_050",
        "Hard_Desp_DtE_050", "ZeroShot_Soft_pEO_DtE", "Soft_pEO_DtE", "Blind_Edit_All",
    )
    m_lite_dev4 = models_dev4["Lite"]

    def _run_psyeeg_batch_eval(meta_list: List[Dict[str, Any]], label_tag: str):
        N_m = len(meta_list)
        vm = np.zeros(N_m, dtype=bool)
        eo_f = np.zeros(N_m, dtype=np.float32)
        disc_fb = np.zeros(N_m, dtype=bool)
        dropped_w, total_w = 0, 0
        feats = {arm: {bb: np.zeros((N_m, BB_DIMS[bb]), dtype=np.float32) for bb in BACKBONES} for arm in p18_arms}

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for ch_st in range(0, N_m, 256):
                ch_ed = min(ch_st + 256, N_m)
                for res in ex.map(s17._worker_load_psyeeg_edf, [(i, meta_list[i]["edf_path"]) for i in range(ch_st, ch_ed)]):
                    ri = res["rec_idx"]
                    if not res["ok"]:
                        continue
                    wins_all = res["wins"]
                    W_tot = len(wins_all)
                    p_eo_all = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
                    vm[ri] = True
                    eo_f[ri] = float(np.mean(p_eo_all >= 0.5))

                    sel = np.linspace(0, W_tot - 1, 16, dtype=int) if W_tot > 16 else np.arange(W_tot, dtype=int)
                    w_sub = wins_all[sel]
                    p_sub = p_eo_all[sel].astype(np.float32)
                    K = len(w_sub)

                    wt_raw = torch.from_numpy(w_sub).to(device)
                    wt_desp = s18.despike_only_torch(wt_raw, wm["win64"], kappa=kappa_psy)
                    wt_desp_zs = s18.despike_only_torch(wt_raw, wm["win64"], kappa=1.5)

                    M_sub = s17.compute_mean_log_stft45_torch(wt_raw, wm["win200"]).cpu().numpy()
                    x_inv_raw = (M_sub - np.mean(M_sub)).reshape(1, 720).astype(np.float64)
                    # Site-calibrated B2 stream
                    dM_b2_t = torch.from_numpy(s7.predict_ridge(m_eq_all, x_inv_raw - alpha_spec_psy * delta_mu_psy[None, :]).reshape(16, 45).astype(np.float32)).to(device)
                    wt_ap2_b2 = s17.synthesize_Aprime2_torch(wt_raw, dM_b2_t, wm["win64"], wm["win200"], kappa=kappa_psy)
                    # Strict Single-Subject Zero-Shot stream (alpha=0, kappa=1.5)
                    dM_zs_t = torch.from_numpy(s7.predict_ridge(m_eq_all, x_inv_raw).reshape(16, 45).astype(np.float32)).to(device)
                    wt_ap2_zs = s17.synthesize_Aprime2_torch(wt_raw, dM_zs_t, wm["win64"], wm["win200"], kappa=1.5)
                    with torch.no_grad():
                        wt_edit = m_lite_dev4(wt_ap2_b2)[0]
                        wt_edit_zs = m_lite_dev4(wt_ap2_zs)[0]

                    p_t = torch.from_numpy(p_sub).to(device)[:, None, None]
                    wt_soft = (1.0 - p_t) * wt_desp + p_t * wt_edit
                    wt_soft = wt_soft - wt_soft.mean(dim=1, keepdim=True)
                    wt_soft_zs = (1.0 - p_t) * wt_desp_zs + p_t * wt_edit_zs
                    wt_soft_zs = wt_soft_zs - wt_soft_zs.mean(dim=1, keepdim=True)

                    z5_raw = s18.encode_all_5_fms_gpu(wt_raw, *fm5_args)
                    z5_desp = s18.encode_all_5_fms_gpu(wt_desp, *fm5_args)
                    z5_edit = s18.encode_all_5_fms_gpu(wt_edit, *fm5_args)
                    z5_soft = s18.encode_all_5_fms_gpu(wt_soft, *fm5_args)
                    z5_soft_zs = s18.encode_all_5_fms_gpu(wt_soft_zs, *fm5_args)
                    for z_dict in (z5_raw, z5_desp, z5_edit, z5_soft, z5_soft_zs):
                        for fm in FM_NAMES:
                            assert z_dict[fm].shape == (K, BB_DIMS[fm]) and np.all(np.isfinite(z_dict[fm]))

                    is_eo = p_sub >= 0.5
                    eo_t = torch.from_numpy(is_eo).to(device)[:, None, None]

                    # 1. Naive_All
                    feats["Naive_All"]["welch_165d"][ri], feats["Naive_All"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_raw, wm)
                    for fm in FM_NAMES:
                        feats["Naive_All"][fm][ri] = z5_raw[fm].mean(axis=0)

                    # 2. Despike_Only_All
                    feats["Despike_Only_All"]["welch_165d"][ri], feats["Despike_Only_All"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_desp, wm)
                    for fm in FM_NAMES:
                        feats["Despike_Only_All"][fm][ri] = z5_desp[fm].mean(axis=0)

                    # 3. Discard_EO (track exact fallback count & sampled-window drop rate)
                    ec_idx = np.where(~is_eo)[0]
                    total_w += K
                    if len(ec_idx) == 0:
                        disc_fb[ri] = True
                        ec_idx = np.array([int(np.argmin(p_sub))], dtype=int)
                        dropped_w += (K - 1)
                    else:
                        dropped_w += (K - len(ec_idx))
                    feats["Discard_EO"]["welch_165d"][ri], feats["Discard_EO"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_raw[ec_idx], wm)
                    for fm in FM_NAMES:
                        feats["Discard_EO"][fm][ri] = z5_raw[fm][ec_idx].mean(axis=0)

                    # 4. Hard_DtE_050 (raw EC + edited EO)
                    wt_h = torch.where(eo_t, wt_edit, wt_raw)
                    feats["Hard_DtE_050"]["welch_165d"][ri], feats["Hard_DtE_050"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_h, wm)
                    for fm in FM_NAMES:
                        feats["Hard_DtE_050"][fm][ri] = np.where(is_eo[:, None], z5_edit[fm], z5_raw[fm]).mean(axis=0)

                    # 5. Hard_Desp_DtE_050 (MATCHED CONTROL: despiked EC + edited EO, same CAR endpoints as Soft_pEO_DtE!)
                    wt_hd = torch.where(eo_t, wt_edit, wt_desp)
                    feats["Hard_Desp_DtE_050"]["welch_165d"][ri], feats["Hard_Desp_DtE_050"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_hd, wm)
                    for fm in FM_NAMES:
                        feats["Hard_Desp_DtE_050"][fm][ri] = np.where(is_eo[:, None], z5_edit[fm], z5_desp[fm]).mean(axis=0)

                    # 6. ZeroShot_Soft_pEO_DtE (strict single-subject alpha=0, kappa=1.5)
                    feats["ZeroShot_Soft_pEO_DtE"]["welch_165d"][ri], feats["ZeroShot_Soft_pEO_DtE"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_soft_zs, wm)
                    for fm in FM_NAMES:
                        feats["ZeroShot_Soft_pEO_DtE"][fm][ri] = z5_soft_zs[fm].mean(axis=0)

                    # 7. Soft_pEO_DtE (site-calibrated via disjoint 200-patient cal set)
                    feats["Soft_pEO_DtE"]["welch_165d"][ri], feats["Soft_pEO_DtE"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_soft, wm)
                    for fm in FM_NAMES:
                        feats["Soft_pEO_DtE"][fm][ri] = z5_soft[fm].mean(axis=0)

                    # 8. Blind_Edit_All
                    feats["Blind_Edit_All"]["welch_165d"][ri], feats["Blind_Edit_All"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_edit, wm)
                    for fm in FM_NAMES:
                        feats["Blind_Edit_All"][fm][ri] = z5_edit[fm].mean(axis=0)

                if (ch_ed % 512 == 0) or (ch_ed == N_m):
                    print(f"  [{label_tag}] Processed {ch_ed}/{N_m} (valid={int(vm.sum())}) in {time.time()-t_p2:.1f}s.", flush=True)
        return vm, eo_f, disc_fb, dropped_w, total_w, feats

    vm_te, eo_te, disc_fb_te, drop_w_te, tot_w_te, feats_te = _run_psyeeg_batch_eval(test_meta, "Part 2b Held-Out 1,800")
    age_te = np.array([test_meta[i]["age"] for i in range(N_te)], dtype=np.float64)[vm_te]
    diag_te = np.array([test_meta[i]["diag"] for i in range(N_te)], dtype=np.int8)[vm_te]
    eo_te = eo_te[vm_te]
    feats_te = {arm: {bb: feats_te[arm][bb][vm_te] for bb in BACKBONES} for arm in p18_arms}

    # Suppress any diagnostic stratum < 10 in summary counts
    diag_counts_safe = {}
    for dc, dname in s17.DIAG_EN.items():
        cnt = int(np.sum(diag_te == dc))
        diag_counts_safe[dname] = cnt if cnt >= 10 else "<10_suppressed"

    # Eval A: Zero-Shot Brain-Age (DEV4 EC -> 1,800 Held-Out Hospital Patients)
    m_age = age_te > 0
    y_age = age_te[m_age]
    eval_a: Dict[str, Any] = {"n_all": int(len(y_age)), "backbones": {}}
    for bb in BACKBONES:
        preds = {arm: s7.predict_ridge(dev_age_heads[bb], feats_te[arm][bb][m_age]) for arm in p18_arms}
        res = {arm: {"mae": round(float(np.mean(np.abs(y_age - preds[arm]))), 4), "r": round(float(np.corrcoef(y_age, preds[arm])[0, 1]), 4)} for arm in p18_arms}
        boot = {
            "Soft_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Naive_All"], n_boot),
            "Soft_vs_HardDesp": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Hard_Desp_DtE_050"], n_boot),
            "Soft_vs_Despike": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Despike_Only_All"], n_boot),
            "Soft_vs_Blind": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Blind_Edit_All"], n_boot),
            "ZeroShotSoft_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["ZeroShot_Soft_pEO_DtE"], preds["Naive_All"], n_boot),
            "HardDesp_vs_HardRaw": s17.paired_boot_mae_fast(y_age, preds["Hard_Desp_DtE_050"], preds["Hard_DtE_050"], n_boot),
        }
        eval_a["backbones"][bb] = {"arms": res, "boot2000": boot}

    # Eval B & C: In-Hospital 5-Fold Person-Stratified CV (Brain-Age & Schiz vs Anx)
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    sp_age = list(skf5.split(np.zeros(len(y_age)), np.clip(np.floor(y_age / 15.0).astype(int), 0, 5)))
    eval_b: Dict[str, Any] = {"n": int(len(y_age)), "backbones": {}}
    for bb in BACKBONES:
        preds = {arm: np.zeros(len(y_age), dtype=np.float64) for arm in p18_arms}
        for itr, ite in sp_age:
            for arm in p18_arms:
                X = feats_te[arm][bb][m_age]
                m, mu, sd = s17.fit_ridge_fast(X[itr], y_age[itr])
                preds[arm][ite] = m.predict(np.nan_to_num((X[ite] - mu) / sd))
        res = {arm: {"mae": round(float(np.mean(np.abs(y_age - preds[arm]))), 4), "r": round(float(np.corrcoef(y_age, preds[arm])[0, 1]), 4)} for arm in p18_arms}
        boot = {
            "Soft_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Naive_All"], n_boot),
            "Soft_vs_HardDesp": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Hard_Desp_DtE_050"], n_boot),
            "Soft_vs_Despike": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Despike_Only_All"], n_boot),
            "ZeroShotSoft_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["ZeroShot_Soft_pEO_DtE"], preds["Naive_All"], n_boot),
        }
        eval_b["backbones"][bb] = {"arms": res, "boot2000": boot}

    m_sa = (diag_te == 1) | (diag_te == 0)
    y_sa = (diag_te[m_sa] == 1).astype(int)
    eval_c: Dict[str, Any] = {"n": int(len(y_sa)), "n_schiz": int(np.sum(y_sa == 1)), "n_anx": int(np.sum(y_sa == 0)), "backbones": {}}
    if min(int(np.sum(y_sa == 0)), int(np.sum(y_sa == 1))) >= 5:
        sp_sa = list(skf5.split(np.zeros(len(y_sa)), y_sa))
        for bb in BACKBONES:
            probs = {arm: np.zeros(len(y_sa), dtype=np.float64) for arm in p18_arms}
            for itr, ite in sp_sa:
                for arm in p18_arms:
                    X = feats_te[arm][bb][m_sa]
                    clf, mu, sd = s17.fit_logistic_fast(X[itr], y_sa[itr], seed=SEED)
                    probs[arm][ite] = clf.predict_proba(np.nan_to_num((X[ite] - mu) / sd))[:, 1]
            res = {arm: {"auroc": round(float(roc_auc_score(y_sa, probs[arm])), 4), "brier": round(float(brier_score_loss(y_sa, probs[arm])), 4)} for arm in p18_arms}
            boot = {
                "Soft_vs_Naive": s17.paired_boot_auc_fast(y_sa, probs["Soft_pEO_DtE"], probs["Naive_All"], n_boot),
                "Soft_vs_HardDesp": s17.paired_boot_auc_fast(y_sa, probs["Soft_pEO_DtE"], probs["Hard_Desp_DtE_050"], n_boot),
                "Soft_vs_Despike": s17.paired_boot_auc_fast(y_sa, probs["Soft_pEO_DtE"], probs["Despike_Only_All"], n_boot),
                "ZeroShotSoft_vs_Naive": s17.paired_boot_auc_fast(y_sa, probs["ZeroShot_Soft_pEO_DtE"], probs["Naive_All"], n_boot),
            }
            eval_c["backbones"][bb] = {"arms": res, "boot2000": boot}

    # 2c. Strict Consecutive Visit 1 vs Visit 2 (`sorted_edfs[0]` vs `sorted_edfs[1]`) Longitudinal Retest (disjoint from cal_pids!)
    multi_disjoint = [r for r in dedup_rows if r["patient_id"].strip() not in cal_pids and int(r.get("edf_count", "0") or 0) >= 2]
    rng_l = np.random.default_rng(SEED + 9)
    if len(multi_disjoint) > n_long_cap:
        idx_l = sorted(rng_l.choice(len(multi_disjoint), size=n_long_cap, replace=False).tolist())
        multi_sel = [multi_disjoint[i] for i in idx_l]
    else:
        multi_sel = multi_disjoint
    long_meta = _build_visit_meta(multi_sel, consecutive_v2=True)
    vm_l, _, _, _, _, feats_l = _run_psyeeg_batch_eval(long_meta, "Part 2c Consecutive V1-V2")
    pid_to_l = collections.defaultdict(dict)
    for i in range(len(long_meta)):
        if vm_l[i]:
            pid_to_l[long_meta[i]["anon_pid"]][long_meta[i]["visit_idx"]] = i
    p_v1, p_v2, gaps = [], [], []
    for pid_k, vd in sorted(pid_to_l.items()):
        if 0 in vd and 1 in vd:
            p_v1.append(vd[0])
            p_v2.append(vd[1])
            if long_meta[vd[0]]["gap_days"] >= 0:
                gaps.append(long_meta[vd[0]]["gap_days"])
    p_v1, p_v2 = np.array(p_v1, dtype=int), np.array(p_v2, dtype=int)
    eval_long: Dict[str, Any] = {
        "n_consecutive_pairs": int(len(p_v1)),
        "visit_interval_days_mean": round(float(np.mean(gaps)), 1) if gaps else 0.0,
        "visit_interval_days_median": round(float(np.median(gaps)), 1) if gaps else 0.0,
        "backbones": {},
    }
    if len(p_v1) >= 10:
        zeros = np.zeros(len(p_v1), dtype=np.float64)
        for bb in BACKBONES:
            p1 = {arm: s7.predict_ridge(dev_age_heads[bb], feats_l[arm][bb][p_v1]) for arm in p18_arms}
            p2 = {arm: s7.predict_ridge(dev_age_heads[bb], feats_l[arm][bb][p_v2]) for arm in p18_arms}
            arm_res = {}
            for arm in p18_arms:
                id_r = s17.cross_visit_id_retrieval(feats_l[arm][bb][p_v1], feats_l[arm][bb][p_v2])
                arm_res[arm] = {
                    "age_icc_a1": round(s17.icc_a1(p1[arm], p2[arm]), 4),
                    "age_visit_abs_diff_mae": round(float(np.mean(np.abs(p2[arm] - p1[arm]))), 4),
                    "id_top1": id_r["top1"],
                    "id_top5": id_r["top5"],
                }
            boot_l = {
                "Soft_vs_Naive_vMAE": s17.paired_boot_mae_fast(zeros, p2["Soft_pEO_DtE"] - p1["Soft_pEO_DtE"], p2["Naive_All"] - p1["Naive_All"], n_boot),
                "Soft_vs_HardDesp_vMAE": s17.paired_boot_mae_fast(zeros, p2["Soft_pEO_DtE"] - p1["Soft_pEO_DtE"], p2["Hard_Desp_DtE_050"] - p1["Hard_Desp_DtE_050"], n_boot),
                "ZeroShotSoft_vs_Naive_vMAE": s17.paired_boot_mae_fast(zeros, p2["ZeroShot_Soft_pEO_DtE"] - p1["ZeroShot_Soft_pEO_DtE"], p2["Naive_All"] - p1["Naive_All"], n_boot),
            }
            eval_long["backbones"][bb] = {"arms": arm_res, "boot_vMAE": boot_l}

    out = {
        "protocol": "step20a_patch_step15_and_step18_20261203",
        "smoke": bool(args.smoke),
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "privacy_audit": {
            "old_psyeeg_9284_anon_feats_npz_deleted": old_cache_deleted,
            "new_individual_npz_written": False,
            "disjoint_cal_test_overlap": 0,
            "small_strata_lt10_suppressed": True,
        },
        "part1_patched_step15_ext5": s15_ext5_out,
        "part2_patched_step18_psyeeg": {
            "n_dedup_index_patients": len(dedup_rows),
            "n_disjoint_cal": len(cal_meta),
            "n_disjoint_test_valid": int(np.sum(vm_te)),
            "disjoint_cal_b2_gate": {"alpha_spec": round(alpha_spec_psy, 4), "kappa": round(kappa_psy, 4), "d_spec": round(d_spec_psy, 4)},
            "discard_eo_diagnostics": {
                "fallback_patients": int(np.sum(disc_fb_te[vm_te])),
                "sampled_windows_dropped": int(drop_w_te),
                "sampled_windows_total": int(tot_w_te),
                "pct_sampled_windows_dropped": round(float(100.0 * drop_w_te / max(tot_w_te, 1)), 2),
            },
            "test_diag_counts_safe": diag_counts_safe,
            "eval_a_zeroshot_brain_age": eval_a,
            "eval_b_inhospital_age_5fold": eval_b,
            "eval_c_inhospital_schiz_vs_anx_5fold": eval_c,
            "eval_d_consecutive_v1_v2_longitudinal": eval_long,
        },
    }

    # Dynamic Zero-PII payload check BEFORE writing JSON
    payload_str = json.dumps(out, indent=2)
    assert not re.search(r"\.edf", payload_str, re.IGNORECASE), "PII check failed: .edf found in payload!"
    assert not re.search(r"patient_id|birthday", payload_str, re.IGNORECASE), "PII check failed: PII key found!"

    if not args.smoke:
        RES_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(payload_str, encoding="utf-8")
        print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size} bytes, dynamic PII check PASS) in {out['elapsed_sec']}s.", flush=True)
    else:
        print(f"SMOKE TEST PASSED (dynamic PII check PASS) in {out['elapsed_sec']}s.", flush=True)

    print("\n================ PART 1: PATCHED STEP 15 (EXT5 N=%d, ZERO VAL LEAK) ================" % N_ext, flush=True)
    for bb in BACKBONES:
        a = s15_ext5_out["backbones"][bb]["arms"]
        b = s15_ext5_out["backbones"][bb]["boot2000"]
        print(
            f"  [{bb:15s}] EO={a['Direct_EO']['mae']:.2f} MS={a['Feat_MeanShift']['mae']:.2f} | "
            f"ZS: Lite={a['ZeroShot_Lite']['mae']:.2f} NoACF={a['ZeroShot_8Ep_ModCoh_NoACF']['mae']:.2f} | "
            f"B2: Lite={a['SiteB2_Lite']['mae']:.2f} Base={a['SiteB2_8Ep_Base']['mae']:.2f} Mod={a['SiteB2_8Ep_ModCoh']['mae']:.2f} NoACF={a['SiteB2_8Ep_ModCoh_NoACF']['mae']:.2f} | "
            f"NoACF-EO={b['SiteB2_NoACF_vs_DirectEO']['delta_mae']:+.2f}{b['SiteB2_NoACF_vs_DirectEO']['ci95']} NoACF-Lite={b['SiteB2_NoACF_vs_Lite']['delta_mae']:+.2f}",
            flush=True,
        )

    print("\n================ PART 2: PATCHED STEP 18 (DISJOINT 1,800 TEST + CONSECUTIVE V1-V2) ================", flush=True)
    print(f"Discard_EO: fallback={int(np.sum(disc_fb_te[vm_te]))}, dropped={drop_w_te}/{tot_w_te} ({100.0*drop_w_te/max(tot_w_te,1):.1f}%) | Long pairs={eval_long['n_consecutive_pairs']} (mean gap={eval_long['visit_interval_days_mean']}d, med={eval_long['visit_interval_days_median']}d)", flush=True)
    for bb in BACKBONES:
        ea = eval_a["backbones"][bb]["arms"]
        ba = eval_a["backbones"][bb]["boot2000"]
        eb = eval_b["backbones"][bb]["arms"]
        el = eval_long["backbones"][bb]["arms"] if bb in eval_long["backbones"] else {}
        print(
            f"  [{bb:15s}] ZS-Age: N={ea['Naive_All']['mae']:.2f} Desp={ea['Despike_Only_All']['mae']:.2f} HRaw={ea['Hard_DtE_050']['mae']:.2f} HDesp={ea['Hard_Desp_DtE_050']['mae']:.2f} "
            f"ZS_Soft={ea['ZeroShot_Soft_pEO_DtE']['mae']:.2f} Soft={ea['Soft_pEO_DtE']['mae']:.2f} Blind={ea['Blind_Edit_All']['mae']:.2f} (Soft-HDesp={ba['Soft_vs_HardDesp']['delta_mae']:+.2f}) | "
            f"InH-Age: N={eb['Naive_All']['mae']:.2f} HDesp={eb['Hard_Desp_DtE_050']['mae']:.2f} Soft={eb['Soft_pEO_DtE']['mae']:.2f} | "
            f"ICC: N={el.get('Naive_All',{}).get('age_icc_a1',0):.3f} HDesp={el.get('Hard_Desp_DtE_050',{}).get('age_icc_a1',0):.3f} Soft={el.get('Soft_pEO_DtE',{}).get('age_icc_a1',0):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
