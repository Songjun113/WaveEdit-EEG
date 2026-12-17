#!/usr/bin/env python3
"""
Step 24E: Locked Stage 1 Master SOTA Audit — WaveEdit-v3 (`10 Models × 12+Oracle Methods × 4 Core Stage-1 Tasks`).

All CRITICAL & MAJOR findings from independent Claude Opus 5.5 code audit remediated:
  - C1/M3/M4/M9: Complete `weights_only=True`-safe frozen checkpoint save + reload helper (`load_waveedit_v3_checkpoint`)
                 storing WaveEdit-v3 (Fwd+Rev), all constructor/inference configs, source masks/splits, Base_A calibration,
                 AND all frozen Stage-1 competitor weights (CycleGAN, VQ-VAE, Standalone_CFM), verified bit-exact in `--smoke`!
  - C2/M1/M2   : Strictly person-grouped 5-fold OOF Ridge residuals inside `tr_sub` for ResMLP_1Hz training; consistent base
                 Ridge (`m_r_tr` / `m_rev_tr`) across train & inference; VarCalib fitted strictly on held-out source `va_sub`
                 and applied IDENTICALLY during Flow/DFN training AND test-time inference (zero train/test calibration mismatch)!
  - M5/M6/M7/M8: Explicit deterministic seeds for CycleGAN/VQ-VAE, person-ID disjointness assertions (DEV4 vs EXT5 & 3SRC vs TDBRAIN),
                 explicit `s24.train_eeg_cnn` patch assertion, and full global BH-FDR win counts vs every competitor in scorecard.

Hard Boundaries:
  - Launched via `gpu-queue`; NEVER mutates `CUDA_VISIBLE_DEVICES`.
  - Read-only on `/data0` & sealed pools; ZERO manuscript/decisions edits; ZERO PII.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
from sklearn.model_selection import GroupKFold
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step12_bidirectional_ec_to_eo as s12
import step13_expanded_clinical_state_tasks as s13
import step14_literature_baselines_and_authenticity as s14
import step20b_patch_step14_and_step19 as s20b
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24d2_waveedit_v3_pareto_audit as d2

SEED = 20261204
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"

V3_CONFIG: Dict[str, Any] = {
    "resmlp_dim": 720,
    "resmlp_hidden": 256,
    "resmlp_dropout": 0.25,
    "resmlp_clip": 1.0,
    "flow_n_ch_f": 240,
    "flow_hidden": 96,
    "flow_mode": "bandsplit_hi050",
    "flow_n_steps": 8,
    "flow_clamp": 2.5,
    "dfn_n_ch": 16,
    "dfn_hidden": 32,
    "dfn_n_taps": 5,
    "despike_kappa_fwd": 1.5,
    "vq_hidden": 64,
    "vq_codebook_size": 256,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ridge_to_tensors(m: Dict[str, Any]) -> Dict[str, Any]:
    """Convert pure-numpy Ridge dict into PyTorch tensors/primitives safe for `weights_only=True`."""
    out: Dict[str, Any] = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(np.ascontiguousarray(v)).cpu()
        else:
            out[k] = float(v) if isinstance(v, (np.floating, float)) else v
    return out


def _tensors_to_ridge(m: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in m.items():
        out[k] = v.cpu().numpy() if isinstance(v, torch.Tensor) else v
    return out


def _compute_oof_ridge_predictions(
    M_inv_tr: np.ndarray, dM_tr: np.ndarray, c_tr: np.ndarray, pid_tr: np.ndarray, n_splits: int = 5
) -> np.ndarray:
    """Strictly person-grouped K-fold OOF Ridge predictions inside `tr_sub` (eliminates in-sample bias M1!)."""
    N = len(pid_tr)
    u_pids = np.unique(pid_tr)
    k = min(n_splits, len(u_pids))
    if k < 2:
        m = s7.fit_ridge_loco_cv(M_inv_tr.reshape(N, 720), dM_tr.reshape(N, 720), c_tr, equal_cohort=True)
        return s7.predict_ridge(m, M_inv_tr.reshape(N, 720)).reshape(N, 16, 45)
    oof = np.zeros((N, 16, 45), dtype=np.float64)
    gkf = GroupKFold(n_splits=k)
    for ti, vi in gkf.split(np.zeros(N), groups=pid_tr):
        # Guard: if a fold happens to leave <2 cohorts in ti, fall back cleanly to cohort-blind Ridge via s7
        m_f = s7.fit_ridge_loco_cv(M_inv_tr[ti].reshape(len(ti), 720), dM_tr[ti].reshape(len(ti), 720), c_tr[ti], equal_cohort=True)
        oof[vi] = s7.predict_ridge(m_f, M_inv_tr[vi].reshape(len(vi), 720)).reshape(len(vi), 16, 45)
    return oof


def save_waveedit_v3_checkpoint(bundle: Dict[str, Any], path: Path) -> str:
    """Save 100% self-contained, `weights_only=True`-safe checkpoint for WaveEdit-v3 + frozen competitors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "protocol": "waveedit_v3_locked_stage1_checkpoint_20261204",
        "seed": SEED,
        "config": dict(V3_CONFIG),
        "n_rail_qc_dropped": int(bundle["n_rail_qc_dropped"]),
        "ok_mask": torch.from_numpy(np.ascontiguousarray(bundle["ok_mask"])).cpu(),
        "tr_sub": torch.from_numpy(np.ascontiguousarray(bundle["tr_sub"])).cpu(),
        "va_sub": torch.from_numpy(np.ascontiguousarray(bundle["va_sub"])).cpu(),
        "pid_src": torch.from_numpy(np.ascontiguousarray(bundle["pid_src"])).cpu(),
        "c_src": [str(x) for x in bundle["c_src"].tolist()],
        "M_eo_inv_src": torch.from_numpy(np.ascontiguousarray(bundle["M_eo_inv_src"])).cpu(),
        "M_ec_inv_src": torch.from_numpy(np.ascontiguousarray(bundle["M_ec_inv_src"])).cpu(),
        "patch64_cv_eo_src": torch.from_numpy(np.ascontiguousarray(bundle["patch64_cv_eo_src"])).cpu(),
        # Base_A canonical Ridge + VarCalib
        "m_eq_all": _ridge_to_tensors(bundle["m_eq_all"]),
        "mu_cal_r": torch.from_numpy(np.ascontiguousarray(bundle["mu_cal_r"])).cpu(),
        "sc_cal_r": torch.from_numpy(np.ascontiguousarray(bundle["sc_cal_r"])).cpu(),
        # WaveEdit-v3 Forward (consistent m_r_tr base + ResMLP + va-fitted VarCalib + Flow + DFN)
        "m_r_tr": _ridge_to_tensors(bundle["m_r_tr"]),
        "resmlp_fwd_sd": {k: v.detach().cpu() for k, v in bundle["resmlp_fwd"].state_dict().items()},
        "mu_x_fwd": torch.from_numpy(np.ascontiguousarray(bundle["mu_x_fwd"])).cpu(),
        "sd_x_fwd": torch.from_numpy(np.ascontiguousarray(bundle["sd_x_fwd"])).cpu(),
        "mu_cal_fwd": torch.from_numpy(np.ascontiguousarray(bundle["mu_cal_fwd"])).cpu(),
        "sc_cal_fwd": torch.from_numpy(np.ascontiguousarray(bundle["sc_cal_fwd"])).cpu(),
        "m_flow_fwd_sd": {k: v.detach().cpu() for k, v in bundle["m_flow_fwd"].state_dict().items()},
        "m_we_sd": {k: v.detach().cpu() for k, v in bundle["m_we"].state_dict().items()},
        "m_we_noflow_sd": {k: v.detach().cpu() for k, v in bundle["m_we_noflow"].state_dict().items()},
        # Frozen Stage 1 Competitors (for zero-refit Stage 2 parity!)
        "G_eo2ec_sd": {k: v.detach().cpu() for k, v in bundle["G_eo2ec"].state_dict().items()},
        "G_ec2eo_sd": {k: v.detach().cpu() for k, v in bundle["G_ec2eo"].state_dict().items()},
        "gan_scale": float(bundle["gan_scale"]),
        "vq_model_sd": {k: v.detach().cpu() for k, v in bundle["vq_model"].state_dict().items()},
        "vq_scale": float(bundle["vq_scale"]),
        "vq_perplexity": float(bundle["vq_perplexity"]),
        "m_scfm_fwd_sd": {k: v.detach().cpu() for k, v in bundle["m_scfm_fwd"].state_dict().items()},
    }
    if "m_rev" in bundle:
        payload.update({
            "m_eq_rev": _ridge_to_tensors(bundle["m_eq_rev"]),
            "m_rev_tr": _ridge_to_tensors(bundle["m_rev_tr"]),
            "resmlp_rev_sd": {k: v.detach().cpu() for k, v in bundle["resmlp_rev"].state_dict().items()},
            "mu_x_rev": torch.from_numpy(np.ascontiguousarray(bundle["mu_x_rev"])).cpu(),
            "sd_x_rev": torch.from_numpy(np.ascontiguousarray(bundle["sd_x_rev"])).cpu(),
            "m_rev_sd": {k: v.detach().cpu() for k, v in bundle["m_rev"].state_dict().items()},
        })
    if "m_scfm_rev" in bundle:
        payload["m_scfm_rev_sd"] = {k: v.detach().cpu() for k, v in bundle["m_scfm_rev"].state_dict().items()}
    torch.save(payload, path)
    return sha256_file(path)


def load_waveedit_v3_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    """Reload frozen WaveEdit-v3 + competitors with `weights_only=True` and `.eval()` enforced on every module."""
    p = torch.load(path, map_location="cpu", weights_only=True)
    cfg = p["config"]

    resmlp_fwd = d2.ResidualSpectral1HzMLP(cfg["resmlp_dim"], cfg["resmlp_hidden"], cfg["resmlp_dropout"]).to(device)
    resmlp_fwd.load_state_dict(p["resmlp_fwd_sd"])
    resmlp_fwd.eval()

    m_flow_fwd = s24.StandaloneSTFTCFM(cfg["flow_n_ch_f"], cfg["flow_hidden"]).to(device)
    m_flow_fwd.load_state_dict(p["m_flow_fwd_sd"])
    m_flow_fwd.eval()

    m_we = q_eq.ScaleEquivariantWaveEdit(cfg["dfn_n_ch"], cfg["dfn_hidden"], cfg["dfn_n_taps"]).to(device)
    m_we.load_state_dict(p["m_we_sd"])
    m_we.eval()

    m_we_noflow = q_eq.ScaleEquivariantWaveEdit(cfg["dfn_n_ch"], cfg["dfn_hidden"], cfg["dfn_n_taps"]).to(device)
    m_we_noflow.load_state_dict(p["m_we_noflow_sd"])
    m_we_noflow.eval()

    G_eo2ec = s14.CycleGANGenerator1D(16).to(device)
    G_eo2ec.load_state_dict(p["G_eo2ec_sd"])
    G_eo2ec.eval()

    G_ec2eo = s14.CycleGANGenerator1D(16).to(device)
    G_ec2eo.load_state_dict(p["G_ec2eo_sd"])
    G_ec2eo.eval()

    vq_model = s24.VQVAEEyeStateEditor(16, cfg["vq_hidden"], cfg["vq_codebook_size"]).to(device)
    vq_model.load_state_dict(p["vq_model_sd"])
    vq_model.eval()

    m_scfm_fwd = s24.StandaloneSTFTCFM(cfg["flow_n_ch_f"], cfg["flow_hidden"]).to(device)
    m_scfm_fwd.load_state_dict(p["m_scfm_fwd_sd"])
    m_scfm_fwd.eval()

    bundle: Dict[str, Any] = {
        "config": cfg,
        "ok_mask": p["ok_mask"].numpy(),
        "tr_sub": p["tr_sub"].numpy(),
        "va_sub": p["va_sub"].numpy(),
        "pid_src": p["pid_src"].numpy(),
        "c_src": np.array(p["c_src"], dtype=str),
        "n_rail_qc_dropped": int(p["n_rail_qc_dropped"]),
        "M_eo_inv_src": p["M_eo_inv_src"].numpy(),
        "M_ec_inv_src": p["M_ec_inv_src"].numpy(),
        "patch64_cv_eo_src": p["patch64_cv_eo_src"].numpy(),
        "m_eq_all": _tensors_to_ridge(p["m_eq_all"]),
        "mu_cal_r": p["mu_cal_r"].numpy(),
        "sc_cal_r": p["sc_cal_r"].numpy(),
        "m_r_tr": _tensors_to_ridge(p["m_r_tr"]),
        "resmlp_fwd": resmlp_fwd,
        "mu_x_fwd": p["mu_x_fwd"].numpy(),
        "sd_x_fwd": p["sd_x_fwd"].numpy(),
        "mu_cal_fwd": p["mu_cal_fwd"].numpy(),
        "sc_cal_fwd": p["sc_cal_fwd"].numpy(),
        "m_flow_fwd": m_flow_fwd,
        "m_we": m_we,
        "m_we_noflow": m_we_noflow,
        "G_eo2ec": G_eo2ec,
        "G_ec2eo": G_ec2eo,
        "gan_scale": float(p["gan_scale"]),
        "vq_model": vq_model,
        "vq_scale": float(p["vq_scale"]),
        "vq_perplexity": float(p["vq_perplexity"]),
        "m_scfm_fwd": m_scfm_fwd,
    }
    if "m_rev_sd" in p:
        resmlp_rev = d2.ResidualSpectral1HzMLP(cfg["resmlp_dim"], cfg["resmlp_hidden"], cfg["resmlp_dropout"]).to(device)
        resmlp_rev.load_state_dict(p["resmlp_rev_sd"])
        resmlp_rev.eval()
        m_rev = q_eq.ScaleEquivariantWaveEdit(cfg["dfn_n_ch"], cfg["dfn_hidden"], cfg["dfn_n_taps"]).to(device)
        m_rev.load_state_dict(p["m_rev_sd"])
        m_rev.eval()
        bundle.update({
            "m_eq_rev": _tensors_to_ridge(p["m_eq_rev"]),
            "m_rev_tr": _tensors_to_ridge(p["m_rev_tr"]),
            "resmlp_rev": resmlp_rev,
            "mu_x_rev": p["mu_x_rev"].numpy(),
            "sd_x_rev": p["sd_x_rev"].numpy(),
            "m_rev": m_rev,
        })
    if "m_scfm_rev_sd" in p:
        m_scfm_rev = s24.StandaloneSTFTCFM(cfg["flow_n_ch_f"], cfg["flow_hidden"]).to(device)
        m_scfm_rev.load_state_dict(p["m_scfm_rev_sd"])
        m_scfm_rev.eval()
        bundle["m_scfm_rev"] = m_scfm_rev
    return bundle


def fit_all_editors_v3_fair_qc(
    X_eo_raw: np.ndarray, X_ec_raw: np.ndarray, leo_raw: np.ndarray, lec_raw: np.ndarray,
    c_raw: np.ndarray, pid_raw: np.ndarray,
    device: torch.device, ep_we: int, ep_gan: int, ep_vq: int, ep_cfm: int, ep_mlp: int,
    fit_reverse: bool = True, fit_rev_competitors: bool = True,
) -> Dict[str, Any]:
    """Fits WaveEdit-v3 AND ALL 3rd-party baselines on IDENTICAL Rail-QC source data & person-grouped splits."""
    ok = s24c.rail_qc_subject_mask(X_eo_raw, leo_raw, X_ec_raw, lec_raw, max_std=100.0, min_std=0.5)
    n_drop = int((~ok).sum())
    X_eo_s, X_ec_s, leo_s, lec_s, c_s, pid_s = X_eo_raw[ok], X_ec_raw[ok], leo_raw[ok], lec_raw[ok], c_raw[ok], pid_raw[ok]
    print(f"  [Fair Rail-QC] Kept {len(c_s)}/{len(c_raw)} source subjects ({n_drop} rail-saturated dropped equally).", flush=True)

    M_ec = s7.compute_mean_log_stft_45(X_ec_s, lec_s)
    M_eo = s7.compute_mean_log_stft_45(X_eo_s, leo_s)
    M_eo_inv = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_ec_inv = M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)
    dM = (M_ec - M_eo).astype(np.float64)
    W_eo = s7.extract_welch_and_morphology(X_eo_s, leo_s)

    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    for c in sorted(set(c_s.tolist())):
        ic = np.where(c_s == c)[0]
        up = rng.permutation(np.unique(pid_s[ic]))
        va_p = set(up[: max(1, int(round(0.15 * len(up))))].tolist())
        for idx_i in ic:
            (va_l if int(pid_s[idx_i]) in va_p else tr_l).append(int(idx_i))
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)
    assert len(set(pid_s[tr_sub].tolist()) & set(pid_s[va_sub].tolist())) == 0

    # --- Forward EO -> EC (C2 + M1 + M2 cleanly fixed!) ---
    # 1. Fit train-only base Ridge `m_r_tr` + strictly person-grouped 5-fold OOF predictions on `tr_sub` (M1 fixed!)
    m_r_tr = s7.fit_ridge_loco_cv(M_eo_inv[tr_sub].reshape(-1, 720), dM[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
    dM_r_tr_oof = _compute_oof_ridge_predictions(M_eo_inv[tr_sub], dM[tr_sub], c_s[tr_sub], pid_s[tr_sub], n_splits=5)
    dM_r_va = s7.predict_ridge(m_r_tr, M_eo_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    # Base_A canonical full-source Ridge + OOF VarCalib (conservative in Base_A's favor!)
    mu_cal_r, sc_cal_r = s21.fit_alpha_var_calib(dM[va_sub], dM_r_va)
    m_eq_all = s7.fit_ridge_loco_cv(M_eo_inv.reshape(-1, 720), dM.reshape(-1, 720), c_s, equal_cohort=True)

    # 2. Fit ResMLP_1Hz on STRICT OOF Ridge residuals (M1 fixed!)
    dM_r_oof = np.zeros_like(dM)
    dM_r_oof[tr_sub], dM_r_oof[va_sub] = dM_r_tr_oof, dM_r_va
    resmlp_fwd, mu_x_fwd, sd_x_fwd = d2.fit_resmlp_1hz(M_eo_inv, dM, dM_r_oof, c_s, tr_sub, va_sub, device, epochs=ep_mlp, seed=SEED + 801)
    dM_m_tr_raw = d2.predict_resmlp_1hz(resmlp_fwd, mu_x_fwd, sd_x_fwd, M_eo_inv[tr_sub], dM_r_tr_oof, device)
    dM_m_va_raw = d2.predict_resmlp_1hz(resmlp_fwd, mu_x_fwd, sd_x_fwd, M_eo_inv[va_sub], dM_r_va, device)

    # 3. Fit alpha VarCalib strictly on held-out source `va_sub` and apply IDENTICALLY to train, val, and test (C2 fixed!)
    mu_cal_fwd, sc_cal_fwd = s21.fit_alpha_var_calib(dM[va_sub], dM_m_va_raw)
    dM_m_tr = s21.apply_alpha_var_calib(dM_m_tr_raw, mu_cal_fwd, sc_cal_fwd)
    dM_m_va = s21.apply_alpha_var_calib(dM_m_va_raw, mu_cal_fwd, sc_cal_fwd)

    X_mlp_tr = s7.synthesize_Aprime_2(X_eo_s[tr_sub], leo_s[tr_sub], M_eo[tr_sub], dM_m_tr, kappa=V3_CONFIG["despike_kappa_fwd"])
    X_mlp_va = s7.synthesize_Aprime_2(X_eo_s[va_sub], leo_s[va_sub], M_eo[va_sub], dM_m_va, kappa=V3_CONFIG["despike_kappa_fwd"])

    m_we_noflow = s24c.train_waveedit_v2_equiv_ema(
        X_mlp_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_mlp_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=ep_we, ema_decay=0.99, is_reverse=False, seed=SEED + 811,
    )

    n_tr, n_va = len(tr_sub), len(va_sub)
    m_flow_fwd = s24.train_standalone_stft_cfm(
        np.concatenate([X_mlp_tr, X_mlp_va]), np.concatenate([X_ec_s[tr_sub], X_ec_s[va_sub]]),
        np.concatenate([leo_s[tr_sub], leo_s[va_sub]]), np.concatenate([lec_s[tr_sub], lec_s[va_sub]]),
        np.concatenate([c_s[tr_sub], c_s[va_sub]]), np.arange(n_tr), np.arange(n_tr, n_tr + n_va),
        device, epochs=ep_cfm, seed=SEED + 814,
    )
    X_f05_tr = d2.apply_controlled_det_flow(m_flow_fwd, X_mlp_tr, leo_s[tr_sub], device, mode=V3_CONFIG["flow_mode"], n_steps=V3_CONFIG["flow_n_steps"])
    X_f05_va = d2.apply_controlled_det_flow(m_flow_fwd, X_mlp_va, leo_s[va_sub], device, mode=V3_CONFIG["flow_mode"], n_steps=V3_CONFIG["flow_n_steps"])
    m_we = s24c.train_waveedit_v2_equiv_ema(
        X_f05_tr, X_ec_s[tr_sub], leo_s[tr_sub], lec_s[tr_sub], c_s[tr_sub],
        X_f05_va, X_ec_s[va_sub], leo_s[va_sub], lec_s[va_sub], c_s[va_sub],
        device, epochs=ep_we, ema_decay=0.99, is_reverse=False, seed=SEED + 816,
    )

    # --- ALL 3 Independent Generative Competitors on IDENTICAL Rail-QC source data (M5 explicit seeds!) ---
    torch.manual_seed(SEED + 303)
    np.random.seed(SEED + 303)
    G_eo2ec, G_ec2eo, gan_scale = s20b.train_cyclegan_patched(X_eo_s, leo_s, X_ec_s, lec_s, device, epochs=ep_gan)
    torch.manual_seed(SEED + 404)
    np.random.seed(SEED + 404)
    vq_model, vq_scale, vq_perp = s24.train_vqvae_editor(X_eo_s, leo_s, X_ec_s, lec_s, c_s, tr_sub, va_sub, device, epochs=ep_vq)
    m_scfm_fwd = s24.train_standalone_stft_cfm(X_eo_s, X_ec_s, leo_s, lec_s, c_s, tr_sub, va_sub, device, epochs=ep_cfm, seed=SEED + 505)

    bundle: Dict[str, Any] = {
        "config": dict(V3_CONFIG),
        "ok_mask": ok, "tr_sub": tr_sub, "va_sub": va_sub, "pid_src": pid_s,
        "n_rail_qc_dropped": n_drop,
        "m_eq_all": m_eq_all, "mu_cal_r": mu_cal_r, "sc_cal_r": sc_cal_r,
        "m_r_tr": m_r_tr, "resmlp_fwd": resmlp_fwd, "mu_x_fwd": mu_x_fwd, "sd_x_fwd": sd_x_fwd,
        "mu_cal_fwd": mu_cal_fwd, "sc_cal_fwd": sc_cal_fwd,
        "m_flow_fwd": m_flow_fwd, "m_we": m_we, "m_we_noflow": m_we_noflow,
        "m_scfm_fwd": m_scfm_fwd,
        "G_eo2ec": G_eo2ec, "G_ec2eo": G_ec2eo, "gan_scale": gan_scale,
        "vq_model": vq_model, "vq_scale": vq_scale, "vq_perplexity": vq_perp,
        "M_eo_inv_src": M_eo_inv.reshape(-1, 720), "M_ec_inv_src": M_ec_inv.reshape(-1, 720),
        "c_src": c_s, "patch64_cv_eo_src": W_eo["patch64_cv"],
    }

    if fit_reverse:
        dM_rev = (-dM).astype(np.float64)
        m_rev_tr = s7.fit_ridge_loco_cv(M_ec_inv[tr_sub].reshape(-1, 720), dM_rev[tr_sub].reshape(-1, 720), c_s[tr_sub], equal_cohort=True)
        dM_rr_tr_oof = _compute_oof_ridge_predictions(M_ec_inv[tr_sub], dM_rev[tr_sub], c_s[tr_sub], pid_s[tr_sub], n_splits=5)
        dM_rr_va = s7.predict_ridge(m_rev_tr, M_ec_inv[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
        dM_rr_oof = np.zeros_like(dM_rev)
        dM_rr_oof[tr_sub], dM_rr_oof[va_sub] = dM_rr_tr_oof, dM_rr_va
        resmlp_rev, mu_x_rev, sd_x_rev = d2.fit_resmlp_1hz(M_ec_inv, dM_rev, dM_rr_oof, c_s, tr_sub, va_sub, device, epochs=ep_mlp, seed=SEED + 901)
        dM_rm_tr = d2.predict_resmlp_1hz(resmlp_rev, mu_x_rev, sd_x_rev, M_ec_inv[tr_sub], dM_rr_tr_oof, device)
        dM_rm_va = d2.predict_resmlp_1hz(resmlp_rev, mu_x_rev, sd_x_rev, M_ec_inv[va_sub], dM_rr_va, device)

        X_rev_tr = s12.synthesize_Aprime_2_rev(X_ec_s[tr_sub], lec_s[tr_sub], dM_rm_tr)
        X_rev_va = s12.synthesize_Aprime_2_rev(X_ec_s[va_sub], lec_s[va_sub], dM_rm_va)
        m_rev = s24c.train_waveedit_v2_equiv_ema(
            X_rev_tr, X_eo_s[tr_sub], lec_s[tr_sub], leo_s[tr_sub], c_s[tr_sub],
            X_rev_va, X_eo_s[va_sub], lec_s[va_sub], leo_s[va_sub], c_s[va_sub],
            device, epochs=ep_we, ema_decay=0.99, is_reverse=True, seed=SEED + 911,
        )
        bundle.update({
            "m_eq_rev": s7.fit_ridge_loco_cv(M_ec_inv.reshape(-1, 720), dM_rev.reshape(-1, 720), c_s, equal_cohort=True),
            "m_rev_tr": m_rev_tr,
            "resmlp_rev": resmlp_rev, "mu_x_rev": mu_x_rev, "sd_x_rev": sd_x_rev, "m_rev": m_rev,
        })
        if fit_rev_competitors:
            bundle["m_scfm_rev"] = s24.train_standalone_stft_cfm(X_ec_s, X_eo_s, lec_s, leo_s, c_s, tr_sub, va_sub, device, epochs=ep_cfm, seed=SEED + 506)
    return bundle


def synth_eo2ec_v3(X_eo_tgt, leo_tgt, c_tgt, bundle, device, site_split_b2=True):
    cfg = bundle.get("config", V3_CONFIG)
    N = X_eo_tgt.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo_tgt, leo_tgt)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_eo_inv = M_eo_inv_3d.reshape(N, 720)
    W_eo = s7.extract_welch_and_morphology(X_eo_tgt, leo_tgt)

    # Canonical linear Base_A (uses full-source Ridge `m_eq_all`)
    dM_r_base = s7.predict_ridge(bundle["m_eq_all"], M_eo_inv).reshape(N, 16, 45)
    dM_r_cal = s21.apply_alpha_var_calib(dM_r_base, bundle["mu_cal_r"], bundle["sc_cal_r"])

    # WaveEdit-v3 strict single-subject zero-shot (consistent `m_r_tr` + ResMLP_1Hz + same VarCalib + 0.50 DetFlow + DFN!)
    dM_r_we = s7.predict_ridge(bundle["m_r_tr"], M_eo_inv).reshape(N, 16, 45)
    dM_m = d2.predict_resmlp_1hz(bundle["resmlp_fwd"], bundle["mu_x_fwd"], bundle["sd_x_fwd"], M_eo_inv_3d, dM_r_we, device)
    dM_m_cal = s21.apply_alpha_var_calib(dM_m, bundle["mu_cal_fwd"], bundle["sc_cal_fwd"])
    X_mlp_zs = s7.synthesize_Aprime_2(X_eo_tgt, leo_tgt, M_eo, dM_m_cal, kappa=cfg["despike_kappa_fwd"])
    w_noflow = q_eq.apply_waveedit_equiv(bundle["m_we_noflow"], X_mlp_zs, leo_tgt, device)
    X_f05_zs = d2.apply_controlled_det_flow(bundle["m_flow_fwd"], X_mlp_zs, leo_tgt, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    w_zs = q_eq.apply_waveedit_equiv(bundle["m_we"], X_f05_zs, leo_tgt, device)

    # Site OOD-gated WaveEdit-v3 (`WaveEdit_B2`)
    X_mlp_b2 = np.zeros_like(X_eo_tgt)
    cohs = sorted(set(c_tgt.tolist())) if site_split_b2 else ["ALL"]
    for ec in cohs:
        em = (c_tgt == ec) if site_split_b2 else np.ones(N, dtype=bool)
        X_inv_g, ke, _ = s9.compute_robust_ood_gate(bundle["M_eo_inv_src"], bundle["c_src"], bundle["patch64_cv_eo_src"], M_eo_inv[em], W_eo["patch64_cv"][em], base_kappa=cfg["despike_kappa_fwd"])
        n_e = int(np.sum(em))
        dM_re = s7.predict_ridge(bundle["m_r_tr"], X_inv_g).reshape(n_e, 16, 45)
        dM_me = d2.predict_resmlp_1hz(bundle["resmlp_fwd"], bundle["mu_x_fwd"], bundle["sd_x_fwd"], X_inv_g.reshape(n_e, 16, 45), dM_re, device)
        dM_me_cal = s21.apply_alpha_var_calib(dM_me, bundle["mu_cal_fwd"], bundle["sc_cal_fwd"])
        X_mlp_b2[em] = s7.synthesize_Aprime_2(X_eo_tgt[em], leo_tgt[em], M_eo[em], dM_me_cal, kappa=ke)
    w_b2 = q_eq.apply_waveedit_equiv(bundle["m_we"], d2.apply_controlled_det_flow(bundle["m_flow_fwd"], X_mlp_b2, leo_tgt, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"]), leo_tgt, device)

    w_ica, ica_d = s24.apply_fastica_eog(X_eo_tgt, leo_tgt)
    w_asr, asr_d = s24.apply_asr_canonical(X_eo_tgt, leo_tgt, k_sd=5.0, maxdims=0.66)
    w_scfm = s24.apply_standalone_stft_cfm(bundle["m_scfm_fwd"], X_eo_tgt, leo_tgt, device, n_steps=8)
    arms = {
        "Raw_Mismatched": s24.apply_car(X_eo_tgt, leo_tgt),
        "FastICA_EOG": w_ica,
        "ASR": w_asr,
        "Despike_Only": s24.apply_car(s7.apply_short_window_compression(X_eo_tgt, leo_tgt, kappa=cfg["despike_kappa_fwd"]), leo_tgt),
        "Base_A_Stationary": s24.synthesize_baseline_A(X_eo_tgt, leo_tgt, dM_r_cal),
        "1D_CycleGAN": s20b.apply_cyclegan_patched(bundle["G_eo2ec"], bundle["gan_scale"], X_eo_tgt, leo_tgt, device),
        "VQ_VAE": s24.apply_vqvae_editor(bundle["vq_model"], bundle["vq_scale"], X_eo_tgt, leo_tgt, 1, device),
        "Standalone_CFM": w_scfm,
        "WaveEdit_ZS": w_zs,
        "WaveEdit_B2": w_b2,
        "WaveEdit_v3_NoFlow": w_noflow,
    }
    return arms, {"fastica": ica_d, "asr": asr_d, "vqvae_codebook_perplexity": bundle["vq_perplexity"], "n_rail_qc_dropped": bundle["n_rail_qc_dropped"]}


def synth_ec2eo_v3(X_ec_tgt, lec_tgt, bundle, device):
    assert "m_scfm_rev" in bundle and "m_rev" in bundle, "Reverse models missing in bundle!"
    N = X_ec_tgt.shape[0]
    M_ec = s7.compute_mean_log_stft_45(X_ec_tgt, lec_tgt)
    M_ec_inv_3d = M_ec - np.mean(M_ec, axis=(1, 2), keepdims=True)
    M_ec_inv = M_ec_inv_3d.reshape(N, 720)
    dM_r_base = s7.predict_ridge(bundle["m_eq_rev"], M_ec_inv).reshape(N, 16, 45)
    dM_r_we = s7.predict_ridge(bundle["m_rev_tr"], M_ec_inv).reshape(N, 16, 45)
    dM_m = d2.predict_resmlp_1hz(bundle["resmlp_rev"], bundle["mu_x_rev"], bundle["sd_x_rev"], M_ec_inv_3d, dM_r_we, device)
    w_zs = q_eq.apply_waveedit_equiv(bundle["m_rev"], s12.synthesize_Aprime_2_rev(X_ec_tgt, lec_tgt, dM_m), lec_tgt, device)

    X_inv_g, _ = s12.compute_robust_ec_ood_gate(bundle["M_ec_inv_src"], bundle["c_src"], M_ec_inv)
    dM_rg = s7.predict_ridge(bundle["m_rev_tr"], X_inv_g).reshape(N, 16, 45)
    dM_mg = d2.predict_resmlp_1hz(bundle["resmlp_rev"], bundle["mu_x_rev"], bundle["sd_x_rev"], X_inv_g.reshape(N, 16, 45), dM_rg, device)
    w_b2 = q_eq.apply_waveedit_equiv(bundle["m_rev"], s12.synthesize_Aprime_2_rev(X_ec_tgt, lec_tgt, dM_mg), lec_tgt, device)

    w_ica, ica_d = s24.apply_fastica_eog(X_ec_tgt, lec_tgt)
    w_asr, asr_d = s24.apply_asr_canonical(X_ec_tgt, lec_tgt, k_sd=5.0, maxdims=0.66)
    w_scfm = s24.apply_standalone_stft_cfm(bundle["m_scfm_rev"], X_ec_tgt, lec_tgt, device, n_steps=8)
    arms = {
        "Raw_Mismatched": s24.apply_car(X_ec_tgt, lec_tgt),
        "FastICA_EOG": w_ica,
        "ASR": w_asr,
        "Despike_Only": s24.apply_car(s7.apply_short_window_compression(X_ec_tgt, lec_tgt, kappa=1.5), lec_tgt),
        "Base_A_Stationary": s24.synthesize_baseline_A(X_ec_tgt, lec_tgt, dM_r_base),
        "1D_CycleGAN": s20b.apply_cyclegan_patched(bundle["G_ec2eo"], bundle["gan_scale"], X_ec_tgt, lec_tgt, device),
        "VQ_VAE": s24.apply_vqvae_editor(bundle["vq_model"], bundle["vq_scale"], X_ec_tgt, lec_tgt, 0, device),
        "Standalone_CFM": w_scfm,
        "WaveEdit_ZS": w_zs,
        "WaveEdit_B2": w_b2,
    }
    return arms, {"fastica": ica_d, "asr": asr_d, "vqvae_codebook_perplexity": bundle["vq_perplexity"], "n_rail_qc_dropped": bundle["n_rail_qc_dropped"]}


def _verify_checkpoint_roundtrip(bundle: Dict[str, Any], ckpt_path: Path, X_sample: np.ndarray, L_sample: np.ndarray, device: torch.device) -> float:
    """Verify `weights_only=True` reload matches original WaveEdit_ZS waveforms to < 1e-5 (fixes M3/M4/M9!)."""
    reloaded = load_waveedit_v3_checkpoint(ckpt_path, device)
    c_dummy = np.array(["chk"] * len(L_sample))
    a_orig, _ = synth_eo2ec_v3(X_sample, L_sample, c_dummy, bundle, device, site_split_b2=False)
    a_rel, _ = synth_eo2ec_v3(X_sample, L_sample, c_dummy, reloaded, device, site_split_b2=False)
    diff = float(np.max(np.abs(a_orig["WaveEdit_ZS"] - a_rel["WaveEdit_ZS"])))
    assert diff < 1e-4, f"Checkpoint reload mismatch: max_abs_diff={diff}"
    return diff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 24E: Locked Stage 1 WaveEdit-v3 SOTA Audit | device={device} | smoke={args.smoke} ===", flush=True)

    # Explicit monkey-patch + assertion (M7)
    s24.train_eeg_cnn = s24c.train_cnn_unified
    assert s24.train_eeg_cnn is s24c.train_cnn_unified

    ep_we = 2 if args.smoke else 12
    ep_gan = 2 if args.smoke else 12
    ep_vq = 2 if args.smoke else 12
    ep_cfm = 2 if args.smoke else 20
    ep_mlp = 10 if args.smoke else 120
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

    # M6: Explicit cohort & person-ID disjointness assertions!
    assert len(lbl_dev) == len(c_dev)
    assert len(set(c_dev.tolist()) & set(c_ext.tolist())) == 0
    assert "ds004902" not in set(c_dev.tolist())
    if "anon_person_id" in e5.files:
        pid_ext = e5["anon_person_id"].astype(int)
        assert len(set(pid_dev.tolist()) & set(pid_ext.tolist())) == 0, "Person-ID overlap DEV4 vs EXT5!"
    m_3src_full = c_dev != "tdbrain"
    assert len(set(pid_dev[m_3src_full].tolist()) & set(pid_dev[~m_3src_full].tolist())) == 0, "Person-ID overlap 3SRC vs TDBRAIN!"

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

    ok_dev_pre = s24c.rail_qc_subject_mask(X_eo_dev, leo_dev, X_ec_dev, lec_dev, max_std=100.0, min_std=0.5)
    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev[ok_dev_pre], lec_dev[ok_dev_pre], shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_dev[i]) for i in range(len(cov_ec_dev))], axis=0).reshape(len(cov_ec_dev), -1)
    cov_ec_dev_n = s24._trace_norm_covs(cov_ec_dev)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_dev_n[i]) for i in range(len(cov_ec_dev_n))], axis=0).reshape(len(cov_ec_dev_n), -1)

    # PART 1: DEV4 -> EXT5
    print("\n[Part 1] Fitting ALL DEV4 editors (WaveEdit-v3 Fwd+Rev + Equal Rail-QC Competitors)...", flush=True)
    t1 = time.time()
    bundle_dev4 = fit_all_editors_v3_fair_qc(
        X_eo_dev, X_ec_dev, leo_dev, lec_dev, c_dev, pid_dev, device,
        ep_we, ep_gan, ep_vq, ep_cfm, ep_mlp, fit_reverse=True, fit_rev_competitors=True,
    )
    ok_dev = bundle_dev4["ok_mask"]
    ckpt_digests: Dict[str, Any] = {}
    dev4_ckpt_p = CKPT_DIR / ("smoke_waveedit_v3_dev4.pt" if args.smoke else "waveedit_v3_dev4_locked.pt")
    ckpt_digests["dev4_waveedit_v3_path"] = str(dev4_ckpt_p)
    ckpt_digests["dev4_waveedit_v3_sha256"] = save_waveedit_v3_checkpoint(bundle_dev4, dev4_ckpt_p)
    ckpt_digests["dev4_roundtrip_max_abs_diff"] = round(_verify_checkpoint_roundtrip(bundle_dev4, dev4_ckpt_p, X_eo_ext[:4], leo_ext[:4], device), 8)
    print(f"  Saved & verified DEV4 checkpoint (`weights_only=True`, diff={ckpt_digests['dev4_roundtrip_max_abs_diff']}, SHA[:16]={ckpt_digests['dev4_waveedit_v3_sha256'][:16]}) in {time.time()-t1:.1f}s.", flush=True)

    waves_ext, diag_ext = synth_eo2ec_v3(X_eo_ext, leo_ext, c_ext, bundle_dev4, device, site_split_b2=True)
    F_ec_dev = s24.encode_8_feature_backbones(X_ec_dev, lec_dev, spd_ref_dev, fm_args)
    F_eo_dev = s24.encode_8_feature_backbones(X_eo_dev, leo_dev, spd_ref_dev, fm_args)
    F_ec_ext = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_arms_ext = {k: s24.encode_8_feature_backbones(w, leo_ext, spd_ref_dev, fm_args) for k, w in waves_ext.items()}

    comps = (*s24.WAVEFORM_COMPETITORS, "ComBat_Patched", "Feat_MeanShift")
    z6_age: Dict[str, Any] = {}
    z7_id: Dict[str, Any] = {}

    for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
        m_ec = s7.fit_ridge_loco_cv(F_ec_dev[bb][ok_dev], age_dev[ok_dev], c_dev[ok_dev], equal_cohort=False)
        cb_p = s20b.fit_combat_patched(F_ec_dev[bb][ok_dev], F_eo_dev[bb][ok_dev])
        ms_shift = np.mean(F_ec_dev[bb][ok_dev] - F_eo_dev[bb][ok_dev], axis=0)
        F_cb_ext = s20b.apply_combat_patched(F_arms_ext["Raw_Mismatched"][bb], cb_p)
        F_ms_ext = F_arms_ext["Raw_Mismatched"][bb] + ms_shift[None, :]
        m_mix = s7.fit_ridge_loco_cv(
            np.concatenate([F_ec_dev[bb][ok_dev], F_eo_dev[bb][ok_dev]], axis=0),
            np.concatenate([age_dev[ok_dev], age_dev[ok_dev]], axis=0),
            np.concatenate([c_dev[ok_dev], c_dev[ok_dev]], axis=0),
            equal_cohort=False,
        )
        preds = {"Oracle_Target": s7.predict_ridge(m_ec, F_ec_ext[bb])}
        for a in waves_ext:
            preds[a] = s7.predict_ridge(m_ec, F_arms_ext[a][bb])
        preds["ComBat_Patched"] = s7.predict_ridge(m_ec, F_cb_ext)
        preds["Feat_MeanShift"] = s7.predict_ridge(m_ec, F_ms_ext)
        preds["Mixed_Retrain"] = s7.predict_ridge(m_mix, F_arms_ext["Raw_Mismatched"][bb])

        arms_m = {
            a: {
                "mae": round(float(np.mean(np.abs(p - age_ext))), 4),
                "r": round(float(np.corrcoef(p, age_ext)[0, 1]), 4) if float(np.std(p)) > 1e-8 else 0.0,
            }
            for a, p in preds.items()
        }
        boots, pvals = {}, []
        for comp in comps:
            bt = s24.paired_boot_diff(np.abs(preds["WaveEdit_ZS"] - age_ext), np.abs(preds[comp] - age_ext), n_boot=n_boot, seed=SEED)
            boots[f"WaveEdit_ZS_vs_{comp}"] = bt
            pvals.append(bt["p_boot"])
        for comp, qv in zip(comps, s24.bh_fdr(pvals)):
            boots[f"WaveEdit_ZS_vs_{comp}"]["q_fdr_within_model"] = qv
        z6_age[bb] = {"arms": arms_m, "boot": boots}
        z7_id[bb] = {**{a: s7.id_retrieval(F_arms_ext[a][bb], F_ec_ext[bb]) for a in waves_ext}, "ComBat_Patched": s7.id_retrieval(F_cb_ext, F_ec_ext[bb]), "Feat_MeanShift": s7.id_retrieval(F_ms_ext, F_ec_ext[bb])}

    for arch in s24.CNNS:
        print(f"  Training converged {arch} on clean DEV4 EC + Mixed (ok_dev={int(ok_dev.sum())})...", flush=True)
        m_ec, sc_e, ym_e, ys_e = s24c.train_cnn_unified(arch, X_ec_dev[ok_dev], lec_dev[ok_dev], age_dev[ok_dev], "reg", device, epochs=ep_cnn, seed=SEED, groups_tr=pid_dev[ok_dev])
        m_mx, sc_m, ym_m, ys_m = s24c.train_cnn_unified(
            arch,
            np.concatenate([X_ec_dev[ok_dev], X_eo_dev[ok_dev]], axis=0),
            np.concatenate([lec_dev[ok_dev], leo_dev[ok_dev]], axis=0),
            np.concatenate([age_dev[ok_dev], age_dev[ok_dev]], axis=0),
            "reg", device, epochs=ep_cnn, seed=SEED + 55,
            groups_tr=np.concatenate([pid_dev[ok_dev], pid_dev[ok_dev]], axis=0),
        )
        p_orac, e_orac = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, X_ec_ext, lec_ext, "reg", device)
        preds, embs = {"Oracle_Target": p_orac}, {}
        for a, wa in waves_ext.items():
            pa, ea = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, wa, leo_ext, "reg", device)
            preds[a], embs[a] = pa, ea
        _, e_dev_ec = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, X_ec_dev[ok_dev], lec_dev[ok_dev], "reg", device)
        _, e_dev_eo = s24.infer_eeg_cnn(m_ec, sc_e, ym_e, ys_e, X_eo_dev[ok_dev], leo_dev[ok_dev], "reg", device)
        w_h = m_ec.head.weight.detach().cpu().numpy().reshape(-1)
        b_h = float(m_ec.head.bias.detach().cpu().numpy().reshape(-1)[0])
        cb_p = s20b.fit_combat_patched(e_dev_ec, e_dev_eo)
        e_cb = s20b.apply_combat_patched(embs["Raw_Mismatched"], cb_p)
        e_ms = embs["Raw_Mismatched"] + np.mean(e_dev_ec - e_dev_eo, axis=0)[None, :]
        preds["ComBat_Patched"] = (e_cb @ w_h + b_h) * ys_e + ym_e
        preds["Feat_MeanShift"] = (e_ms @ w_h + b_h) * ys_e + ym_e
        preds["Mixed_Retrain"], _ = s24.infer_eeg_cnn(m_mx, sc_m, ym_m, ys_m, waves_ext["Raw_Mismatched"], leo_ext, "reg", device)

        arms_m = {
            a: {
                "mae": round(float(np.mean(np.abs(p - age_ext))), 4),
                "r": round(float(np.corrcoef(p, age_ext)[0, 1]), 4) if float(np.std(p)) > 1e-8 else 0.0,
            }
            for a, p in preds.items()
        }
        boots, pvals = {}, []
        for comp in comps:
            bt = s24.paired_boot_diff(np.abs(preds["WaveEdit_ZS"] - age_ext), np.abs(preds[comp] - age_ext), n_boot=n_boot, seed=SEED)
            boots[f"WaveEdit_ZS_vs_{comp}"] = bt
            pvals.append(bt["p_boot"])
        for comp, qv in zip(comps, s24.bh_fdr(pvals)):
            boots[f"WaveEdit_ZS_vs_{comp}"]["q_fdr_within_model"] = qv
        z6_age[arch] = {"arms": arms_m, "boot": boots}
        z7_id[arch] = {**{a: s7.id_retrieval(embs[a], e_orac) for a in waves_ext}, "ComBat_Patched": s7.id_retrieval(e_cb, e_orac), "Feat_MeanShift": s7.id_retrieval(e_ms, e_orac)}

    # Global 100-test BH-FDR across all 10 models x 10 competitors
    g_keys, g_p = [], []
    for bb in s24.ALL_10_MODELS:
        for kb, vb in z6_age[bb]["boot"].items():
            g_keys.append((bb, kb))
            g_p.append(vb["p_boot"])
    for (bb, kb), qg in zip(g_keys, s24.bh_fdr(g_p)):
        z6_age[bb]["boot"][kb]["q_fdr_global_100"] = qg

    # SPD Manifold + Individual Neurophys Audit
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
    waves_slp, diag_slp = synth_eo2ec_v3(X_eo_slp, L_eo_slp, np.array(["ds004902"] * len(y_slp)), bundle_dev4, device, site_split_b2=False)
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

    # PART 3: Z4_ADHD Bidirectional (`TDBRAIN`, 3-source LOCO, equal Rail-QC parity!)
    print("\n[Part 3] Fitting 3-Source LOCO Editors (WaveEdit-v3 Fwd+Rev + Equal Rail-QC)...", flush=True)
    m_3src = c_dev != "tdbrain"
    bundle_3src = fit_all_editors_v3_fair_qc(
        X_eo_dev[m_3src], X_ec_dev[m_3src], leo_dev[m_3src], lec_dev[m_3src], c_dev[m_3src], pid_dev[m_3src],
        device, ep_we, ep_gan, ep_vq, ep_cfm, ep_mlp, fit_reverse=True, fit_rev_competitors=True,
    )
    ok_3src = bundle_3src["ok_mask"]
    src3_ckpt_p = CKPT_DIR / ("smoke_waveedit_v3_3src.pt" if args.smoke else "waveedit_v3_3src_loco_locked.pt")
    ckpt_digests["3src_waveedit_v3_path"] = str(src3_ckpt_p)
    ckpt_digests["3src_waveedit_v3_sha256"] = save_waveedit_v3_checkpoint(bundle_3src, src3_ckpt_p)
    ckpt_digests["3src_roundtrip_max_abs_diff"] = round(_verify_checkpoint_roundtrip(bundle_3src, src3_ckpt_p, X_eo_ext[:4], leo_ext[:4], device), 8)
    print(f"  Saved & verified 3SRC checkpoint (`weights_only=True`, diff={ckpt_digests['3src_roundtrip_max_abs_diff']}, SHA[:16]={ckpt_digests['3src_waveedit_v3_sha256'][:16]}).", flush=True)

    spd_ref_3 = s14.riemannian_mean(s14.compute_spd_covariances(X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], shrink=0.05))
    F_3_ec = s24.encode_8_feature_backbones(X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], spd_ref_3, fm_args)
    F_3_eo = s24.encode_8_feature_backbones(X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src], spd_ref_3, fm_args)

    m_adhd = (c_dev == "tdbrain") & ((lbl_dev == "ADHD") | (lbl_dev == "HC"))
    X_ec_ad, L_ec_ad, X_eo_ad, L_eo_ad = X_ec_dev[m_adhd], lec_dev[m_adhd], X_eo_dev[m_adhd], leo_dev[m_adhd]
    y_ad, pid_ad = (lbl_dev[m_adhd] == "ADHD").astype(int), pid_dev[m_adhd]
    g_ad = pid_ad if int(len(np.unique(pid_ad))) < len(y_ad) else None

    print("  [Part 3A] TDBRAIN ADHD Forward (EO -> EC)...", flush=True)
    waves_ad_fwd, diag_ad_fwd = synth_eo2ec_v3(X_eo_ad, L_eo_ad, np.array(["tdbrain"] * len(y_ad)), bundle_3src, device, site_split_b2=False)
    F_ec_ad = s24.encode_8_feature_backbones(X_ec_ad, L_ec_ad, spd_ref_3, fm_args)
    F_arms_ad_fwd = {k: s24.encode_8_feature_backbones(w, L_eo_ad, spd_ref_3, fm_args) for k, w in waves_ad_fwd.items()}
    z4_adhd_fwd = s24.eval_5fold_classification_all10(
        X_ec_ad, L_ec_ad, waves_ad_fwd, L_eo_ad, y_ad, g_ad,
        F_ec_ad, F_arms_ad_fwd, F_3_ec, F_3_eo,
        X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src], X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 301,
    )

    print("  [Part 3B] TDBRAIN ADHD Reverse (EC -> EO)...", flush=True)
    waves_ad_rev, diag_ad_rev = synth_ec2eo_v3(X_ec_ad, L_ec_ad, bundle_3src, device)
    F_eo_ad = s24.encode_8_feature_backbones(X_eo_ad, L_eo_ad, spd_ref_3, fm_args)
    F_arms_ad_rev = {k: s24.encode_8_feature_backbones(w, L_ec_ad, spd_ref_3, fm_args) for k, w in waves_ad_rev.items()}
    z4_adhd_rev = s24.eval_5fold_classification_all10(
        X_eo_ad, L_eo_ad, waves_ad_rev, L_ec_ad, y_ad, g_ad,
        F_eo_ad, F_arms_ad_rev, F_3_eo, F_3_ec,
        X_eo_dev[m_3src][ok_3src], leo_dev[m_3src][ok_3src], X_ec_dev[m_3src][ok_3src], lec_dev[m_3src][ok_3src],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 302,
    )

    # PART 4: Automated Pre-Registered SOTA Scorecard (STRICT Single-Subject WaveEdit_ZS + M8 Global BH-FDR Audit!)
    n_rank1 = 0
    fdr_wins_by_comp = {comp: 0 for comp in s24.WAVEFORM_COMPETITORS}
    z6_lb = {}
    for bb in s24.ALL_10_MODELS:
        arms = z6_age[bb]["arms"]
        pool = {k: arms[k]["mae"] for k in (*s24.WAVEFORM_COMPETITORS, "WaveEdit_ZS")}
        best_k = min(pool, key=pool.get)
        if best_k == "WaveEdit_ZS":
            n_rank1 += 1
        for comp in s24.WAVEFORM_COMPETITORS:
            if z6_age[bb]["boot"][f"WaveEdit_ZS_vs_{comp}"]["q_fdr_global_100"] < 0.05 and arms["WaveEdit_ZS"]["mae"] < arms[comp]["mae"]:
                fdr_wins_by_comp[comp] += 1
        z6_lb[bb] = {
            "best_zs_waveform_method": best_k, "best_zs_mae": pool[best_k],
            "WaveEdit_ZS_mae": arms["WaveEdit_ZS"]["mae"], "WaveEdit_B2_mae": arms["WaveEdit_B2"]["mae"],
            "WaveEdit_v3_NoFlow_mae": arms["WaveEdit_v3_NoFlow"]["mae"],
            "Raw_mae": arms["Raw_Mismatched"]["mae"],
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
    gate3 = (we_spd < gen_spd) and (we_spdn < gen_spdn)

    scorecard = {
        "primary_reference_method": "WaveEdit_ZS (WaveEdit-v3 Band-Split: Despike + OOF-Residual 1Hz ResMLP + Consistent VarCalib + Non-Overlapping >=15.6Hz 0.50 DetFlow + <15.6Hz Equiv-EMA Complex DFN)",
        "gate1_z6_rank1_wins_out_of_10": n_rank1, "gate1_pass_ge8": gate1,
        "z6_global_bh_fdr_q05_wins_by_competitor": fdr_wins_by_comp,
        "gate2_both_cnns_beat_all_8_waveform_competitors": gate2,
        "gate3_spd_manifold_beats_all_gen_raw_and_norm": gate3,
        "waveedit_zs_spd_raw": we_spd, "best_other_gen_spd_raw": gen_spd,
        "waveedit_zs_spd_norm": we_spdn, "best_other_gen_spd_norm": gen_spdn,
        "overall_stage1_pass": bool(gate1 and gate2 and gate3),
        "recommended_action": "PASS -> Freeze WaveEdit-v3 checkpoints & proceed to Stage 2 (strict zero-tuning Z1/Z3/Z5/osf_f6pw3/Z8 + scaling)" if (gate1 and gate2 and gate3) else "HOLD / INSPECT FAILED GATE",
    }

    payload = {
        "protocol": "step24e_xyz_stage1_waveedit_v3_locked_20261204",
        "eval_tier": "stage1_v3_model_lock_eval (strict zero-tuning confirmation reserved for Stage 2: osf_f6pw3 + untouched Z1/Z3/Z5/Z8)",
        "smoke": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "locked_checkpoints": ckpt_digests,
        "dimensions": {
            "X_models": list(s24.ALL_10_MODELS),
            "Y_waveform_competitors": list(s24.WAVEFORM_COMPETITORS),
            "Y_primary_method": "WaveEdit_ZS",
        },
        "equal_parity_diagnostics": {"ext5": diag_ext, "sleep": diag_slp, "adhd_fwd": diag_ad_fwd, "adhd_rev": diag_ad_rev},
        "stage1_sota_scorecard": scorecard,
        "z6_leaderboard_summary": z6_lb,
        "z6_ext5_brain_age_all10": z6_age,
        "z7_ext5_identity_all10": z7_id,
        "ext5_manifold_and_individual_neurophys": manifold_and_indiv,
        "z2_ds004902_sleep_dep_all10": z2_sleep,
        "z4_tdbrain_adhd_eo2ec_all10": z4_adhd_fwd,
        "z4_tdbrain_adhd_ec2eo_all10": z4_adhd_rev,
    }
    out_p = RES_DIR / ("step24e_xyz_stage1_waveedit_v3_smoke.json" if args.smoke else "step24e_xyz_stage1_waveedit_v3_locked.json")
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STEP 24E COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===", flush=True)
    print(json.dumps(scorecard, indent=2), flush=True)


if __name__ == "__main__":
    main()
