#!/usr/bin/env python3
"""
Step 9: Unified Conservative OOD-Gated Waveform Editor (`B2_RobustGated`)
        + Zero-Retraining Generalization Across ALL 5 Frozen EEG Foundation Models
        (`EEGPT`, `LaBraM`, `BIOT`, `CBraMod`, `NeuroRVQ`) + 2 Spectral Backbones (`welch_165d`, `welch_si85d`).

Scientific Purpose:
  1. Fix the Step 7 `B2` degradation on `DEV4 tdbrain` / `dortmund` from first principles
     (100% FM-blind, age-blind, target-EC-blind, ZERO tuning on EXT5):
     - Equal-cohort source reference (`mu_src_eq`, `cv_src_eq`, inter-cohort RMS spread `sigma_src`),
       matching `m_eq`'s `equal_cohort=True` training distribution.
     - Proximal dead-zone James-Stein spectral centering capped at `0.5`:
       `alpha_spec = min(0.5, (n_t / (n_t + 30)) * max(0, 1 - sigma_src / ||mu_tgt - mu_src_eq||_2))`
       so in-distribution sites keep their real biological spectrum while OOD sites remove hardware tilt.
     - Continuous dead-zone `patch64_CV` adaptive `kappa_t` in `[1.2, 2.0]` (replacing unstable 4th-order kurtosis).
  2. Benchmark 8 arms (`Oracle_EC`, `Direct_EO`, `Feat_MeanShift`, `Baseline_A`, `Aprime_2_Full`,
     `Aprime_plus_B_DeepFilt`, `B1_IDGate_DeepFilt`, `B2_RobustGated`) across ALL 7 frozen backbones
     on `DEV4` strict 4-cohort LOCO (`N=2,142`) and `EXT5` one-shot locked blind test (`N=260`),
     with 2,000-draw subject-paired Bootstrap 95% CIs and 5-FM Identity Retrieval (`Top-1 / Top-5`).

Hard Boundaries:
  - Pure CPU (NEVER touches CUDA_VISIBLE_DEVICES).
  - ZERO writes to /data0 (strictly read-only for pretrained FM weights).
  - 100% FM-blind, age-blind, and target-EC-blind editor training and adaptation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
import torch
import torch.nn as nn
from safetensors.torch import load_file

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step7_identity_preserving_deepfilt as s7  # noqa: E402

PYDEPS_DIR = "${WAVEEDIT_LEGACY_ROOT}/model/g1_codecs_20261123/pydeps"
SRC_DIR = "${WAVEEDIT_LEGACY_ROOT}/src"
for p in (PYDEPS_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from braindecode.models import BIOT, CBraMod, NeuroRVQTokenizer  # noqa: E402
import orthoeeg_cohort_loader as ocl  # noqa: E402
from train_nc_g1_decoder import PureBottleneckNeuroRVQDecoder  # noqa: E402

OUT_JSON = Path("${WAVEEDIT_WORK_ROOT}/results/step9_unified_editor_5fm_validation.json")

BIOT_DIR = "${WAVEEDIT_SHARED_ROOT}/checkpoint/pretrained/biot"
CBRAMOD_DIR = "${WAVEEDIT_SHARED_ROOT}/checkpoint/pretrained/cbramod"
NEURORVQ_WDIR = "${WAVEEDIT_LEGACY_ROOT}/model/g1_codecs_20261123/weights"
NEURORVQ_DEC_PT = "${WAVEEDIT_LEGACY_ROOT}/output/nc_g1_decoder_ft_20261123/best_decoder.pt"

CH16_IDX = {ch: i for i, ch in enumerate(ocl.CH16)}
BIOT_PAIR_IDX = [(CH16_IDX[a], CH16_IDX[b]) for a, b in ocl.BIOT_BIPOLAR_PAIRS]


# ---------------------------------------------------------------------------
# 3 New Frozen FM Loaders & Batched CPU Encoders (BIOT, CBraMod, NeuroRVQ)
# ---------------------------------------------------------------------------

def load_frozen_biot(device: torch.device) -> nn.Module:
    m = BIOT.from_pretrained(BIOT_DIR, local_files_only=True).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_frozen_cbramod(device: torch.device) -> nn.Module:
    m = CBraMod.from_pretrained(
        CBRAMOD_DIR, n_outputs=2, n_chans=16, n_times=800, sfreq=200, local_files_only=True
    ).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_frozen_neurorvq(device: torch.device) -> tuple[nn.Module, float]:
    cfg = json.load(open(f"{NEURORVQ_WDIR}/NeuroRVQ_bd_config.json", "r", encoding="utf-8"))
    cfg.pop("braindecode_version", None)
    if isinstance(cfg.get("activation"), str):
        cfg["activation"] = nn.GELU
    rvq = NeuroRVQTokenizer(**cfg)
    rvq.load_state_dict(load_file(f"{NEURORVQ_WDIR}/NeuroRVQ_bd.safetensors"), strict=True)
    dec = PureBottleneckNeuroRVQDecoder(rvq)
    ckpt = torch.load(NEURORVQ_DEC_PT, map_location="cpu", weights_only=False)
    dec.load_state_dict(ckpt["model_state_dict"], strict=True)
    dec = dec.to(device).eval()
    for p in dec.parameters():
        p.requires_grad_(False)
    return dec, float(ckpt["global_scale_uv"])


def ch16_to_biot_bipolar(ep: np.ndarray) -> np.ndarray:
    """(B, 16, T) uV -> (B, 16, T) TCP bipolar pairs scaled by 1/100."""
    out = np.empty_like(ep, dtype=np.float32)
    for k, (ia, ib) in enumerate(BIOT_PAIR_IDX):
        out[:, k, :] = (ep[:, ia, :] - ep[:, ib, :]) / 100.0
    return out


def ch16_to_tracka19_car(ep: np.ndarray, scale_uv: float) -> np.ndarray:
    """Deterministic CH16 -> TRACK_A_19 (Fz/Cz/Pz midline avg) + CAR, divided by global_scale_uv."""
    B, _, T = ep.shape
    out = np.empty((B, 19, T), dtype=np.float32)
    for k, ch in enumerate(ocl.TRACK_A_19):
        if ch in CH16_IDX:
            out[:, k, :] = ep[:, CH16_IDX[ch], :]
        elif ch == "Fz":
            out[:, k, :] = 0.5 * (ep[:, CH16_IDX["F3"], :] + ep[:, CH16_IDX["F4"], :])
        elif ch == "Cz":
            out[:, k, :] = 0.5 * (ep[:, CH16_IDX["C3"], :] + ep[:, CH16_IDX["C4"], :])
        elif ch == "Pz":
            out[:, k, :] = 0.5 * (ep[:, CH16_IDX["P3"], :] + ep[:, CH16_IDX["P4"], :])
        else:
            raise KeyError(f"Unexpected TRACK_A_19 channel: {ch}")
    out = out - np.mean(out, axis=1, keepdims=True)
    return out / float(scale_uv)


@torch.no_grad()
def encode_all_5_fms(
    X: np.ndarray,
    lengths: np.ndarray,
    lb_model: nn.Module,
    lb_chans: list[int],
    ep_model: nn.Module,
    ep_cids: torch.Tensor,
    m_200_256: np.ndarray,
    biot_model: nn.Module,
    cbramod_model: nn.Module,
    nrvq_dec: nn.Module,
    nrvq_scale: float,
    device: torch.device,
    batch_ep: int = 64,
) -> dict[str, np.ndarray]:
    """Encode all 5 frozen EEG FMs identically on first FM_MAX_EP=2 epochs per subject."""
    N = X.shape[0]
    Z_ep, Z_lb = s7.encode_frozen_fms(X, lengths, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)

    ep_list, subj_idx = [], []
    for i in range(N):
        L = min(int(lengths[i]), s7.FM_MAX_EP)
        for e in range(L):
            ep_list.append(X[i, e])
            subj_idx.append(i)
    E_all = np.stack(ep_list, axis=0).astype(np.float32)  # (M, 16, 800)
    M = E_all.shape[0]

    f_biot_all = np.zeros((M, 256), dtype=np.float32)
    f_cb_all = np.zeros((M, 200), dtype=np.float32)
    f_nrvq_all = np.zeros((M, 512), dtype=np.float32)

    for st in range(0, M, batch_ep):
        ed = min(st + batch_ep, M)
        blk = E_all[st:ed]  # (b, 16, 800)

        # BIOT: TCP bipolar / 100.0
        xb = torch.from_numpy(ch16_to_biot_bipolar(blk)).to(device)
        fb = biot_model(xb, return_features=True)["features"]
        f_biot_all[st:ed] = fb.cpu().numpy()

        # CBraMod: native CH16 CAR / 100.0
        xc_np = (blk - np.mean(blk, axis=1, keepdims=True)) / 100.0
        xc = torch.from_numpy(xc_np.astype(np.float32)).to(device)
        fc = cbramod_model(xc, return_features=True)["features"]
        if fc.ndim == 4:
            fc = fc.mean(dim=(1, 2))
        elif fc.ndim == 3:
            fc = fc.mean(dim=1)
        f_cb_all[st:ed] = fc.cpu().numpy()

        # NeuroRVQ: CH16 -> TRACK_A_19 + CAR / global_scale_uv
        xn = torch.from_numpy(ch16_to_tracka19_car(blk, nrvq_scale)).to(device)
        ls = nrvq_dec.encode_zpre(xn)
        fn = torch.cat([lk.mean(dim=(2, 3)) for lk in ls], dim=-1)
        f_nrvq_all[st:ed] = fn.cpu().numpy()

    Z_biot = np.zeros((N, 256), dtype=np.float32)
    Z_cb = np.zeros((N, 200), dtype=np.float32)
    Z_nrvq = np.zeros((N, 512), dtype=np.float32)
    cnt = np.zeros(N, dtype=np.float32)
    for k, si in enumerate(subj_idx):
        Z_biot[si] += f_biot_all[k]
        Z_cb[si] += f_cb_all[k]
        Z_nrvq[si] += f_nrvq_all[k]
        cnt[si] += 1.0
    cnt = np.maximum(cnt, 1.0)[:, None]
    Z_biot /= cnt
    Z_cb /= cnt
    Z_nrvq /= cnt

    out = {
        "frozen_eegpt": Z_ep.astype(np.float32),
        "frozen_labram": Z_lb.astype(np.float32),
        "frozen_biot": Z_biot,
        "frozen_cbramod": Z_cb,
        "frozen_neurorvq": Z_nrvq,
    }
    for k, v in out.items():
        if not np.all(np.isfinite(v)):
            raise RuntimeError(f"Non-finite values detected in {k} embeddings!")
    return out


# ---------------------------------------------------------------------------
# Baseline_A (Global Log-STFT + Phase-Preserving ISTFT) & B2_RobustGated
# ---------------------------------------------------------------------------

def synthesize_baseline_A(X_src: np.ndarray, lengths: np.ndarray, dM_hat: np.ndarray) -> np.ndarray:
    """Step 2/6 Baseline_A: stationary global 1..45 Hz Log-STFT gain + phase-preserving ISTFT."""
    N, _, C, T = X_src.shape
    X_out = np.zeros_like(X_src, dtype=np.float32)
    gain = np.exp(0.5 * np.clip(dM_hat, -3.0, 3.0)).astype(np.float64)  # (N, 16, 45)
    for i in range(N):
        L = int(lengths[i])
        ep = X_src[i, :L].astype(np.float64)
        _, _, Z = signal.stft(ep, fs=200.0, window="hann", nperseg=200, noverlap=100, axis=-1)
        Z_ed = Z.copy()
        Z_ed[:, :, 1:46, :] *= gain[i][None, :, :, None]
        _, x_rec = signal.istft(Z_ed, fs=200.0, window="hann", nperseg=200, noverlap=100, time_axis=-1, freq_axis=-2)
        x_rec = x_rec[:, :, :T]
        x_rec = x_rec - np.mean(x_rec, axis=1, keepdims=True)
        X_out[i, :L] = x_rec.astype(np.float32)
    return X_out


def compute_robust_ood_gate(
    X_inv_src: np.ndarray,
    c_src: np.ndarray,
    cv64_src: np.ndarray,
    X_inv_tgt: np.ndarray,
    cv64_tgt: np.ndarray,
    base_kappa: float = 1.5,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """
    First-principles, 100% FM-blind / age-blind / target-EC-blind conservative OOD gate (`B2_RobustGated`):
      1. Equal-cohort source reference (`mu_src_eq`, `cv_src_eq`, `sigma_src`) matching `m_eq`'s `equal_cohort=True`.
      2. Proximal dead-zone James-Stein spectral centering capped at 0.5:
         `alpha_spec = min(0.5, (n_t / (n_t + 30)) * max(0, 1 - sigma_src / d_spec))`
      3. Continuous ±10% dead-zone `patch64_CV` ratio for `kappa_t` in `[1.2, 2.0]`.
    """
    src_cohs = sorted(set(c_src.tolist()))
    mus = np.stack([np.mean(X_inv_src[c_src == c], axis=0) for c in src_cohs], axis=0)
    mu_src_eq = np.mean(mus, axis=0)
    sigma_src = float(np.sqrt(np.mean(np.sum((mus - mu_src_eq[None, :]) ** 2, axis=1))))

    mu_tgt = np.mean(X_inv_tgt, axis=0)
    delta_mu = mu_tgt - mu_src_eq
    d_spec = float(np.linalg.norm(delta_mu))
    n_t = float(X_inv_tgt.shape[0])

    excess_frac = max(0.0, 1.0 - sigma_src / max(d_spec, 1e-8))
    alpha_spec = min(0.5, (n_t / (n_t + 30.0)) * excess_frac)
    X_inv_tgt_gated = X_inv_tgt - alpha_spec * delta_mu[None, :]

    cv_src_eq = float(np.mean([np.median(cv64_src[c_src == c]) for c in src_cohs]))
    cv_tgt_med = float(np.median(cv64_tgt))
    r_cv = cv_src_eq / max(cv_tgt_med, 1e-4)
    if abs(r_cv - 1.0) <= 0.10:
        r_eff = 1.0
    elif r_cv > 1.10:
        r_eff = r_cv - 0.10
    else:
        r_eff = r_cv + 0.10
    kappa_t = float(np.clip(base_kappa * r_eff, 1.2, 2.0))

    diag = {
        "d_spec": round(d_spec, 4),
        "sigma_src": round(sigma_src, 4),
        "d_ratio": round(d_spec / max(sigma_src, 1e-8), 4),
        "alpha_spec": round(alpha_spec, 4),
        "cv_src_eq": round(cv_src_eq, 4),
        "cv_tgt_med": round(cv_tgt_med, 4),
        "r_cv": round(r_cv, 4),
        "kappa_t": round(kappa_t, 4),
    }
    return X_inv_tgt_gated, kappa_t, diag


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (<=20 dev / <=12 ext per cohort, epochs=4)")
    parser.add_argument("--threads", type=int, default=16, help="PyTorch CPU threads (default 16 on 112-core host)")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    epochs_nn = 4 if args.smoke else 20
    n_boot = 200 if args.smoke else 2000
    print(f"Step 9 (Unified B2_RobustGated + 5 Frozen FMs) running on pure CPU (threads={args.threads}, smoke={args.smoke}, epochs={epochs_nn})", flush=True)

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

    # Load ALL 5 frozen EEG Foundation Models (strictly read-only, pure CPU)
    t_load = time.time()
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = load_frozen_biot(device)
    cbramod_model = load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = load_frozen_neurorvq(device)
    print(f"Loaded all 5 frozen FMs (EEGPT, LaBraM, BIOT, CBraMod, NeuroRVQ) in {time.time()-t_load:.1f}s.", flush=True)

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

    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)
    Z_ec_dev = encode_all_5_fms(X_ec_dev, lec_dev, *fm_args)
    Z_eo_dev = encode_all_5_fms(X_eo_dev, leo_dev, *fm_args)
    Z_ec_ext = encode_all_5_fms(X_ec_ext, lec_ext, *fm_args)
    Z_eo_ext = encode_all_5_fms(X_eo_ext, leo_ext, *fm_args)
    print(f"Precomputed STFT + Welch + ALL 5 Frozen FMs (dev={N_dev}, ext={N_ext}) in {time.time()-t1:.1f}s.", flush=True)

    methods = ("Baseline_A", "Aprime_2_Full", "Aprime_plus_B_DeepFilt", "B1_IDGate_DeepFilt", "B2_RobustGated")
    age_arms = ("Oracle_EC", "Direct_EO", "Feat_MeanShift", *methods)
    fm_names = ("frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq")
    backbones = ("welch_165d", "welch_si85d", *fm_names)

    pooled_age_dev = {bb: {a: np.zeros(N_dev, dtype=np.float64) for a in age_arms} for bb in backbones}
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
        dM_eq_t = s7.predict_ridge(m_eq, X_inv_t).reshape(n_t, 16, 45)
        dM_eq_s = s7.predict_ridge(m_eq, X_inv_s).reshape(int(np.sum(src_m)), 16, 45)

        # 1. Baseline_A & A'-2
        X_baseA_t = synthesize_baseline_A(X_eo_dev[tgt_m], leo_dev[tgt_m], dM_eq_t)
        X_ap2_s = s7.synthesize_Aprime_2(X_eo_dev[src_m], leo_dev[src_m], M_eo_dev[src_m], dM_eq_s, kappa=1.5)
        X_ap2_t = s7.synthesize_Aprime_2(X_eo_dev[tgt_m], leo_dev[tgt_m], M_eo_dev[tgt_m], dM_eq_t, kappa=1.5)

        # 2. Train Step 6 A'+B and Step 7 B1_IDGate (100% FM/age-blind!)
        m_df_base = s7.train_deepfilternet(X_ap2_s, X_ec_dev[src_m], c_src, device, use_id_gate=False, epochs=epochs_nn)
        m_df_b1 = s7.train_deepfilternet(X_ap2_s, X_ec_dev[src_m], c_src, device, use_id_gate=True, epochs=epochs_nn)

        X_apB_t = s7.apply_deepfilternet(m_df_base, X_ap2_t, leo_dev[tgt_m], device)
        X_b1_t = s7.apply_deepfilternet(m_df_b1, X_ap2_t, leo_dev[tgt_m], device)

        # 3. Step 9 B2_RobustGated (strictly unlabeled target EO, equal-cohort ref, dead-zone James-Stein + patch64_CV kappa)
        X_inv_t_gated, kappa_t, gate_diag = compute_robust_ood_gate(
            X_inv_s, c_src, W_eo_dev["patch64_cv"][src_m], X_inv_t, W_eo_dev["patch64_cv"][tgt_m], base_kappa=1.5
        )
        dM_eq_t_b2 = s7.predict_ridge(m_eq, X_inv_t_gated).reshape(n_t, 16, 45)
        X_ap2_t_b2 = s7.synthesize_Aprime_2(X_eo_dev[tgt_m], leo_dev[tgt_m], M_eo_dev[tgt_m], dM_eq_t_b2, kappa=kappa_t)
        X_b2_t = s7.apply_deepfilternet(m_df_b1, X_ap2_t_b2, leo_dev[tgt_m], device)

        wave_map = {
            "Baseline_A": X_baseA_t,
            "Aprime_2_Full": X_ap2_t,
            "Aprime_plus_B_DeepFilt": X_apB_t,
            "B1_IDGate_DeepFilt": X_b1_t,
            "B2_RobustGated": X_b2_t,
        }
        W_ec_t = {k: v[tgt_m] for k, v in W_ec_dev.items()}
        W_eo_t = {k: v[tgt_m] for k, v in W_eo_dev.items()}

        W_m: dict[str, dict[str, np.ndarray]] = {}
        Z_m: dict[str, dict[str, np.ndarray]] = {}
        morph_out = {
            "Oracle_EC": {"kurtosis_mean": round(float(np.mean(W_ec_t["kurtosis"])), 4), "patch64_cv_mean": round(float(np.mean(W_ec_t["patch64_cv"])), 4)},
            "Direct_EO": s7.morph_and_g1(W_eo_t, W_eo_t, W_ec_t),
        }
        id_out = {
            "Direct_EO": {
                "welch165": s7.id_retrieval(W_eo_t["feat_165"], W_ec_t["feat_165"]),
                **{fm: s7.id_retrieval(Z_eo_dev[fm][tgt_m], Z_ec_dev[fm][tgt_m]) for fm in fm_names},
            }
        }
        for mn in methods:
            W_m[mn] = s7.extract_welch_and_morphology(wave_map[mn], leo_dev[tgt_m])
            Z_m[mn] = encode_all_5_fms(wave_map[mn], leo_dev[tgt_m], *fm_args)
            morph_out[mn] = s7.morph_and_g1(W_m[mn], W_eo_t, W_ec_t)
            id_out[mn] = {
                "welch165": s7.id_retrieval(W_m[mn]["feat_165"], W_ec_t["feat_165"]),
                **{fm: s7.id_retrieval(Z_m[mn][fm], Z_ec_dev[fm][tgt_m]) for fm in fm_names},
            }

        bb_data = {
            "welch_165d": (W_ec_dev["feat_165"][src_m], W_eo_dev["feat_165"][src_m], W_ec_t["feat_165"], W_eo_t["feat_165"], {mn: W_m[mn]["feat_165"] for mn in methods}),
            "welch_si85d": (W_ec_dev["feat_si85"][src_m], W_eo_dev["feat_si85"][src_m], W_ec_t["feat_si85"], W_eo_t["feat_si85"], {mn: W_m[mn]["feat_si85"] for mn in methods}),
            **{fm: (Z_ec_dev[fm][src_m], Z_eo_dev[fm][src_m], Z_ec_dev[fm][tgt_m], Z_eo_dev[fm][tgt_m], {mn: Z_m[mn][fm] for mn in methods}) for fm in fm_names},
        }
        g3_c = {}
        for bb, (F_ec_s, F_eo_s, F_ec_t, F_eo_t, F_m_dict) in bb_data.items():
            m_age = s7.fit_ridge_loco_cv(F_ec_s, age_dev[src_m], c_src, equal_cohort=False)
            F_ms = F_eo_t + np.mean(F_ec_s - F_eo_s, axis=0)[None, :]
            preds = {"Oracle_EC": s7.predict_ridge(m_age, F_ec_t), "Direct_EO": s7.predict_ridge(m_age, F_eo_t), "Feat_MeanShift": s7.predict_ridge(m_age, F_ms)}
            for mn in methods:
                preds[mn] = s7.predict_ridge(m_age, F_m_dict[mn])
            for ak, pv in preds.items():
                pooled_age_dev[bb][ak][tgt_m] = pv
            g3_c[bb] = {ak: s7.eval_age(age_dev[tgt_m], preds[ak], preds["Oracle_EC"]) for ak in age_arms}

        per_cohort_dev[tgt_c] = {"n": n_t, "b2_gate_diag": gate_diag, "morph_g1": morph_out, "id_g2": id_out, "gate3": g3_c}
        print(
            f"  [DEV4 {tgt_c:8s} n={n_t:4d}, {time.time()-tc:6.1f}s, alpha={gate_diag['alpha_spec']:.2f}, k={kappa_t:.2f}] "
            f"EEGPT MAE: EO={g3_c['frozen_eegpt']['Direct_EO']['mae']:.2f} B1={g3_c['frozen_eegpt']['B1_IDGate_DeepFilt']['mae']:.2f} B2={g3_c['frozen_eegpt']['B2_RobustGated']['mae']:.2f} | "
            f"BIOT: EO={g3_c['frozen_biot']['Direct_EO']['mae']:.2f} B2={g3_c['frozen_biot']['B2_RobustGated']['mae']:.2f} | "
            f"CBraMod: EO={g3_c['frozen_cbramod']['Direct_EO']['mae']:.2f} B2={g3_c['frozen_cbramod']['B2_RobustGated']['mae']:.2f} | "
            f"NeuroRVQ: EO={g3_c['frozen_neurorvq']['Direct_EO']['mae']:.2f} B2={g3_c['frozen_neurorvq']['B2_RobustGated']['mae']:.2f}",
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
    dM_eq_ext = s7.predict_ridge(m_eq_all, X_inv_ext).reshape(N_ext, 16, 45)

    X_baseA_ext = synthesize_baseline_A(X_eo_ext, leo_ext, dM_eq_ext)
    X_ap2_all = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_eq_all, kappa=1.5)
    X_ap2_ext = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_eq_ext, kappa=1.5)

    m_df_base_all = s7.train_deepfilternet(X_ap2_all, X_ec_dev, c_dev, device, use_id_gate=False, epochs=epochs_nn)
    m_df_b1_all = s7.train_deepfilternet(X_ap2_all, X_ec_dev, c_dev, device, use_id_gate=True, epochs=epochs_nn)

    X_apB_ext = s7.apply_deepfilternet(m_df_base_all, X_ap2_ext, leo_ext, device)
    X_b1_ext = s7.apply_deepfilternet(m_df_b1_all, X_ap2_ext, leo_ext, device)

    # B2_RobustGated per external cohort (strictly unlabeled target-site EO per cohort!)
    X_b2_ext = np.zeros_like(X_ap2_ext)
    ext_gate_diags: dict[str, dict[str, float]] = {}
    for ec in s7.EXT_COHORTS:
        em = c_ext == ec
        n_e = int(np.sum(em))
        X_inv_e_gated, ke, gd = compute_robust_ood_gate(
            X_inv_all, c_dev, W_eo_dev["patch64_cv"], X_inv_ext[em], W_eo_ext["patch64_cv"][em], base_kappa=1.5
        )
        ext_gate_diags[ec] = gd
        dM_e_b2 = s7.predict_ridge(m_eq_all, X_inv_e_gated).reshape(n_e, 16, 45)
        X_ap2_e_b2 = s7.synthesize_Aprime_2(X_eo_ext[em], leo_ext[em], M_eo_ext[em], dM_e_b2, kappa=ke)
        X_b2_ext[em] = s7.apply_deepfilternet(m_df_b1_all, X_ap2_e_b2, leo_ext[em], device)

    wave_ext = {
        "Baseline_A": X_baseA_ext,
        "Aprime_2_Full": X_ap2_ext,
        "Aprime_plus_B_DeepFilt": X_apB_ext,
        "B1_IDGate_DeepFilt": X_b1_ext,
        "B2_RobustGated": X_b2_ext,
    }
    W_ext_m: dict[str, dict[str, np.ndarray]] = {}
    Z_ext_m: dict[str, dict[str, np.ndarray]] = {}
    for mn in methods:
        W_ext_m[mn] = s7.extract_welch_and_morphology(wave_ext[mn], leo_ext)
        Z_ext_m[mn] = encode_all_5_fms(wave_ext[mn], leo_ext, *fm_args)

    ext_bb_data = {
        "welch_165d": (W_ec_dev["feat_165"], W_eo_dev["feat_165"], W_ec_ext["feat_165"], W_eo_ext["feat_165"], {mn: W_ext_m[mn]["feat_165"] for mn in methods}),
        "welch_si85d": (W_ec_dev["feat_si85"], W_eo_dev["feat_si85"], W_ec_ext["feat_si85"], W_eo_ext["feat_si85"], {mn: W_ext_m[mn]["feat_si85"] for mn in methods}),
        **{fm: (Z_ec_dev[fm], Z_eo_dev[fm], Z_ec_ext[fm], Z_eo_ext[fm], {mn: Z_ext_m[mn][fm] for mn in methods}) for fm in fm_names},
    }
    pooled_age_ext = {bb: {} for bb in backbones}
    for bb, (F_ec_s, F_eo_s, F_ec_e, F_eo_e, F_m_dict) in ext_bb_data.items():
        m_age = s7.fit_ridge_loco_cv(F_ec_s, age_dev, c_dev, equal_cohort=False)
        F_ms = F_eo_e + np.mean(F_ec_s - F_eo_s, axis=0)[None, :]
        pooled_age_ext[bb] = {
            "Oracle_EC": s7.predict_ridge(m_age, F_ec_e),
            "Direct_EO": s7.predict_ridge(m_age, F_eo_e),
            "Feat_MeanShift": s7.predict_ridge(m_age, F_ms),
            **{mn: s7.predict_ridge(m_age, F_m_dict[mn]) for mn in methods},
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
                **{mn: s7.morph_and_g1({k: v[em] for k, v in W_ext_m[mn].items()}, W_eo_e, W_ec_e) for mn in methods},
            },
            "id_g2": {
                "Direct_EO": {
                    "welch165": s7.id_retrieval(W_eo_e["feat_165"], W_ec_e["feat_165"]),
                    **{fm: s7.id_retrieval(Z_eo_ext[fm][em], Z_ec_ext[fm][em]) for fm in fm_names},
                },
                **{
                    mn: {
                        "welch165": s7.id_retrieval(W_ext_m[mn]["feat_165"][em], W_ec_e["feat_165"]),
                        **{fm: s7.id_retrieval(Z_ext_m[mn][fm][em], Z_ec_ext[fm][em]) for fm in fm_names},
                    }
                    for mn in methods
                },
            },
            "gate3": {bb: {ak: s7.eval_age(age_ext[em], pooled_age_ext[bb][ak][em], pooled_age_ext[bb]["Oracle_EC"][em]) for ak in age_arms} for bb in backbones},
        }
    print(f"Finished ONE-SHOT EXT5 Blind Test (N={N_ext}) in {time.time()-t_ext:.1f}s.", flush=True)

    # =========================================================================
    # SUMMARIES + 2,000-DRAW PAIRED BOOTSTRAP 95% CIs
    # =========================================================================
    def summarize_split(per_c: dict, pooled_age: dict, y_true: np.ndarray, cohs: list[str]) -> dict[str, Any]:
        macro_morph = {}
        for mn in ("Direct_EO", *methods):
            row = {
                "kurtosis": round(float(np.mean([per_c[c]["morph_g1"][mn]["kurtosis_mean"] for c in cohs])), 3),
                "patch64_cv": round(float(np.mean([per_c[c]["morph_g1"][mn]["patch64_cv_mean"] for c in cohs])), 3),
                "topo_r": round(float(np.nanmean([per_c[c]["morph_g1"][mn]["wholebrain_80d_topo_r"] for c in cohs])), 4),
                "med_rms_err": round(float(np.mean([per_c[c]["morph_g1"][mn]["uv_rms_rel_err_median"] for c in cohs])), 4),
            }
            for fm in fm_names:
                short = fm.replace("frozen_", "")
                row[f"id_{short}_t1"] = round(float(np.mean([per_c[c]["id_g2"][mn][fm]["top1"] for c in cohs])), 4)
                row[f"id_{short}_t5"] = round(float(np.mean([per_c[c]["id_g2"][mn][fm]["top5"] for c in cohs])), 4)
            macro_morph[mn] = row

        g3_sum = {}
        for bb in backbones:
            pa = pooled_age[bb]
            res = {ak: s7.eval_age(y_true, pa[ak], pa["Oracle_EC"]) for ak in age_arms}
            drop = res["Direct_EO"]["mae"] - res["Oracle_EC"]["mae"]
            for ak in ("Feat_MeanShift", *methods):
                res[ak]["pct_drop_recovered"] = round(float(100.0 * (res["Direct_EO"]["mae"] - res[ak]["mae"]) / drop), 1) if drop > 0.05 else None
            boot = {
                "B2_vs_DirectEO": s7.paired_boot_mae(y_true, pa["B2_RobustGated"], pa["Direct_EO"], n_boot),
                "B2_vs_FeatMS": s7.paired_boot_mae(y_true, pa["B2_RobustGated"], pa["Feat_MeanShift"], n_boot),
                "B2_vs_BaseA": s7.paired_boot_mae(y_true, pa["B2_RobustGated"], pa["Baseline_A"], n_boot),
                "B2_vs_Aprime2": s7.paired_boot_mae(y_true, pa["B2_RobustGated"], pa["Aprime_2_Full"], n_boot),
                "B2_vs_AprimeB": s7.paired_boot_mae(y_true, pa["B2_RobustGated"], pa["Aprime_plus_B_DeepFilt"], n_boot),
                "B2_vs_B1": s7.paired_boot_mae(y_true, pa["B2_RobustGated"], pa["B1_IDGate_DeepFilt"], n_boot),
                "B1_vs_DirectEO": s7.paired_boot_mae(y_true, pa["B1_IDGate_DeepFilt"], pa["Direct_EO"], n_boot),
                "B1_vs_FeatMS": s7.paired_boot_mae(y_true, pa["B1_IDGate_DeepFilt"], pa["Feat_MeanShift"], n_boot),
                "B1_vs_AprimeB": s7.paired_boot_mae(y_true, pa["B1_IDGate_DeepFilt"], pa["Aprime_plus_B_DeepFilt"], n_boot),
                "AprimeB_vs_DirectEO": s7.paired_boot_mae(y_true, pa["Aprime_plus_B_DeepFilt"], pa["Direct_EO"], n_boot),
                "AprimeB_vs_FeatMS": s7.paired_boot_mae(y_true, pa["Aprime_plus_B_DeepFilt"], pa["Feat_MeanShift"], n_boot),
            }
            g3_sum[bb] = {"pooled": res, "boot2000": boot}
        return {"morph_and_id_macro": macro_morph, "gate3": g3_sum}

    dev4_sum = summarize_split(per_cohort_dev, pooled_age_dev, age_dev, s7.DEV_COHORTS)
    ext5_sum = summarize_split(ext5_per_cohort, pooled_age_ext, age_ext, s7.EXT_COHORTS)

    out = {
        "protocol": "step9_unified_editor_5fm_validation_20261202",
        "smoke": bool(args.smoke),
        "threads": int(args.threads),
        "epochs_nn": int(epochs_nn),
        "n_boot": int(n_boot),
        "elapsed_sec": round(time.time() - t0, 2),
        "dev4_n": N_dev,
        "ext5_n": N_ext,
        "backbones": list(backbones),
        "methods": list(methods),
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

    for tag, sm in (("DEV4 LOCO", dev4_sum), ("EXT5 BLIND", ext5_sum)):
        print(f"\n================ {tag} ================", flush=True)
        for mn, mv in sm["morph_and_id_macro"].items():
            print(
                f"  {mn:24s}: kurt={mv['kurtosis']:5.2f} cv64={mv['patch64_cv']:.3f} | "
                f"ID T1: EEGPT={mv['id_eegpt_t1']*100:4.1f}% LaBraM={mv['id_labram_t1']*100:4.1f}% "
                f"BIOT={mv['id_biot_t1']*100:4.1f}% CBraMod={mv['id_cbramod_t1']*100:4.1f}% NRVQ={mv['id_neurorvq_t1']*100:4.1f}%",
                flush=True,
            )
        for bb in backbones:
            p = sm["gate3"][bb]["pooled"]
            b = sm["gate3"][bb]["boot2000"]
            def _fmt_rec(v):
                return f"{v:+.0f}%" if v is not None else "n/a"
            print(
                f"  Gate3 [{bb:15s}] EC={p['Oracle_EC']['mae']:.2f}({p['Oracle_EC']['r']:.3f}) | "
                f"EO={p['Direct_EO']['mae']:.2f}({p['Direct_EO']['r']:.3f}) | MS={p['Feat_MeanShift']['mae']:.2f}({_fmt_rec(p['Feat_MeanShift']['pct_drop_recovered'])}) | "
                f"BaseA={p['Baseline_A']['mae']:.2f} | A'2={p['Aprime_2_Full']['mae']:.2f} | A'+B={p['Aprime_plus_B_DeepFilt']['mae']:.2f}({_fmt_rec(p['Aprime_plus_B_DeepFilt']['pct_drop_recovered'])}) | "
                f"B1={p['B1_IDGate_DeepFilt']['mae']:.2f}({_fmt_rec(p['B1_IDGate_DeepFilt']['pct_drop_recovered'])}) | "
                f"B2={p['B2_RobustGated']['mae']:.2f}({p['B2_RobustGated']['r']:.3f},{_fmt_rec(p['B2_RobustGated']['pct_drop_recovered'])})",
                flush=True,
            )
            print(
                f"    Boot: B2_vs_EO={b['B2_vs_DirectEO']['delta_mae']:+.3f}{b['B2_vs_DirectEO']['ci95']} | "
                f"B2_vs_MS={b['B2_vs_FeatMS']['delta_mae']:+.3f}{b['B2_vs_FeatMS']['ci95']} | "
                f"B2_vs_A'B={b['B2_vs_AprimeB']['delta_mae']:+.3f}{b['B2_vs_AprimeB']['ci95']} | "
                f"B2_vs_B1={b['B2_vs_B1']['delta_mae']:+.3f}{b['B2_vs_B1']['ci95']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
