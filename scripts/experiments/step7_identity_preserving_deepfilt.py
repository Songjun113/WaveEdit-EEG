#!/usr/bin/env python3
"""Route 1 Step 7: Identity-Preserving Band-Selective EEG-DeepFilterNet (B1_IDGate & B2_TargetEONorm).

Targets the exact Step 6 defect:
  - In Step 6, unconstrained full-band L=5 complex DeepFilterNet (A'+B) fixed frozen-FM brain-age MAE
    (DEV4 EEGPT -1.31 yr vs A, EXT5 EEGPT -1.59 yr, EXT5 LaBraM -1.79 yr), but slightly attenuated
    individual non-Berger phase/envelope fingerprints (EXT5 EEGPT ID Top-1: 28.3% -> 23.5%; r: 0.660 -> 0.584).

Two 100% FM-Blind & Age-Blind Targeted Variants benchmarked fairly against Step 6 baselines
(Oracle_EC, Direct_EO, Feat_MeanShift, Aprime_2_Full, Aprime_plus_B_DeepFilt) on DEV4 LOCO (N=2,142)
and EXT5 One-Shot Locked Blind Test (N=260) across all 4 frozen backbones (welch_165d, welch_si85d,
frozen_eegpt, frozen_labram) with 2,000-draw paired Bootstrap 95% CI:

  1. B1_IDGate_DeepFilt (Strictly Zero-Shot):
     - Band-selective identity-initialized residual gate g_freq(c, f) in (0, 1) concentrating complex L=5
       Deep Filtering on Berger/ocular-blink bands (1..14 Hz) while preserving non-reactive high-freq phase.
     - Explicit individual-fingerprint physical losses (100% unsupervised w.r.t. FMs & age):
       (a) 16x16 cross-channel spatial correlation matrix preservation vs subject's own A'-2 input;
       (b) Non-alpha (>=15 Hz) frame-wise log-envelope & complex phase cosine preservation vs A'-2 input.
     - Mandatory differentiable STFT-consistency projection P_C.

  2. B2_IDGate_TargetEONorm (Unlabeled Target-Site EO Adaptation — Separate Control Arm):
     - Strictly uses ONLY unlabeled target-site EO waveforms (ZERO target EC, ZERO labels, ZERO FM access).
     - Adapts A'-2 short-window MAD/tanh compression scale kappa_site from unlabeled target-site EO kurtosis
       ratio + empirical-Bayes unlabeled target-EO mean centering of M_eo_inv before spectral shift prediction,
       then applies the exact same source-trained B1_IDGate_DeepFilt.

Hardware & Boundaries:
  - Pure CPU (OMP_NUM_THREADS=12, torch.set_num_threads(12), NEVER touches CUDA_VISIBLE_DEVICES).
  - Strictly READ-ONLY on /data0; zero access to sealed pools; 100% FM-blind & age-blind training.
"""

from __future__ import annotations

import argparse
from functools import partial
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from scipy import linalg, signal, stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
DEV4_NPZ = RES_DIR / "waveform_4cohort_sub8ep.npz"
EXT5_NPZ = RES_DIR / "waveform_5ext_sub8ep.npz"
OUT_JSON = RES_DIR / "step7_identity_preserving_deepfilt.json"

LABRAM_REPO_DIR = Path("${HOME}/projects/lookmdd/baselines/labram")
LABRAM_MODEL_PY = LABRAM_REPO_DIR / "modeling_finetune.py"
LABRAM_CKPT_PATH = LABRAM_REPO_DIR / "checkpoints/labram-base.pth"
EEGPT_AUTHOR_PY = Path("${WAVEEDIT_SHARED_ROOT}/cache/eegpt_author_contract/author_encoder.py")
EEGPT_WEIGHTS_PATH = Path("${WAVEEDIT_SHARED_ROOT}/checkpoint/pretrained/eegpt/model.safetensors")

CH16 = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8")
DEV_COHORTS = ("dortmund", "lemon", "ds007987", "tdbrain")
EXT_COHORTS = ("ds007615", "wang", "ds003490", "ds007176", "ds004902")
O1_O2_IDX = [8, 9]
POST_IDX = [6, 7, 8, 9, 14, 15]
FRONT_IDX = [0, 1, 2, 3, 10, 11]
BANDS = [("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma", 30.0, 45.0)]
SEED = 20261201
ALPHAS = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
FM_MAX_EP = 2

LABRAM_STANDARD_1020: Tuple[str, ...] = (
    "FP1", "FPZ", "FP2",
    "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "OZ", "O2", "O9", "CB1", "CB2",
    "IZ", "O10", "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2",
)
LABRAM_CH_TO_IDX: Dict[str, int] = {ch.upper(): idx + 1 for idx, ch in enumerate(LABRAM_STANDARD_1020)}


# ---------------------------------------------------------------------------
# Frozen Pretrained LaBraM & EEGPT Loaders + Inference (Pure Evaluation Only!)
# ---------------------------------------------------------------------------

def load_frozen_labram_ch16(device: torch.device) -> Tuple[nn.Module, List[int]]:
    if str(LABRAM_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(LABRAM_REPO_DIR))
    spec = importlib.util.spec_from_file_location("labram_ft_step7", str(LABRAM_MODEL_PY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["labram_ft_step7"] = mod
    spec.loader.exec_module(mod)
    model = mod.labram_base_patch200_200(
        pretrained=False, num_classes=0, use_mean_pooling=False,
        qkv_bias=False, use_abs_pos_emb=True, init_values=0.1,
    )
    ckpt = torch.load(str(LABRAM_CKPT_PATH), map_location="cpu", weights_only=False)
    state = {k[len("student."):]: v for k, v in ckpt["model"].items() if k.startswith("student.")}
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model, [0] + [LABRAM_CH_TO_IDX[c.upper()] for c in CH16]


def load_frozen_eegpt_ch16(device: torch.device) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    spec = importlib.util.spec_from_file_location("eegpt_author_step7", str(EEGPT_AUTHOR_PY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eegpt_author_step7"] = mod
    spec.loader.exec_module(mod)
    model = mod.EEGTransformer(
        img_size=(len(CH16), 1024), patch_size=64, patch_stride=64,
        embed_dim=512, embed_num=4, depth=8, num_heads=8, mlp_ratio=4.0,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )
    raw_sd = load_file(str(EEGPT_WEIGHTS_PATH))
    state = {k.removeprefix("target_encoder."): v for k, v in raw_sd.items() if k.startswith("target_encoder.")}
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    chan_ids = model.prepare_chan_ids(list(CH16)).to(device)
    eye800 = np.eye(800, dtype=np.float32)
    m_np = signal.resample_poly(eye800, up=32, down=25, axis=-1).astype(np.float32) * (1.0 / 1000.0)
    return model, chan_ids, torch.from_numpy(np.ascontiguousarray(m_np)).to(device)


@torch.inference_mode()
def encode_frozen_fms(
    X_ep: np.ndarray, lengths: np.ndarray,
    lb_model: nn.Module, lb_chans: List[int],
    ep_model: nn.Module, ep_cids: torch.Tensor, m_200_256: torch.Tensor,
    device: torch.device, max_ep: int = FM_MAX_EP, batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    N = X_ep.shape[0]
    flat_chunks, offsets = [], [0]
    for i in range(N):
        L = min(int(lengths[i]), max_ep)
        ep = X_ep[i, :L].astype(np.float32)
        ep = ep - np.mean(ep, axis=1, keepdims=True)
        flat_chunks.append(ep)
        offsets.append(offsets[-1] + L)
    X_flat = np.concatenate(flat_chunks, axis=0)
    M = X_flat.shape[0]
    lb_all = np.zeros((M, 200), dtype=np.float32)
    ep_all = np.zeros((M, 512), dtype=np.float32)
    for s in range(0, M, batch_size):
        sub = np.ascontiguousarray(X_flat[s : s + batch_size], dtype=np.float32)
        b = sub.shape[0]
        x16 = torch.from_numpy(sub).to(device)
        tok = lb_model.forward_features((x16 * 0.01).reshape(b, 16, 4, 200), input_chans=lb_chans, return_all_tokens=True)
        lb_all[s : s + b] = tok[:, 1:, :].mean(dim=1).float().cpu().numpy()
        ep_all[s : s + b] = ep_model(torch.matmul(x16, m_200_256), ep_cids).mean(dim=(1, 2)).float().cpu().numpy()
    Z_lb = np.array([np.mean(lb_all[offsets[i] : offsets[i + 1]], axis=0) for i in range(N)], dtype=np.float64)
    Z_ep = np.array([np.mean(ep_all[offsets[i] : offsets[i + 1]], axis=0) for i in range(N)], dtype=np.float64)
    return Z_ep, Z_lb


# ---------------------------------------------------------------------------
# External Welch + Time-Domain Morphology Extractor
# ---------------------------------------------------------------------------

def extract_welch_and_morphology(X_ep: np.ndarray, lengths: np.ndarray) -> dict[str, np.ndarray]:
    N = X_ep.shape[0]
    feat_165 = np.zeros((N, 165), dtype=np.float64)
    log_p_o1o2 = np.zeros(N, dtype=np.float64)
    iaf_hz = np.zeros(N, dtype=np.float64)
    uv_rms = np.zeros(N, dtype=np.float64)
    kurt_arr = np.zeros(N, dtype=np.float64)
    patch64_cv = np.zeros(N, dtype=np.float64)

    freqs, _ = signal.welch(np.zeros(800), fs=200.0, window="hann", nperseg=400, noverlap=200)
    df = float(freqs[1] - freqs[0])
    tot_m = (freqs >= 1.0) & (freqs <= 45.0)
    alp_m = (freqs >= 8.0) & (freqs <= 13.0)
    iaf_m = (freqs >= 7.0) & (freqs <= 14.0)
    iaf_freqs = freqs[iaf_m]
    band_masks = [(freqs >= f0) & (freqs <= f1) for _, f0, f1 in BANDS]

    for i in range(N):
        L = int(lengths[i])
        ep = X_ep[i, :L].astype(np.float64)
        ep = ep - np.mean(ep, axis=1, keepdims=True)
        uv_rms[i] = float(np.sqrt(np.mean(ep * ep)))
        kurt_arr[i] = float(np.median(stats.kurtosis(ep, axis=-1, fisher=True)))
        p64 = ep[:, :, :768].reshape(L, 16, 12, 64)
        p64_sd = np.std(p64, axis=-1)
        patch64_cv[i] = float(np.mean(np.std(p64_sd, axis=-1) / np.maximum(np.mean(p64_sd, axis=-1), 1e-6)))

        _, psd = signal.welch(ep, fs=200.0, window="hann", nperseg=400, noverlap=200, axis=-1)
        psd_mean = np.mean(psd, axis=0)
        band_pow = np.zeros((16, 5), dtype=np.float64)
        for bi, bm in enumerate(band_masks):
            band_pow[:, bi] = np.maximum(np.sum(psd_mean[:, bm], axis=-1) * df, 1e-12)
        tot_pow = np.maximum(np.sum(psd_mean[:, tot_m], axis=-1) * df, 1e-12)
        rel_pow = band_pow / tot_pow[:, None]
        log_band_pow = np.log10(band_pow)

        log_p_o1o2[i] = math.log10(max(float(np.mean(psd_mean[O1_O2_IDX][:, alp_m])), 1e-12))
        iaf_hz[i] = float(iaf_freqs[int(np.argmax(np.mean(psd_mean[O1_O2_IDX][:, iaf_m], axis=0)))])
        o1o2_lb = np.mean(log_band_pow[O1_O2_IDX], axis=0)
        feat_165[i] = np.concatenate([
            log_band_pow.ravel(), rel_pow.ravel(),
            np.array([
                float(np.mean(log_band_pow[POST_IDX, 2]) - np.mean(log_band_pow[FRONT_IDX, 2])),
                float(np.mean(log_band_pow[POST_IDX, 1]) - np.mean(log_band_pow[FRONT_IDX, 1])),
                float(o1o2_lb[2] - o1o2_lb[1]),
                float(o1o2_lb[2] - o1o2_lb[3]),
                iaf_hz[i],
            ], dtype=np.float64),
        ])

    return {
        "feat_165": feat_165,
        "feat_si85": feat_165[:, 80:165].copy(),
        "log80": feat_165[:, :80].copy(),
        "log_p_o1o2": log_p_o1o2,
        "iaf_hz": iaf_hz,
        "uv_rms": uv_rms,
        "kurtosis": kurt_arr,
        "patch64_cv": patch64_cv,
    }


def compute_mean_log_stft_45(X_ep: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    N = X_ep.shape[0]
    M = np.zeros((N, 16, 45), dtype=np.float32)
    for i in range(N):
        L = int(lengths[i])
        _, _, Zxx = signal.stft(X_ep[i, :L], fs=200.0, window="hann", nperseg=200, noverlap=150, axis=-1)
        M[i] = np.mean(np.log(np.abs(Zxx[:, :, 1:46, :]) + 1e-7), axis=(0, 3)).astype(np.float32)
    return M


# ---------------------------------------------------------------------------
# A'-2 Front-End (Zero-Shot & Unlabeled Target-EO Adaptive kappa_site)
# ---------------------------------------------------------------------------

def synthesize_zerofir(X_src: np.ndarray, lengths: np.ndarray, dM_hat: np.ndarray, numtaps: int = 129) -> np.ndarray:
    N, _, C, T = X_src.shape
    X_out = np.zeros_like(X_src, dtype=np.float32)
    dM_c = np.clip(dM_hat, -3.0, 3.0).astype(np.float64)
    f_grid = np.concatenate([[0.0], np.arange(1.0, 46.0), [47.0, 100.0]]) / 100.0
    for i in range(N):
        L = int(lengths[i])
        ep = X_src[i, :L].astype(np.float64)
        x_rec = np.zeros_like(ep)
        for c in range(C):
            g_half = np.concatenate([[1.0], np.sqrt(np.exp(dM_c[i, c])), [1.0, 1.0]])
            b = signal.firwin2(numtaps, f_grid, g_half, window="hann")
            x_rec[:, c, :] = signal.filtfilt(b, [1.0], ep[:, c, :], axis=-1, padlen=min(3 * numtaps, T - 1))
        x_rec = x_rec - np.mean(x_rec, axis=1, keepdims=True)
        X_out[i, :L] = x_rec.astype(np.float32)
    return X_out


def apply_short_window_compression(X_src: np.ndarray, lengths: np.ndarray, kappa: float = 1.5) -> np.ndarray:
    N, _, C, T = X_src.shape
    X_clean = np.zeros_like(X_src, dtype=np.float32)
    for i in range(N):
        L = int(lengths[i])
        ep = X_src[i, :L].astype(np.float64)
        _, _, Z64 = signal.stft(ep, fs=200.0, window="hann", nperseg=64, noverlap=48, axis=-1)
        mag = np.abs(Z64)
        phase = Z64 / np.maximum(mag, 1e-12)
        med = np.median(mag, axis=(0, 3), keepdims=True)
        mad = np.maximum(1.4826 * np.median(np.abs(mag - med), axis=(0, 3), keepdims=True), 1e-6)
        tau = kappa * mad
        mag_comp = med + tau * np.tanh((mag - med) / tau)
        _, x_c = signal.istft(mag_comp * phase, fs=200.0, window="hann", nperseg=64, noverlap=48, time_axis=-1, freq_axis=-2)
        x_c = x_c[:, :, :T]
        x_c = x_c - np.mean(x_c, axis=1, keepdims=True)
        X_clean[i, :L] = x_c.astype(np.float32)
    return X_clean


def synthesize_Aprime_2(X_eo: np.ndarray, lengths: np.ndarray, M_eo: np.ndarray, dM_eq_hat: np.ndarray, kappa: float = 1.5) -> np.ndarray:
    X_clean = apply_short_window_compression(X_eo, lengths, kappa=kappa)
    M_clean = compute_mean_log_stft_45(X_clean, lengths)
    dM_reanchor = (M_eo.astype(np.float64) + dM_eq_hat) - M_clean.astype(np.float64)
    return synthesize_zerofir(X_clean, lengths, dM_reanchor, numtaps=129)


def compute_unlabeled_target_eo_kappa(kurt_src_eo: np.ndarray, kurt_tgt_eo: np.ndarray, base_kappa: float = 1.5) -> float:
    """Strictly unlabeled target-site EO kurtosis ratio adaptation (zero target EC, zero labels, zero FM!)."""
    k_src = float(np.median(kurt_src_eo))
    k_tgt = float(np.median(kurt_tgt_eo))
    ratio = max(k_src, 0.3) / max(k_tgt, 0.3)
    return float(np.clip(base_kappa * ratio, 1.0, 2.5))


# ---------------------------------------------------------------------------
# Step 6 Unconstrained DeepFilterNet vs Step 7 Band-Selective IDGate DeepFilterNet
# ---------------------------------------------------------------------------

class EEGDeepFilterNet(nn.Module):
    """Unified DeepFilterNet supporting:
      - use_id_gate=False: exact Step 6 A'+B baseline (unconstrained full-band L=5 complex filter).
      - use_id_gate=True : Step 7 B1_IDGate_DeepFilt (learnable frequency-selective residual gate g_freq
                           initialized to focus complex filtering on 1..14 Hz Berger/blink bands while
                           preserving high-freq >=15 Hz individual phase fingerprints!).
    """
    def __init__(self, n_ch: int = 16, hidden: int = 32, n_taps: int = 5, use_id_gate: bool = False):
        super().__init__()
        self.n_ch = n_ch
        self.n_taps = n_taps
        self.pad_t = n_taps // 2
        self.use_id_gate = use_id_gate
        self.net = nn.Sequential(
            nn.Conv2d(2 * n_ch, hidden, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.gain_head = nn.Conv2d(hidden, n_ch, kernel_size=1)
        self.df_re_head = nn.Conv2d(hidden, n_ch * n_taps, kernel_size=1)
        self.df_im_head = nn.Conv2d(hidden, n_ch * n_taps, kernel_size=1)
        for h in (self.gain_head, self.df_re_head, self.df_im_head):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

        if use_id_gate:
            # 33 bins for n_fft=64 @ 200 Hz -> bin k = k * 3.125 Hz.
            # Bins 0..4 (0..12.5 Hz: delta/blink, theta, alpha) -> init gate ~0.85 (logit +1.7)
            # Bin 5 (15.6 Hz transition) -> init gate ~0.35 (logit -0.6)
            # Bins 6..32 (>=18.75 Hz beta/gamma fingerprint) -> init gate ~0.05 (logit -3.0)
            init_logits = torch.full((1, n_ch, 33, 1), -3.0)
            init_logits[:, :, 0:5, :] = 1.7
            init_logits[:, :, 5:6, :] = -0.6
            self.freq_gate_logit = nn.Parameter(init_logits)

        self.register_buffer("hann64", torch.hann_window(64))

    def forward(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T = x_in.shape
        S = torch.stft(x_in.reshape(B * C, T), n_fft=64, hop_length=16, window=self.hann64, return_complex=True)
        _, F_bins, T_f = S.shape
        S = S.reshape(B, C, F_bins, T_f)

        log_mag = torch.log(S.abs() + 1e-6)
        med_lm = torch.median(log_mag, dim=-1, keepdim=True).values
        feat = torch.cat([log_mag - log_mag.mean(dim=(2, 3), keepdim=True), log_mag - med_lm], dim=1)
        h = self.net(feat)

        dg = 0.5 * torch.tanh(self.gain_head(h))
        S_g = S * torch.exp(dg)

        w_re = 0.2 * torch.tanh(self.df_re_head(h)).reshape(B, C, self.n_taps, F_bins, T_f)
        w_im = 0.2 * torch.tanh(self.df_im_head(h)).reshape(B, C, self.n_taps, F_bins, T_f)

        S_re_pad = F.pad(S_g.real, (self.pad_t, self.pad_t), mode="constant", value=0.0)
        S_im_pad = F.pad(S_g.imag, (self.pad_t, self.pad_t), mode="constant", value=0.0)
        S_re_u = S_re_pad.unfold(-1, self.n_taps, 1).permute(0, 1, 4, 2, 3)
        S_im_u = S_im_pad.unfold(-1, self.n_taps, 1).permute(0, 1, 4, 2, 3)

        res_re = torch.sum(w_re * S_re_u - w_im * S_im_u, dim=2)
        res_im = torch.sum(w_re * S_im_u + w_im * S_re_u, dim=2)
        S_df = torch.complex(S_g.real + res_re, S_g.imag + res_im)

        if self.use_id_gate:
            g_f = torch.sigmoid(self.freq_gate_logit)  # (1, 16, 33, 1)
            S_hat = (1.0 - g_f) * S + g_f * S_df
        else:
            S_hat = S_df

        # Differentiable STFT-consistency projection P_C
        x_hat = torch.istft(S_hat.reshape(B * C, F_bins, T_f), n_fft=64, hop_length=16, window=self.hann64, length=T).reshape(B, C, T)
        x_hat = x_hat - x_hat.mean(dim=1, keepdim=True)
        S_cons = torch.stft(x_hat.reshape(B * C, T), n_fft=64, hop_length=16, window=self.hann64, return_complex=True).reshape(B, C, F_bins, T_f)
        return x_hat, S_hat, S_cons, S


def physical_loss_with_id_preservation(
    x_hat: torch.Tensor, x_in: torch.Tensor, x_ec: torch.Tensor,
    S_hat: torch.Tensor, S_cons: torch.Tensor, S_in: torch.Tensor,
    windows: Dict[int, torch.Tensor], use_id_loss: bool = False,
) -> torch.Tensor:
    """100% FM-blind & age-blind unpaired-time physical loss (+ individual fingerprint preservation when use_id_loss=True)."""
    B, C, T = x_hat.shape
    xh_f = x_hat.reshape(B * C, T)
    xe_f = x_ec.reshape(B * C, T)

    # 1. MR-STFT epoch-mean log-magnitude (0..45 Hz)
    loss_mr = 0.0
    for nfft, win in windows.items():
        hop = nfft // 4
        max_bin = int(round(45.0 * nfft / 200.0)) + 1
        mh = torch.stft(xh_f, n_fft=nfft, hop_length=hop, window=win, return_complex=True).abs()[:, 1:max_bin, :].mean(dim=-1)
        me = torch.stft(xe_f, n_fft=nfft, hop_length=hop, window=win, return_complex=True).abs()[:, 1:max_bin, :].mean(dim=-1)
        loss_mr = loss_mr + F.l1_loss(torch.log(mh + 1e-5), torch.log(me + 1e-5))
    loss_mr = loss_mr / len(windows)

    # 2. Excess kurtosis matching
    def _kurt(x: torch.Tensor) -> torch.Tensor:
        xc = x - x.mean(dim=-1, keepdim=True)
        v = (xc * xc).mean(dim=-1).clamp(min=1e-6)
        return (xc ** 4).mean(dim=-1) / (v * v) - 3.0

    loss_kurt = F.l1_loss(torch.clamp(_kurt(x_hat), -2.0, 15.0).mean(dim=-1), torch.clamp(_kurt(x_ec), -2.0, 15.0).mean(dim=-1))

    # 3. Inter-patch64 SD-CV matching
    def _patch64_cv(x: torch.Tensor) -> torch.Tensor:
        p = x[:, :, :768].reshape(B, C, 12, 64)
        sd = torch.sqrt(p.var(dim=-1, unbiased=False) + 1e-6)
        return (sd.std(dim=-1, unbiased=False) / sd.mean(dim=-1).clamp(min=1e-4)).mean(dim=-1)

    loss_cv = F.l1_loss(_patch64_cv(x_hat), _patch64_cv(x_ec))

    # 4. Channel log-RMS matching
    rms_h = torch.sqrt((x_hat * x_hat).mean(dim=-1) + 1e-6)
    rms_e = torch.sqrt((x_ec * x_ec).mean(dim=-1) + 1e-6)
    loss_rms = F.l1_loss(torch.log(rms_h), torch.log(rms_e))

    # 5. STFT consistency P_C
    loss_cons = torch.mean(torch.abs(S_hat - S_cons) ** 2) / (torch.mean(torch.abs(S_hat) ** 2).detach() + 1e-6)

    total = loss_mr + 0.15 * loss_kurt + 0.5 * loss_cv + 0.5 * loss_rms + 0.1 * loss_cons

    if use_id_loss:
        # (a) Cross-channel 16x16 spatial correlation matrix preservation vs subject's own A'-2 input
        def _corr16(x: torch.Tensor) -> torch.Tensor:
            xc = x - x.mean(dim=-1, keepdim=True)
            xn = xc / torch.sqrt((xc * xc).sum(dim=-1, keepdim=True) + 1e-6)
            return torch.bmm(xn, xn.transpose(1, 2))  # (B, 16, 16)

        loss_cov = F.l1_loss(_corr16(x_hat), _corr16(x_in))

        # (b) Non-alpha high-frequency (>=15.6 Hz, bins 5..15 of n_fft=64) envelope & complex phase preservation
        Sh_hi = S_cons[:, :, 5:16, :]
        Si_hi = S_in[:, :, 5:16, :]
        loss_hi_env = F.l1_loss(torch.log(Sh_hi.abs() + 1e-5), torch.log(Si_hi.abs() + 1e-5))
        cos_phase = (Sh_hi.real * Si_hi.real + Sh_hi.imag * Si_hi.imag) / (Sh_hi.abs() * Si_hi.abs() + 1e-6)
        loss_hi_phase = torch.mean(1.0 - cos_phase)

        total = total + 0.20 * loss_cov + 0.15 * loss_hi_env + 0.15 * loss_hi_phase

    return total


def train_deepfilternet(
    X_ap_src: np.ndarray, X_ec_src: np.ndarray, c_src: np.ndarray,
    device: torch.device, use_id_gate: bool, epochs: int = 20,
) -> nn.Module:
    torch.manual_seed(SEED + (177 if use_id_gate else 77))
    rng = np.random.default_rng(SEED + (177 if use_id_gate else 77))
    tr_idx, va_idx = [], []
    for sc in sorted(set(c_src.tolist())):
        idx = np.where(c_src == sc)[0]
        perm = rng.permutation(idx)
        n_va = max(2, int(0.15 * len(idx)))
        va_idx.extend(perm[:n_va].tolist())
        tr_idx.extend(perm[n_va:].tolist())
    tr_idx = np.array(tr_idx, dtype=int)
    va_idx = np.array(va_idx, dtype=int)

    X_tr_in = torch.tensor(X_ap_src[tr_idx, 0], dtype=torch.float32, device=device)
    X_tr_ec = torch.tensor(X_ec_src[tr_idx, 0], dtype=torch.float32, device=device)
    X_va_in = torch.tensor(X_ap_src[va_idx, 0], dtype=torch.float32, device=device)
    X_va_ec = torch.tensor(X_ec_src[va_idx, 0], dtype=torch.float32, device=device)

    windows = {w: torch.hann_window(w, device=device) for w in (64, 128, 256)}
    model = EEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5, use_id_gate=use_id_gate).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.eval()
    with torch.no_grad():
        xh_v, sh_v, sc_v, si_v = model(X_va_in)
        best_val = float(physical_loss_with_id_preservation(xh_v, X_va_in, X_va_ec, sh_v, sc_v, si_v, windows, use_id_loss=use_id_gate).item())
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    bs = 64
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), bs):
            b_idx = perm[s : s + bs]
            xh, sh, sc, si = model(X_tr_in[b_idx])
            loss = physical_loss_with_id_preservation(xh, X_tr_in[b_idx], X_tr_ec[b_idx], sh, sc, si, windows, use_id_loss=use_id_gate)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            xh_v, sh_v, sc_v, si_v = model(X_va_in)
            vl = float(physical_loss_with_id_preservation(xh_v, X_va_in, X_va_ec, sh_v, sc_v, si_v, windows, use_id_loss=use_id_gate).item())
            if vl < best_val:
                best_val = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


@torch.no_grad()
def apply_deepfilternet(model: nn.Module, X_ap_tgt: np.ndarray, len_eo_tgt: np.ndarray, device: torch.device) -> np.ndarray:
    N_t = X_ap_tgt.shape[0]
    X_out = np.zeros_like(X_ap_tgt, dtype=np.float32)
    for i in range(0, N_t, 32):
        j = min(N_t, i + 32)
        chunks, offs = [], [0]
        for k in range(i, j):
            L = int(len_eo_tgt[k])
            chunks.append(X_ap_tgt[k, :L])
            offs.append(offs[-1] + L)
        xb = torch.tensor(np.concatenate(chunks, axis=0), dtype=torch.float32, device=device)
        xh, _, _, _ = model(xb)
        xh_np = xh.cpu().numpy()
        for idx_local, k in enumerate(range(i, j)):
            L = int(len_eo_tgt[k])
            X_out[k, :L] = xh_np[offs[idx_local] : offs[idx_local + 1]]
    return X_out


# ---------------------------------------------------------------------------
# Fast Exact Multi-Output Ridge & Evaluation Helpers
# ---------------------------------------------------------------------------

def _ridge_fit_many(X: np.ndarray, Y: np.ndarray, alphas: tuple[float, ...], sw: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    if sw is None:
        mu_x, mu_y = np.mean(X, axis=0), np.mean(Y, axis=0)
        Xc, Yc = X - mu_x, Y - mu_y
    else:
        w = sw / np.sum(sw)
        mu_x = np.sum(X * w[:, None], axis=0)
        mu_y = np.sum(Y * (w[:, None] if Y.ndim == 2 else w), axis=0)
        sqw = np.sqrt(w * len(w))[:, None]
        Xc = (X - mu_x) * sqw
        Yc = (Y - mu_y) * (sqw if Y.ndim == 2 else sqw[:, 0])
    n, d = Xc.shape
    if n >= d:
        G = Xc.T @ Xc
        evals, V = linalg.eigh(0.5 * (G + G.T))
        evals = np.maximum(evals, 0.0)
        VtXtY = V.T @ (Xc.T @ Yc)
        Ws = [V @ ((1.0 / (evals + a)) * VtXtY if VtXtY.ndim == 1 else (1.0 / (evals + a))[:, None] * VtXtY) for a in alphas]
    else:
        U, s, Vt = linalg.svd(Xc, full_matrices=False)
        UtY = U.T @ Yc
        s2 = s * s
        Ws = [Vt.T @ ((s / (s2 + a)) * UtY if UtY.ndim == 1 else (s / (s2 + a))[:, None] * UtY) for a in alphas]
    return mu_x, mu_y, Ws


def fit_ridge_loco_cv(X: np.ndarray, Y: np.ndarray, cohorts: np.ndarray, equal_cohort: bool = False) -> dict[str, Any]:
    uniq_c = sorted(set(cohorts.tolist()))
    folds = []
    for vc in uniq_c:
        tr, va = cohorts != vc, cohorts == vc
        mu, sd = np.mean(X[tr], axis=0), np.maximum(np.std(X[tr], axis=0), 1e-6)
        sw_tr = None
        if equal_cohort:
            cnt = {c: int(np.sum(cohorts[tr] == c)) for c in uniq_c if c != vc}
            sw_tr = np.array([1.0 / (len(cnt) * cnt[c]) for c in cohorts[tr]], dtype=np.float64)
        mux, muy, Ws = _ridge_fit_many((X[tr] - mu) / sd, Y[tr], ALPHAS, sw=sw_tr)
        folds.append(((X[va] - mu) / sd, Y[va], mux, muy, Ws))
    best_idx, best_mse = 0, float("inf")
    for i in range(len(ALPHAS)):
        sc = float(np.mean([float(np.mean((muy + (Xva - mux) @ Ws[i] - Yva) ** 2)) for Xva, Yva, mux, muy, Ws in folds]))
        if sc < best_mse:
            best_mse, best_idx = sc, i
    mu_s, sd_s = np.mean(X, axis=0), np.maximum(np.std(X, axis=0), 1e-6)
    sw_all = None
    if equal_cohort:
        cnt = {c: int(np.sum(cohorts == c)) for c in uniq_c}
        sw_all = np.array([1.0 / (len(cnt) * cnt[c]) for c in cohorts], dtype=np.float64)
    mux, muy, Ws_full = _ridge_fit_many((X - mu_s) / sd_s, Y, (ALPHAS[best_idx],), sw=sw_all)
    return {"alpha": float(ALPHAS[best_idx]), "mu_s": mu_s, "sd_s": sd_s, "mu_x": mux, "mu_y": muy, "W": Ws_full[0]}


def predict_ridge(m: dict[str, Any], X_new: np.ndarray) -> np.ndarray:
    return m["mu_y"] + ((X_new - m["mu_s"]) / m["sd_s"] - m["mu_x"]) @ m["W"]


def id_retrieval(Q_feat: np.ndarray, G_feat: np.ndarray) -> dict[str, float]:
    mu, sd = np.mean(G_feat, axis=0), np.maximum(np.std(G_feat, axis=0), 1e-6)
    Q = (Q_feat - mu) / sd
    G = (G_feat - mu) / sd
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    order = np.argsort(-(Qn @ Gn.T), axis=1)
    N = len(Q_feat)
    k5 = min(5, N)
    return {"top1": round(float(np.mean(order[:, 0] == np.arange(N))), 4), "top5": round(float(np.mean([i in order[i, :k5] for i in range(N)])), 4)}


def eval_age(y_true: np.ndarray, y_pred: np.ndarray, pred_ec: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(np.mean(np.abs(y_pred - y_true))), 4),
        "r": round(float(stats.pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-10 else 0.0, 4),
        "signed_shift_vs_ec": round(float(np.mean(y_pred - pred_ec)), 4),
    }


def paired_boot_mae(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000) -> dict[str, Any]:
    diff = np.abs(pa - y_true) - np.abs(pb - y_true)
    rng = np.random.default_rng(SEED + 999)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    bd = np.mean(diff[idx], axis=1)
    return {"delta_mae": round(float(np.mean(diff)), 4), "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)]}


def morph_and_g1(W_hat: dict[str, np.ndarray], W_eo: dict[str, np.ndarray], W_ec: dict[str, np.ndarray]) -> dict[str, Any]:
    rms_rel = np.abs(W_hat["uv_rms"] - W_ec["uv_rms"]) / np.maximum(W_ec["uv_rms"], 1e-6)
    return {
        "kurtosis_mean": round(float(np.mean(W_hat["kurtosis"])), 4),
        "patch64_cv_mean": round(float(np.mean(W_hat["patch64_cv"])), 4),
        "o1o2_dir_acc": round(float(np.mean(W_hat["log_p_o1o2"] > W_eo["log_p_o1o2"])), 4),
        "wholebrain_80d_topo_r": round(float(stats.pearsonr(np.mean(W_hat["log80"] - W_eo["log80"], axis=0), np.mean(W_ec["log80"] - W_eo["log80"], axis=0))[0]), 4),
        "uv_rms_rel_err_median": round(float(np.median(rms_rel)), 4),
        "iaf_mae_hz": round(float(np.mean(np.abs(W_hat["iaf_hz"] - W_ec["iaf_hz"]))), 4),
    }


def subset_for_smoke(cohorts: np.ndarray, max_per_cohort: int = 20) -> np.ndarray:
    keep = []
    for c in sorted(set(cohorts.tolist())):
        idx = np.where(cohorts == c)[0][:max_per_cohort]
        keep.extend(idx.tolist())
    return np.array(sorted(keep), dtype=int)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test on <=20 subjects per cohort (epochs=4)")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(12)
    device = torch.device("cpu")
    epochs_nn = 4 if args.smoke else 20
    n_boot = 200 if args.smoke else 2000
    print(f"Step 7 (ID-Preserving DeepFilterNet) running on pure CPU (threads=12, smoke={args.smoke}, epochs={epochs_nn})", flush=True)

    d4 = np.load(DEV4_NPZ, allow_pickle=True)
    e5 = np.load(EXT5_NPZ, allow_pickle=True)

    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)

    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        kd = subset_for_smoke(c_dev, 20)
        ke = subset_for_smoke(c_ext, 12)
        c_dev, age_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], age_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], age_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    N_dev, N_ext = len(age_dev), len(age_ext)

    lb_model, lb_chans = load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = load_frozen_eegpt_ch16(device)

    t1 = time.time()
    M_ec_dev = compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)

    M_ec_ext = compute_mean_log_stft_45(X_ec_ext, lec_ext)
    M_eo_ext = compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)

    W_ec_dev = extract_welch_and_morphology(X_ec_dev, lec_dev)
    W_eo_dev = extract_welch_and_morphology(X_eo_dev, leo_dev)
    W_ec_ext = extract_welch_and_morphology(X_ec_ext, lec_ext)
    W_eo_ext = extract_welch_and_morphology(X_eo_ext, leo_ext)

    Z_ep_ec_dev, Z_lb_ec_dev = encode_frozen_fms(X_ec_dev, lec_dev, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    Z_ep_eo_dev, Z_lb_eo_dev = encode_frozen_fms(X_eo_dev, leo_dev, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    Z_ep_ec_ext, Z_lb_ec_ext = encode_frozen_fms(X_ec_ext, lec_ext, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    Z_ep_eo_ext, Z_lb_eo_ext = encode_frozen_fms(X_eo_ext, leo_ext, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    print(f"Precomputed STFT + Welch + Frozen FMs (dev={N_dev}, ext={N_ext}) in {time.time()-t1:.1f}s.", flush=True)

    methods = ("Aprime_2_Full", "Aprime_plus_B_DeepFilt", "B1_IDGate_DeepFilt", "B2_IDGate_TargetEONorm")
    age_arms = ("Oracle_EC", "Direct_EO", "Feat_MeanShift", *methods)
    backbones = ("welch_165d", "welch_si85d", "frozen_eegpt", "frozen_labram")

    pooled_age_dev = {bb: {a: np.zeros(N_dev, dtype=np.float64) for a in age_arms} for bb in backbones}
    per_cohort_dev: dict[str, Any] = {}

    # =========================================================================
    # PART A: STRICT 4-COHORT DEV LOCO
    # =========================================================================
    for tgt_c in DEV_COHORTS:
        tc = time.time()
        src_m, tgt_m = c_dev != tgt_c, c_dev == tgt_c
        c_src = c_dev[src_m]
        n_t = int(np.sum(tgt_m))

        X_inv_s = M_eo_inv_dev[src_m].reshape(-1, 720).astype(np.float64)
        X_inv_t = M_eo_inv_dev[tgt_m].reshape(-1, 720).astype(np.float64)
        Y_dm_s = dM_dev[src_m].reshape(-1, 720)
        m_eq = fit_ridge_loco_cv(X_inv_s, Y_dm_s, c_src, equal_cohort=True)
        dM_eq_t = predict_ridge(m_eq, X_inv_t).reshape(n_t, 16, 45)
        dM_eq_s = predict_ridge(m_eq, X_inv_s).reshape(int(np.sum(src_m)), 16, 45)

        # A'-2 zero-shot (source + target)
        X_ap2_s = synthesize_Aprime_2(X_eo_dev[src_m], leo_dev[src_m], M_eo_dev[src_m], dM_eq_s, kappa=1.5)
        X_ap2_t = synthesize_Aprime_2(X_eo_dev[tgt_m], leo_dev[tgt_m], M_eo_dev[tgt_m], dM_eq_t, kappa=1.5)

        # Train Step 6 A'+B (unconstrained) and Step 7 B1_IDGate (band-selective + ID preservation), 100% FM/age-blind!
        m_df_base = train_deepfilternet(X_ap2_s, X_ec_dev[src_m], c_src, device, use_id_gate=False, epochs=epochs_nn)
        m_df_b1 = train_deepfilternet(X_ap2_s, X_ec_dev[src_m], c_src, device, use_id_gate=True, epochs=epochs_nn)

        X_apB_t = apply_deepfilternet(m_df_base, X_ap2_t, leo_dev[tgt_m], device)
        X_b1_t = apply_deepfilternet(m_df_b1, X_ap2_t, leo_dev[tgt_m], device)

        # B2_IDGate_TargetEONorm: unlabeled target-site EO adaptive kappa + EB target-EO centering of M_eo_inv
        kappa_t = compute_unlabeled_target_eo_kappa(W_eo_dev["kurtosis"][src_m], W_eo_dev["kurtosis"][tgt_m], base_kappa=1.5)
        rho_eb = 30.0 / (30.0 + float(n_t))
        mu_src_inv = np.mean(X_inv_s, axis=0)
        mu_tgt_inv = np.mean(X_inv_t, axis=0)
        X_inv_t_eb = X_inv_t - (1.0 - rho_eb) * (mu_tgt_inv - mu_src_inv)[None, :]
        dM_eq_t_b2 = predict_ridge(m_eq, X_inv_t_eb).reshape(n_t, 16, 45)
        X_ap2_t_b2 = synthesize_Aprime_2(X_eo_dev[tgt_m], leo_dev[tgt_m], M_eo_dev[tgt_m], dM_eq_t_b2, kappa=kappa_t)
        X_b2_t = apply_deepfilternet(m_df_b1, X_ap2_t_b2, leo_dev[tgt_m], device)

        wave_map = {
            "Aprime_2_Full": X_ap2_t,
            "Aprime_plus_B_DeepFilt": X_apB_t,
            "B1_IDGate_DeepFilt": X_b1_t,
            "B2_IDGate_TargetEONorm": X_b2_t,
        }
        W_ec_t = {k: v[tgt_m] for k, v in W_ec_dev.items()}
        W_eo_t = {k: v[tgt_m] for k, v in W_eo_dev.items()}

        W_m, Z_ep_m, Z_lb_m = {}, {}, {}
        morph_out = {"Oracle_EC": {"kurtosis_mean": round(float(np.mean(W_ec_t["kurtosis"])), 4), "patch64_cv_mean": round(float(np.mean(W_ec_t["patch64_cv"])), 4)}, "Direct_EO": morph_and_g1(W_eo_t, W_eo_t, W_ec_t)}
        id_out = {"Direct_EO": {"welch165": id_retrieval(W_eo_t["feat_165"], W_ec_t["feat_165"]), "eegpt": id_retrieval(Z_ep_eo_dev[tgt_m], Z_ep_ec_dev[tgt_m]), "labram": id_retrieval(Z_lb_eo_dev[tgt_m], Z_lb_ec_dev[tgt_m])}}
        for mn in methods:
            W_m[mn] = extract_welch_and_morphology(wave_map[mn], leo_dev[tgt_m])
            Z_ep_m[mn], Z_lb_m[mn] = encode_frozen_fms(wave_map[mn], leo_dev[tgt_m], lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
            morph_out[mn] = morph_and_g1(W_m[mn], W_eo_t, W_ec_t)
            id_out[mn] = {
                "welch165": id_retrieval(W_m[mn]["feat_165"], W_ec_t["feat_165"]),
                "eegpt": id_retrieval(Z_ep_m[mn], Z_ep_ec_dev[tgt_m]),
                "labram": id_retrieval(Z_lb_m[mn], Z_lb_ec_dev[tgt_m]),
            }

        bb_data = {
            "welch_165d": (W_ec_dev["feat_165"][src_m], W_eo_dev["feat_165"][src_m], W_ec_t["feat_165"], W_eo_t["feat_165"], {mn: W_m[mn]["feat_165"] for mn in methods}),
            "welch_si85d": (W_ec_dev["feat_si85"][src_m], W_eo_dev["feat_si85"][src_m], W_ec_t["feat_si85"], W_eo_t["feat_si85"], {mn: W_m[mn]["feat_si85"] for mn in methods}),
            "frozen_eegpt": (Z_ep_ec_dev[src_m], Z_ep_eo_dev[src_m], Z_ep_ec_dev[tgt_m], Z_ep_eo_dev[tgt_m], Z_ep_m),
            "frozen_labram": (Z_lb_ec_dev[src_m], Z_lb_eo_dev[src_m], Z_lb_ec_dev[tgt_m], Z_lb_eo_dev[tgt_m], Z_lb_m),
        }
        g3_c = {}
        for bb, (F_ec_s, F_eo_s, F_ec_t, F_eo_t, F_m_dict) in bb_data.items():
            m_age = fit_ridge_loco_cv(F_ec_s, age_dev[src_m], c_src, equal_cohort=False)
            F_ms = F_eo_t + np.mean(F_ec_s - F_eo_s, axis=0)[None, :]
            preds = {"Oracle_EC": predict_ridge(m_age, F_ec_t), "Direct_EO": predict_ridge(m_age, F_eo_t), "Feat_MeanShift": predict_ridge(m_age, F_ms)}
            for mn in methods:
                preds[mn] = predict_ridge(m_age, F_m_dict[mn])
            for ak, pv in preds.items():
                pooled_age_dev[bb][ak][tgt_m] = pv
            g3_c[bb] = {ak: eval_age(age_dev[tgt_m], pv, preds["Oracle_EC"]) for ak, pv in preds.items()}

        # Log learned gate values in B1 (alpha/blink bins 0..4 vs high-freq bins 6..15)
        g_vals = torch.sigmoid(m_df_b1.freq_gate_logit).detach().cpu().numpy()
        per_cohort_dev[tgt_c] = {
            "n": n_t, "elapsed_sec": round(time.time() - tc, 2),
            "b2_kappa_tgt": round(kappa_t, 3),
            "b1_gate_low_0_12hz": round(float(np.mean(g_vals[:, :, 0:5, :])), 3),
            "b1_gate_high_18_47hz": round(float(np.mean(g_vals[:, :, 6:16, :])), 3),
            "morph_g1": morph_out, "id_g2": id_out, "gate3": g3_c,
        }
        print(
            f"  [DEV4 {tgt_c:8s} n={n_t:4d}, {per_cohort_dev[tgt_c]['elapsed_sec']}s, k_B2={kappa_t:.2f}] "
            f"EEGPT ID T1: A'2={id_out['Aprime_2_Full']['eegpt']['top1']*100:.1f}% A'+B={id_out['Aprime_plus_B_DeepFilt']['eegpt']['top1']*100:.1f}% B1={id_out['B1_IDGate_DeepFilt']['eegpt']['top1']*100:.1f}% B2={id_out['B2_IDGate_TargetEONorm']['eegpt']['top1']*100:.1f}% | "
            f"EEGPT MAE: EC={g3_c['frozen_eegpt']['Oracle_EC']['mae']:.2f} EO={g3_c['frozen_eegpt']['Direct_EO']['mae']:.2f} A'+B={g3_c['frozen_eegpt']['Aprime_plus_B_DeepFilt']['mae']:.2f} B1={g3_c['frozen_eegpt']['B1_IDGate_DeepFilt']['mae']:.2f} B2={g3_c['frozen_eegpt']['B2_IDGate_TargetEONorm']['mae']:.2f}",
            flush=True,
        )

    # =========================================================================
    # PART B: ONE-SHOT LOCKED BLIND TEST ON EXT5
    # =========================================================================
    t_ext = time.time()
    X_inv_all = M_eo_inv_dev.reshape(-1, 720).astype(np.float64)
    X_inv_ext = M_eo_inv_ext.reshape(-1, 720).astype(np.float64)
    m_eq_all = fit_ridge_loco_cv(X_inv_all, dM_dev.reshape(-1, 720), c_dev, equal_cohort=True)
    dM_eq_all = predict_ridge(m_eq_all, X_inv_all).reshape(N_dev, 16, 45)
    dM_eq_ext = predict_ridge(m_eq_all, X_inv_ext).reshape(N_ext, 16, 45)

    X_ap2_all = synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_eq_all, kappa=1.5)
    X_ap2_ext = synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_eq_ext, kappa=1.5)

    m_df_base_all = train_deepfilternet(X_ap2_all, X_ec_dev, c_dev, device, use_id_gate=False, epochs=epochs_nn)
    m_df_b1_all = train_deepfilternet(X_ap2_all, X_ec_dev, c_dev, device, use_id_gate=True, epochs=epochs_nn)

    X_apB_ext = apply_deepfilternet(m_df_base_all, X_ap2_ext, leo_ext, device)
    X_b1_ext = apply_deepfilternet(m_df_b1_all, X_ap2_ext, leo_ext, device)

    # B2 per external cohort (strictly unlabeled target-site EO per cohort!)
    X_b2_ext = np.zeros_like(X_ap2_ext)
    ext_kappas = {}
    mu_src_all = np.mean(X_inv_all, axis=0)
    for ec in EXT_COHORTS:
        em = c_ext == ec
        n_e = int(np.sum(em))
        ke = compute_unlabeled_target_eo_kappa(W_eo_dev["kurtosis"], W_eo_ext["kurtosis"][em], base_kappa=1.5)
        ext_kappas[ec] = round(ke, 3)
        rho_e = 30.0 / (30.0 + float(n_e))
        X_inv_e_eb = X_inv_ext[em] - (1.0 - rho_e) * (np.mean(X_inv_ext[em], axis=0) - mu_src_all)[None, :]
        dM_e_b2 = predict_ridge(m_eq_all, X_inv_e_eb).reshape(n_e, 16, 45)
        X_ap2_e_b2 = synthesize_Aprime_2(X_eo_ext[em], leo_ext[em], M_eo_ext[em], dM_e_b2, kappa=ke)
        X_b2_ext[em] = apply_deepfilternet(m_df_b1_all, X_ap2_e_b2, leo_ext[em], device)

    wave_ext = {"Aprime_2_Full": X_ap2_ext, "Aprime_plus_B_DeepFilt": X_apB_ext, "B1_IDGate_DeepFilt": X_b1_ext, "B2_IDGate_TargetEONorm": X_b2_ext}
    W_ext_m, Z_ep_ext_m, Z_lb_ext_m = {}, {}, {}
    for mn in methods:
        W_ext_m[mn] = extract_welch_and_morphology(wave_ext[mn], leo_ext)
        Z_ep_ext_m[mn], Z_lb_ext_m[mn] = encode_frozen_fms(wave_ext[mn], leo_ext, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)

    ext_bb_data = {
        "welch_165d": (W_ec_dev["feat_165"], W_eo_dev["feat_165"], W_ec_ext["feat_165"], W_eo_ext["feat_165"], {mn: W_ext_m[mn]["feat_165"] for mn in methods}),
        "welch_si85d": (W_ec_dev["feat_si85"], W_eo_dev["feat_si85"], W_ec_ext["feat_si85"], W_eo_ext["feat_si85"], {mn: W_ext_m[mn]["feat_si85"] for mn in methods}),
        "frozen_eegpt": (Z_ep_ec_dev, Z_ep_eo_dev, Z_ep_ec_ext, Z_ep_eo_ext, Z_ep_ext_m),
        "frozen_labram": (Z_lb_ec_dev, Z_lb_eo_dev, Z_lb_ec_ext, Z_lb_eo_ext, Z_lb_ext_m),
    }
    pooled_age_ext = {bb: {} for bb in backbones}
    for bb, (F_ec_s, F_eo_s, F_ec_e, F_eo_e, F_m_dict) in ext_bb_data.items():
        m_age = fit_ridge_loco_cv(F_ec_s, age_dev, c_dev, equal_cohort=False)
        F_ms = F_eo_e + np.mean(F_ec_s - F_eo_s, axis=0)[None, :]
        pooled_age_ext[bb] = {"Oracle_EC": predict_ridge(m_age, F_ec_e), "Direct_EO": predict_ridge(m_age, F_eo_e), "Feat_MeanShift": predict_ridge(m_age, F_ms)}
        for mn in methods:
            pooled_age_ext[bb][mn] = predict_ridge(m_age, F_m_dict[mn])

    ext5_per_cohort = {}
    for ec in EXT_COHORTS:
        em = c_ext == ec
        W_ec_e = {k: v[em] for k, v in W_ec_ext.items()}
        W_eo_e = {k: v[em] for k, v in W_eo_ext.items()}
        ext5_per_cohort[ec] = {
            "n": int(np.sum(em)), "b2_kappa_tgt": ext_kappas[ec],
            "morph_g1": {
                "Oracle_EC": {"kurtosis_mean": round(float(np.mean(W_ec_e["kurtosis"])), 4), "patch64_cv_mean": round(float(np.mean(W_ec_e["patch64_cv"])), 4)},
                "Direct_EO": morph_and_g1(W_eo_e, W_eo_e, W_ec_e),
                **{mn: morph_and_g1({k: v[em] for k, v in W_ext_m[mn].items()}, W_eo_e, W_ec_e) for mn in methods},
            },
            "id_g2": {
                "Direct_EO": {"eegpt": id_retrieval(Z_ep_eo_ext[em], Z_ep_ec_ext[em]), "labram": id_retrieval(Z_lb_eo_ext[em], Z_lb_ec_ext[em])},
                **{mn: {"eegpt": id_retrieval(Z_ep_ext_m[mn][em], Z_ep_ec_ext[em]), "labram": id_retrieval(Z_lb_ext_m[mn][em], Z_lb_ec_ext[em])} for mn in methods},
            },
            "gate3": {bb: {ak: eval_age(age_ext[em], pooled_age_ext[bb][ak][em], pooled_age_ext[bb]["Oracle_EC"][em]) for ak in age_arms} for bb in backbones},
        }
    print(f"Finished ONE-SHOT EXT5 Blind Test (N={N_ext}) in {time.time()-t_ext:.1f}s.", flush=True)

    # =========================================================================
    # SUMMARIES + 2,000-DRAW PAIRED BOOTSTRAP
    # =========================================================================
    def summarize_g3(ages_arr: np.ndarray, pdict: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
        out = {}
        for bb in backbones:
            p_ec = pdict[bb]["Oracle_EC"]
            pl = {ak: eval_age(ages_arr, pdict[bb][ak], p_ec) for ak in age_arms}
            drop = pl["Direct_EO"]["mae"] - pl["Oracle_EC"]["mae"]
            for ak in ("Feat_MeanShift", *methods):
                pl[ak]["pct_drop_recovered"] = round(100.0 * (pl["Direct_EO"]["mae"] - pl[ak]["mae"]) / max(1e-6, drop), 1)
            boot = {
                "B1_vs_AprimeB": paired_boot_mae(ages_arr, pdict[bb]["B1_IDGate_DeepFilt"], pdict[bb]["Aprime_plus_B_DeepFilt"], n_boot),
                "B1_vs_Aprime2": paired_boot_mae(ages_arr, pdict[bb]["B1_IDGate_DeepFilt"], pdict[bb]["Aprime_2_Full"], n_boot),
                "B1_vs_DirectEO": paired_boot_mae(ages_arr, pdict[bb]["B1_IDGate_DeepFilt"], pdict[bb]["Direct_EO"], n_boot),
                "B1_vs_FeatMeanShift": paired_boot_mae(ages_arr, pdict[bb]["B1_IDGate_DeepFilt"], pdict[bb]["Feat_MeanShift"], n_boot),
                "B2_vs_B1": paired_boot_mae(ages_arr, pdict[bb]["B2_IDGate_TargetEONorm"], pdict[bb]["B1_IDGate_DeepFilt"], n_boot),
                "B2_vs_DirectEO": paired_boot_mae(ages_arr, pdict[bb]["B2_IDGate_TargetEONorm"], pdict[bb]["Direct_EO"], n_boot),
                "B2_vs_FeatMeanShift": paired_boot_mae(ages_arr, pdict[bb]["B2_IDGate_TargetEONorm"], pdict[bb]["Feat_MeanShift"], n_boot),
            }
            out[bb] = {"pooled": pl, "boot2000": boot}
        return out

    def macro_mi(per_c: dict[str, Any], cs: Sequence[str]) -> dict[str, Any]:
        out = {}
        for ak in ("Direct_EO", *methods):
            out[ak] = {
                "kurtosis": round(float(np.mean([per_c[c]["morph_g1"][ak]["kurtosis_mean"] for c in cs])), 3),
                "patch64_cv": round(float(np.mean([per_c[c]["morph_g1"][ak]["patch64_cv_mean"] for c in cs])), 3),
                "topo_r": round(float(np.mean([per_c[c]["morph_g1"][ak]["wholebrain_80d_topo_r"] for c in cs])), 4),
                "med_rms_err": round(float(np.mean([per_c[c]["morph_g1"][ak]["uv_rms_rel_err_median"] for c in cs])), 4),
                "id_eegpt_t1": round(float(np.mean([per_c[c]["id_g2"][ak]["eegpt"]["top1"] for c in cs])), 4),
                "id_eegpt_t5": round(float(np.mean([per_c[c]["id_g2"][ak]["eegpt"]["top5"] for c in cs])), 4),
                "id_labram_t1": round(float(np.mean([per_c[c]["id_g2"][ak]["labram"]["top1"] for c in cs])), 4),
            }
        return out

    dev4_g3 = summarize_g3(age_dev, pooled_age_dev)
    ext5_g3 = summarize_g3(age_ext, pooled_age_ext)
    dev4_mi = macro_mi(per_cohort_dev, DEV_COHORTS)
    ext5_mi = macro_mi(ext5_per_cohort, EXT_COHORTS)

    res = {
        "protocol": "step7_identity_preserving_deepfilt_20261202",
        "smoke": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "dev4_n": int(N_dev), "ext5_n": int(N_ext),
        "dev4_summary": {"morph_and_id_macro": dev4_mi, "gate3": dev4_g3},
        "ext5_summary": {"morph_and_id_macro": ext5_mi, "gate3": ext5_g3},
        "dev4_per_cohort": per_cohort_dev,
        "ext5_per_cohort": ext5_per_cohort,
    }
    if not args.smoke:
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== STEP 7 DONE (smoke={args.smoke}) in {res['elapsed_sec']}s ===")
    for tag, mi, g3 in [("DEV4 LOCO", dev4_mi, dev4_g3), ("EXT5 BLIND", ext5_mi, ext5_g3)]:
        print(f"\n================ {tag} ================")
        for ak in ("Direct_EO", *methods):
            v = mi[ak]
            print(f"  {ak:24s}: kurt={v['kurtosis']:.2f} cv64={v['patch64_cv']:.3f} topo={v['topo_r']:.3f} medRMS={v['med_rms_err']:.3f} | EEGPT_ID={v['id_eegpt_t1']*100:.1f}%/{v['id_eegpt_t5']*100:.1f}% LaBraM_ID={v['id_labram_t1']*100:.1f}%")
        for bb in backbones:
            pl = g3[bb]["pooled"]
            bt = g3[bb]["boot2000"]
            print(f"  Gate3 [{bb:13s}] MAE (r, rec%): "
                  f"EC={pl['Oracle_EC']['mae']:.2f}({pl['Oracle_EC']['r']:.3f}) | EO={pl['Direct_EO']['mae']:.2f}({pl['Direct_EO']['r']:.3f}) | "
                  f"MS={pl['Feat_MeanShift']['mae']:.2f}({pl['Feat_MeanShift']['pct_drop_recovered']:+.0f}%) | "
                  f"A'2={pl['Aprime_2_Full']['mae']:.2f}({pl['Aprime_2_Full']['r']:.3f},{pl['Aprime_2_Full']['pct_drop_recovered']:+.0f}%) | "
                  f"A'+B={pl['Aprime_plus_B_DeepFilt']['mae']:.2f}({pl['Aprime_plus_B_DeepFilt']['r']:.3f},{pl['Aprime_plus_B_DeepFilt']['pct_drop_recovered']:+.0f}%) | "
                  f"B1={pl['B1_IDGate_DeepFilt']['mae']:.2f}({pl['B1_IDGate_DeepFilt']['r']:.3f},{pl['B1_IDGate_DeepFilt']['pct_drop_recovered']:+.0f}%) | "
                  f"B2={pl['B2_IDGate_TargetEONorm']['mae']:.2f}({pl['B2_IDGate_TargetEONorm']['r']:.3f},{pl['B2_IDGate_TargetEONorm']['pct_drop_recovered']:+.0f}%)")
            print(f"    Boot: B1_vs_A'B={bt['B1_vs_AprimeB']['delta_mae']:+.3f}{bt['B1_vs_AprimeB']['ci95']} | "
                  f"B1_vs_EO={bt['B1_vs_DirectEO']['delta_mae']:+.3f}{bt['B1_vs_DirectEO']['ci95']} | "
                  f"B1_vs_MS={bt['B1_vs_FeatMeanShift']['delta_mae']:+.3f}{bt['B1_vs_FeatMeanShift']['ci95']} | "
                  f"B2_vs_B1={bt['B2_vs_B1']['delta_mae']:+.3f}{bt['B2_vs_B1']['ci95']} | "
                  f"B2_vs_MS={bt['B2_vs_FeatMeanShift']['delta_mae']:+.3f}{bt['B2_vs_FeatMeanShift']['ci95']}")


if __name__ == "__main__":
    main()
