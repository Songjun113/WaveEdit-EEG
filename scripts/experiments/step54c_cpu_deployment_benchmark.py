#!/usr/bin/env python3
"""
Step 54C: Exact Pure-CPU Outpatient Deployment Efficiency, Footprint & Fidelity Benchmark.

Measures real, end-to-end single-patient pure-CPU deployment metrics (ZERO GPU) on:
  - 32-second clinical segment (8 x 4 s epochs, 16 ch, 200 Hz)
  - 5-minute full outpatient recording (75 x 4 s epochs, 16 ch, 200 Hz)
under 1-thread and 4-thread CPU caps (simulating a routine outpatient clinic desktop).

Benchmarks:
  1. M4 Pathology-Safe Router (spectral + non-alpha ocular-EMG conjoint window detector)
  2. WaveEdit-v4 Single-Direction Full (M1 ocular + Ridge + ResMLP + ResCalib + 8-step Bandsplit Flow + ScaleEquivariant DFN)
  3. WaveEdit-v4 Single-Direction NoFlow Fast Mode (M1 + Ridge + ResMLP + ResCalib + DFN)
  4. WaveEdit-v4 Phys-Only DSP Mode (M1 + Ridge + ZeroFIR)
  5. End-to-End Outpatient Pipeline: M4 Detect + WaveEdit-v4 Full (and NoFlow) + Soft-DtE blending
  6. Prototype Unified 4-State Conditional WaveEdit-MultiState (gated additive low-rank Stage 1 + FiLM ScaleEquivariant DFN)
  7. Generative Waveform Competitors from locked checkpoint: 1D CycleGAN, VQ-VAE, Standalone STFT-CFM (8-step & 20-step)
  8. Reference parameter counts of the 5 frozen EEG foundation models (LaBraM, EEGPT, BIOT, CBraMod, NeuroRVQ)

Strictly read-only on /data0 and locked checkpoints (SHA-256 asserted before & after).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tracemalloc
import warnings
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V3_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
OUT_JSON = RES_DIR / "step54c_cpu_deployment_benchmark.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step15_full8ep_modulation_upgrade as s15
import step24_xyz_stage1_sota_audit as s24
import step24d2_waveedit_v3_pareto_audit as d2
import step24b_qc_equivariant_check as q_eq
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step49_p01_p03_p11_mechanistic_clinical_audit as s49

EXPECTED_LOCKED_SHA256 = {
    "v4_dev4": "c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199",
    "router_dev4": "b110d6c9cb65d8597a443d68e79e6ac5cc9a38969d57a995d1c7ef72d475c7f7",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _count_nn_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def _serialized_bytes(obj: Any) -> int:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return int(buf.tell())


def _state_dict_fp16(sd: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out[k] = v.half().cpu()
        elif isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating):
            out[k] = torch.from_numpy(v.astype(np.float16))
        else:
            out[k] = v
    return out


def _ridge_deploy_dict(m_ridge: Dict[str, Any]) -> Tuple[int, Dict[str, torch.Tensor]]:
    tensors: Dict[str, torch.Tensor] = {}
    n_p = 0
    for k, v in m_ridge.items():
        if isinstance(v, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(v.astype(np.float32)))
            tensors[k] = t
            n_p += int(t.numel())
        elif isinstance(v, torch.Tensor):
            t = v.detach().float().cpu()
            tensors[k] = t
            n_p += int(t.numel())
    return n_p, tensors


def _sklearn_clf_params(clf: Any) -> int:
    n = 0
    for attr in ("coef_", "intercept_"):
        arr = getattr(clf, attr, None)
        if arr is not None:
            n += int(np.asarray(arr).size)
    return n


class FiLMScaleEquivariantWaveEdit(nn.Module):
    """Unified 4-state FiLM-conditioned scale-equivariant time-frequency waveform refiner (exact f(c*x|d)=c*f(x|d))."""
    def __init__(self, n_ch: int = 16, hidden: int = 32, n_taps: int = 5, cond_dim: int = 4):
        super().__init__()
        self.n_ch = n_ch
        self.hidden = hidden
        self.n_taps = n_taps
        self.cond_dim = cond_dim
        self.core = s15.MultiScaleEEGDeepFilterNet(n_ch=n_ch, hidden=hidden, n_taps=n_taps)
        # Zero-init FiLM adapters so d=0 yields exact identity residual when combined with zero_mask!
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )
        self.film_heads = nn.ModuleList([nn.Linear(32, 2 * hidden) for _ in range(3)])
        self.gate_delta = nn.Linear(32, n_ch * 33)
        for h in list(self.film_heads) + [self.gate_delta]:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, x_in: torch.Tensor, d_cond: torch.Tensor) -> torch.Tensor:
        # d_cond: (B, cond_dim)
        if torch.all(d_cond == 0):
            return x_in
        rms = torch.sqrt(x_in.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6).clamp(min=1e-3)
        xn = x_in / rms
        B, C, T = xn.shape
        x_flat = xn.reshape(B * C, T)
        S = torch.stft(x_flat, n_fft=64, hop_length=16, win_length=64, window=self.core.hann_win, return_complex=True)
        _, Fb, Tf = S.shape
        S = S.reshape(B, C, Fb, Tf)
        log_mag = torch.log(torch.abs(S) + 1e-4)
        ang = torch.angle(S)
        feat = torch.cat([log_mag, torch.cos(ang)], dim=1)
        h = self.core.stem(feat)
        ce = self.cond_mlp(d_cond)
        for blk, fh in zip(self.core.blocks, self.film_heads):
            gb = fh(ce).unsqueeze(-1).unsqueeze(-1)
            gam, bet = gb[:, : self.hidden], gb[:, self.hidden :]
            h = blk(h * (1.0 + 0.25 * torch.tanh(gam)) + 0.25 * bet)
        gain = torch.exp(torch.clamp(self.core.gain_head(h), -1.2, 1.2))
        df_re = self.core.df_re_head(h).reshape(B, C, self.n_taps, Fb, Tf)
        df_im = self.core.df_im_head(h).reshape(B, C, self.n_taps, Fb, Tf)
        S_pad = F.pad(S, (self.core.pad_t, self.core.pad_t))
        S_re_acc = S.real * gain
        S_im_acc = S.imag * gain
        for k in range(self.n_taps):
            Sk = S_pad[:, :, :, k : k + Tf]
            S_re_acc = S_re_acc + df_re[:, :, k] * Sk.real - df_im[:, :, k] * Sk.imag
            S_im_acc = S_im_acc + df_re[:, :, k] * Sk.imag + df_im[:, :, k] * Sk.real
        S_raw = torch.complex(S_re_acc, S_im_acc)
        gd = self.gate_delta(ce).reshape(B, C, Fb, 1)
        g_freq = torch.sigmoid(self.core.freq_gate_logits + gd)
        S_out = S + g_freq * (S_raw - S)
        # Gate by indicator (||d|| > 0) for exact d=0 identity
        active = (d_cond.abs().sum(dim=1) > 0).float().view(B, 1, 1, 1)
        S_out = S + active * (S_out - S)
        xh = torch.istft(S_out.reshape(B * C, Fb, Tf), n_fft=64, hop_length=16, win_length=64, window=self.core.hann_win, length=T)
        xh = xh.reshape(B, C, T)
        xh = xh - xh.mean(dim=1, keepdims=True)
        return xh * rms


def _time_fn(fn, n_warmup: int, n_runs: int) -> Dict[str, float]:
    for _ in range(n_warmup):
        _ = fn()
    times_ms: List[float] = []
    tracemalloc.start()
    tracemalloc.reset_peak()
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "python_peak_alloc_mb": round(float(peak_bytes) / (1024.0 * 1024.0), 2),
    }


def _apply_soft_dte_single_patient(
    x_in_1: np.ndarray,
    L_in: int,
    router_dev4: Dict[str, Any],
    edit_fn,
) -> np.ndarray:
    """True end-to-end single-patient outpatient pipeline: CAR -> M4 window detection -> edit -> M3 margin blend."""
    xc = s24.apply_car(x_in_1, np.array([L_in], dtype=int))
    det_b = router_dev4["det_bundle"]
    oc_b = (router_dev4["mu_ocular"], router_dev4["sd_ocular"], router_dev4["clf_ocular"])
    gmode = str(router_dev4["selected_gate_mode"])
    p_low = float(router_dev4["selected_p_low"])
    gamma = float(router_dev4["selected_gamma"])
    _, _, p_m4 = s49._score_windows_m4(xc[0, :L_in], det_b, oc_b, gmode)
    w = np.clip((p_m4 - p_low) / max(1.0 - p_low, 1e-6), 0.0, 1.0) ** gamma
    if float(np.max(w)) <= 1e-6:
        return xc
    x_ed = edit_fn(xc, np.array([L_in], dtype=int))
    out = xc.copy()
    out[0, :L_in] = (1.0 - w[:, None, None]) * xc[0, :L_in] + w[:, None, None] * x_ed[0, :L_in]
    out[0, :L_in] = out[0, :L_in] - out[0, :L_in].mean(axis=1, keepdims=True)
    return out


def _synth_eo2ec_v4_noflow(
    X_eo_tgt: np.ndarray, leo_tgt: np.ndarray, bundle_v4: Dict[str, Any], device: torch.device
) -> np.ndarray:
    cfg = bundle_v4["config"]
    N = X_eo_tgt.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo_tgt, leo_tgt)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    M_eo_inv = M_eo_inv_3d.reshape(N, 720)
    dM_r = s7.predict_ridge(bundle_v4["m_r_tr"], M_eo_inv).reshape(N, 16, 45)
    dM_m = d2.predict_resmlp_1hz(bundle_v4["resmlp_fwd"], bundle_v4["mu_x_fwd"], bundle_v4["sd_x_fwd"], M_eo_inv_3d, dM_r, device)
    dM_m_cal, _ = s42.apply_spectral_reserve_calib(dM_m, X_eo_tgt, leo_tgt, M_eo, bundle_v4["res_cal_fwd"])
    X_mlp = s42.synthesize_Aprime_2_m1(X_eo_tgt, leo_tgt, M_eo, dM_m_cal, cfg)
    return q_eq.apply_waveedit_equiv(bundle_v4["m_we"], X_mlp, leo_tgt, device)


def _synth_eo2ec_v4_phys_only(
    X_eo_tgt: np.ndarray, leo_tgt: np.ndarray, bundle_v4: Dict[str, Any]
) -> np.ndarray:
    cfg = bundle_v4["config"]
    N = X_eo_tgt.shape[0]
    M_eo = s7.compute_mean_log_stft_45(X_eo_tgt, leo_tgt)
    M_eo_inv = (M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)).reshape(N, 720)
    dM_r = s7.predict_ridge(bundle_v4["m_r_tr"], M_eo_inv).reshape(N, 16, 45)
    return s42.synthesize_Aprime_2_m1(X_eo_tgt, leo_tgt, M_eo, dM_r, cfg)


def run_thread_worker(n_threads: int, n_warmup: int, n_runs: int) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)
    torch.set_num_threads(n_threads)
    device = torch.device("cpu")

    p_v4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_v3 = CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt"
    p_rt = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    b_v4 = s42.load_waveedit_v4_checkpoint(p_v4, device)
    b_v3 = s24e.load_waveedit_v3_checkpoint(p_v3, device)
    rt = torch.load(p_rt, map_location="cpu", weights_only=False)

    # Real EXT5 EO sample tiled to exact 8 epochs (32 s) and 75 epochs (5 min)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    x_sample = z5["X_eo_sub8"][0:1, :8].astype(np.float32)  # (1, 8, 16, 800)
    x_32s = s24.apply_car(x_sample.copy(), np.array([8], dtype=int))
    x_5min = np.concatenate([x_32s] * 10, axis=1)[:, :75].copy()  # (1, 75, 16, 800)
    x_5min = s24.apply_car(x_5min, np.array([75], dtype=int))

    # Build lightweight MultiState prototype (same architecture as Step 54A: rank-16 per axis + shared rank-32 + FiLM DFN)
    rng = np.random.default_rng(20261214)
    ms_mu = rng.normal(0, 0.05, size=(4, 720)).astype(np.float32)
    ms_W_shared = rng.normal(0, 0.01, size=(720, 32)).astype(np.float32)
    ms_V_shared = rng.normal(0, 0.01, size=(32, 720)).astype(np.float32)
    ms_U = rng.normal(0, 0.01, size=(4, 720, 16)).astype(np.float32)
    ms_V = rng.normal(0, 0.01, size=(4, 16, 720)).astype(np.float32)
    ms_a = np.ones(4, dtype=np.float32) * 0.5
    ms_dfn = FiLMScaleEquivariantWaveEdit(16, 32, 5, cond_dim=4).eval()

    @torch.no_grad()
    def _run_multistate(x_in: np.ndarray, L_in: int, d_vec: np.ndarray) -> np.ndarray:
        xc = s24.apply_car(x_in, np.array([L_in], dtype=int))
        M = s7.compute_mean_log_stft_45(xc, np.array([L_in], dtype=int)).astype(np.float32)
        Z = (M - M.mean(axis=(1, 2), keepdims=True)).reshape(1, 720)
        shared_z = (Z @ ms_W_shared) @ ms_V_shared
        dM = np.zeros((1, 720), dtype=np.float32)
        for k in range(4):
            if d_vec[k] != 0.0:
                dM += d_vec[k] * (ms_mu[k : k + 1] + ms_a[k] * shared_z + (Z @ ms_U[k]) @ ms_V[k])
        if d_vec[0] > 0:
            x_stage1 = s42.synthesize_Aprime_2_m1(xc, np.array([L_in], dtype=int), M, dM.reshape(1, 16, 45), b_v4["config"])
        else:
            x_stage1 = s24.apply_car(s7.synthesize_zerofir(xc, np.array([L_in], dtype=int), dM.reshape(1, 16, 45), numtaps=129), np.array([L_in], dtype=int))
        xt = torch.from_numpy(x_stage1[0, :L_in]).float()
        dc = torch.from_numpy(np.repeat(d_vec[None, :], L_in, axis=0)).float()
        y = ms_dfn(xt, dc).numpy()
        out = np.zeros_like(xc)
        out[0, :L_in] = y
        return out

    @torch.no_grad()
    def _run_cyclegan(x_in: np.ndarray, L_in: int) -> np.ndarray:
        xt = torch.from_numpy(x_in[0, :L_in] / max(b_v3["gan_scale"], 1e-6)).float()
        y = b_v3["G_eo2ec"](xt).numpy() * b_v3["gan_scale"]
        return y

    @torch.no_grad()
    def _run_vqvae(x_in: np.ndarray, L_in: int) -> np.ndarray:
        xt = torch.from_numpy(x_in[0, :L_in] / max(b_v3["vq_scale"], 1e-6)).float()
        ts = torch.ones(len(xt), dtype=torch.long)
        out = b_v3["vq_model"](xt, ts)
        return out[0].numpy() * b_v3["vq_scale"]

    @torch.no_grad()
    def _run_standalone_cfm(x_in: np.ndarray, L_in: int, n_steps: int) -> np.ndarray:
        return s24.apply_standalone_stft_cfm(b_v3["m_scfm_fwd"], x_in, np.array([L_in], dtype=int), device, n_steps=n_steps)

    # Also verify FP16/BF16 CPU execution fidelity for WaveEdit neural modules
    fp16_audit: Dict[str, Any] = {}
    with torch.no_grad():
        x_test = torch.from_numpy(x_32s[0, :8]).float()
        y_fp32 = b_v4["m_we"](x_test)[0]
        try:
            m_half = q_eq.ScaleEquivariantWaveEdit(16, 32, 5).eval().half()
            m_half.load_state_dict({k: v.half() if v.is_floating_point() else v for k, v in b_v4["m_we"].state_dict().items()})
            y_fp16 = m_half(x_test.half())[0].float()
            fp16_audit["dfn_cpu_fp16_native_supported"] = True
            fp16_audit["dfn_fp16_max_abs_diff_uV"] = round(float(torch.max(torch.abs(y_fp32 - y_fp16)).item()), 5)
        except Exception as e:
            fp16_audit["dfn_cpu_fp16_native_supported"] = False
            fp16_audit["dfn_cpu_fp16_error"] = str(e)[:180]
        # Storage-only FP16 -> runtime FP32 upcast fidelity
        sd_h = {k: (v.half().float() if v.is_floating_point() else v) for k, v in b_v4["m_we"].state_dict().items()}
        m_up = q_eq.ScaleEquivariantWaveEdit(16, 32, 5).eval()
        m_up.load_state_dict(sd_h)
        y_up = m_up(x_test)[0]
        fp16_audit["dfn_fp16_storage_fp32_compute_max_abs_diff_uV"] = round(float(torch.max(torch.abs(y_fp32 - y_up)).item()), 6)
        fp16_audit["dfn_fp16_storage_fp32_compute_rel_l2"] = round(float(torch.norm(y_fp32 - y_up) / (torch.norm(y_fp32) + 1e-8)), 6)

    timings: Dict[str, Any] = {}
    for dur_tag, x_buf, L_buf in (("32s_8ep", x_32s, 8), ("5min_75ep", x_5min, 75)):
        L_arr = np.array([L_buf], dtype=int)
        timings[dur_tag] = {
            "n_epochs_4s": L_buf,
            "duration_sec": L_buf * 4,
            "M4_Router_Only": _time_fn(
                lambda: s49._score_windows_m4(x_buf[0, :L_buf], rt["det_bundle"], (rt["mu_ocular"], rt["sd_ocular"], rt["clf_ocular"]), str(rt["selected_gate_mode"])),
                n_warmup, n_runs,
            ),
            "WaveEdit_v4_PhysOnly_ZeroFIR": _time_fn(lambda: _synth_eo2ec_v4_phys_only(x_buf, L_arr, b_v4), n_warmup, n_runs),
            "WaveEdit_v4_NoFlow_Fast": _time_fn(lambda: _synth_eo2ec_v4_noflow(x_buf, L_arr, b_v4, device), n_warmup, n_runs),
            "WaveEdit_v4_Full": _time_fn(lambda: s42.synth_eo2ec_v4(x_buf, L_arr, b_v4, device)["WaveEdit_v4_ZS"], n_warmup, n_runs),
            "E2E_M4_plus_WaveEdit_v4_NoFlow": _time_fn(
                lambda: _apply_soft_dte_single_patient(x_buf, L_buf, rt, lambda xx, ll: _synth_eo2ec_v4_noflow(xx, ll, b_v4, device)),
                n_warmup, n_runs,
            ),
            "E2E_M4_plus_WaveEdit_v4_Full": _time_fn(
                lambda: _apply_soft_dte_single_patient(x_buf, L_buf, rt, lambda xx, ll: s42.synth_eo2ec_v4(xx, ll, b_v4, device)["WaveEdit_v4_ZS"]),
                n_warmup, n_runs,
            ),
            "WaveEdit_MultiState_4Axis_OracleCond": _time_fn(
                lambda: _run_multistate(x_buf, L_buf, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                n_warmup, n_runs,
            ),
            "WaveEdit_MultiState_Compound_2Axis": _time_fn(
                lambda: _run_multistate(x_buf, L_buf, np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)),
                n_warmup, n_runs,
            ),
            "Competitor_1D_CycleGAN": _time_fn(lambda: _run_cyclegan(x_buf, L_buf), n_warmup, n_runs),
            "Competitor_VQ_VAE": _time_fn(lambda: _run_vqvae(x_buf, L_buf), n_warmup, n_runs),
            "Competitor_Standalone_CFM_8step": _time_fn(lambda: _run_standalone_cfm(x_buf, L_buf, 8), n_warmup, n_runs),
            "Competitor_Standalone_CFM_20step": _time_fn(lambda: _run_standalone_cfm(x_buf, L_buf, 20), n_warmup, max(5, n_runs // 3)),
        }

    return {"n_threads": n_threads, "fp16_audit": fp16_audit, "timings": timings}


def collect_footprint_inventory() -> Dict[str, Any]:
    device = torch.device("cpu")
    p_v4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_v3 = CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt"
    p_rt = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    b_v4 = s42.load_waveedit_v4_checkpoint(p_v4, device)
    b_v3 = s24e.load_waveedit_v3_checkpoint(p_v3, device)
    rt = torch.load(p_rt, map_location="cpu", weights_only=False)

    n_ridge_fwd, sd_ridge_fwd = _ridge_deploy_dict(b_v4["m_r_tr"])
    n_ridge_rev, sd_ridge_rev = _ridge_deploy_dict(b_v4["m_rev_tr"])
    n_resmlp_fwd = _count_nn_params(b_v4["resmlp_fwd"])
    n_resmlp_rev = _count_nn_params(b_v4["resmlp_rev"])
    n_flow_fwd = _count_nn_params(b_v4["m_flow_fwd"])
    n_dfn_fwd = _count_nn_params(b_v4["m_we"])
    n_dfn_rev = _count_nn_params(b_v4["m_rev"])

    # Deploy-only serialized bundles (excluding training arrays & competitors)
    deploy_v4_fwd_full = {
        "ridge": sd_ridge_fwd,
        "resmlp": b_v4["resmlp_fwd"].state_dict(),
        "mu_x": torch.from_numpy(b_v4["mu_x_fwd"].astype(np.float32)),
        "sd_x": torch.from_numpy(b_v4["sd_x_fwd"].astype(np.float32)),
        "flow": b_v4["m_flow_fwd"].state_dict(),
        "dfn": b_v4["m_we"].state_dict(),
    }
    deploy_v4_fwd_noflow = {k: v for k, v in deploy_v4_fwd_full.items() if k != "flow"}
    deploy_v4_bidir = {
        "fwd": deploy_v4_fwd_full,
        "rev_ridge": sd_ridge_rev,
        "rev_resmlp": b_v4["resmlp_rev"].state_dict(),
        "rev_dfn": b_v4["m_rev"].state_dict(),
    }

    # Unified 4-state low-rank Stage-1 + FiLM DFN footprint
    ms_dfn = FiLMScaleEquivariantWaveEdit(16, 32, 5, cond_dim=4)
    n_ms_dfn = _count_nn_params(ms_dfn)
    # 4 axes: mu(4x720) + shared rank-32 (2x720x32) + 4x rank-16 (4x2x720x16) + 4 gates
    n_ms_stage1 = 4 * 720 + 2 * 720 * 32 + 4 * 2 * 720 * 16 + 4
    deploy_ms = {
        "stage1_mu": torch.zeros(4, 720, dtype=torch.float32),
        "stage1_shared_u": torch.zeros(720, 32, dtype=torch.float32),
        "stage1_shared_v": torch.zeros(32, 720, dtype=torch.float32),
        "stage1_axis_u": torch.zeros(4, 720, 16, dtype=torch.float32),
        "stage1_axis_v": torch.zeros(4, 16, 720, dtype=torch.float32),
        "stage1_gates": torch.zeros(4, dtype=torch.float32),
        "film_dfn": ms_dfn.state_dict(),
    }

    # Router params
    det_clf = rt["det_bundle"][0] if isinstance(rt["det_bundle"], (list, tuple)) else rt["det_bundle"].get("clf")
    n_rt_params = _sklearn_clf_params(rt["clf_ocular"]) + (_sklearn_clf_params(det_clf) if det_clf is not None else 0)

    def _mb(b: int) -> float:
        return round(float(b) / (1024.0 * 1024.0), 3)

    def _fp16_bytes(d: Dict[str, Any]) -> int:
        flat: Dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, dict):
                flat[k] = _state_dict_fp16(v)
            elif isinstance(v, torch.Tensor) and v.is_floating_point():
                flat[k] = v.half().cpu()
            else:
                flat[k] = v
        return _serialized_bytes(flat)

    # Frozen FM parameter counts (reference scale)
    fm_params = {}
    try:
        lb_m, _ = s7.load_frozen_labram_ch16(device)
        fm_params["LaBraM"] = _count_nn_params(lb_m)
        del lb_m
        ep_m, _, _ = s7.load_frozen_eegpt_ch16(device)
        fm_params["EEGPT"] = _count_nn_params(ep_m)
        del ep_m
        biot_m = s9.load_frozen_biot(device)
        fm_params["BIOT"] = _count_nn_params(biot_m)
        del biot_m
        cb_m = s9.load_frozen_cbramod(device)
        fm_params["CBraMod"] = _count_nn_params(cb_m)
        del cb_m
        nrvq_dec, _ = s9.load_frozen_neurorvq(device)
        fm_params["NeuroRVQ"] = _count_nn_params(nrvq_dec)
        del nrvq_dec
    except Exception as e:
        fm_params["error"] = str(e)[:200]

    return {
        "locked_ckpt_disk_bytes": {
            "waveedit_v4_dev4_locked_pt_mb": _mb(p_v4.stat().st_size),
            "note_bundle_contains_competitors_and_dev_buffers": True,
            "pathology_safe_router_dev4_locked_pt_kb": round(p_rt.stat().st_size / 1024.0, 2),
        },
        "waveedit_v4_per_module_single_dir_fwd": {
            "ridge_720x720": {"params": n_ridge_fwd, "fp32_mb": _mb(_serialized_bytes(sd_ridge_fwd)), "fp16_mb": _mb(_serialized_bytes(_state_dict_fp16(sd_ridge_fwd)))},
            "resmlp_1hz": {"params": n_resmlp_fwd, "fp32_mb": _mb(_serialized_bytes(b_v4["resmlp_fwd"].state_dict())), "fp16_mb": _mb(_serialized_bytes(_state_dict_fp16(b_v4["resmlp_fwd"].state_dict())))},
            "bandsplit_stft_flow_8step": {"params": n_flow_fwd, "fp32_mb": _mb(_serialized_bytes(b_v4["m_flow_fwd"].state_dict())), "fp16_mb": _mb(_serialized_bytes(_state_dict_fp16(b_v4["m_flow_fwd"].state_dict())))},
            "scale_equivariant_dfn": {"params": n_dfn_fwd, "fp32_mb": _mb(_serialized_bytes(b_v4["m_we"].state_dict())), "fp16_mb": _mb(_serialized_bytes(_state_dict_fp16(b_v4["m_we"].state_dict())))},
        },
        "deploy_only_bundles": {
            "M4_Router": {"params": n_rt_params, "disk_kb": round(p_rt.stat().st_size / 1024.0, 2)},
            "WaveEdit_v4_SingleDir_Full": {
                "params": n_ridge_fwd + n_resmlp_fwd + n_flow_fwd + n_dfn_fwd,
                "fp32_mb": _mb(_serialized_bytes(deploy_v4_fwd_full)),
                "fp16_mb": _mb(_fp16_bytes(deploy_v4_fwd_full)),
            },
            "WaveEdit_v4_SingleDir_NoFlow": {
                "params": n_ridge_fwd + n_resmlp_fwd + n_dfn_fwd,
                "fp32_mb": _mb(_serialized_bytes(deploy_v4_fwd_noflow)),
                "fp16_mb": _mb(_fp16_bytes(deploy_v4_fwd_noflow)),
            },
            "WaveEdit_v4_Bidirectional_Full": {
                "params": n_ridge_fwd + n_resmlp_fwd + n_flow_fwd + n_dfn_fwd + n_ridge_rev + n_resmlp_rev + n_dfn_rev,
                "fp32_mb": _mb(_serialized_bytes(deploy_v4_bidir)),
                "fp16_mb": _mb(_fp16_bytes(deploy_v4_bidir)),
            },
            "WaveEdit_MultiState_4Axis_Unified": {
                "params_stage1_lowrank": n_ms_stage1,
                "params_stage2_film_dfn": n_ms_dfn,
                "params_total": n_ms_stage1 + n_ms_dfn,
                "fp32_mb": _mb(_serialized_bytes(deploy_ms)),
                "fp16_mb": _mb(_fp16_bytes(deploy_ms)),
            },
            "Competitor_1D_CycleGAN_SingleDir": {
                "params": _count_nn_params(b_v3["G_eo2ec"]),
                "fp32_mb": _mb(_serialized_bytes(b_v3["G_eo2ec"].state_dict())),
            },
            "Competitor_VQ_VAE": {
                "params": _count_nn_params(b_v3["vq_model"]),
                "fp32_mb": _mb(_serialized_bytes(b_v3["vq_model"].state_dict())),
            },
            "Competitor_Standalone_STFT_CFM": {
                "params": _count_nn_params(b_v3["m_scfm_fwd"]),
                "fp32_mb": _mb(_serialized_bytes(b_v3["m_scfm_fwd"].state_dict())),
            },
        },
        "reference_frozen_foundation_models_params": fm_params,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-threads", type=int, default=0, help="Internal subprocess mode for exact thread isolation.")
    ap.add_argument("--n-warmup", type=int, default=5)
    ap.add_argument("--n-runs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.worker_threads > 0:
        res = run_thread_worker(args.worker_threads, args.n_warmup, args.n_runs)
        print("JSON_WORKER_START")
        print(json.dumps(res))
        print("JSON_WORKER_END")
        return

    t0 = time.time()
    n_warmup = 2 if args.smoke else args.n_warmup
    n_runs = 5 if args.smoke else args.n_runs
    p_v4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_rt = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_v4), "router_dev4": _sha256_file(p_rt)}
    if sha_before != EXPECTED_LOCKED_SHA256:
        raise RuntimeError(f"Locked checkpoint SHA mismatch before start: {sha_before}")

    print(f"Step 54C CPU Deployment Benchmark started | smoke={args.smoke} | warmup={n_warmup} | runs={n_runs}", flush=True)
    footprint = collect_footprint_inventory()

    thread_results: Dict[str, Any] = {}
    for nt in (1, 4):
        print(f"  Running isolated pure-CPU subprocess benchmark with {nt} thread(s)...", flush=True)
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(nt)
        env["OPENBLAS_NUM_THREADS"] = str(nt)
        env["MKL_NUM_THREADS"] = str(nt)
        env["NUMEXPR_NUM_THREADS"] = str(nt)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [sys.executable, __file__, "--worker-threads", str(nt), "--n-warmup", str(n_warmup), "--n-runs", str(n_runs)]
        cp = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        txt = cp.stdout
        s_idx = txt.index("JSON_WORKER_START") + len("JSON_WORKER_START")
        e_idx = txt.index("JSON_WORKER_END")
        thread_results[f"cpu_{nt}thread"] = json.loads(txt[s_idx:e_idx].strip())
        for dur in ("32s_8ep", "5min_75ep"):
            tm = thread_results[f"cpu_{nt}thread"]["timings"][dur]
            print(
                f"    [{nt}T | {dur}] M4={tm['M4_Router_Only']['median_ms']}ms | "
                f"v4_Phys={tm['WaveEdit_v4_PhysOnly_ZeroFIR']['median_ms']}ms | "
                f"v4_NoFlow={tm['WaveEdit_v4_NoFlow_Fast']['median_ms']}ms | "
                f"v4_Full={tm['WaveEdit_v4_Full']['median_ms']}ms | "
                f"E2E_Full={tm['E2E_M4_plus_WaveEdit_v4_Full']['median_ms']}ms | "
                f"MultiState={tm['WaveEdit_MultiState_4Axis_OracleCond']['median_ms']}ms | "
                f"CFM20={tm['Competitor_Standalone_CFM_20step']['median_ms']}ms",
                flush=True,
            )

    sha_after = {"v4_dev4": _sha256_file(p_v4), "router_dev4": _sha256_file(p_rt)}
    if sha_after != EXPECTED_LOCKED_SHA256:
        raise RuntimeError(f"Locked checkpoint SHA mismatch after finish: {sha_after}")

    out = {
        "meta": {
            "step": "step54c_cpu_deployment_benchmark",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "smoke": bool(args.smoke),
            "n_warmup": n_warmup,
            "n_runs": n_runs,
            "cpu_model": _cpu_model_name(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "locked_sha256_before": sha_before,
            "locked_sha256_after": sha_after,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "footprint": footprint,
        "benchmarks": thread_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Step 54C finished in {out['meta']['elapsed_sec']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
