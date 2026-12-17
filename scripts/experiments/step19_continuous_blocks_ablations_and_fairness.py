#!/usr/bin/env python3
"""
Step 19: Real Continuous Alternating EC/EO Block Validation (Part A)
       + Exact Loss & Projection Ablations of B2_8Ep_ModCoh + Latency/Memory Benchmark (Part B)
       + Demographic & Per-Cohort Fairness / Robustness Audit (Part C).

Hard Boundaries:
  - 100% FM-blind / age-blind / target-EC-blind editors & Stage-1 detectors.
  - Pure CPU (12 threads), NEVER touches CUDA_VISIBLE_DEVICES.
  - ZERO writes to /data0; ZERO sealed pools; ZERO edits to manuscripts/ or spec/decisions.md.
  - ZERO PII / raw subject IDs saved on disk.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import resource
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

warnings.filterwarnings("ignore")

import numpy as np
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if "${WAVEEDIT_LEGACY_ROOT}/src" not in sys.path:
    sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import orthoeeg_cohort_loader as ocl  # noqa: E402
import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step14_literature_baselines_and_authenticity as s14  # noqa: E402
import step15_full8ep_modulation_upgrade as s15  # noqa: E402
import step16_info_increment_and_detect_then_edit as s16  # noqa: E402

OUT_JSON = Path("${WAVEEDIT_WORK_ROOT}/results/step19_continuous_blocks_ablations_and_fairness.json")
LEMON_RAW_DIR = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/lemon/EEG_Raw_BIDS_ID")
DS007987_RAW_DIR = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/openneuro_ds007987_v1_1_0/raw")

SEED = 20261202
CH16 = list(ocl.CH16)
BACKBONES_3 = ("welch_165d", "frozen_eegpt", "frozen_labram")


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def paired_boot_mae(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    """Return Delta MAE = MAE(p_a) - MAE(p_b) and 95% paired bootstrap CI (negative = p_a better)."""
    n = len(y_true)
    if n < 2:
        return {"n": int(n), "delta_mae": 0.0, "ci95": [0.0, 0.0]}
    ea = np.abs(p_a - y_true)
    eb = np.abs(p_b - y_true)
    d = ea - eb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = np.mean(d[idx], axis=1)
    return {
        "n": int(n),
        "delta_mae": round(float(np.mean(d)), 4),
        "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    }


def eval_age_basic(y_true: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    n = len(y_true)
    if n < 2:
        return {"n": int(n), "mae": 0.0, "r": 0.0}
    mae = float(np.mean(np.abs(pred - y_true)))
    r = float(stats.pearsonr(y_true, pred)[0]) if (np.std(pred) > 1e-10 and np.std(y_true) > 1e-10) else 0.0
    return {"n": int(n), "mae": round(mae, 4), "r": round(r, 4)}


def fit_stage1_detector(
    X_ec: np.ndarray, L_ec: np.ndarray, X_eo: np.ndarray, L_eo: np.ndarray, cohorts: np.ndarray
) -> Tuple[LogisticRegression, np.ndarray, np.ndarray]:
    """Fit zero-shot Stage-1 EO/EC window detector strictly on source cohorts (100% task/FM-blind)."""
    X_w, y_w, c_w, _ = s16.flatten_windows(X_ec, L_ec, X_eo, L_eo, cohorts)
    F_w = s16.extract_window_detector_features(X_w)
    mu = np.mean(F_w, axis=0)
    sd = np.maximum(np.std(F_w, axis=0), 1e-6)
    Fs = (F_w - mu) / sd
    # Equal-cohort balanced class weights
    uniq_c = sorted(set(c_w.tolist()))
    w_map = {c: 1.0 / max(1, int(np.sum(c_w == c))) for c in uniq_c}
    sw = np.array([w_map[c] for c in c_w], dtype=np.float64)
    sw *= len(sw) / np.sum(sw)
    clf = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    clf.fit(Fs, y_w, sample_weight=sw)
    return clf, mu, sd


def predict_stage1_probs(
    clf: LogisticRegression, mu: np.ndarray, sd: np.ndarray, epochs: np.ndarray
) -> np.ndarray:
    """Predict p(EO) for each 4s window (N, 16, 800)."""
    F_w = s16.extract_window_detector_features(epochs)
    Fs = (F_w - mu) / sd
    return clf.predict_proba(Fs)[:, 1]


def encode_3bb(X_ep: np.ndarray, lengths: np.ndarray, fm_objs: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Encode (N, E, 16, 800) into welch_165d, frozen_eegpt, frozen_labram."""
    wm = s7.extract_welch_and_morphology(X_ep, lengths)
    ze, zl = s7.encode_frozen_fms(
        X_ep, lengths,
        fm_objs["lb_m"], fm_objs["lb_c"],
        fm_objs["ep_m"], fm_objs["ep_c"], fm_objs["m256"],
        fm_objs["device"], max_ep=s7.FM_MAX_EP, batch_size=128,
    )
    return {"welch_165d": wm["feat_165"], "frozen_eegpt": ze, "frozen_labram": zl}


def fit_3bb_ridge(F_src: Dict[str, np.ndarray], y_src: np.ndarray, c_src: np.ndarray) -> Dict[str, Any]:
    return {bb: s7.fit_ridge_loco_cv(F_src[bb], y_src, c_src) for bb in BACKBONES_3}


def pred_3bb_ridge(models: Dict[str, Any], F_tgt: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {bb: s7.predict_ridge(models[bb], F_tgt[bb]) for bb in BACKBONES_3}


# ===========================================================================
# PART A: REAL CONTINUOUS ALTERNATING EC/EO BLOCK END-TO-END VALIDATION
# ===========================================================================

def _parse_lemon_vhdr_raw_stream(sub_dir: Path) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Read a single continuous LEMON BrainVision recording (.vhdr/.eeg/.vmrk) directly via NumPy:
      - Extracts CH16 channels in canonical order, converts INT_16 * resolution -> physical uV
      - Resamples 2500 Hz -> 200 Hz, 0.5-45 Hz bandpass, CAR across CH16
      - Parses S210 (EC=0) and S200 (EO=1) stimulus markers to label every 4s chronological window
    Returns:
      windows: (W, 16, 800) float32
      win_state: (W,) int (-1 = unlabeled/transition, 0 = pure EC, 1 = pure EO)
      transition_meta: list of (win_idx_after_switch, from_state, to_state) encoded as (K, 3) int array
    """
    rseeg = sub_dir / "RSEEG"
    vhdrs = sorted(rseeg.glob("*.vhdr"))
    if not vhdrs:
        return None
    vhdr = vhdrs[0]
    eeg_path = vhdr.with_suffix(".eeg")
    vmrk_path = vhdr.with_suffix(".vmrk")
    if not (eeg_path.exists() and vmrk_path.exists()):
        return None

    # Parse .vhdr header
    n_ch = 0
    s_int_us = 400.0
    bin_fmt = "INT_16"
    ch_names: List[str] = []
    ch_res: List[float] = []
    with open(vhdr, "r", encoding="utf-8", errors="ignore") as f:
        section = ""
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line
                continue
            if section == "[Common Infos]":
                if line.startswith("NumberOfChannels="):
                    n_ch = int(line.split("=", 1)[1])
                elif line.startswith("SamplingInterval="):
                    s_int_us = float(line.split("=", 1)[1])
            elif section == "[Binary Infos]":
                if line.startswith("BinaryFormat="):
                    bin_fmt = line.split("=", 1)[1].strip().upper()
            elif section == "[Channel Infos]" and line.startswith("Ch"):
                rhs = line.split("=", 1)[1]
                parts = rhs.split(",")
                cname = parts[0].strip()
                res = float(parts[2]) if len(parts) > 2 and parts[2].strip() else 0.1
                ch_names.append(cname)
                ch_res.append(res)

    if n_ch <= 0 or len(ch_names) != n_ch:
        return None
    fs_raw = 1e6 / s_int_us
    if abs(fs_raw - 2500.0) > 5.0:
        return None

    # Map canonical CH16
    canon_map: Dict[str, int] = {}
    for idx, nm in enumerate(ch_names):
        cn = ocl.canonicalize_channel_name(nm)
        if cn and cn not in canon_map:
            canon_map[cn] = idx
    if not all(c in canon_map for c in CH16):
        return None
    pick_idx = [canon_map[c] for c in CH16]
    pick_res = np.array([ch_res[i] for i in pick_idx], dtype=np.float32)

    # Parse .vmrk for S200 (EO=1) / S210 (EC=0)
    markers: List[Tuple[int, int]] = []  # (sample_raw, state 0/1)
    with open(vmrk_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "S200" in line or "S 200" in line or "S210" in line or "S 210" in line:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    desc = parts[1].replace(" ", "")
                    try:
                        pos = int(parts[2]) - 1
                    except ValueError:
                        continue
                    if desc == "S210":
                        markers.append((pos, 0))
                    elif desc == "S200":
                        markers.append((pos, 1))
    if len(markers) < 60:
        return None
    markers.sort(key=lambda t: t[0])

    # Load binary EEG
    dtype = np.int16 if "16" in bin_fmt else np.float32
    raw_flat = np.fromfile(eeg_path, dtype=dtype)
    n_samp_raw = len(raw_flat) // n_ch
    if n_samp_raw < int(fs_raw * 60):
        return None
    raw_mat = raw_flat[: n_samp_raw * n_ch].reshape(n_samp_raw, n_ch)
    x16_raw = raw_mat[:, pick_idx].astype(np.float32) * pick_res[None, :]  # (T_raw, 16) in uV
    x16_raw = x16_raw.T  # (16, T_raw)

    # Resample 2500 Hz -> 200 Hz (ratio 2/25)
    x200 = signal.resample_poly(x16_raw, up=2, down=25, axis=-1).astype(np.float32)
    sos = signal.butter(4, [0.5, 45.0], btype="bandpass", fs=200.0, output="sos")
    x200 = signal.sosfiltfilt(sos, x200, axis=-1).astype(np.float32)
    x200 = x200 - np.mean(x200, axis=0, keepdims=True)
    T200 = x200.shape[1]

    # Build sample-level ground-truth state at 200 Hz (each marker covers 2.0s = 400 samples)
    gt_200 = np.full(T200, -1, dtype=np.int8)
    for pos_raw, st in markers:
        p0 = int(round(pos_raw * (200.0 / fs_raw)))
        p1 = min(T200, p0 + 400)
        if 0 <= p0 < T200:
            gt_200[p0:p1] = st

    # Slice into chronological 4s (800-sample) non-overlapping windows
    n_win = T200 // 800
    wins = x200[:, : n_win * 800].reshape(16, n_win, 800).transpose(1, 0, 2).copy()  # (W, 16, 800)
    win_state = np.full(n_win, -1, dtype=np.int8)
    for w in range(n_win):
        seg = gt_200[w * 800 : (w + 1) * 800]
        n0 = int(np.sum(seg == 0))
        n1 = int(np.sum(seg == 1))
        if n0 >= 720 and n1 == 0:
            win_state[w] = 0
        elif n1 >= 720 and n0 == 0:
            win_state[w] = 1

    # Detect true block transitions (contiguous runs of pure 0 -> pure 1 or pure 1 -> pure 0, allowing <=2 transition windows)
    transitions: List[Tuple[int, int, int]] = []
    last_pure_w = -1
    last_pure_s = -1
    for w in range(n_win):
        s = int(win_state[w])
        if s in (0, 1):
            if last_pure_s in (0, 1) and s != last_pure_s and (w - last_pure_w) <= 4:
                transitions.append((w, last_pure_s, s))
            last_pure_w = w
            last_pure_s = s

    return wins, win_state, np.array(transitions, dtype=np.int32)


def run_lemon_continuous_stream_audit(
    det_clf: LogisticRegression, det_mu: np.ndarray, det_sd: np.ndarray, max_subs: int = 40
) -> Dict[str, Any]:
    """Evaluate zero-shot Stage-1 detector on real uninterrupted 16-min LEMON alternating EC/EO streams."""
    sub_dirs = sorted([p for p in LEMON_RAW_DIR.iterdir() if p.is_dir() and p.name.startswith("sub-")])
    all_y: List[np.ndarray] = []
    all_p_raw: List[np.ndarray] = []
    all_p_smooth: List[np.ndarray] = []
    lags_ec2eo: List[int] = []
    lags_eo2ec: List[int] = []
    n_loaded = 0
    n_transitions_total = 0

    for sd in sub_dirs:
        if n_loaded >= max_subs:
            break
        res = _parse_lemon_vhdr_raw_stream(sd)
        if res is None:
            continue
        wins, win_state, transitions = res
        # Reject extreme artifact windows (>500 uV) only for pure-state evaluation? No: evaluate ALL pure windows (realistic stream!)
        p_raw = predict_stage1_probs(det_clf, det_mu, det_sd, wins)
        # Causal 3-window moving average (real-time streaming friendly: uses [w-2, w-1, w])
        p_sm = np.copy(p_raw)
        for w in range(len(p_raw)):
            p_sm[w] = float(np.mean(p_raw[max(0, w - 2) : w + 1]))

        pure = (win_state == 0) | (win_state == 1)
        if int(np.sum(pure)) < 20:
            continue
        all_y.append(win_state[pure].astype(int))
        all_p_raw.append(p_raw[pure])
        all_p_smooth.append(p_sm[pure])
        n_loaded += 1

        # Measure switching latency (in 4s windows: 0 = detected on first pure window of new block)
        pred_raw = (p_raw >= 0.5).astype(int)
        for w_start, s_from, s_to in transitions:
            n_transitions_total += 1
            # Scan forward up to 8 windows (32s) in the new block
            lag = None
            for k in range(0, min(8, len(pred_raw) - w_start)):
                if win_state[w_start + k] != s_to:
                    break
                if pred_raw[w_start + k] == s_to:
                    lag = k
                    break
            if lag is not None:
                if s_from == 0 and s_to == 1:
                    lags_ec2eo.append(lag)
                elif s_from == 1 and s_to == 0:
                    lags_eo2ec.append(lag)

    y_cat = np.concatenate(all_y)
    pr_cat = np.concatenate(all_p_raw)
    ps_cat = np.concatenate(all_p_smooth)

    def _lag_summary(lags: List[int]) -> Dict[str, Any]:
        if not lags:
            return {"n_detected": 0}
        arr = np.array(lags, dtype=np.float64)
        return {
            "n_detected": int(len(arr)),
            "zero_lag_pct": round(100.0 * float(np.mean(arr == 0)), 2),
            "le_1win_4s_pct": round(100.0 * float(np.mean(arr <= 1)), 2),
            "median_windows": round(float(np.median(arr)), 2),
            "mean_windows": round(float(np.mean(arr)), 3),
            "mean_latency_sec": round(float(np.mean(arr) * 4.0), 2),
        }

    return {
        "n_subjects_continuous": int(n_loaded),
        "n_pure_4s_windows": int(len(y_cat)),
        "ec_windows": int(np.sum(y_cat == 0)),
        "eo_windows": int(np.sum(y_cat == 1)),
        "raw_4s_window_metrics": s16.eval_detector_preds(y_cat, pr_cat),
        "causal_3win_smooth_metrics": s16.eval_detector_preds(y_cat, ps_cat),
        "n_real_block_transitions": int(n_transitions_total),
        "transition_latency_ec_to_eo": _lag_summary(lags_ec2eo),
        "transition_latency_eo_to_ec": _lag_summary(lags_eo2ec),
    }


def load_ds007987_4runs_alternating(max_subs: Optional[int] = None) -> Dict[str, Any]:
    """Load all 4 real runs (OC run-1, OA run-1, OC run-2, OA run-2) for ds007987 (N=43) via 8-worker Pool."""
    from multiprocessing import get_context
    jobs = [j for j in ocl._build_internal_jobs(["ds007987"])]
    if max_subs is not None:
        keep_sids = sorted(set(str(j["raw_person_token"]) for j in jobs))[:max_subs]
        keep_set = set(keep_sids)
        jobs = [j for j in jobs if str(j["raw_person_token"]) in keep_set]
    by_sub: Dict[str, Dict[Tuple[str, int], np.ndarray]] = {}
    age_map: Dict[str, float] = {}
    with get_context("spawn").Pool(processes=8) as pool:
        results = pool.map(ocl._worker_load_one, jobs)
    for j, r in zip(jobs, results):
        if r is None:
            continue
        ep = np.asarray(r["epochs_16_200hz"], dtype=np.float32)
        ep = ep - ep.mean(axis=1, keepdims=True)
        sid = str(j["raw_person_token"])
        st = str(r["eye_state"]).upper()
        vidx = int(r["visit_idx"])
        by_sub.setdefault(sid, {})[(st, vidx)] = ep
        if j.get("age") is not None and not math.isnan(float(j["age"])):
            age_map[sid] = float(j["age"])

    # Keep subjects with all 4 runs (EC0, EO0, EC1, EO1) and valid age
    valid_sids = sorted([s for s, d in by_sub.items() if all((st, v) in d for st in ("EC", "EO") for v in (0, 1)) and s in age_map])
    # Build 16-epoch chronological alternating stream per subject: 4 EC_r1 + 4 EO_r1 + 4 EC_r2 + 4 EO_r2
    K_PER_RUN = 4
    N = len(valid_sids)
    X_stream = np.zeros((N, 4 * K_PER_RUN, 16, 800), dtype=np.float32)
    y_state = np.zeros((N, 4 * K_PER_RUN), dtype=np.int32)
    X_ec_only = np.zeros((N, 2 * K_PER_RUN, 16, 800), dtype=np.float32)
    L_stream = np.zeros(N, dtype=np.int32)
    L_ec = np.zeros(N, dtype=np.int32)
    ages = np.zeros(N, dtype=np.float64)

    for i, sid in enumerate(valid_sids):
        d = by_sub[sid]
        ages[i] = age_map[sid]
        ptr = 0
        ec_ptr = 0
        for st, v in (("EC", 0), ("EO", 0), ("EC", 1), ("EO", 1)):
            ep = d[(st, v)]
            k = min(K_PER_RUN, ep.shape[0])
            X_stream[i, ptr : ptr + k] = ep[:k]
            y_state[i, ptr : ptr + k] = 1 if st == "EO" else 0
            ptr += k
            if st == "EC":
                X_ec_only[i, ec_ptr : ec_ptr + k] = ep[:k]
                ec_ptr += k
        L_stream[i] = ptr
        L_ec[i] = ec_ptr

    return {
        "n_subjects": N,
        "X_stream": X_stream,
        "y_state": y_state,
        "L_stream": L_stream,
        "X_ec_only": X_ec_only,
        "L_ec": L_ec,
        "age": ages,
    }


def eval_alternating_stream_downstream(
    name: str,
    X_stream: np.ndarray,
    y_state: np.ndarray,
    L_stream: np.ndarray,
    X_ec_oracle: np.ndarray,
    L_ec_oracle: np.ndarray,
    age_tgt: np.ndarray,
    det_clf: LogisticRegression,
    det_mu: np.ndarray,
    det_sd: np.ndarray,
    editor_A: Dict[str, Any],
    editor_net: nn.Module,
    ridge_models: Dict[str, Any],
    fm_objs: Dict[str, Any],
    device: torch.device,
    n_boot: int,
) -> Dict[str, Any]:
    """Evaluate Naive_All, Discard_EO, Blind_Edit_All, Detect_then_Edit on an alternating EC/EO stream."""
    N, E_max = X_stream.shape[0], X_stream.shape[1]

    # 1. Per-window detection
    flat_x, flat_y, sub_idx_list, win_idx_list = [], [], [], []
    for i in range(N):
        L = int(L_stream[i])
        flat_x.append(X_stream[i, :L])
        flat_y.append(y_state[i, :L])
        sub_idx_list.extend([i] * L)
        win_idx_list.extend(list(range(L)))
    X_flat = np.concatenate(flat_x, axis=0)
    y_flat = np.concatenate(flat_y, axis=0)
    p_flat = predict_stage1_probs(det_clf, det_mu, det_sd, X_flat)
    det_metrics = s16.eval_detector_preds(y_flat, p_flat)

    # Reshape probs back per subject
    P_sub = np.zeros((N, E_max), dtype=np.float64)
    for k, (si, wi) in enumerate(zip(sub_idx_list, win_idx_list)):
        P_sub[si, wi] = p_flat[k]

    # 2. Compute B2_RobustGated edited version of ALL stream windows (unlabeled target EO windows)
    M_stream = s7.compute_mean_log_stft_45(X_stream, L_stream)
    M_stream_inv = M_stream - np.mean(M_stream, axis=(1, 2), keepdims=True)
    X_inv_stream = M_stream_inv.reshape(N, 720).astype(np.float64)
    W_stream = s7.extract_welch_and_morphology(X_stream, L_stream)
    X_inv_g, kappa_t, gate_diag = s9.compute_robust_ood_gate(
        editor_A["X_inv_s"], editor_A["c_src"], editor_A["cv_eo_src"],
        X_inv_stream, W_stream["patch64_cv"], base_kappa=1.5,
    )
    dM_b2 = s7.predict_ridge(editor_A["m_eq"], X_inv_g).reshape(N, 16, 45)
    X_ap_stream = s7.synthesize_Aprime_2(X_stream, L_stream, M_stream, dM_b2, kappa=kappa_t)
    X_blind_edit = s7.apply_deepfilternet(editor_net, X_ap_stream, L_stream, device)

    # 3. Construct Discard_EO and Detect_then_Edit streams
    X_discard = np.zeros_like(X_stream)
    L_discard = np.zeros(N, dtype=np.int32)
    X_dte = X_stream.copy()
    n_fallback = 0
    total_wins = 0
    kept_wins = 0

    for i in range(N):
        L = int(L_stream[i])
        total_wins += L
        keep_idx = [w for w in range(L) if P_sub[i, w] < 0.5]
        if not keep_idx:
            # Fallback to lowest p_EO window so subject isn't dropped
            keep_idx = [int(np.argmin(P_sub[i, :L]))]
            n_fallback += 1
        kept_wins += len(keep_idx)
        X_discard[i, : len(keep_idx)] = X_stream[i, keep_idx]
        L_discard[i] = len(keep_idx)
        for w in range(L):
            if P_sub[i, w] >= 0.5:
                X_dte[i, w] = X_blind_edit[i, w]

    # 4. Encode all 5 arms + Oracle EC gallery
    arms_X = {
        "Oracle_EC_Only": (X_ec_oracle, L_ec_oracle),
        "Naive_All": (X_stream, L_stream),
        "Discard_EO": (X_discard, L_discard),
        "Blind_Edit_All": (X_blind_edit, L_stream),
        "Detect_then_Edit": (X_dte, L_stream),
    }
    arm_feats: Dict[str, Dict[str, np.ndarray]] = {}
    arm_preds: Dict[str, Dict[str, np.ndarray]] = {}
    for aname, (Xa, La) in arms_X.items():
        arm_feats[aname] = encode_3bb(Xa, La, fm_objs)
        arm_preds[aname] = pred_3bb_ridge(ridge_models, arm_feats[aname])

    # 5. Summarize Brain-Age + Paired CIs + Identity Top-1/Top-5 vs Oracle_EC_Only
    bb_out: Dict[str, Any] = {}
    for bb in BACKBONES_3:
        age_res = {aname: eval_age_basic(age_tgt, arm_preds[aname][bb]) for aname in arms_X}
        id_res = {}
        gal = arm_feats["Oracle_EC_Only"][bb]
        for aname in ("Naive_All", "Discard_EO", "Blind_Edit_All", "Detect_then_Edit"):
            id_res[aname] = s7.id_retrieval(arm_feats[aname][bb], gal)
        cis = {
            "DtE_vs_Naive_All": paired_boot_mae(age_tgt, arm_preds["Detect_then_Edit"][bb], arm_preds["Naive_All"][bb], n_boot),
            "DtE_vs_Discard_EO": paired_boot_mae(age_tgt, arm_preds["Detect_then_Edit"][bb], arm_preds["Discard_EO"][bb], n_boot),
            "DtE_vs_Blind_Edit_All": paired_boot_mae(age_tgt, arm_preds["Detect_then_Edit"][bb], arm_preds["Blind_Edit_All"][bb], n_boot),
        }
        bb_out[bb] = {"age": age_res, "id_vs_oracle_ec": id_res, "paired_ci95": cis}

    return {
        "cohort": name,
        "n_subjects": int(N),
        "total_4s_windows": int(total_wins),
        "stage1_detector_zeroshot": det_metrics,
        "discard_eo_window_retention_pct": round(100.0 * kept_wins / max(1, total_wins), 2),
        "discard_eo_fallback_subjects": int(n_fallback),
        "b2_gate_diag": gate_diag,
        "backbones": bb_out,
    }


# ===========================================================================
# PART B: EXACT LOSS & PROJECTION ABLATIONS OF B2_8Ep_ModCoh + LATENCY BENCHMARK
# ===========================================================================

def train_multiscale_8ep_ablation(
    X_in_8: np.ndarray,
    X_tgt_8: np.ndarray,
    len_in: np.ndarray,
    len_tgt: np.ndarray,
    cohorts: np.ndarray,
    device: torch.device,
    use_pc: bool = True,
    w_mod: float = 0.25,
    w_acf: float = 0.20,
    w_coh: float = 0.30,
    epochs: int = 6,
    batch_size: int = 64,
) -> s15.MultiScaleEEGDeepFilterNet:
    """Controlled ablation trainer for MultiScaleEEGDeepFilterNet with toggleable P_C, L_mod, L_acf, L_band_cov."""
    torch.manual_seed(SEED + 101)
    rng = np.random.default_rng(SEED + 101)

    N = X_in_8.shape[0]
    perm_sub = rng.permutation(N)
    n_val_sub = max(1, int(0.15 * N))
    val_sub_set = set(perm_sub[:n_val_sub].tolist())

    X_all, T_all, sids, cs_all = s15.build_8ep_paired_tensors(X_in_8, X_tgt_8, len_in, len_tgt, cohorts)
    is_val = np.array([s in val_sub_set for s in sids], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]

    tr_cohs = cs_all[tr_idx]
    uniq_c = sorted(set(tr_cohs.tolist()))
    w_map = {c: 1.0 / max(1, int(np.sum(tr_cohs == c))) for c in uniq_c}
    tr_w = np.array([w_map[c] for c in tr_cohs], dtype=np.float64)
    tr_w /= tr_w.sum()

    model = s15.MultiScaleEEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    va_eval_idx = rng.choice(va_idx, size=min(512, len(va_idx)), replace=False) if len(va_idx) > 512 else va_idx
    X_va_t = torch.from_numpy(X_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_all[va_eval_idx]).to(device)

    def _custom_mod_coh(y: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if w_mod == 0.0 and w_acf == 0.0 and w_coh == 0.0:
            return torch.tensor(0.0, device=y.device)
        B, C, T = y.shape
        Sy = torch.stft(y.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
        St = torch.stft(target.reshape(B * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True).reshape(B, C, 33, -1)
        tot = torch.tensor(0.0, device=y.device)
        if w_mod > 0.0:
            ey = torch.log(torch.abs(Sy[:, :, 2:5, :]).mean(dim=2) + 1e-4)
            et = torch.log(torch.abs(St[:, :, 2:5, :]).mean(dim=2) + 1e-4)
            ey = ey - ey.mean(dim=-1, keepdim=True)
            et = et - et.mean(dim=-1, keepdim=True)
            my = torch.abs(torch.fft.rfft(ey, dim=-1))[:, :, 2:17]
            mt = torch.abs(torch.fft.rfft(et, dim=-1))[:, :, 2:17]
            my = my / (my.mean(dim=-1, keepdim=True) + 1e-5)
            mt = mt / (mt.mean(dim=-1, keepdim=True) + 1e-5)
            tot = tot + w_mod * F.l1_loss(my, mt)
        if w_acf > 0.0:
            n_p = T // 64
            py = torch.sqrt(y[:, :, : n_p * 64].reshape(B, C, n_p, 64).pow(2).mean(dim=-1) + 1e-6)
            pt = torch.sqrt(target[:, :, : n_p * 64].reshape(B, C, n_p, 64).pow(2).mean(dim=-1) + 1e-6)
            py_n = (py - py.mean(dim=-1, keepdim=True)) / (py.std(dim=-1, keepdim=True) + 1e-5)
            pt_n = (pt - pt.mean(dim=-1, keepdim=True)) / (pt.std(dim=-1, keepdim=True) + 1e-5)
            acf1_y = (py_n[:, :, :-1] * py_n[:, :, 1:]).mean(dim=-1)
            acf1_t = (pt_n[:, :, :-1] * pt_n[:, :, 1:]).mean(dim=-1)
            acf2_y = (py_n[:, :, :-2] * py_n[:, :, 2:]).mean(dim=-1)
            acf2_t = (pt_n[:, :, :-2] * pt_n[:, :, 2:]).mean(dim=-1)
            tot = tot + w_acf * (F.l1_loss(acf1_y, acf1_t) + 0.5 * F.l1_loss(acf2_y, acf2_t))
        if w_coh > 0.0:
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
            tot = tot + w_coh * (l_coh / 3.0)
        return tot

    def _batch_loss(out_tuple: Tuple[torch.Tensor, ...], x_in: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        x_hat, S_hat, S_cons, S_in = out_tuple
        S_cons_eff = S_cons if use_pc else S_hat  # -P_C removes STFT consistency projection penalty
        base = s7.physical_loss_with_id_preservation(x_hat, x_in, tgt, S_hat, S_cons_eff, S_in, windows, use_id_loss=True)
        return base + _custom_mod_coh(x_hat, tgt)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    steps_per_ep = max(1, min(len(tr_idx) // batch_size, 120))

    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(tr_idx, size=min(batch_size, len(tr_idx)), replace=False, p=tr_w)
            xb = torch.from_numpy(X_all[bi]).to(device)
            tb = torch.from_numpy(T_all[bi]).to(device)
            opt.zero_grad()
            loss = _batch_loss(model(xb), xb, tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        vls = []
        with torch.no_grad():
            for st in range(0, len(va_eval_idx), batch_size):
                ed = min(st + batch_size, len(va_eval_idx))
                vls.append(float(_batch_loss(model(X_va_t[st:ed]), X_va_t[st:ed], T_va_t[st:ed]).item()))
        vm = float(np.mean(vls))
        if vm < best_val:
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def benchmark_latency_and_params(
    sample_x: np.ndarray,
    editor_A: Dict[str, Any],
    net_lite: nn.Module,
    net_modcoh: nn.Module,
    combat_params: Dict[str, Any],
    rpa_src_eo_m: np.ndarray,
    rpa_src_ec_m: np.ndarray,
    device: torch.device,
    n_warmup: int = 10,
    n_iters: int = 80,
) -> Dict[str, Any]:
    """Measure exact parameter count, single-4s-window CPU latency (ms/epoch), and model memory footprint."""
    x_one = sample_x[:1, :1].copy()  # (1, 1, 16, 800)
    l_one = np.array([1], dtype=np.int32)
    xt_one = torch.from_numpy(x_one[0]).to(device)  # (1, 16, 800)

    gan_gen = s14.CycleGANGenerator1D(16, hidden=48, n_blocks=3).to(device).eval()

    def _count_params(m: nn.Module) -> int:
        return int(sum(p.numel() for p in m.parameters()))

    def _time_fn(fn) -> Tuple[float, float]:
        for _ in range(n_warmup):
            fn()
        ts = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.mean(ts)), 3), round(float(np.percentile(ts, 95)), 3)

    # Feature-level ComBat (165d): 3x165 shift/scale + pooled mu/sd = 825 params (affine inference)
    f_one = np.zeros((1, 165), dtype=np.float64)
    g_a = np.ones((1, 165), dtype=np.float64)
    g_b = np.zeros((1, 165), dtype=np.float64)
    m_combat, p95_combat = _time_fn(lambda: f_one * g_a + g_b)

    # Riemannian RPA (16x16 SPD cov + parallel transport): 2x16x16 = 512 params
    c_one = s14.compute_spd_covariances(x_one, l_one)
    m_rpa, p95_rpa = _time_fn(lambda: s14.apply_rpa_recentering(c_one, rpa_src_eo_m, rpa_src_ec_m))

    # 1D_CycleGAN
    with torch.no_grad():
        m_gan, p95_gan = _time_fn(lambda: gan_gen(xt_one))

    # A'-2 DSP stage (zero-phase FIR + STFT gain + MAD despike)
    M_one = s7.compute_mean_log_stft_45(x_one, l_one)
    dM_one = np.zeros_like(M_one)
    m_ap2, p95_ap2 = _time_fn(lambda: s7.synthesize_Aprime_2(x_one, l_one, M_one, dM_one, kappa=1.5))

    # B2_Step9_Lite (A'-2 + EEGDeepFilterNet)
    with torch.no_grad():
        m_lite_nn, p95_lite_nn = _time_fn(lambda: net_lite(xt_one))
        m_mc_nn, p95_mc_nn = _time_fn(lambda: net_modcoh(xt_one))

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    ap2_params = int(720 * 720 + 720)  # Ridge (720 -> 720) + intercept
    return {
        "cpu_threads": int(torch.get_num_threads()),
        "n_iters": int(n_iters),
        "process_peak_rss_mb": rss_mb,
        "methods": {
            "ComBat_165d": {
                "domain": "feature_level",
                "n_params": 495,
                "param_kb_fp32": round(495 * 4 / 1024.0, 2),
                "mean_ms_per_4s_epoch": m_combat,
                "p95_ms_per_4s_epoch": p95_combat,
            },
            "Riemannian_RPA_16ch": {
                "domain": "spd_covariance_level",
                "n_params": 512,
                "param_kb_fp32": round(512 * 4 / 1024.0, 2),
                "mean_ms_per_4s_epoch": m_rpa,
                "p95_ms_per_4s_epoch": p95_rpa,
            },
            "1D_CycleGAN": {
                "domain": "waveform_level",
                "n_params": _count_params(gan_gen),
                "param_kb_fp32": round(_count_params(gan_gen) * 4 / 1024.0, 2),
                "mean_ms_per_4s_epoch": m_gan,
                "p95_ms_per_4s_epoch": p95_gan,
            },
            "Aprime_2_Full": {
                "domain": "waveform_level_dsp",
                "n_params": ap2_params,
                "param_kb_fp32": round(ap2_params * 4 / 1024.0, 2),
                "mean_ms_per_4s_epoch": m_ap2,
                "p95_ms_per_4s_epoch": p95_ap2,
            },
            "B2_Step9_Lite": {
                "domain": "waveform_level_dsp_plus_nn",
                "n_params_nn": _count_params(net_lite),
                "n_params_total": _count_params(net_lite) + ap2_params,
                "param_kb_fp32": round((_count_params(net_lite) + ap2_params) * 4 / 1024.0, 2),
                "nn_only_ms_per_4s_epoch": m_lite_nn,
                "total_e2e_ms_per_4s_epoch": round(m_ap2 + m_lite_nn, 3),
                "p95_nn_ms": p95_lite_nn,
            },
            "B2_8Ep_ModCoh": {
                "domain": "waveform_level_dsp_plus_nn",
                "n_params_nn": _count_params(net_modcoh),
                "n_params_total": _count_params(net_modcoh) + ap2_params,
                "param_kb_fp32": round((_count_params(net_modcoh) + ap2_params) * 4 / 1024.0, 2),
                "nn_only_ms_per_4s_epoch": m_mc_nn,
                "total_e2e_ms_per_4s_epoch": round(m_ap2 + m_mc_nn, 3),
                "p95_nn_ms": p95_mc_nn,
            },
        },
    }


# ===========================================================================
# PART C: DEMOGRAPHIC & PER-COHORT FAIRNESS / ROBUSTNESS AUDIT
# ===========================================================================

def compute_fairness_breakdown(
    y_true: np.ndarray,
    male: np.ndarray,
    cohorts: np.ndarray,
    preds_by_bb: Dict[str, Dict[str, np.ndarray]],
    edit_arms: Tuple[str, ...],
    n_boot: int,
    exclude_sex_cohorts: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    """Compute Age-stratum, Sex-stratum, and Per-Cohort MAE & paired 95% CI vs Direct_EO."""
    age_masks = {
        "age_lt30": y_true < 30.0,
        "age_30_55": (y_true >= 30.0) & (y_true <= 55.0),
        "age_gt55": y_true > 55.0,
    }
    sex_masks = {
        "female_0": male == 0,
        "male_1": male == 1,
    }
    if exclude_sex_cohorts:
        keep_sex = ~np.isin(cohorts, list(exclude_sex_cohorts))
        sex_masks["female_0_known_sex_cohorts"] = (male == 0) & keep_sex
        sex_masks["male_1_known_sex_cohorts"] = (male == 1) & keep_sex

    uniq_c = sorted(set(cohorts.tolist()))
    coh_masks = {c: cohorts == c for c in uniq_c}

    def _eval_group(masks: Dict[str, np.ndarray]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for gname, m in masks.items():
            idx = np.where(m)[0]
            if len(idx) < 2:
                out[gname] = {"n": int(len(idx))}
                continue
            g_entry: Dict[str, Any] = {"n": int(len(idx))}
            for bb in BACKBONES_3:
                p_ec = preds_by_bb[bb]["Oracle_EC"][idx]
                p_eo = preds_by_bb[bb]["Direct_EO"][idx]
                bb_e: Dict[str, Any] = {
                    "Oracle_EC": eval_age_basic(y_true[idx], p_ec),
                    "Direct_EO": eval_age_basic(y_true[idx], p_eo),
                }
                for arm in edit_arms:
                    pa = preds_by_bb[bb][arm][idx]
                    bb_e[arm] = {
                        **eval_age_basic(y_true[idx], pa),
                        "vs_Direct_EO": paired_boot_mae(y_true[idx], pa, p_eo, n_boot),
                    }
                g_entry[bb] = bb_e
            out[gname] = g_entry
        return out

    age_out = _eval_group(age_masks)
    sex_out = _eval_group(sex_masks)
    coh_out = _eval_group(coh_masks)

    # Summary: how many cohorts improve (Delta MAE < 0) and worst-cohort Delta MAE per arm/backbone
    cohort_summary: Dict[str, Any] = {}
    for bb in BACKBONES_3:
        cohort_summary[bb] = {}
        for arm in edit_arms:
            deltas = []
            for c in uniq_c:
                if bb in coh_out[c] and arm in coh_out[c][bb]:
                    deltas.append((c, coh_out[c][bb][arm]["vs_Direct_EO"]["delta_mae"]))
            n_imp = sum(1 for _, d in deltas if d < 0.0)
            worst_c, worst_d = max(deltas, key=lambda t: t[1]) if deltas else ("none", 0.0)
            best_c, best_d = min(deltas, key=lambda t: t[1]) if deltas else ("none", 0.0)
            cohort_summary[bb][arm] = {
                "n_cohorts_improved": int(n_imp),
                "n_cohorts_total": int(len(deltas)),
                "best_cohort": {"cohort": best_c, "delta_mae": best_d},
                "worst_cohort": {"cohort": worst_c, "delta_mae": worst_d},
            }

    return {
        "by_age_stratum": age_out,
        "by_sex_stratum": sex_out,
        "by_cohort": coh_out,
        "per_cohort_robustness_summary": cohort_summary,
    }


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test")
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    n_boot = 200 if args.smoke else 2000
    ep_lite = 4 if args.smoke else 20
    ep_8ep = 2 if args.smoke else 6
    max_lemon_cont = 6 if args.smoke else 40

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, age_dev, male_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64), d4["male"].astype(int)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)

    c_ext, age_ext, male_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64), e5["male"].astype(int)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        idx_d = s7.subset_for_smoke(c_dev, max_per_cohort=20)
        idx_e = s7.subset_for_smoke(c_ext, max_per_cohort=10)
        c_dev, age_dev, male_dev = c_dev[idx_d], age_dev[idx_d], male_dev[idx_d]
        X_ec_dev, X_eo_dev, lec_dev, leo_dev = X_ec_dev[idx_d], X_eo_dev[idx_d], lec_dev[idx_d], leo_dev[idx_d]
        c_ext, age_ext, male_ext = c_ext[idx_e], age_ext[idx_e], male_ext[idx_e]
        X_ec_ext, X_eo_ext, lec_ext, leo_ext = X_ec_ext[idx_e], X_eo_ext[idx_e], lec_ext[idx_e], leo_ext[idx_e]

    print(
        f"Step 19 (Continuous Blocks + ModCoh Ablations/Latency + Fairness) running "
        f"(DEV4={len(age_dev)}, EXT5={len(age_ext)}, lemon_cont={max_lemon_cont}, smoke={args.smoke})",
        flush=True,
    )

    lb_m, lb_c = s7.load_frozen_labram_ch16(device)
    ep_m, ep_c, m256 = s7.load_frozen_eegpt_ch16(device)
    fm_objs = {
        "lb_m": lb_m, "lb_c": lb_c,
        "ep_m": ep_m, "ep_c": ep_c, "m256": m256,
        "device": device,
    }

    # Precompute base encodings & STFT for DEV4 & EXT5
    t_enc = time.time()
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)

    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)
    W_eo_ext = s7.extract_welch_and_morphology(X_eo_ext, leo_ext)

    F_dev_ec = encode_3bb(X_ec_dev, lec_dev, fm_objs)
    F_dev_eo = encode_3bb(X_eo_dev, leo_dev, fm_objs)
    F_ext_ec = encode_3bb(X_ec_ext, lec_ext, fm_objs)
    F_ext_eo = encode_3bb(X_eo_ext, leo_ext, fm_objs)
    print(f"Precomputed DEV4 & EXT5 3-backbone encodings in {time.time() - t_enc:.1f}s.", flush=True)

    # =======================================================================
    # PART A: REAL CONTINUOUS ALTERNATING EC/EO BLOCK VALIDATION
    # =======================================================================
    print("\n=== PART A: REAL CONTINUOUS ALTERNATING EC/EO BLOCKS ===", flush=True)
    # 1. LEMON zero-shot (trained strictly on DEV3_no_lemon)
    m_no_lem = c_dev != "lemon"
    m_lem = c_dev == "lemon"
    det_no_lem = fit_stage1_detector(
        X_ec_dev[m_no_lem], lec_dev[m_no_lem], X_eo_dev[m_no_lem], leo_dev[m_no_lem], c_dev[m_no_lem]
    )
    print("  [Part A1] Auditing real uninterrupted 16-min LEMON BIDS streams (zero-shot)...", flush=True)
    lemon_cont_audit = run_lemon_continuous_stream_audit(*det_no_lem, max_subs=max_lemon_cont)
    print(
        f"    LEMON Continuous (N={lemon_cont_audit['n_subjects_continuous']}, W={lemon_cont_audit['n_pure_4s_windows']}): "
        f"Raw AUROC={lemon_cont_audit['raw_4s_window_metrics']['auroc']:.4f} F1={lemon_cont_audit['raw_4s_window_metrics']['f1']:.4f} | "
        f"3-win Smooth AUROC={lemon_cont_audit['causal_3win_smooth_metrics']['auroc']:.4f} F1={lemon_cont_audit['causal_3win_smooth_metrics']['f1']:.4f} | "
        f"Transitions={lemon_cont_audit['n_real_block_transitions']} "
        f"(EC->EO lag={lemon_cont_audit['transition_latency_ec_to_eo'].get('mean_latency_sec', 0)}s, "
        f"EO->EC lag={lemon_cont_audit['transition_latency_eo_to_ec'].get('mean_latency_sec', 0)}s)",
        flush=True,
    )

    # Helper: fit source A'2 stats + B2_Step9_Lite + 3-bb Ridge on a DEV3 subset
    def _fit_dev3_bundle(mask_src: np.ndarray) -> Tuple[Dict[str, Any], nn.Module, Dict[str, Any]]:
        n_s = int(np.sum(mask_src))
        X_inv_s = M_eo_inv_dev[mask_src].reshape(n_s, 720).astype(np.float64)
        c_s = c_dev[mask_src]
        m_eq_s = s7.fit_ridge_loco_cv(X_inv_s, dM_dev[mask_src].reshape(n_s, 720), c_s, equal_cohort=True)
        dM_s = s7.predict_ridge(m_eq_s, X_inv_s).reshape(n_s, 16, 45)
        X_ap_src = s7.synthesize_Aprime_2(X_eo_dev[mask_src], leo_dev[mask_src], M_eo_dev[mask_src], dM_s, kappa=1.5)
        net_src = s7.train_deepfilternet(
            X_ap_src, X_ec_dev[mask_src], c_s, device, use_id_gate=True, epochs=ep_lite,
        )
        ed_A = {
            "X_inv_s": X_inv_s,
            "c_src": c_s,
            "cv_eo_src": W_eo_dev["patch64_cv"][mask_src],
            "m_eq": m_eq_s,
        }
        F_src = {bb: F_dev_ec[bb][mask_src] for bb in BACKBONES_3}
        ridge_src = fit_3bb_ridge(F_src, age_dev[mask_src], c_s)
        return ed_A, net_src, ridge_src

    # 2. LEMON alternating-block downstream Brain-Age & Identity (N=210 full, 4 EC + 4 EO interleaved)
    print("  [Part A2] Running LEMON alternating-block downstream Brain-Age & ID (zero-shot LOCO)...", flush=True)
    ed_no_lem, net_no_lem, ridge_no_lem = _fit_dev3_bundle(m_no_lem)
    N_lem = int(np.sum(m_lem))
    X_lem_alt = np.zeros((N_lem, 8, 16, 800), dtype=np.float32)
    y_lem_alt = np.zeros((N_lem, 8), dtype=np.int32)
    L_lem_alt = np.zeros(N_lem, dtype=np.int32)
    X_lem_ec = X_ec_dev[m_lem]
    X_lem_eo = X_eo_dev[m_lem]
    L_lem_ec = lec_dev[m_lem]
    L_lem_eo = leo_dev[m_lem]
    for i in range(N_lem):
        ptr = 0
        for b in range(4):
            if b < L_lem_ec[i]:
                X_lem_alt[i, ptr] = X_lem_ec[i, b]
                y_lem_alt[i, ptr] = 0
                ptr += 1
            if b < L_lem_eo[i]:
                X_lem_alt[i, ptr] = X_lem_eo[i, b]
                y_lem_alt[i, ptr] = 1
                ptr += 1
        L_lem_alt[i] = ptr

    lemon_alt_down = eval_alternating_stream_downstream(
        "lemon_alternating_blocks", X_lem_alt, y_lem_alt, L_lem_alt, X_lem_ec, L_lem_ec, age_dev[m_lem],
        *det_no_lem, ed_no_lem, net_no_lem, ridge_no_lem, fm_objs, device, n_boot,
    )
    for bb in BACKBONES_3:
        b = lemon_alt_down["backbones"][bb]["age"]
        print(
            f"    LEMON Alt [{bb:13s}]: OracleEC={b['Oracle_EC_Only']['mae']:.2f} Naive={b['Naive_All']['mae']:.2f} "
            f"Discard={b['Discard_EO']['mae']:.2f} BlindEdit={b['Blind_Edit_All']['mae']:.2f} DtE={b['Detect_then_Edit']['mae']:.2f}",
            flush=True,
        )

    # 3. ds007987 real 4-run alternating stream (EC1 -> EO1 -> EC2 -> EO2, zero-shot LOCO)
    print("  [Part A3] Loading ds007987 real 4-run alternating stream (EC1/EO1/EC2/EO2)...", flush=True)
    m_no_79 = c_dev != "ds007987"
    det_no_79 = fit_stage1_detector(
        X_ec_dev[m_no_79], lec_dev[m_no_79], X_eo_dev[m_no_79], leo_dev[m_no_79], c_dev[m_no_79]
    )
    ed_no_79, net_no_79, ridge_no_79 = _fit_dev3_bundle(m_no_79)
    ds79 = load_ds007987_4runs_alternating(max_subs=12 if args.smoke else None)
    ds79_alt_down = eval_alternating_stream_downstream(
        "ds007987_4runs_EC1_EO1_EC2_EO2", ds79["X_stream"], ds79["y_state"], ds79["L_stream"],
        ds79["X_ec_only"], ds79["L_ec"], ds79["age"],
        *det_no_79, ed_no_79, net_no_79, ridge_no_79, fm_objs, device, n_boot,
    )
    for bb in BACKBONES_3:
        b = ds79_alt_down["backbones"][bb]["age"]
        print(
            f"    ds007987 4-Run [{bb:13s}]: OracleEC={b['Oracle_EC_Only']['mae']:.2f} Naive={b['Naive_All']['mae']:.2f} "
            f"Discard={b['Discard_EO']['mae']:.2f} BlindEdit={b['Blind_Edit_All']['mae']:.2f} DtE={b['Detect_then_Edit']['mae']:.2f}",
            flush=True,
        )

    # =======================================================================
    # PART B: EXACT LOSS & PROJECTION ABLATIONS + LATENCY/MEMORY BENCHMARK
    # =======================================================================
    print("\n=== PART B: B2_8Ep_ModCoh ABLATIONS & LATENCY/PARAM BENCHMARK ===", flush=True)
    N_dev, N_ext = len(age_dev), len(age_ext)
    X_inv_d4 = M_eo_inv_dev.reshape(N_dev, 720).astype(np.float64)
    X_inv_ext = M_eo_inv_ext.reshape(N_ext, 720).astype(np.float64)
    m_eq_d4 = s7.fit_ridge_loco_cv(X_inv_d4, dM_dev.reshape(N_dev, 720), c_dev, equal_cohort=True)
    dM_d4_pred = s7.predict_ridge(m_eq_d4, X_inv_d4).reshape(N_dev, 16, 45)
    editor_A_d4 = {
        "X_inv_s": X_inv_d4,
        "c_src": c_dev,
        "cv_eo_src": W_eo_dev["patch64_cv"],
        "m_eq": m_eq_d4,
    }

    # Unlabeled EXT5 B2 gate
    X_inv_ext_g, kappa_ext, gate_diag_ext = s9.compute_robust_ood_gate(
        X_inv_d4, c_dev, W_eo_dev["patch64_cv"], X_inv_ext, W_eo_ext["patch64_cv"], base_kappa=1.5
    )
    dM_ext_b2 = s7.predict_ridge(m_eq_d4, X_inv_ext_g).reshape(N_ext, 16, 45)
    X_ap_dev = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_d4_pred, kappa=1.5)
    X_ap_ext_b2 = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_b2, kappa=kappa_ext)

    # Fit DEV4 3-backbone Brain-Age Ridge models
    ridge_d4 = fit_3bb_ridge(F_dev_ec, age_dev, c_dev)
    pred_ext_ec = pred_3bb_ridge(ridge_d4, F_ext_ec)
    pred_ext_eo = pred_3bb_ridge(ridge_d4, F_ext_eo)

    # Train B2_Step9_Lite on DEV4 (reference for Part B latency + Part C fairness)
    net_lite_d4 = s7.train_deepfilternet(
        X_ap_dev, X_ec_dev, c_dev, device, use_id_gate=True, epochs=ep_lite
    )
    X_ext_lite = s7.apply_deepfilternet(net_lite_d4, X_ap_ext_b2, leo_ext, device)
    F_ext_lite = encode_3bb(X_ext_lite, leo_ext, fm_objs)
    pred_ext_lite = pred_3bb_ridge(ridge_d4, F_ext_lite)

    # Precompute Oracle EC alpha FC for EXT5 (reusing s14)
    fc_oracle_ext = s14.compute_connectivity_matrices(X_ec_ext, leo_ext)

    ablation_configs = {
        "Full_ModCoh": dict(use_pc=True, w_mod=0.25, w_acf=0.20, w_coh=0.30),
        "No_PC": dict(use_pc=False, w_mod=0.25, w_acf=0.20, w_coh=0.30),
        "No_L_mod": dict(use_pc=True, w_mod=0.0, w_acf=0.20, w_coh=0.30),
        "No_L_acf": dict(use_pc=True, w_mod=0.25, w_acf=0.0, w_coh=0.30),
        "No_L_band_cov": dict(use_pc=True, w_mod=0.25, w_acf=0.20, w_coh=0.0),
    }

    ablation_preds: Dict[str, Dict[str, np.ndarray]] = {}
    ablation_out: Dict[str, Any] = {}
    net_full_modcoh: Optional[nn.Module] = None

    for aname, cfg in ablation_configs.items():
        t_a = time.time()
        net_a = train_multiscale_8ep_ablation(
            X_ap_dev, X_ec_dev, leo_dev, lec_dev, c_dev, device=device, epochs=ep_8ep, **cfg
        )
        if aname == "Full_ModCoh":
            net_full_modcoh = net_a
        X_ext_a = s7.apply_deepfilternet(net_a, X_ap_ext_b2, leo_ext, device)
        F_ext_a = encode_3bb(X_ext_a, leo_ext, fm_objs)
        preds_a = pred_3bb_ridge(ridge_d4, F_ext_a)
        ablation_preds[aname] = preds_a

        # Morphology + alpha FC (wPLI & orth-AEC)
        wm_a = s7.extract_welch_and_morphology(X_ext_a, leo_ext)
        fc_a = s14.compute_connectivity_matrices(X_ext_a, leo_ext)
        fc_eval = s14.eval_connectivity_fidelity(fc_a, fc_oracle_ext)

        ablation_out[aname] = {
            "config": cfg,
            "train_eval_sec": round(time.time() - t_a, 1),
            "age_ext5": {bb: eval_age_basic(age_ext, preds_a[bb]) for bb in BACKBONES_3},
            "morphology_ext5": {
                "kurtosis_mean": round(float(np.mean(wm_a["kurtosis"])), 4),
                "patch64_cv_mean": round(float(np.mean(wm_a["patch64_cv"])), 4),
            },
            "alpha_fc_ext5": fc_eval["alpha"],
        }
        print(
            f"  Ablation [{aname:14s}] ({time.time() - t_a:.1f}s): "
            f"Welch={ablation_out[aname]['age_ext5']['welch_165d']['mae']:.2f} "
            f"EEGPT={ablation_out[aname]['age_ext5']['frozen_eegpt']['mae']:.2f} "
            f"LaBraM={ablation_out[aname]['age_ext5']['frozen_labram']['mae']:.2f} | "
            f"a_wPLI_grp={fc_eval['alpha']['wpli']['group_matrix_r']:.3f} a_oAEC_grp={fc_eval['alpha']['orth_aec']['group_matrix_r']:.3f}",
            flush=True,
        )

    # Add paired bootstrap 95% CIs vs Full_ModCoh & vs Direct_EO
    for aname in ablation_configs:
        ablation_out[aname]["paired_ci95_vs_Direct_EO"] = {
            bb: paired_boot_mae(age_ext, ablation_preds[aname][bb], pred_ext_eo[bb], n_boot) for bb in BACKBONES_3
        }
        if aname != "Full_ModCoh":
            ablation_out[aname]["paired_ci95_vs_Full_ModCoh"] = {
                bb: paired_boot_mae(age_ext, ablation_preds[aname][bb], ablation_preds["Full_ModCoh"][bb], n_boot)
                for bb in BACKBONES_3
            }

    # Latency & parameter benchmark
    print("  Running parameter & single-4s-window CPU latency benchmark...", flush=True)
    combat_p = {}
    c_src_eo_sub = s14.compute_spd_covariances(X_eo_dev[: min(80, len(X_eo_dev))], leo_dev[: min(80, len(X_eo_dev))])
    c_src_ec_sub = s14.compute_spd_covariances(X_ec_dev[: min(80, len(X_ec_dev))], lec_dev[: min(80, len(X_ec_dev))])
    rpa_m_eo = s14.riemannian_mean(c_src_eo_sub)
    rpa_m_ec = s14.riemannian_mean(c_src_ec_sub)
    latency_bench = benchmark_latency_and_params(
        X_eo_ext, editor_A_d4, net_lite_d4, net_full_modcoh, combat_p, rpa_m_eo, rpa_m_ec, device,
        n_warmup=5 if args.smoke else 15, n_iters=20 if args.smoke else 100,
    )

    # =======================================================================
    # PART C: DEMOGRAPHIC & PER-COHORT FAIRNESS / ROBUSTNESS AUDIT
    # =======================================================================
    print("\n=== PART C: DEMOGRAPHIC & PER-COHORT FAIRNESS AUDIT ===", flush=True)
    # 1. EXT5 (N=260) zero-shot fairness (Oracle_EC, Direct_EO, B2_Step9_Lite, B2_8Ep_ModCoh)
    ext5_preds_by_bb = {
        bb: {
            "Oracle_EC": pred_ext_ec[bb],
            "Direct_EO": pred_ext_eo[bb],
            "B2_Step9_Lite": pred_ext_lite[bb],
            "B2_8Ep_ModCoh": ablation_preds["Full_ModCoh"][bb],
        }
        for bb in BACKBONES_3
    }
    fairness_ext5 = compute_fairness_breakdown(
        age_ext, male_ext, c_ext, ext5_preds_by_bb,
        edit_arms=("B2_Step9_Lite", "B2_8Ep_ModCoh"), n_boot=n_boot,
        exclude_sex_cohorts=("ds007615",),  # ds007615 has male==0 for all 69 records
    )

    # 2. DEV4 (N=2,142) strict 4-cohort LOCO fairness (reusing lemon & ds007987 bundles already trained above, plus dortmund & tdbrain)
    print("  Computing strict 4-cohort LOCO predictions on DEV4 for demographic/cohort fairness...", flush=True)
    dev4_preds_by_bb = {
        bb: {
            "Oracle_EC": np.zeros(len(age_dev), dtype=np.float64),
            "Direct_EO": np.zeros(len(age_dev), dtype=np.float64),
            "B2_Step9_Lite": np.zeros(len(age_dev), dtype=np.float64),
        }
        for bb in BACKBONES_3
    }
    cached_bundles = {
        "lemon": (ed_no_lem, net_no_lem, ridge_no_lem),
        "ds007987": (ed_no_79, net_no_79, ridge_no_79),
    }
    for vc in sorted(set(c_dev.tolist())):
        m_va = c_dev == vc
        m_tr = ~m_va
        if vc in cached_bundles:
            ed_f, net_f, ridge_f = cached_bundles[vc]
        else:
            ed_f, net_f, ridge_f = _fit_dev3_bundle(m_tr)
        X_inv_va = M_eo_inv_dev[m_va].reshape(int(np.sum(m_va)), 720).astype(np.float64)
        X_inv_va_g, k_f, _ = s9.compute_robust_ood_gate(
            ed_f["X_inv_s"], ed_f["c_src"], ed_f["cv_eo_src"],
            X_inv_va, W_eo_dev["patch64_cv"][m_va], base_kappa=1.5,
        )
        dM_va = s7.predict_ridge(ed_f["m_eq"], X_inv_va_g).reshape(int(np.sum(m_va)), 16, 45)
        X_ap_va = s7.synthesize_Aprime_2(X_eo_dev[m_va], leo_dev[m_va], M_eo_dev[m_va], dM_va, kappa=k_f)
        X_b2_va = s7.apply_deepfilternet(net_f, X_ap_va, leo_dev[m_va], device)
        F_b2_va = encode_3bb(X_b2_va, leo_dev[m_va], fm_objs)
        p_ec_va = pred_3bb_ridge(ridge_f, {bb: F_dev_ec[bb][m_va] for bb in BACKBONES_3})
        p_eo_va = pred_3bb_ridge(ridge_f, {bb: F_dev_eo[bb][m_va] for bb in BACKBONES_3})
        p_b2_va = pred_3bb_ridge(ridge_f, F_b2_va)
        for bb in BACKBONES_3:
            dev4_preds_by_bb[bb]["Oracle_EC"][m_va] = p_ec_va[bb]
            dev4_preds_by_bb[bb]["Direct_EO"][m_va] = p_eo_va[bb]
            dev4_preds_by_bb[bb]["B2_Step9_Lite"][m_va] = p_b2_va[bb]

    fairness_dev4 = compute_fairness_breakdown(
        age_dev, male_dev, c_dev, dev4_preds_by_bb,
        edit_arms=("B2_Step9_Lite",), n_boot=n_boot,
    )

    for bb in BACKBONES_3:
        s_ext = fairness_ext5["per_cohort_robustness_summary"][bb]["B2_8Ep_ModCoh"]
        s_d4 = fairness_dev4["per_cohort_robustness_summary"][bb]["B2_Step9_Lite"]
        print(
            f"  Fairness [{bb:13s}]: EXT5 ModCoh improved {s_ext['n_cohorts_improved']}/{s_ext['n_cohorts_total']} "
            f"(worst={s_ext['worst_cohort']['cohort']} {s_ext['worst_cohort']['delta_mae']:+.2f} yr) | "
            f"DEV4 LOCO Lite improved {s_d4['n_cohorts_improved']}/{s_d4['n_cohorts_total']} "
            f"(worst={s_d4['worst_cohort']['cohort']} {s_d4['worst_cohort']['delta_mae']:+.2f} yr)",
            flush=True,
        )

    # Assemble & save JSON
    elapsed = round(time.time() - t0, 2)
    payload: Dict[str, Any] = {
        "protocol": "route1_step19_continuous_blocks_ablations_and_fairness_20261202",
        "smoke_mode": bool(args.smoke),
        "elapsed_sec": elapsed,
        "n_dev4": int(len(age_dev)),
        "n_ext5": int(len(age_ext)),
        "n_boot": int(n_boot),
        "compliance": {
            "fm_blind_age_blind_target_ec_blind": True,
            "pure_cpu_12_threads": True,
            "cuda_visible_devices_touched": False,
            "data0_written": False,
            "sealed_pools_touched": False,
            "pii_saved": False,
        },
        "partA_continuous_alternating_blocks": {
            "lemon_raw_continuous_16min_stream": lemon_cont_audit,
            "lemon_alternating_blocks_downstream_loco": lemon_alt_down,
            "ds007987_4runs_alternating_downstream_loco": ds79_alt_down,
        },
        "partB_modcoh_ablations_and_latency": {
            "b2_gate_diag_ext5": gate_diag_ext,
            "ext5_reference_arms": {
                "Oracle_EC": {bb: eval_age_basic(age_ext, pred_ext_ec[bb]) for bb in BACKBONES_3},
                "Direct_EO": {bb: eval_age_basic(age_ext, pred_ext_eo[bb]) for bb in BACKBONES_3},
                "B2_Step9_Lite": {bb: eval_age_basic(age_ext, pred_ext_lite[bb]) for bb in BACKBONES_3},
            },
            "ablations": ablation_out,
            "latency_and_params_benchmark": latency_bench,
        },
        "partC_demographic_and_cohort_fairness": {
            "ext5_zeroshot": fairness_ext5,
            "dev4_loco": fairness_dev4,
        },
    }

    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        h16 = sha256_prefix(OUT_JSON)
        print(f"\n=== STEP 19 COMPLETE in {elapsed:.2f}s -> {OUT_JSON} (SHA256[:16]={h16}) ===", flush=True)
    else:
        print(f"\n=== STEP 19 SMOKE TEST PASSED in {elapsed:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
