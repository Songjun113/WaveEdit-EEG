#!/usr/bin/env python3
"""
Step 18: PsyEEG Mechanism Ablation (`Despike_Only_All` / `Hard_DtE_tau` / `Soft_pEO_DtE` vs `Blind_Edit_All`)
         + Full 5-Foundation-Model Hospital Validation (`EEGPT`, `LaBraM`, `BIOT`, `CBraMod`, `NeuroRVQ`) on GPU.

Scientific Goals:
  1. Disentangle why Step 17 `Blind_Edit_All` beat `Detect_then_Edit` on `welch_165d/si85d` while `Detect_then_Edit`
     beat `Blind_Edit_All` on `frozen_eegpt` and `frozen_labram` on `${WAVEEDIT_HOSPITAL_A_ROOT}`:
       - `Naive_All`        : raw unlabeled mixed recording
       - `Despike_Only_All` : ONLY short-window n_fft=64 MAD/tanh despiking on ALL windows (ZERO EO->EC translation!)
       - `Discard_EO`       : drop p_EO >= 0.5 windows (min-p_EO fallback)
       - `Hard_DtE_020`, `Hard_DtE_035`, `Hard_DtE_050`, `Hard_DtE_070`: threshold sweep tau in {0.20, 0.35, 0.50, 0.70}
       - `Soft_pEO_DtE`     : continuous soft probability gate `x_out = (1 - p_EO) * x_despike + p_EO * x_edit`
       - `Blind_Edit_All`   : full B2_Step9_Lite applied to ALL windows
  2. Complete ALL 5 frozen EEG Foundation Models (`EEGPT`, `LaBraM`, `BIOT`, `CBraMod`, `NeuroRVQ`) + 2 Welch backbones
     = 7 frozen backbones on stratified `N=2,000` real hospital first-visit patients (`seed=42`, ZERO PII):
       - Eval A: Cross-center zero-shot Brain-Age (`DEV4 EC -> PsyEEG`, ALL & High-EO `>=30%`)
       - Eval B: In-hospital 5-fold person-stratified CV Brain-Age
       - Eval C: In-hospital 5-fold person-stratified CV `Schizophrenia vs Anxiety`
     all with 2,000-draw person-paired Bootstrap 95% CIs.

Hard Boundaries:
  - NEVER sets or mutates `CUDA_VISIBLE_DEVICES` (launched via `gpu-queue`).
  - Strictly READ-ONLY on `/data0` and `${WAVEEDIT_HOSPITAL_A_ROOT}`; ZERO sealed pools; ZERO PII; ZERO manuscript edits.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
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

mne.set_log_level("ERROR")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402
import step16_info_increment_and_detect_then_edit as s16  # noqa: E402
import step17_psyeeg_9284_hospital_deployment as s17  # noqa: E402

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_JSON = RES_DIR / "step18_psyeeg_ablation_and_5fm.json"
PSYEEG_INDEX = Path("${WAVEEDIT_HOSPITAL_A_ROOT}/docs/eeg_index.csv")
PSYEEG_COLLATE = Path("${WAVEEDIT_HOSPITAL_A_ROOT}/collate")

SEED = 42
FM_NAMES = ("frozen_eegpt", "frozen_labram", "frozen_biot", "frozen_cbramod", "frozen_neurorvq")
BACKBONES = ("welch_165d", "welch_si85d", *FM_NAMES)
BB_DIMS = {"welch_165d": 165, "welch_si85d": 85, "frozen_eegpt": 512, "frozen_labram": 200, "frozen_biot": 256, "frozen_cbramod": 200, "frozen_neurorvq": 512}
ARMS = (
    "Naive_All",
    "Despike_Only_All",
    "Discard_EO",
    "Hard_DtE_020",
    "Hard_DtE_035",
    "Hard_DtE_050",
    "Hard_DtE_070",
    "Soft_pEO_DtE",
    "Blind_Edit_All",
)
TAU_ARMS = (("Hard_DtE_020", 0.20), ("Hard_DtE_035", 0.35), ("Hard_DtE_050", 0.50), ("Hard_DtE_070", 0.70))


# ---------------------------------------------------------------------------
# GPU Physics Helpers: Pure Despike (No EO->EC Translation) + All 5 FMs on GPU
# ---------------------------------------------------------------------------

@torch.no_grad()
def despike_only_torch(wins: torch.Tensor, win64: torch.Tensor, kappa: float = 1.5) -> torch.Tensor:
    """Pure short-window n_fft=64 MAD/tanh despiking on ALL windows (ZERO EO->EC spectral/neural translation)."""
    K, C, T = wins.shape
    S64 = torch.stft(wins.reshape(K * C, T), n_fft=64, hop_length=16, win_length=64, window=win64, return_complex=True)
    _, Fb, Tf = S64.shape
    S64 = S64.reshape(K, C, Fb, Tf)
    mag = torch.abs(S64)
    phase = S64 / mag.clamp(min=1e-12)
    flat_mag = mag.permute(1, 2, 0, 3).reshape(C, Fb, K * Tf)
    med = torch.median(flat_mag, dim=-1).values.reshape(1, C, Fb, 1)
    mad = (1.4826 * torch.median(torch.abs(flat_mag - med.reshape(C, Fb, 1)), dim=-1).values).clamp(min=1e-6).reshape(1, C, Fb, 1)
    tau = float(kappa) * mad
    mag_c = med + tau * torch.tanh((mag - med) / tau)
    x_c = torch.istft((mag_c * phase).reshape(K * C, Fb, Tf), n_fft=64, hop_length=16, win_length=64, window=win64, length=T).reshape(K, C, T)
    return x_c - x_c.mean(dim=1, keepdim=True)


@torch.no_grad()
def encode_all_5_fms_gpu(
    wins: torch.Tensor,
    lb_model: nn.Module,
    lb_chans: List[int],
    ep_model: nn.Module,
    ep_cids: torch.Tensor,
    m_200_256_t: torch.Tensor,
    biot_model: nn.Module,
    cbramod_model: nn.Module,
    nrvq_dec: nn.Module,
    nrvq_scale: float,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """Batched GPU encoding of `(K, 16, 800)` uV windows through ALL 5 frozen EEG FMs."""
    Z_ep, Z_lb = s17.encode_eegpt_labram_gpu(wins, lb_model, lb_chans, ep_model, ep_cids, m_200_256_t, batch_size=batch_size)
    K = wins.shape[0]
    w_np = wins.cpu().numpy()
    b_outs, c_outs, n_outs = [], [], []
    for st in range(0, K, batch_size):
        ed = min(st + batch_size, K)
        blk_np = w_np[st:ed]
        blk_t = wins[st:ed]

        # BIOT: 16 TCP bipolar pairs / 100.0
        xb = torch.from_numpy(s9.ch16_to_biot_bipolar(blk_np)).to(wins.device)
        b_outs.append(biot_model(xb, return_features=True)["features"])

        # CBraMod: native CH16 CAR / 100.0
        xc = (blk_t - blk_t.mean(dim=1, keepdim=True)) / 100.0
        fc = cbramod_model(xc, return_features=True)["features"]
        if fc.ndim == 4:
            fc = fc.mean(dim=(1, 2))
        elif fc.ndim == 3:
            fc = fc.mean(dim=1)
        c_outs.append(fc)

        # NeuroRVQ: CH16 -> TRACK_A_19 + CAR / global_scale_uv
        xn = torch.from_numpy(s9.ch16_to_tracka19_car(blk_np, nrvq_scale)).to(wins.device)
        ls = nrvq_dec.encode_zpre(xn)
        n_outs.append(torch.cat([lk.mean(dim=(2, 3)) for lk in ls], dim=-1))

    return {
        "frozen_eegpt": Z_ep,
        "frozen_labram": Z_lb,
        "frozen_biot": torch.cat(b_outs, dim=0).cpu().numpy().astype(np.float32),
        "frozen_cbramod": torch.cat(c_outs, dim=0).cpu().numpy().astype(np.float32),
        "frozen_neurorvq": torch.cat(n_outs, dim=0).cpu().numpy().astype(np.float32),
    }


def stratified_sample_psyeeg(rows: List[Dict[str, str]], n_target: int, seed: int = SEED) -> List[Dict[str, str]]:
    """Deterministic stratified sampling across diagnostic strata (preserves exact hospital distribution, includes all HC)."""
    rng = np.random.default_rng(seed)
    buckets: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        sc = r.get("source_cohorts", "").strip()
        key = sc if sc in ("焦虑", "精分", "抑郁", "双相", "强迫", "HC") else ("UNLABELED" if not sc else "OTHER")
        buckets[key].append(r)

    total = len(rows)
    selected: List[Dict[str, str]] = []
    # Always include all HC (n=59) if n_target >= 200, then proportional stratified sampling for the rest
    rem_target = n_target
    if "HC" in buckets and n_target >= 200:
        selected.extend(buckets["HC"])
        rem_target -= len(buckets["HC"])
        other_keys = [k for k in sorted(buckets.keys()) if k != "HC"]
        other_tot = sum(len(buckets[k]) for k in other_keys)
    else:
        other_keys = sorted(buckets.keys())
        other_tot = total

    for k in other_keys:
        b = buckets[k]
        nk = min(len(b), max(1, int(round(rem_target * len(b) / max(other_tot, 1)))))
        idx = rng.choice(len(b), size=nk, replace=False)
        selected.extend([b[i] for i in sorted(idx.tolist())])
    return selected[:n_target]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test on 60 patients")
    parser.add_argument("--n-sample", type=int, default=2000, help="Stratified first-visit PsyEEG sample size (default 2000)")
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU EDF workers (default 12)")
    parser.add_argument("--max-win", type=int, default=16, help="Uniformly strided windows/recording (default 16)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU (for fast smoke test when GPUs are busy)")
    args = parser.parse_args()

    t0 = time.time()
    if args.cpu:
        torch.set_num_threads(12)
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_target = 60 if args.smoke else int(args.n_sample)
    n_boot = 200 if args.smoke else 2000
    ep_lite = 4 if args.smoke else 20
    print(f"Step 18 (PsyEEG Mechanism Ablation + All 5 Frozen FMs) device={device}, smoke={args.smoke}, n_target={n_target}", flush=True)

    # =========================================================================
    # STAGE 1: 100% ZERO-SHOT SOURCE MODELS (STRICTLY PUBLIC DEV4 N=2,142)
    # =========================================================================
    t_s1 = time.time()
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    if args.smoke:
        kd = s7.subset_for_smoke(c_dev, 25)
        c_dev, age_dev, X_ec_dev, X_eo_dev, lec_dev, leo_dev = c_dev[kd], age_dev[kd], X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
    N_dev = len(age_dev)

    # 1a. DEV4 zero-shot 98-dim EC/EO detector
    ep_w, y_w, _, _ = s16.flatten_windows(X_ec_dev, lec_dev, X_eo_dev, leo_dev, c_dev)
    F_det_dev = s16.extract_window_detector_features(ep_w)
    det_mu = np.mean(F_det_dev, axis=0)
    det_sd = np.maximum(np.std(F_det_dev, axis=0), 1e-6)
    det_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=20261202)
    det_clf.fit(np.nan_to_num((F_det_dev - det_mu) / det_sd), y_w)

    # 1b. DEV4 equal-cohort Ridge + B2_Step9_Lite on GPU
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    X_inv_dev = M_eo_inv_dev.reshape(-1, 720).astype(np.float64)
    m_eq_all = s7.fit_ridge_loco_cv(X_inv_dev, dM_dev.reshape(-1, 720), c_dev, equal_cohort=True)
    dM_eq_dev = s7.predict_ridge(m_eq_all, X_inv_dev).reshape(N_dev, 16, 45)
    X_ap2_dev = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_eq_dev, kappa=1.5)

    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)
    src_cohs = sorted(set(c_dev.tolist()))
    mus_src = np.stack([np.mean(X_inv_dev[c_dev == c], axis=0) for c in src_cohs], axis=0)
    mu_src_eq = np.mean(mus_src, axis=0)
    sigma_src = float(np.sqrt(np.mean(np.sum((mus_src - mu_src_eq[None, :]) ** 2, axis=1))))
    cv_src_eq = float(np.mean([np.median(W_eo_dev["patch64_cv"][c_dev == c]) for c in src_cohs]))

    m_lite = s7.train_deepfilternet(X_ap2_dev, X_ec_dev, c_dev, device, use_id_gate=True, epochs=ep_lite)

    # 1c. Load ALL 5 Frozen FMs on GPU + fit DEV4 EC Brain-Age Ridge heads across ALL 7 backbones
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    m_200_256_t = m_200_256.to(device=device, dtype=torch.float32) if isinstance(m_200_256, torch.Tensor) else torch.from_numpy(np.asarray(m_200_256, dtype=np.float32)).to(device)
    if m_200_256_t.shape[0] != 800 and m_200_256_t.shape[1] == 800:
        m_200_256_t = m_200_256_t.T.contiguous()
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    wm = s17.build_torch_welch_masks(device)
    fm5_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256_t, biot_model, cbramod_model, nrvq_dec, nrvq_scale)

    dev_f_ec = {bb: [] for bb in BACKBONES}
    for i in range(N_dev):
        L = int(lec_dev[i])
        wt = torch.from_numpy(X_ec_dev[i, :L].astype(np.float32)).to(device)
        f165, f85 = s17.extract_welch_165_si85_torch(wt, wm)
        z5 = encode_all_5_fms_gpu(wt[:2], *fm5_args)
        dev_f_ec["welch_165d"].append(f165)
        dev_f_ec["welch_si85d"].append(f85)
        for fm in FM_NAMES:
            dev_f_ec[fm].append(z5[fm].mean(axis=0))
    dev_f_ec = {bb: np.stack(v, axis=0) for bb, v in dev_f_ec.items()}
    dev_age_heads = {bb: s7.fit_ridge_loco_cv(dev_f_ec[bb], age_dev, c_dev, equal_cohort=False) for bb in BACKBONES}
    print(f"  [Stage 1] Fitted DEV4 detector + B2_Step9_Lite + ALL 7 EC Brain-Age heads on {device} in {time.time()-t_s1:.1f}s.", flush=True)

    # =========================================================================
    # STAGE 2: STRATIFIED N=2,000 PSYEEG FIRST-VISIT SCAN + 9 ARMS x 7 BACKBONES
    # =========================================================================
    t_s2 = time.time()
    with open(PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    sel_rows = stratified_sample_psyeeg(all_rows, n_target=n_target, seed=SEED)

    def _norm_diag(s: str) -> int:
        s = s.strip()
        if not s:
            return s17.DIAG_TO_CODE["UNLABELED"]
        return s17.DIAG_TO_CODE.get(s, s17.DIAG_TO_CODE["COMORBID_OR_OTHER"])

    records_meta: List[Dict[str, Any]] = []
    for anon_pid, r in enumerate(sel_rows):
        pdir = PSYEEG_COLLATE / r["patient_id"].strip()
        if not pdir.is_dir():
            continue
        edfs = sorted(pdir.glob("*.edf"))
        if not edfs:
            continue
        ep_path = edfs[0]  # First visit strictly (100% person-unique!)
        sex_raw = r.get("sex", "").strip()
        male = 1 if sex_raw in ("男", "M", "1", "Male", "male") else (0 if sex_raw in ("女", "F", "0", "Female", "female") else -1)
        diag_c = _norm_diag(r.get("source_cohorts", ""))
        age_yr = -1.0
        bday_s = r.get("birthday", "").strip()
        if bday_s:
            m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ep_path.stem)
            if m_dt:
                try:
                    a_val = (datetime.strptime(m_dt.group(1), "%Y-%m-%d") - datetime.strptime(bday_s[:10], "%Y-%m-%d")).days / 365.25
                    if 3.0 <= a_val <= 105.0:
                        age_yr = float(a_val)
                except Exception:
                    pass
        records_meta.append({"rec_idx": len(records_meta), "age": age_yr, "male": male, "diag": diag_c, "edf_path": str(ep_path)})

    N_rec = len(records_meta)
    # Estimate unlabeled PsyEEG EO B2_RobustGated params from 200-recording unlabeled pilot (ZERO labels/EC/FM!)
    pilot_indices = list(range(0, N_rec, max(1, N_rec // 200)))[:200]
    pilot_M_eo_inv, pilot_cv64 = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(s17._worker_load_psyeeg_edf, [(i, records_meta[i]["edf_path"]) for i in pilot_indices]):
            if not res["ok"]:
                continue
            p_eo = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
            eo_m = p_eo >= 0.5
            if int(np.sum(eo_m)) < 2:
                continue
            w_eo = res["wins"][eo_m][:8]
            M_eo = s17.compute_mean_log_stft45_torch(torch.from_numpy(w_eo).to(device), wm["win200"]).cpu().numpy()
            pilot_M_eo_inv.append((M_eo - np.mean(M_eo)).reshape(-1))
            p64 = w_eo[:, :, :768].reshape(w_eo.shape[0], 16, 12, 64).std(axis=-1)
            pilot_cv64.append(float(np.median(p64.std(axis=-1) / (p64.mean(axis=-1) + 1e-6))))

    mu_psy_eo = np.mean(np.stack(pilot_M_eo_inv, axis=0), axis=0)
    delta_mu_psy = mu_psy_eo - mu_src_eq
    d_spec_psy = float(np.linalg.norm(delta_mu_psy))
    n_p_eo = float(len(pilot_M_eo_inv))
    alpha_spec_psy = min(0.5, (n_p_eo / (n_p_eo + 30.0)) * max(0.0, 1.0 - sigma_src / max(d_spec_psy, 1e-8)))
    cv_psy_med = float(np.median(pilot_cv64))
    r_cv_psy = cv_src_eq / max(cv_psy_med, 1e-4)
    r_eff_psy = 1.0 if abs(r_cv_psy - 1.0) <= 0.10 else (r_cv_psy - 0.10 if r_cv_psy > 1.10 else r_cv_psy + 0.10)
    kappa_psy = float(np.clip(1.5 * r_eff_psy, 1.2, 2.0))
    print(f"  [Stage 2] Queued {N_rec} stratified first-visit patients (alpha_spec={alpha_spec_psy:.3f}, kappa={kappa_psy:.3f}). Scanning...", flush=True)

    valid_mask = np.zeros(N_rec, dtype=bool)
    eo_frac_arr = np.zeros(N_rec, dtype=np.float32)
    feats_arm = {arm: {bb: np.zeros((N_rec, BB_DIMS[bb]), dtype=np.float32) for bb in BACKBONES} for arm in ARMS}

    chunk_size = 256
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ch_st in range(0, N_rec, chunk_size):
            ch_ed = min(ch_st + chunk_size, N_rec)
            tasks = [(i, records_meta[i]["edf_path"]) for i in range(ch_st, ch_ed)]
            for res in ex.map(s17._worker_load_psyeeg_edf, tasks):
                ri = res["rec_idx"]
                if not res["ok"]:
                    continue
                wins_all = res["wins"]
                W_tot = len(wins_all)
                p_eo_all = det_clf.predict_proba(np.nan_to_num((res["det_feats"] - det_mu) / det_sd))[:, 1]
                valid_mask[ri] = True
                eo_frac_arr[ri] = float(np.mean(p_eo_all >= 0.5))

                sel = np.linspace(0, W_tot - 1, args.max_win, dtype=int) if W_tot > args.max_win else np.arange(W_tot, dtype=int)
                w_sub = wins_all[sel]
                p_sub = p_eo_all[sel].astype(np.float32)  # (K,)

                wt_raw = torch.from_numpy(w_sub).to(device)
                wt_despike = despike_only_torch(wt_raw, wm["win64"], kappa=kappa_psy)

                M_sub = s17.compute_mean_log_stft45_torch(wt_raw, wm["win200"]).cpu().numpy()
                x_inv_gated = (M_sub - np.mean(M_sub)).reshape(1, 720).astype(np.float64) - alpha_spec_psy * delta_mu_psy[None, :]
                dM_hat_t = torch.from_numpy(s7.predict_ridge(m_eq_all, x_inv_gated).reshape(16, 45).astype(np.float32)).to(device)
                wt_ap2 = s17.synthesize_Aprime2_torch(wt_raw, dM_hat_t, wm["win64"], wm["win200"], kappa=kappa_psy)
                with torch.no_grad():
                    wt_edit = m_lite(wt_ap2)[0]

                # Continuous soft probability gate: (1 - p_EO) * despike + p_EO * edit
                p_t = torch.from_numpy(p_sub).to(device)[:, None, None]
                wt_soft = (1.0 - p_t) * wt_despike + p_t * wt_edit
                wt_soft = wt_soft - wt_soft.mean(dim=1, keepdim=True)

                # Encode 4 physical streams through ALL 5 frozen FMs on GPU
                z5_raw = encode_all_5_fms_gpu(wt_raw, *fm5_args)
                z5_desp = encode_all_5_fms_gpu(wt_despike, *fm5_args)
                z5_edit = encode_all_5_fms_gpu(wt_edit, *fm5_args)
                z5_soft = encode_all_5_fms_gpu(wt_soft, *fm5_args)

                # 1. Naive_All
                feats_arm["Naive_All"]["welch_165d"][ri], feats_arm["Naive_All"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_raw, wm)
                for fm in FM_NAMES:
                    feats_arm["Naive_All"][fm][ri] = z5_raw[fm].mean(axis=0)

                # 2. Despike_Only_All
                feats_arm["Despike_Only_All"]["welch_165d"][ri], feats_arm["Despike_Only_All"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_despike, wm)
                for fm in FM_NAMES:
                    feats_arm["Despike_Only_All"][fm][ri] = z5_desp[fm].mean(axis=0)

                # 3. Discard_EO
                ec_idx = np.where(p_sub < 0.5)[0]
                if len(ec_idx) == 0:
                    ec_idx = np.array([int(np.argmin(p_sub))], dtype=int)
                feats_arm["Discard_EO"]["welch_165d"][ri], feats_arm["Discard_EO"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_raw[ec_idx], wm)
                for fm in FM_NAMES:
                    feats_arm["Discard_EO"][fm][ri] = z5_raw[fm][ec_idx].mean(axis=0)

                # 4. Hard_DtE threshold sweep (tau in {0.20, 0.35, 0.50, 0.70})
                for arm_name, tau_v in TAU_ARMS:
                    is_eo = p_sub >= tau_v
                    eo_t = torch.from_numpy(is_eo).to(device)[:, None, None]
                    wt_h = torch.where(eo_t, wt_edit, wt_raw)
                    feats_arm[arm_name]["welch_165d"][ri], feats_arm[arm_name]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_h, wm)
                    for fm in FM_NAMES:
                        feats_arm[arm_name][fm][ri] = np.where(is_eo[:, None], z5_edit[fm], z5_raw[fm]).mean(axis=0)

                # 5. Soft_pEO_DtE
                feats_arm["Soft_pEO_DtE"]["welch_165d"][ri], feats_arm["Soft_pEO_DtE"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_soft, wm)
                for fm in FM_NAMES:
                    feats_arm["Soft_pEO_DtE"][fm][ri] = z5_soft[fm].mean(axis=0)

                # 6. Blind_Edit_All
                feats_arm["Blind_Edit_All"]["welch_165d"][ri], feats_arm["Blind_Edit_All"]["welch_si85d"][ri] = s17.extract_welch_165_si85_torch(wt_edit, wm)
                for fm in FM_NAMES:
                    feats_arm["Blind_Edit_All"][fm][ri] = z5_edit[fm].mean(axis=0)

            if (ch_ed % 512 == 0) or (ch_ed == N_rec):
                print(f"  [Stage 2] Processed {ch_ed}/{N_rec} patients (valid={int(valid_mask.sum())}) in {time.time()-t_s2:.1f}s.", flush=True)

    vm = valid_mask
    age_arr = np.array([records_meta[i]["age"] for i in range(N_rec)], dtype=np.float64)[vm]
    diag_arr = np.array([records_meta[i]["diag"] for i in range(N_rec)], dtype=np.int8)[vm]
    eo_frac = eo_frac_arr[vm]
    feats_arm = {arm: {bb: feats_arm[arm][bb][vm] for bb in BACKBONES} for arm in ARMS}
    N_valid = int(np.sum(vm))

    # =========================================================================
    # STAGE 3: EVAL A (ZERO-SHOT AGE), EVAL B (IN-HOSP AGE), EVAL C (SCHIZ vs ANX)
    # =========================================================================
    # Eval A: Zero-Shot Brain-Age (DEV4 EC -> PsyEEG N=2,000, ALL & High-EO >=30%)
    m_age = age_arr > 0
    y_age = age_arr[m_age]
    hi30 = eo_frac[m_age] >= 0.30
    eval_a: Dict[str, Any] = {"n_all": int(len(y_age)), "n_high_eo_ge30": int(np.sum(hi30)), "backbones": {}}
    for bb in BACKBONES:
        preds = {arm: s7.predict_ridge(dev_age_heads[bb], feats_arm[arm][bb][m_age]) for arm in ARMS}
        all_r = {arm: {"mae": round(float(np.mean(np.abs(y_age - preds[arm]))), 4), "r": round(float(np.corrcoef(y_age, preds[arm])[0, 1]), 4)} for arm in ARMS}
        all_b = {
            "Despike_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["Despike_Only_All"], preds["Naive_All"], n_boot),
            "Blind_vs_Despike": s17.paired_boot_mae_fast(y_age, preds["Blind_Edit_All"], preds["Despike_Only_All"], n_boot),
            "SoftDtE_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Naive_All"], n_boot),
            "SoftDtE_vs_Despike": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Despike_Only_All"], n_boot),
            "SoftDtE_vs_Hard050": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Hard_DtE_050"], n_boot),
            "SoftDtE_vs_Blind": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Blind_Edit_All"], n_boot),
            "Hard050_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["Hard_DtE_050"], preds["Naive_All"], n_boot),
        }
        hi_r, hi_b = {}, {}
        if int(np.sum(hi30)) >= 10:
            yh = y_age[hi30]
            hi_r = {arm: {"mae": round(float(np.mean(np.abs(yh - preds[arm][hi30]))), 4), "r": round(float(np.corrcoef(yh, preds[arm][hi30])[0, 1]), 4)} for arm in ARMS}
            hi_b = {
                "SoftDtE_vs_Naive": s17.paired_boot_mae_fast(yh, preds["Soft_pEO_DtE"][hi30], preds["Naive_All"][hi30], n_boot),
                "SoftDtE_vs_Despike": s17.paired_boot_mae_fast(yh, preds["Soft_pEO_DtE"][hi30], preds["Despike_Only_All"][hi30], n_boot),
                "Hard050_vs_Naive": s17.paired_boot_mae_fast(yh, preds["Hard_DtE_050"][hi30], preds["Naive_All"][hi30], n_boot),
            }
        eval_a["backbones"][bb] = {"all": all_r, "all_boot": all_b, "high_eo_ge30": hi_r, "high_eo_boot": hi_b}

    # Eval B: In-Hospital 5-Fold Person-Stratified CV Brain-Age
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    age_bins = np.clip(np.floor(y_age / 15.0).astype(int), 0, 5)
    sp_age = list(skf5.split(np.zeros(len(y_age)), age_bins))
    eval_b: Dict[str, Any] = {"n": int(len(y_age)), "backbones": {}}
    for bb in BACKBONES:
        preds = {arm: np.zeros(len(y_age), dtype=np.float64) for arm in ARMS}
        for itr, ite in sp_age:
            for arm in ARMS:
                X = feats_arm[arm][bb][m_age]
                m, mu, sd = s17.fit_ridge_fast(X[itr], y_age[itr])
                preds[arm][ite] = m.predict(np.nan_to_num((X[ite] - mu) / sd))
        res = {arm: {"mae": round(float(np.mean(np.abs(y_age - preds[arm]))), 4), "r": round(float(np.corrcoef(y_age, preds[arm])[0, 1]), 4)} for arm in ARMS}
        boot = {
            "Despike_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["Despike_Only_All"], preds["Naive_All"], n_boot),
            "SoftDtE_vs_Naive": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Naive_All"], n_boot),
            "SoftDtE_vs_Despike": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Despike_Only_All"], n_boot),
            "SoftDtE_vs_Hard050": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Hard_DtE_050"], n_boot),
            "SoftDtE_vs_Blind": s17.paired_boot_mae_fast(y_age, preds["Soft_pEO_DtE"], preds["Blind_Edit_All"], n_boot),
        }
        eval_b["backbones"][bb] = {"arms": res, "boot": boot}

    # Eval C: In-Hospital 5-Fold Person-Stratified CV Schizophrenia vs Anxiety
    m_sa = (diag_arr == 1) | (diag_arr == 0)
    y_sa = (diag_arr[m_sa] == 1).astype(int)
    eval_c: Dict[str, Any] = {"n": int(len(y_sa)), "n_schiz": int(np.sum(y_sa == 1)), "n_anx": int(np.sum(y_sa == 0)), "backbones": {}}
    if min(int(np.sum(y_sa == 0)), int(np.sum(y_sa == 1))) >= 5:
        sp_sa = list(skf5.split(np.zeros(len(y_sa)), y_sa))
        for bb in BACKBONES:
            probs = {arm: np.zeros(len(y_sa), dtype=np.float64) for arm in ARMS}
            for itr, ite in sp_sa:
                for arm in ARMS:
                    X = feats_arm[arm][bb][m_sa]
                    clf, mu, sd = s17.fit_logistic_fast(X[itr], y_sa[itr], seed=SEED)
                    probs[arm][ite] = clf.predict_proba(np.nan_to_num((X[ite] - mu) / sd))[:, 1]
            res = {arm: {"auroc": round(float(roc_auc_score(y_sa, probs[arm])), 4), "brier": round(float(brier_score_loss(y_sa, probs[arm])), 4)} for arm in ARMS}
            boot = {
                "Despike_vs_Naive": s17.paired_boot_auc_fast(y_sa, probs["Despike_Only_All"], probs["Naive_All"], n_boot),
                "SoftDtE_vs_Naive": s17.paired_boot_auc_fast(y_sa, probs["Soft_pEO_DtE"], probs["Naive_All"], n_boot),
                "SoftDtE_vs_Despike": s17.paired_boot_auc_fast(y_sa, probs["Soft_pEO_DtE"], probs["Despike_Only_All"], n_boot),
                "SoftDtE_vs_Hard050": s17.paired_boot_auc_fast(y_sa, probs["Soft_pEO_DtE"], probs["Hard_DtE_050"], n_boot),
                "SoftDtE_vs_Blind": s17.paired_boot_auc_fast(y_sa, probs["Soft_pEO_DtE"], probs["Blind_Edit_All"], n_boot),
            }
            eval_c["backbones"][bb] = {"arms": res, "boot": boot}

    out = {
        "protocol": "step18_psyeeg_ablation_and_5fm_20261202",
        "smoke": bool(args.smoke),
        "device": str(device),
        "n_valid": N_valid,
        "n_boot": int(n_boot),
        "elapsed_sec": round(time.time() - t0, 2),
        "b2_psyeeg_unlabeled_gate": {"alpha_spec": round(alpha_spec_psy, 4), "kappa": round(kappa_psy, 4), "d_spec": round(d_spec_psy, 4)},
        "eval_a_zeroshot_brain_age": eval_a,
        "eval_b_inhospital_age_5fold": eval_b,
        "eval_c_inhospital_schiz_vs_anx_5fold": eval_c,
    }
    if not args.smoke:
        RES_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size} bytes) in {out['elapsed_sec']}s.", flush=True)
    else:
        print(f"SMOKE TEST PASSED in {out['elapsed_sec']}s (JSON not overwritten).", flush=True)

    print("\n================ STEP 18 SUMMARY (ALL 7 BACKBONES) ================", flush=True)
    print("--- Eval A: Zero-Shot Brain-Age MAE (ALL) ---", flush=True)
    for bb in BACKBONES:
        a = eval_a["backbones"][bb]["all"]
        b = eval_a["backbones"][bb]["all_boot"]
        print(
            f"  [{bb:15s}] Naive={a['Naive_All']['mae']:.2f} Desp={a['Despike_Only_All']['mae']:.2f} Disc={a['Discard_EO']['mae']:.2f} "
            f"H020={a['Hard_DtE_020']['mae']:.2f} H035={a['Hard_DtE_035']['mae']:.2f} H050={a['Hard_DtE_050']['mae']:.2f} H070={a['Hard_DtE_070']['mae']:.2f} "
            f"Soft={a['Soft_pEO_DtE']['mae']:.2f} Blind={a['Blind_Edit_All']['mae']:.2f} | "
            f"Desp-N={b['Despike_vs_Naive']['delta_mae']:+.2f} Soft-N={b['SoftDtE_vs_Naive']['delta_mae']:+.2f}{b['SoftDtE_vs_Naive']['ci95']} Soft-Desp={b['SoftDtE_vs_Despike']['delta_mae']:+.2f}",
            flush=True,
        )
    print("--- Eval B: In-Hospital 5-Fold Brain-Age MAE ---", flush=True)
    for bb in BACKBONES:
        a = eval_b["backbones"][bb]["arms"]
        b = eval_b["backbones"][bb]["boot"]
        print(
            f"  [{bb:15s}] Naive={a['Naive_All']['mae']:.2f} Desp={a['Despike_Only_All']['mae']:.2f} H050={a['Hard_DtE_050']['mae']:.2f} "
            f"Soft={a['Soft_pEO_DtE']['mae']:.2f} Blind={a['Blind_Edit_All']['mae']:.2f} | "
            f"Desp-N={b['Despike_vs_Naive']['delta_mae']:+.3f} Soft-N={b['SoftDtE_vs_Naive']['delta_mae']:+.3f}{b['SoftDtE_vs_Naive']['ci95']} Soft-Desp={b['SoftDtE_vs_Despike']['delta_mae']:+.3f}",
            flush=True,
        )
    print(f"--- Eval C: In-Hospital 5-Fold Schiz vs Anx AUROC (N={eval_c['n']}) ---", flush=True)
    for bb in BACKBONES:
        if bb in eval_c["backbones"]:
            a = eval_c["backbones"][bb]["arms"]
            b = eval_c["backbones"][bb]["boot"]
            print(
                f"  [{bb:15s}] Naive={a['Naive_All']['auroc']:.4f} Desp={a['Despike_Only_All']['auroc']:.4f} H050={a['Hard_DtE_050']['auroc']:.4f} "
                f"Soft={a['Soft_pEO_DtE']['auroc']:.4f} Blind={a['Blind_Edit_All']['auroc']:.4f} | "
                f"Desp-N={b['Despike_vs_Naive']['delta_auroc']:+.4f} Soft-N={b['SoftDtE_vs_Naive']['delta_auroc']:+.4f}{b['SoftDtE_vs_Naive']['auroc_ci95']} Soft-Desp={b['SoftDtE_vs_Despike']['delta_auroc']:+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
