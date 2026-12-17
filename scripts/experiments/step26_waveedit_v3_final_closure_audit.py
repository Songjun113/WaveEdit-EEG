#!/usr/bin/env python3
"""
Step 26 (Final Closure Audit — STRICTLY ZERO EDITOR RETRAINING, Frozen `waveedit_v3_dev4_locked.pt`, `weights_only=True`):

Completes 4 targeted closure audits before freezing all experimental evidence for manuscript Results outlining:
  1. EXT5 (N=260) Ground-Truth Attribution on Native EC AND Native EO (same subjects, ALL 10 models):
       Compares `Raw`, `Despike_Only`, `Blind_WaveEdit_v3`, `Hard_DtE_050`, and `Soft_pEO_DtE_WaveEdit_v3`
       with 2,000-draw paired bootstrap 95% CIs, BH-FDR, `>2 yr` & `>5 yr` harm/benefit rates, `P95` abs error,
       and net gain rates — directly attributing true-EC mis-editing cost vs true-EO repair retention.
  2. LEMON 16-Minute Continuous Alternating EC/EO Streams (N=40):
       Evaluates LEMON-excluded 3-cohort zero-shot detector (Raw 4s vs Causal 3-window smoothing + block-switch
       latency) and compares `Raw_Mixed_Stream`, `Despike_Only`, `Blind_WaveEdit_v3`, `Hard_DtE_050` (Raw & Causal3),
       and `Soft_pEO_DtE` (Raw & Causal3) vs each subject's `Oracle_EC_Blocks` on SPD Manifold (All / True-EC / True-EO),
       individual neurophysiology (IAF/Peak/Gradient), and cross-block identity retrieval (8 feature backbones).
       *Truth boundary explicitly recorded*: detector & SPD reference exclude LEMON; frozen DEV4 WaveEdit-v3 weights
       included LEMON sub8 in 4-cohort pretraining (loaded bit-identically with zero retraining per user request).
  3. Frozen WaveEdit-v3 Single-Recording Inference Latency (8 windows / 32 s):
       Timed end-to-end (plus stage breakdown) on CPU (strictly 4 threads, 40 runs after 5 warm-ups) AND A800 GPU
       (CUDA-synchronized, 50 runs after 10 warm-ups): median, P95, mean, IQR, and real-time speedup factor.
  4. Three Zero-Retraining Closure Audits:
       4A. EXT5 Per-Center Brain-Age MAE across all 5 zero-exposure cohorts (`ds007615`, `wang`, `ds003490`,
           `ds007176`, `ds004902`) × ALL 10 models × ALL 10 arms (`Oracle`, `Raw`, `FastICA`, `ASR`, `Despike`,
           `Base_A`, `CycleGAN`, `VQ_VAE`, `sCFM`, `WaveEdit_ZS`).
       4B. `osf_f6pw3` (N=43 v0) complete `Z7` Biometric Identity Top-1/Top-5 for `EEGNet` & `ShallowConvNet`
           (completing all 10 models alongside Step 25A's 8 feature backbones).
       4C. Family-wise BH-FDR + `>5 yr` harm rate & `P95` summary ledger across ALL existing Stage 1 (`Step 24E`)
           and Stage 2 (`Step 25A`, `Step 25B`) clinical and hospital tasks.

Hard Boundaries:
  - Launched via `gpu-queue`; NEVER mutates `CUDA_VISIBLE_DEVICES`.
  - ZERO retraining of any waveform editor; strictly loads `waveedit_v3_dev4_locked.pt` via `weights_only=True`.
  - Read-only on `/data0`, `${WAVEEDIT_HOSPITAL_A_ROOT}`, and sealed pools; ZERO edits to `spec/decisions.md` or `manuscripts/`; ZERO PII.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step19_continuous_blocks_ablations_and_fairness as s19
import step20b_patch_step14_and_step19 as s20b
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24
import step24b_qc_equivariant_check as q_eq
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24d2_waveedit_v3_pareto_audit as d2
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step25a_xyz_stage2_clinical_and_osf_confirmatory as s25a
import step25b_xyz_stage2_psyeeg_and_scaling_curve as s25b

SEED = 20261204
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
LEMON_RAW_DIR = Path("${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/lemon/EEG_Raw_BIDS_ID")

ATTR_ARMS = ("Raw", "Despike_Only", "Blind_WaveEdit_v3", "Hard_DtE_050", "Soft_pEO_DtE_WaveEdit_v3")
LEMON_ARMS = (
    "Raw_Mixed_Stream",
    "Despike_Only",
    "Blind_WaveEdit_v3",
    "Hard_DtE_050_Raw",
    "Hard_DtE_050_Causal3",
    "Soft_pEO_DtE_Raw",
    "Soft_pEO_DtE_Causal3",
)


def compute_full_risk_and_boot(
    age_true: np.ndarray, pred_arm: np.ndarray, pred_raw: np.ndarray, n_boot: int, seed: int
) -> Dict[str, Any]:
    """Full MAE, r, P95, >2 yr / >5 yr harm & benefit rates, net gain, and paired bootstrap CI vs Raw."""
    ae_a = np.abs(pred_arm - age_true)
    ae_r = np.abs(pred_raw - age_true)
    delta = ae_a - ae_r
    bt = s24.paired_boot_diff(ae_a, ae_r, n_boot=n_boot, seed=seed)
    return {
        "mae": round(float(np.mean(ae_a)), 4),
        "r": round(float(np.corrcoef(pred_arm, age_true)[0, 1]), 4) if float(np.std(pred_arm)) > 1e-8 else 0.0,
        "p95_abs_err": round(float(np.percentile(ae_a, 95)), 4),
        "delta_mae_vs_raw": bt["delta"],
        "ci95_vs_raw": bt["ci95"],
        "p_boot_vs_raw": bt["p_boot"],
        "harm_gt2_rate": round(float(np.mean(delta > 2.0)), 4),
        "harm_gt5_rate": round(float(np.mean(delta > 5.0)), 4),
        "benefit_gt2_rate": round(float(np.mean(delta < -2.0)), 4),
        "benefit_gt5_rate": round(float(np.mean(delta < -5.0)), 4),
        "net_gt2_gain_rate": round(float(np.mean(delta < -2.0) - np.mean(delta > 2.0)), 4),
        "net_gt5_gain_rate": round(float(np.mean(delta < -5.0) - np.mean(delta > 5.0)), 4),
    }


def _weighted_log_stft_45(wins: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Compute (16, 45) weighted mean log-STFT magnitude (1..45 Hz, n_fft=200) matching s7.compute_mean_log_stft_45."""
    K = len(wins)
    if weights is None or float(np.sum(weights)) < 1e-6:
        return s7.compute_mean_log_stft_45(wins[None], np.array([K], dtype=np.int32))[0]
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(np.sum(w))
    # Compute per-window log-STFT identically to s7
    per_w = np.stack([s7.compute_mean_log_stft_45(wins[k : k + 1][None], np.array([1], dtype=np.int32))[0] for k in range(K)], axis=0)
    return np.tensordot(w, per_w, axes=(0, 0)).astype(np.float64)


def edit_stream_with_frozen_v3(
    wins_np: np.ndarray,
    bundle: Dict[str, Any],
    device: torch.device,
    spec_weights: np.ndarray | None = None,
    precomp_per_w: np.ndarray | None = None,
    precomp_desp: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply frozen single-subject WaveEdit-v3 to `(K, 16, 800)` uV windows -> returns `(w_despike, w_edit_v3)`.
    If `spec_weights` (e.g. detector p_EO weights) is supplied, estimates the recording's EO spectral profile
    via `spec_weights`-weighted mean (label-free, prevents EC dilution on 50/50 alternating streams).
    """
    K = int(wins_np.shape[0])
    X_1 = wins_np[None, :, :, :].astype(np.float32)
    L_1 = np.array([K], dtype=np.int32)
    cfg = bundle.get("config", s24e.V3_CONFIG)

    if precomp_desp is not None:
        w_desp = precomp_desp
    else:
        w_desp = s24.apply_car(s7.apply_short_window_compression(X_1, L_1, kappa=cfg["despike_kappa_fwd"]), L_1)[0]

    if precomp_per_w is not None:
        if spec_weights is None or float(np.sum(spec_weights)) < 1e-6:
            M_eo = np.mean(precomp_per_w, axis=0, keepdims=True).astype(np.float64)
        else:
            w = np.asarray(spec_weights, dtype=np.float64)
            w = w / float(np.sum(w))
            M_eo = np.tensordot(w, precomp_per_w, axes=(0, 0))[None, :, :].astype(np.float64)
    else:
        M_eo = _weighted_log_stft_45(wins_np, spec_weights)[None, :, :]  # (1, 16, 45)
    M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
    dM_r = s7.predict_ridge(bundle["m_r_tr"], M_eo_inv_3d.reshape(1, 720)).reshape(1, 16, 45)
    dM_m = d2.predict_resmlp_1hz(bundle["resmlp_fwd"], bundle["mu_x_fwd"], bundle["sd_x_fwd"], M_eo_inv_3d, dM_r, device)
    dM_cal = s21.apply_alpha_var_calib(dM_m, bundle["mu_cal_fwd"], bundle["sc_cal_fwd"])
    X_mlp = s7.synthesize_Aprime_2(X_1, L_1, M_eo, dM_cal, kappa=cfg["despike_kappa_fwd"])
    X_f05 = d2.apply_controlled_det_flow(bundle["m_flow_fwd"], X_mlp, L_1, device, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
    w_edit = q_eq.apply_waveedit_equiv(bundle["m_we"], X_f05, L_1, device)[0]
    w_edit = w_edit - w_edit.mean(axis=1, keepdims=True)  # Explicit CAR parity (M1)
    return w_desp.astype(np.float32), w_edit.astype(np.float32)


def benchmark_latency_cpu_and_gpu(
    sample_wins: np.ndarray, ckpt_path: Path, det_clf: LogisticRegression, det_mu: np.ndarray, det_sd: np.ndarray,
    device_gpu: torch.device, n_cpu: int = 40, n_gpu: int = 50
) -> Dict[str, Any]:
    """
    Exact end-to-end single-recording (8 windows / 32s) latency benchmark of frozen WaveEdit-v3 AND full
    Soft_pEO_DtE_WaveEdit_v3 (incl. 98-dim detector + despike + soft blend) on CPU (4 threads, interop=1)
    and GPU (CUDA-synchronized, `torch.inference_mode()`), with stage-by-stage breakdown.
    """
    assert sample_wins.shape == (8, 16, 800)

    def _run_timed(dev: torch.device, n_warm: int, n_runs: int) -> Dict[str, Any]:
        b = s24e.load_waveedit_v3_checkpoint(ckpt_path, dev)
        cfg = b.get("config", s24e.V3_CONFIG)
        X_1 = sample_wins[None].astype(np.float32)
        L_1 = np.array([8], dtype=np.int32)
        use_cuda = dev.type == "cuda"

        def _sync():
            if use_cuda:
                torch.cuda.synchronize(dev)

        def _one_call() -> Tuple[float, float, float, float, float]:
            with torch.inference_mode():
                _sync()
                t_s = time.perf_counter()
                # Stage 1a: Fine 1 Hz spectral extraction + Ridge + ResMLP_1Hz + VarCalib + Despike/A'-2
                M_eo = s7.compute_mean_log_stft_45(X_1, L_1)
                M_eo_inv_3d = M_eo - np.mean(M_eo, axis=(1, 2), keepdims=True)
                dM_r = s7.predict_ridge(b["m_r_tr"], M_eo_inv_3d.reshape(1, 720)).reshape(1, 16, 45)
                dM_m = d2.predict_resmlp_1hz(b["resmlp_fwd"], b["mu_x_fwd"], b["sd_x_fwd"], M_eo_inv_3d, dM_r, dev)
                dM_cal = s21.apply_alpha_var_calib(dM_m, b["mu_cal_fwd"], b["sc_cal_fwd"])
                X_mlp = s7.synthesize_Aprime_2(X_1, L_1, M_eo, dM_cal, kappa=cfg["despike_kappa_fwd"])
                _sync()
                t_1a = time.perf_counter()
                # Stage 1b: Non-overlapping >=15.6 Hz 8-step deterministic residual STFT flow
                X_fl = d2.apply_controlled_det_flow(b["m_flow_fwd"], X_mlp, L_1, dev, mode=cfg["flow_mode"], n_steps=cfg["flow_n_steps"])
                _sync()
                t_1b = time.perf_counter()
                # Stage 2: Scale-equivariant consistency-constrained complex DeepFilterNet
                w_ed = q_eq.apply_waveedit_equiv(b["m_we"], X_fl, L_1, dev)[0]
                _sync()
                t_2 = time.perf_counter()
                # Extra overhead for full Soft_pEO_DtE_WaveEdit_v3 (detector + despike + soft blend)
                fi = s16.extract_window_detector_features(sample_wins)
                pi = det_clf.predict_proba(np.nan_to_num((fi - det_mu) / det_sd))[:, 1].astype(np.float32)
                w_dp = s24.apply_car(s7.apply_short_window_compression(X_1, L_1, kappa=cfg["despike_kappa_fwd"]), L_1)[0]
                _ = (1.0 - pi[:, None, None]) * w_dp + pi[:, None, None] * w_ed
                _sync()
                t_soft = time.perf_counter()
            return (
                (t_2 - t_s) * 1000.0,
                (t_1a - t_s) * 1000.0,
                (t_1b - t_1a) * 1000.0,
                (t_2 - t_1b) * 1000.0,
                (t_soft - t_s) * 1000.0,
            )

        for _ in range(n_warm):
            _one_call()
        t_tot, t_s1a, t_s1b, t_s2, t_soft_all = [], [], [], [], []
        for _ in range(n_runs):
            a, b1, b2, c, s_all = _one_call()
            t_tot.append(a); t_s1a.append(b1); t_s1b.append(b2); t_s2.append(c); t_soft_all.append(s_all)

        def _stats(arr: List[float]) -> Dict[str, float]:
            v = np.array(arr, dtype=np.float64)
            return {
                "median_ms": round(float(np.median(v)), 2),
                "p95_ms": round(float(np.percentile(v, 95)), 2),
                "mean_ms": round(float(np.mean(v)), 2),
                "iqr_ms": round(float(np.percentile(v, 75) - np.percentile(v, 25)), 2),
            }

        tot_s = _stats(t_tot)
        soft_s = _stats(t_soft_all)
        return {
            "device": str(dev),
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "n_warmup": int(n_warm),
            "n_timed_runs": int(n_runs),
            "recording_duration_ms": 32000.0,
            "total_e2e_waveedit_v3": tot_s,
            "realtime_speedup_waveedit_v3_median": round(32000.0 / max(tot_s["median_ms"], 1e-6), 1),
            "total_e2e_soft_dte_waveedit_v3": soft_s,
            "realtime_speedup_soft_dte_median": round(32000.0 / max(soft_s["median_ms"], 1e-6), 1),
            "stage1a_1hz_resmlp_despike": _stats(t_s1a),
            "stage1b_hi_detflow_8step": _stats(t_s1b),
            "stage2_complex_dfn": _stats(t_s2),
        }

    torch.set_num_threads(4)
    cpu_res = _run_timed(torch.device("cpu"), n_warm=5, n_runs=n_cpu)
    gpu_res = _run_timed(device_gpu, n_warm=10, n_runs=n_gpu) if device_gpu.type == "cuda" else None
    return {"recording_shape": [8, 16, 800], "cpu_4threads": cpu_res, "gpu_cuda": gpu_res}


def summarize_existing_stage12_fdr_and_tail_risk() -> Dict[str, Any]:
    """
    Item 4C: Zero-recomputation family-wise BH-FDR + `>5 yr` harm & `P95` summary ledger across
    existing locked Stage 1 (`Step 24E`) and Stage 2 (`Step 25A`, `Step 25B`) JSONs.
    """
    out: Dict[str, Any] = {}
    p24e = RES_DIR / "step24e_xyz_stage1_waveedit_v3_locked.json"
    p25a = RES_DIR / "step25a_xyz_stage2_clinical_and_osf_confirmatory.json"
    p25b = RES_DIR / "step25b_xyz_stage2_psyeeg_and_scaling.json"

    assert p24e.exists() and p25a.exists() and p25b.exists(), f"Missing Stage 1/2 locked JSONs: {p24e.exists()}, {p25a.exists()}, {p25b.exists()}"
    d24 = json.loads(p24e.read_text(encoding="utf-8"))
    d25a = json.loads(p25a.read_text(encoding="utf-8"))
    clinical_tasks = [
        ("Z2_ds004902_sleep_eo2ec", d24["z2_ds004902_sleep_dep_all10"]),
        ("Z4_tdbrain_adhd_eo2ec", d24["z4_tdbrain_adhd_eo2ec_all10"]),
        ("Z4_tdbrain_adhd_ec2eo", d24["z4_tdbrain_adhd_ec2eo_all10"]),
        ("Z1a_ds003490_pd_vs_hc_eo2ec", d25a["z1a_ds003490_pd_vs_hc_all10"]),
        ("Z1b_ds003490_pd_med_eo2ec", d25a["z1b_ds003490_pd_med_on_vs_off_all10"]),
        ("Z3a_tdbrain_smc_eo2ec", d25a["z3a_tdbrain_smc_vs_hc_all10"]),
        ("Z3b_tdbrain_any_clinical_eo2ec", d25a["z3b_tdbrain_any_clinical_vs_hc_all10"]),
        ("Z5a_tdbrain_mdd_eo2ec", d25a["z5a_tdbrain_mdd_eo2ec_all10"]),
        ("Z5a_tdbrain_mdd_ec2eo", d25a["z5a_tdbrain_mdd_ec2eo_all10"]),
        ("Z5b_osf_f6pw3_resp_eo2ec", d25a["z5b_osf_f6pw3_responder_eo2ec_all10"]),
        ("Z5b_osf_f6pw3_resp_ec2eo", d25a["z5b_osf_f6pw3_responder_ec2eo_all10"]),
    ]

    key_comps = ("Raw_Mismatched", "FastICA_EOG", "ASR", "Despike_Only", "Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM", "ComBat_Patched", "Feat_MeanShift")
    g_auc_keys, g_auc_p = [], []
    g_br_keys, g_br_p = [], []
    clin_table: Dict[str, Any] = {}

    for tname, tdict in clinical_tasks:
        clin_table[tname] = {}
        for comp in key_comps:
            tk_auc_p, tk_br_p, bbs_here = [], [], []
            for bb in s24.ALL_10_MODELS:
                bk = f"WaveEdit_ZS_vs_{comp}"
                assert bb in tdict and bk in tdict[bb]["boot"], f"Missing clinical FDR cell: {tname} / {bb} / {bk}"
                binfo = tdict[bb]["boot"][bk]
                # Assert sign convention: delta = WaveEdit_ZS - comp (4C verification!)
                exp_da = tdict[bb]["arms"]["WaveEdit_ZS"]["auroc"] - tdict[bb]["arms"][comp]["auroc"]
                exp_db = tdict[bb]["arms"]["WaveEdit_ZS"]["brier"] - tdict[bb]["arms"][comp]["brier"]
                assert abs(float(binfo["delta_auc"]) - exp_da) < 1e-2, f"Sign mismatch AUC in {tname}/{bb}/{comp}"
                assert abs(float(binfo["delta_brier"]) - exp_db) < 1e-2, f"Sign mismatch Brier in {tname}/{bb}/{comp}"
                bbs_here.append(bb)
                pa = float(binfo["p_auc"])
                pb = float(binfo["p_brier"])
                tk_auc_p.append(pa)
                tk_br_p.append(pb)
                g_auc_keys.append((tname, comp, bb))
                g_auc_p.append(pa)
                g_br_keys.append((tname, comp, bb))
                g_br_p.append(pb)
            qa_w = s24.bh_fdr(tk_auc_p)
            qb_w = s24.bh_fdr(tk_br_p)
            n_auc_win_fdr = 0
            n_br_win_fdr = 0
            per_bb = {}
            for bb, pa, pb, qaw, qbw in zip(bbs_here, tk_auc_p, tk_br_p, qa_w, qb_w):
                binfo = tdict[bb]["boot"][f"WaveEdit_ZS_vs_{comp}"]
                da = float(binfo["delta_auc"])
                db = float(binfo["delta_brier"])
                if qaw < 0.05 and da > 0:
                    n_auc_win_fdr += 1
                if qbw < 0.05 and db < 0:
                    n_br_win_fdr += 1
                per_bb[bb] = {
                    "delta_auc": da, "auc_ci95": binfo["auc_ci95"], "p_auc": pa, "q_fdr_10model_per_task_comp_auc": round(float(qaw), 6),
                    "delta_brier": db, "brier_ci95": binfo["brier_ci95"], "p_brier": pb, "q_fdr_10model_per_task_comp_brier": round(float(qbw), 6),
                }
            clin_table[tname][comp] = {
                "n_10model_fdr_auc_wins": n_auc_win_fdr,
                "n_10model_fdr_brier_wins": n_br_win_fdr,
                "per_model": per_bb,
            }
    assert len(g_auc_p) == 11 * 10 * 10, f"Expected 1100 clinical tests, got {len(g_auc_p)}"

    # Attach global cross-task clinical family BH-FDR
    if g_auc_p:
        for (tname, comp, bb), qg in zip(g_auc_keys, s24.bh_fdr(g_auc_p)):
            clin_table[tname][comp]["per_model"][bb]["q_fdr_global_clinical_auc"] = round(float(qg), 6)
        for (tname, comp, bb), qg in zip(g_br_keys, s24.bh_fdr(g_br_p)):
            clin_table[tname][comp]["per_model"][bb]["q_fdr_global_clinical_brier"] = round(float(qg), 6)
        # Recompute global FDR win counts per task x comp
        for tname, comp_d in clin_table.items():
            for comp, info in comp_d.items():
                info["n_global_clinical_fdr_auc_wins"] = sum(
                    1 for v in info["per_model"].values() if v["q_fdr_global_clinical_auc"] < 0.05 and v["delta_auc"] > 0
                )
                info["n_global_clinical_fdr_brier_wins"] = sum(
                    1 for v in info["per_model"].values() if v["q_fdr_global_clinical_brier"] < 0.05 and v["delta_brier"] < 0
                )
    out["clinical_tasks_bh_fdr"] = {
        "n_tasks": len(clinical_tasks),
        "n_global_auc_tests": len(g_auc_p),
        "n_global_brier_tests": len(g_br_p),
        "tasks": clin_table,
    }

    # 2. Hospital Z8 PsyEEG family BH-FDR + full >2yr / >5yr / P95 table
    if p25b.exists():
        d25b = json.loads(p25b.read_text(encoding="utf-8"))
        psy_ba = d25b["z8_psyeeg_brain_age_and_tail_risk_all10"]
        psy_summary: Dict[str, Any] = {}
        for split_name in ("all_patients", "high_eo_ge30"):
            sub = psy_ba[split_name]
            comps_p = ("Raw_Unannotated", "FastICA_EOG", "ASR", "Despike_Only", "Blind_WaveEdit_v3")
            g_keys, g_p = [], []
            for bb in s24.ALL_10_MODELS:
                for comp in comps_p:
                    g_keys.append((bb, comp))
                    g_p.append(float(sub[bb]["boot"][f"Soft_DtE_vs_{comp}"]["p_boot"]))
            q_all = s24.bh_fdr(g_p)
            q_map = {k: round(float(qv), 6) for k, qv in zip(g_keys, q_all)}
            per_model = {}
            fdr_wins = {c: 0 for c in comps_p}
            for bb in s24.ALL_10_MODELS:
                arms_r = {}
                for a, av in sub[bb]["arms"].items():
                    arms_r[a] = {
                        "mae": av["mae"], "p95_abs_err": av["p95_abs_err"],
                        "harm_gt2_rate": av["harm_gt2_rate"], "harm_gt5_rate": av["harm_gt5_rate"],
                        "benefit_gt2_rate": av["benefit_gt2_rate"], "benefit_gt5_rate": av["benefit_gt5_rate"],
                        "net_gt2_gain_rate": av["net_gt2_gain_rate"],
                    }
                boots_r = {}
                for comp in comps_p:
                    bt = sub[bb]["boot"][f"Soft_DtE_vs_{comp}"]
                    qg = q_map[(bb, comp)]
                    if qg < 0.05 and float(bt["delta"]) < 0:
                        fdr_wins[comp] += 1
                    boots_r[f"Soft_DtE_vs_{comp}"] = {
                        "delta_mae": bt["delta"], "ci95": bt["ci95"], "p_boot": bt["p_boot"], "q_fdr_50": qg,
                    }
                per_model[bb] = {"arms_tail_risk": arms_r, "boot_fdr": boots_r}
            psy_summary[split_name] = {
                "n_tests_family": len(g_p),
                "soft_dte_fdr_q05_wins_by_comp": fdr_wins,
                "per_model": per_model,
            }
        out["psyeeg_z8_bh_fdr_and_tail_risk"] = psy_summary
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 26: Final Closure Audit (Zero Editor Retraining) | device={device} | smoke={args.smoke} ===", flush=True)

    s24.train_eeg_cnn = s24c.train_cnn_unified
    assert s24.train_eeg_cnn is s24c.train_cnn_unified

    ep_cnn = 4 if args.smoke else 35
    n_boot = 200 if args.smoke else 2000
    n_lemon_max = 6 if args.smoke else 40
    n_lat_cpu = 5 if args.smoke else 40
    n_lat_gpu = 10 if args.smoke else 50

    dev4_ckpt_p = CKPT_DIR / "waveedit_v3_dev4_locked.pt"
    assert dev4_ckpt_p.exists(), f"Missing locked DEV4 checkpoint: {dev4_ckpt_p}"
    dev4_sha = s24e.sha256_file(dev4_ckpt_p)
    bundle_dev4 = s24e.load_waveedit_v3_checkpoint(dev4_ckpt_p, device)
    print(f"  Loaded frozen DEV4 checkpoint (`weights_only=True`, SHA[:16]={dev4_sha[:16]}, flow_mode={bundle_dev4['config']['flow_mode']})", flush=True)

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

    ok_dev = bundle_dev4["ok_mask"]
    assert len(ok_dev) == len(c_dev)
    ok_idx = np.where(ok_dev)[0]
    if args.smoke:
        ok_idx = ok_idx[s7.subset_for_smoke(c_dev[ok_idx], 24)]

    X_ec_s, X_eo_s, lec_s, leo_s = s24.apply_car(X_ec_dev[ok_idx], lec_dev[ok_idx]), s24.apply_car(X_eo_dev[ok_idx], leo_dev[ok_idx]), lec_dev[ok_idx], leo_dev[ok_idx]
    c_s, age_s, pid_s = c_dev[ok_idx], age_dev[ok_idx], pid_dev[ok_idx]

    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = s24.apply_car(e5["X_ec_sub8"], e5["len_ec_sub8"].astype(int)), s24.apply_car(e5["X_eo_sub8"], e5["len_eo_sub8"].astype(int))
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)
    assert np.all((lec_ext > 0) & (leo_ext > 0)), "Zero-length EXT5 subject found (M8)!"
    if args.smoke:
        ke = s7.subset_for_smoke(c_ext, 8)
        c_ext, age_ext, X_ec_ext, X_eo_ext, lec_ext, leo_ext = c_ext[ke], age_ext[ke], X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    # Precompute clean DEV4 EC SPD ref, 8 feature backbones, 8 Brain-Age Ridge heads, and 2 converged DEV4 EC CNNs
    print("  Encoding clean DEV4 EC backbones & training 2 converged DEV4 EC CNNs (exact Step 24E seed)...", flush=True)
    cov_ec_s = s14.compute_spd_covariances(X_ec_s, lec_s, shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_s)
    F_ec_s = s24.encode_8_feature_backbones(X_ec_s, lec_s, spd_ref_dev, fm_args)
    F_eo_s = s24.encode_8_feature_backbones(X_eo_s, leo_s, spd_ref_dev, fm_args)
    age_heads_8 = {bb: s7.fit_ridge_loco_cv(F_ec_s[bb], age_s, c_s, equal_cohort=False) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
    cnn_models = {
        arch: s24c.train_cnn_unified(arch, X_ec_s, lec_s, age_s, "reg", device, epochs=ep_cnn, seed=SEED, groups_tr=pid_s)
        for arch in s24.CNNS
    }

    # Fit zero-shot DEV4 98-dim window eye-state detector (for EXT5 Item 1!)
    ep_w, y_w, c_w, _ = s16.flatten_windows(X_ec_s, lec_s, X_eo_s, leo_s, c_s)
    F_det_dev = s16.extract_window_detector_features(ep_w)
    det_mu = np.mean(F_det_dev, axis=0)
    det_sd = np.maximum(np.std(F_det_dev, axis=0), 1e-6)
    det_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=SEED)
    det_clf.fit(np.nan_to_num((F_det_dev - det_mu) / det_sd), y_w)

    # =========================================================================
    # ITEM 1: EXT5 (N=260) Ground-Truth Attribution on Native EC AND Native EO (ALL 10 Models!)
    # =========================================================================
    print("\n[Item 1] EXT5 (N=%d) Ground-Truth Attribution on Native EC & Native EO (ALL 10 models × 5 gating arms)..." % len(age_ext), flush=True)

    def _build_5_gating_arms(X_in: np.ndarray, L_in: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        N_in = len(L_in)
        w_raw = s24.apply_car(X_in, L_in)
        w_desp = np.zeros_like(X_in, dtype=np.float32)
        w_blind = np.zeros_like(X_in, dtype=np.float32)
        w_hard = np.zeros_like(X_in, dtype=np.float32)
        w_soft = np.zeros_like(X_in, dtype=np.float32)
        all_p: List[float] = []
        for i in range(N_in):
            L = int(L_in[i])
            if L <= 0:
                continue
            xi = w_raw[i, :L]
            fi = s16.extract_window_detector_features(xi)
            pi = det_clf.predict_proba(np.nan_to_num((fi - det_mu) / det_sd))[:, 1].astype(np.float32)
            all_p.extend(pi.tolist())
            di, ei = edit_stream_with_frozen_v3(xi, bundle_dev4, device, spec_weights=None)
            w_desp[i, :L] = di
            w_blind[i, :L] = ei
            hi = np.where((pi >= 0.50)[:, None, None], ei, di)
            si = (1.0 - pi[:, None, None]) * di + pi[:, None, None] * ei
            w_hard[i, :L] = (hi - hi.mean(axis=1, keepdims=True)).astype(np.float32)
            w_soft[i, :L] = (si - si.mean(axis=1, keepdims=True)).astype(np.float32)
        return {
            "Raw": w_raw,
            "Despike_Only": w_desp,
            "Blind_WaveEdit_v3": w_blind,
            "Hard_DtE_050": w_hard,
            "Soft_pEO_DtE_WaveEdit_v3": w_soft,
        }, np.array(all_p, dtype=np.float64)

    arms_ext_ec, p_ext_ec = _build_5_gating_arms(X_ec_ext, lec_ext)
    arms_ext_eo, p_ext_eo = _build_5_gating_arms(X_eo_ext, leo_ext)
    det_ext_y = np.concatenate([np.zeros(len(p_ext_ec), dtype=int), np.ones(len(p_ext_eo), dtype=int)])
    det_ext_p = np.concatenate([p_ext_ec, p_ext_eo])
    det_ext_summary = {
        **s16.eval_detector_preds(det_ext_y, det_ext_p),
        "true_ec_false_positive_rate_ge050": round(float(np.mean(p_ext_ec >= 0.50)), 4),
        "true_ec_mean_p_eo": round(float(np.mean(p_ext_ec)), 4),
        "true_eo_true_positive_rate_ge050": round(float(np.mean(p_ext_eo >= 0.50)), 4),
        "true_eo_mean_p_eo": round(float(np.mean(p_ext_eo)), 4),
    }
    print(f"  EXT5 Zero-Shot Window Detector: AUROC={det_ext_summary['auroc']:.4f}, True-EC FPR={det_ext_summary['true_ec_false_positive_rate_ge050']*100:.1f}% (mean p={det_ext_summary['true_ec_mean_p_eo']:.3f}), True-EO TPR={det_ext_summary['true_eo_true_positive_rate_ge050']*100:.1f}% (mean p={det_ext_summary['true_eo_mean_p_eo']:.3f})", flush=True)

    def _eval_attr_state(arms_w: Dict[str, np.ndarray], L_in: np.ndarray, state_seed: int) -> Dict[str, Any]:
        F_a = {a: s24.encode_8_feature_backbones(w, L_in, spd_ref_dev, fm_args) for a, w in arms_w.items()}
        out_s: Dict[str, Any] = {}
        g_keys, g_p = [], []
        for bb in s24.ALL_10_MODELS:
            preds = {}
            for a in ATTR_ARMS:
                if bb in s24.CNNS:
                    mc, scc, ymc, ysc = cnn_models[bb]
                    preds[a], _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, arms_w[a], L_in, "reg", device)
                else:
                    preds[a] = s7.predict_ridge(age_heads_8[bb], F_a[a][bb])
            arm_m = {}
            for a in ATTR_ARMS:
                arm_m[a] = compute_full_risk_and_boot(age_ext, preds[a], preds["Raw"], n_boot=n_boot, seed=state_seed)
                if a != "Raw":
                    g_keys.append((bb, a))
                    g_p.append(arm_m[a]["p_boot_vs_raw"])
            # Direct gating comparisons: Soft vs Blind & Soft vs Hard
            bt_sb = s24.paired_boot_diff(np.abs(preds["Soft_pEO_DtE_WaveEdit_v3"] - age_ext), np.abs(preds["Blind_WaveEdit_v3"] - age_ext), n_boot=n_boot, seed=state_seed + 1)
            bt_sh = s24.paired_boot_diff(np.abs(preds["Soft_pEO_DtE_WaveEdit_v3"] - age_ext), np.abs(preds["Hard_DtE_050"] - age_ext), n_boot=n_boot, seed=state_seed + 2)
            out_s[bb] = {
                "arms": arm_m,
                "boot_soft_vs_blind": bt_sb,
                "boot_soft_vs_hard": bt_sh,
            }
        for (bb, a), qv in zip(g_keys, s24.bh_fdr(g_p)):
            out_s[bb]["arms"][a]["q_fdr_40_vs_raw"] = round(float(qv), 6)
        return out_s

    item1_ext5_attribution = {
        "n_subjects": int(len(age_ext)),
        "zero_shot_detector_on_ext5": det_ext_summary,
        "native_ec_mis_edit_cost_all10": _eval_attr_state(arms_ext_ec, lec_ext, SEED + 2601),
        "native_eo_repair_retention_all10": _eval_attr_state(arms_ext_eo, leo_ext, SEED + 2602),
    }

    # =========================================================================
    # ITEM 2: LEMON 16-Min Continuous Alternating Streams (N=40) — Causal Smoothing + Hard vs Soft vs Blind
    # =========================================================================
    print(f"\n[Item 2] LEMON 16-min Continuous Alternating Streams (N_max={n_lemon_max}) — Causal3 + Hard vs Soft vs Blind...", flush=True)
    # Fit strictly LEMON-excluded 3-cohort zero-shot detector & SPD reference!
    m_nolemon = c_s != "lemon"
    ep_nl, y_nl, _, _ = s16.flatten_windows(X_ec_s[m_nolemon], lec_s[m_nolemon], X_eo_s[m_nolemon], leo_s[m_nolemon], c_s[m_nolemon])
    F_det_nl = s16.extract_window_detector_features(ep_nl)
    det_nl_mu = np.mean(F_det_nl, axis=0)
    det_nl_sd = np.maximum(np.std(F_det_nl, axis=0), 1e-6)
    det_nl_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=SEED)
    det_nl_clf.fit(np.nan_to_num((F_det_nl - det_nl_mu) / det_nl_sd), y_nl)

    cov_nl = s14.compute_spd_covariances(X_ec_s[m_nolemon], lec_s[m_nolemon], shrink=0.05)
    spd_ref_nl = s14.riemannian_mean(cov_nl)

    sub_dirs = sorted([p for p in LEMON_RAW_DIR.iterdir() if p.is_dir() and p.name.startswith("sub-")])
    all_y_l, all_pr_l, all_ps_l = [], [], []
    lags_raw_e2o, lags_raw_o2e, lags_sm_e2o, lags_sm_o2e = [], [], [], []
    n_trans_e2o_tot, n_trans_o2e_tot = 0, 0

    # Per-subject continuous-stream physical & representation audits vs each subject's own Oracle EC blocks
    lem_spd_all = {a: [] for a in LEMON_ARMS}
    lem_spdn_all = {a: [] for a in LEMON_ARMS}
    lem_spd_ec_only = {a: [] for a in LEMON_ARMS}
    lem_spdn_ec_only = {a: [] for a in LEMON_ARMS}
    lem_spd_eo_only = {a: [] for a in LEMON_ARMS}
    lem_spdn_eo_only = {a: [] for a in LEMON_ARMS}
    lem_feats_oracle: Dict[str, List[np.ndarray]] = {bb: [] for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
    lem_feats_arms: Dict[str, Dict[str, List[np.ndarray]]] = {a: {bb: [] for bb in (*s24.TRAD_ML, *s24.FM_NAMES)} for a in LEMON_ARMS}
    lem_w24_oracle: List[np.ndarray] = []
    lem_w24_arms: Dict[str, List[np.ndarray]] = {a: [] for a in LEMON_ARMS}
    lem_l24_oracle: List[int] = []
    lem_l24_arms: Dict[str, List[int]] = {a: [] for a in LEMON_ARMS}
    n_lem = 0

    def _pair_spd_1sub(Xa: np.ndarray, Xref: np.ndarray) -> Tuple[float, float]:
        ca = s14.compute_spd_covariances(Xa[None], np.array([len(Xa)], dtype=np.int32), shrink=0.05)
        cr = s14.compute_spd_covariances(Xref[None], np.array([len(Xref)], dtype=np.int32), shrink=0.05)
        d_raw = float(np.linalg.norm(s14._spd_log(ca[0]) - s14._spd_log(cr[0]), ord="fro"))
        can, crn = s24._trace_norm_covs(ca)[0], s24._trace_norm_covs(cr)[0]
        d_norm = float(np.linalg.norm(s14._spd_log(can) - s14._spd_log(crn), ord="fro"))
        return d_raw, d_norm

    for sd in sub_dirs:
        if n_lem >= n_lemon_max:
            break
        res = s19._parse_lemon_vhdr_raw_stream(sd)
        if res is None:
            continue
        wins, win_state, transitions = res
        wins = (wins.astype(np.float32) - wins.astype(np.float32).mean(axis=1, keepdims=True))  # Explicit CAR parity (M2)
        pure = (win_state == 0) | (win_state == 1)
        if int(np.sum(win_state == 0)) < 24 or int(np.sum(win_state == 1)) < 24:
            continue

        # Window-level detector (strictly LEMON-excluded!)
        F_lw = s16.extract_window_detector_features(wins)
        p_raw = det_nl_clf.predict_proba(np.nan_to_num((F_lw - det_nl_mu) / det_nl_sd))[:, 1].astype(np.float64)
        p_sm = np.array([float(np.mean(p_raw[max(0, w - 2) : w + 1])) for w in range(len(p_raw))], dtype=np.float64)

        all_y_l.append(win_state[pure].astype(int))
        all_pr_l.append(p_raw[pure])
        all_ps_l.append(p_sm[pure])

        pred_r, pred_s = (p_raw >= 0.5).astype(int), (p_sm >= 0.5).astype(int)
        for w_start, s_from, s_to in transitions:
            if s_from == 0 and s_to == 1:
                n_trans_e2o_tot += 1
            elif s_from == 1 and s_to == 0:
                n_trans_o2e_tot += 1
            else:
                continue
            for pr_arr, l_e2o, l_o2e in ((pred_r, lags_raw_e2o, lags_raw_o2e), (pred_s, lags_sm_e2o, lags_sm_o2e)):
                lag = None
                for k in range(0, min(8, len(pr_arr) - w_start)):
                    if win_state[w_start + k] != s_to:
                        break
                    if pr_arr[w_start + k] == s_to:
                        lag = k
                        break
                (l_e2o if (s_from == 0 and s_to == 1) else l_o2e).append(lag if lag is not None else 8)  # M4: censored at 8!

        # Build continuous-stream arms over ALL pure EC+EO chronological windows (~200 windows / subject!)
        w_pure = wins[pure].astype(np.float32)
        st_pure = win_state[pure].astype(int)
        pr_pure = p_raw[pure].astype(np.float32)
        ps_pure = p_sm[pure].astype(np.float32)

        # C1 FIX: Strictly DISJOINT Odd/Even Block Split so Oracle EC Gallery shares ZERO windows with scored arms!
        #   - Odd-indexed EC blocks  -> Held-out `Oracle_EC_Gallery` (`m_gal_ec`)
        #   - Even-indexed EC blocks -> Scored True-EC blocks (`m_ec_eval`)
        #   - Even-indexed EO blocks -> Scored True-EO blocks (`m_eo_eval`) -> Balanced 50:50 disjoint mixed stream (`m_eval_all`)!
        ec_blk_id = np.full(len(st_pure), -1, dtype=int)
        eo_blk_id = np.full(len(st_pure), -1, dtype=int)
        c_ec, c_eo = -1, -1
        prev_st = -1
        for wi, sv in enumerate(st_pure.tolist()):
            if sv != prev_st:
                if sv == 0:
                    c_ec += 1
                else:
                    c_eo += 1
                prev_st = sv
            if sv == 0:
                ec_blk_id[wi] = c_ec
            else:
                eo_blk_id[wi] = c_eo
        m_gal_ec = (st_pure == 0) & ((ec_blk_id % 2) == 1)
        m_ec_eval = (st_pure == 0) & ((ec_blk_id % 2) == 0)
        m_eo_eval = (st_pure == 1) & ((eo_blk_id % 2) == 0)
        m_eval_all = m_ec_eval | m_eo_eval
        if int(m_gal_ec.sum()) < 8 or int(m_ec_eval.sum()) < 8 or int(m_eo_eval.sum()) < 8:
            continue
        assert int(np.sum(m_gal_ec & m_eval_all)) == 0, "C1 violation: gallery overlaps evaluated windows!"
        w_oracle_ec = w_pure[m_gal_ec]

        # Precompute per-window log-STFT (K, 16, 45) & despike ONCE per subject (verify equivalence on first subject!)
        per_w_stft = np.stack([s7.compute_mean_log_stft_45(w_pure[k : k + 1][None], np.array([1], dtype=np.int32))[0] for k in range(len(w_pure))], axis=0)
        if n_lem == 0:
            m_pool = s7.compute_mean_log_stft_45(w_pure[None], np.array([len(w_pure)], dtype=np.int32))[0]
            assert np.allclose(np.mean(per_w_stft, axis=0), m_pool, atol=1e-4), "Per-window STFT mean mismatch!"
        w_desp, w_blind = edit_stream_with_frozen_v3(w_pure, bundle_dev4, device, spec_weights=None, precomp_per_w=per_w_stft)
        _, w_edit_hr = edit_stream_with_frozen_v3(w_pure, bundle_dev4, device, spec_weights=(pr_pure >= 0.5).astype(np.float64), precomp_per_w=per_w_stft, precomp_desp=w_desp)
        _, w_edit_hs = edit_stream_with_frozen_v3(w_pure, bundle_dev4, device, spec_weights=(ps_pure >= 0.5).astype(np.float64), precomp_per_w=per_w_stft, precomp_desp=w_desp)
        _, w_edit_sr = edit_stream_with_frozen_v3(w_pure, bundle_dev4, device, spec_weights=pr_pure.astype(np.float64), precomp_per_w=per_w_stft, precomp_desp=w_desp)
        _, w_edit_ss = edit_stream_with_frozen_v3(w_pure, bundle_dev4, device, spec_weights=ps_pure.astype(np.float64), precomp_per_w=per_w_stft, precomp_desp=w_desp)

        def _car3(x):
            return (x - x.mean(axis=1, keepdims=True)).astype(np.float32)

        stream_arms = {
            "Raw_Mixed_Stream": w_pure,
            "Despike_Only": w_desp,
            "Blind_WaveEdit_v3": w_blind,
            "Hard_DtE_050_Raw": _car3(np.where((pr_pure >= 0.5)[:, None, None], w_edit_hr, w_desp)),
            "Hard_DtE_050_Causal3": _car3(np.where((ps_pure >= 0.5)[:, None, None], w_edit_hs, w_desp)),
            "Soft_pEO_DtE_Raw": _car3((1.0 - pr_pure[:, None, None]) * w_desp + pr_pure[:, None, None] * w_edit_sr),
            "Soft_pEO_DtE_Causal3": _car3((1.0 - ps_pure[:, None, None]) * w_desp + ps_pure[:, None, None] * w_edit_ss),
        }

        # Stride 24 chronological windows STRICTLY from DISJOINT `m_eval_all` (query) vs `m_gal_ec` (gallery) — ZERO overlap!
        eval_indices = np.where(m_eval_all)[0]
        K_enc = min(24, len(eval_indices))
        sel_enc = eval_indices[np.linspace(0, len(eval_indices) - 1, K_enc, dtype=int)]
        K_ec_enc = min(24, len(w_oracle_ec))
        sel_ec_enc = np.linspace(0, len(w_oracle_ec) - 1, K_ec_enc, dtype=int)
        F_or = s25b.encode_8_backbones_all_windows(w_oracle_ec[sel_ec_enc][None], np.array([K_ec_enc], dtype=np.int32), spd_ref_nl, fm_args, max_ep=K_ec_enc)
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            lem_feats_oracle[bb].append(F_or[bb][0])
        buf_or = np.zeros((24, 16, 800), dtype=np.float32)
        buf_or[:K_ec_enc] = w_oracle_ec[sel_ec_enc]
        lem_w24_oracle.append(buf_or)
        lem_l24_oracle.append(K_ec_enc)

        for a, wa in stream_arms.items():
            da, dan = _pair_spd_1sub(wa[m_eval_all], w_oracle_ec)
            de, den = _pair_spd_1sub(wa[m_ec_eval], w_oracle_ec)
            do, don = _pair_spd_1sub(wa[m_eo_eval], w_oracle_ec)
            lem_spd_all[a].append(da); lem_spdn_all[a].append(dan)
            lem_spd_ec_only[a].append(de); lem_spdn_ec_only[a].append(den)
            lem_spd_eo_only[a].append(do); lem_spdn_eo_only[a].append(don)
            Fa = s25b.encode_8_backbones_all_windows(wa[sel_enc][None], np.array([K_enc], dtype=np.int32), spd_ref_nl, fm_args, max_ep=K_enc)
            for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
                lem_feats_arms[a][bb].append(Fa[bb][0])
            buf_a = np.zeros((24, 16, 800), dtype=np.float32)
            buf_a[:K_enc] = wa[sel_enc]
            lem_w24_arms[a].append(buf_a)
            lem_l24_arms[a].append(K_enc)

        n_lem += 1
        if n_lem % 10 == 0 or n_lem == n_lemon_max:
            print(f"  [LEMON] Processed {n_lem}/{n_lemon_max} continuous 16-min recordings...", flush=True)

    y_l_cat, pr_l_cat, ps_l_cat = np.concatenate(all_y_l), np.concatenate(all_pr_l), np.concatenate(all_ps_l)

    def _lag_s(lags_censored: List[int], n_total: int) -> Dict[str, Any]:
        if n_total == 0 or not lags_censored:
            return {"n_total_transitions": int(n_total), "n_detected_lt8": 0}
        arr_all = np.array(lags_censored, dtype=np.float64)
        det_m = arr_all < 8
        arr_det = arr_all[det_m]
        return {
            "n_total_transitions": int(n_total),
            "n_detected_lt8": int(det_m.sum()),
            "detection_rate_lt8_pct": round(100.0 * float(np.mean(det_m)), 2),
            "zero_lag_of_total_pct": round(100.0 * float(np.mean(arr_all == 0)), 2),
            "le_1win_4s_of_total_pct": round(100.0 * float(np.mean(arr_all <= 1)), 2),
            "censored_median_windows": round(float(np.median(arr_all)), 2),
            "detected_only_mean_latency_sec": round(float(np.mean(arr_det) * 4.0), 2) if len(arr_det) > 0 else None,
        }

    X24_or = np.stack(lem_w24_oracle, axis=0)
    L24_or = np.array(lem_l24_oracle, dtype=np.int32)
    lem_arms_summary: Dict[str, Any] = {}
    lem_fdr_keys, lem_fdr_p = [], []
    for a in LEMON_ARMS:
        bt_spd = None if a == "Raw_Mixed_Stream" else s24.paired_boot_diff(np.array(lem_spd_all[a]), np.array(lem_spd_all["Raw_Mixed_Stream"]), n_boot=n_boot, seed=SEED + 2620)
        bt_spdn = None if a == "Raw_Mixed_Stream" else s24.paired_boot_diff(np.array(lem_spdn_all[a]), np.array(lem_spdn_all["Raw_Mixed_Stream"]), n_boot=n_boot, seed=SEED + 2621)
        if bt_spd is not None:
            lem_fdr_keys.append((a, "delta_spd_raw_vs_raw")); lem_fdr_p.append(bt_spd["p_boot"])
            lem_fdr_keys.append((a, "delta_spd_norm_vs_raw")); lem_fdr_p.append(bt_spdn["p_boot"])
        np_lem = s24.compute_individual_neurophys_r(np.stack(lem_w24_arms[a], axis=0), np.array(lem_l24_arms[a], dtype=np.int32), X24_or, L24_or)
        id_8 = {bb: s7.id_retrieval(np.stack(lem_feats_arms[a][bb], axis=0), np.stack(lem_feats_oracle[bb], axis=0)) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
        cos_8 = {}
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            A = np.stack(lem_feats_arms[a][bb], axis=0)
            B = np.stack(lem_feats_oracle[bb], axis=0)
            cs = np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-8)
            cos_8[bb] = round(float(np.mean(cs)), 4)
        lem_arms_summary[a] = {
            "disjoint_mixed_stream_spd_raw_mean": round(float(np.mean(lem_spd_all[a])), 4),
            "disjoint_mixed_stream_spd_norm_mean": round(float(np.mean(lem_spdn_all[a])), 4),
            "delta_spd_raw_vs_raw": bt_spd,
            "delta_spd_norm_vs_raw": bt_spdn,
            "disjoint_true_ec_blocks_spd_raw_mean": round(float(np.mean(lem_spd_ec_only[a])), 4),
            "disjoint_true_ec_blocks_spd_norm_mean": round(float(np.mean(lem_spdn_ec_only[a])), 4),
            "disjoint_true_eo_blocks_spd_raw_mean": round(float(np.mean(lem_spd_eo_only[a])), 4),
            "disjoint_true_eo_blocks_spd_norm_mean": round(float(np.mean(lem_spdn_eo_only[a])), 4),
            "individual_neurophys_vs_disjoint_oracle_ec": np_lem,
            "disjoint_cross_block_id_top1_8feat": {bb: id_8[bb]["top1"] for bb in id_8},
            "mean_cosine_to_disjoint_oracle_ec_8feat": cos_8,
        }
    for (a, field), qv in zip(lem_fdr_keys, s24.bh_fdr(lem_fdr_p)):
        lem_arms_summary[a][field]["q_fdr_12"] = round(float(qv), 6)

    item2_lemon_continuous = {
        "eval_tier_detector": "zero_shot_lemon_excluded_3cohort_loco",
        "eval_tier_editing_arms": "in_sample_dev4_frozen_editor_on_disjoint_continuous_alternating_blocks (waveedit_v3_dev4_locked.pt included LEMON sub8 in 4-cohort pretraining; loaded bit-identically with zero retraining; scored query even blocks share ZERO windows with held-out odd EC gallery)",
        "n_subjects_continuous": int(n_lem),
        "n_pure_4s_windows": int(len(y_l_cat)),
        "ec_windows": int(np.sum(y_l_cat == 0)),
        "eo_windows": int(np.sum(y_l_cat == 1)),
        "n_real_block_transitions_ec2eo": int(n_trans_e2o_tot),
        "n_real_block_transitions_eo2ec": int(n_trans_o2e_tot),
        "detector_raw_4s": s16.eval_detector_preds(y_l_cat, pr_l_cat),
        "detector_causal_3win_smooth": s16.eval_detector_preds(y_l_cat, ps_l_cat),
        "transition_latency_raw_ec2eo": _lag_s(lags_raw_e2o, n_trans_e2o_tot),
        "transition_latency_raw_eo2ec": _lag_s(lags_raw_o2e, n_trans_o2e_tot),
        "transition_latency_causal3_ec2eo": _lag_s(lags_sm_e2o, n_trans_e2o_tot),
        "transition_latency_causal3_eo2ec": _lag_s(lags_sm_o2e, n_trans_o2e_tot),
        "stream_arms_vs_disjoint_oracle_ec_blocks": lem_arms_summary,
    }

    # =========================================================================
    # ITEM 3: Real Inference Latency Benchmark (CPU 4-core vs GPU CUDA, 8 windows / 32 s)
    # =========================================================================
    print(f"\n[Item 3] Benchmarking Frozen WaveEdit-v3 & Soft-DtE Single-Recording Latency (8 win / 32s; CPU 4T × {n_lat_cpu}, GPU × {n_lat_gpu})...", flush=True)
    idx_8 = int(np.where(leo_ext >= 8)[0][0])
    sample_8win = X_eo_ext[idx_8, :8].astype(np.float32)
    item3_latency = benchmark_latency_cpu_and_gpu(sample_8win, dev4_ckpt_p, det_clf, det_mu, det_sd, device, n_cpu=n_lat_cpu, n_gpu=n_lat_gpu)
    cpu_l = item3_latency["cpu_4threads"]
    gpu_s = "N/A" if item3_latency["gpu_cuda"] is None else f"WaveEdit={item3_latency['gpu_cuda']['total_e2e_waveedit_v3']['median_ms']:.1f}ms (P95={item3_latency['gpu_cuda']['total_e2e_waveedit_v3']['p95_ms']:.1f}ms, {item3_latency['gpu_cuda']['realtime_speedup_waveedit_v3_median']}x RT) | SoftDtE={item3_latency['gpu_cuda']['total_e2e_soft_dte_waveedit_v3']['median_ms']:.1f}ms"
    print(f"  Latency (32s rec): CPU(4T) WaveEdit={cpu_l['total_e2e_waveedit_v3']['median_ms']:.1f}ms (P95={cpu_l['total_e2e_waveedit_v3']['p95_ms']:.1f}ms, {cpu_l['realtime_speedup_waveedit_v3_median']}x RT) SoftDtE={cpu_l['total_e2e_soft_dte_waveedit_v3']['median_ms']:.1f}ms | GPU {gpu_s}", flush=True)

    # =========================================================================
    # ITEM 4A: EXT5 Per-Center Brain-Age MAE Breakdown (5 Centers × 10 Models × 10 Arms)
    # =========================================================================
    print("\n[Item 4A] Computing EXT5 Per-Center Brain-Age MAE (5 centers × 10 models × all waveform arms)...", flush=True)
    waves_ext_all, _ = s24e.synth_eo2ec_v3(X_eo_ext, leo_ext, c_ext, bundle_dev4, device, site_split_b2=True)
    F_ec_ext_all = s24.encode_8_feature_backbones(X_ec_ext, lec_ext, spd_ref_dev, fm_args)
    F_arms_ext_all = {k: s24.encode_8_feature_backbones(w, leo_ext, spd_ref_dev, fm_args) for k, w in waves_ext_all.items()}

    arm_keys_4a = ("Oracle_Target", "Raw_Mismatched", "FastICA_EOG", "ASR", "Despike_Only", "Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM", "WaveEdit_ZS")
    ext5_preds_all: Dict[str, Dict[str, np.ndarray]] = {bb: {} for bb in s24.ALL_10_MODELS}
    for bb in s24.ALL_10_MODELS:
        if bb in s24.CNNS:
            mc, scc, ymc, ysc = cnn_models[bb]
            ext5_preds_all[bb]["Oracle_Target"], _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, X_ec_ext, lec_ext, "reg", device)
            for k in arm_keys_4a[1:]:
                ext5_preds_all[bb][k], _ = s24.infer_eeg_cnn(mc, scc, ymc, ysc, waves_ext_all[k], leo_ext, "reg", device)
        else:
            ext5_preds_all[bb]["Oracle_Target"] = s7.predict_ridge(age_heads_8[bb], F_ec_ext_all[bb])
            for k in arm_keys_4a[1:]:
                ext5_preds_all[bb][k] = s7.predict_ridge(age_heads_8[bb], F_arms_ext_all[k][bb])

    item4a_ext5_per_center: Dict[str, Any] = {}
    for coh in sorted(set(c_ext.tolist())):
        mc = c_ext == coh
        n_c = int(mc.sum())
        coh_d: Dict[str, Any] = {"n": n_c, "models": {}}
        win_cnt = 0
        for bb in s24.ALL_10_MODELS:
            raw_vals = {k: float(np.mean(np.abs(ext5_preds_all[bb][k][mc] - age_ext[mc]))) for k in arm_keys_4a}
            best_comp = min(raw_vals[k] for k in s24.WAVEFORM_COMPETITORS)
            if raw_vals["WaveEdit_ZS"] < best_comp:
                win_cnt += 1
            coh_d["models"][bb] = {k: round(v, 4) for k, v in raw_vals.items()}
        coh_d["waveedit_zs_rank1_wins_out_of_10"] = win_cnt
        coh_d["mean_mae_all10_by_arm"] = {k: round(float(np.mean([coh_d["models"][bb][k] for bb in s24.ALL_10_MODELS])), 4) for k in arm_keys_4a}
        item4a_ext5_per_center[coh] = coh_d

    # =========================================================================
    # ITEM 4B: `osf_f6pw3` (N=43 v0) Complete Z7 Biometric Identity for EEGNet & ShallowConvNet
    # =========================================================================
    print("\n[Item 4B] Computing osf_f6pw3 (N=43 v0) Z7 Biometric Identity Top-1/Top-5 for EEGNet & ShallowConvNet...", flush=True)
    osf = s25a.extract_osf_f6pw3_paired_waveforms()
    v0 = osf["v0_idx"]
    X_ec_osf, L_ec_osf = osf["X_ec_all"][v0], osf["L_ec_all"][v0]
    X_eo_osf, L_eo_osf = osf["X_eo_all"][v0], osf["L_eo_all"][v0]
    waves_osf_v0, _ = s24e.synth_eo2ec_v3(X_eo_osf, L_eo_osf, np.array(["osf_f6pw3"] * len(v0)), bundle_dev4, device, site_split_b2=False)

    item4b_osf_cnn_id: Dict[str, Any] = {"n_v0_subjects": int(len(v0)), "models": {}}
    for arch in s24.CNNS:
        mc, scc, ymc, ysc = cnn_models[arch]
        _, e_gal = s24.infer_eeg_cnn(mc, scc, ymc, ysc, X_ec_osf, L_ec_osf, "reg", device)
        _, e_dev_ec = s24.infer_eeg_cnn(mc, scc, ymc, ysc, X_ec_s, lec_s, "reg", device)
        _, e_dev_eo = s24.infer_eeg_cnn(mc, scc, ymc, ysc, X_eo_s, leo_s, "reg", device)
        embs = {}
        for k, w in waves_osf_v0.items():
            _, embs[k] = s24.infer_eeg_cnn(mc, scc, ymc, ysc, w, L_eo_osf, "reg", device)
        cb_p = s20b.fit_combat_patched(e_dev_ec, e_dev_eo)
        e_cb = s20b.apply_combat_patched(embs["Raw_Mismatched"], cb_p)
        e_ms = embs["Raw_Mismatched"] + np.mean(e_dev_ec - e_dev_eo, axis=0)[None, :]
        item4b_osf_cnn_id["models"][arch] = {
            **{k: s7.id_retrieval(embs[k], e_gal) for k in waves_osf_v0},
            "ComBat_Patched": s7.id_retrieval(e_cb, e_gal),
            "Feat_MeanShift": s7.id_retrieval(e_ms, e_gal),
        }

    # =========================================================================
    # ITEM 4C: Complete Family-Wise BH-FDR + >5 yr Harm & P95 Ledger Across Stage 1 & Stage 2
    # =========================================================================
    print("\n[Item 4C] Assembling Family-Wise BH-FDR & >5 yr / P95 Summary Ledger across Stage 1 & Stage 2 JSONs...", flush=True)
    item4c_fdr_ledger = summarize_existing_stage12_fdr_and_tail_risk()

    payload = {
        "protocol": "step26_waveedit_v3_final_closure_audit_20261204",
        "smoke": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "frozen_dev4_ckpt_path": str(dev4_ckpt_p),
        "frozen_dev4_ckpt_sha256": dev4_sha,
        "editor_retrained": False,
        "item1_ext5_ground_truth_attribution": item1_ext5_attribution,
        "item2_lemon_continuous_16min_streams": item2_lemon_continuous,
        "item3_latency_benchmark_32s": item3_latency,
        "item4a_ext5_per_center_mae_all10": item4a_ext5_per_center,
        "item4b_osf_f6pw3_cnn_z7_identity": item4b_osf_cnn_id,
        "item4c_stage12_bh_fdr_and_tail_risk_ledger": item4c_fdr_ledger,
    }
    out_p = RES_DIR / ("step26_closure_smoke.json" if args.smoke else "step26_waveedit_v3_final_closure_audit.json")
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STEP 26 COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
