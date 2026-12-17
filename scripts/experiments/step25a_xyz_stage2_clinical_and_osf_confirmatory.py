#!/usr/bin/env python3
"""
Step 25A (Stage 2 — STRICT ZERO-TUNING CONFIRMATORY CLINICAL MATRIX + UNTOUCHED `osf_f6pw3`):

Loads the BIT-EXACT frozen `WaveEdit-v3` (and frozen Stage-1 competitors) checkpoints saved by Step 24E via
`weights_only=True` (`waveedit_v3_dev4_locked.pt` and `waveedit_v3_3src_loco_locked.pt`), with ZERO retraining,
ZERO hyperparameter tuning, and ZERO target exposure, and evaluates ALL X=10 models × ALL Y=12 (+ Oracle) methods on:

  1. Z1a: `ds003490` Parkinson's PD vs HC (`N=49`, 0/5 FM exposure, EO->EC, DEV4 locked ckpt)
  2. Z1b: `ds003490` Parkinson's MED-ON vs MED-OFF (`25` paired patients / `50` visits, 0/5 FM exposure, GroupKFold + cluster boot, EO->EC, DEV4 locked ckpt)
  3. Z3a: `TDBRAIN SMC vs HC` (`n=261`, EO->EC, 3SRC LOCO locked ckpt — ZERO TDBRAIN exposure!)
  4. Z3b: `TDBRAIN ANY_CLINICAL vs HC` (`n=1,032` excl. UNKNOWN, EO->EC, 3SRC LOCO locked ckpt)
  5. Z5a: `TDBRAIN MDD vs HC` (`n=525`, BIDIRECTIONAL EO->EC & EC->EO, 3SRC LOCO locked ckpt)
  6. Z5b (STRICT ZERO-TUNING INDEPENDENT CONFIRMATORY COHORT — 100% UNTOUCHED IN STEPS 1–24!):
       `osf_f6pw3` Paired MDD Cohort (`N=43` unique baseline v0 patients; `128` paired longitudinal visits):
         - Physical/Manifold Confirmation (v0 N=43): Log-Euclidean SPD Manifold (Raw + Trace-Norm), NN dispersion,
           Individual Neurophys (IAF_r, Peak_r, Occ-Front Grad_r), and 10-model Z7 Biometric ID Top-1!
         - Clinical Responder Confirmation (128 paired visits grouped strictly by 43 unique persons, GroupKFold +
           person-cluster bootstrap): BIDIRECTIONAL EO->EC & EC->EO across ALL 10 models × 12+Oracle methods!

Hard Boundaries:
  - Launched via `gpu-queue`; NEVER mutates `CUDA_VISIBLE_DEVICES`.
  - Read-only on `/data0` & sealed pools; ZERO manuscript/decisions edits; ZERO PII.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import orthoeeg_cohort_loader as ocl
import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step13_expanded_clinical_state_tasks as s13
import step14_literature_baselines_and_authenticity as s14
import step20b_patch_step14_and_step19 as s20b
import step24_xyz_stage1_sota_audit as s24
import step24c_xyz_stage1_waveedit_v2_locked as s24c
import step24e_xyz_stage1_waveedit_v3_locked as s24e

SEED = 20261204
MAIN_CACHE = Path("${WAVEEDIT_LEGACY_ROOT}/output/orthoeeg_nc_v2/fm_cache")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
MAX_SUB_EP = 8


def _worker_load_osf(args: Tuple[int, Dict[str, Any]]) -> Dict[str, Any] | None:
    idx, job = args
    r = ocl._worker_load_one(job)
    if r is None:
        return None
    ep = np.asarray(r["epochs_16_200hz"], dtype=np.float32)
    ep = ep - ep.mean(axis=1, keepdims=True)
    k = min(MAX_SUB_EP, int(ep.shape[0]))
    return {
        "job_idx": idx,
        "cohort_code": str(r["cohort_code"]).lower(),
        "visit_idx": int(r["visit_idx"]),
        "eye_state": str(r["eye_state"]),
        "n_ep": int(ep.shape[0]),
        "dur_s": float(r["dur_s"]),
        "k_sub": k,
        "sub_ep": ep[:k].copy(),
    }


def extract_osf_f6pw3_paired_waveforms() -> Dict[str, Any]:
    """Extract 1-to-1 cache-verified paired EC+EO 200 Hz CAR CH16 waveforms for untouched `osf_f6pw3`."""
    ez = np.load(MAIN_CACHE / "eegpt_full.npz", allow_pickle=True)
    e_c = np.char.lower(ez["cohort_code"].astype(str))
    m = e_c == "osf_f6pw3"
    cache_rows = [
        (int(p), int(v), str(ey), int(resp), int(nep), float(dur))
        for p, v, ey, resp, nep, dur in zip(
            ez["anon_person_id"][m], ez["visit_idx"][m], ez["eye_state"][m],
            ez["responder"][m], ez["n_ep"][m], ez["dur_s"][m],
        )
    ]
    jobs = ocl._build_internal_jobs(cohorts=("osf_f6pw3",))
    with Pool(processes=8) as pool:
        loaded = [x for x in pool.imap(_worker_load_osf, list(enumerate(jobs)), chunksize=4) if x is not None]
    assert len(loaded) == len(cache_rows), f"osf_f6pw3 count mismatch: loaded={len(loaded)} vs cache={len(cache_rows)}"

    wmap: Dict[Tuple[int, int, str], Tuple[Dict[str, Any], int]] = {}
    for rec, (pid, vis, eye, resp, nep, dur) in zip(loaded, cache_rows):
        assert rec["visit_idx"] == vis and rec["eye_state"] == eye and rec["n_ep"] == nep and abs(rec["dur_s"] - dur) < 1e-2
        wmap[(pid, vis, eye)] = (rec, resp)

    pairs_all = sorted({(p, v) for (p, v, ey) in wmap if ey == "EC" and (p, v, "EO") in wmap})
    n_all = len(pairs_all)
    X_ec = np.zeros((n_all, MAX_SUB_EP, 16, 800), dtype=np.float32)
    X_eo = np.zeros((n_all, MAX_SUB_EP, 16, 800), dtype=np.float32)
    L_ec = np.zeros(n_all, dtype=np.int32)
    L_eo = np.zeros(n_all, dtype=np.int32)
    y_resp = np.zeros(n_all, dtype=int)
    pids = np.zeros(n_all, dtype=int)
    visits = np.zeros(n_all, dtype=int)

    for i, (p, v) in enumerate(pairs_all):
        rec_ec, r_ec = wmap[(p, v, "EC")]
        rec_eo, r_eo = wmap[(p, v, "EO")]
        assert r_ec == r_eo, f"Responder mismatch for pid={p}, visit={v}"
        X_ec[i, : rec_ec["k_sub"]] = rec_ec["sub_ep"]
        X_eo[i, : rec_eo["k_sub"]] = rec_eo["sub_ep"]
        L_ec[i], L_eo[i] = rec_ec["k_sub"], rec_eo["k_sub"]
        y_resp[i], pids[i], visits[i] = int(r_ec), int(p), int(v)

    # Verify person-level responder uniqueness and build v0 baseline index (N=43 unique persons)
    v0_idx = np.where(visits == 0)[0]
    assert len(np.unique(pids[v0_idx])) == len(v0_idx), "Duplicate v0 persons in osf_f6pw3!"
    return {
        "X_ec_all": X_ec, "X_eo_all": X_eo, "L_ec_all": L_ec, "L_eo_all": L_eo,
        "y_resp_all": y_resp, "pids_all": pids, "visits_all": visits,
        "v0_idx": v0_idx,
        "n_unique_persons": int(len(np.unique(pids))),
        "n_paired_visits": int(n_all),
        "n_v0_paired": int(len(v0_idx)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 25A: Stage 2 Zero-Tuning Confirmatory Clinical Matrix + osf_f6pw3 | device={device} | smoke={args.smoke} ===", flush=True)

    # Enforce converged EEGNet200HzRobust inside s24.eval_5fold_classification_all10
    s24.train_eeg_cnn = s24c.train_cnn_unified
    assert s24.train_eeg_cnn is s24c.train_cnn_unified

    ep_cnn = 4 if args.smoke else 35
    n_boot = 200 if args.smoke else 2000

    dev4_ckpt_p = CKPT_DIR / ("smoke_waveedit_v3_dev4.pt" if args.smoke else "waveedit_v3_dev4_locked.pt")
    src3_ckpt_p = CKPT_DIR / ("smoke_waveedit_v3_3src.pt" if args.smoke else "waveedit_v3_3src_loco_locked.pt")
    assert dev4_ckpt_p.exists() and src3_ckpt_p.exists(), f"Missing locked Stage 1 checkpoints: {dev4_ckpt_p}, {src3_ckpt_p}"

    dev4_sha = s24e.sha256_file(dev4_ckpt_p)
    src3_sha = s24e.sha256_file(src3_ckpt_p)
    bundle_dev4 = s24e.load_waveedit_v3_checkpoint(dev4_ckpt_p, device)
    bundle_3src = s24e.load_waveedit_v3_checkpoint(src3_ckpt_p, device)
    print(f"  Loaded frozen DEV4 ckpt (SHA[:16]={dev4_sha[:16]}) & 3SRC ckpt (SHA[:16]={src3_sha[:16]}) via weights_only=True!", flush=True)

    # Load all 5 frozen FMs (strict `.eval()`)
    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
        assert not m_fm.training
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    # Load source DEV4 & EXT5 arrays (needed ONLY for SPD reference & ComBat/MeanShift source distributions!)
    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, pid_dev = d4["cohort_code"].astype(str), d4["anon_person_id"].astype(int)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)

    if args.smoke:
        # Match smoke ok_mask sizes safely
        ok_dev = s24c.rail_qc_subject_mask(X_eo_dev, leo_dev, X_ec_dev, lec_dev, max_std=100.0, min_std=0.5)
        ok_dev_idx = np.where(ok_dev)[0][:80]
        m_3src = c_dev != "tdbrain"
        ok_3src_idx = np.where(m_3src & ok_dev)[0][:60]
    else:
        ok_dev = bundle_dev4["ok_mask"]
        assert len(ok_dev) == len(c_dev)
        ok_dev_idx = np.where(ok_dev)[0]
        m_3src = c_dev != "tdbrain"
        ok_3src = bundle_3src["ok_mask"]
        assert len(ok_3src) == int(m_3src.sum())
        ok_3src_idx = np.where(m_3src)[0][ok_3src]
        assert len(set(pid_dev[ok_3src_idx].tolist()) & set(pid_dev[~m_3src].tolist())) == 0, "3SRC vs TDBRAIN person leak!"

    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev[ok_dev_idx], lec_dev[ok_dev_idx], shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_dev[i]) for i in range(len(cov_ec_dev))], axis=0).reshape(len(cov_ec_dev), -1)
    cov_ec_dev_n = s24._trace_norm_covs(cov_ec_dev)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_dev_n[i]) for i in range(len(cov_ec_dev_n))], axis=0).reshape(len(cov_ec_dev_n), -1)

    cov_ec_3 = s14.compute_spd_covariances(X_ec_dev[ok_3src_idx], lec_dev[ok_3src_idx], shrink=0.05)
    spd_ref_3 = s14.riemannian_mean(cov_ec_3)

    print("  Encoding clean source DEV4 & 3SRC backbones for ComBat / MeanShift references...", flush=True)
    F_dev_ec = s24.encode_8_feature_backbones(X_ec_dev[ok_dev_idx], lec_dev[ok_dev_idx], spd_ref_dev, fm_args)
    F_dev_eo = s24.encode_8_feature_backbones(X_eo_dev[ok_dev_idx], leo_dev[ok_dev_idx], spd_ref_dev, fm_args)
    F_3_ec = s24.encode_8_feature_backbones(X_ec_dev[ok_3src_idx], lec_dev[ok_3src_idx], spd_ref_3, fm_args)
    F_3_eo = s24.encode_8_feature_backbones(X_eo_dev[ok_3src_idx], leo_dev[ok_3src_idx], spd_ref_3, fm_args)

    # =========================================================================
    # PART 1: Z1 — ds003490 Parkinson's (`Z1a: PD vs HC N=49` & `Z1b: MED-ON vs MED-OFF 25 paired / 50 visits`)
    # =========================================================================
    print("\n[Part 1] Evaluating Z1a (`ds003490` PD vs HC, N=49) & Z1b (`ds003490` MED-ON vs MED-OFF, 50 visits)...", flush=True)
    m_pd_ext = e5["cohort_code"].astype(str) == "ds003490"
    X_ec_p1, L_ec_p1, X_eo_p1, L_eo_p1 = e5["X_ec_sub8"][m_pd_ext], e5["len_ec_sub8"][m_pd_ext].astype(int), e5["X_eo_sub8"][m_pd_ext], e5["len_eo_sub8"][m_pd_ext].astype(int)
    lbl_p1 = e5["label_code"][m_pd_ext].astype(str)
    y_p1 = (lbl_p1 == "PARKINSON").astype(int)
    assert len(np.unique(y_p1)) == 2 and int(y_p1.sum()) == 25 and int((y_p1 == 0).sum()) == 24, f"Unexpected ds003490 labels: {np.unique(lbl_p1, return_counts=True)}"
    waves_p1, diag_p1 = s24e.synth_eo2ec_v3(X_eo_p1, L_eo_p1, np.array(["ds003490"] * len(y_p1)), bundle_dev4, device, site_split_b2=False)
    F_ec_p1 = s24.encode_8_feature_backbones(X_ec_p1, L_ec_p1, spd_ref_dev, fm_args)
    F_arms_p1 = {k: s24.encode_8_feature_backbones(w, L_eo_p1, spd_ref_dev, fm_args) for k, w in waves_p1.items()}
    z1a_pd_hc = s24.eval_5fold_classification_all10(
        X_ec_p1, L_ec_p1, waves_p1, L_eo_p1, y_p1, None,
        F_ec_p1, F_arms_p1, F_dev_ec, F_dev_eo,
        X_ec_dev[ok_dev_idx], lec_dev[ok_dev_idx], X_eo_dev[ok_dev_idx], leo_dev[ok_dev_idx],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 1101,
    )

    pd_med = s13.extract_paired_state_waveforms("ds003490", "MED_OFF", "MED_ON")
    X_ec_pm, L_ec_pm, X_eo_pm, L_eo_pm = pd_med["X_ec"], pd_med["L_ec"], pd_med["X_eo"], pd_med["L_eo"]
    y_pm, g_pm = pd_med["y"].astype(int), pd_med["groups"].astype(int)
    waves_pm, diag_pm = s24e.synth_eo2ec_v3(X_eo_pm, L_eo_pm, np.array(["ds003490"] * len(y_pm)), bundle_dev4, device, site_split_b2=False)
    F_ec_pm = s24.encode_8_feature_backbones(X_ec_pm, L_ec_pm, spd_ref_dev, fm_args)
    F_arms_pm = {k: s24.encode_8_feature_backbones(w, L_eo_pm, spd_ref_dev, fm_args) for k, w in waves_pm.items()}
    z1b_pd_med = s24.eval_5fold_classification_all10(
        X_ec_pm, L_ec_pm, waves_pm, L_eo_pm, y_pm, g_pm,
        F_ec_pm, F_arms_pm, F_dev_ec, F_dev_eo,
        X_ec_dev[ok_dev_idx], lec_dev[ok_dev_idx], X_eo_dev[ok_dev_idx], leo_dev[ok_dev_idx],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 1102,
    )

    # =========================================================================
    # PART 2: Z5b — STRICT ZERO-TUNING INDEPENDENT CONFIRMATORY COHORT `osf_f6pw3` (Untouched in Steps 1–24!)
    # =========================================================================
    print("\n[Part 2] Evaluating Z5b STRICT ZERO-TUNING INDEPENDENT CONFIRMATORY `osf_f6pw3` (Manifold + Neurophys + ID + Bidir Responder)...", flush=True)
    osf = extract_osf_f6pw3_paired_waveforms()
    assert len(set(osf["pids_all"].tolist()) & set(pid_dev.tolist())) == 0, "Person-ID overlap DEV4 vs osf_f6pw3!"
    print(f"  osf_f6pw3: {osf['n_unique_persons']} unique MDD persons ({osf['n_v0_paired']} v0 paired; {osf['n_paired_visits']} total paired visits)", flush=True)

    # Synthesize ALL 128 paired visits once using FROZEN DEV4 checkpoint (both EO->EC and EC->EO!)
    waves_osf_fwd, diag_osf_fwd = s24e.synth_eo2ec_v3(osf["X_eo_all"], osf["L_eo_all"], np.array(["osf_f6pw3"] * osf["n_paired_visits"]), bundle_dev4, device, site_split_b2=False)
    waves_osf_rev, diag_osf_rev = s24e.synth_ec2eo_v3(osf["X_ec_all"], osf["L_ec_all"], bundle_dev4, device)

    F_osf_ec = s24.encode_8_feature_backbones(osf["X_ec_all"], osf["L_ec_all"], spd_ref_dev, fm_args)
    F_osf_eo = s24.encode_8_feature_backbones(osf["X_eo_all"], osf["L_eo_all"], spd_ref_dev, fm_args)
    F_osf_fwd = {k: s24.encode_8_feature_backbones(w, osf["L_eo_all"], spd_ref_dev, fm_args) for k, w in waves_osf_fwd.items()}
    F_osf_rev = {k: s24.encode_8_feature_backbones(w, osf["L_ec_all"], spd_ref_dev, fm_args) for k, w in waves_osf_rev.items()}

    # 2A: Strict zero-tuning Physical / SPD Manifold / Individual Neurophys / Z7 ID confirmation on baseline v0 (N=43 unique patients!)
    v0 = osf["v0_idx"]
    cov_osf_ec = s14.compute_spd_covariances(osf["X_ec_all"][v0], osf["L_ec_all"][v0], shrink=0.05)
    log_osf_ec = np.stack([s14._spd_log(cov_osf_ec[i]) for i in range(len(cov_osf_ec))], axis=0).reshape(len(cov_osf_ec), -1)
    d_osf_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_osf_ec**2,1,keepdims=True)+np.sum(log_ref_dev_ec**2,1,keepdims=True).T-2*(log_osf_ec@log_ref_dev_ec.T),0)),axis=1)))
    cov_osf_ec_n = s24._trace_norm_covs(cov_osf_ec)
    log_osf_ec_n = np.stack([s14._spd_log(cov_osf_ec_n[i]) for i in range(len(cov_osf_ec_n))], axis=0).reshape(len(cov_osf_ec_n), -1)
    d_osf_norm_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_osf_ec_n**2,1,keepdims=True)+np.sum(log_ref_dev_ec_norm**2,1,keepdims=True).T-2*(log_osf_ec_n@log_ref_dev_ec_norm.T),0)),axis=1)))

    osf_v0_manifold = {
        k: {
            "spd_manifold": s24.compute_spd_manifold_audit(w[v0], osf["L_eo_all"][v0], osf["X_ec_all"][v0], osf["L_ec_all"][v0], log_ref_dev_ec, d_osf_med, log_ref_dev_ec_norm, d_osf_norm_med),
            "individual_neurophys": s24.compute_individual_neurophys_r(w[v0], osf["L_eo_all"][v0], osf["X_ec_all"][v0], osf["L_ec_all"][v0]),
        }
        for k, w in waves_osf_fwd.items()
    }
    osf_v0_id = {}
    for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
        cb_p = s20b.fit_combat_patched(F_dev_ec[bb], F_dev_eo[bb])
        f_cb = s20b.apply_combat_patched(F_osf_fwd["Raw_Mismatched"][bb][v0], cb_p)
        f_ms = F_osf_fwd["Raw_Mismatched"][bb][v0] + np.mean(F_dev_ec[bb] - F_dev_eo[bb], axis=0)[None, :]
        osf_v0_id[bb] = {
            **{k: s7.id_retrieval(F_osf_fwd[k][bb][v0], F_osf_ec[bb][v0]) for k in waves_osf_fwd},
            "ComBat_Patched": s7.id_retrieval(f_cb, F_osf_ec[bb][v0]),
            "Feat_MeanShift": s7.id_retrieval(f_ms, F_osf_ec[bb][v0]),
        }

    # 2B: Bidirectional Clinical Responder Confirmation (128 paired visits grouped strictly by 43 unique persons!)
    z5b_osf_fwd = s24.eval_5fold_classification_all10(
        osf["X_ec_all"], osf["L_ec_all"], waves_osf_fwd, osf["L_eo_all"], osf["y_resp_all"], osf["pids_all"],
        F_osf_ec, F_osf_fwd, F_dev_ec, F_dev_eo,
        X_ec_dev[ok_dev_idx], lec_dev[ok_dev_idx], X_eo_dev[ok_dev_idx], leo_dev[ok_dev_idx],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 1501,
    )
    z5b_osf_rev = s24.eval_5fold_classification_all10(
        osf["X_eo_all"], osf["L_eo_all"], waves_osf_rev, osf["L_ec_all"], osf["y_resp_all"], osf["pids_all"],
        F_osf_eo, F_osf_rev, F_dev_eo, F_dev_ec,
        X_eo_dev[ok_dev_idx], leo_dev[ok_dev_idx], X_ec_dev[ok_dev_idx], lec_dev[ok_dev_idx],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 1502,
    )

    # =========================================================================
    # PART 3: Z3a (TDBRAIN SMC), Z3b (TDBRAIN ANY_CLINICAL), Z5a (TDBRAIN MDD Bidirectional) — Frozen 3SRC LOCO!
    # =========================================================================
    print("\n[Part 3] Evaluating TDBRAIN Z3a (SMC), Z3b (ANY_CLINICAL), Z5a (MDD Bidir) using Frozen 3SRC LOCO Checkpoint...", flush=True)
    m_td_union = (c_dev == "tdbrain") & (lbl_dev != "UNKNOWN")
    td_idx = np.where(m_td_union)[0]
    if args.smoke:
        keep_td = []
        for g in ("HC", "SMC", "MDD", "ADHD"):
            keep_td.extend(td_idx[lbl_dev[td_idx] == g][:18].tolist())
        td_idx = np.array(sorted(set(keep_td)), dtype=int)

    X_ec_td, L_ec_td = X_ec_dev[td_idx], lec_dev[td_idx]
    X_eo_td, L_eo_td = X_eo_dev[td_idx], leo_dev[td_idx]
    lbl_td, pid_td = lbl_dev[td_idx], pid_dev[td_idx]

    # Synthesize union ONCE forward (covers Z3a, Z3b, Z5a Fwd!) — huge GPU time savings!
    waves_td_fwd, diag_td_fwd = s24e.synth_eo2ec_v3(X_eo_td, L_eo_td, np.array(["tdbrain"] * len(td_idx)), bundle_3src, device, site_split_b2=False)
    F_ec_td = s24.encode_8_feature_backbones(X_ec_td, L_ec_td, spd_ref_3, fm_args)
    F_arms_td_fwd = {k: s24.encode_8_feature_backbones(w, L_eo_td, spd_ref_3, fm_args) for k, w in waves_td_fwd.items()}

    def _run_td_subset_fwd(sel: np.ndarray, y_sub: np.ndarray, task_seed: int):
        g_sub = pid_td[sel] if int(len(np.unique(pid_td[sel]))) < len(sel) else None
        w_sub = {k: w[sel] for k, w in waves_td_fwd.items()}
        F_ec_sub = {bb: v[sel] for bb, v in F_ec_td.items()}
        F_arms_sub = {k: {bb: v[sel] for bb, v in d_k.items()} for k, d_k in F_arms_td_fwd.items()}
        return s24.eval_5fold_classification_all10(
            X_ec_td[sel], L_ec_td[sel], w_sub, L_eo_td[sel], y_sub, g_sub,
            F_ec_sub, F_arms_sub, F_3_ec, F_3_eo,
            X_ec_dev[ok_3src_idx], lec_dev[ok_3src_idx], X_eo_dev[ok_3src_idx], leo_dev[ok_3src_idx],
            device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=task_seed,
        )

    sel_smc = np.where((lbl_td == "SMC") | (lbl_td == "HC"))[0]
    print(f"  [3A] Z3a TDBRAIN SMC vs HC (n={len(sel_smc)})...", flush=True)
    z3a_smc = _run_td_subset_fwd(sel_smc, (lbl_td[sel_smc] == "SMC").astype(int), SEED + 1301)

    sel_any = np.arange(len(td_idx))
    print(f"  [3B] Z3b TDBRAIN ANY_CLINICAL vs HC (n={len(sel_any)})...", flush=True)
    z3b_any = _run_td_subset_fwd(sel_any, (lbl_td != "HC").astype(int), SEED + 1302)

    sel_mdd = np.where((lbl_td == "MDD") | (lbl_td == "HC"))[0]
    y_mdd = (lbl_td[sel_mdd] == "MDD").astype(int)
    g_mdd = pid_td[sel_mdd] if int(len(np.unique(pid_td[sel_mdd]))) < len(sel_mdd) else None
    print(f"  [3C] Z5a TDBRAIN MDD vs HC Forward (EO -> EC, n={len(sel_mdd)})...", flush=True)
    z5a_mdd_fwd = _run_td_subset_fwd(sel_mdd, y_mdd, SEED + 1401)

    print(f"  [3D] Z5a TDBRAIN MDD vs HC Reverse (EC -> EO, n={len(sel_mdd)})...", flush=True)
    waves_mdd_rev, diag_mdd_rev = s24e.synth_ec2eo_v3(X_ec_td[sel_mdd], L_ec_td[sel_mdd], bundle_3src, device)
    F_eo_mdd = s24.encode_8_feature_backbones(X_eo_td[sel_mdd], L_eo_td[sel_mdd], spd_ref_3, fm_args)
    F_arms_mdd_rev = {k: s24.encode_8_feature_backbones(w, L_ec_td[sel_mdd], spd_ref_3, fm_args) for k, w in waves_mdd_rev.items()}
    z5a_mdd_rev = s24.eval_5fold_classification_all10(
        X_eo_td[sel_mdd], L_eo_td[sel_mdd], waves_mdd_rev, L_ec_td[sel_mdd], y_mdd, g_mdd,
        F_eo_mdd, F_arms_mdd_rev, F_3_eo, F_3_ec,
        X_eo_dev[ok_3src_idx], leo_dev[ok_3src_idx], X_ec_dev[ok_3src_idx], lec_dev[ok_3src_idx],
        device, cnn_epochs=ep_cnn, n_boot=n_boot, seed=SEED + 1402,
    )

    # Zero-tuning confirmatory Gate 3 check on untouched osf_f6pw3!
    osf_we_spd = osf_v0_manifold["WaveEdit_ZS"]["spd_manifold"]["paired_le_dist_mean"]
    osf_gen_spd = min(osf_v0_manifold[g]["spd_manifold"]["paired_le_dist_mean"] for g in ("Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM"))
    osf_we_spdn = osf_v0_manifold["WaveEdit_ZS"]["spd_manifold"]["paired_le_dist_norm_mean"]
    osf_gen_spdn = min(osf_v0_manifold[g]["spd_manifold"]["paired_le_dist_norm_mean"] for g in ("Base_A_Stationary", "1D_CycleGAN", "VQ_VAE", "Standalone_CFM"))

    payload = {
        "protocol": "step25a_xyz_stage2_zero_tuning_confirmatory_20261204",
        "eval_tier": "STRICT_ZERO_TUNING_CONFIRMATORY (frozen Stage-1 WaveEdit-v3 weights loaded via weights_only=True, zero retraining/tuning)",
        "smoke": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "frozen_checkpoint_audit": {
            "dev4_ckpt_path": str(dev4_ckpt_p), "dev4_ckpt_sha256": dev4_sha,
            "src3_ckpt_path": str(src3_ckpt_p), "src3_ckpt_sha256": src3_sha,
        },
        "dimensions": {"X_models": list(s24.ALL_10_MODELS), "Y_primary_method": "WaveEdit_ZS"},
        "osf_f6pw3_zero_tuning_confirmatory_summary": {
            "n_unique_persons": osf["n_unique_persons"], "n_v0_paired": osf["n_v0_paired"], "n_paired_visits": osf["n_paired_visits"],
            "waveedit_zs_spd_raw": osf_we_spd, "best_other_gen_spd_raw": osf_gen_spd,
            "waveedit_zs_spd_norm": osf_we_spdn, "best_other_gen_spd_norm": osf_gen_spdn,
            "zero_tuning_gate3_pass": bool((osf_we_spd < osf_gen_spd) and (osf_we_spdn < osf_gen_spdn)),
            "waveedit_zs_iaf_r": osf_v0_manifold["WaveEdit_ZS"]["individual_neurophys"]["iaf_subject_r"],
            "waveedit_zs_peak_r": osf_v0_manifold["WaveEdit_ZS"]["individual_neurophys"]["periodic_alpha_peak_subject_r"],
            "waveedit_zs_grad_r": osf_v0_manifold["WaveEdit_ZS"]["individual_neurophys"]["occ_front_grad_subject_r"],
        },
        "diagnostics": {"z1a": diag_p1, "z1b": diag_pm, "osf_fwd": diag_osf_fwd, "osf_rev": diag_osf_rev, "td_fwd": diag_td_fwd, "mdd_rev": diag_mdd_rev},
        "z1a_ds003490_pd_vs_hc_all10": z1a_pd_hc,
        "z1b_ds003490_pd_med_on_vs_off_all10": z1b_pd_med,
        "z3a_tdbrain_smc_vs_hc_all10": z3a_smc,
        "z3b_tdbrain_any_clinical_vs_hc_all10": z3b_any,
        "z5a_tdbrain_mdd_eo2ec_all10": z5a_mdd_fwd,
        "z5a_tdbrain_mdd_ec2eo_all10": z5a_mdd_rev,
        "z5b_osf_f6pw3_v0_manifold_and_neurophys": osf_v0_manifold,
        "z5b_osf_f6pw3_v0_identity_8feat": osf_v0_id,
        "z5b_osf_f6pw3_responder_eo2ec_all10": z5b_osf_fwd,
        "z5b_osf_f6pw3_responder_ec2eo_all10": z5b_osf_rev,
    }
    out_p = RES_DIR / ("step25a_stage2_confirmatory_smoke.json" if args.smoke else "step25a_xyz_stage2_clinical_and_osf_confirmatory.json")
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STEP 25A COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===", flush=True)
    print(json.dumps(payload["osf_f6pw3_zero_tuning_confirmatory_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
