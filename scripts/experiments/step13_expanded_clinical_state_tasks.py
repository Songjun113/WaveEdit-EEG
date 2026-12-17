#!/usr/bin/env python3
"""Step 13: Expanded Clinical, Neurological & Physiological-State Cross-Protocol Validation (Train EC -> Test EO).

Tests whether the EXACT SAME 100% FM-blind / task-blind / disease-blind waveform editors
(Baseline_A, A'-2, A'+B, B1_IDGate, B2_RobustGated) generalize without retraining to 6 NEW
cross-protocol (Train EC -> Test EO) clinical & physiological-state binary classification tasks:

  Part A — TDBRAIN Expanded Clinical Tasks (Editor fitted strictly on 3 OTHER dev cohorts: dortmund+lemon+ds007987):
    1. tdbrain_SMC_vs_HC            (n=261: 86 SMC vs 175 HC; 5-fold person-stratified CV)
    2. tdbrain_OCD_vs_HC            (n=216: 41 OCD vs 175 HC; 5-fold person-stratified CV)
    3. tdbrain_ANY_CLINICAL_vs_HC   (n=1,032: 857 diagnosed clinical [excl. UNKNOWN] vs 175 HC; 5-fold stratified CV)
    4. tdbrain_Treatment_Responder  (n=253: 164 Responder vs 89 Non-Responder; 5-fold stratified CV)

  Part B — Zero-Exposure External Physiological-State & Pharmacological Tasks (DEV4 zero-shot editor; 0% FM exposure):
    5. ds004902_SLEEP_DEP_vs_NORM_SLEEP (n=35 paired persons = 70 EC+EO visits; 5-fold GroupKFold by person!)
    6. ds003490_PD_MED_ON_vs_MED_OFF    (n=25 paired PD patients = 50 EC+EO visits; 5-fold GroupKFold by person!)

Evaluated across 4 frozen backbones (welch_165d, welch_si85d, frozen_eegpt, frozen_labram) and 8 test-fold arms:
  Oracle_EC, Direct_EO, Feat_MeanShift (source-only shift), Baseline_A, Aprime_2_Full, Aprime_plus_B_DeepFilt,
  B1_IDGate_DeepFilt, B2_RobustGated.
Reports AUROC, BAcc, Brier, signed & abs probability drift vs Oracle_EC, + 2,000-draw paired Bootstrap 95% CI.

Hardware & Boundaries:
  - Pure CPU capped at 12 threads (OMP_NUM_THREADS=12, torch.set_num_threads(12)); NEVER touches CUDA_VISIBLE_DEVICES.
  - Strictly READ-ONLY on /data0; ZERO sealed pools; ZERO manuscript/decisions edits; ZERO PII saved.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import orthoeeg_route_b_loader as orbl
import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9

MAIN_CACHE = Path("${WAVEEDIT_LEGACY_ROOT}/output/orthoeeg_nc_v2/fm_cache")
SUPP_CACHE = Path("${WAVEEDIT_CACHE_ROOT}/route_b/fm_cache_supplement")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
DEV4_NPZ = RES_DIR / "waveform_4cohort_sub8ep.npz"
EXT5_NPZ = RES_DIR / "waveform_5ext_sub8ep.npz"
OUT_JSON = RES_DIR / "step13_expanded_clinical_state_tasks.json"

SEED = 20261201
MAX_SUB_EP = 8
C_GRID = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
BACKBONES = ("welch_165d", "welch_si85d", "frozen_eegpt", "frozen_labram")
EDITORS = ("Baseline_A", "Aprime_2_Full", "Aprime_plus_B_DeepFilt", "B1_IDGate_DeepFilt", "B2_RobustGated")
ALL_ARMS = ("Oracle_EC", "Direct_EO", "Feat_MeanShift", *EDITORS)


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _worker_load_supp_sub8(args: Tuple[int, Dict[str, Any]]) -> Dict[str, Any] | None:
    idx, job = args
    r = orbl._worker_load_route_b(job)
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
        "cond_code": str(r["cond_code"]),
        "n_ep": int(ep.shape[0]),
        "dur_s": float(r["dur_s"]),
        "k_sub": k,
        "sub_ep": ep[:k].copy(),
    }


def extract_paired_state_waveforms(cohort: str, cond_neg: str, cond_pos: str) -> Dict[str, Any]:
    """Extract aligned sub-8-epoch 200 Hz CAR CH16 waveforms for within-subject paired EC+EO states."""
    ez = np.load(SUPP_CACHE / "eegpt_supplement.npz", allow_pickle=True)
    ec_c = ez["cohort_code"].astype(str)
    ec_p = ez["anon_person_id"]
    ec_v = ez["visit_idx"]
    ec_e = ez["eye_state"].astype(str)
    ec_cd = ez["cond_code"].astype(str)
    ec_n = ez["n_ep"]
    ec_d = ez["dur_s"]

    cache_rows = []
    for i in range(len(ec_c)):
        if ec_c[i].lower() == cohort:
            cache_rows.append((int(ec_p[i]), int(ec_v[i]), ec_e[i], ec_cd[i], int(ec_n[i]), float(ec_d[i])))

    jobs = orbl.build_route_b_jobs(cohorts=(cohort,))
    with Pool(processes=8) as pool:
        loaded = [x for x in pool.imap(_worker_load_supp_sub8, list(enumerate(jobs)), chunksize=4) if x is not None]

    assert len(loaded) == len(cache_rows), f"{cohort}: loaded={len(loaded)} != cache={len(cache_rows)}"
    wmap = {}
    for rec, (apid, vis, eye, cond, nep, dur) in zip(loaded, cache_rows):
        assert rec["visit_idx"] == vis and rec["eye_state"] == eye and rec["n_ep"] == nep
        wmap[(apid, cond, eye)] = rec

    # Keep ONLY persons who have BOTH EC+EO in cond_neg AND BOTH EC+EO in cond_pos!
    pids = sorted({
        p for (p, cd, ey) in wmap
        if (p, cond_neg, "EC") in wmap and (p, cond_neg, "EO") in wmap
        and (p, cond_pos, "EC") in wmap and (p, cond_pos, "EO") in wmap
    })

    n_rows = len(pids) * 2
    X_ec = np.zeros((n_rows, MAX_SUB_EP, 16, 800), dtype=np.float32)
    X_eo = np.zeros((n_rows, MAX_SUB_EP, 16, 800), dtype=np.float32)
    L_ec = np.zeros(n_rows, dtype=np.int32)
    L_eo = np.zeros(n_rows, dtype=np.int32)
    y = np.zeros(n_rows, dtype=int)
    groups = np.zeros(n_rows, dtype=int)

    row = 0
    for p in pids:
        for label_val, cd in [(0, cond_neg), (1, cond_pos)]:
            rec_ec = wmap[(p, cd, "EC")]
            rec_eo = wmap[(p, cd, "EO")]
            X_ec[row, : rec_ec["k_sub"]] = rec_ec["sub_ep"]
            X_eo[row, : rec_eo["k_sub"]] = rec_eo["sub_ep"]
            L_ec[row] = rec_ec["k_sub"]
            L_eo[row] = rec_eo["k_sub"]
            y[row] = label_val
            groups[row] = p
            row += 1

    return {"X_ec": X_ec, "X_eo": X_eo, "L_ec": L_ec, "L_eo": L_eo, "y": y, "groups": groups, "n_persons": len(pids)}


def fit_ec_logistic_cv(X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray | None, seed: int) -> Tuple[LogisticRegression, np.ndarray, np.ndarray, float]:
    if groups_tr is not None and len(np.unique(groups_tr)) >= 3:
        splitter = list(GroupKFold(n_splits=3).split(X_tr, y_tr, groups_tr))
    else:
        n_sp = 3 if min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1))) >= 3 else 2
        splitter = list(StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed).split(X_tr, y_tr))

    best_c, best_auc = C_GRID[0], -1.0
    for c_val in C_GRID:
        aucs = []
        for itr, iva in splitter:
            if len(np.unique(y_tr[itr])) < 2 or len(np.unique(y_tr[iva])) < 2:
                continue
            mu = np.mean(X_tr[itr], axis=0)
            sd = np.maximum(np.std(X_tr[itr], axis=0), 1e-6)
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
            clf.fit((X_tr[itr] - mu) / sd, y_tr[itr])
            aucs.append(float(roc_auc_score(y_tr[iva], clf.predict_proba((X_tr[iva] - mu) / sd)[:, 1])))
        sc = float(np.mean(aucs)) if aucs else 0.5
        if sc > best_auc:
            best_auc, best_c = sc, c_val
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
    clf.fit((X_tr - mu) / sd, y_tr)
    return clf, mu, sd, float(best_c)


def eval_binary_oof(y: np.ndarray, p: np.ndarray, p_ec: np.ndarray) -> dict[str, float]:
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "bacc": round(float(balanced_accuracy_score(y, p >= 0.5)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "delta_p_signed_vs_ec": round(float(np.mean(p - p_ec)), 4),
        "delta_p_abs_vs_ec": round(float(np.mean(np.abs(p - p_ec))), 4),
    }


def paired_boot_clf(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, p_ec: np.ndarray, groups: np.ndarray | None, n_boot: int = 2000) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 616)
    d_auc, d_brier, d_dp = [], [], []
    if groups is not None:
        uniq_g = np.unique(groups)
        g_to_idx = [np.where(groups == g)[0] for g in uniq_g]
        ng = len(uniq_g)
        for _ in range(n_boot):
            pick = rng.integers(0, ng, size=ng)
            idx = np.concatenate([g_to_idx[k] for k in pick])
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            d_auc.append(float(roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])))
            d_brier.append(float(brier_score_loss(yb, pa[idx]) - brier_score_loss(yb, pb[idx])))
            d_dp.append(float(abs(np.mean(pa[idx] - p_ec[idx])) - abs(np.mean(pb[idx] - p_ec[idx]))))
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            d_auc.append(float(roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])))
            d_brier.append(float(brier_score_loss(yb, pa[idx]) - brier_score_loss(yb, pb[idx])))
            d_dp.append(float(abs(np.mean(pa[idx] - p_ec[idx])) - abs(np.mean(pb[idx] - p_ec[idx]))))

    def _ci(a):
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    return {
        "delta_auroc": round(float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), 4),
        "delta_auroc_ci95": _ci(d_auc),
        "delta_brier": round(float(brier_score_loss(y, pa) - brier_score_loss(y, pb)), 4),
        "delta_brier_ci95": _ci(d_brier),
        "delta_signed_drift_mag": round(float(abs(np.mean(pa - p_ec)) - abs(np.mean(pb - p_ec))), 4),
        "delta_signed_drift_mag_ci95": _ci(d_dp),
    }


def run_5fold_task(
    task_name: str,
    y: np.ndarray,
    feats_by_bb: Dict[str, Dict[str, np.ndarray]],
    groups: np.ndarray | None,
    n_boot: int,
) -> dict[str, Any]:
    if groups is not None:
        splits = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups))
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))

    res: dict[str, Any] = {
        "n_samples": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "n_unique_persons": int(len(np.unique(groups))) if groups is not None else int(len(y)),
        "cv_type": "5fold_GroupKFold_by_person" if groups is not None else "5fold_StratifiedKFold_by_person",
        "backbones": {},
    }
    for bb in BACKBONES:
        F_map = feats_by_bb[bb]
        oof = {a: np.zeros(len(y), dtype=np.float64) for a in ALL_ARMS}
        for fi, (tr, te) in enumerate(splits):
            g_tr = groups[tr] if groups is not None else None
            clf, mu, sd, _ = fit_ec_logistic_cv(F_map["Oracle_EC"][tr], y[tr], g_tr, seed=SEED + fi * 17)
            for a in ALL_ARMS:
                oof[a][te] = clf.predict_proba((F_map[a][te] - mu) / sd)[:, 1]
        p_ec = oof["Oracle_EC"]
        met = {a: eval_binary_oof(y, oof[a], p_ec) for a in ALL_ARMS}
        boot = {}
        for ed in ("Aprime_2_Full", "Aprime_plus_B_DeepFilt", "B1_IDGate_DeepFilt", "B2_RobustGated"):
            boot[f"{ed}_vs_Direct_EO"] = paired_boot_clf(y, oof[ed], oof["Direct_EO"], p_ec, groups, n_boot)
            boot[f"{ed}_vs_Feat_MeanShift"] = paired_boot_clf(y, oof[ed], oof["Feat_MeanShift"], p_ec, groups, n_boot)
        res["backbones"][bb] = {"arms": met, "paired_bootstrap_ci95": boot}
        print(
            f"  [{task_name:30s} | {bb:13s}] EC={met['Oracle_EC']['auroc']:.3f}/{met['Oracle_EC']['brier']:.3f} | "
            f"EO={met['Direct_EO']['auroc']:.3f}/{met['Direct_EO']['brier']:.3f} (dP={met['Direct_EO']['delta_p_signed_vs_ec']:+.3f}) | "
            f"MS={met['Feat_MeanShift']['auroc']:.3f}/{met['Feat_MeanShift']['brier']:.3f} | "
            f"A'2={met['Aprime_2_Full']['auroc']:.3f}/{met['Aprime_2_Full']['brier']:.3f} | "
            f"B1={met['B1_IDGate_DeepFilt']['auroc']:.3f}/{met['B1_IDGate_DeepFilt']['brier']:.3f} | "
            f"B2={met['B2_RobustGated']['auroc']:.3f}/{met['B2_RobustGated']['brier']:.3f} (dP={met['B2_RobustGated']['delta_p_signed_vs_ec']:+.3f})",
            flush=True,
        )
    return res


def encode_4_bb(X_ep: np.ndarray, lengths: np.ndarray, fm_objs) -> Dict[str, np.ndarray]:
    lb_m, lb_c, ep_m, ep_c, m256, dev = fm_objs
    wm = s7.extract_welch_and_morphology(X_ep, lengths)
    ze, zl = s7.encode_frozen_fms(X_ep, lengths, lb_m, lb_c, ep_m, ep_c, m256, dev, max_ep=s7.FM_MAX_EP, batch_size=128)
    return {"welch_165d": wm["feat_165"], "welch_si85d": wm["feat_si85"], "frozen_eegpt": ze, "frozen_labram": zl}


def fit_and_apply_all_editors(
    X_eo_src, L_eo_src, X_ec_src, M_eo_src, M_eo_inv_src, dM_src, cv64_src, c_src,
    X_eo_tgt, L_eo_tgt, M_eo_tgt, M_eo_inv_tgt, cv64_tgt,
    dev_cpu: torch.device, epochs_nn: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    n_s, n_t = len(L_eo_src), len(L_eo_tgt)
    X_inv_s = M_eo_inv_src.reshape(n_s, 720).astype(np.float64)
    X_inv_t = M_eo_inv_tgt.reshape(n_t, 720).astype(np.float64)
    m_eq = s7.fit_ridge_loco_cv(X_inv_s, dM_src.reshape(n_s, 720), c_src, equal_cohort=True)
    dM_s = s7.predict_ridge(m_eq, X_inv_s).reshape(n_s, 16, 45)
    dM_t = s7.predict_ridge(m_eq, X_inv_t).reshape(n_t, 16, 45)

    X_baseA = s9.synthesize_baseline_A(X_eo_tgt, L_eo_tgt, dM_t)
    X_ap2_s = s7.synthesize_Aprime_2(X_eo_src, L_eo_src, M_eo_src, dM_s, kappa=1.5)
    X_ap2_t = s7.synthesize_Aprime_2(X_eo_tgt, L_eo_tgt, M_eo_tgt, dM_t, kappa=1.5)

    m_df_base = s7.train_deepfilternet(X_ap2_s, X_ec_src, c_src, dev_cpu, use_id_gate=False, epochs=epochs_nn)
    m_df_b1 = s7.train_deepfilternet(X_ap2_s, X_ec_src, c_src, dev_cpu, use_id_gate=True, epochs=epochs_nn)

    X_apB_t = s7.apply_deepfilternet(m_df_base, X_ap2_t, L_eo_tgt, dev_cpu)
    X_b1_t = s7.apply_deepfilternet(m_df_b1, X_ap2_t, L_eo_tgt, dev_cpu)

    X_inv_g, kappa_t, gdiag = s9.compute_robust_ood_gate(X_inv_s, c_src, cv64_src, X_inv_t, cv64_tgt, base_kappa=1.5)
    dM_b2 = s7.predict_ridge(m_eq, X_inv_g).reshape(n_t, 16, 45)
    X_ap2_b2 = s7.synthesize_Aprime_2(X_eo_tgt, L_eo_tgt, M_eo_tgt, dM_b2, kappa=kappa_t)
    X_b2_t = s7.apply_deepfilternet(m_df_b1, X_ap2_b2, L_eo_tgt, dev_cpu)

    return {
        "Baseline_A": X_baseA,
        "Aprime_2_Full": X_ap2_t,
        "Aprime_plus_B_DeepFilt": X_apB_t,
        "B1_IDGate_DeepFilt": X_b1_t,
        "B2_RobustGated": X_b2_t,
    }, gdiag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(12)
    dev_cpu = torch.device("cpu")
    epochs_nn = 2 if args.smoke else 20
    n_boot = 200 if args.smoke else 2000

    # Load DEV4 + clinical labels + responder map
    d4 = np.load(DEV4_NPZ, allow_pickle=True)
    e5 = np.load(EXT5_NPZ, allow_pickle=True)
    c_dev = d4["cohort_code"].astype(str)
    pid_dev = d4["anon_person_id"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)

    # Load tdbrain responder labels (0 / 1 / -1) from main eegpt_full.npz
    ez = np.load(MAIN_CACHE / "eegpt_full.npz", allow_pickle=True)
    ez_c, ez_p, ez_v, ez_e, ez_r = ez["cohort_code"].astype(str), ez["anon_person_id"], ez["visit_idx"], ez["eye_state"].astype(str), ez["responder"]
    resp_map = {int(ez_p[i]): int(ez_r[i]) for i in range(len(ez_c)) if ez_c[i].lower() == "tdbrain" and int(ez_v[i]) == 0 and ez_e[i] == "EC"}
    resp_dev = np.array([resp_map.get(int(pid_dev[i]), -1) if c_dev[i] == "tdbrain" else -1 for i in range(len(c_dev))], dtype=int)

    if args.smoke:
        keep = []
        for c in s7.DEV_COHORTS:
            idx = np.where(c_dev == c)[0]
            if c == "tdbrain":
                for g in ("HC", "SMC", "OCD", "MDD"):
                    keep.extend(idx[lbl_dev[idx] == g][:12].tolist())
                # Also ensure responders present
                keep.extend(idx[resp_dev[idx] == 1][:10].tolist())
                keep.extend(idx[resp_dev[idx] == 0][:10].tolist())
            else:
                keep.extend(idx[:20].tolist())
        keep = np.array(sorted(set(keep)), dtype=int)
        c_dev, pid_dev, lbl_dev, resp_dev = c_dev[keep], pid_dev[keep], lbl_dev[keep], resp_dev[keep]
        X_ec_dev, X_eo_dev, lec_dev, leo_dev = X_ec_dev[keep], X_eo_dev[keep], lec_dev[keep], leo_dev[keep]

    lb_m, lb_c = s7.load_frozen_labram_ch16(dev_cpu)
    ep_m, ep_c, m256 = s7.load_frozen_eegpt_ch16(dev_cpu)
    fm_objs = (lb_m, lb_c, ep_m, ep_c, m256, dev_cpu)

    print(f"Precomputing DEV4 STFT & morphology (n={len(c_dev)})...", flush=True)
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    cv64_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)["patch64_cv"]

    # Source-only feature shifts (computed cleanly from 2-epoch encodings of src cohorts)
    F_ec_dev = encode_4_bb(X_ec_dev, lec_dev, fm_objs)
    F_eo_dev = encode_4_bb(X_eo_dev, leo_dev, fm_objs)

    tasks_out: dict[str, Any] = {}

    # =========================================================================
    # PART A: TDBRAIN Expanded Clinical Tasks (Strictly 3-Source LOCO Editor)
    # =========================================================================
    print("\n=== PART A: TDBRAIN Expanded Clinical Tasks (3-Source LOCO Editor: dortmund+lemon+ds007987) ===", flush=True)
    src3_m = c_dev != "tdbrain"
    td_eval_idx = np.where((c_dev == "tdbrain") & ((lbl_dev != "UNKNOWN") | (resp_dev >= 0)))[0]
    print(f"  3-source train N={int(src3_m.sum())} | tdbrain eval union N={len(td_eval_idx)}", flush=True)

    td_ed_waves, td_gdiag = fit_and_apply_all_editors(
        X_eo_dev[src3_m], leo_dev[src3_m], X_ec_dev[src3_m], M_eo_dev[src3_m], M_eo_inv_dev[src3_m], dM_dev[src3_m], cv64_eo_dev[src3_m], c_dev[src3_m],
        X_eo_dev[td_eval_idx], leo_dev[td_eval_idx], M_eo_dev[td_eval_idx], M_eo_inv_dev[td_eval_idx], cv64_eo_dev[td_eval_idx],
        dev_cpu, epochs_nn,
    )
    src3_shifts = {bb: np.mean(F_ec_dev[bb][src3_m] - F_eo_dev[bb][src3_m], axis=0) for bb in BACKBONES}

    td_feats: Dict[str, Dict[str, np.ndarray]] = {bb: {} for bb in BACKBONES}
    for bb in BACKBONES:
        td_feats[bb]["Oracle_EC"] = F_ec_dev[bb][td_eval_idx]
        td_feats[bb]["Direct_EO"] = F_eo_dev[bb][td_eval_idx]
        td_feats[bb]["Feat_MeanShift"] = F_eo_dev[bb][td_eval_idx] + src3_shifts[bb]
    for ed in EDITORS:
        enc = encode_4_bb(td_ed_waves[ed], leo_dev[td_eval_idx], fm_objs)
        for bb in BACKBONES:
            td_feats[bb][ed] = enc[bb]

    td_lbl = lbl_dev[td_eval_idx]
    td_resp = resp_dev[td_eval_idx]

    td_task_defs = [
        ("tdbrain_SMC_vs_HC", np.where((td_lbl == "SMC") | (td_lbl == "HC"))[0], lambda sel: (td_lbl[sel] == "SMC").astype(int)),
        ("tdbrain_OCD_vs_HC", np.where((td_lbl == "OCD") | (td_lbl == "HC"))[0], lambda sel: (td_lbl[sel] == "OCD").astype(int)),
        ("tdbrain_ANY_CLINICAL_vs_HC", np.where(td_lbl != "UNKNOWN")[0], lambda sel: (td_lbl[sel] != "HC").astype(int)),
        ("tdbrain_Treatment_Responder", np.where(td_resp >= 0)[0], lambda sel: (td_resp[sel] == 1).astype(int)),
    ]
    for tname, sel, y_fn in td_task_defs:
        yb = y_fn(sel)
        sub_f = {bb: {a: td_feats[bb][a][sel] for a in ALL_ARMS} for bb in BACKBONES}
        tasks_out[tname] = run_5fold_task(tname, yb, sub_f, groups=None, n_boot=n_boot)

    # =========================================================================
    # PART B: Zero-Exposure External Physiological-State & Pharmacological Tasks (DEV4 Editor)
    # =========================================================================
    print("\n=== PART B: Zero-Exposure External State Tasks (DEV4 Editor, 0% FM Exposure, 5-Fold GroupKFold) ===", flush=True)
    ds49_pack = extract_paired_state_waveforms("ds004902", "NORM_SLEEP", "SLEEP_DEP")
    ds34_pack = extract_paired_state_waveforms("ds003490", "MED_OFF", "MED_ON")
    print(f"  Extracted ds004902 SD vs NS: {ds49_pack['n_persons']} persons ({len(ds49_pack['y'])} paired visits)")
    print(f"  Extracted ds003490 PD ON vs OFF: {ds34_pack['n_persons']} persons ({len(ds34_pack['y'])} paired visits)")

    # Fit ONE DEV4 zero-shot editor (all 4 dev cohorts, 100% blind to ds004902/ds003490!)
    n_d4 = len(c_dev)
    X_inv_d4 = M_eo_inv_dev.reshape(n_d4, 720).astype(np.float64)
    m_eq_d4 = s7.fit_ridge_loco_cv(X_inv_d4, dM_dev.reshape(n_d4, 720), c_dev, equal_cohort=True)
    dM_d4_s = s7.predict_ridge(m_eq_d4, X_inv_d4).reshape(n_d4, 16, 45)
    X_ap2_d4 = s7.synthesize_Aprime_2(X_eo_dev, leo_dev, M_eo_dev, dM_d4_s, kappa=1.5)
    m_df_base_d4 = s7.train_deepfilternet(X_ap2_d4, X_ec_dev, c_dev, dev_cpu, use_id_gate=False, epochs=epochs_nn)
    m_df_b1_d4 = s7.train_deepfilternet(X_ap2_d4, X_ec_dev, c_dev, dev_cpu, use_id_gate=True, epochs=epochs_nn)
    src4_shifts = {bb: np.mean(F_ec_dev[bb] - F_eo_dev[bb], axis=0) for bb in BACKBONES}

    ext_gate_diags = {}
    for tname, pack in [
        ("ds004902_SLEEP_DEP_vs_NORM_SLEEP", ds49_pack),
        ("ds003490_PD_MED_ON_vs_MED_OFF", ds34_pack),
    ]:
        X_ec_t, X_eo_t, L_ec_t, L_eo_t = pack["X_ec"], pack["X_eo"], pack["L_ec"], pack["L_eo"]
        nt = len(L_eo_t)
        M_eo_t = s7.compute_mean_log_stft_45(X_eo_t, L_eo_t)
        M_eo_inv_t = (M_eo_t - np.mean(M_eo_t, axis=(1, 2), keepdims=True)).reshape(nt, 720).astype(np.float64)
        cv64_t = s7.extract_welch_and_morphology(X_eo_t, L_eo_t)["patch64_cv"]

        dM_t = s7.predict_ridge(m_eq_d4, M_eo_inv_t).reshape(nt, 16, 45)
        X_baseA = s9.synthesize_baseline_A(X_eo_t, L_eo_t, dM_t)
        X_ap2_t = s7.synthesize_Aprime_2(X_eo_t, L_eo_t, M_eo_t, dM_t, kappa=1.5)
        X_apB_t = s7.apply_deepfilternet(m_df_base_d4, X_ap2_t, L_eo_t, dev_cpu)
        X_b1_t = s7.apply_deepfilternet(m_df_b1_d4, X_ap2_t, L_eo_t, dev_cpu)

        X_inv_g, kappa_t, gdiag = s9.compute_robust_ood_gate(X_inv_d4, c_dev, cv64_eo_dev, M_eo_inv_t, cv64_t, base_kappa=1.5)
        dM_b2 = s7.predict_ridge(m_eq_d4, X_inv_g).reshape(nt, 16, 45)
        X_ap2_b2 = s7.synthesize_Aprime_2(X_eo_t, L_eo_t, M_eo_t, dM_b2, kappa=kappa_t)
        X_b2_t = s7.apply_deepfilternet(m_df_b1_d4, X_ap2_b2, L_eo_t, dev_cpu)
        ext_gate_diags[tname] = gdiag

        ed_waves = {
            "Baseline_A": X_baseA,
            "Aprime_2_Full": X_ap2_t,
            "Aprime_plus_B_DeepFilt": X_apB_t,
            "B1_IDGate_DeepFilt": X_b1_t,
            "B2_RobustGated": X_b2_t,
        }
        f_ec = encode_4_bb(X_ec_t, L_ec_t, fm_objs)
        f_eo = encode_4_bb(X_eo_t, L_eo_t, fm_objs)
        t_feats: Dict[str, Dict[str, np.ndarray]] = {bb: {} for bb in BACKBONES}
        for bb in BACKBONES:
            t_feats[bb]["Oracle_EC"] = f_ec[bb]
            t_feats[bb]["Direct_EO"] = f_eo[bb]
            t_feats[bb]["Feat_MeanShift"] = f_eo[bb] + src4_shifts[bb]
        for ed in EDITORS:
            enc = encode_4_bb(ed_waves[ed], L_eo_t, fm_objs)
            for bb in BACKBONES:
                t_feats[bb][ed] = enc[bb]

        tasks_out[tname] = run_5fold_task(tname, pack["y"], t_feats, groups=pack["groups"], n_boot=n_boot)

    out = {
        "protocol": "route1_step13_expanded_clinical_state_tasks_20261202",
        "smoke_mode": bool(args.smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "compliance": {
            "fm_blind_task_blind_editor": True,
            "tdbrain_editor_strictly_3source_loco": True,
            "external_state_editor_strictly_dev4_zero_shot": True,
            "external_state_tasks_fm_exposure": "0/5_absent",
            "pure_cpu_12_threads": True,
            "cuda_visible_devices_touched": False,
            "data0_written": False,
            "sealed_pools_touched": False,
        },
        "b2_gate_diags": {"tdbrain": td_gdiag, **ext_gate_diags},
        "tasks": tasks_out,
    }
    if not args.smoke:
        OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== STEP 13 COMPLETE in {out['elapsed_sec']}s -> {OUT_JSON} (SHA256[:16]={sha256_prefix(OUT_JSON)}) ===")
    else:
        print(f"\n=== STEP 13 SMOKE TEST PASSED in {out['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
