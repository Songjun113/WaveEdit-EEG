#!/usr/bin/env python3
"""
Step 58a: Hangzhou Seventh People's Hospital Private Clinical Endpoints & Medication Confounding Audit.

Strictly read-only on `/data0` and `${WAVEEDIT_HOSPITAL_A_ROOT}`; ZERO PII written to any output file;
SHA-256 locks verified before & after execution.

Three clinical sub-audits:
  1. HAMD-24 Clinical Depression Severity (`${WAVEEDIT_HOSPITAL_A_HAMD_ROOT}`):
     - Primary view: `depression_only_nearest_7d.csv` (752 patients / 820 pairs; strictly obeying
       locked `patient_split.csv`: train=666 / val=78 / test=76, zero patient leakage).
     - Supplementary view: `depression_only_nearest_30d.csv` + repeat-visit patients longitudinal
       consistency (`Delta-HAMD` vs `Delta-pred` & repeat correlation).
     - Arms: `Raw` | `Despike_Only` | `Discard_EO_M4Orig` | `Despike_Then_M4Orig_SoftEdit` |
       `Despike_Then_M4Prot_SoftEdit` across `Welch-SI85d`, `Welch-165d`, `Riemannian SPD`,
       frozen `EEGPT`, and frozen `LaBraM`.
  2. Full 9,282 Outpatient First-Visit Cohort (`${WAVEEDIT_HOSPITAL_A_ROOT}`):
     - Single parallel streaming pass evaluating:
       (a) Age-stratified Brain-Age offset (`<50 yr`, `>50 yr` [n~3,907], `>70 yr` [n~703]) under
           `Raw`, `Despike_Only`, `Despike_Then_M4Orig`, `Despike_Then_M4Prot`;
       (b) Patient-grouped 5-fold CV for `SCZ vs Anxiety`, `SCZ vs Depression`, and `Sex` comparing
           `Raw` vs `Despike_Only` vs `Despike_Then_M4Orig` vs `Despike_Then_M4Prot` (AUROC, Brier, 95% CIs).
  3. Psychiatric Medication Confounding Audit (EHR `drug_flags` linked strictly in-memory via opaque `rec_slot`):
     - Audits BOTH the returning longitudinal EHR cohort AND the full 2,291 prognosis EHR cohort.
     - Quantifies unadjusted and age/sex/diagnosis-adjusted associations of `antipsychotic`, `bzd`,
       `mood_stabilizer`, `ssri`, `snri`, `other_ad`, and `polypharmacy (>=2 classes)` with router
       outputs (`p_spec`, `p_ocular`, `p_m4`, `p_prot_eff`, flagged EO fraction `p>=0.50`, and `>=30%` EO).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "16")
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
GATE_JSON = RES_DIR / "step57_protgate_params.json"
HAMD_ROOT = Path("${WAVEEDIT_HOSPITAL_A_HAMD_ROOT}")
EHR_DIR = Path("${WAVEEDIT_CACHE_ROOT}/route_b/pilot_psyeeg_ehr_v1")
OUT_JSON = RES_DIR / "step58a_hangzhou7_clinical_hamd_and_meds.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step14_literature_baselines_and_authenticity as s14
import step17_psyeeg_9284_hospital_deployment as s17
import step24_xyz_stage1_sota_audit as s24
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step55_reviewer_remediation_audit as s55
import step57_sol_remediation_and_protgate as s57

SEED = 20261214
EXPECTED_LOCKED_SHA256 = {
    "v4_dev4": "c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199",
    "router_dev4": "b110d6c9cb65d8597a443d68e79e6ac5cc9a38969d57a995d1c7ef72d475c7f7",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_load_edf_wins(task: Tuple[int, str, int]) -> Dict[str, Any]:
    """Read-only EDF parser returning CAR-referenced 4-s windows (K, 16, 800) with ZERO PII."""
    idx, edf_path, max_win = task
    res = s17._worker_load_psyeeg_edf((idx, edf_path))
    if not res["ok"]:
        return {"idx": idx, "ok": False}
    wins = res["wins"].astype(np.float32)
    if len(wins) > max_win:
        wins = wins[:max_win]
    wins = wins - wins.mean(axis=1, keepdims=True)
    return {"idx": idx, "ok": True, "wins": wins}


def _extract_5feat_one(
    wins: np.ndarray,
    lb_m: Any,
    lb_ch: Any,
    ep_m: Any,
    ep_cids: Any,
    m200_256: Any,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Welch-SI85d, Welch-165d, SPD cov (16x16), frozen EEGPT (512), frozen LaBraM (200)."""
    K = len(wins)
    X1 = wins[None, :, :, :].astype(np.float32)
    L1 = np.array([K], dtype=int)
    W = s7.extract_welch_and_morphology(X1, L1)
    w_si85 = W["feat_si85"][0].astype(np.float64)
    w_165 = W["feat_165"][0].astype(np.float64)
    covs = []
    for k in range(K):
        wk = wins[k].astype(np.float64)
        wk = wk - np.mean(wk, axis=1, keepdims=True)
        c = (wk @ wk.T) / max(1, wk.shape[1] - 1) + 1e-4 * np.eye(16, dtype=np.float64)
        covs.append(c)
    cov_m = np.mean(covs, axis=0).astype(np.float64)
    Z_ep, Z_lb = s7.encode_frozen_fms(X1, L1, lb_m, lb_ch, ep_m, ep_cids, m200_256, device, max_ep=24)
    ep_e = Z_ep[0].astype(np.float64)
    lb_e = Z_lb[0].astype(np.float64)
    return w_si85, w_165, cov_m, ep_e, lb_e


def _apply_4arms_to_wins(
    w_raw: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    device: torch.device,
    include_discard: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    K = len(w_raw)
    X1 = w_raw[None, :, :, :]
    L1 = np.array([K], dtype=int)
    w_desp = s24.apply_car(s7.apply_short_window_compression(X1, L1, kappa=1.5), L1)[0]
    sc_desp = s57.score_router_variants_windows(w_desp, router_ckpt, gate_params)
    w_v4 = s42.synth_eo2ec_v4(w_desp[None, :, :, :], L1, b_v4_dev4, device)["WaveEdit_v4_ZS"][0]

    wm4_o = sc_desp["w_m4_orig"].astype(np.float32)
    wm4_p = sc_desp["w_prot"].astype(np.float32)
    mix_o = (1.0 - wm4_o[:, None, None]) * w_desp + wm4_o[:, None, None] * w_v4
    mix_o -= mix_o.mean(axis=1, keepdims=True)
    mix_p = (1.0 - wm4_p[:, None, None]) * w_desp + wm4_p[:, None, None] * w_v4
    mix_p -= mix_p.mean(axis=1, keepdims=True)

    out = {
        "Raw": w_raw,
        "Despike_Only": w_desp,
        "Despike_Then_M4Orig_SoftEdit": mix_o,
        "Despike_Then_M4Prot_SoftEdit": mix_p,
    }
    if include_discard:
        keep = np.flatnonzero(sc_desp["p_m4"] < 0.50)
        if len(keep) == 0:
            keep = np.array([int(np.argmin(sc_desp["p_m4"]))], dtype=int)
        out["Discard_EO_M4Orig"] = w_desp[keep]
    return out, sc_desp


# =============================================================================
# PART 1: HAMD-24 CLINICAL DEPRESSION SEVERITY (STRICT LOCKED PATIENT SPLIT!)
# =============================================================================
def run_hamd24_audit(
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    lb_m: Any, lb_ch: Any, ep_m: Any, ep_cids: Any, m200_256: Any,
    device: torch.device,
    n_boot: int,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 58A | PART 1] Hangzhou 7th HAMD-24 Severity Audit (Locked Patient Split) ===", flush=True)
    views_out = {}
    for vtag, csv_name in (
        ("primary_nearest_7d", "depression_only_nearest_7d.csv"),
        ("supp_nearest_30d", "depression_only_nearest_30d.csv"),
    ):
        vpath = HAMD_ROOT / "views" / csv_name
        with vpath.open("r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        # Also verify against patient_split.csv
        ps_map = {}
        with (HAMD_ROOT / "patient_split.csv").open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                ps_map[r["subject_id"].strip()] = r["split"].strip()
        for r in rows:
            sid = r["subject_id"].strip()
            assert sid in ps_map and r["split"].strip() == ps_map[sid], "HAMD patient_split.csv mismatch or missing subject"

        if smoke:
            tr_r = [r for r in rows if r["split"] == "train"][:60]
            va_r = [r for r in rows if r["split"] == "validation"][:20]
            te_r = [r for r in rows if r["split"] == "test"][:25]
            rows = tr_r + va_r + te_r

        tasks = [(i, r["eeg_path"], 24) for i, r in enumerate(rows)]
        with ProcessPoolExecutor(max_workers=12) as ex:
            loaded = list(ex.map(_worker_load_edf_wins, tasks, chunksize=8))

        valid_idx = [r["idx"] for r in loaded if r["ok"]]
        N = len(valid_idx)
        y_hamd = np.array([float(rows[i]["hamd_reported_total"]) for i in valid_idx], dtype=np.float64)
        splits = np.array([rows[i]["split"].strip() for i in valid_idx])
        subjs = np.array([rows[i]["subject_id"].strip() for i in valid_idx])
        dates = np.array([rows[i]["eeg_date"].strip() for i in valid_idx])

        # Verify ZERO patient leakage across train / validation / test!
        s_tr = set(subjs[splits == "train"])
        s_va = set(subjs[splits == "validation"])
        s_te = set(subjs[splits == "test"])
        assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, "HAMD patient leakage!"

        arms = ("Raw", "Despike_Only", "Discard_EO_M4Orig", "Despike_Then_M4Orig_SoftEdit", "Despike_Then_M4Prot_SoftEdit")
        feats = {
            a: {
                "welch_si85d": np.zeros((N, 85), dtype=np.float64),
                "welch_165d": np.zeros((N, 165), dtype=np.float64),
                "spd_cov": np.zeros((N, 16, 16), dtype=np.float64),
                "eegpt": np.zeros((N, 512), dtype=np.float64),
                "labram": np.zeros((N, 200), dtype=np.float64),
            }
            for a in arms
        }
        all_pm4, all_pprot, all_worig, all_wprot = [], [], [], []
        for j, vi in enumerate(valid_idx):
            arm_wins, sc_d = _apply_4arms_to_wins(loaded[vi]["wins"], b_v4_dev4, router_ckpt, gate_params, device, include_discard=True)
            all_pm4.append(sc_d["p_m4"]); all_pprot.append(sc_d["p_prot_eff"])
            all_worig.append(sc_d["w_m4_orig"]); all_wprot.append(sc_d["w_prot"])
            for a in arms:
                si, w165, cv, ep, lb = _extract_5feat_one(arm_wins[a], lb_m, lb_ch, ep_m, ep_cids, m200_256, device)
                feats[a]["welch_si85d"][j] = si
                feats[a]["welch_165d"][j] = w165
                feats[a]["spd_cov"][j] = cv
                feats[a]["eegpt"][j] = ep
                feats[a]["labram"][j] = lb

        m_tr = splits == "train"
        m_va = splits == "validation"
        m_te = splits == "test"
        models = ("welch_si85d", "welch_165d", "riemannian_spd", "eegpt", "labram")

        def _fit_and_eval_split(tr_arm: str, te_arm: str) -> Dict[str, np.ndarray]:
            ref = s14.riemannian_mean(feats[tr_arm]["spd_cov"][m_tr])
            preds_all = {}
            for m in models:
                X_tr = s49._spd_tangent_general(feats[tr_arm]["spd_cov"][m_tr], ref) if m == "riemannian_spd" else feats[tr_arm][m][m_tr]
                X_va = s49._spd_tangent_general(feats[tr_arm]["spd_cov"][m_va], ref) if m == "riemannian_spd" else feats[tr_arm][m][m_va]
                X_full = s49._spd_tangent_general(feats[te_arm]["spd_cov"], ref) if m == "riemannian_spd" else feats[te_arm][m]
                sc = StandardScaler().fit(X_tr)
                X_tr_s = np.nan_to_num(sc.transform(X_tr))
                X_va_s = np.nan_to_num(sc.transform(X_va))
                best_a, best_mae = 100.0, 1e18
                for alpha in (1.0, 10.0, 100.0, 1000.0, 5000.0):
                    rg = Ridge(alpha=alpha).fit(X_tr_s, y_hamd[m_tr])
                    mae_v = float(mean_absolute_error(y_hamd[m_va], rg.predict(X_va_s)))
                    if mae_v < best_mae:
                        best_mae, best_a = mae_v, alpha
                # Refit on train+val with val-selected alpha for test evaluation
                m_trva = m_tr | m_va
                ref_f = s14.riemannian_mean(feats[tr_arm]["spd_cov"][m_trva])
                X_tv = s49._spd_tangent_general(feats[tr_arm]["spd_cov"][m_trva], ref_f) if m == "riemannian_spd" else feats[tr_arm][m][m_trva]
                X_ev = s49._spd_tangent_general(feats[te_arm]["spd_cov"], ref_f) if m == "riemannian_spd" else feats[te_arm][m]
                sc_f = StandardScaler().fit(X_tv)
                rg_f = Ridge(alpha=best_a).fit(np.nan_to_num(sc_f.transform(X_tv)), y_hamd[m_trva])
                preds_all[m] = rg_f.predict(np.nan_to_num(sc_f.transform(X_ev))).astype(np.float64)
            return preds_all

        def _fit_and_eval_oof_grouped(tr_arm: str, te_arm: str) -> Dict[str, np.ndarray]:
            """Strictly out-of-fold patient-grouped 5-fold CV predictions (ZERO in-sample patients!) for repeat-visit analysis."""
            gkf = GroupKFold(n_splits=5)
            oof_p = {m: np.zeros(N, dtype=np.float64) for m in models}
            for itr, ite in gkf.split(np.arange(N), y_hamd, subjs):
                ref_k = s14.riemannian_mean(feats[tr_arm]["spd_cov"][itr])
                for m in models:
                    X_tr = s49._spd_tangent_general(feats[tr_arm]["spd_cov"][itr], ref_k) if m == "riemannian_spd" else feats[tr_arm][m][itr]
                    X_te = s49._spd_tangent_general(feats[te_arm]["spd_cov"][ite], ref_k) if m == "riemannian_spd" else feats[te_arm][m][ite]
                    sc_k = StandardScaler().fit(X_tr)
                    rg_k = Ridge(alpha=100.0).fit(np.nan_to_num(sc_k.transform(X_tr)), y_hamd[itr])
                    oof_p[m][ite] = rg_k.predict(np.nan_to_num(sc_k.transform(X_te))).astype(np.float64)
            return oof_p

        # Protocol A: Frozen Raw-trained models evaluated on every arm; Protocol B: Matched-arm retrained
        proto_res = {}
        const_mae_te = float(mean_absolute_error(y_hamd[m_te], np.full(int(m_te.sum()), np.mean(y_hamd[m_tr | m_va]))))
        for ptag, is_frozen in (("frozen_raw_trained", True), ("matched_arm_retrained", False)):
            arm_preds = {a: _fit_and_eval_split("Raw" if is_frozen else a, a) for a in arms}
            arm_oof_preds = {a: _fit_and_eval_oof_grouped("Raw" if is_frozen else a, a) for a in arms}
            arm_metrics = {}
            for a in arms:
                pm = arm_preds[a]
                pm_oof = arm_oof_preds[a]
                te_ens = np.mean([pm[m][m_te] for m in models], axis=0)
                te_si = pm["welch_si85d"][m_te]
                te_fm = np.mean([pm["eegpt"][m_te], pm["labram"][m_te]], axis=0)
                y_t = y_hamd[m_te]

                # Repeat-visit longitudinal analysis using STRICTLY OUT-OF-FOLD patient-grouped predictions!
                by_s: Dict[str, List[int]] = {}
                for idx_i, sid in enumerate(subjs):
                    by_s.setdefault(sid, []).append(idx_i)
                rep_pairs = []
                for sid, idxs in by_s.items():
                    if len(idxs) >= 2:
                        idxs_s = sorted(idxs, key=lambda k: dates[k])
                        rep_pairs.append((idxs_s[0], idxs_s[-1]))
                if len(rep_pairs) >= 5:
                    p1 = np.array([np.mean([pm_oof[m][i1] for m in models]) for i1, _ in rep_pairs])
                    p2 = np.array([np.mean([pm_oof[m][i2] for m in models]) for _, i2 in rep_pairs])
                    y1 = np.array([y_hamd[i1] for i1, _ in rep_pairs])
                    y2 = np.array([y_hamd[i2] for _, i2 in rep_pairs])
                    rep_r = float(np.corrcoef(p1, p2)[0, 1]) if np.std(p1) > 1e-8 and np.std(p2) > 1e-8 else 0.0
                    d_r = float(np.corrcoef(p2 - p1, y2 - y1)[0, 1]) if np.std(p2 - p1) > 1e-8 and np.std(y2 - y1) > 1e-8 else 0.0
                    rep_icc = float(s17.icc_a1(p1, p2))
                else:
                    rep_r, d_r, rep_icc = None, None, None

                arm_metrics[a] = {
                    "test_mean5_mae": round(float(np.mean([mean_absolute_error(y_t, pm[m][m_te]) for m in models])), 4),
                    "test_ens5_mae": round(float(mean_absolute_error(y_t, te_ens)), 4),
                    "test_ens5_pearson_r": round(float(np.corrcoef(y_t, te_ens)[0, 1]), 4) if np.std(te_ens) > 1e-8 else 0.0,
                    "test_ens5_spearman_rho": round(float(stats.spearmanr(y_t, te_ens).statistic), 4),
                    "test_si85_mae": round(float(mean_absolute_error(y_t, te_si)), 4),
                    "test_si85_r": round(float(np.corrcoef(y_t, te_si)[0, 1]), 4) if np.std(te_si) > 1e-8 else 0.0,
                    "test_2fm_mae": round(float(mean_absolute_error(y_t, te_fm)), 4),
                    "test_2fm_r": round(float(np.corrcoef(y_t, te_fm)[0, 1]), 4) if np.std(te_fm) > 1e-8 else 0.0,
                    "repeat_n_patients": int(len(rep_pairs)),
                    "repeat_pred_r": round(rep_r, 4) if rep_r is not None else None,
                    "repeat_pred_icc": round(rep_icc, 4) if rep_icc is not None else None,
                    "repeat_delta_hamd_r": round(d_r, 4) if d_r is not None else None,
                }
            # Paired bootstrap contrasts on test set (clustered by unique test patient!)
            te_idxs = np.flatnonzero(m_te)
            te_subjs = subjs[te_idxs]
            uniq_te_s = np.unique(te_subjs)
            contrasts = {}
            rng = np.random.default_rng(SEED + 1010)
            for sa, sb in (
                ("Despike_Only", "Raw"),
                ("Discard_EO_M4Orig", "Raw"),
                ("Despike_Then_M4Orig_SoftEdit", "Raw"),
                ("Despike_Then_M4Prot_SoftEdit", "Raw"),
                ("Despike_Then_M4Orig_SoftEdit", "Despike_Only"),
                ("Despike_Then_M4Prot_SoftEdit", "Despike_Only"),
            ):
                ea = np.mean([np.abs(arm_preds[sa][m][te_idxs] - y_hamd[te_idxs]) for m in models], axis=0)
                eb = np.mean([np.abs(arm_preds[sb][m][te_idxs] - y_hamd[te_idxs]) for m in models], axis=0)
                # Patient-level mean abs error
                pa_s = np.array([np.mean(ea[te_subjs == u]) for u in uniq_te_s])
                pb_s = np.array([np.mean(eb[te_subjs == u]) for u in uniq_te_s])
                contrasts[f"{sa}_minus_{sb}"] = s55._paired_boot_diff(pa_s, pb_s, n_boot, SEED + 1020)
            proto_res[ptag] = {"arms": arm_metrics, "test_contrasts_patient_level": contrasts}

        views_out[vtag] = {
            "n_records": N,
            "n_patients_total": int(len(np.unique(subjs))),
            "n_patients_split": {"train": len(s_tr), "validation": len(s_va), "test": len(s_te)},
            "n_records_split": {"train": int(m_tr.sum()), "validation": int(m_va.sum()), "test": int(m_te.sum())},
            "test_const_mean_mae": round(const_mae_te, 4),
            "router_stats": {
                "pm4_ge050": round(float(np.mean(np.concatenate(all_pm4) >= 0.50)), 4),
                "pprot_ge050": round(float(np.mean(np.concatenate(all_pprot) >= 0.50)), 4),
                "active_w_orig": round(float(np.mean(np.concatenate(all_worig) > 0)), 4),
                "active_w_prot": round(float(np.mean(np.concatenate(all_wprot) > 0)), 4),
            },
            "protocols": proto_res,
        }
        fr = proto_res["frozen_raw_trained"]["arms"]
        print(
            f"  [HAMD {vtag} n_test_pat={len(s_te)}, const={const_mae_te:.2f}] Frozen 5M MAE/r: "
            f"Raw={fr['Raw']['test_mean5_mae']:.3f}/{fr['Raw']['test_ens5_pearson_r']:.3f} | "
            f"Desp={fr['Despike_Only']['test_mean5_mae']:.3f}/{fr['Despike_Only']['test_ens5_pearson_r']:.3f} | "
            f"Disc={fr['Discard_EO_M4Orig']['test_mean5_mae']:.3f}/{fr['Discard_EO_M4Orig']['test_ens5_pearson_r']:.3f} | "
            f"Desp->Orig={fr['Despike_Then_M4Orig_SoftEdit']['test_mean5_mae']:.3f}/{fr['Despike_Then_M4Orig_SoftEdit']['test_ens5_pearson_r']:.3f} | "
            f"Desp->Prot={fr['Despike_Then_M4Prot_SoftEdit']['test_mean5_mae']:.3f}/{fr['Despike_Then_M4Prot_SoftEdit']['test_ens5_pearson_r']:.3f}",
            flush=True,
        )
    return views_out


# =============================================================================
# PART 2: FULL HANGZHOU 7TH 9,282 OUTPATIENTS (>50/>70 AGE + MULTI-DISORDER 5-FOLD CV)
# =============================================================================
def _norm_diag(raw_d: str) -> str:
    s = str(raw_d or "").strip()
    if "精分" in s and ";" not in s and "；" not in s:
        return "SCZ"
    if "焦虑" in s and ";" not in s and "；" not in s:
        return "Anxiety"
    if "抑郁" in s and ";" not in s and "；" not in s:
        return "Depression"
    if "双相" in s and ";" not in s and "；" not in s:
        return "Bipolar"
    if "强迫" in s and ";" not in s and "；" not in s:
        return "OCD"
    if s.upper() == "HC":
        return "HC"
    return "Other"


def run_psyeeg_9282_full_audit(
    d4: Any,
    ok_dev: np.ndarray,
    b_v4_dev4: Dict[str, Any],
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    device: torch.device,
    n_boot: int,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 58A | PART 2] Full Hangzhou 7th 9,282 Outpatients (>50/>70 Brain-Age + 5-Fold Multi-Disorder CV) ===", flush=True)
    with open(s17.PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if smoke:
        # Stratified smoke sample of 360 patients
        scz_r = [r for r in rows if _norm_diag(r.get("source_cohorts", "")) == "SCZ"][:120]
        anx_r = [r for r in rows if _norm_diag(r.get("source_cohorts", "")) == "Anxiety"][:120]
        dep_r = [r for r in rows if _norm_diag(r.get("source_cohorts", "")) == "Depression"][:120]
        rows = scz_r + anx_r + dep_r

    # Build first-visit EDF path list (exact same first-visit convention as step17, strictly unique patient_id!)
    meta_list = []
    seen_pids = set()
    for r in rows:
        pid = r["patient_id"].strip()
        if pid in seen_pids:
            continue
        pdir = s17.PSYEEG_COLLATE / pid
        if not pdir.is_dir():
            continue
        edfs = sorted(pdir.glob("*.edf"))
        if not edfs:
            continue
        seen_pids.add(pid)
        age_v = float("nan")
        bday_s = str(r.get("birthday", "")).strip()
        rec_s = str(r.get("first_recording", "")).strip()
        if bday_s and rec_s:
            try:
                dt_b = datetime.strptime(bday_s[:10], "%Y-%m-%d")
                dt_r = datetime.strptime(rec_s[:10], "%Y-%m-%d")
                age_v = float((dt_r - dt_b).days / 365.25)
            except Exception:
                age_v = float("nan")
        sex_s = str(r.get("sex", "")).strip().upper()
        male_v = 1 if sex_s in ("M", "MALE", "男", "1") else (0 if sex_s in ("F", "FEMALE", "女", "0") else -1)
        meta_list.append({
            "edf_path": str(edfs[0]),
            "age": age_v,
            "male": male_v,
            "diag": _norm_diag(r.get("source_cohorts", "")),
        })

    # Fit locked DEV4 EC Brain-Age decoders (Welch-165d + Welch-SI85d)
    idx_dev = np.flatnonzero(ok_dev & np.isfinite(d4["age"].astype(np.float64)))
    if smoke:
        idx_dev = idx_dev[:150]
    xec_tr = s24.apply_car(d4["X_ec_sub8"][idx_dev].astype(np.float32), d4["len_ec_sub8"][idx_dev].astype(int))
    lec_tr = d4["len_ec_sub8"][idx_dev].astype(int)
    age_tr = d4["age"][idx_dev].astype(np.float64)
    W_tr = s7.extract_welch_and_morphology(xec_tr, lec_tr)
    f165_tr = W_tr["feat_165"].astype(np.float64)
    fsi_tr = W_tr["feat_si85"].astype(np.float64)
    sc165 = StandardScaler().fit(f165_tr); rg165 = Ridge(alpha=100.0).fit(sc165.transform(f165_tr), age_tr)
    scsi = StandardScaler().fit(fsi_tr); rgsi = Ridge(alpha=100.0).fit(scsi.transform(fsi_tr), age_tr)

    # Stream in chunks of 512 records to keep RAM tiny (<2 GB) and GPU utilization high!
    arms = ("Raw", "Despike_Only", "Despike_Then_M4Orig_SoftEdit", "Despike_Then_M4Prot_SoftEdit")
    feats_165 = {a: [] for a in arms}
    feats_si85 = {a: [] for a in arms}
    valid_ages, valid_males, valid_diags = [], [], []
    valid_pm4_mean, valid_pprot_mean, valid_eo_frac_orig, valid_eo_frac_prot = [], [], [], []
    t_s = time.time()

    CHUNK = 512
    for ch_st in range(0, len(meta_list), CHUNK):
        ch_ed = min(len(meta_list), ch_st + CHUNK)
        tasks = [(k, meta_list[k]["edf_path"], 16) for k in range(ch_st, ch_ed)]
        with ProcessPoolExecutor(max_workers=12) as ex:
            loaded = list(ex.map(_worker_load_edf_wins, tasks, chunksize=8))
        for res in loaded:
            if not res["ok"]:
                continue
            k = res["idx"]
            w_raw = res["wins"]
            arm_wins, sc_d = _apply_4arms_to_wins(w_raw, b_v4_dev4, router_ckpt, gate_params, device, include_discard=False)
            valid_ages.append(meta_list[k]["age"])
            valid_males.append(meta_list[k]["male"])
            valid_diags.append(meta_list[k]["diag"])
            valid_pm4_mean.append(float(np.mean(sc_d["p_m4"])))
            valid_pprot_mean.append(float(np.mean(sc_d["p_prot_eff"])))
            valid_eo_frac_orig.append(float(np.mean(sc_d["p_m4"] >= 0.50)))
            valid_eo_frac_prot.append(float(np.mean(sc_d["p_prot_eff"] >= 0.50)))
            for a in arms:
                X1 = arm_wins[a][None, :, :, :].astype(np.float32)
                L1 = np.array([len(arm_wins[a])], dtype=int)
                W_a = s7.extract_welch_and_morphology(X1, L1)
                feats_165[a].append(W_a["feat_165"][0].astype(np.float32))
                feats_si85[a].append(W_a["feat_si85"][0].astype(np.float32))
        if (ch_ed % 2048 == 0) or ch_ed == len(meta_list):
            print(f"  Streamed {ch_ed}/{len(meta_list)} Hangzhou 7th first visits ({len(valid_ages)} valid, {time.time() - t_s:.1f}s)", flush=True)

    N = len(valid_ages)
    ages = np.asarray(valid_ages, dtype=np.float64)
    males = np.asarray(valid_males, dtype=int)
    diags = np.asarray(valid_diags)
    F165 = {a: np.vstack(feats_165[a]).astype(np.float64) for a in arms}
    FSI = {a: np.vstack(feats_si85[a]).astype(np.float64) for a in arms}

    # (2a) Age-stratified Brain-Age offset (<50, >50 [n~3,907], >70 [n~703], all)
    ba_strata = {}
    age_ok = np.isfinite(ages) & (ages >= 5.0) & (ages <= 105.0)
    preds_ba165 = {a: rg165.predict(np.nan_to_num(sc165.transform(F165[a]))) for a in arms}
    preds_basi = {a: rgsi.predict(np.nan_to_num(scsi.transform(FSI[a]))) for a in arms}
    for sname, smask in (
        ("all_valid_age", age_ok),
        ("age_le50", age_ok & (ages <= 50.0)),
        ("age_gt50", age_ok & (ages > 50.0)),
        ("age_gt70", age_ok & (ages > 70.0)),
    ):
        if int(smask.sum()) < 5:
            continue
        y_s = ages[smask]
        st_d = {"n": int(smask.sum()), "age_mean": round(float(np.mean(y_s)), 2), "arms": {}, "contrasts_w165": {}}
        for a in arms:
            p1 = preds_ba165[a][smask]
            p2 = preds_basi[a][smask]
            st_d["arms"][a] = {
                "w165_mae": round(float(mean_absolute_error(y_s, p1)), 3),
                "w165_signed": round(float(np.mean(p1 - y_s)), 3),
                "w165_r": round(float(np.corrcoef(y_s, p1)[0, 1]), 4) if np.std(p1) > 1e-8 else 0.0,
                "wsi85_mae": round(float(mean_absolute_error(y_s, p2)), 3),
                "wsi85_signed": round(float(np.mean(p2 - y_s)), 3),
                "wsi85_r": round(float(np.corrcoef(y_s, p2)[0, 1]), 4) if np.std(p2) > 1e-8 else 0.0,
            }
        for sa, sb in (
            ("Despike_Only", "Raw"),
            ("Despike_Then_M4Orig_SoftEdit", "Despike_Only"),
            ("Despike_Then_M4Prot_SoftEdit", "Despike_Only"),
            ("Despike_Then_M4Prot_SoftEdit", "Despike_Then_M4Orig_SoftEdit"),
        ):
            st_d["contrasts_w165"][f"{sa}_minus_{sb}"] = s55._paired_boot_diff(
                np.abs(preds_ba165[sa][smask] - y_s), np.abs(preds_ba165[sb][smask] - y_s), n_boot, SEED + 1100
            )
        ba_strata[sname] = st_d

    # (2b) Patient-grouped 5-fold CV for SCZ vs Anxiety, SCZ vs Depression, and Sex (Welch-165d + Welch-SI85d)
    clf_tasks = {}
    task_defs = [
        ("SCZ_vs_Anxiety", (diags == "SCZ") | (diags == "Anxiety"), lambda m: (diags[m] == "SCZ").astype(int)),
        ("SCZ_vs_Depression", (diags == "SCZ") | (diags == "Depression"), lambda m: (diags[m] == "SCZ").astype(int)),
        ("Sex_Male_vs_Female", (males == 0) | (males == 1), lambda m: males[m].astype(int)),
    ]
    for tname, tmask, yfn in task_defs:
        idx_t = np.flatnonzero(tmask)
        y_t = yfn(tmask)
        n_t = len(idx_t)
        if n_t < 20 or len(np.unique(y_t)) < 2:
            continue
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1200)
        splits = list(skf.split(np.arange(n_t), y_t))
        # Both Matched-Arm 5-fold CV AND Frozen-Raw-Trained 5-fold CV!
        oof_retrain = {a: {"w165": np.zeros(n_t), "wsi85": np.zeros(n_t)} for a in arms}
        oof_frozen = {a: {"w165": np.zeros(n_t), "wsi85": np.zeros(n_t)} for a in arms}
        for fi, (itr, ite) in enumerate(splits):
            g_tr, g_te = idx_t[itr], idx_t[ite]
            for ftag, fdict in (("w165", F165), ("wsi85", FSI)):
                # Frozen Raw model
                sc_r = StandardScaler().fit(fdict["Raw"][g_tr])
                clf_r = LogisticRegression(C=0.1, max_iter=500, random_state=SEED + fi).fit(np.nan_to_num(sc_r.transform(fdict["Raw"][g_tr])), y_t[itr])
                for a in arms:
                    oof_frozen[a][ftag][ite] = clf_r.predict_proba(np.nan_to_num(sc_r.transform(fdict[a][g_te])))[:, 1]
                    if a == "Raw":
                        oof_retrain[a][ftag][ite] = oof_frozen[a][ftag][ite]
                    else:
                        sc_a = StandardScaler().fit(fdict[a][g_tr])
                        clf_a = LogisticRegression(C=0.1, max_iter=500, random_state=SEED + fi).fit(np.nan_to_num(sc_a.transform(fdict[a][g_tr])), y_t[itr])
                        oof_retrain[a][ftag][ite] = clf_a.predict_proba(np.nan_to_num(sc_a.transform(fdict[a][g_te])))[:, 1]

        t_out = {"n": int(n_t), "n_pos": int(y_t.sum()), "protocols": {}}
        for ptag, odict in (("matched_arm_5fold_cv", oof_retrain), ("frozen_raw_deployed", oof_frozen)):
            arm_m = {}
            for a in arms:
                au1 = float(roc_auc_score(y_t, odict[a]["w165"]))
                au2 = float(roc_auc_score(y_t, odict[a]["wsi85"]))
                br1 = float(brier_score_loss(y_t, odict[a]["w165"]))
                br2 = float(brier_score_loss(y_t, odict[a]["wsi85"]))
                arm_m[a] = {
                    "mean2_auroc": round(0.5 * (au1 + au2), 4),
                    "mean2_brier": round(0.5 * (br1 + br2), 4),
                    "w165_auroc": round(au1, 4),
                    "w165_brier": round(br1, 4),
                    "wsi85_auroc": round(au2, 4),
                    "wsi85_brier": round(br2, 4),
                }
            cons = {}
            rng = np.random.default_rng(SEED + 1250)
            for sa, sb in (
                ("Despike_Only", "Raw"),
                ("Despike_Then_M4Orig_SoftEdit", "Despike_Only"),
                ("Despike_Then_M4Prot_SoftEdit", "Despike_Only"),
                ("Despike_Then_M4Prot_SoftEdit", "Despike_Then_M4Orig_SoftEdit"),
            ):
                da_l, db_l = [], []
                for _ in range(n_boot):
                    bi = rng.integers(0, n_t, size=n_t)
                    if len(np.unique(y_t[bi])) < 2:
                        continue
                    da = 0.5 * (
                        (roc_auc_score(y_t[bi], odict[sa]["w165"][bi]) - roc_auc_score(y_t[bi], odict[sb]["w165"][bi])) +
                        (roc_auc_score(y_t[bi], odict[sa]["wsi85"][bi]) - roc_auc_score(y_t[bi], odict[sb]["wsi85"][bi]))
                    )
                    db = 0.5 * (
                        (brier_score_loss(y_t[bi], odict[sa]["w165"][bi]) - brier_score_loss(y_t[bi], odict[sb]["w165"][bi])) +
                        (brier_score_loss(y_t[bi], odict[sa]["wsi85"][bi]) - brier_score_loss(y_t[bi], odict[sb]["wsi85"][bi]))
                    )
                    da_l.append(da); db_l.append(db)
                da_a, db_a = np.asarray(da_l), np.asarray(db_l)
                cons[f"{sa}_minus_{sb}"] = {
                    "delta_auroc": round(arm_m[sa]["mean2_auroc"] - arm_m[sb]["mean2_auroc"], 4),
                    "ci95_auroc": [round(float(np.percentile(da_a, 2.5)), 4), round(float(np.percentile(da_a, 97.5)), 4)],
                    "p_auroc": round(max(1.0 / (len(da_a) + 1), min(1.0, float(2.0 * min(np.mean(da_a <= 0), np.mean(da_a >= 0))))), 4),
                    "delta_brier": round(arm_m[sa]["mean2_brier"] - arm_m[sb]["mean2_brier"], 4),
                    "ci95_brier": [round(float(np.percentile(db_a, 2.5)), 4), round(float(np.percentile(db_a, 97.5)), 4)],
                    "p_brier": round(max(1.0 / (len(db_a) + 1), min(1.0, float(2.0 * min(np.mean(db_a <= 0), np.mean(db_a >= 0))))), 4),
                }
            t_out["protocols"][ptag] = {"arms": arm_m, "contrasts": cons}
        clf_tasks[tname] = t_out
        mr = t_out["protocols"]["matched_arm_5fold_cv"]["arms"]
        print(
            f"  [9282 {tname} n={n_t}] Retrain AUROC: Raw={mr['Raw']['mean2_auroc']:.4f} | Desp={mr['Despike_Only']['mean2_auroc']:.4f} | "
            f"Desp->Orig={mr['Despike_Then_M4Orig_SoftEdit']['mean2_auroc']:.4f} | Desp->Prot={mr['Despike_Then_M4Prot_SoftEdit']['mean2_auroc']:.4f}",
            flush=True,
        )

    if "age_gt50" in ba_strata:
        b50 = ba_strata["age_gt50"]["arms"]
        print(
            f"  [9282 >50yr n={ba_strata['age_gt50']['n']}] W165 MAE (signed): "
            f"Raw={b50['Raw']['w165_mae']:.2f} ({b50['Raw']['w165_signed']:+.2f}) | "
            f"Desp={b50['Despike_Only']['w165_mae']:.2f} ({b50['Despike_Only']['w165_signed']:+.2f}) | "
            f"Desp->Orig={b50['Despike_Then_M4Orig_SoftEdit']['w165_mae']:.2f} ({b50['Despike_Then_M4Orig_SoftEdit']['w165_signed']:+.2f}) | "
            f"Desp->Prot={b50['Despike_Then_M4Prot_SoftEdit']['w165_mae']:.2f} ({b50['Despike_Then_M4Prot_SoftEdit']['w165_signed']:+.2f})",
            flush=True,
        )
    return {"n_first_visits_valid": N, "brain_age_by_age_stratum": ba_strata, "clinical_5fold_cv": clf_tasks}


# =============================================================================
# PART 3: PSYCHIATRIC MEDICATION CONFOUNDING AUDIT ON EHR COHORT (ZERO PII SAVED!)
# =============================================================================
def _ols_adjusted_effect(y: np.ndarray, x_drug: np.ndarray, Z_cov: np.ndarray) -> Dict[str, Any]:
    """OLS regression of y on [1, x_drug, Z_cov] returning beta, SE, 95% CI, and two-sided P-value for x_drug."""
    X = np.column_stack([np.ones(len(y)), x_drug, Z_cov])
    n, p = X.shape
    if n <= p + 2 or np.std(x_drug) < 1e-8:
        return {"beta": 0.0, "se": None, "ci95": [None, None], "p_two_sided": None}
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    # HC1 heteroskedasticity-robust SE
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = (X * (resid[:, None] ** 2)).T @ X
    cov = (n / max(1, n - p)) * (XtX_inv @ meat @ XtX_inv)
    se = float(np.sqrt(max(1e-18, cov[1, 1])))
    b1 = float(beta[1])
    t_stat = b1 / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(1, n - p)))
    return {
        "beta": round(b1, 5),
        "se": round(se, 5),
        "ci95": [round(b1 - 1.96 * se, 5), round(b1 + 1.96 * se, 5)],
        "p_two_sided": round(p_val, 4),
    }


def run_ehr_medication_confounding_audit(
    router_ckpt: Dict[str, Any],
    gate_params: Dict[str, Any],
    smoke: bool,
) -> Dict[str, Any]:
    print("\n=== [STEP 58A | PART 3] Hangzhou 7th EHR Medication Confounding Audit (Zero PII Saved) ===", flush=True)
    clin = json.loads((EHR_DIR / "deidentified_clinical_tables.json").read_text(encoding="utf-8"))
    # Map opaque rec_slot -> edf_path + age/male strictly in-memory (NEVER serialized to output!)
    slot_to_job: Dict[int, Dict[str, Any]] = {}
    with (EHR_DIR / "_private_jobs" / "edf_jobs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                j = json.loads(line)
                slot_to_job[int(j["rec_slot"])] = j

    # Build two strictly patient-unique cohorts:
    #   (A) Returning longitudinal EHR patients (1st baseline slot per unique hosp_person_id in longitudinal_pairs;
    #       plus exact 3-180d returning subset matching deconfounded audit!)
    #   (B) Full EHR prognosis cohort (2,291 unique hospitalized/outpatient EHR patients with drug_flags)
    long_by_pid: Dict[int, Dict[str, Any]] = {}
    for lp in clin["longitudinal_pairs"]:
        pid = int(lp["hosp_person_id"])
        if pid not in long_by_pid or int(lp["pair_index"]) < int(long_by_pid[pid]["pair_index"]):
            long_by_pid[pid] = lp

    prog_by_pid: Dict[int, Dict[str, Any]] = {}
    for pr in clin["prognosis_subjects"]:
        pid = int(pr["hosp_person_id"])
        if pid not in prog_by_pid:
            prog_by_pid[pid] = pr

    cohorts_spec = {
        "returning_longitudinal_ehr": [
            {"slot": int(lp["slot_pre"]), "diag": str(lp["primary_diag"]), "drug_flags": lp["drug_flags"], "gap_days": int(lp["gap_days"])}
            for lp in long_by_pid.values()
        ],
        "returning_3_180d_ehr": [
            {"slot": int(lp["slot_pre"]), "diag": str(lp["primary_diag"]), "drug_flags": lp["drug_flags"], "gap_days": int(lp["gap_days"])}
            for lp in long_by_pid.values()
            if 3 <= int(lp["gap_days"]) <= 180
        ],
        "full_prognosis_ehr": [
            {"slot": int(pr["slot_base"]), "diag": str(pr["primary_diag"]), "drug_flags": pr["drug_flags"], "gap_days": 0}
            for pr in prog_by_pid.values()
        ],
    }

    # Collect unique EDF slots to scan ONCE
    all_slots = sorted(set(rec["slot"] for clist in cohorts_spec.values() for rec in clist if rec["slot"] in slot_to_job))
    if smoke:
        all_slots = all_slots[:120]
    tasks = [(sl, slot_to_job[sl]["edf_path"], 24) for sl in all_slots]
    with ProcessPoolExecutor(max_workers=12) as ex:
        loaded = list(ex.map(_worker_load_edf_wins, tasks, chunksize=8))

    slot_scores: Dict[int, Dict[str, float]] = {}
    for res in loaded:
        if not res["ok"]:
            continue
        sl = res["idx"]
        sc = s57.score_router_variants_windows(res["wins"], router_ckpt, gate_params)
        slot_scores[sl] = {
            "p_spec_mean": float(np.mean(sc["p_spec"])),
            "p_ocular_mean": float(np.mean(sc["p_ocular"])),
            "p_m4_mean": float(np.mean(sc["p_m4"])),
            "p_prot_mean": float(np.mean(sc["p_prot_eff"])),
            "eo_frac_m4": float(np.mean(sc["p_m4"] >= 0.50)),
            "eo_frac_prot": float(np.mean(sc["p_prot_eff"] >= 0.50)),
            "active_orig": float(np.mean(sc["w_m4_orig"] > 0.0)),
            "active_prot": float(np.mean(sc["w_prot"] > 0.0)),
            "severe_eo_ge30": float(np.mean(sc["p_m4"] >= 0.50) >= 0.30),
        }

    drug_cols = ("antipsychotic", "bzd", "mood_stabilizer", "ssri", "snri", "other_ad", "polypharmacy_ge2")
    med_audit_out = {}
    for cname, clist in cohorts_spec.items():
        valid_recs = [r for r in clist if r["slot"] in slot_scores]
        n_c = len(valid_recs)
        if n_c < 20:
            continue
        ages = np.array([float(slot_to_job[r["slot"]].get("age", np.nan)) for r in valid_recs], dtype=np.float64)
        age_med = float(np.nanmedian(ages)) if np.any(np.isfinite(ages)) else 40.0
        ages = np.where(np.isfinite(ages), ages, age_med)
        males = np.array([int(slot_to_job[r["slot"]].get("male", 0)) for r in valid_recs], dtype=np.float64)
        diags = [r["diag"] for r in valid_recs]
        uniq_d = sorted(set(diags))
        # Covariates: standardized age, male, diagnosis one-hot (drop first)
        cov_cols = [(ages - np.mean(ages)) / (np.std(ages) + 1e-8), males]
        for ud in uniq_d[1:]:
            cov_cols.append(np.array([1.0 if d == ud else 0.0 for d in diags], dtype=np.float64))
        Z_cov = np.column_stack(cov_cols)

        # Build drug binary matrix
        d_mat = {}
        active6 = ("antipsychotic", "bzd", "mood_stabilizer", "ssri", "snri", "other_ad")
        for dc in active6:
            d_mat[dc] = np.array([1.0 if r["drug_flags"].get(dc, False) else 0.0 for r in valid_recs], dtype=np.float64)
        d_mat["polypharmacy_ge2"] = (sum(d_mat[dc] for dc in active6) >= 2.0).astype(np.float64)

        outcomes = {
            "p_m4_mean": np.array([slot_scores[r["slot"]]["p_m4_mean"] for r in valid_recs]),
            "p_ocular_mean": np.array([slot_scores[r["slot"]]["p_ocular_mean"] for r in valid_recs]),
            "p_spec_mean": np.array([slot_scores[r["slot"]]["p_spec_mean"] for r in valid_recs]),
            "eo_frac_m4": np.array([slot_scores[r["slot"]]["eo_frac_m4"] for r in valid_recs]),
            "eo_frac_prot": np.array([slot_scores[r["slot"]]["eo_frac_prot"] for r in valid_recs]),
            "severe_eo_ge30": np.array([slot_scores[r["slot"]]["severe_eo_ge30"] for r in valid_recs]),
        }

        drug_res = {}
        for dc in drug_cols:
            xd = d_mat[dc]
            m1 = xd == 1.0
            m0 = xd == 0.0
            entry = {
                "n_exposed": int(m1.sum()),
                "pct_exposed": round(100.0 * float(np.mean(xd)), 1),
                "unadjusted_diff_eo_frac_pp": round(100.0 * float(np.mean(outcomes["eo_frac_m4"][m1]) - np.mean(outcomes["eo_frac_m4"][m0])), 2) if m1.sum() > 2 and m0.sum() > 2 else None,
                "unadjusted_eo_frac_exposed_vs_unexposed": [
                    round(float(np.mean(outcomes["eo_frac_m4"][m1])), 4) if m1.sum() else None,
                    round(float(np.mean(outcomes["eo_frac_m4"][m0])), 4) if m0.sum() else None,
                ],
                "adjusted_effects": {
                    ok: _ols_adjusted_effect(ov, xd, Z_cov) for ok, ov in outcomes.items()
                },
            }
            drug_res[dc] = entry

        # Also fit joint multivariable model with ALL 6 drug classes simultaneously + age/sex/diag!
        X_all6 = np.column_stack([d_mat[dc] for dc in active6])
        joint_eo = {}
        for j_idx, dc in enumerate(active6):
            Z_other = np.column_stack([Z_cov] + [d_mat[c2] for c2 in active6 if c2 != dc])
            joint_eo[dc] = _ols_adjusted_effect(outcomes["eo_frac_m4"], d_mat[dc], Z_other)

        med_audit_out[cname] = {
            "n_patients": n_c,
            "diag_counts": {ud: int(sum(1 for d in diags if d == ud)) for ud in uniq_d},
            "mean_eo_frac_m4": round(float(np.mean(outcomes["eo_frac_m4"])), 4),
            "mean_eo_frac_prot": round(float(np.mean(outcomes["eo_frac_prot"])), 4),
            "by_drug_class": drug_res,
            "joint_all6_drugs_on_eo_frac_m4": joint_eo,
        }
        print(
            f"  [EHR MEDS {cname} n={n_c}] AP({drug_res['antipsychotic']['pct_exposed']}%) adj_dEO={drug_res['antipsychotic']['adjusted_effects']['eo_frac_m4']['beta']*100:+.2f}pp (P={drug_res['antipsychotic']['adjusted_effects']['eo_frac_m4']['p_two_sided']}) | "
            f"BZD({drug_res['bzd']['pct_exposed']}%) adj_dEO={drug_res['bzd']['adjusted_effects']['eo_frac_m4']['beta']*100:+.2f}pp (P={drug_res['bzd']['adjusted_effects']['eo_frac_m4']['p_two_sided']}) | "
            f"Poly({drug_res['polypharmacy_ge2']['pct_exposed']}%) adj_dEO={drug_res['polypharmacy_ge2']['adjusted_effects']['eo_frac_m4']['beta']*100:+.2f}pp (P={drug_res['polypharmacy_ge2']['adjusted_effects']['eo_frac_m4']['p_two_sided']})",
            flush=True,
        )
    return med_audit_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_dev4 = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"
    p_router = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    sha_before = {"v4_dev4": _sha256_file(p_dev4), "router_dev4": _sha256_file(p_router)}
    for k, v in EXPECTED_LOCKED_SHA256.items():
        assert sha_before[k] == v, f"Lock mismatch {k}"

    assert GATE_JSON.exists(), f"Missing DEV4 protection gate params: {GATE_JSON} (run step57 first!)"
    gate_params = json.loads(GATE_JSON.read_text(encoding="utf-8"))

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_dev4, device)
    router_ckpt = torch.load(p_router, map_location="cpu", weights_only=False)
    ok_dev = np.asarray(b_v4_dev4["ok_mask"], dtype=bool)
    lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
    ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
    lb_m.eval(); ep_m.eval()

    n_boot = 200 if args.smoke else 2000

    hamd_res = run_hamd24_audit(b_v4_dev4, router_ckpt, gate_params, lb_m, lb_ch, ep_m, ep_cids, m200_256, device, n_boot, args.smoke)
    meds_res = run_ehr_medication_confounding_audit(router_ckpt, gate_params, args.smoke)
    full9282_res = run_psyeeg_9282_full_audit(d4, ok_dev, b_v4_dev4, router_ckpt, gate_params, device, n_boot, args.smoke)

    sha_after = {"v4_dev4": _sha256_file(p_dev4), "router_dev4": _sha256_file(p_router)}
    assert sha_before == sha_after

    out = {
        "meta": {
            "step": "step58a_hangzhou7_clinical_hamd_and_meds",
            "smoke": bool(args.smoke),
            "seed": SEED,
            "device": str(device),
            "locked_sha256_before": sha_before,
            "locked_sha256_after": sha_after,
            "elapsed_sec": round(time.time() - t0, 2),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "hamd24_clinical_severity": hamd_res,
        "ehr_medication_confounding": meds_res,
        "psyeeg_9282_full_audit": full9282_res,
    }
    target = RES_DIR / ("step58a_hangzhou7_smoke.json" if args.smoke else OUT_JSON.name)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[STEP 58A COMPLETE] Saved {target} in {out['meta']['elapsed_sec']} s", flush=True)


if __name__ == "__main__":
    main()
