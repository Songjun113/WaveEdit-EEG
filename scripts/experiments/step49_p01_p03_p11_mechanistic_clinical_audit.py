#!/usr/bin/env python3
"""
Step 49: Clinical Safety Decoupling (P0-1), Linear-Physics ISTFT Waveform Baselines &
Overdamped Confidence Triage (P0-3 Part A), and Healthy-Normative State-Transition Deviation Probe (P1-1).

Contract: spec/plans/eeg_waveform_editing/clinical_state_standardization_contract_20261213.md

Blocks:
  1. [P0-1] Non-alpha frontal ocular/EMG (M4) vs pure spectral (v3) decoupling of true behavioral
     non-compliance vs pathological/medication alpha attenuation across:
       (1A) PsyEEG 999 diagnosis-stratified hospital outpatient records (16s / 32s / 48s / full 5-min EDF,
            with age-adjusted regression & diagnostic-selective exclusion odds ratios),
       (1B) ds004504 verified closed-eyes dementia cohort (n=88: 36 AD, 23 FTD, 29 CN; 16s & 32s
            Despike + Discard_EO exclusion rates under p_spec vs M4),
       (1C) ASEEG zero-exposure schizophrenia cohort (n=97: 47 SCZ vs 50 HC; 100% EO & 0% EC).
  2. [P0-3 Part A] Zero-shot DEV4-fitted linear-physics ISTFT waveform baselines
     (`M4b_Biophys14D_ZeroFIR`, `M5_LinearSpec_RawFIR`, `M5_Desp_LinearSpec_ZeroFIR`) compared against
     `Base_A_Stationary`, `WaveEdit_v3_ZS`, `WaveEdit_v4_ZS` on EXT5 (n=260) physical/manifold metrics
     (saved to `step49_50_linphys_ext5_waves.npz` for Step 50 10-model/5-FM Brain-Age scoring) PLUS
     single-state Overdamped floor-censoring clinical confidence triage on saved Step 30a 10-model Brain-Age.
  3. [P1-1] Exploratory Healthy-Only External Normative State-Transition Deviation Probe:
     fits healthy-only transition expectations strictly on `3SRC_HC` (dortmund 608 + ds007987 43 +
     lemon 210 = 861 strictly healthy controls, ZERO TDBRAIN/PD/SCZ overlap) and evaluates standalone
     and incremental AUROC above Single-State EEG + Age across PD (49), SCZ (97), 1:1 age-matched MDD (314),
     and 1:1 adult age-matched ADHD (218).

Zero writes to /data0, spec/decisions.md, or locked checkpoints. Zero PII exported.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np
from scipy import linalg, signal, stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
EXT_CACHE = RES_DIR / "ext_clinical_cache"
CKPT_V3_DIR = RES_DIR / "waveedit_v3_locked_checkpoints"
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
OUT_JSON = RES_DIR / "step49_p01_p03_p11_audit.json"
OUT_SMOKE_JSON = RES_DIR / "step49_p01_p03_p11_audit_smoke.json"
OUT_EXT5_WAVES_NPZ = RES_DIR / "step49_50_linphys_ext5_waves.npz"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step14_literature_baselines_and_authenticity as s14
import step16_info_increment_and_detect_then_edit as s16
import step17_psyeeg_9284_hospital_deployment as s17
import step24_xyz_stage1_sota_audit as s24
import step24e_xyz_stage1_waveedit_v3_locked as s24e
import step25b_xyz_stage2_psyeeg_and_scaling_curve as s25b
import step27_astra_audit_remediation_plan_b as s27
import step32_cross_disease_eo_ec_reactivity_atlas as s32
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step44_pathology_safe_router_and_v4_crosscenter as s44
import step48_mechanistic_predictability_audit as s48

SEED = 20261213
SEED_HOSP = 20261204
FS = 200.0
CODE_TO_DIAG_EN = {
    0: "Anxiety",
    1: "Schizophrenia",
    2: "Depression",
    3: "Bipolar",
    4: "OCD",
    5: "HC",
    6: "Comorbid_Other",
    7: "Unlabeled",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_pearsonr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    r = float(stats.pearsonr(a, b)[0])
    return 0.0 if (not np.isfinite(r)) else r


def _greedy_age_match_1to1_pairs(
    y: np.ndarray, age: np.ndarray, caliper_yr: float = 2.5, min_age: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic greedy 1:1 nearest-neighbor age matching returning:
      - keep_idx: integer indices into original arrays (ordered by pair: [p0_case, p0_ctrl, p1_case, p1_ctrl, ...])
      - pair_ids: integer pair ID per entry in keep_idx (so matched pairs stay together in CV folds & bootstrap).
    """
    valid = np.isfinite(age) & (age > 0)
    if min_age is not None:
        valid = valid & (age >= float(min_age))
    pos = np.flatnonzero(valid & (y == 1))
    neg = np.flatnonzero(valid & (y == 0))
    cand = []
    for ip in pos:
        for jn in neg:
            da = abs(float(age[ip] - age[jn]))
            if da <= caliper_yr:
                cand.append((da, int(ip), int(jn)))
    cand.sort(key=lambda t: (t[0], t[1], t[2]))
    used_pos, used_neg = set(), set()
    keep_idx, pair_ids = [], []
    pid_cur = 0
    for _, ip, jn in cand:
        if ip not in used_pos and jn not in used_neg:
            used_pos.add(ip)
            used_neg.add(jn)
            keep_idx.extend([ip, jn])
            pair_ids.extend([pid_cur, pid_cur])
            pid_cur += 1
    return np.asarray(keep_idx, dtype=int), np.asarray(pair_ids, dtype=int)


def _pair_grouped_5folds(y: np.ndarray, pair_ids: Optional[np.ndarray], seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """5-fold splits preserving 1:1 matched case-control pairs when pair_ids is provided, else StratifiedKFold."""
    if pair_ids is None:
        return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    uniq_p = np.unique(pair_ids)
    rng = np.random.default_rng(seed)
    perm_p = rng.permutation(uniq_p)
    chunks = np.array_split(perm_p, 5)
    folds = []
    for fi in range(5):
        va_p = set(chunks[fi].tolist())
        va = np.flatnonzero(np.isin(pair_ids, list(va_p)))
        tr = np.flatnonzero(~np.isin(pair_ids, list(va_p)))
        folds.append((tr, va))
    return folds


def _bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.ones(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = int(order[rank])
        val = min(prev, float(pvals[idx]) * m / float(rank + 1))
        q[idx] = val
        prev = val
    return [round(float(v), 6) for v in q]


def _score_windows_m4(
    wins_car: np.ndarray,
    det_bundle: Tuple[np.ndarray, np.ndarray, LogisticRegression],
    oc_bundle: Tuple[np.ndarray, np.ndarray, LogisticRegression],
    gate_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (p_spec, p_ocular, p_eff) per 4-s CAR window."""
    mu_s, sd_s, clf_s = det_bundle
    mu_o, sd_o, clf_o = oc_bundle
    f_spec = s16.extract_window_detector_features(wins_car)
    p_spec = clf_s.predict_proba(np.nan_to_num((f_spec - mu_s) / sd_s))[:, 1].astype(np.float64)
    f_oc = s44.extract_ocular_kinematic_features(wins_car)
    p_oc = clf_o.predict_proba(np.nan_to_num((f_oc - mu_o[None, :]) / sd_o[None, :]))[:, 1].astype(np.float64)
    p_eff = s44.combine_conjoint_prob(p_spec, p_oc, gate_mode).astype(np.float64)
    return p_spec, p_oc, p_eff


def _fisher_rr_or(k_case: int, n_case: int, k_ref: int, n_ref: int) -> Dict[str, Any]:
    """Two-sided Fisher exact test + risk ratio & odds ratio with Haldane-Anscombe 0.5 continuity when needed."""
    table = [[int(k_case), int(n_case - k_case)], [int(k_ref), int(n_ref - k_ref)]]
    odds_r, p_val = stats.fisher_exact(table, alternative="two-sided")
    r_case = k_case / max(1, n_case)
    r_ref = k_ref / max(1, n_ref)
    if k_case == 0 or k_ref == 0 or k_case == n_case or k_ref == n_ref:
        a, b = k_case + 0.5, (n_case - k_case) + 0.5
        c, d = k_ref + 0.5, (n_ref - k_ref) + 0.5
        rr = (a / (a + b)) / (c / (c + d))
        se_log_rr = math.sqrt(max(0.0, (1.0 / a) - (1.0 / (a + b)) + (1.0 / c) - (1.0 / (c + d))))
    else:
        rr = r_case / r_ref
        se_log_rr = math.sqrt(
            max(0.0, (1.0 / k_case) - (1.0 / n_case) + (1.0 / k_ref) - (1.0 / n_ref))
        )
    ci_lo = math.exp(math.log(max(rr, 1e-12)) - 1.96 * se_log_rr)
    ci_hi = math.exp(math.log(max(rr, 1e-12)) + 1.96 * se_log_rr)
    return {
        "case_rate": round(float(r_case), 4),
        "ref_rate": round(float(r_ref), 4),
        "case_k_n": f"{k_case}/{n_case}",
        "ref_k_n": f"{k_ref}/{n_ref}",
        "risk_ratio": round(float(rr), 3),
        "rr_ci95": [round(float(ci_lo), 3), round(float(ci_hi), 3)],
        "odds_ratio": round(float(odds_r), 3) if np.isfinite(odds_r) else None,
        "fisher_p": float(f"{p_val:.4e}"),
    }


def _select_uniform_windows(arr: np.ndarray, max_k: int) -> np.ndarray:
    W = len(arr)
    if W <= max_k:
        return arr
    sel = np.linspace(0, W - 1, max_k, dtype=int)
    return arr[sel]


def _temporal_nonstationarity_stats(X: np.ndarray, lengths: np.ndarray) -> Tuple[float, float]:
    """Return median excess kurtosis and mean patch-64 RMS coefficient of variation (exact Step 5/6 metrics)."""
    kurts, cvs = [], []
    for i in range(len(X)):
        L = int(lengths[i])
        if L <= 0:
            continue
        ep = X[i, :L].astype(np.float64)
        kurts.append(float(np.median(stats.kurtosis(ep, axis=-1, fisher=True))))
        # 12 patches of 64 samples (768 samples per 800-sample epoch)
        p64 = ep[:, :, :768].reshape(L, 16, 12, 64)
        rms = np.sqrt(np.mean(p64 ** 2, axis=-1) + 1e-12)
        cv = np.std(rms, axis=-1) / np.maximum(np.mean(rms, axis=-1), 1e-12)
        cvs.append(float(np.mean(cv)))
    return float(np.median(kurts)), float(np.mean(cvs))


def _log_euclidean_dist(A: np.ndarray, B: np.ndarray) -> float:
    ea, va = linalg.eigh(0.5 * (A + A.T))
    eb, vb = linalg.eigh(0.5 * (B + B.T))
    la = va @ np.diag(np.log(np.maximum(ea, 1e-8))) @ va.T
    lb = vb @ np.diag(np.log(np.maximum(eb, 1e-8))) @ vb.T
    return float(np.linalg.norm(la - lb, ord="fro"))


def _airm_dist(A: np.ndarray, B: np.ndarray) -> float:
    ea, va = linalg.eigh(0.5 * (A + A.T))
    inv_sqrt = va @ np.diag(1.0 / np.sqrt(np.maximum(ea, 1e-8))) @ va.T
    M = inv_sqrt @ (0.5 * (B + B.T)) @ inv_sqrt
    em = linalg.eigvalsh(0.5 * (M + M.T))
    return float(np.sqrt(np.sum(np.log(np.maximum(em, 1e-8)) ** 2)))


def _spd_tangent_general(covs: np.ndarray, ref_cov: np.ndarray) -> np.ndarray:
    """Log-Euclidean / AIRM tangent space projection around ref_cov for general (N, C, C) SPD matrices."""
    C = ref_cov.shape[0]
    w, v = linalg.eigh(ref_cov)
    w = np.maximum(w, 1e-8)
    inv_sqrt = v @ np.diag(1.0 / np.sqrt(w)) @ v.T
    tri = np.triu_indices(C)
    off = tri[0] != tri[1]
    out = np.zeros((len(covs), len(tri[0])), dtype=np.float64)
    for i in range(len(covs)):
        M = inv_sqrt @ covs[i] @ inv_sqrt
        M = 0.5 * (M + M.T)
        ev, evec = linalg.eigh(M)
        ev = np.maximum(ev, 1e-8)
        L = evec @ np.diag(np.log(ev)) @ evec.T
        vec = L[tri].copy()
        vec[off] *= math.sqrt(2.0)
        out[i] = vec
    return out


# =============================================================================
# BLOCK 1 (P0-1): Non-Alpha M4 vs Pure Spectral v3 Decoupling & Dementia Dropout
# =============================================================================

def _worker_load_and_score_hosp_edf(task: Tuple[int, str]) -> Dict[str, Any]:
    """Load one PsyEEG EDF using exact Step 17 worker and extract both 98D spectral & 12D non-alpha ocular features."""
    rec_idx, edf_path = task
    res = s17._worker_load_psyeeg_edf((rec_idx, edf_path))
    if not res["ok"]:
        return {"rec_idx": rec_idx, "ok": False}
    wins = res["wins"].astype(np.float32)
    wins = wins - wins.mean(axis=1, keepdims=True)
    f_oc = s44.extract_ocular_kinematic_features(wins).astype(np.float32)
    return {
        "rec_idx": rec_idx,
        "ok": True,
        "n_wins": int(len(wins)),
        "det_feats": res["det_feats"].astype(np.float32),
        "oc_feats": f_oc,
    }


def run_p01_m4_decoupling_and_dropout(
    router_ckpt: Dict[str, Any],
    smoke: bool = False,
    workers: int = 12,
) -> Dict[str, Any]:
    print("\n=== [BLOCK 1 / P0-1] Non-Alpha Ocular/EMG (M4) vs Pure Spectral (v3) Decoupling & Dementia Dropout ===", flush=True)
    det_b = router_ckpt["det_bundle"]
    oc_b = (router_ckpt["mu_ocular"], router_ckpt["sd_ocular"], router_ckpt["clf_ocular"])
    gate_mode = str(router_ckpt["selected_gate_mode"])
    mu_s, sd_s, clf_s = det_b
    mu_o, sd_o, clf_o = oc_b

    # -------------------------------------------------------------------------
    # 1A. PsyEEG 999 Stratified Hospital Outpatient Archive
    # -------------------------------------------------------------------------
    n_target = 80 if smoke else 1000
    with open(s25b.PSYEEG_INDEX, "r", encoding="utf-8-sig") as f:
        all_hosp_rows = list(csv.DictReader(f))
    sel_hosp_rows, pop_strata, samp_strata = s27.sample_psyeeg_exact_strata(
        all_hosp_rows, n_target=n_target, seed=SEED_HOSP
    )

    def _norm_diag(s: str) -> int:
        s = s.strip()
        return s17.DIAG_TO_CODE["UNLABELED"] if not s else s17.DIAG_TO_CODE.get(s, s17.DIAG_TO_CODE["COMORBID_OR_OTHER"])

    def _edf_dt_key(p: Path) -> str:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", p.stem)
        return m.group(1) if m else p.name

    def _parse_age(bday_s: str, ep_path: Path) -> float:
        if not bday_s:
            return -1.0
        m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ep_path.stem)
        if not m_dt:
            return -1.0
        try:
            av = (datetime.strptime(m_dt.group(1), "%Y-%m-%d") - datetime.strptime(bday_s[:10], "%Y-%m-%d")).days / 365.25
            return float(av) if (3.0 <= av <= 105.0) else -1.0
        except Exception:
            return -1.0

    v1_meta: List[Dict[str, Any]] = []
    for r in sel_hosp_rows:
        pid_str = r["patient_id"].strip()
        pdir = s25b.PSYEEG_COLLATE / pid_str
        edfs = sorted(pdir.glob("*.edf"), key=_edf_dt_key) if pdir.is_dir() else []
        if not edfs:
            continue
        v1_meta.append({
            "rec_idx": len(v1_meta),
            "age": _parse_age(r.get("birthday", "").strip(), edfs[0]),
            "diag": _norm_diag(r.get("source_cohorts", "")),
            "edf_path": str(edfs[0]),
        })

    print(f"  [P0-1A] Loading & scoring {len(v1_meta)} PsyEEG stratified outpatient EDFs with {workers} workers...", flush=True)
    hosp_recs: List[Dict[str, Any]] = []
    n_failed = 0
    tasks = [(m["rec_idx"], m["edf_path"]) for m in v1_meta]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_load_and_score_hosp_edf, tasks, chunksize=4):
            if not res["ok"]:
                n_failed += 1
                continue
            ri = res["rec_idx"]
            ps = clf_s.predict_proba(np.nan_to_num((res["det_feats"] - mu_s) / sd_s))[:, 1].astype(np.float64)
            po = clf_o.predict_proba(np.nan_to_num((res["oc_feats"] - mu_o[None, :]) / sd_o[None, :]))[:, 1].astype(np.float64)
            pe = s44.combine_conjoint_prob(ps, po, gate_mode).astype(np.float64)
            hosp_recs.append({
                "diag": v1_meta[ri]["diag"],
                "diag_en": CODE_TO_DIAG_EN[v1_meta[ri]["diag"]],
                "age": v1_meta[ri]["age"],
                "n_wins": res["n_wins"],
                "p_spec": ps,
                "p_ocular": po,
                "p_eff": pe,
            })

    # Analyze across duration horizons: 16s (first 4 wins), 32s (first 8 wins), 48s (12 uniform wins, Step 27/38), Full EDF
    horizons = [
        ("16s_first4", "first", 4),
        ("32s_first8", "first", 8),
        ("48s_uniform12", "uniform", 12),
        ("full_edf", "all", 9999),
    ]
    hosp_by_horizon: Dict[str, Any] = {}
    for hname, hmode, hmax in horizons:
        diag_groups: Dict[str, List[Dict[str, Any]]] = {}
        all_rows = []
        for rec in hosp_recs:
            ps, po, pe = rec["p_spec"], rec["p_ocular"], rec["p_eff"]
            if hmode == "first":
                k = min(len(ps), hmax)
                ps_h, po_h, pe_h = ps[:k], po[:k], pe[:k]
            elif hmode == "uniform":
                if len(ps) > hmax:
                    sel = np.linspace(0, len(ps) - 1, hmax, dtype=int)
                    ps_h, po_h, pe_h = ps[sel], po[sel], pe[sel]
                else:
                    ps_h, po_h, pe_h = ps, po, pe
            else:
                ps_h, po_h, pe_h = ps, po, pe

            f_spec = ps_h >= 0.50
            f_oc = po_h >= 0.50
            f_eff = pe_h >= 0.50
            n_spec_pos = int(np.sum(f_spec))
            n_both_pos = int(np.sum(f_spec & f_oc))
            n_spec_only = int(np.sum(f_spec & (~f_oc)))
            row = {
                "diag_en": rec["diag_en"],
                "age": rec["age"],
                "k_wins": int(len(ps_h)),
                "spec_eo_frac": float(np.mean(f_spec)),
                "oc_eo_frac": float(np.mean(f_oc)),
                "m4_eo_frac": float(np.mean(f_eff)),
                "n_spec_pos": n_spec_pos,
                "n_both_pos": n_both_pos,
                "n_spec_only": n_spec_only,
                "drop0_spec": bool(np.all(f_spec)),
                "drop0_m4": bool(np.all(f_eff)),
                "drop_lt2_spec": bool(int(np.sum(~f_spec)) < 2),
                "drop_lt2_m4": bool(int(np.sum(~f_eff)) < 2),
                "ge30_spec": bool(np.mean(f_spec) >= 0.30),
                "ge30_oc": bool(np.mean(f_oc) >= 0.30),
                "ge30_m4": bool(np.mean(f_eff) >= 0.30),
            }
            all_rows.append(row)
            diag_groups.setdefault(rec["diag_en"], []).append(row)

        def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(rows)
            if n == 0:
                return {"n": 0}
            tot_spec_pos = sum(r["n_spec_pos"] for r in rows)
            tot_both_pos = sum(r["n_both_pos"] for r in rows)
            tot_spec_only = sum(r["n_spec_only"] for r in rows)
            ages_v = [r["age"] for r in rows if r["age"] > 0]
            return {
                "n": n,
                "mean_age": round(float(np.mean(ages_v)), 2) if ages_v else None,
                "mean_spec_eo_pct": round(100.0 * float(np.mean([r["spec_eo_frac"] for r in rows])), 2),
                "mean_ocular_eo_pct": round(100.0 * float(np.mean([r["oc_eo_frac"] for r in rows])), 2),
                "mean_m4_eo_pct": round(100.0 * float(np.mean([r["m4_eo_frac"] for r in rows])), 2),
                "pct_ge30_spec": round(100.0 * float(np.mean([r["ge30_spec"] for r in rows])), 2),
                "pct_ge30_ocular": round(100.0 * float(np.mean([r["ge30_oc"] for r in rows])), 2),
                "pct_ge30_m4": round(100.0 * float(np.mean([r["ge30_m4"] for r in rows])), 2),
                "among_spec_eo_ocular_emg_concordant_pct": round(100.0 * tot_both_pos / max(1, tot_spec_pos), 2),
                "among_spec_eo_spectral_only_nonconcordant_pct": round(100.0 * tot_spec_only / max(1, tot_spec_pos), 2),
                "dropout0_spec_n": int(sum(r["drop0_spec"] for r in rows)),
                "dropout0_spec_pct": round(100.0 * float(np.mean([r["drop0_spec"] for r in rows])), 2),
                "dropout0_m4_n": int(sum(r["drop0_m4"] for r in rows)),
                "dropout0_m4_pct": round(100.0 * float(np.mean([r["drop0_m4"] for r in rows])), 2),
                "lt2win_spec_pct": round(100.0 * float(np.mean([r["drop_lt2_spec"] for r in rows])), 2),
                "lt2win_m4_pct": round(100.0 * float(np.mean([r["drop_lt2_m4"] for r in rows])), 2),
            }

        by_diag = {d: _agg(rs) for d, rs in sorted(diag_groups.items())}
        # Diagnostic contrasts: High-arousal/psychosis (Bipolar, Schizophrenia) vs Depression & vs OCD
        contrasts_h: Dict[str, Any] = {}
        for d_case in ("Bipolar", "Schizophrenia"):
            for d_ref in ("Depression", "OCD", "Anxiety"):
                if d_case in diag_groups and d_ref in diag_groups:
                    rc, rr = diag_groups[d_case], diag_groups[d_ref]
                    contrasts_h[f"{d_case}_vs_{d_ref}"] = {
                        "dropout0_spec": _fisher_rr_or(
                            sum(r["drop0_spec"] for r in rc), len(rc),
                            sum(r["drop0_spec"] for r in rr), len(rr),
                        ),
                        "dropout0_m4": _fisher_rr_or(
                            sum(r["drop0_m4"] for r in rc), len(rc),
                            sum(r["drop0_m4"] for r in rr), len(rr),
                        ),
                        "ge30_ocular": _fisher_rr_or(
                            sum(r["ge30_oc"] for r in rc), len(rc),
                            sum(r["ge30_oc"] for r in rr), len(rr),
                        ),
                        "ge30_m4": _fisher_rr_or(
                            sum(r["ge30_m4"] for r in rc), len(rc),
                            sum(r["ge30_m4"] for r in rr), len(rr),
                        ),
                    }
        # Chi-square across 5 main psychiatric diagnoses (Anxiety, Schizophrenia, Depression, Bipolar, OCD)
        main5 = [d for d in ("Bipolar", "Schizophrenia", "Anxiety", "Depression", "OCD") if d in diag_groups]
        chi2_out = {}
        for metric_k in ("drop0_spec", "drop0_m4", "ge30_spec", "ge30_oc", "ge30_m4"):
            ct = np.array([[sum(r[metric_k] for r in diag_groups[d]), sum(not r[metric_k] for r in diag_groups[d])] for d in main5])
            if ct[:, 0].sum() > 0 and ct[:, 1].sum() > 0:
                chi2_val, p_chi, _, _ = stats.chi2_contingency(ct)
                chi2_out[metric_k] = {"chi2": round(float(chi2_val), 3), "p": float(f"{p_chi:.4e}")}

        # Age-adjusted OLS/linear probability check for Bipolar & SCZ vs Depression on full_edf & 16s
        age_adj = {}
        if hname in ("16s_first4", "full_edf"):
            valid_rows = [r for r in all_rows if r["age"] > 0 and r["diag_en"] in ("Bipolar", "Schizophrenia", "Depression")]
            if len(valid_rows) >= 20:
                ages_v = np.array([r["age"] for r in valid_rows], dtype=np.float64)
                ages_z = (ages_v - ages_v.mean()) / max(ages_v.std(), 1e-6)
                is_bp = np.array([1.0 if r["diag_en"] == "Bipolar" else 0.0 for r in valid_rows])
                is_scz = np.array([1.0 if r["diag_en"] == "Schizophrenia" else 0.0 for r in valid_rows])
                X_des = np.column_stack([np.ones(len(valid_rows)), is_bp, is_scz, ages_z])
                for y_key in ("spec_eo_frac", "oc_eo_frac", "m4_eo_frac"):
                    yv = np.array([r[y_key] for r in valid_rows], dtype=np.float64)
                    beta, _, _, _ = linalg.lstsq(X_des, yv)
                    resid = yv - X_des @ beta
                    s2 = float(np.sum(resid ** 2) / max(1, len(yv) - X_des.shape[1]))
                    cov_b = s2 * linalg.pinv(X_des.T @ X_des)
                    se_b = np.sqrt(np.maximum(np.diag(cov_b), 1e-12))
                    t_b = beta / se_b
                    df_t = max(1, len(yv) - X_des.shape[1])
                    p_b = 2.0 * stats.t.sf(np.abs(t_b), df=df_t)
                    age_adj[y_key] = {
                        "ref_depression_intercept_pct": round(100.0 * float(beta[0]), 2),
                        "bipolar_vs_dep_age_adj_pct": round(100.0 * float(beta[1]), 2),
                        "bipolar_p": float(f"{p_b[1]:.4e}"),
                        "scz_vs_dep_age_adj_pct": round(100.0 * float(beta[2]), 2),
                        "scz_p": float(f"{p_b[2]:.4e}"),
                        "age_sd_effect_pct": round(100.0 * float(beta[3]), 2),
                        "age_p": float(f"{p_b[3]:.4e}"),
                    }

        hosp_by_horizon[hname] = {
            "overall": _agg(all_rows),
            "by_diagnosis": by_diag,
            "chi2_main5": chi2_out,
            "contrasts": contrasts_h,
            "age_adjusted_vs_depression": age_adj,
        }
        print(
            f"  [PsyEEG {hname:13s}] Overall drop0: spec={hosp_by_horizon[hname]['overall']['dropout0_spec_pct']:.2f}% -> M4={hosp_by_horizon[hname]['overall']['dropout0_m4_pct']:.2f}% | "
            f"Ocular/EMG concordant among spec-EO={hosp_by_horizon[hname]['overall']['among_spec_eo_ocular_emg_concordant_pct']:.1f}%",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 1B. ds004504 Dementia Cohort (n=88: 36 AD, 23 FTD, 29 CN) Despike+Discard_EO Audit
    # -------------------------------------------------------------------------
    zd = np.load(EXT_CACHE / "ds004504_ds006036_ad_ftd_cn.npz", allow_pickle=True)
    x_dem = s24.apply_car(zd["x_ec"].astype(np.float32), zd["n_ep_ec"].astype(int))
    l_dem = zd["n_ep_ec"].astype(int)
    grp_dem = zd["group"].astype(str)
    g_map = {"C": "CN", "F": "FTD", "A": "AD"}
    dem_out: Dict[str, Any] = {}
    for hname, k_win in (("16s_first4", 4), ("32s_all8", 8)):
        per_g: Dict[str, List[Dict[str, Any]]] = {"CN": [], "FTD": [], "AD": []}
        for i in range(len(x_dem)):
            L = min(k_win, int(l_dem[i]))
            ps, po, pe = _score_windows_m4(x_dem[i, :L], det_b, oc_b, gate_mode)
            f_s, f_o, f_e = ps >= 0.50, po >= 0.50, pe >= 0.50
            gname = g_map[grp_dem[i]]
            per_g[gname].append({
                "k_wins": L,
                "spec_frac": float(np.mean(f_s)),
                "oc_frac": float(np.mean(f_o)),
                "m4_frac": float(np.mean(f_e)),
                "drop0_spec": bool(np.all(f_s)),
                "drop0_m4": bool(np.all(f_e)),
                "lt2_spec": bool(int(np.sum(~f_s)) < 2),
                "lt2_m4": bool(int(np.sum(~f_e)) < 2),
                "lt4_spec": bool(int(np.sum(~f_s)) < 4),
                "lt4_m4": bool(int(np.sum(~f_e)) < 4),
                "n_spec_pos": int(np.sum(f_s)),
                "n_both_pos": int(np.sum(f_s & f_o)),
            })
        sum_g = {}
        for g in ("CN", "FTD", "AD"):
            rs = per_g[g]
            sp_tot = sum(r["n_spec_pos"] for r in rs)
            bp_tot = sum(r["n_both_pos"] for r in rs)
            sum_g[g] = {
                "n": len(rs),
                "n_windows": int(sum(r["k_wins"] for r in rs)),
                "window_false_eo_spec_pct": round(100.0 * float(np.mean([r["spec_frac"] for r in rs])), 2),
                "window_ocular_eo_pct": round(100.0 * float(np.mean([r["oc_frac"] for r in rs])), 2),
                "window_false_eo_m4_pct": round(100.0 * float(np.mean([r["m4_frac"] for r in rs])), 2),
                "among_spec_eo_ocular_emg_concordant_pct": round(100.0 * bp_tot / max(1, sp_tot), 2),
                "dropout0_spec_n": int(sum(r["drop0_spec"] for r in rs)),
                "dropout0_spec_pct": round(100.0 * float(np.mean([r["drop0_spec"] for r in rs])), 2),
                "dropout0_m4_n": int(sum(r["drop0_m4"] for r in rs)),
                "dropout0_m4_pct": round(100.0 * float(np.mean([r["drop0_m4"] for r in rs])), 2),
                "lt2win_spec_n": int(sum(r["lt2_spec"] for r in rs)),
                "lt2win_spec_pct": round(100.0 * float(np.mean([r["lt2_spec"] for r in rs])), 2),
                "lt2win_m4_n": int(sum(r["lt2_m4"] for r in rs)),
                "lt2win_m4_pct": round(100.0 * float(np.mean([r["lt2_m4"] for r in rs])), 2),
                "lt4win_spec_n": int(sum(r["lt4_spec"] for r in rs)),
                "lt4win_spec_pct": round(100.0 * float(np.mean([r["lt4_spec"] for r in rs])), 2),
                "lt4win_m4_n": int(sum(r["lt4_m4"] for r in rs)),
                "lt4win_m4_pct": round(100.0 * float(np.mean([r["lt4_m4"] for r in rs])), 2),
            }
        dem_out[hname] = {
            "by_group": sum_g,
            "AD_vs_CN_dropout0_spec": _fisher_rr_or(sum_g["AD"]["dropout0_spec_n"], sum_g["AD"]["n"], sum_g["CN"]["dropout0_spec_n"], sum_g["CN"]["n"]),
            "AD_vs_CN_dropout0_m4": _fisher_rr_or(sum_g["AD"]["dropout0_m4_n"], sum_g["AD"]["n"], sum_g["CN"]["dropout0_m4_n"], sum_g["CN"]["n"]),
            "AD_vs_CN_lt4win_spec": _fisher_rr_or(sum_g["AD"]["lt4win_spec_n"], sum_g["AD"]["n"], sum_g["CN"]["lt4win_spec_n"], sum_g["CN"]["n"]),
            "AD_vs_CN_lt4win_m4": _fisher_rr_or(sum_g["AD"]["lt4win_m4_n"], sum_g["AD"]["n"], sum_g["CN"]["lt4win_m4_n"], sum_g["CN"]["n"]),
            "FTD_vs_CN_dropout0_spec": _fisher_rr_or(sum_g["FTD"]["dropout0_spec_n"], sum_g["FTD"]["n"], sum_g["CN"]["dropout0_spec_n"], sum_g["CN"]["n"]),
            "FTD_vs_CN_dropout0_m4": _fisher_rr_or(sum_g["FTD"]["dropout0_m4_n"], sum_g["FTD"]["n"], sum_g["CN"]["dropout0_m4_n"], sum_g["CN"]["n"]),
            "FTD_vs_CN_lt4win_spec": _fisher_rr_or(sum_g["FTD"]["lt4win_spec_n"], sum_g["FTD"]["n"], sum_g["CN"]["lt4win_spec_n"], sum_g["CN"]["n"]),
            "FTD_vs_CN_lt4win_m4": _fisher_rr_or(sum_g["FTD"]["lt4win_m4_n"], sum_g["FTD"]["n"], sum_g["CN"]["lt4win_m4_n"], sum_g["CN"]["n"]),
        }
        print(
            f"  [ds004504 {hname}] AD drop0: spec={sum_g['AD']['dropout0_spec_n']}/{sum_g['AD']['n']} ({sum_g['AD']['dropout0_spec_pct']:.1f}%) vs M4={sum_g['AD']['dropout0_m4_n']}/{sum_g['AD']['n']} ({sum_g['AD']['dropout0_m4_pct']:.1f}%) | "
            f"CN drop0: spec={sum_g['CN']['dropout0_spec_n']}/{sum_g['CN']['n']} | "
            f"<4win(16s) AD spec={sum_g['AD']['lt4win_spec_pct']:.1f}% vs CN={sum_g['CN']['lt4win_spec_pct']:.1f}% -> M4 AD={sum_g['AD']['lt4win_m4_pct']:.1f}%",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 1C. ASEEG Zero-Exposure Schizophrenia Cohort (n=97: 47 SCZ vs 50 HC)
    # -------------------------------------------------------------------------
    za = np.load(RES_DIR / "waveform_aseeg_sub8ep.npz", allow_pickle=True)
    xa_ec = s24.apply_car(za["X_ec_sub8"].astype(np.float32), za["len_ec_sub8"].astype(int))
    xa_eo = s24.apply_car(za["X_eo_sub8"].astype(np.float32), za["len_eo_sub8"].astype(int))
    ya_scz = (za["label_code"].astype(str) == "SCZ").astype(int)
    aseeg_out: Dict[str, Any] = {}
    for cond_name, X_arr, k_win in (("EO_100pct_32s", xa_eo, 8), ("EO_100pct_16s", xa_eo, 4), ("EC_0pct_32s", xa_ec, 8)):
        per_g = {"HC": [], "SCZ": []}
        for i in range(len(X_arr)):
            ps, po, pe = _score_windows_m4(X_arr[i, :k_win], det_b, oc_b, gate_mode)
            f_s, f_o, f_e = ps >= 0.50, po >= 0.50, pe >= 0.50
            g = "SCZ" if ya_scz[i] == 1 else "HC"
            per_g[g].append({
                "spec_frac": float(np.mean(f_s)),
                "oc_frac": float(np.mean(f_o)),
                "m4_frac": float(np.mean(f_e)),
                "drop0_spec": bool(np.all(f_s)),
                "drop0_m4": bool(np.all(f_e)),
                "n_spec_pos": int(np.sum(f_s)),
                "n_both_pos": int(np.sum(f_s & f_o)),
            })
        sg = {}
        for g in ("HC", "SCZ"):
            rs = per_g[g]
            sp_t = sum(r["n_spec_pos"] for r in rs)
            bp_t = sum(r["n_both_pos"] for r in rs)
            sg[g] = {
                "n": len(rs),
                "mean_spec_eo_pct": round(100.0 * float(np.mean([r["spec_frac"] for r in rs])), 2),
                "mean_ocular_eo_pct": round(100.0 * float(np.mean([r["oc_frac"] for r in rs])), 2),
                "mean_m4_eo_pct": round(100.0 * float(np.mean([r["m4_frac"] for r in rs])), 2),
                "among_spec_eo_ocular_emg_concordant_pct": round(100.0 * bp_t / max(1, sp_t), 2),
                "dropout0_spec_n": int(sum(r["drop0_spec"] for r in rs)),
                "dropout0_spec_pct": round(100.0 * float(np.mean([r["drop0_spec"] for r in rs])), 2),
                "dropout0_m4_n": int(sum(r["drop0_m4"] for r in rs)),
                "dropout0_m4_pct": round(100.0 * float(np.mean([r["drop0_m4"] for r in rs])), 2),
            }
        aseeg_out[cond_name] = {
            "by_group": sg,
            "SCZ_vs_HC_dropout0_spec": _fisher_rr_or(sg["SCZ"]["dropout0_spec_n"], sg["SCZ"]["n"], sg["HC"]["dropout0_spec_n"], sg["HC"]["n"]),
            "SCZ_vs_HC_dropout0_m4": _fisher_rr_or(sg["SCZ"]["dropout0_m4_n"], sg["SCZ"]["n"], sg["HC"]["dropout0_m4_n"], sg["HC"]["n"]),
        }
        print(
            f"  [ASEEG {cond_name:14s}] SCZ spec={sg['SCZ']['mean_spec_eo_pct']:.1f}% / oc={sg['SCZ']['mean_ocular_eo_pct']:.1f}% / M4={sg['SCZ']['mean_m4_eo_pct']:.1f}% | "
            f"drop0_spec SCZ={sg['SCZ']['dropout0_spec_n']}/47 vs HC={sg['HC']['dropout0_spec_n']}/50 (p={aseeg_out[cond_name]['SCZ_vs_HC_dropout0_spec']['fisher_p']:.3e}) | "
            f"drop0_M4 SCZ={sg['SCZ']['dropout0_m4_n']}/47 vs HC={sg['HC']['dropout0_m4_n']}/50",
            flush=True,
        )

    return {
        "router_mode": gate_mode,
        "proxy_note": "Ocular/EMG concordance reflects non-alpha frontal ocular-kinematic & frontalis EMG detector agreement, not video/EOG ground truth.",
        "psyeeg_999_audit": {
            "n_requested": n_target,
            "n_loaded": len(hosp_recs),
            "n_failed": n_failed,
            "horizons": hosp_by_horizon,
        },
        "ds004504_dementia_discard_audit": dem_out,
        "aseeg_scz_decoupling_audit": aseeg_out,
    }


# =============================================================================
# BLOCK 2 (P0-3 Part A): Linear-Physics ISTFT Waveforms + Overdamped Triage
# =============================================================================

def _fit_linphys_models_on_dev4(
    X_ec_dev: np.ndarray, l_ec_dev: np.ndarray,
    X_eo_dev: np.ndarray, l_eo_dev: np.ndarray,
) -> Dict[str, Any]:
    """Fit zero-shot DEV4-only linear-physics spectral delta predictors (no labels, no target exposure)."""
    M_ec = s7.compute_mean_log_stft_45(X_ec_dev, l_ec_dev).astype(np.float64)
    M_eo = s7.compute_mean_log_stft_45(X_eo_dev, l_eo_dev).astype(np.float64)
    dM_fwd = (M_ec - M_eo).reshape(len(X_ec_dev), 720)
    dM_rev = -dM_fwd
    Z_eo = (M_eo - M_eo.mean(axis=(1, 2), keepdims=True)).reshape(len(X_eo_dev), 720)
    Z_ec = (M_ec - M_ec.mean(axis=(1, 2), keepdims=True)).reshape(len(X_ec_dev), 720)

    # M5: Scale-invariant 720D log-STFT Ridge (same alpha=100 as Step 48)
    m5_fwd = Ridge(alpha=100.0).fit(Z_eo, dM_fwd)
    m5_rev = Ridge(alpha=100.0).fit(Z_ec, dM_rev)

    # M4b: 14D identifiable biophysical features -> 720D dM
    rep_eo = s48.extract_all_representations(X_eo_dev, l_eo_dev)
    rep_ec = s48.extract_all_representations(X_ec_dev, l_ec_dev)
    sc_eo = StandardScaler().fit(rep_eo["bio14"])
    sc_ec = StandardScaler().fit(rep_ec["bio14"])
    m4b_fwd = Ridge(alpha=30.0).fit(sc_eo.transform(rep_eo["bio14"]), dM_fwd)
    m4b_rev = Ridge(alpha=30.0).fit(sc_ec.transform(rep_ec["bio14"]), dM_rev)

    return {
        "mean_dM_fwd": dM_fwd.mean(axis=0).reshape(1, 16, 45),
        "mean_dM_rev": dM_rev.mean(axis=0).reshape(1, 16, 45),
        "m5_fwd": m5_fwd,
        "m5_rev": m5_rev,
        "sc_eo": sc_eo,
        "sc_ec": sc_ec,
        "m4b_fwd": m4b_fwd,
        "m4b_rev": m4b_rev,
    }


def synth_linphys_waveforms_eo2ec(
    X_eo: np.ndarray, l_eo: np.ndarray, lp: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    """Synthesize EO->EC waveforms for Base_A, M4b_Biophys14D_ZeroFIR, M5_LinearSpec_RawFIR, M5_Desp_LinearSpec_ZeroFIR."""
    N = len(X_eo)
    X_eo_c = s24.apply_car(X_eo, l_eo)
    M_eo = s7.compute_mean_log_stft_45(X_eo_c, l_eo).astype(np.float64)
    Z_eo = (M_eo - M_eo.mean(axis=(1, 2), keepdims=True)).reshape(N, 720)
    rep_eo = s48.extract_all_representations(X_eo_c, l_eo)

    dM_base = np.repeat(lp["mean_dM_fwd"], N, axis=0)
    dM_m5 = lp["m5_fwd"].predict(Z_eo).reshape(N, 16, 45)
    dM_m4b = lp["m4b_fwd"].predict(lp["sc_eo"].transform(rep_eo["bio14"])).reshape(N, 16, 45)

    w_desp = s7.apply_short_window_compression(X_eo_c, l_eo, kappa=1.5)
    w_base = s7.synthesize_zerofir(X_eo_c, l_eo, dM_base, numtaps=129)
    w_m5_raw = s7.synthesize_zerofir(X_eo_c, l_eo, dM_m5, numtaps=129)
    w_m5_desp = s7.synthesize_Aprime_2(X_eo_c, l_eo, M_eo, dM_m5, kappa=1.5)
    w_m4b_desp = s7.synthesize_Aprime_2(X_eo_c, l_eo, M_eo, dM_m4b, kappa=1.5)

    return {
        "Despike_Only": s24.apply_car(w_desp, l_eo),
        "Base_A_Stationary": s24.apply_car(w_base, l_eo),
        "M5_LinearSpec_RawFIR": s24.apply_car(w_m5_raw, l_eo),
        "M5_Desp_LinearSpec_ZeroFIR": s24.apply_car(w_m5_desp, l_eo),
        "M4b_Biophys14D_ZeroFIR": s24.apply_car(w_m4b_desp, l_eo),
    }


def run_p03_linphys_and_overdamped_triage(
    d4: Any, z5: Any, ok_dev: np.ndarray,
    b_v3: Dict[str, Any], b_v4: Dict[str, Any],
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    print("\n=== [BLOCK 2 / P0-3 Part A] Linear-Physics ISTFT Waveform Baselines & Overdamped Confidence Triage ===", flush=True)
    idx_d = np.flatnonzero(ok_dev)[:200] if smoke else np.flatnonzero(ok_dev)
    lp = _fit_linphys_models_on_dev4(
        d4["X_ec_sub8"][idx_d], d4["len_ec_sub8"][idx_d].astype(int),
        d4["X_eo_sub8"][idx_d], d4["len_eo_sub8"][idx_d].astype(int),
    )

    n_e5 = 40 if smoke else len(z5["X_ec_sub8"])
    X_ec5 = s24.apply_car(z5["X_ec_sub8"][:n_e5].astype(np.float32), z5["len_ec_sub8"][:n_e5].astype(int))
    l_ec5 = z5["len_ec_sub8"][:n_e5].astype(int)
    X_eo5 = s24.apply_car(z5["X_eo_sub8"][:n_e5].astype(np.float32), z5["len_eo_sub8"][:n_e5].astype(int))
    l_eo5 = z5["len_eo_sub8"][:n_e5].astype(int)
    coh5 = z5["cohort_code"][:n_e5].astype(str)
    age5 = z5["age"][:n_e5].astype(np.float64)

    arms_w: Dict[str, np.ndarray] = {"Raw_EO": X_eo5}
    arms_w.update(synth_linphys_waveforms_eo2ec(X_eo5, l_eo5, lp))
    arms_w["WaveEdit_v3_ZS"] = s24e.synth_eo2ec_v3(X_eo5, l_eo5, coh5, b_v3, device, site_split_b2=False)[0]["WaveEdit_ZS"]
    arms_w["WaveEdit_v4_ZS"] = s42.synth_eo2ec_v4(X_eo5, l_eo5, b_v4, device)["WaveEdit_v4_ZS"]

    # Reference EC physical metrics
    cov_ec_raw = s14.compute_spd_covariances(X_ec5, l_ec5, shrink=0.05)
    cov_ec_norm = np.stack([s32._cov_trace_norm(X_ec5[i, :l_ec5[i]]) for i in range(n_e5)], axis=0)
    spd_ref_norm = s14.riemannian_mean(cov_ec_norm)
    t_ec_norm = _spd_tangent_general(cov_ec_norm, spd_ref_norm)
    w_ec_dict = s7.extract_welch_and_morphology(X_ec5, l_ec5)
    iaf_ec = w_ec_dict["feat_165"][:, 164]
    rep_ec = s48.extract_all_representations(X_ec5, l_ec5)
    rep_eo = s48.extract_all_representations(X_eo5, l_eo5)

    # Disjoint half check (Half A EO -> Half B EC) on the exact same synthesized arms
    h_ec = np.maximum(1, l_ec5 // 2)
    h_eo = np.maximum(1, l_eo5 // 2)
    X_ec_B = np.zeros_like(X_ec5)
    X_eo_A = np.zeros_like(X_eo5)
    X_eo_B = np.zeros_like(X_eo5)
    for i in range(n_e5):
        X_ec_B[i, :h_ec[i]] = X_ec5[i, h_ec[i] : 2 * h_ec[i]]
        X_eo_A[i, :h_eo[i]] = X_eo5[i, :h_eo[i]]
        X_eo_B[i, :h_eo[i]] = X_eo5[i, h_eo[i] : 2 * h_eo[i]]
    M_ec_B = s7.compute_mean_log_stft_45(X_ec_B, h_ec).astype(np.float64)
    M_eo_B = s7.compute_mean_log_stft_45(X_eo_B, h_eo).astype(np.float64)
    Z_ec_B = (M_ec_B - M_ec_B.mean(axis=(1, 2), keepdims=True)).reshape(n_e5, 720)
    Z_eo_B = (M_eo_B - M_eo_B.mean(axis=(1, 2), keepdims=True)).reshape(n_e5, 720)
    Z_eo_A = s7.compute_mean_log_stft_45(X_eo_A, h_eo).astype(np.float64)
    Z_eo_A = (Z_eo_A - Z_eo_A.mean(axis=(1, 2), keepdims=True)).reshape(n_e5, 720)
    d_true_720 = Z_ec_B - Z_eo_B
    ss_chg_720 = float(np.sum((d_true_720 - d_true_720.mean(axis=0, keepdims=True)) ** 2))

    # Synthesize Half A EO for disjoint-half R2_change
    arms_A = {"Raw_EO": X_eo_A}
    arms_A.update(synth_linphys_waveforms_eo2ec(X_eo_A, h_eo, lp))
    arms_A["WaveEdit_v3_ZS"] = s24e.synth_eo2ec_v3(X_eo_A, h_eo, coh5, b_v3, device, site_split_b2=False)[0]["WaveEdit_ZS"]
    arms_A["WaveEdit_v4_ZS"] = s42.synth_eo2ec_v4(X_eo_A, h_eo, b_v4, device)["WaveEdit_v4_ZS"]

    phys_table: Dict[str, Any] = {}
    for aname, wx in arms_w.items():
        cov_w_raw = s14.compute_spd_covariances(wx, l_eo5, shrink=0.05)
        cov_w_norm = np.stack([s32._cov_trace_norm(wx[i, :l_eo5[i]]) for i in range(n_e5)], axis=0)
        spd_raw_d = float(np.mean([_log_euclidean_dist(cov_w_raw[i], cov_ec_raw[i]) for i in range(n_e5)]))
        spd_norm_d = float(np.mean([_log_euclidean_dist(cov_w_norm[i], cov_ec_norm[i]) for i in range(n_e5)]))
        airm_norm_d = float(np.mean([_airm_dist(cov_w_norm[i], cov_ec_norm[i]) for i in range(n_e5)]))

        w_d = s7.extract_welch_and_morphology(wx, l_eo5)
        iaf_w = w_d["feat_165"][:, 164]
        iaf_r = _safe_pearsonr(iaf_w, iaf_ec)
        kurt_med, p64_cv = _temporal_nonstationarity_stats(wx, l_eo5)

        # Within-site SPD & Welch Top-1 ID retrieval
        t_w_norm = _spd_tangent_general(cov_w_norm, spd_ref_norm)
        id_spd_hits, id_w_hits = [], []
        for c_u in np.unique(coh5):
            idx_c = np.flatnonzero(coh5 == c_u)
            if len(idx_c) < 2:
                continue
            for feat_q, feat_g, hits_l in (
                (t_w_norm[idx_c], t_ec_norm[idx_c], id_spd_hits),
                (w_d["feat_165"][idx_c, :164], w_ec_dict["feat_165"][idx_c, :164], id_w_hits),
            ):
                mu_f = feat_g.mean(axis=0, keepdims=True)
                sd_f = np.maximum(feat_g.std(axis=0, keepdims=True), 1e-6)
                fq = (feat_q - mu_f) / sd_f
                fg = (feat_g - mu_f) / sd_f
                fq = fq / np.maximum(np.linalg.norm(fq, axis=1, keepdims=True), 1e-12)
                fg = fg / np.maximum(np.linalg.norm(fg, axis=1, keepdims=True), 1e-12)
                sim = fq @ fg.T
                hits_l.extend((np.argmax(sim, axis=1) == np.arange(len(idx_c))).tolist())

        # Disjoint Half A -> Half B 720D R2_change
        Ma = s7.compute_mean_log_stft_45(arms_A[aname], h_eo).astype(np.float64)
        Za = (Ma - Ma.mean(axis=(1, 2), keepdims=True)).reshape(n_e5, 720)
        d_pred = Za - Z_eo_A
        r2_chg_720 = 1.0 - float(np.sum((d_true_720 - d_pred) ** 2)) / max(ss_chg_720, 1e-12)
        r_chg_720 = _safe_pearsonr(d_pred.ravel(), d_true_720.ravel())

        phys_table[aname] = {
            "spd_raw_le": round(spd_raw_d, 4),
            "spd_norm_le": round(spd_norm_d, 4),
            "airm_norm": round(airm_norm_d, 4),
            "iaf_r": round(iaf_r, 4),
            "excess_kurtosis_med": round(kurt_med, 4),
            "patch64_cv": round(p64_cv, 4),
            "within_site_id_spd_pct": round(100.0 * float(np.mean(id_spd_hits)), 2),
            "within_site_id_welch_pct": round(100.0 * float(np.mean(id_w_hits)), 2),
            "disjoint_720d_r2_chg": round(r2_chg_720, 4),
            "disjoint_720d_r_chg": round(r_chg_720, 4),
        }
        print(
            f"  [EXT5 Phys {aname:26s}] SPD_norm={spd_norm_d:.3f} | AIRM={airm_norm_d:.3f} | IAF_r={iaf_r:.3f} | "
            f"Kurt={kurt_med:.3f} | CV64={p64_cv:.3f} | ID_spd={100*np.mean(id_spd_hits):.1f}% | R2_chg720={r2_chg_720:+.4f}",
            flush=True,
        )

    # Save EXT5 waveforms for Step 50 10-model (5 FM + 2 CNN) Brain-Age scoring
    # Exact Step 48 overdamped flag: occipital periodic alpha prominence in EO <= 0.05 log10 power (= 0.5 dB)
    prom_eo_log10 = rep_eo["post_per_alp_db"] / 10.0
    prom_ec_log10 = rep_ec["post_per_alp_db"] / 10.0
    overdamped_eo = prom_eo_log10 <= 0.05
    if not smoke:
        np.savez(
            OUT_EXT5_WAVES_NPZ,
            anon_person_id=z5["anon_person_id"][:n_e5].astype(int),
            v3_dev4_sha256=np.array(_sha256_file(CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt")),
            v4_dev4_sha256=np.array(_sha256_file(CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt")),
            l_ec=l_ec5,
            l_eo=l_eo5,
            age=age5,
            cohort=coh5,
            prom_eo_log10=prom_eo_log10,
            prom_ec_log10=prom_ec_log10,
            overdamped_eo=overdamped_eo,
            **{f"w__{k}": v.astype(np.float32) for k, v in arms_w.items()},
        )

    # -------------------------------------------------------------------------
    # Overdamped Floor-Censoring Clinical Confidence Triage on saved Step 30a 10-Model Brain-Age
    # -------------------------------------------------------------------------
    s30 = np.load(RES_DIR / "step30a_ext5_per_subject_preds.npz", allow_pickle=True)
    age_s30 = s30["age_ext"][:n_e5].astype(np.float64)
    coh_s30 = s30["cohort_ext"][:n_e5].astype(str)
    assert np.allclose(age_s30, age5, atol=1e-4) and np.array_equal(coh_s30, coh5), "EXT5 alignment mismatch with Step 30a!"

    models10 = list(s44.ALL10_MODELS)
    ae_eo = np.mean([np.abs(s30[f"fwd__{m}__Raw_Mismatched"][:n_e5] - age5) for m in models10], axis=0)
    ae_we = np.mean([np.abs(s30[f"fwd__{m}__WaveEdit_ZS"][:n_e5] - age5) for m in models10], axis=0)
    ae_ec = np.mean([np.abs(s30[f"fwd__{m}__Oracle_Target"][:n_e5] - age5) for m in models10], axis=0)
    gap_we_vs_ec = np.mean(
        [np.abs(s30[f"fwd__{m}__WaveEdit_ZS"][:n_e5] - s30[f"fwd__{m}__Oracle_Target"][:n_e5]) for m in models10],
        axis=0,
    )
    repair_gain = ae_eo - ae_we  # positive = WaveEdit improved over Raw_EO

    triage_out: Dict[str, Any] = {}
    for sub_name, mask_sub in (
        ("all_ext5_n260", np.ones(n_e5, dtype=bool)),
        ("adult4_non_pd_n211", coh5 != "ds003490"),
        ("ec_reliable_alpha_only", prom_ec_log10 > 0.15),
        ("adult4_ec_reliable_alpha", (coh5 != "ds003490") & (prom_ec_log10 > 0.15)),
    ):
        m_over = mask_sub & overdamped_eo
        m_subd = mask_sub & (~overdamped_eo)
        if int(m_over.sum()) < 3 or int(m_subd.sum()) < 3:
            continue
        sub_res: Dict[str, Any] = {
            "n_total": int(mask_sub.sum()),
            "n_overdamped": int(m_over.sum()),
            "n_subdamped": int(m_subd.sum()),
            "mean_age_overdamped": round(float(age5[m_over].mean()), 2),
            "mean_age_subdamped": round(float(age5[m_subd].mean()), 2),
        }
        for k_met, arr_m in (
            ("mae_raw_eo", ae_eo),
            ("mae_waveedit_zs", ae_we),
            ("mae_oracle_ec", ae_ec),
            ("excess_mae_we_minus_ec", ae_we - ae_ec),
            ("abs_discrepancy_predWE_vs_predEC", gap_we_vs_ec),
            ("repair_gain_eo_minus_we", repair_gain),
        ):
            u_stat, p_mw = stats.mannwhitneyu(arr_m[m_over], arr_m[m_subd], alternative="two-sided")
            rho, p_sp = stats.spearmanr(prom_eo_log10[mask_sub], arr_m[mask_sub])
            sub_res[k_met] = {
                "overdamped_mean": round(float(arr_m[m_over].mean()), 3),
                "subdamped_mean": round(float(arr_m[m_subd].mean()), 3),
                "diff_over_minus_sub": round(float(arr_m[m_over].mean() - arr_m[m_subd].mean()), 3),
                "mw_p": float(f"{p_mw:.4e}"),
                "spearman_rho_vs_promEO": round(float(rho), 4),
                "spearman_p": float(f"{p_sp:.4e}"),
            }
        triage_out[sub_name] = sub_res
        print(
            f"  [Overdamped Triage {sub_name}] n_over={m_over.sum()} vs n_sub={m_subd.sum()} | "
            f"|predWE-predEC|: Over={sub_res['abs_discrepancy_predWE_vs_predEC']['overdamped_mean']:.2f} vs Sub={sub_res['abs_discrepancy_predWE_vs_predEC']['subdamped_mean']:.2f} yr (p={sub_res['abs_discrepancy_predWE_vs_predEC']['mw_p']:.3e}) | "
            f"WE MAE: Over={sub_res['mae_waveedit_zs']['overdamped_mean']:.2f} vs Sub={sub_res['mae_waveedit_zs']['subdamped_mean']:.2f} yr",
            flush=True,
        )

    return {
        "dev4_fit_n": int(len(idx_d)),
        "ext5_n": int(n_e5),
        "physical_waveform_ladder": phys_table,
        "overdamped_confidence_triage": triage_out,
    }


# =============================================================================
# BLOCK 3 (P1-1): Healthy-Only External Normative State-Transition Deviation Probe
# =============================================================================

def _fit_normative_healthy_models(
    X_ec_hc: np.ndarray, l_ec_hc: np.ndarray,
    X_eo_hc: np.ndarray, l_eo_hc: np.ndarray,
    age_hc: np.ndarray,
) -> Dict[str, Any]:
    """
    Fit strictly on external healthy controls (`3SRC_HC`: dortmund + ds007987 + lemon, n=861, ZERO clinical cohorts!).
    Builds normative predictors for EO->EC and EC->EO across:
      1) 14D Biophysical space (with regularized precision matrix for Mahalanobis deviation + occipital alpha rebound),
      2) 720D scale-invariant log-STFT spectral space,
      3) 136D trace-normalized SPD Riemannian tangent space.
    Also builds age-adjusted variants (appending z-scored age to source predictors).
    """
    rep_ec = s48.extract_all_representations(X_ec_hc, l_ec_hc)
    rep_eo = s48.extract_all_representations(X_eo_hc, l_eo_hc)

    tan_ec = rep_ec["spd_tan136"]
    tan_eo = rep_eo["spd_tan136"]

    age_mu = float(np.mean(age_hc))
    age_sd = max(float(np.std(age_hc)), 1e-6)
    age_z = ((age_hc - age_mu) / age_sd)[:, None]

    bundle: Dict[str, Any] = {"age_mu": age_mu, "age_sd": age_sd}
    # Use strict 5-fold OOF residuals inside 3SRC_HC to estimate healthy residual covariance & deviation scales
    # (prevents high-D Ridge in-sample shrinkage from artificially inflating external deviation scores!)
    n_hc = len(age_hc)
    hc_rng = np.random.default_rng(SEED + 909)
    hc_perm = hc_rng.permutation(n_hc)
    hc_folds = np.array_split(hc_perm, 5)

    for direction, (src_rep, tgt_rep, tan_src, tan_tgt) in (
        ("EO_to_EC", (rep_eo, rep_ec, tan_eo, tan_ec)),
        ("EC_to_EO", (rep_ec, rep_eo, tan_ec, tan_eo)),
    ):
        for use_age in (False, True):
            tag = f"{direction}__ageadj" if use_age else f"{direction}__noage"
            sc_bio_s = StandardScaler().fit(src_rep["bio14"])
            sc_bio_t = StandardScaler().fit(tgt_rep["bio14"])
            Xb_s_full = sc_bio_s.transform(src_rep["bio14"])
            Yb_t_full = sc_bio_t.transform(tgt_rep["bio14"])
            if use_age:
                Xb_s_full = np.hstack([Xb_s_full, age_z])
            m_bio = Ridge(alpha=30.0).fit(Xb_s_full, Yb_t_full)
            m_alp = Ridge(alpha=30.0).fit(Xb_s_full, tgt_rep["post_per_alp_db"])
            Xs_720_full = np.hstack([src_rep["M45_shape"], age_z]) if use_age else src_rep["M45_shape"]
            Ys_720_full = tgt_rep["M45_shape"]
            m_spec = Ridge(alpha=100.0).fit(Xs_720_full, Ys_720_full)
            Xt_spd_full = np.hstack([tan_src, age_z]) if use_age else tan_src
            m_spd = Ridge(alpha=100.0).fit(Xt_spd_full, tan_tgt)

            # Out-of-fold residual estimation inside 3SRC_HC
            res_bio_oof = np.zeros_like(Yb_t_full)
            res_alp_oof = np.zeros(n_hc, dtype=np.float64)
            res_spec_rms_oof = np.zeros(n_hc, dtype=np.float64)
            res_spd_rms_oof = np.zeros(n_hc, dtype=np.float64)
            for va in hc_folds:
                tr = np.setdiff1d(np.arange(n_hc), va)
                sc_bs_f = StandardScaler().fit(src_rep["bio14"][tr])
                sc_bt_f = StandardScaler().fit(tgt_rep["bio14"][tr])
                xb_tr = sc_bs_f.transform(src_rep["bio14"][tr])
                xb_va = sc_bs_f.transform(src_rep["bio14"][va])
                yb_tr = sc_bt_f.transform(tgt_rep["bio14"][tr])
                yb_va = sc_bt_f.transform(tgt_rep["bio14"][va])
                if use_age:
                    am_f = float(np.mean(age_hc[tr]))
                    as_f = max(float(np.std(age_hc[tr])), 1e-6)
                    az_tr = ((age_hc[tr] - am_f) / as_f)[:, None]
                    az_va = ((age_hc[va] - am_f) / as_f)[:, None]
                    xb_tr = np.hstack([xb_tr, az_tr])
                    xb_va = np.hstack([xb_va, az_va])
                mb_f = Ridge(alpha=30.0).fit(xb_tr, yb_tr)
                res_bio_oof[va] = yb_va - mb_f.predict(xb_va)
                ma_f = Ridge(alpha=30.0).fit(xb_tr, tgt_rep["post_per_alp_db"][tr])
                res_alp_oof[va] = tgt_rep["post_per_alp_db"][va] - ma_f.predict(xb_va)

                xs_tr = np.hstack([src_rep["M45_shape"][tr], az_tr]) if use_age else src_rep["M45_shape"][tr]
                xs_va = np.hstack([src_rep["M45_shape"][va], az_va]) if use_age else src_rep["M45_shape"][va]
                ms_f = Ridge(alpha=100.0).fit(xs_tr, Ys_720_full[tr])
                res_spec_rms_oof[va] = np.sqrt(np.mean((Ys_720_full[va] - ms_f.predict(xs_va)) ** 2, axis=1))

                xt_tr = np.hstack([tan_src[tr], az_tr]) if use_age else tan_src[tr]
                xt_va = np.hstack([tan_src[va], az_va]) if use_age else tan_src[va]
                mspd_f = Ridge(alpha=100.0).fit(xt_tr, tan_tgt[tr])
                res_spd_rms_oof[va] = np.sqrt(np.mean((tan_tgt[va] - mspd_f.predict(xt_va)) ** 2, axis=1))

            cov_rb = np.cov(res_bio_oof.T)
            cov_rb = 0.85 * cov_rb + 0.15 * np.diag(np.diag(cov_rb)) + 1e-4 * np.eye(cov_rb.shape[0])
            prec_rb = linalg.inv(cov_rb)
            alp_sd = max(float(np.std(res_alp_oof)), 1e-6)
            spec_mu, spec_sd = float(res_spec_rms_oof.mean()), max(float(res_spec_rms_oof.std()), 1e-6)
            spd_mu, spd_sd = float(res_spd_rms_oof.mean()), max(float(res_spd_rms_oof.std()), 1e-6)

            bundle[tag] = {
                "sc_bio_s": sc_bio_s, "sc_bio_t": sc_bio_t, "m_bio": m_bio, "prec_rb": prec_rb,
                "m_alp": m_alp, "alp_sd": alp_sd,
                "m_spec": m_spec, "spec_mu": spec_mu, "spec_sd": spec_sd,
                "m_spd": m_spd, "spd_mu": spd_mu, "spd_sd": spd_sd,
            }
    return bundle


def _compute_normative_deviation_matrix(
    X_ec: np.ndarray, l_ec: np.ndarray,
    X_eo: np.ndarray, l_eo: np.ndarray,
    age: np.ndarray,
    norm_b: Dict[str, Any],
    use_age: bool = False,
) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """Compute compact 10-dim bidirectional normative deviation scores for a cohort."""
    rep_ec = s48.extract_all_representations(X_ec, l_ec)
    rep_eo = s48.extract_all_representations(X_eo, l_eo)
    tan_ec = rep_ec["spd_tan136"]
    tan_eo = rep_eo["spd_tan136"]

    age_clean = np.where(np.isfinite(age) & (age > 0), age, norm_b["age_mu"])
    age_z = ((age_clean - norm_b["age_mu"]) / norm_b["age_sd"])[:, None]

    cols, names = [], []
    for direction, (src_rep, tgt_rep, tan_src, tan_tgt) in (
        ("EO2EC", (rep_eo, rep_ec, tan_eo, tan_ec)),
        ("EC2EO", (rep_ec, rep_eo, tan_ec, tan_eo)),
    ):
        tag = f"{'EO_to_EC' if direction == 'EO2EC' else 'EC_to_EO'}__{'ageadj' if use_age else 'noage'}"
        mb = norm_b[tag]
        Xb_s = mb["sc_bio_s"].transform(src_rep["bio14"])
        Yb_t = mb["sc_bio_t"].transform(tgt_rep["bio14"])
        if use_age:
            Xb_s = np.hstack([Xb_s, age_z])
        rb = Yb_t - mb["m_bio"].predict(Xb_s)
        d_mahal = np.sqrt(np.maximum(0.0, np.sum((rb @ mb["prec_rb"]) * rb, axis=1)))
        d_alp_signed = (tgt_rep["post_per_alp_db"] - mb["m_alp"].predict(Xb_s)) / mb["alp_sd"]
        d_alp_abs = np.abs(d_alp_signed)

        Xs_720 = np.hstack([src_rep["M45_shape"], age_z]) if use_age else src_rep["M45_shape"]
        r_spec = np.sqrt(np.mean((tgt_rep["M45_shape"] - mb["m_spec"].predict(Xs_720)) ** 2, axis=1))
        d_spec_z = (r_spec - mb["spec_mu"]) / mb["spec_sd"]

        Xt_spd = np.hstack([tan_src, age_z]) if use_age else tan_src
        r_spd = np.sqrt(np.mean((tan_tgt - mb["m_spd"].predict(Xt_spd)) ** 2, axis=1))
        d_spd_z = (r_spd - mb["spd_mu"]) / mb["spd_sd"]

        cols.extend([d_mahal, d_alp_signed, d_alp_abs, d_spec_z, d_spd_z])
        names.extend([
            f"{direction}_bio14_mahal",
            f"{direction}_alpha_signed_z",
            f"{direction}_alpha_abs_z",
            f"{direction}_spec720_rms_z",
            f"{direction}_spd_rms_z",
        ])

    D_mat = np.column_stack(cols)
    # Single-state Welch+SPD baseline matrices
    w_ec = s7.extract_welch_and_morphology(X_ec, l_ec)["feat_165"]
    w_eo = s7.extract_welch_and_morphology(X_eo, l_eo)["feat_165"]
    base_feats = {
        "EC_base": np.hstack([w_ec, tan_ec, age_z]),
        "EO_base": np.hstack([w_eo, tan_eo, age_z]),
    }
    return D_mat, names, base_feats


def _eval_5fold_cv_auroc(
    X_base: np.ndarray, X_extra: Optional[np.ndarray], y: np.ndarray, seed: int, pair_ids: Optional[np.ndarray] = None
) -> np.ndarray:
    """Strict inner-fold-isolated StandardScaler + L2 LogisticRegression OOF probability predictions."""
    folds = _pair_grouped_5folds(y, pair_ids, seed)
    oof = np.zeros(len(y), dtype=np.float64)
    X_all = X_base if X_extra is None else np.hstack([X_base, X_extra])
    for fi, (tr, va) in enumerate(folds):
        best_c, best_auc = 0.1, -1.0
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fi * 13)
        for c_val in (0.01, 0.1, 1.0):
            p_in = np.zeros(len(tr), dtype=np.float64)
            for itr, iva in inner_skf.split(X_all[tr], y[tr]):
                sc_i = StandardScaler().fit(X_all[tr][itr])
                x_itr = np.nan_to_num(sc_i.transform(X_all[tr][itr]))
                x_iva = np.nan_to_num(sc_i.transform(X_all[tr][iva]))
                clf_i = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", random_state=seed)
                clf_i.fit(x_itr, y[tr][itr])
                p_in[iva] = clf_i.predict_proba(x_iva)[:, 1]
            sc_i_auc = float(roc_auc_score(y[tr], p_in))
            if sc_i_auc > best_auc:
                best_auc = sc_i_auc
                best_c = c_val
        sc = StandardScaler().fit(X_all[tr])
        Xtr = np.nan_to_num(sc.transform(X_all[tr]))
        Xva = np.nan_to_num(sc.transform(X_all[va]))
        clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced", random_state=seed + fi)
        clf.fit(Xtr, y[tr])
        oof[va] = clf.predict_proba(Xva)[:, 1]
    return oof


def _paired_boot_delta_auc(
    y: np.ndarray, p_new: np.ndarray, p_old: np.ndarray, n_boot: int, seed: int, pair_ids: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    obs_new = float(roc_auc_score(y, p_new))
    obs_old = float(roc_auc_score(y, p_old))
    obs_d = obs_new - obs_old
    rng = np.random.default_rng(seed)
    ds = np.zeros(n_boot, dtype=np.float64)
    if pair_ids is not None:
        # Pair-clustered bootstrap preserving 1:1 matched case-control design
        uniq_p = np.unique(pair_ids)
        pair_to_idx = [np.flatnonzero(pair_ids == p) for p in uniq_p]
        n_p = len(uniq_p)
        for b in range(n_boot):
            pick = rng.integers(0, n_p, size=n_p)
            bi = np.concatenate([pair_to_idx[j] for j in pick])
            ds[b] = float(roc_auc_score(y[bi], p_new[bi]) - roc_auc_score(y[bi], p_old[bi]))
    else:
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        for b in range(n_boot):
            bi = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
            ds[b] = float(roc_auc_score(y[bi], p_new[bi]) - roc_auc_score(y[bi], p_old[bi]))
    p_val = min(1.0, (2.0 * min(np.sum(ds <= 0), np.sum(ds >= 0)) + 1.0) / (n_boot + 1.0))
    return {
        "auc_base": round(obs_old, 4),
        "auc_plus_dev": round(obs_new, 4),
        "delta_auc": round(obs_d, 4),
        "ci95": [round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)],
        "p": round(float(p_val), 4),
    }


def run_p11_normative_deviation_probe(
    d4: Any, z5: Any, za: Any, ok_dev: np.ndarray, smoke: bool = False
) -> Dict[str, Any]:
    print("\n=== [BLOCK 3 / P1-1] Healthy-Only Normative State-Transition Deviation Exploratory Probe ===", flush=True)
    co4 = d4["cohort_code"].astype(str)
    lbl4 = z5["dev4_label_code"].astype(str)
    m_hc_3src = ok_dev & np.isin(co4, ["dortmund", "ds007987", "lemon"]) & (lbl4 == "HC")
    idx_hc = np.flatnonzero(m_hc_3src)[:150] if smoke else np.flatnonzero(m_hc_3src)
    assert np.all(co4[idx_hc] != "tdbrain"), "TDBRAIN leaked into normative healthy fit!"
    print(f"  [P1-1] Fitting strictly healthy external normative transition model on 3SRC_HC (n={len(idx_hc)})...", flush=True)

    norm_b = _fit_normative_healthy_models(
        s24.apply_car(d4["X_ec_sub8"][idx_hc].astype(np.float32), d4["len_ec_sub8"][idx_hc].astype(int)),
        d4["len_ec_sub8"][idx_hc].astype(int),
        s24.apply_car(d4["X_eo_sub8"][idx_hc].astype(np.float32), d4["len_eo_sub8"][idx_hc].astype(int)),
        d4["len_eo_sub8"][idx_hc].astype(int),
        d4["age"][idx_hc].astype(np.float64),
    )

    # Assemble 4 clinical cohorts: PD (49), SCZ (97), 1:1 Age-Matched MDD (314), 1:1 Adult Age-Matched ADHD (218)
    cohorts_clin: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}

    # PD (EXT5 ds003490)
    m_pd = z5["cohort_code"].astype(str) == "ds003490"
    y_pd = (z5["label_code"][m_pd].astype(str) == "PARKINSON").astype(int)
    assert int(y_pd.sum()) == 25 and int((1 - y_pd).sum()) == 24, f"Unexpected PD label counts: {np.unique(z5['label_code'][m_pd], return_counts=True)}"
    cohorts_clin["PD_ds003490"] = (
        s24.apply_car(z5["X_ec_sub8"][m_pd].astype(np.float32), z5["len_ec_sub8"][m_pd].astype(int)),
        z5["len_ec_sub8"][m_pd].astype(int),
        s24.apply_car(z5["X_eo_sub8"][m_pd].astype(np.float32), z5["len_eo_sub8"][m_pd].astype(int)),
        z5["len_eo_sub8"][m_pd].astype(int),
        y_pd,
        z5["age"][m_pd].astype(np.float64),
        None,
    )

    # SCZ (ASEEG)
    y_scz = (za["label_code"].astype(str) == "SCZ").astype(int)
    cohorts_clin["SCZ_ASEEG"] = (
        s24.apply_car(za["X_ec_sub8"].astype(np.float32), za["len_ec_sub8"].astype(int)),
        za["len_ec_sub8"].astype(int),
        s24.apply_car(za["X_eo_sub8"].astype(np.float32), za["len_eo_sub8"].astype(int)),
        za["len_eo_sub8"].astype(int),
        y_scz,
        za["age"].astype(np.float64),
        None,
    )

    # 1:1 Age-Matched MDD & Adult (>=18y) ADHD with preserved pair_ids
    for cname, pos_lbl, min_a in (("MDD_AgeMatched_1to1", "MDD", None), ("ADHD_AdultAgeMatched_1to1", "ADHD", 18.0)):
        m_td = (co4 == "tdbrain") & np.isin(lbl4, [pos_lbl, "HC"])
        x_ec_t = d4["X_ec_sub8"][m_td].astype(np.float32)
        l_ec_t = d4["len_ec_sub8"][m_td].astype(int)
        x_eo_t = d4["X_eo_sub8"][m_td].astype(np.float32)
        l_eo_t = d4["len_eo_sub8"][m_td].astype(int)
        y_t = (lbl4[m_td] == pos_lbl).astype(int)
        age_t = d4["age"][m_td].astype(np.float64)
        usable = np.array([s32.qc_valid_subject(x_ec_t[i], l_ec_t[i], x_eo_t[i], l_eo_t[i]) for i in range(len(y_t))])
        k_ev = 2 * (np.minimum(l_ec_t, l_eo_t) // 2)
        keep0 = usable & (k_ev >= 4)
        x_ec_t, l_ec_t, x_eo_t, l_eo_t, y_t, age_t = (
            x_ec_t[keep0], l_ec_t[keep0], x_eo_t[keep0], l_eo_t[keep0], y_t[keep0], age_t[keep0]
        )
        idx_m, pids_m = _greedy_age_match_1to1_pairs(y_t, age_t, caliper_yr=2.5, min_age=min_a)
        cohorts_clin[cname] = (
            s24.apply_car(x_ec_t[idx_m], l_ec_t[idx_m]),
            l_ec_t[idx_m],
            s24.apply_car(x_eo_t[idx_m], l_eo_t[idx_m]),
            l_eo_t[idx_m],
            y_t[idx_m],
            age_t[idx_m],
            pids_m,
        )

    n_boot = 200 if smoke else 2000
    probe_out: Dict[str, Any] = {"normative_hc_n": int(len(idx_hc)), "oof_normative_scaling": True, "cohorts": {}}
    p_collect: List[Tuple[str, str, str, float]] = []

    for ci, (cname, (xec, lec, xeo, leo, yc, agec, pair_c)) in enumerate(cohorts_clin.items()):
        c_res: Dict[str, Any] = {
            "n": int(len(yc)),
            "n_cases": int(yc.sum()),
            "n_controls": int((1 - yc).sum()),
            "pair_clustered": bool(pair_c is not None),
            "age_case_mean": round(float(np.nanmean(agec[yc == 1])), 2) if np.isfinite(agec[yc == 1]).any() else None,
            "age_hc_mean": round(float(np.nanmean(agec[yc == 0])), 2) if np.isfinite(agec[yc == 0]).any() else None,
        }
        for mode_name, use_age in (("unadjusted_norm", False), ("age_adjusted_norm", True)):
            D_mat, d_names, base_f = _compute_normative_deviation_matrix(xec, lec, xeo, leo, agec, norm_b, use_age=use_age)
            univar = {}
            for j, dn in enumerate(d_names):
                auc_raw = float(roc_auc_score(yc, D_mat[:, j]))
                if pair_c is not None:
                    # Matched-pair Wilcoxon signed-rank test (index 0,2,4... are cases; 1,3,5... are matched controls)
                    _, p_stat = stats.wilcoxon(D_mat[0::2, j] - D_mat[1::2, j], alternative="two-sided")
                    stat_kind = "wilcoxon_paired_p"
                else:
                    _, p_stat = stats.mannwhitneyu(D_mat[yc == 1, j], D_mat[yc == 0, j], alternative="two-sided")
                    stat_kind = "mw_p"
                univar[dn] = {
                    "auc_higher_in_case": round(auc_raw, 4),
                    "case_mean": round(float(D_mat[yc == 1, j].mean()), 3),
                    "hc_mean": round(float(D_mat[yc == 0, j].mean()), 3),
                    stat_kind: float(f"{p_stat:.4e}"),
                }
            # Multivariate 10D deviation-only 5-fold CV AUROC
            p_dev_only = _eval_5fold_cv_auroc(D_mat, None, yc, seed=SEED + ci * 100 + (50 if use_age else 0), pair_ids=pair_c)
            auc_dev_only = round(float(roc_auc_score(yc, p_dev_only)), 4)

            # Incremental over EC_base and EO_base
            p_ec_base = _eval_5fold_cv_auroc(base_f["EC_base"], None, yc, seed=SEED + ci * 100 + 1, pair_ids=pair_c)
            p_ec_plus = _eval_5fold_cv_auroc(base_f["EC_base"], D_mat, yc, seed=SEED + ci * 100 + 1, pair_ids=pair_c)
            inc_ec = _paired_boot_delta_auc(yc, p_ec_plus, p_ec_base, n_boot=n_boot, seed=SEED + ci * 100 + 2, pair_ids=pair_c)

            p_eo_base = _eval_5fold_cv_auroc(base_f["EO_base"], None, yc, seed=SEED + ci * 100 + 3, pair_ids=pair_c)
            p_eo_plus = _eval_5fold_cv_auroc(base_f["EO_base"], D_mat, yc, seed=SEED + ci * 100 + 3, pair_ids=pair_c)
            inc_eo = _paired_boot_delta_auc(yc, p_eo_plus, p_eo_base, n_boot=n_boot, seed=SEED + ci * 100 + 4, pair_ids=pair_c)

            p_ec_pfuse = 0.75 * p_ec_base + 0.25 * p_dev_only
            p_eo_pfuse = 0.75 * p_eo_base + 0.25 * p_dev_only
            inc_ec_pf = _paired_boot_delta_auc(yc, p_ec_pfuse, p_ec_base, n_boot=n_boot, seed=SEED + ci * 100 + 5, pair_ids=pair_c)
            inc_eo_pf = _paired_boot_delta_auc(yc, p_eo_pfuse, p_eo_base, n_boot=n_boot, seed=SEED + ci * 100 + 6, pair_ids=pair_c)

            c_res[mode_name] = {
                "dev10d_standalone_5fold_auroc": auc_dev_only,
                "univariate_deviations": univar,
                "concat_over_EC_plus_Age": inc_ec,
                "concat_over_EO_plus_Age": inc_eo,
                "probfuse_over_EC_plus_Age": inc_ec_pf,
                "probfuse_over_EO_plus_Age": inc_eo_pf,
            }
            if mode_name == "age_adjusted_norm":
                p_collect.append((cname, "probfuse_over_EC_plus_Age", mode_name, inc_ec_pf["p"]))
                p_collect.append((cname, "probfuse_over_EO_plus_Age", mode_name, inc_eo_pf["p"]))
        probe_out["cohorts"][cname] = c_res
        aa = c_res["age_adjusted_norm"]
        print(
            f"  [P1-1 {cname:21s} n={len(yc):3d}] Dev10D_alone={aa['dev10d_standalone_5fold_auroc']:.4f} | "
            f"ProbFuse +EC: {aa['probfuse_over_EC_plus_Age']['auc_base']:.4f}->{aa['probfuse_over_EC_plus_Age']['auc_plus_dev']:.4f} (d={aa['probfuse_over_EC_plus_Age']['delta_auc']:+.4f}, p={aa['probfuse_over_EC_plus_Age']['p']:.4f}) | "
            f"+EO: {aa['probfuse_over_EO_plus_Age']['auc_base']:.4f}->{aa['probfuse_over_EO_plus_Age']['auc_plus_dev']:.4f} (d={aa['probfuse_over_EO_plus_Age']['delta_auc']:+.4f}, p={aa['probfuse_over_EO_plus_Age']['p']:.4f})",
            flush=True,
        )

    # Apply BH-FDR across the 8 primary age-adjusted incremental tests (4 cohorts x 2 base states)
    q_vals = _bh_fdr([x[3] for x in p_collect])
    for (cname, key_t, mode_name, _), qv in zip(p_collect, q_vals):
        probe_out["cohorts"][cname][mode_name][key_t]["q_bh8"] = qv

    return probe_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    device = torch.device("cpu")
    print(f"=== Step 49 (P0-1 + P0-3A + P1-1) | device={device} | smoke={args.smoke} | workers={args.workers} ===", flush=True)

    router_path = CKPT_V4_DIR / "pathology_safe_router_dev4_locked.pt"
    v3_path = CKPT_V3_DIR / "waveedit_v3_dev4_locked.pt"
    v4_path = CKPT_V4_DIR / "waveedit_v4_dev4_locked.pt"

    sha_start = {
        "router_m4": _sha256_file(router_path),
        "v3_dev4": _sha256_file(v3_path),
        "v4_dev4": _sha256_file(v4_path),
    }

    router_ckpt = torch.load(router_path, map_location="cpu", weights_only=False)
    b_v3 = s24e.load_waveedit_v3_checkpoint(v3_path, device)
    b_v4 = s42.load_waveedit_v4_checkpoint(v4_path, device)
    ok_dev = np.asarray(b_v4["ok_mask"], dtype=bool)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    z5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    za = np.load(RES_DIR / "waveform_aseeg_sub8ep.npz", allow_pickle=True)

    # Hard Subject-ID Alignment & Uniqueness Assertions (Gate-1 Audit Remediation)
    assert np.array_equal(d4["anon_person_id"], z5["dev4_anon_person_id"]), "DEV4 vs EXT5 dev4_anon_person_id mismatch!"
    assert np.array_equal(d4["cohort_code"], z5["dev4_cohort_code"]), "DEV4 vs EXT5 dev4_cohort_code mismatch!"
    assert len(np.unique(d4["anon_person_id"])) == len(d4["anon_person_id"]), "Duplicate person IDs in DEV4!"
    assert len(np.unique(z5["anon_person_id"])) == len(z5["anon_person_id"]), "Duplicate person IDs in EXT5!"
    assert len(np.unique(za["anon_person_id"])) == len(za["anon_person_id"]), "Duplicate person IDs in ASEEG!"
    assert len(ok_dev) == len(d4["anon_person_id"]), "ok_mask length mismatch with DEV4!"

    res_p01 = run_p01_m4_decoupling_and_dropout(router_ckpt, smoke=args.smoke, workers=args.workers)
    res_p03a = run_p03_linphys_and_overdamped_triage(d4, z5, ok_dev, b_v3, b_v4, device=device, smoke=args.smoke)
    res_p11 = run_p11_normative_deviation_probe(d4, z5, za, ok_dev, smoke=args.smoke)

    sha_end = {
        "router_m4": _sha256_file(router_path),
        "v3_dev4": _sha256_file(v3_path),
        "v4_dev4": _sha256_file(v4_path),
    }
    assert sha_start == sha_end, "Locked checkpoint hash mutated!"

    payload = {
        "meta": {
            "step": "step49_p01_p03_p11_mechanistic_clinical_audit",
            "date": "2026-12-13",
            "smoke": bool(args.smoke),
            "device": str(device),
            "elapsed_sec": round(time.time() - t0, 2),
            "checkpoints_sha16": {k: v[:16] for k, v in sha_start.items()},
            "checkpoints_untouched": True,
        },
        "block1_p01_m4_decoupling_and_dropout": res_p01,
        "block2_p03a_linphys_waveforms_and_overdamped_triage": res_p03a,
        "block3_p11_normative_deviation_probe": res_p11,
    }
    out_p = OUT_SMOKE_JSON if args.smoke else OUT_JSON
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\n[PASS] Wrote {out_p} in {payload['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
