#!/usr/bin/env python3
"""
Step 32 (Exp M1): Cross-Disease & Lifespan EO <-> EC Neurophysiological Reactivity Atlas.

Quantifies paired within-subject eyes-open (EO) vs eyes-closed (EC) reactivity across:
  - Lifespan Healthy Controls (<18, 18-29, 30-49, 50-64, >=65 yr)
  - TDBRAIN clinical cohorts (HC, ADHD, MDD, OCD, INSOMNIA, SMC, PARKINSON)
  - Zero-exposure EXT5 older-adult Parkinson's cohort (ds003490 HC vs PD MED_OFF)
  - Optional ASEEG schizophrenia cohort (51 SCZ vs 50 HC) when preprocessed npz is present

Six neurophysiological dimensions (matched valid epochs, QC mask 0.5-100 uV, CAR, 200 Hz):
  1. Periodic occipital alpha peak height (dB above Siegel-fitted aperiodic 1/f) & reactivity (EC - EO)
  2. Berger alpha blocking ratio ((EC - EO) / EC, %) for overall (8-13 Hz), low (8-10 Hz), high (10-13 Hz)
  3. Posterior aperiodic 1/f exponent & offset (2-6.5 U 15-40 Hz) and EO - EC slope shift
  4. Individual alpha peak frequency (IAPF, 6-14 Hz periodic peak) state shift & EC-EO correlation
  5. Occipital-to-frontal alpha gradient (dB) and exact trace-normalized Riemannian AIRM covariance shift
  6. Frontal ocular transient index (Fp1/Fp2 0.5-8 Hz excess kurtosis)

Also runs age-controlled OLS regressions (reactivity ~ is_disease + age) to separate
true disease reactivity blunting from healthy aging.

Pure CPU, read-only on caches, zero edits to frozen weights or spec/decisions.md.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
from scipy import linalg, signal, stats

RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_JSON = RES_DIR / "step32_cross_disease_eo_ec_reactivity_atlas.json"
OUT_NPZ = RES_DIR / "step32_subject_level_reactivity.npz"

CH16 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8"]
IDX_O = [CH16.index("O1"), CH16.index("O2")]
IDX_P = [CH16.index("P3"), CH16.index("P4")]
IDX_POST = IDX_O + IDX_P
IDX_FP = [CH16.index("Fp1"), CH16.index("Fp2")]
IDX_F = [CH16.index("F3"), CH16.index("F4")]
IDX_FRONT = IDX_FP + IDX_F

FS = 200.0
FREQS = np.fft.rfftfreq(400, d=1.0 / FS)  # 0.5 Hz resolution
M_APER = ((FREQS >= 2.0) & (FREQS <= 6.5)) | ((FREQS >= 15.0) & (FREQS <= 40.0))
M_ALP = (FREQS >= 8.0) & (FREQS <= 13.0)
M_ALP_LO = (FREQS >= 8.0) & (FREQS <= 10.0)
M_ALP_HI = (FREQS >= 10.0) & (FREQS <= 13.0)
M_IAPF = (FREQS >= 6.0) & (FREQS <= 14.0)
M_BB = (FREQS >= 2.0) & (FREQS <= 40.0)
M_THETA = (FREQS >= 4.0) & (FREQS <= 8.0)
M_BETA = (FREQS >= 13.0) & (FREQS <= 30.0)

LOG_F_APER = np.log10(FREQS[M_APER])
LOG_F_ALP = np.log10(FREQS[M_ALP])
LOG_F_IAPF = np.log10(FREQS[M_IAPF])
SOS_LOW = signal.butter(4, [0.5, 8.0], btype="band", fs=FS, output="sos")


def qc_valid_subject(x_ec: np.ndarray, l_ec: int, x_eo: np.ndarray, l_eo: int) -> bool:
    L = min(int(l_ec), int(l_eo))
    if L <= 0:
        return False
    for arr in (x_ec[:L], x_eo[:L]):
        ep = arr.astype(np.float64)
        ep = ep - ep.mean(axis=1, keepdims=True)
        sd = np.std(ep, axis=(0, 2))
        if np.any(~np.isfinite(sd)) or np.min(sd) < 0.5 or np.max(sd) > 100.0:
            return False
    return True


def _fit_aperiodic(psd_1d: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (exponent, offset, periodic_alpha_peak_dB, iapf_hz)."""
    log_p = np.log10(np.maximum(psd_1d, 1e-12))
    res = stats.siegelslopes(log_p[M_APER], LOG_F_APER)
    slope, intercept = float(res.slope), float(res.intercept)
    aper_alp = intercept + slope * LOG_F_ALP
    peak_alp_db = float(np.max(10.0 * (log_p[M_ALP] - aper_alp)))

    aper_iapf = intercept + slope * LOG_F_IAPF
    resid_iapf = 10.0 * (log_p[M_IAPF] - aper_iapf)
    iapf_hz = float(FREQS[M_IAPF][int(np.argmax(resid_iapf))])
    return -slope, intercept, peak_alp_db, iapf_hz


def _cov_trace_norm(ep: np.ndarray) -> np.ndarray:
    """Compute trace-normalized 16x16 SPD covariance across (L, 16, 800)."""
    L, C, T = ep.shape
    X = ep.transpose(1, 0, 2).reshape(C, L * T)
    X = X - X.mean(axis=1, keepdims=True)
    cov = (X @ X.T) / max(X.shape[1] - 1, 1)
    tr = float(np.trace(cov))
    if tr <= 1e-12 or not np.isfinite(tr):
        return np.eye(C, dtype=np.float64) / C
    cov = cov / tr
    # Small ridge for strict SPD conditioning (16 channels after CAR has rank 15 -> regularize 1e-3 * I/C)
    cov = 0.99 * cov + 0.01 * (np.eye(C, dtype=np.float64) / C)
    return cov


def _airm_dist(A: np.ndarray, B: np.ndarray) -> float:
    """Exact Riemannian affine-invariant metric distance between SPD matrices A and B."""
    eigvals_a, eigvecs_a = linalg.eigh(A)
    eigvals_a = np.maximum(eigvals_a, 1e-10)
    inv_sqrt_a = (eigvecs_a / np.sqrt(eigvals_a)) @ eigvecs_a.T
    M = inv_sqrt_a @ B @ inv_sqrt_a
    M = 0.5 * (M + M.T)
    w = np.maximum(linalg.eigvalsh(M), 1e-10)
    return float(np.sqrt(np.sum(np.log(w) ** 2)))


def extract_subject_metrics(x_ec: np.ndarray, x_eo: np.ndarray, L: int) -> Dict[str, float]:
    ep_ec = x_ec[:L].astype(np.float64)
    ep_eo = x_eo[:L].astype(np.float64)
    ep_ec = ep_ec - ep_ec.mean(axis=1, keepdims=True)
    ep_eo = ep_eo - ep_eo.mean(axis=1, keepdims=True)

    _, psd_ec_ep = signal.welch(ep_ec, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
    _, psd_eo_ep = signal.welch(ep_eo, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)
    psd_ec = psd_ec_ep.mean(axis=0)  # (16, F)
    psd_eo = psd_eo_ep.mean(axis=0)

    # Occipital (O1/O2) & Posterior (O1/O2/P3/P4)
    occ_ec, occ_eo = psd_ec[IDX_O].mean(axis=0), psd_eo[IDX_O].mean(axis=0)
    post_ec, post_eo = psd_ec[IDX_POST].mean(axis=0), psd_eo[IDX_POST].mean(axis=0)

    exp_ec, off_ec, _, _ = _fit_aperiodic(post_ec)
    exp_eo, off_eo, _, _ = _fit_aperiodic(post_eo)
    _, _, pk_occ_ec, iapf_ec = _fit_aperiodic(occ_ec)
    _, _, pk_occ_eo, iapf_eo = _fit_aperiodic(occ_eo)

    # Relative alpha & Berger ratio (EC - EO) / EC
    def _rel(psd_1d, mask):
        return float(np.sum(psd_1d[mask]) / max(np.sum(psd_1d[M_BB]), 1e-12))

    rel_a_ec, rel_a_eo = _rel(occ_ec, M_ALP), _rel(occ_eo, M_ALP)
    rel_alo_ec, rel_alo_eo = _rel(occ_ec, M_ALP_LO), _rel(occ_eo, M_ALP_LO)
    rel_ahi_ec, rel_ahi_eo = _rel(occ_ec, M_ALP_HI), _rel(occ_eo, M_ALP_HI)

    # Log-power Berger ratio (dB) and fractional suppression (%)
    a_abs_ec = float(np.mean(occ_ec[M_ALP]))
    a_abs_eo = float(np.mean(occ_eo[M_ALP]))
    berger_pct = 100.0 * (a_abs_ec - a_abs_eo) / max(a_abs_ec, 1e-12)
    berger_lo_pct = 100.0 * (float(np.mean(occ_ec[M_ALP_LO])) - float(np.mean(occ_eo[M_ALP_LO]))) / max(float(np.mean(occ_ec[M_ALP_LO])), 1e-12)
    berger_hi_pct = 100.0 * (float(np.mean(occ_ec[M_ALP_HI])) - float(np.mean(occ_eo[M_ALP_HI]))) / max(float(np.mean(occ_ec[M_ALP_HI])), 1e-12)
    alpha_react_db = 10.0 * float(np.log10(max(a_abs_ec, 1e-12)) - np.log10(max(a_abs_eo, 1e-12)))

    # Theta / Beta ratio (frontal + central F3/F4/C3/C4)
    fc_idx = [CH16.index("F3"), CH16.index("F4"), CH16.index("C3"), CH16.index("C4")]
    tbr_ec = float(np.mean(psd_ec[fc_idx][:, M_THETA]) / max(np.mean(psd_ec[fc_idx][:, M_BETA]), 1e-12))
    tbr_eo = float(np.mean(psd_eo[fc_idx][:, M_THETA]) / max(np.mean(psd_eo[fc_idx][:, M_BETA]), 1e-12))

    # Occipital-to-frontal alpha gradient (dB)
    grad_ec = 10.0 * float(
        np.mean(np.log10(np.maximum(psd_ec[IDX_O][:, M_ALP].mean(axis=-1), 1e-12)))
        - np.mean(np.log10(np.maximum(psd_ec[IDX_FRONT][:, M_ALP].mean(axis=-1), 1e-12)))
    )
    grad_eo = 10.0 * float(
        np.mean(np.log10(np.maximum(psd_eo[IDX_O][:, M_ALP].mean(axis=-1), 1e-12)))
        - np.mean(np.log10(np.maximum(psd_eo[IDX_FRONT][:, M_ALP].mean(axis=-1), 1e-12)))
    )

    # Trace-normalized Riemannian AIRM covariance distance between EC and EO
    cov_ec = _cov_trace_norm(ep_ec)
    cov_eo = _cov_trace_norm(ep_eo)
    airm_ec_eo = _airm_dist(cov_ec, cov_eo)

    # Frontal ocular low-frequency excess kurtosis (Fp1/Fp2, 0.5-8 Hz)
    x_fp_ec = signal.sosfiltfilt(SOS_LOW, ep_ec[:, IDX_FP, :], axis=-1)
    x_fp_eo = signal.sosfiltfilt(SOS_LOW, ep_eo[:, IDX_FP, :], axis=-1)
    kurt_ec = float(np.median([stats.kurtosis(x_fp_ec[e, c], fisher=True) for e in range(L) for c in range(2)]))
    kurt_eo = float(np.median([stats.kurtosis(x_fp_eo[e, c], fisher=True) for e in range(L) for c in range(2)]))

    return {
        "per_alp_ec_db": pk_occ_ec,
        "per_alp_eo_db": pk_occ_eo,
        "per_alp_react_db": pk_occ_ec - pk_occ_eo,
        "alpha_react_db": alpha_react_db,
        "berger_pct": berger_pct,
        "berger_lo_pct": berger_lo_pct,
        "berger_hi_pct": berger_hi_pct,
        "rel_alp_ec": rel_a_ec,
        "rel_alp_eo": rel_a_eo,
        "rel_alp_react": rel_a_ec - rel_a_eo,
        "aper_exp_ec": exp_ec,
        "aper_exp_eo": exp_eo,
        "aper_exp_shift_eo_minus_ec": exp_eo - exp_ec,
        "aper_off_ec": off_ec,
        "aper_off_eo": off_eo,
        "iapf_ec_hz": iapf_ec,
        "iapf_eo_hz": iapf_eo,
        "iapf_abs_shift_hz": abs(iapf_ec - iapf_eo),
        "tbr_ec": tbr_ec,
        "tbr_eo": tbr_eo,
        "tbr_shift_eo_minus_ec": tbr_eo - tbr_ec,
        "grad_ec_db": grad_ec,
        "grad_eo_db": grad_eo,
        "grad_react_db": grad_ec - grad_eo,
        "airm_ec_eo": airm_ec_eo,
        "fp_kurt_ec": kurt_ec,
        "fp_kurt_eo": kurt_eo,
        "fp_kurt_surge_eo_minus_ec": kurt_eo - kurt_ec,
    }


def summarize_group(rows: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"name": name, "n": 0}
    ages = np.array([r["age"] for r in rows], dtype=np.float64)
    out: Dict[str, Any] = {
        "name": name,
        "n": n,
        "age_mean": round(float(np.nanmean(ages)), 1) if np.any(np.isfinite(ages)) else None,
        "age_sd": round(float(np.nanstd(ages)), 1) if np.any(np.isfinite(ages)) else None,
    }
    keys = [
        "per_alp_ec_db", "per_alp_eo_db", "per_alp_react_db",
        "alpha_react_db", "berger_pct", "berger_lo_pct", "berger_hi_pct",
        "rel_alp_react", "aper_exp_ec", "aper_exp_eo", "aper_exp_shift_eo_minus_ec",
        "iapf_ec_hz", "iapf_eo_hz", "iapf_abs_shift_hz",
        "grad_ec_db", "grad_react_db", "airm_ec_eo", "fp_kurt_surge_eo_minus_ec",
    ]
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(vals)), 3),
            "median": round(float(np.median(vals)), 3),
            "sd": round(float(np.std(vals, ddof=1)) if n > 1 else 0.0, 3),
        }
    # Paired Cohen's d (EC - EO) for key state-sensitivity metrics (directly comparable to Park et al. 2026!)
    def _cohen_d_paired(k_ec, k_eo):
        diff = np.array([r[k_ec] - r[k_eo] for r in rows], dtype=np.float64)
        sd = float(np.std(diff, ddof=1)) if n > 1 else 1e-9
        return round(float(np.mean(diff) / max(sd, 1e-9)), 3)

    out["paired_cohen_d"] = {
        "periodic_alpha_peak_ec_vs_eo": _cohen_d_paired("per_alp_ec_db", "per_alp_eo_db"),
        "rel_alpha_power_ec_vs_eo": _cohen_d_paired("rel_alp_ec", "rel_alp_eo"),
        "aperiodic_exp_ec_vs_eo": _cohen_d_paired("aper_exp_ec", "aper_exp_eo"),
        "iapf_ec_vs_eo": _cohen_d_paired("iapf_ec_hz", "iapf_eo_hz"),
        "tbr_ec_vs_eo": _cohen_d_paired("tbr_ec", "tbr_eo"),
        "occ_front_grad_ec_vs_eo": _cohen_d_paired("grad_ec_db", "grad_eo_db"),
    }
    ec_iapf = np.array([r["iapf_ec_hz"] for r in rows], dtype=np.float64)
    eo_iapf = np.array([r["iapf_eo_hz"] for r in rows], dtype=np.float64)
    out["iapf_ec_eo_r"] = round(float(stats.pearsonr(ec_iapf, eo_iapf)[0]), 3) if n >= 5 and np.std(ec_iapf) > 0 and np.std(eo_iapf) > 0 else None
    return out


def age_adjusted_contrast(grp_rows: List[Dict[str, Any]], ref_rows: List[Dict[str, Any]], metric: str) -> Dict[str, Any]:
    """OLS: metric ~ is_case + age when individual ages exist; falls back to Welch t / MWU / Cohen's d when ages are NaN."""
    y_c_all = np.array([r[metric] for r in grp_rows], dtype=np.float64)
    y_r_all = np.array([r[metric] for r in ref_rows], dtype=np.float64)
    y_c_all = y_c_all[np.isfinite(y_c_all)]
    y_r_all = y_r_all[np.isfinite(y_r_all)]
    if len(y_c_all) < 5 or len(y_r_all) < 5:
        return {"n_case": int(len(y_c_all)), "n_ref": int(len(y_r_all)), "age_adj_beta": None}
    t_welch, p_welch = stats.ttest_ind(y_c_all, y_r_all, equal_var=False)
    _, p_mwu = stats.mannwhitneyu(y_c_all, y_r_all, alternative="two-sided")
    pooled_sd = float(np.sqrt(((len(y_c_all) - 1) * np.var(y_c_all, ddof=1) + (len(y_r_all) - 1) * np.var(y_r_all, ddof=1)) / max(len(y_c_all) + len(y_r_all) - 2, 1)))
    cohen_d = float((np.mean(y_c_all) - np.mean(y_r_all)) / max(pooled_sd, 1e-9))

    y = np.array([r[metric] for r in grp_rows] + [r[metric] for r in ref_rows], dtype=np.float64)
    is_case = np.array([1.0] * len(grp_rows) + [0.0] * len(ref_rows), dtype=np.float64)
    age = np.array([r["age"] for r in grp_rows] + [r["age"] for r in ref_rows], dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(age)
    out = {
        "n_case": int(len(y_c_all)),
        "n_ref": int(len(y_r_all)),
        "mean_case": round(float(np.mean(y_c_all)), 3),
        "mean_ref": round(float(np.mean(y_r_all)), 3),
        "raw_diff": round(float(np.mean(y_c_all) - np.mean(y_r_all)), 3),
        "cohen_d": round(cohen_d, 3),
        "welch_t": round(float(t_welch), 3),
        "welch_p": float(f"{p_welch:.3e}"),
        "mwu_p": float(f"{p_mwu:.3e}"),
        "age_adjusted": False,
        "age_adj_beta": None,
        "age_adj_se": None,
        "age_adj_t": None,
        "age_adj_p": None,
    }
    if int(np.sum(valid & (is_case == 1))) >= 5 and int(np.sum(valid & (is_case == 0))) >= 5:
        yv, cv, av = y[valid], is_case[valid], age[valid]
        age_c = (av - np.mean(av)) / max(np.std(av), 1e-6)
        X = np.column_stack([np.ones_like(yv), cv, age_c])
        beta, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ beta
        dof = len(yv) - X.shape[1]
        s2 = float(np.sum(resid ** 2) / max(dof, 1))
        cov_b = s2 * np.linalg.inv(X.T @ X)
        se_case = float(np.sqrt(max(cov_b[1, 1], 1e-12)))
        t_val = float(beta[1] / se_case)
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=dof))
        out.update({
            "age_adjusted": True,
            "age_adj_beta": round(float(beta[1]), 3),
            "age_adj_se": round(se_case, 3),
            "age_adj_t": round(t_val, 3),
            "age_adj_p": float(f"{p_val:.3e}"),
        })
    return out


def main():
    t0 = time.time()
    z4 = np.load(RES_DIR / "waveform_4cohort_sub8ep.npz", allow_pickle=True)
    z5 = np.load(RES_DIR / "waveform_5ext_sub8ep.npz", allow_pickle=True)

    records: List[Dict[str, Any]] = []

    # 1. DEV4 (N=2,142 -> QC-filtered)
    c4 = z4["cohort_code"].astype(str)
    l4 = z5["dev4_label_code"].astype(str)
    age4 = z4["age"].astype(np.float64)
    Xec4, Xeo4 = z4["X_ec_sub8"], z4["X_eo_sub8"]
    lec4, leo4 = z4["len_ec_sub8"], z4["len_eo_sub8"]

    n_skip4 = 0
    for i in range(len(c4)):
        if not qc_valid_subject(Xec4[i], lec4[i], Xeo4[i], leo4[i]):
            n_skip4 += 1
            continue
        L = min(int(lec4[i]), int(leo4[i]))
        m = extract_subject_metrics(Xec4[i], Xeo4[i], L)
        m.update({"pool": "DEV4", "cohort": str(c4[i]), "label": str(l4[i]), "age": float(age4[i])})
        records.append(m)

    # 2. EXT5 (N=260)
    c5 = z5["cohort_code"].astype(str)
    l5 = z5["label_code"].astype(str)
    age5 = z5["age"].astype(np.float64)
    Xec5, Xeo5 = z5["X_ec_sub8"], z5["X_eo_sub8"]
    lec5, leo5 = z5["len_ec_sub8"], z5["len_eo_sub8"]

    n_skip5 = 0
    for i in range(len(c5)):
        if not qc_valid_subject(Xec5[i], lec5[i], Xeo5[i], leo5[i]):
            n_skip5 += 1
            continue
        L = min(int(lec5[i]), int(leo5[i]))
        m = extract_subject_metrics(Xec5[i], Xeo5[i], L)
        m.update({"pool": "EXT5", "cohort": str(c5[i]), "label": str(l5[i]), "age": float(age5[i])})
        records.append(m)

    # 3. Optional ASEEG (if already preprocessed into results/waveform_aseeg_sub8ep.npz)
    aseeg_npz = RES_DIR / "waveform_aseeg_sub8ep.npz"
    if aseeg_npz.exists():
        za = np.load(aseeg_npz, allow_pickle=True)
        la = za["label_code"].astype(str)
        agea = za["age"].astype(np.float64)
        Xeca, Xeoa = za["X_ec_sub8"], za["X_eo_sub8"]
        leca, leoa = za["len_ec_sub8"], za["len_eo_sub8"]
        for i in range(len(la)):
            if not qc_valid_subject(Xeca[i], leca[i], Xeoa[i], leoa[i]):
                continue
            L = min(int(leca[i]), int(leoa[i]))
            m = extract_subject_metrics(Xeca[i], Xeoa[i], L)
            m.update({"pool": "ASEEG", "cohort": "aseeg", "label": str(la[i]), "age": float(agea[i])})
            records.append(m)

    print(f"EXTRACTED {len(records)} QC-valid paired subjects (skipped DEV4={n_skip4}, EXT5={n_skip5}) in {time.time()-t0:.1f}s")

    # Group definitions
    hc_all = [r for r in records if r["label"] == "HC" and np.isfinite(r["age"])]
    groups = {
        "HC_age_lt18": [r for r in hc_all if r["age"] < 18],
        "HC_age_18_29": [r for r in hc_all if 18 <= r["age"] < 30],
        "HC_age_30_49": [r for r in hc_all if 30 <= r["age"] < 50],
        "HC_age_50_64": [r for r in hc_all if 50 <= r["age"] < 65],
        "HC_age_ge65": [r for r in hc_all if r["age"] >= 65],
        "TDBRAIN_HC": [r for r in records if r["cohort"] == "tdbrain" and r["label"] == "HC"],
        "TDBRAIN_ADHD": [r for r in records if r["cohort"] == "tdbrain" and r["label"] == "ADHD"],
        "TDBRAIN_MDD": [r for r in records if r["cohort"] == "tdbrain" and r["label"] == "MDD"],
        "TDBRAIN_OCD": [r for r in records if r["cohort"] == "tdbrain" and r["label"] == "OCD"],
        "TDBRAIN_INSOMNIA": [r for r in records if r["cohort"] == "tdbrain" and r["label"] == "INSOMNIA"],
        "TDBRAIN_SMC": [r for r in records if r["cohort"] == "tdbrain" and r["label"] == "SMC"],
        "TDBRAIN_PARKINSON": [r for r in records if r["cohort"] == "tdbrain" and r["label"] == "PARKINSON"],
        "EXT5_ds003490_HC": [r for r in records if r["cohort"] == "ds003490" and r["label"] == "HC"],
        "EXT5_ds003490_PD": [r for r in records if r["cohort"] == "ds003490" and r["label"] == "PARKINSON"],
    }
    if aseeg_npz.exists():
        groups["ASEEG_HC"] = [r for r in records if r["cohort"] == "aseeg" and r["label"] == "HC"]
        groups["ASEEG_SCZ"] = [r for r in records if r["cohort"] == "aseeg" and r["label"] == "SCZ"]

    summaries = {k: summarize_group(v, k) for k, v in groups.items()}

    # Lifespan HC aging correlations (continuous age vs reactivity metrics)
    hc_ages = np.array([r["age"] for r in hc_all], dtype=np.float64)
    lifespan_corr = {}
    for mk in ("per_alp_react_db", "alpha_react_db", "berger_pct", "aper_exp_shift_eo_minus_ec", "iapf_ec_hz", "airm_ec_eo", "grad_react_db"):
        mv = np.array([r[mk] for r in hc_all], dtype=np.float64)
        rho, p = stats.spearmanr(hc_ages, mv)
        lifespan_corr[mk] = {"n": len(hc_ages), "spearman_rho": round(float(rho), 4), "p": float(f"{p:.3e}")}

    # Age-adjusted within-site disease contrasts (zero site confounding!)
    contrasts = {}
    for metric in (
        "per_alp_react_db", "per_alp_ec_db", "per_alp_eo_db",
        "alpha_react_db", "berger_pct", "berger_lo_pct", "berger_hi_pct",
        "aper_exp_ec", "aper_exp_eo", "aper_exp_shift_eo_minus_ec",
        "iapf_ec_hz", "iapf_eo_hz", "airm_ec_eo", "grad_react_db",
    ):
        contrasts[metric] = {
            "TDBRAIN_ADHD_vs_HC": age_adjusted_contrast(groups["TDBRAIN_ADHD"], groups["TDBRAIN_HC"], metric),
            "TDBRAIN_MDD_vs_HC": age_adjusted_contrast(groups["TDBRAIN_MDD"], groups["TDBRAIN_HC"], metric),
            "TDBRAIN_OCD_vs_HC": age_adjusted_contrast(groups["TDBRAIN_OCD"], groups["TDBRAIN_HC"], metric),
            "TDBRAIN_SMC_vs_HC": age_adjusted_contrast(groups["TDBRAIN_SMC"], groups["TDBRAIN_HC"], metric),
            "TDBRAIN_PD_vs_HC": age_adjusted_contrast(groups["TDBRAIN_PARKINSON"], groups["TDBRAIN_HC"], metric),
            "ds003490_PD_vs_HC": age_adjusted_contrast(groups["EXT5_ds003490_PD"], groups["EXT5_ds003490_HC"], metric),
        }
        if aseeg_npz.exists():
            contrasts[metric]["ASEEG_SCZ_vs_HC"] = age_adjusted_contrast(groups["ASEEG_SCZ"], groups["ASEEG_HC"], metric)

    out = {
        "n_total_qc_valid": len(records),
        "skipped": {"DEV4": n_skip4, "EXT5": n_skip5},
        "group_summaries": summaries,
        "lifespan_hc_age_correlations": lifespan_corr,
        "age_adjusted_within_site_contrasts": contrasts,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Save subject-level arrays for downstream M2 correlation & plotting
    np.savez_compressed(
        OUT_NPZ,
        pool=np.array([r["pool"] for r in records]),
        cohort=np.array([r["cohort"] for r in records]),
        label=np.array([r["label"] for r in records]),
        age=np.array([r["age"] for r in records], dtype=np.float32),
        per_alp_react_db=np.array([r["per_alp_react_db"] for r in records], dtype=np.float32),
        alpha_react_db=np.array([r["alpha_react_db"] for r in records], dtype=np.float32),
        berger_pct=np.array([r["berger_pct"] for r in records], dtype=np.float32),
        berger_hi_pct=np.array([r["berger_hi_pct"] for r in records], dtype=np.float32),
        aper_exp_ec=np.array([r["aper_exp_ec"] for r in records], dtype=np.float32),
        aper_exp_eo=np.array([r["aper_exp_eo"] for r in records], dtype=np.float32),
        aper_exp_shift=np.array([r["aper_exp_shift_eo_minus_ec"] for r in records], dtype=np.float32),
        iapf_ec_hz=np.array([r["iapf_ec_hz"] for r in records], dtype=np.float32),
        iapf_eo_hz=np.array([r["iapf_eo_hz"] for r in records], dtype=np.float32),
        airm_ec_eo=np.array([r["airm_ec_eo"] for r in records], dtype=np.float32),
        grad_react_db=np.array([r["grad_react_db"] for r in records], dtype=np.float32),
        fp_kurt_surge=np.array([r["fp_kurt_surge_eo_minus_ec"] for r in records], dtype=np.float32),
    )

    print("\n=== EXP M1 SUMMARY TABLE (Per-Group EO<->EC Reactivity) ===")
    print(f"{'Group':<20} {'n':>4} {'Age':>5} | {'PerAlpRe(dB)':>12} {'Berger(%)':>10} {'d(PerAlp)':>9} | {'dExp(EO-EC)':>11} {'IAPF_EC':>8} {'AIRM':>6}")
    for k, s in summaries.items():
        if s["n"] == 0:
            continue
        print(
            f"{k:<20} {s['n']:>4} {str(s['age_mean']):>5} | "
            f"{s['per_alp_react_db']['mean']:>12.2f} {s['berger_pct']['mean']:>10.1f} {s['paired_cohen_d']['periodic_alpha_peak_ec_vs_eo']:>9.2f} | "
            f"{s['aper_exp_shift_eo_minus_ec']['mean']:>11.3f} {s['iapf_ec_hz']['mean']:>8.2f} {s['airm_ec_eo']['mean']:>6.2f}"
        )

    print("\n=== LIFESPAN HC SPEARMAN CORR WITH AGE (n={}) ===".format(len(hc_ages)))
    for k, v in lifespan_corr.items():
        print(f"  {k:<28}: rho={v['spearman_rho']:+.4f}, p={v['p']:.2e}")

    print("\n=== WITHIN-SITE CONTRASTS (Periodic Alpha Reactivity dB) ===")
    for cname, cv in contrasts["per_alp_react_db"].items():
        if cv.get("age_adjusted"):
            print(f"  {cname:<24}: case={cv['mean_case']:.2f} vs ref={cv['mean_ref']:.2f} (d={cv['cohen_d']:+.2f}) | age_adj_beta={cv['age_adj_beta']:+.2f} (t={cv['age_adj_t']:+.2f}, p={cv['age_adj_p']:.2e})")
        else:
            print(f"  {cname:<24}: case={cv['mean_case']:.2f} vs ref={cv['mean_ref']:.2f} (d={cv['cohen_d']:+.2f}) | Welch t={cv['welch_t']:+.2f}, p={cv['welch_p']:.2e} (MWU p={cv['mwu_p']:.2e})")

    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
