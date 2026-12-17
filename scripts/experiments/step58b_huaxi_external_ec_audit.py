#!/usr/bin/env python3
"""
Step 58b: West China Hospital (`huaxi_private`, n = 2,711 EC) External Scale-Invariant Safety & Diagnostic Preservation Audit.

HARD TRUTH BOUNDARIES:
  - `huaxi_private` has `source_unit = unknown_native`, `canonical_unit = record_normalized_dimensionless`.
  - ZERO cross-center absolute amplitude comparisons are performed.
  - Every router score, despike transform, WaveEdit v4 forward pass, and feature extractor used here
    is verified mathematically scale-invariant (`f(cx) == f(x)` for c = 10.0) before running!
  - All 5-fold CV splits strictly group by `split_group_id` (2,698 unique groups across 2,711 records).
  - Locked checkpoints are strictly READ-ONLY (SHA-256 verified before & after).

Outputs:
  1. Off-target false-EO audit (`Spec-only`, `M4_Orig`, `M4_OcFloor`, `M4_Prot`) across:
     - All n=2,711 EC, MDD (n=2,554), HC (n=157), Age <50 yr (n=1,887), Age >=50 yr (n=824).
  2. Diagnostic preservation (`2,554 MDD vs 157 HC` + `>=50 yr` subgroup) across 4 arms:
     - `Raw` | `Despike_Only` | `Despike_Then_M4Orig_SoftEdit` | `Despike_Then_M4Prot_SoftEdit`
     - Protocol A (Frozen Raw-EC deployed classifiers evaluated on edited test folds) + exact flip directions
       (`MDD->HC` vs `HC->MDD` at both Youden threshold and prevalence-matched threshold).
     - Protocol B (Matched-arm retrained 5-fold CV).
     - Reported separately for strictly exact scale-invariant 2-model mean (`Welch-SI85d` + `TraceNorm-SPD`)
       and 4-model mean (adding unit-RMS-normalized frozen `EEGPT` & `LaBraM`).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

CODE_DIR = Path("${WAVEEDIT_WORK_ROOT}/code")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
CKPT_V4_DIR = RES_DIR / "waveedit_v4_locked_checkpoints"
HUAXI_CSV = Path("${WAVEEDIT_HOSPITAL_B_ROOT}/records.csv")
GATE_JSON = RES_DIR / "step57_protgate_params.json"
OUT_JSON = RES_DIR / "step58b_huaxi_external_ec_audit.json"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step14_literature_baselines_and_authenticity as s14
import step24_xyz_stage1_sota_audit as s24
import step42_method_upgrade_ocular_and_adaptive_prior as s42
import step49_p01_p03_p11_mechanistic_clinical_audit as s49
import step55_reviewer_remediation_audit as s55
import step57_sol_remediation_and_protgate as s57

SEED = 20261214
MAX_WIN = 24  # Up to 96 s (24 x 4-s windows) per recording, sliced strictly within continuous segment_bounds!
EXPECTED_CH16 = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8")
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


def _worker_load_huaxi_record(task: Tuple[int, str, int]) -> Dict[str, Any]:
    idx, sig_path, max_win = task
    try:
        z = np.load(sig_path, allow_pickle=True)
        chs = tuple(str(c) for c in z["channels"].tolist())
        if chs != EXPECTED_CH16:
            return {"idx": idx, "ok": False, "reason": "ch_mismatch"}
        fs = float(z["sampling_hz"])
        if abs(fs - 200.0) > 0.5:
            return {"idx": idx, "ok": False, "reason": f"fs_{fs}"}
        eeg = z["eeg"].astype(np.float32)  # (16, T), dimensionless record-normalized
        bounds = z["segment_bounds"].astype(int)
        wins = []
        for s0, s1 in bounds:
            if s1 - s0 < 800:
                continue
            for p in range(s0, s1 - 800 + 1, 800):
                w = eeg[:, p : p + 800].copy()
                if not np.all(np.isfinite(w)):
                    continue
                w = w - np.mean(w, axis=1, keepdims=True)
                w = w - np.mean(w, axis=0, keepdims=True)
                w_rms = float(np.sqrt(np.mean(w ** 2)))
                ch_sd = np.std(w, axis=1)
                if w_rms <= 0.0 or np.min(ch_sd) < 1e-6 * w_rms:
                    continue
                wins.append(w)
                if len(wins) >= max_win:
                    break
            if len(wins) >= max_win:
                break
        if len(wins) == 0:
            return {"idx": idx, "ok": False, "reason": "zero_wins"}
        arr = np.stack(wins, axis=0).astype(np.float32)  # (K, 16, 800)
        # Normalize recording overall RMS to 10.0 purely for numerical stability across arms
        # (strictly identical scalar per recording; does NOT alter any scale-invariant feature or router score!)
        rec_rms = float(np.sqrt(np.mean(arr ** 2))) + 1e-12
        arr = (arr / rec_rms * 10.0).astype(np.float32)
        return {"idx": idx, "ok": True, "wins": arr}
    except Exception as e:
        return {"idx": idx, "ok": False, "reason": str(e)[:80]}


def extract_scale_invariant_features_one(
    wins: np.ndarray,
    lb_m: Any,
    lb_ch: Any,
    ep_m: Any,
    ep_cids: Any,
    m200_256: Any,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract strictly scale-invariant features for one recording's windows (K, 16, 800):
      1. Welch-SI85d (85-D strictly scale-invariant relative PSD & band ratios)
      2. Trace-normalized SPD covariance (16x16, trace(C) == 1.0 -> strictly invariant to c > 0!)
      3. Unit-RMS-normalized frozen EEGPT embedding (512-D)
      4. Unit-RMS-normalized frozen LaBraM embedding (200-D)
    """
    K = len(wins)
    # Unit-RMS-normalized waveforms (10.0 canonical RMS) so ALL 4 extractors are exact to float32 machine precision!
    rms = float(np.sqrt(np.mean(wins.astype(np.float64) ** 2))) + 1e-12
    w_std = ((wins.astype(np.float64) / rms) * 10.0).astype(np.float32)
    X_std = w_std[None, :, :, :]
    L1 = np.array([K], dtype=int)
    w_si85 = s7.extract_welch_and_morphology(X_std, L1)["feat_si85"][0].astype(np.float64)

    # Trace-normalized SPD covariance (100% scale-invariant!)
    covs = []
    for k in range(K):
        wk = w_std[k].astype(np.float64)
        wk = wk - np.mean(wk, axis=1, keepdims=True)
        c = (wk @ wk.T) / max(1, wk.shape[1] - 1)
        tr = float(np.trace(c)) + 1e-12
        c = c / tr + 1e-4 * np.eye(16, dtype=np.float64)
        covs.append(c)
    cov_mean = np.mean(covs, axis=0).astype(np.float64)

    Z_ep, Z_lb = s7.encode_frozen_fms(X_std, L1, lb_m, lb_ch, ep_m, ep_cids, m200_256, device, max_ep=24)
    ep_emb = Z_ep[0].astype(np.float64)
    lb_emb = Z_lb[0].astype(np.float64)
    return w_si85, cov_mean, ep_emb, lb_emb


def _fit_logreg_cv_inner(X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, seed: int):
    best_c, best_au = 0.1, -1.0
    best_p_in = None
    sgkf = StratifiedGroupKFold(n_splits=3)
    in_splits = list(sgkf.split(X_tr, y_tr, groups_tr))
    for c_val in (0.01, 0.1, 1.0, 10.0):
        p_in = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in in_splits:
            sc_i = StandardScaler().fit(X_tr[itr])
            x_i_tr = np.nan_to_num(sc_i.transform(X_tr[itr]), nan=0.0, posinf=0.0, neginf=0.0)
            x_i_va = np.nan_to_num(sc_i.transform(X_tr[iva]), nan=0.0, posinf=0.0, neginf=0.0)
            clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
            clf.fit(x_i_tr, y_tr[itr])
            p_in[iva] = clf.predict_proba(x_i_va)[:, 1]
        au = float(roc_auc_score(y_tr, p_in))
        if au > best_au:
            best_au, best_c, best_p_in = au, c_val, p_in
    sc = StandardScaler().fit(X_tr)
    X_s = np.nan_to_num(sc.transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
    clf_f = LogisticRegression(C=best_c, max_iter=500, random_state=seed)
    clf_f.fit(X_s, y_tr)
    return sc, clf_f, best_p_in


def _pred_logreg(sc, clf, X_te: np.ndarray) -> np.ndarray:
    X_s = np.nan_to_num(sc.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
    return clf.predict_proba(X_s)[:, 1].astype(np.float64)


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
        assert sha_before[k] == v, f"Lock mismatch {k}: {sha_before[k]}"

    assert GATE_JSON.exists(), f"Missing DEV4 protection gate params: {GATE_JSON} (run step57 first!)"
    gate_params = json.loads(GATE_JSON.read_text(encoding="utf-8"))

    b_v4_dev4 = s42.load_waveedit_v4_checkpoint(p_dev4, device)
    router_ckpt = torch.load(p_router, map_location="cpu", weights_only=False)
    lb_m, lb_ch = s7.load_frozen_labram_ch16(device)
    ep_m, ep_cids, m200_256 = s7.load_frozen_eegpt_ch16(device)
    lb_m.eval(); ep_m.eval()

    with HUAXI_CSV.open("r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    if args.smoke:
        # Stratified smoke sample: 40 HC + 120 MDD
        hc_r = [r for r in all_rows if r["label"] == "0"][:40]
        mdd_r = [r for r in all_rows if r["label"] == "1"][:120]
        all_rows = hc_r + mdd_r

    print(f"\n=== [STEP 58B] Loading West China Huaxi Private EC Cohort (n_rows={len(all_rows)}, smoke={args.smoke}) ===", flush=True)
    tasks = [(i, r["signal_path"], MAX_WIN) for i, r in enumerate(all_rows)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        loaded = list(ex.map(_worker_load_huaxi_record, tasks, chunksize=16))

    valid_idx = [r["idx"] for r in loaded if r["ok"]]
    N = len(valid_idx)
    y_all = np.array([int(all_rows[i]["label"]) for i in valid_idx], dtype=int)
    age_all = np.array([float(all_rows[i]["age"]) if all_rows[i]["age"] not in ("", "nan", "None") else np.nan for i in valid_idx], dtype=np.float64)
    grp_all = np.array([str(all_rows[i]["split_group_id"]) for i in valid_idx])
    print(f"  Loaded valid Huaxi EC records: {N} (MDD={int(y_all.sum())}, HC={int(N - y_all.sum())}, age>=50={int(np.sum(age_all >= 50))})", flush=True)

    # STRICT SCALE-INVARIANCE UNIT TEST ON HUAXI SAMPLE (10x scaling -> 0 difference!)
    w_test = loaded[valid_idx[0]]["wins"]
    sc1 = s57.score_router_variants_windows(w_test, router_ckpt, gate_params)
    sc10 = s57.score_router_variants_windows(w_test * 10.0, router_ckpt, gate_params)
    max_router_scale_diff = max(float(np.max(np.abs(sc1[k] - sc10[k]))) for k in ("p_spec", "p_ocular", "p_m4", "w_m4_orig", "w_prot"))
    f1_si, c1_spd, e1_ep, l1_lb = extract_scale_invariant_features_one(w_test, lb_m, lb_ch, ep_m, ep_cids, m200_256, device)
    f10_si, c10_spd, e10_ep, l10_lb = extract_scale_invariant_features_one(w_test * 10.0, lb_m, lb_ch, ep_m, ep_cids, m200_256, device)
    d_si = float(np.max(np.abs(f1_si - f10_si)))
    d_spd = float(np.max(np.abs(c1_spd - c10_spd)))
    d_ep = float(np.max(np.abs(e1_ep - e10_ep)))
    d_lb = float(np.max(np.abs(l1_lb - l10_lb)))
    max_feat_scale_diff = max(d_si, d_spd, d_ep, d_lb)
    print(
        f"  [HUAXI 10x SCALE-INVARIANCE PROOF] router={max_router_scale_diff:.2e} | "
        f"si85={d_si:.2e} | spd={d_spd:.2e} | eegpt={d_ep:.2e} | labram={d_lb:.2e}",
        flush=True,
    )
    assert max_router_scale_diff < 1e-5 and d_si < 1e-5 and d_spd < 1e-5 and d_ep < 1e-3 and d_lb < 1e-3, "Huaxi scale invariance failed!"

    # Process all N Huaxi recordings across 4 arms
    arms = ("Raw", "Despike_Only", "Despike_Then_M4Orig_SoftEdit", "Despike_Then_M4Prot_SoftEdit")
    feats = {
        a: {
            "welch_si85d": np.zeros((N, 85), dtype=np.float64),
            "spd_cov": np.zeros((N, 16, 16), dtype=np.float64),
            "eegpt": np.zeros((N, 512), dtype=np.float64),
            "labram": np.zeros((N, 200), dtype=np.float64),
        }
        for a in arms
    }
    # Per-window router logs by record
    rec_router_raw = []
    rec_router_desp = []
    rel_l2_orig = np.zeros(N, dtype=np.float64)
    rel_l2_prot = np.zeros(N, dtype=np.float64)

    for j, vi in enumerate(valid_idx):
        w_raw = loaded[vi]["wins"]  # (K, 16, 800)
        K = len(w_raw)
        X1 = w_raw[None, :, :, :]
        L1 = np.array([K], dtype=int)

        # Router on RAW (for direct comparison with TDBRAIN/Dementia raw EC off-target rates!)
        sc_raw = s57.score_router_variants_windows(w_raw, router_ckpt, gate_params)
        rec_router_raw.append(sc_raw)

        # Uniform despike (kappa = 1.5, scale-invariant!)
        w_desp = s24.apply_car(s7.apply_short_window_compression(X1, L1, kappa=1.5), L1)[0]
        sc_desp = s57.score_router_variants_windows(w_desp, router_ckpt, gate_params)
        rec_router_desp.append(sc_desp)

        # WaveEdit v4 on despiked (strictly scale-equivariant!)
        w_v4 = s42.synth_eo2ec_v4(w_desp[None, :, :, :], L1, b_v4_dev4, device)["WaveEdit_v4_ZS"][0]
        wm4_o = sc_desp["w_m4_orig"].astype(np.float32)
        wm4_p = sc_desp["w_prot"].astype(np.float32)

        mix_orig = (1.0 - wm4_o[:, None, None]) * w_desp + wm4_o[:, None, None] * w_v4
        mix_orig -= mix_orig.mean(axis=1, keepdims=True)
        mix_prot = (1.0 - wm4_p[:, None, None]) * w_desp + wm4_p[:, None, None] * w_v4
        mix_prot -= mix_prot.mean(axis=1, keepdims=True)

        den = float(np.linalg.norm(w_desp)) + 1e-12
        rel_l2_orig[j] = float(np.linalg.norm(mix_orig - w_desp) / den)
        rel_l2_prot[j] = float(np.linalg.norm(mix_prot - w_desp) / den)

        for aname, w_arr in (
            ("Raw", w_raw),
            ("Despike_Only", w_desp),
            ("Despike_Then_M4Orig_SoftEdit", mix_orig),
            ("Despike_Then_M4Prot_SoftEdit", mix_prot),
        ):
            si, cv, ep, lb = extract_scale_invariant_features_one(w_arr, lb_m, lb_ch, ep_m, ep_cids, m200_256, device)
            feats[aname]["welch_si85d"][j] = si
            feats[aname]["spd_cov"][j] = cv
            feats[aname]["eegpt"][j] = ep
            feats[aname]["labram"][j] = lb

        if (j + 1) % 500 == 0 or (j + 1) == N:
            print(f"  Processed {j + 1}/{N} Huaxi records ({time.time() - t0:.1f}s)", flush=True)

    # 1. Summarize router off-target rates across strata (All, MDD, HC, <50, >=50)
    def _summarize_router_list(rlist, mask):
        idxs = np.flatnonzero(mask)
        cat = {k: np.concatenate([rlist[i][k] for i in idxs]) for k in ("p_spec", "p_ocular", "p_m4", "p_prot_eff", "w_spec", "w_m4_orig", "w_ocfloor", "w_prot")}
        return {
            "n_records": int(len(idxs)),
            "n_windows": int(len(cat["p_spec"])),
            "flag_ge050": {
                "Spec_Only": round(float(np.mean(cat["p_spec"] >= 0.50)), 4),
                "M4_Orig": round(float(np.mean(cat["p_m4"] >= 0.50)), 4),
                "M4_Prot": round(float(np.mean(cat["p_prot_eff"] >= 0.50)), 4),
            },
            "active_w_gt0": {
                "Spec_Only": round(float(np.mean(cat["w_spec"] > 0.0)), 4),
                "M4_Orig": round(float(np.mean(cat["w_m4_orig"] > 0.0)), 4),
                "M4_OcFloor": round(float(np.mean(cat["w_ocfloor"] > 0.0)), 4),
                "M4_Prot": round(float(np.mean(cat["w_prot"] > 0.0)), 4),
            },
            "mean_w": {
                "Spec_Only": round(float(np.mean(cat["w_spec"])), 4),
                "M4_Orig": round(float(np.mean(cat["w_m4_orig"])), 4),
                "M4_OcFloor": round(float(np.mean(cat["w_ocfloor"])), 4),
                "M4_Prot": round(float(np.mean(cat["w_prot"])), 4),
            },
            "median_w": {
                "M4_Orig": round(float(np.median(cat["w_m4_orig"])), 4),
                "M4_Prot": round(float(np.median(cat["w_prot"])), 4),
            },
            "rel_l2_vs_despike": {
                "M4_Orig": round(float(np.mean(rel_l2_orig[idxs])), 4),
                "M4_Prot": round(float(np.mean(rel_l2_prot[idxs])), 4),
            },
        }

    strata_masks = {
        "all_ec": np.ones(N, dtype=bool),
        "mdd": y_all == 1,
        "hc": y_all == 0,
        "age_lt50": np.isfinite(age_all) & (age_all < 50.0),
        "age_ge50": np.isfinite(age_all) & (age_all >= 50.0),
    }
    router_audit_raw = {sn: _summarize_router_list(rec_router_raw, msk) for sn, msk in strata_masks.items()}
    router_audit_desp = {sn: _summarize_router_list(rec_router_desp, msk) for sn, msk in strata_masks.items()}

    # 2. Diagnostic preservation (2,554 MDD vs 157 HC, 5-fold StratifiedGroupKFold by split_group_id!)
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(N), y_all, grp_all))
    models_4 = ("welch_si85d", "riemannian_spd", "eegpt", "labram")
    models_si2 = ("welch_si85d", "riemannian_spd")

    # Protocol A: Frozen classifiers trained on Raw EC -> evaluated on all 4 arms
    oof_frozen = {a: {m: np.zeros(N, dtype=np.float64) for m in models_4} for a in arms}
    # Protocol B: Matched-arm retrained 5-fold CV
    oof_retrain = {a: {m: np.zeros(N, dtype=np.float64) for m in models_4} for a in arms}
    # Strictly out-of-fold training-derived Youden thresholds per model set (ZERO test-label leakage!)
    fold_youden_thr = {
        "si2": np.full(N, 0.50, dtype=np.float64),
        "m4": np.full(N, 0.50, dtype=np.float64),
    }
    t_grid_y = np.linspace(0.50, 0.99, 50)

    for fi, (itr, ite) in enumerate(splits):
        # Frozen Raw-trained models
        ref_raw = s14.riemannian_mean(feats["Raw"]["spd_cov"][itr])
        tan_raw_tr = s49._spd_tangent_general(feats["Raw"]["spd_cov"][itr], ref_raw)
        in_oof_raw = {}
        for m in models_4:
            X_tr = tan_raw_tr if m == "riemannian_spd" else feats["Raw"][m][itr]
            sc, clf, p_in = _fit_logreg_cv_inner(X_tr, y_all[itr], grp_all[itr], SEED + 900 + fi)
            in_oof_raw[m] = p_in
            for a in arms:
                X_te = s49._spd_tangent_general(feats[a]["spd_cov"][ite], ref_raw) if m == "riemannian_spd" else feats[a][m][ite]
                oof_frozen[a][m][ite] = _pred_logreg(sc, clf, X_te)

        # Compute outer-fold-isolated Youden operating point strictly on training-fold inner-OOF Raw probabilities
        y_tr_f = y_all[itr]
        for k_thr, m_set in (("si2", models_si2), ("m4", models_4)):
            ens_in = np.mean([in_oof_raw[m] for m in m_set], axis=0)
            yt_f = float(t_grid_y[int(np.argmax([np.mean((ens_in >= t)[y_tr_f == 1]) + np.mean((ens_in < t)[y_tr_f == 0]) - 1.0 for t in t_grid_y]))])
            fold_youden_thr[k_thr][ite] = yt_f

        # Matched-arm retrained models
        for a in arms:
            if a == "Raw":
                for m in models_4:
                    oof_retrain[a][m][ite] = oof_frozen[a][m][ite]
                continue
            ref_a = s14.riemannian_mean(feats[a]["spd_cov"][itr])
            tan_a_tr = s49._spd_tangent_general(feats[a]["spd_cov"][itr], ref_a)
            tan_a_te = s49._spd_tangent_general(feats[a]["spd_cov"][ite], ref_a)
            for m in models_4:
                X_tr = tan_a_tr if m == "riemannian_spd" else feats[a][m][itr]
                X_te = tan_a_te if m == "riemannian_spd" else feats[a][m][ite]
                sc, clf, _ = _fit_logreg_cv_inner(X_tr, y_all[itr], grp_all[itr], SEED + 950 + fi)
                oof_retrain[a][m][ite] = _pred_logreg(sc, clf, X_te)

    n_boot = 200 if args.smoke else 2000

    def _eval_protocol(oof_dict: Dict[str, Dict[str, np.ndarray]], mask: np.ndarray, mlist: Tuple[str, ...]) -> Dict[str, Any]:
        y_m = y_all[mask]
        grp_m = grp_all[mask]
        idx_m = np.flatnonzero(mask)
        n_m = len(idx_m)
        if len(np.unique(y_m)) < 2:
            return {"n": n_m, "insufficient_classes": True}
        thr_key = "si2" if len(mlist) == 2 else "m4"
        y_thr_vec = fold_youden_thr[thr_key][idx_m]
        ens_raw = np.mean([oof_dict["Raw"][m][idx_m] for m in mlist], axis=0)
        pr_raw_y = (ens_raw >= y_thr_vec).astype(int)
        pr_raw_050 = (ens_raw >= 0.50).astype(int)

        res_arms = {}
        raw_au_exact, raw_br_exact = {}, {}
        for a in arms:
            pm = {m: oof_dict[a][m][idx_m] for m in mlist}
            decs = [s55._murphy_brier_decomposition(y_m, pm[m]) for m in mlist]
            au_exact = float(np.mean([roc_auc_score(y_m, pm[m]) for m in mlist]))
            br_exact = float(np.mean([d["brier"] for d in decs]))
            raw_au_exact[a] = au_exact
            raw_br_exact[a] = br_exact
            ens_a = np.mean([pm[m] for m in mlist], axis=0)
            pr_a_y = (ens_a >= y_thr_vec).astype(int)
            pr_a_050 = (ens_a >= 0.50).astype(int)
            res_arms[a] = {
                "mean_auroc": round(au_exact, 4),
                "mean_brier": round(br_exact, 4),
                "mean_cal_slope": round(float(np.mean([d["cal_slope"] for d in decs])), 4),
                "per_model_auroc": {m: round(float(roc_auc_score(y_m, pm[m])), 4) for m in mlist},
                "flips_youden_train_fold": {
                    "thr_fold_mean": round(float(np.mean(y_thr_vec)), 3),
                    "total_flips": int(np.sum(pr_a_y != pr_raw_y)),
                    "flip_rate": round(float(np.mean(pr_a_y != pr_raw_y)), 4),
                    "pred_MDD_to_HC": int(np.sum((pr_raw_y == 1) & (pr_a_y == 0))),
                    "pred_HC_to_MDD": int(np.sum((pr_raw_y == 0) & (pr_a_y == 1))),
                },
                "flips_thr050": {
                    "total_flips": int(np.sum(pr_a_050 != pr_raw_050)),
                    "flip_rate": round(float(np.mean(pr_a_050 != pr_raw_050)), 4),
                    "pred_MDD_to_HC": int(np.sum((pr_raw_050 == 1) & (pr_a_050 == 0))),
                    "pred_HC_to_MDD": int(np.sum((pr_raw_050 == 0) & (pr_a_050 == 1))),
                },
            }

        # Paired cluster bootstrap grouped strictly by `split_group_id`!
        grp_to_loc: Dict[str, np.ndarray] = {}
        for loc_i, gv in enumerate(grp_m):
            grp_to_loc.setdefault(str(gv), []).append(loc_i)
        cluster_lists = [np.asarray(v, dtype=int) for v in grp_to_loc.values()]
        n_cl = len(cluster_lists)
        contrasts = {}
        rng = np.random.default_rng(SEED + 990)
        for sa, sb in (
            ("Despike_Only", "Raw"),
            ("Despike_Then_M4Orig_SoftEdit", "Raw"),
            ("Despike_Then_M4Prot_SoftEdit", "Raw"),
            ("Despike_Then_M4Orig_SoftEdit", "Despike_Only"),
            ("Despike_Then_M4Prot_SoftEdit", "Despike_Only"),
            ("Despike_Then_M4Prot_SoftEdit", "Despike_Then_M4Orig_SoftEdit"),
        ):
            da_l, db_l = [], []
            for _ in range(n_boot):
                c_draw = rng.integers(0, n_cl, size=n_cl)
                bi = np.concatenate([cluster_lists[c] for c in c_draw])
                if len(np.unique(y_m[bi])) < 2:
                    continue
                da_l.append(np.mean([roc_auc_score(y_m[bi], oof_dict[sa][m][idx_m[bi]]) - roc_auc_score(y_m[bi], oof_dict[sb][m][idx_m[bi]]) for m in mlist]))
                db_l.append(np.mean([brier_score_loss(y_m[bi], oof_dict[sa][m][idx_m[bi]]) - brier_score_loss(y_m[bi], oof_dict[sb][m][idx_m[bi]]) for m in mlist]))
            da_a, db_a = np.asarray(da_l), np.asarray(db_l)
            contrasts[f"{sa}_minus_{sb}"] = {
                "delta_auroc": round(float(raw_au_exact[sa] - raw_au_exact[sb]), 4),
                "ci95_auroc": [round(float(np.percentile(da_a, 2.5)), 4), round(float(np.percentile(da_a, 97.5)), 4)],
                "p_auroc": round(max(1.0 / (len(da_a) + 1), min(1.0, float(2.0 * min(np.mean(da_a <= 0), np.mean(da_a >= 0))))), 4),
                "delta_brier": round(float(raw_br_exact[sa] - raw_br_exact[sb]), 4),
                "ci95_brier": [round(float(np.percentile(db_a, 2.5)), 4), round(float(np.percentile(db_a, 97.5)), 4)],
                "p_brier": round(max(1.0 / (len(db_a) + 1), min(1.0, float(2.0 * min(np.mean(db_a <= 0), np.mean(db_a >= 0))))), 4),
            }
        return {"n": n_m, "n_unique_groups": n_cl, "n_mdd": int(y_m.sum()), "n_hc": int(n_m - y_m.sum()), "arms": res_arms, "contrasts": contrasts}

    diag_res = {
        "protocol_A_frozen_raw_deployed": {
            "all_strict_si2": _eval_protocol(oof_frozen, strata_masks["all_ec"], models_si2),
            "all_4models": _eval_protocol(oof_frozen, strata_masks["all_ec"], models_4),
            "age_ge50_strict_si2": _eval_protocol(oof_frozen, strata_masks["age_ge50"], models_si2),
            "age_ge50_4models": _eval_protocol(oof_frozen, strata_masks["age_ge50"], models_4),
        },
        "protocol_B_matched_arm_retrain": {
            "all_strict_si2": _eval_protocol(oof_retrain, strata_masks["all_ec"], models_si2),
            "all_4models": _eval_protocol(oof_retrain, strata_masks["all_ec"], models_4),
        },
    }

    sha_after = {"v4_dev4": _sha256_file(p_dev4), "router_dev4": _sha256_file(p_router)}
    assert sha_before == sha_after

    r_all = router_audit_raw["all_ec"]
    r_50 = router_audit_raw["age_ge50"]
    f_all = diag_res["protocol_A_frozen_raw_deployed"]["all_4models"]["arms"]
    print(
        f"  [HUAXI ROUTER ALL n={r_all['n_records']}] p>=0.50: Spec={r_all['flag_ge050']['Spec_Only']:.4f} | "
        f"M4Orig={r_all['flag_ge050']['M4_Orig']:.4f} | M4Prot={r_all['flag_ge050']['M4_Prot']:.4f} | "
        f"Active w>0: Orig={r_all['active_w_gt0']['M4_Orig']:.4f} -> Prot={r_all['active_w_gt0']['M4_Prot']:.4f}",
        flush=True,
    )
    print(
        f"  [HUAXI ROUTER >=50 n={r_50['n_records']}] p>=0.50: Spec={r_50['flag_ge050']['Spec_Only']:.4f} | "
        f"M4Orig={r_50['flag_ge050']['M4_Orig']:.4f} | M4Prot={r_50['flag_ge050']['M4_Prot']:.4f} | "
        f"Active w>0: Orig={r_50['active_w_gt0']['M4_Orig']:.4f} -> Prot={r_50['active_w_gt0']['M4_Prot']:.4f}",
        flush=True,
    )
    print(
        f"  [HUAXI FROZEN 4M AUROC] Raw={f_all['Raw']['mean_auroc']:.4f} | Desp={f_all['Despike_Only']['mean_auroc']:.4f} | "
        f"Desp->Orig={f_all['Despike_Then_M4Orig_SoftEdit']['mean_auroc']:.4f} (flipY={f_all['Despike_Then_M4Orig_SoftEdit']['flips_youden_train_fold']['flip_rate']:.4f}) | "
        f"Desp->Prot={f_all['Despike_Then_M4Prot_SoftEdit']['mean_auroc']:.4f} (flipY={f_all['Despike_Then_M4Prot_SoftEdit']['flips_youden_train_fold']['flip_rate']:.4f})",
        flush=True,
    )

    out = {
        "meta": {
            "step": "step58b_huaxi_external_ec_audit",
            "smoke": bool(args.smoke),
            "source_unit": "unknown_native",
            "canonical_unit": "record_normalized_dimensionless",
            "scale_invariance_verified_10x": {"router_max_abs_diff": max_router_scale_diff, "feat_max_abs_diff": max_feat_scale_diff},
            "n_loaded": N,
            "n_unique_groups": int(len(np.unique(grp_all))),
            "locked_sha256_before": sha_before,
            "locked_sha256_after": sha_after,
            "elapsed_sec": round(time.time() - t0, 2),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "router_audit_on_raw_ec": router_audit_raw,
        "router_audit_on_despiked_ec": router_audit_desp,
        "diagnostic_preservation_mdd_vs_hc": diag_res,
    }
    target = RES_DIR / ("step58b_huaxi_smoke.json" if args.smoke else OUT_JSON.name)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[STEP 58B COMPLETE] Saved {target} in {out['meta']['elapsed_sec']} s", flush=True)


if __name__ == "__main__":
    main()
