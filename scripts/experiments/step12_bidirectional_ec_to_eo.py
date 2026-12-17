#!/usr/bin/env python3
"""
Step 12: Reverse Bidirectional Protocol Harmonization (`EC -> EO`: `Train EO -> Test EC`).

Scientific Goal:
  Test whether our 100% FM-blind / task-blind cross-domain waveform editing framework is genuinely
  bidirectional: when downstream models are natively trained on Eyes-Open (EO) EEG, can we translate
  unseen Eyes-Closed (EC) test waveforms into realistic EO waveforms without touching any frozen FM
  or downstream classifier/regressor?

First-Principles Reverse Adaptation (`EC -> EO`):
  - Physical asymmetry: unlike EO (which has high-kurtosis ocular blinks requiring short-window MAD/tanh
    compression), EC is already quasi-stationary (kurtosis ~ 0.08, patch64_CV ~ 0.25) with strong
    occipital alpha (8-12 Hz). Thus:
    1. `Baseline_A_rev`: equal-cohort Ridge `M_ec_inv -> (M_eo - M_ec)` + global 1..45 Hz Log-STFT gain + EC phase ISTFT.
    2. `Aprime_2_rev`: equal-cohort Ridge `M_ec_inv -> (M_eo - M_ec)` + zero-phase FIR (`numtaps=129`, no destructive
       tanh compression on already-stationary EC).
    3. `Aprime_plus_B_rev`: source-trained `EEGDeepFilterNet(use_id_gate=False)` on paired `(X_ap2_rev_src, X_eo_src)`
       with differentiable STFT consistency P_C + post-ISTFT physical loss.
    4. `B1_IDGate_rev`: source-trained `EEGDeepFilterNet(use_id_gate=True)` focusing complex filtering on 1..14 Hz
       alpha suppression while preserving >=15 Hz individual phase fingerprints.
    5. `B2_RobustGated_rev`: strictly unlabeled target-site EC dead-zone James-Stein spectral centering
       (equal-cohort source EC reference, capped at 0.5; ZERO target EO, ZERO labels, ZERO FM) -> `Aprime_2_rev` -> `B1_IDGate_rev`.

Evaluation Suite (`Train EO -> Test EC`, 4 Frozen Backbones: `welch_165d`, `welch_si85d`, `frozen_eegpt`, `frozen_labram`):
  - Part A: `DEV4` strict 4-cohort LOCO (`N=2,142`) — Brain-Age regression + Sex classification + Gate 1/2 (vs True EO).
  - Part B: `EXT5` one-shot locked blind test (`N=260`) — Brain-Age regression + Sex classification + Gate 1/2 (vs True EO).
  - Part C: Clinical 5-fold person-stratified CV (`Train EO -> Test EC`) reusing strictly zero-leakage LOCO/DEV4 editors:
            `tdbrain_ADHD_vs_HC (n=389)`, `tdbrain_MDD_vs_HC (n=525)`, `ds003490_PD_vs_HC (n=49, 0% FM exposure)`.
  - 2,000-draw person-paired Bootstrap 95% CIs throughout.

Hard Boundaries:
  - Pure CPU capped at 12 threads (`--threads 12`), NEVER touches `CUDA_VISIBLE_DEVICES`.
  - ZERO writes to `/data0`; ZERO sealed pools; ZERO edits to `manuscripts/` or `spec/decisions.md`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step7_identity_preserving_deepfilt as s7  # noqa: E402
import step9_unified_editor_5fm_validation as s9  # noqa: E402

OUT_JSON = Path("${WAVEEDIT_WORK_ROOT}/results/step12_bidirectional_ec_to_eo.json")
SEED = 20261202
C_GRID = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
BACKBONES = ("welch_165d", "welch_si85d", "frozen_eegpt", "frozen_labram")
METHODS = ("Baseline_A_rev", "Aprime_2_rev", "Aprime_plus_B_rev", "B1_IDGate_rev", "B2_RobustGated_rev")
ARMS = ("Oracle_EO", "Direct_EC", "Feat_MeanShift_rev", *METHODS)


# ---------------------------------------------------------------------------
# Reverse `EC -> EO` Helpers & Classification/Bootstrap Metrics
# ---------------------------------------------------------------------------

def synthesize_Aprime_2_rev(X_ec: np.ndarray, lengths: np.ndarray, dM_rev_hat: np.ndarray) -> np.ndarray:
    """Reverse A'-2 (`EC -> EO`): zero-phase FIR spectral shaping on already-stationary EC (no tanh blink compression)."""
    return s7.synthesize_zerofir(X_ec, lengths, dM_rev_hat, numtaps=129)


def compute_robust_ec_ood_gate(
    X_inv_src_ec: np.ndarray,
    c_src: np.ndarray,
    X_inv_tgt_ec: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Strictly unlabeled target-site EC dead-zone James-Stein spectral centering (ZERO target EO, ZERO labels, ZERO FM):
      - Equal-cohort source EC reference (`mu_src_eq`, inter-cohort RMS spread `sigma_src`).
      - `alpha_spec = min(0.5, (n_t / (n_t + 30)) * max(0, 1 - sigma_src / ||mu_tgt - mu_src_eq||_2))`
    """
    src_cohs = sorted(set(c_src.tolist()))
    mus = np.stack([np.mean(X_inv_src_ec[c_src == c], axis=0) for c in src_cohs], axis=0)
    mu_src_eq = np.mean(mus, axis=0)
    sigma_src = float(np.sqrt(np.mean(np.sum((mus - mu_src_eq[None, :]) ** 2, axis=1))))

    mu_tgt = np.mean(X_inv_tgt_ec, axis=0)
    delta_mu = mu_tgt - mu_src_eq
    d_spec = float(np.linalg.norm(delta_mu))
    n_t = float(X_inv_tgt_ec.shape[0])

    excess_frac = max(0.0, 1.0 - sigma_src / max(d_spec, 1e-8))
    alpha_spec = min(0.5, (n_t / (n_t + 30.0)) * excess_frac)
    X_inv_tgt_gated = X_inv_tgt_ec - alpha_spec * delta_mu[None, :]
    diag = {
        "d_spec": round(d_spec, 4),
        "sigma_src": round(sigma_src, 4),
        "d_ratio": round(d_spec / max(sigma_src, 1e-8), 4),
        "alpha_spec": round(alpha_spec, 4),
    }
    return X_inv_tgt_gated, diag


def fit_eo_logistic_cv(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> tuple[LogisticRegression, np.ndarray, np.ndarray, float]:
    """Fit StandardScaler + L2 LogisticRegression strictly on training EO; inner 3-fold stratified CV for C."""
    min_cls = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
    n_splits = 3 if min_cls >= 3 else 2
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best_c, best_auc = C_GRID[0], -1.0
    for c_val in C_GRID:
        aucs = []
        for itr, iva in skf.split(X_tr, y_tr):
            mu = np.mean(X_tr[itr], axis=0)
            sd = np.maximum(np.std(X_tr[itr], axis=0), 1e-6)
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
            clf.fit((X_tr[itr] - mu) / sd, y_tr[itr])
            p_va = clf.predict_proba((X_tr[iva] - mu) / sd)[:, 1]
            if len(np.unique(y_tr[iva])) == 2:
                aucs.append(float(roc_auc_score(y_tr[iva], p_va)))
        sc = float(np.mean(aucs)) if aucs else 0.5
        if sc > best_auc:
            best_auc, best_c = sc, c_val
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed)
    clf.fit((X_tr - mu) / sd, y_tr)
    return clf, mu, sd, best_c


def predict_proba_scaled(clf: LogisticRegression, mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> np.ndarray:
    return clf.predict_proba((X - mu) / sd)[:, 1].astype(np.float64)


def eval_clf(y_true: np.ndarray, p: np.ndarray, p_oracle_eo: np.ndarray) -> dict[str, float]:
    return {
        "auroc": round(float(roc_auc_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "bacc": round(float(balanced_accuracy_score(y_true, p >= 0.5)), 4),
        "delta_p": round(float(np.mean(p - p_oracle_eo)), 4),
        "mean_abs_delta_p": round(float(np.mean(np.abs(p - p_oracle_eo))), 4),
    }


def paired_boot_clf(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    p_oracle_eo: np.ndarray,
    n_boot: int = 2000,
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 77)
    n = len(y_true)
    d_auc, d_brier, d_adp = [], [], []
    abs_a = np.abs(p_a - p_oracle_eo)
    abs_b = np.abs(p_b - p_oracle_eo)
    sq_a = (p_a - y_true) ** 2
    sq_b = (p_b - y_true) ** 2
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_auc.append(float(roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])))
        d_brier.append(float(np.mean(sq_a[idx] - sq_b[idx])))
        d_adp.append(float(np.mean(abs_a[idx] - abs_b[idx])))
    return {
        "delta_auroc": round(float(roc_auc_score(y_true, p_a) - roc_auc_score(y_true, p_b)), 4),
        "auroc_ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)],
        "delta_brier": round(float(np.mean(sq_a - sq_b)), 4),
        "brier_ci95": [round(float(np.percentile(d_brier, 2.5)), 4), round(float(np.percentile(d_brier, 97.5)), 4)],
        "delta_abs_dp": round(float(np.mean(abs_a - abs_b)), 4),
        "abs_dp_ci95": [round(float(np.percentile(d_adp, 2.5)), 4), round(float(np.percentile(d_adp, 97.5)), 4)],
    }


def eval_clinical_5fold_rev(
    y: np.ndarray,
    F_eo: np.ndarray,
    F_ec: np.ndarray,
    F_ed_map: dict[str, np.ndarray],
    feat_shift_rev: np.ndarray,
    n_boot: int,
) -> dict[str, Any]:
    """5-fold person-stratified CV strictly Train EO -> Test EC / Edited-EC."""
    n = len(y)
    n_splits = 5 if min(int(np.sum(y == 0)), int(np.sum(y == 1))) >= 5 else 3
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    probs = {ak: np.zeros(n, dtype=np.float64) for ak in ARMS}
    for fold_i, (itr, ite) in enumerate(skf.split(F_eo, y)):
        clf, mu, sd, _ = fit_eo_logistic_cv(F_eo[itr], y[itr], seed=SEED + fold_i)
        probs["Oracle_EO"][ite] = predict_proba_scaled(clf, mu, sd, F_eo[ite])
        probs["Direct_EC"][ite] = predict_proba_scaled(clf, mu, sd, F_ec[ite])
        probs["Feat_MeanShift_rev"][ite] = predict_proba_scaled(clf, mu, sd, F_ec[ite] + feat_shift_rev[None, :])
        for mn in METHODS:
            probs[mn][ite] = predict_proba_scaled(clf, mu, sd, F_ed_map[mn][ite])
    metrics = {ak: eval_clf(y, probs[ak], probs["Oracle_EO"]) for ak in ARMS}
    boot = {
        "B2_vs_DirectEC": paired_boot_clf(y, probs["B2_RobustGated_rev"], probs["Direct_EC"], probs["Oracle_EO"], n_boot),
        "B2_vs_FeatMS": paired_boot_clf(y, probs["B2_RobustGated_rev"], probs["Feat_MeanShift_rev"], probs["Oracle_EO"], n_boot),
        "B1_vs_DirectEC": paired_boot_clf(y, probs["B1_IDGate_rev"], probs["Direct_EC"], probs["Oracle_EO"], n_boot),
        "AprimeB_vs_DirectEC": paired_boot_clf(y, probs["Aprime_plus_B_rev"], probs["Direct_EC"], probs["Oracle_EO"], n_boot),
        "Aprime2_vs_DirectEC": paired_boot_clf(y, probs["Aprime_2_rev"], probs["Direct_EC"], probs["Oracle_EO"], n_boot),
    }
    return {"metrics": metrics, "boot2000": boot}


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (<=24 dev / <=12 ext per cohort, epochs=4)")
    parser.add_argument("--threads", type=int, default=12, help="Pure CPU threads (default 12)")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    epochs_nn = 4 if args.smoke else 20
    n_boot = 200 if args.smoke else 2000
    print(f"Step 12 (Bidirectional Reverse EC->EO: Train EO -> Test EC) pure CPU (threads={args.threads}, smoke={args.smoke}, epochs={epochs_nn})", flush=True)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)

    c_dev = d4["cohort_code"].astype(str)
    age_dev = d4["age"].astype(np.float64)
    male_dev = d4["male"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)

    c_ext = e5["cohort_code"].astype(str)
    age_ext = e5["age"].astype(np.float64)
    male_ext = e5["male"].astype(int)
    lbl_ext = e5["label_code"].astype(str)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    if args.smoke:
        # Ensure clinical tasks still have enough HC/MDD/ADHD/PD in smoke
        kd_list = []
        for c in s7.DEV_COHORTS:
            if c == "tdbrain":
                for l in ("HC", "MDD", "ADHD"):
                    idx = np.where((c_dev == "tdbrain") & (lbl_dev == l))[0][:8]
                    kd_list.extend(idx.tolist())
            else:
                kd_list.extend(np.where(c_dev == c)[0][:20].tolist())
        kd = np.array(sorted(set(kd_list)), dtype=int)
        ke_list = []
        for c in s7.EXT_COHORTS:
            if c == "ds003490":
                for l in ("HC", "PARKINSON"):
                    ke_list.extend(np.where((c_ext == c) & (lbl_ext == l))[0][:8].tolist())
            else:
                ke_list.extend(np.where(c_ext == c)[0][:12].tolist())
        ke = np.array(sorted(set(ke_list)), dtype=int)
        c_dev, age_dev, male_dev, lbl_dev = c_dev[kd], age_dev[kd], male_dev[kd], lbl_dev[kd]
        X_ec_dev, X_eo_dev, lec_dev, leo_dev = X_ec_dev[kd], X_eo_dev[kd], lec_dev[kd], leo_dev[kd]
        c_ext, age_ext, male_ext, lbl_ext = c_ext[ke], age_ext[ke], male_ext[ke], lbl_ext[ke]
        X_ec_ext, X_eo_ext, lec_ext, leo_ext = X_ec_ext[ke], X_eo_ext[ke], lec_ext[ke], leo_ext[ke]

    N_dev, N_ext = len(age_dev), len(age_ext)

    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)

    t1 = time.time()
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_ec_inv_dev = M_ec_dev - np.mean(M_ec_dev, axis=(1, 2), keepdims=True)
    dM_rev_dev = (M_eo_dev - M_ec_dev).astype(np.float64)  # REVERSE: EO - EC!

    M_ec_ext = s7.compute_mean_log_stft_45(X_ec_ext, lec_ext)
    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_ec_inv_ext = M_ec_ext - np.mean(M_ec_ext, axis=(1, 2), keepdims=True)

    W_ec_dev = s7.extract_welch_and_morphology(X_ec_dev, lec_dev)
    W_eo_dev = s7.extract_welch_and_morphology(X_eo_dev, leo_dev)
    W_ec_ext = s7.extract_welch_and_morphology(X_ec_ext, lec_ext)
    W_eo_ext = s7.extract_welch_and_morphology(X_eo_ext, leo_ext)

    Z_ep_ec_dev, Z_lb_ec_dev = s7.encode_frozen_fms(X_ec_dev, lec_dev, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    Z_ep_eo_dev, Z_lb_eo_dev = s7.encode_frozen_fms(X_eo_dev, leo_dev, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    Z_ep_ec_ext, Z_lb_ec_ext = s7.encode_frozen_fms(X_ec_ext, lec_ext, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    Z_ep_eo_ext, Z_lb_eo_ext = s7.encode_frozen_fms(X_eo_ext, leo_ext, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
    print(f"Precomputed STFT + Welch + Frozen FMs (dev={N_dev}, ext={N_ext}) in {time.time()-t1:.1f}s.", flush=True)

    pooled_age_dev = {bb: {a: np.zeros(N_dev, dtype=np.float64) for a in ARMS} for bb in BACKBONES}
    pooled_sex_dev = {bb: {a: np.zeros(N_dev, dtype=np.float64) for a in ARMS} for bb in BACKBONES}
    per_cohort_dev: dict[str, Any] = {}
    tdbrain_clin_cache: dict[str, Any] = {}

    # =========================================================================
    # PART A: STRICT 4-COHORT DEV LOCO (`Train EO -> Test EC`)
    # =========================================================================
    for tgt_c in s7.DEV_COHORTS:
        tc = time.time()
        src_m, tgt_m = c_dev != tgt_c, c_dev == tgt_c
        c_src = c_dev[src_m]
        n_t = int(np.sum(tgt_m))

        X_inv_s = M_ec_inv_dev[src_m].reshape(-1, 720).astype(np.float64)
        X_inv_t = M_ec_inv_dev[tgt_m].reshape(-1, 720).astype(np.float64)
        Y_dm_s = dM_rev_dev[src_m].reshape(-1, 720)
        m_eq_rev = s7.fit_ridge_loco_cv(X_inv_s, Y_dm_s, c_src, equal_cohort=True)
        dM_t = s7.predict_ridge(m_eq_rev, X_inv_t).reshape(n_t, 16, 45)
        dM_s = s7.predict_ridge(m_eq_rev, X_inv_s).reshape(int(np.sum(src_m)), 16, 45)

        # 1. Baseline_A_rev & Aprime_2_rev
        X_baseA_t = s9.synthesize_baseline_A(X_ec_dev[tgt_m], lec_dev[tgt_m], dM_t)
        X_ap2_s = synthesize_Aprime_2_rev(X_ec_dev[src_m], lec_dev[src_m], dM_s)
        X_ap2_t = synthesize_Aprime_2_rev(X_ec_dev[tgt_m], lec_dev[tgt_m], dM_t)

        # 2. Source-trained reverse DeepFilterNet (paired Aprime_2_rev_src -> true X_eo_src, 100% FM/task-blind!)
        m_df_base = s7.train_deepfilternet(X_ap2_s, X_eo_dev[src_m], c_src, device, use_id_gate=False, epochs=epochs_nn)
        m_df_b1 = s7.train_deepfilternet(X_ap2_s, X_eo_dev[src_m], c_src, device, use_id_gate=True, epochs=epochs_nn)

        X_apB_t = s7.apply_deepfilternet(m_df_base, X_ap2_t, lec_dev[tgt_m], device)
        X_b1_t = s7.apply_deepfilternet(m_df_b1, X_ap2_t, lec_dev[tgt_m], device)

        # 3. B2_RobustGated_rev: unlabeled target-EC dead-zone James-Stein centering -> A'-2_rev -> B1_IDGate_rev
        X_inv_t_gated, gate_diag = compute_robust_ec_ood_gate(X_inv_s, c_src, X_inv_t)
        dM_t_b2 = s7.predict_ridge(m_eq_rev, X_inv_t_gated).reshape(n_t, 16, 45)
        X_ap2_t_b2 = synthesize_Aprime_2_rev(X_ec_dev[tgt_m], lec_dev[tgt_m], dM_t_b2)
        X_b2_t = s7.apply_deepfilternet(m_df_b1, X_ap2_t_b2, lec_dev[tgt_m], device)

        wave_map = {
            "Baseline_A_rev": X_baseA_t,
            "Aprime_2_rev": X_ap2_t,
            "Aprime_plus_B_rev": X_apB_t,
            "B1_IDGate_rev": X_b1_t,
            "B2_RobustGated_rev": X_b2_t,
        }
        W_ec_t = {k: v[tgt_m] for k, v in W_ec_dev.items()}
        W_eo_t = {k: v[tgt_m] for k, v in W_eo_dev.items()}

        W_m, Z_ep_m, Z_lb_m = {}, {}, {}
        # Gate 1 morphology & Gate 2 ID retrieval now evaluated against TRUE EO!
        morph_out = {
            "Oracle_EO": {"kurtosis_mean": round(float(np.mean(W_eo_t["kurtosis"])), 4), "patch64_cv_mean": round(float(np.mean(W_eo_t["patch64_cv"])), 4)},
            "Direct_EC": s7.morph_and_g1(W_ec_t, W_ec_t, W_eo_t),
        }
        id_out = {
            "Direct_EC": {
                "welch165": s7.id_retrieval(W_ec_t["feat_165"], W_eo_t["feat_165"]),
                "eegpt": s7.id_retrieval(Z_ep_ec_dev[tgt_m], Z_ep_eo_dev[tgt_m]),
                "labram": s7.id_retrieval(Z_lb_ec_dev[tgt_m], Z_lb_eo_dev[tgt_m]),
            }
        }
        for mn in METHODS:
            W_m[mn] = s7.extract_welch_and_morphology(wave_map[mn], lec_dev[tgt_m])
            Z_ep_m[mn], Z_lb_m[mn] = s7.encode_frozen_fms(wave_map[mn], lec_dev[tgt_m], lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)
            morph_out[mn] = s7.morph_and_g1(W_m[mn], W_ec_t, W_eo_t)
            id_out[mn] = {
                "welch165": s7.id_retrieval(W_m[mn]["feat_165"], W_eo_t["feat_165"]),
                "eegpt": s7.id_retrieval(Z_ep_m[mn], Z_ep_eo_dev[tgt_m]),
                "labram": s7.id_retrieval(Z_lb_m[mn], Z_lb_eo_dev[tgt_m]),
            }

        bb_data = {
            "welch_165d": (W_eo_dev["feat_165"][src_m], W_ec_dev["feat_165"][src_m], W_eo_t["feat_165"], W_ec_t["feat_165"], {mn: W_m[mn]["feat_165"] for mn in METHODS}),
            "welch_si85d": (W_eo_dev["feat_si85"][src_m], W_ec_dev["feat_si85"][src_m], W_eo_t["feat_si85"], W_ec_t["feat_si85"], {mn: W_m[mn]["feat_si85"] for mn in METHODS}),
            "frozen_eegpt": (Z_ep_eo_dev[src_m], Z_ep_ec_dev[src_m], Z_ep_eo_dev[tgt_m], Z_ep_ec_dev[tgt_m], Z_ep_m),
            "frozen_labram": (Z_lb_eo_dev[src_m], Z_lb_ec_dev[src_m], Z_lb_eo_dev[tgt_m], Z_lb_ec_dev[tgt_m], Z_lb_m),
        }
        if tgt_c == "tdbrain":
            tdbrain_clin_cache = {
                "labels": lbl_dev[tgt_m],
                "bb_data": {
                    bb: (F_eo_t, F_ec_t, F_m_dict, np.mean(F_eo_s - F_ec_s, axis=0))
                    for bb, (F_eo_s, F_ec_s, F_eo_t, F_ec_t, F_m_dict) in bb_data.items()
                },
            }

        g3_age_c, g3_sex_c = {}, {}
        for bb, (F_eo_s, F_ec_s, F_eo_t, F_ec_t, F_m_dict) in bb_data.items():
            # Train strictly on SOURCE EO -> Test on TARGET EC / Edited-EC!
            feat_shift_rev = np.mean(F_eo_s - F_ec_s, axis=0)
            F_ms = F_ec_t + feat_shift_rev[None, :]

            m_age = s7.fit_ridge_loco_cv(F_eo_s, age_dev[src_m], c_src, equal_cohort=False)
            p_age = {"Oracle_EO": s7.predict_ridge(m_age, F_eo_t), "Direct_EC": s7.predict_ridge(m_age, F_ec_t), "Feat_MeanShift_rev": s7.predict_ridge(m_age, F_ms)}
            for mn in METHODS:
                p_age[mn] = s7.predict_ridge(m_age, F_m_dict[mn])
            for ak, pv in p_age.items():
                pooled_age_dev[bb][ak][tgt_m] = pv
            g3_age_c[bb] = {ak: s7.eval_age(age_dev[tgt_m], p_age[ak], p_age["Oracle_EO"]) for ak in ARMS}

            clf_s, mu_s, sd_s, _ = fit_eo_logistic_cv(F_eo_s, male_dev[src_m], seed=SEED)
            p_sex = {"Oracle_EO": predict_proba_scaled(clf_s, mu_s, sd_s, F_eo_t), "Direct_EC": predict_proba_scaled(clf_s, mu_s, sd_s, F_ec_t), "Feat_MeanShift_rev": predict_proba_scaled(clf_s, mu_s, sd_s, F_ms)}
            for mn in METHODS:
                p_sex[mn] = predict_proba_scaled(clf_s, mu_s, sd_s, F_m_dict[mn])
            for ak, pv in p_sex.items():
                pooled_sex_dev[bb][ak][tgt_m] = pv
            g3_sex_c[bb] = {ak: eval_clf(male_dev[tgt_m], p_sex[ak], p_sex["Oracle_EO"]) for ak in ARMS}

        per_cohort_dev[tgt_c] = {"n": n_t, "b2_gate_diag": gate_diag, "morph_g1": morph_out, "id_g2": id_out, "gate3_age": g3_age_c, "gate3_sex": g3_sex_c}
        print(
            f"  [DEV4_REV {tgt_c:8s} n={n_t:4d}, {time.time()-tc:6.1f}s, alpha={gate_diag['alpha_spec']:.2f}] "
            f"Age MAE w165: EO={g3_age_c['welch_165d']['Oracle_EO']['mae']:.2f} EC={g3_age_c['welch_165d']['Direct_EC']['mae']:.2f} B2={g3_age_c['welch_165d']['B2_RobustGated_rev']['mae']:.2f} | "
            f"EEGPT: EO={g3_age_c['frozen_eegpt']['Oracle_EO']['mae']:.2f} EC={g3_age_c['frozen_eegpt']['Direct_EC']['mae']:.2f} B2={g3_age_c['frozen_eegpt']['B2_RobustGated_rev']['mae']:.2f} | "
            f"LaBraM: EO={g3_age_c['frozen_labram']['Oracle_EO']['mae']:.2f} EC={g3_age_c['frozen_labram']['Direct_EC']['mae']:.2f} B2={g3_age_c['frozen_labram']['B2_RobustGated_rev']['mae']:.2f}",
            flush=True,
        )

    # =========================================================================
    # PART B: ONE-SHOT LOCKED EXT5 BLIND TEST (`Train EO -> Test EC`, N=260)
    # =========================================================================
    t_ext = time.time()
    X_inv_all = M_ec_inv_dev.reshape(-1, 720).astype(np.float64)
    X_inv_ext = M_ec_inv_ext.reshape(-1, 720).astype(np.float64)
    m_eq_all = s7.fit_ridge_loco_cv(X_inv_all, dM_rev_dev.reshape(-1, 720), c_dev, equal_cohort=True)
    dM_all = s7.predict_ridge(m_eq_all, X_inv_all).reshape(N_dev, 16, 45)
    dM_ext = s7.predict_ridge(m_eq_all, X_inv_ext).reshape(N_ext, 16, 45)

    X_baseA_ext = s9.synthesize_baseline_A(X_ec_ext, lec_ext, dM_ext)
    X_ap2_all = synthesize_Aprime_2_rev(X_ec_dev, lec_dev, dM_all)
    X_ap2_ext = synthesize_Aprime_2_rev(X_ec_ext, lec_ext, dM_ext)

    m_df_base_all = s7.train_deepfilternet(X_ap2_all, X_eo_dev, c_dev, device, use_id_gate=False, epochs=epochs_nn)
    m_df_b1_all = s7.train_deepfilternet(X_ap2_all, X_eo_dev, c_dev, device, use_id_gate=True, epochs=epochs_nn)

    X_apB_ext = s7.apply_deepfilternet(m_df_base_all, X_ap2_ext, lec_ext, device)
    X_b1_ext = s7.apply_deepfilternet(m_df_b1_all, X_ap2_ext, lec_ext, device)

    X_b2_ext = np.zeros_like(X_ap2_ext)
    ext_gate_diags: dict[str, dict[str, float]] = {}
    for ec in s7.EXT_COHORTS:
        em = c_ext == ec
        n_e = int(np.sum(em))
        X_inv_e_gated, gd = compute_robust_ec_ood_gate(X_inv_all, c_dev, X_inv_ext[em])
        ext_gate_diags[ec] = gd
        dM_e_b2 = s7.predict_ridge(m_eq_all, X_inv_e_gated).reshape(n_e, 16, 45)
        X_ap2_e_b2 = synthesize_Aprime_2_rev(X_ec_ext[em], lec_ext[em], dM_e_b2)
        X_b2_ext[em] = s7.apply_deepfilternet(m_df_b1_all, X_ap2_e_b2, lec_ext[em], device)

    wave_ext = {
        "Baseline_A_rev": X_baseA_ext,
        "Aprime_2_rev": X_ap2_ext,
        "Aprime_plus_B_rev": X_apB_ext,
        "B1_IDGate_rev": X_b1_ext,
        "B2_RobustGated_rev": X_b2_ext,
    }
    W_ext_m, Z_ep_ext_m, Z_lb_ext_m = {}, {}, {}
    for mn in METHODS:
        W_ext_m[mn] = s7.extract_welch_and_morphology(wave_ext[mn], lec_ext)
        Z_ep_ext_m[mn], Z_lb_ext_m[mn] = s7.encode_frozen_fms(wave_ext[mn], lec_ext, lb_model, lb_chans, ep_model, ep_cids, m_200_256, device)

    ext_bb_data = {
        "welch_165d": (W_eo_dev["feat_165"], W_ec_dev["feat_165"], W_eo_ext["feat_165"], W_ec_ext["feat_165"], {mn: W_ext_m[mn]["feat_165"] for mn in METHODS}),
        "welch_si85d": (W_eo_dev["feat_si85"], W_ec_dev["feat_si85"], W_eo_ext["feat_si85"], W_ec_ext["feat_si85"], {mn: W_ext_m[mn]["feat_si85"] for mn in METHODS}),
        "frozen_eegpt": (Z_ep_eo_dev, Z_ep_ec_dev, Z_ep_eo_ext, Z_ep_ec_ext, Z_ep_ext_m),
        "frozen_labram": (Z_lb_eo_dev, Z_lb_ec_dev, Z_lb_eo_ext, Z_lb_ec_ext, Z_lb_ext_m),
    }
    pooled_age_ext = {bb: {} for bb in BACKBONES}
    pooled_sex_ext = {bb: {} for bb in BACKBONES}
    for bb, (F_eo_s, F_ec_s, F_eo_e, F_ec_e, F_m_dict) in ext_bb_data.items():
        feat_shift_rev = np.mean(F_eo_s - F_ec_s, axis=0)
        F_ms = F_ec_e + feat_shift_rev[None, :]
        m_age = s7.fit_ridge_loco_cv(F_eo_s, age_dev, c_dev, equal_cohort=False)
        pooled_age_ext[bb] = {
            "Oracle_EO": s7.predict_ridge(m_age, F_eo_e),
            "Direct_EC": s7.predict_ridge(m_age, F_ec_e),
            "Feat_MeanShift_rev": s7.predict_ridge(m_age, F_ms),
            **{mn: s7.predict_ridge(m_age, F_m_dict[mn]) for mn in METHODS},
        }
        clf_s, mu_s, sd_s, _ = fit_eo_logistic_cv(F_eo_s, male_dev, seed=SEED)
        pooled_sex_ext[bb] = {
            "Oracle_EO": predict_proba_scaled(clf_s, mu_s, sd_s, F_eo_e),
            "Direct_EC": predict_proba_scaled(clf_s, mu_s, sd_s, F_ec_e),
            "Feat_MeanShift_rev": predict_proba_scaled(clf_s, mu_s, sd_s, F_ms),
            **{mn: predict_proba_scaled(clf_s, mu_s, sd_s, F_m_dict[mn]) for mn in METHODS},
        }

    ext5_per_cohort = {}
    for ec in s7.EXT_COHORTS:
        em = c_ext == ec
        W_ec_e = {k: v[em] for k, v in W_ec_ext.items()}
        W_eo_e = {k: v[em] for k, v in W_eo_ext.items()}
        ext5_per_cohort[ec] = {
            "n": int(np.sum(em)),
            "b2_gate_diag": ext_gate_diags[ec],
            "morph_g1": {
                "Oracle_EO": {"kurtosis_mean": round(float(np.mean(W_eo_e["kurtosis"])), 4), "patch64_cv_mean": round(float(np.mean(W_eo_e["patch64_cv"])), 4)},
                "Direct_EC": s7.morph_and_g1(W_ec_e, W_ec_e, W_eo_e),
                **{mn: s7.morph_and_g1({k: v[em] for k, v in W_ext_m[mn].items()}, W_ec_e, W_eo_e) for mn in METHODS},
            },
            "id_g2": {
                "Direct_EC": {
                    "welch165": s7.id_retrieval(W_ec_e["feat_165"], W_eo_e["feat_165"]),
                    "eegpt": s7.id_retrieval(Z_ep_ec_ext[em], Z_ep_eo_ext[em]),
                    "labram": s7.id_retrieval(Z_lb_ec_ext[em], Z_lb_eo_ext[em]),
                },
                **{
                    mn: {
                        "welch165": s7.id_retrieval(W_ext_m[mn]["feat_165"][em], W_eo_e["feat_165"]),
                        "eegpt": s7.id_retrieval(Z_ep_ext_m[mn][em], Z_ep_eo_ext[em]),
                        "labram": s7.id_retrieval(Z_lb_ext_m[mn][em], Z_lb_eo_ext[em]),
                    }
                    for mn in METHODS
                },
            },
            "gate3_age": {bb: {ak: s7.eval_age(age_ext[em], pooled_age_ext[bb][ak][em], pooled_age_ext[bb]["Oracle_EO"][em]) for ak in ARMS} for bb in BACKBONES},
        }
    print(f"Finished ONE-SHOT EXT5 Reverse Blind Test (N={N_ext}) in {time.time()-t_ext:.1f}s.", flush=True)

    # =========================================================================
    # PART C: CLINICAL 5-FOLD PERSON-STRATIFIED CV (`Train EO -> Test EC`)
    # =========================================================================
    clinical_results: dict[str, Any] = {}
    td_lbl = tdbrain_clin_cache["labels"]
    for task_name, pos_lbl in (("tdbrain_ADHD_vs_HC", "ADHD"), ("tdbrain_MDD_vs_HC", "MDD")):
        tm = (td_lbl == pos_lbl) | (td_lbl == "HC")
        y_task = (td_lbl[tm] == pos_lbl).astype(int)
        clinical_results[task_name] = {"n": int(np.sum(tm)), "n_pos": int(np.sum(y_task == 1)), "n_neg": int(np.sum(y_task == 0)), "editor_source": "3-source LOCO (dortmund+lemon+ds007987)", "backbones": {}}
        for bb in BACKBONES:
            F_eo_t, F_ec_t, F_m_dict, fshift = tdbrain_clin_cache["bb_data"][bb]
            clinical_results[task_name]["backbones"][bb] = eval_clinical_5fold_rev(
                y_task, F_eo_t[tm], F_ec_t[tm], {mn: F_m_dict[mn][tm] for mn in METHODS}, fshift, n_boot
            )

    # ds003490_PD_vs_HC (0% FM exposure, DEV4 zero-shot reverse editor)
    pd_m = (c_ext == "ds003490") & ((lbl_ext == "PARKINSON") | (lbl_ext == "HC"))
    y_pd = (lbl_ext[pd_m] == "PARKINSON").astype(int)
    clinical_results["ds003490_PD_vs_HC"] = {"n": int(np.sum(pd_m)), "n_pos": int(np.sum(y_pd == 1)), "n_neg": int(np.sum(y_pd == 0)), "editor_source": "DEV4 zero-shot (0% FM exposure)", "backbones": {}}
    for bb in BACKBONES:
        F_eo_s, F_ec_s, F_eo_e, F_ec_e, F_m_dict = ext_bb_data[bb]
        fshift = np.mean(F_eo_s - F_ec_s, axis=0)
        clinical_results["ds003490_PD_vs_HC"]["backbones"][bb] = eval_clinical_5fold_rev(
            y_pd, F_eo_e[pd_m], F_ec_e[pd_m], {mn: F_m_dict[mn][pd_m] for mn in METHODS}, fshift, n_boot
        )

    # =========================================================================
    # SUMMARIES + 2,000-DRAW PAIRED BOOTSTRAP 95% CIs
    # =========================================================================
    def summarize_split(per_c: dict, pooled_age: dict, pooled_sex: dict, y_age: np.ndarray, y_sex: np.ndarray, cohs: list[str]) -> dict[str, Any]:
        macro_morph = {}
        for mn in ("Direct_EC", *METHODS):
            macro_morph[mn] = {
                "kurtosis": round(float(np.mean([per_c[c]["morph_g1"][mn]["kurtosis_mean"] for c in cohs])), 3),
                "patch64_cv": round(float(np.mean([per_c[c]["morph_g1"][mn]["patch64_cv_mean"] for c in cohs])), 3),
                "topo_r": round(float(np.nanmean([per_c[c]["morph_g1"][mn]["wholebrain_80d_topo_r"] for c in cohs])), 4),
                "med_rms_err": round(float(np.mean([per_c[c]["morph_g1"][mn]["uv_rms_rel_err_median"] for c in cohs])), 4),
                "id_eegpt_t1": round(float(np.mean([per_c[c]["id_g2"][mn]["eegpt"]["top1"] for c in cohs])), 4),
                "id_eegpt_t5": round(float(np.mean([per_c[c]["id_g2"][mn]["eegpt"]["top5"] for c in cohs])), 4),
                "id_labram_t1": round(float(np.mean([per_c[c]["id_g2"][mn]["labram"]["top1"] for c in cohs])), 4),
            }
        g3_age, g3_sex = {}, {}
        for bb in BACKBONES:
            pa = pooled_age[bb]
            res_a = {ak: s7.eval_age(y_age, pa[ak], pa["Oracle_EO"]) for ak in ARMS}
            drop = res_a["Direct_EC"]["mae"] - res_a["Oracle_EO"]["mae"]
            for ak in ("Feat_MeanShift_rev", *METHODS):
                res_a[ak]["pct_drop_recovered"] = round(float(100.0 * (res_a["Direct_EC"]["mae"] - res_a[ak]["mae"]) / drop), 1) if drop > 0.05 else None
            boot_a = {
                "B2_vs_DirectEC": s7.paired_boot_mae(y_age, pa["B2_RobustGated_rev"], pa["Direct_EC"], n_boot),
                "B2_vs_FeatMS": s7.paired_boot_mae(y_age, pa["B2_RobustGated_rev"], pa["Feat_MeanShift_rev"], n_boot),
                "B2_vs_AprimeB": s7.paired_boot_mae(y_age, pa["B2_RobustGated_rev"], pa["Aprime_plus_B_rev"], n_boot),
                "B2_vs_B1": s7.paired_boot_mae(y_age, pa["B2_RobustGated_rev"], pa["B1_IDGate_rev"], n_boot),
                "B1_vs_DirectEC": s7.paired_boot_mae(y_age, pa["B1_IDGate_rev"], pa["Direct_EC"], n_boot),
                "AprimeB_vs_DirectEC": s7.paired_boot_mae(y_age, pa["Aprime_plus_B_rev"], pa["Direct_EC"], n_boot),
                "Aprime2_vs_DirectEC": s7.paired_boot_mae(y_age, pa["Aprime_2_rev"], pa["Direct_EC"], n_boot),
            }
            g3_age[bb] = {"pooled": res_a, "boot2000": boot_a}

            ps = pooled_sex[bb]
            res_s = {ak: eval_clf(y_sex, ps[ak], ps["Oracle_EO"]) for ak in ARMS}
            boot_s = {
                "B2_vs_DirectEC": paired_boot_clf(y_sex, ps["B2_RobustGated_rev"], ps["Direct_EC"], ps["Oracle_EO"], n_boot),
                "B2_vs_FeatMS": paired_boot_clf(y_sex, ps["B2_RobustGated_rev"], ps["Feat_MeanShift_rev"], ps["Oracle_EO"], n_boot),
                "AprimeB_vs_DirectEC": paired_boot_clf(y_sex, ps["Aprime_plus_B_rev"], ps["Direct_EC"], ps["Oracle_EO"], n_boot),
                "Aprime2_vs_DirectEC": paired_boot_clf(y_sex, ps["Aprime_2_rev"], ps["Direct_EC"], ps["Oracle_EO"], n_boot),
            }
            g3_sex[bb] = {"pooled": res_s, "boot2000": boot_s}
        return {"morph_and_id_macro": macro_morph, "gate3_age": g3_age, "gate3_sex": g3_sex}

    dev4_sum = summarize_split(per_cohort_dev, pooled_age_dev, pooled_sex_dev, age_dev, male_dev, s7.DEV_COHORTS)
    ext5_sum = summarize_split(ext5_per_cohort, pooled_age_ext, pooled_sex_ext, age_ext, male_ext, s7.EXT_COHORTS)

    out = {
        "protocol": "step12_bidirectional_ec_to_eo_20261202",
        "direction": "EC -> EO (Train EO -> Test EC)",
        "smoke": bool(args.smoke),
        "threads": int(args.threads),
        "epochs_nn": int(epochs_nn),
        "n_boot": int(n_boot),
        "elapsed_sec": round(time.time() - t0, 2),
        "dev4_n": N_dev,
        "ext5_n": N_ext,
        "dev4_summary": dev4_sum,
        "ext5_summary": ext5_sum,
        "clinical_5fold_rev": clinical_results,
        "dev4_per_cohort": per_cohort_dev,
        "ext5_per_cohort": ext5_per_cohort,
    }
    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size} bytes) in {out['elapsed_sec']}s.", flush=True)
    else:
        print(f"SMOKE TEST PASSED in {out['elapsed_sec']}s (JSON not overwritten).", flush=True)

    def _fmt_rec(v):
        return f"{v:+.0f}%" if v is not None else "n/a"

    for tag, sm in (("DEV4 LOCO REVERSE (Train EO -> Test EC)", dev4_sum), ("EXT5 BLIND REVERSE (Train EO -> Test EC)", ext5_sum)):
        print(f"\n================ {tag} ================", flush=True)
        for mn, mv in sm["morph_and_id_macro"].items():
            print(f"  {mn:22s}: kurt={mv['kurtosis']:5.2f} cv64={mv['patch64_cv']:.3f} | ID T1 vs EO: EEGPT={mv['id_eegpt_t1']*100:4.1f}% LaBraM={mv['id_labram_t1']*100:4.1f}%", flush=True)
        print("  --- Brain Age (MAE, rec%) ---", flush=True)
        for bb in BACKBONES:
            p = sm["gate3_age"][bb]["pooled"]
            b = sm["gate3_age"][bb]["boot2000"]
            print(
                f"  Age [{bb:13s}] EO={p['Oracle_EO']['mae']:.2f} | EC={p['Direct_EC']['mae']:.2f} | MS={p['Feat_MeanShift_rev']['mae']:.2f}({_fmt_rec(p['Feat_MeanShift_rev']['pct_drop_recovered'])}) | "
                f"BaseA={p['Baseline_A_rev']['mae']:.2f} | A'2={p['Aprime_2_rev']['mae']:.2f} | A'+B={p['Aprime_plus_B_rev']['mae']:.2f}({_fmt_rec(p['Aprime_plus_B_rev']['pct_drop_recovered'])}) | "
                f"B1={p['B1_IDGate_rev']['mae']:.2f} | B2={p['B2_RobustGated_rev']['mae']:.2f}({_fmt_rec(p['B2_RobustGated_rev']['pct_drop_recovered'])}) | "
                f"B2vsEC={b['B2_vs_DirectEC']['delta_mae']:+.3f}{b['B2_vs_DirectEC']['ci95']} B2vsMS={b['B2_vs_FeatMS']['delta_mae']:+.3f}{b['B2_vs_FeatMS']['ci95']}",
                flush=True,
            )
        print("  --- Sex Classification (AUROC / Brier / dP) ---", flush=True)
        for bb in BACKBONES:
            p = sm["gate3_sex"][bb]["pooled"]
            b = sm["gate3_sex"][bb]["boot2000"]
            print(
                f"  Sex [{bb:13s}] EO={p['Oracle_EO']['auroc']:.3f}/{p['Oracle_EO']['brier']:.3f} | EC={p['Direct_EC']['auroc']:.3f}/{p['Direct_EC']['brier']:.3f}({p['Direct_EC']['delta_p']:+.3f}) | "
                f"MS={p['Feat_MeanShift_rev']['auroc']:.3f}/{p['Feat_MeanShift_rev']['brier']:.3f} | A'+B={p['Aprime_plus_B_rev']['auroc']:.3f}/{p['Aprime_plus_B_rev']['brier']:.3f} | "
                f"B2={p['B2_RobustGated_rev']['auroc']:.3f}/{p['B2_RobustGated_rev']['brier']:.3f}({p['B2_RobustGated_rev']['delta_p']:+.3f}) | "
                f"B2vsEC dAUC={b['B2_vs_DirectEC']['delta_auroc']:+.3f}{b['B2_vs_DirectEC']['auroc_ci95']} dBrier={b['B2_vs_DirectEC']['delta_brier']:+.3f}{b['B2_vs_DirectEC']['brier_ci95']}",
                flush=True,
            )

    print("\n================ CLINICAL 5-FOLD REVERSE (Train EO -> Test EC) ================", flush=True)
    for tn, tv in clinical_results.items():
        print(f"  *** {tn} (n={tv['n']}, pos={tv['n_pos']}, neg={tv['n_neg']}) ***", flush=True)
        for bb in BACKBONES:
            m = tv["backbones"][bb]["metrics"]
            b = tv["backbones"][bb]["boot2000"]
            print(
                f"    [{bb:13s}] EO={m['Oracle_EO']['auroc']:.3f}/{m['Oracle_EO']['brier']:.3f} | EC={m['Direct_EC']['auroc']:.3f}/{m['Direct_EC']['brier']:.3f}({m['Direct_EC']['delta_p']:+.3f}) | "
                f"MS={m['Feat_MeanShift_rev']['auroc']:.3f}/{m['Feat_MeanShift_rev']['brier']:.3f} | A'2={m['Aprime_2_rev']['auroc']:.3f}/{m['Aprime_2_rev']['brier']:.3f} | "
                f"A'+B={m['Aprime_plus_B_rev']['auroc']:.3f}/{m['Aprime_plus_B_rev']['brier']:.3f} | B2={m['B2_RobustGated_rev']['auroc']:.3f}/{m['B2_RobustGated_rev']['brier']:.3f}({m['B2_RobustGated_rev']['delta_p']:+.3f}) | "
                f"B2vsEC dAUC={b['B2_vs_DirectEC']['delta_auroc']:+.3f}{b['B2_vs_DirectEC']['auroc_ci95']} dBrier={b['B2_vs_DirectEC']['delta_brier']:+.3f}{b['B2_vs_DirectEC']['brier_ci95']} d|dP|={b['B2_vs_DirectEC']['delta_abs_dp']:+.3f}{b['B2_vs_DirectEC']['abs_dp_ci95']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
