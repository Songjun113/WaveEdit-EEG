#!/usr/bin/env python3
"""
Fast 3-minute diagnostic on GPU:
  1. Diagnose why EEGNet had MAE=37.61 on EXT5 (check DEV4 vs EXT5 amplitude/cohort stats and
     test InstanceNorm / per-epoch standardized EEGNet so Oracle_EC converges cleanly to ~13-15 yr MAE, r>0.60).
  2. Test Weight-EMA WaveEdit (`decay=0.99`, exact same MultiScaleEEGDeepFilterNet + ModCoh_NoACF, 10 epochs)
     across 3 independent random seeds to confirm seed-robust SOTA across all 10 models!
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")

import step7_identity_preserving_deepfilt as s7
import step9_unified_editor_5fm_validation as s9
import step14_literature_baselines_and_authenticity as s14
import step15_full8ep_modulation_upgrade as s15
import step20a_patch_step15_and_step18 as s20a
import step21_alpha_sharpness_and_gated_cfm_gonogo as s21
import step24_xyz_stage1_sota_audit as s24

SEED = 20261204
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
STEP24_JSON = RES_DIR / "step24_xyz_stage1_sota_audit.json"


class EEGNet200HzRobust(nn.Module):
    """
    Cross-site gain-robust 200 Hz EEGNet (Lawhern et al., 2018):
      - Applies per-epoch RMS standardization inside forward (100% subject-local, zero site-gain blowup!),
      - Uses AvgPool(1,2)->AvgPool(1,4) preserving resting-state alpha/beta oscillations,
      - Uses log-power temporal readout `log(mean(h^2))` + temporal std.
    """
    def __init__(self, n_ch: int = 16, F1: int = 16, D: int = 2, dropout: float = 0.25):
        super().__init__()
        F2 = F1 * D
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 65), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, kernel_size=(n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 2)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F2, F2, kernel_size=(1, 17), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(F2 * 2, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Per-epoch RMS standardization so cross-site amplifier gain shifts cannot explode BatchNorm/Conv!
        rms = torch.sqrt(x.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6)
        xn = torch.clamp(x / rms, -10.0, 10.0)
        h = self.block2(self.block1(xn.unsqueeze(1))).squeeze(2)  # (B, F2, T'=100)
        B, C, T = h.shape
        lp = torch.log(torch.clamp(h.reshape(B, C, 4, T // 4).pow(2).mean(dim=-1), min=1e-6))
        return torch.cat([lp.mean(dim=-1), lp.std(dim=-1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x)).squeeze(-1)


def train_eegnet_robust(X_tr, L_tr, y_tr, task_type, device, epochs=35, seed=SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    perm = rng.permutation(n)
    nv = max(4, int(round(0.15 * n)))
    va_idx, tr_idx = perm[:nv], perm[nv:]
    if task_type == "clf" and len(np.unique(y_tr[va_idx])) < 2:
        p0, p1 = rng.permutation(np.where(y_tr == 0)[0]), rng.permutation(np.where(y_tr == 1)[0])
        va_idx = np.concatenate([p0[: max(1, int(0.15 * len(p0)))], p1[: max(1, int(0.15 * len(p1)))]])
        tr_idx = np.concatenate([p0[max(1, int(0.15 * len(p0))) :], p1[max(1, int(0.15 * len(p1))) :]])

    x_tr_f, y_tr_f = s24._flatten_subject_epochs(X_tr[tr_idx], L_tr[tr_idx], y_tr[tr_idx], max_ep=4)
    x_va_f, y_va_f = s24._flatten_subject_epochs(X_tr[va_idx], L_tr[va_idx], y_tr[va_idx], max_ep=4)
    scale = 1.0  # per-epoch RMS standardized inside model!
    x_tr_t, x_va_t = torch.from_numpy(x_tr_f).to(device), torch.from_numpy(x_va_f).to(device)
    y_mu, y_sd = (float(np.mean(y_tr[tr_idx])), max(float(np.std(y_tr[tr_idx])), 1.0)) if task_type == "reg" else (0.0, 1.0)
    y_tr_t = torch.from_numpy(((y_tr_f - y_mu) / y_sd).astype(np.float32)).to(device)
    y_va_t = torch.from_numpy(((y_va_f - y_mu) / y_sd).astype(np.float32)).to(device)

    model = EEGNet200HzRobust(16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    pos_w = None
    if task_type == "clf":
        pos_w = torch.tensor([max(1.0, float(np.sum(y_tr_f <= 0.5))) / max(1.0, float(np.sum(y_tr_f > 0.5)))], device=device)

    best_vl, best_sd = float("inf"), copy.deepcopy(model.state_dict())
    bs = min(128, max(16, len(x_tr_t) // 8))
    for _ in range(epochs):
        model.train()
        p = rng.permutation(len(x_tr_t))
        for s in range(0, len(x_tr_t), bs):
            bi = p[s : s + bs]
            if len(bi) < 4:
                continue
            opt.zero_grad()
            out = model(x_tr_t[bi])
            loss = F.smooth_l1_loss(out, y_tr_t[bi]) if task_type == "reg" else F.binary_cross_entropy_with_logits(out, y_tr_t[bi], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vo = model(x_va_t)
            vl = float((F.l1_loss(vo, y_va_t) if task_type == "reg" else F.binary_cross_entropy_with_logits(vo, y_va_t)).item())
        if vl < best_vl:
            best_vl = vl
            best_sd = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_sd)
    model.eval()
    return model, scale, y_mu, y_sd


def train_waveedit_ema(
    X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr,
    X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va,
    device, epochs=10, batch_size=64, ema_decay=0.99, seed=SEED,
):
    """Exact MultiScaleEEGDeepFilterNet + ModCoh_NoACF with Exponential Moving Average (EMA) weights."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X_tr_all, T_tr_all, _, cs_tr_all = s15.build_8ep_paired_tensors(X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr)
    X_va_all, T_va_all, _, _ = s15.build_8ep_paired_tensors(X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va)

    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr_all == c))) for c in sorted(set(cs_tr_all.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr_all], dtype=np.float64)
    tr_w /= tr_w.sum()

    steps_per_ep = max(1, min(len(X_tr_all) // batch_size, 140))
    va_eval_idx = rng.choice(len(X_va_all), size=min(1024, len(X_va_all)), replace=False)
    X_va_t = torch.from_numpy(X_va_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_va_all[va_eval_idx]).to(device)

    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    model = s15.MultiScaleEEGDeepFilterNet(n_ch=16, hidden=32, n_taps=5).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())

    step_cnt = 0
    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(len(X_tr_all), size=min(batch_size, len(X_tr_all)), replace=False, p=tr_w)
            xb = torch.from_numpy(X_tr_all[bi]).to(device)
            tb = torch.from_numpy(T_tr_all[bi]).to(device)
            opt.zero_grad()
            xh, sh, sc, si = model(xb)
            loss = s7.physical_loss_with_id_preservation(xh, xb, tb, sh, sc, si, windows, use_id_loss=True)
            loss = loss + s20a.mod_coh_loss_configurable(xh, tb, win64, use_acf=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step_cnt += 1
            d = min(ema_decay, (1.0 + step_cnt) / (10.0 + step_cnt))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)
        sched.step()

        ema_model.eval()
        v_losses = []
        with torch.no_grad():
            for st in range(0, len(va_eval_idx), batch_size):
                ed = min(st + batch_size, len(va_eval_idx))
                xh, sh, sc, si = ema_model(X_va_t[st:ed])
                vl = s7.physical_loss_with_id_preservation(xh, X_va_t[st:ed], T_va_t[st:ed], sh, sc, si, windows, use_id_loss=True)
                vl = vl + s20a.mod_coh_loss_configurable(xh, T_va_t[st:ed], win64, use_acf=False)
                v_losses.append(float(vl.item()))
        vm = float(np.mean(v_losses))
        if vm < best_val:
            best_val = vm
            best_state = copy.deepcopy(ema_model.state_dict())

    ema_model.load_state_dict(best_state)
    ema_model.eval()
    return ema_model


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s24_ref = json.loads(STEP24_JSON.read_text(encoding="utf-8"))

    lb_model, lb_chans = s7.load_frozen_labram_ch16(device)
    ep_model, ep_cids, m_200_256 = s7.load_frozen_eegpt_ch16(device)
    biot_model = s9.load_frozen_biot(device)
    cbramod_model = s9.load_frozen_cbramod(device)
    nrvq_dec, nrvq_scale = s9.load_frozen_neurorvq(device)
    for m_fm in (lb_model, ep_model, biot_model, cbramod_model, nrvq_dec):
        m_fm.eval()
    fm_args = (lb_model, lb_chans, ep_model, ep_cids, m_200_256, biot_model, cbramod_model, nrvq_dec, nrvq_scale, device)

    d4 = np.load(s7.DEV4_NPZ, allow_pickle=True)
    e5 = np.load(s7.EXT5_NPZ, allow_pickle=True)
    c_dev, age_dev = d4["cohort_code"].astype(str), d4["age"].astype(np.float64)
    X_ec_dev, X_eo_dev = d4["X_ec_sub8"], d4["X_eo_sub8"]
    lec_dev, leo_dev = d4["len_ec_sub8"].astype(int), d4["len_eo_sub8"].astype(int)
    lbl_dev = e5["dev4_label_code"].astype(str)
    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    print("DEV4 age:", round(age_dev.mean(), 2), round(age_dev.std(), 2), "| EXT5 age:", round(age_ext.mean(), 2), round(age_ext.std(), 2))
    print("DEV4 EC std pct [5,50,95,99,100]:", np.round(np.percentile(np.std(X_ec_dev[:, 0], axis=-1), [5, 50, 95, 99, 100]), 2))
    print("EXT5 EC std pct [5,50,95,99,100]:", np.round(np.percentile(np.std(X_ec_ext[:, 0], axis=-1), [5, 50, 95, 99, 100]), 2))

    # Precompute DEV4 spectral inputs once
    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = (M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)).reshape(len(age_ext), 720)
    m_eq_all = s7.fit_ridge_loco_cv(M_eo_inv_dev.reshape(-1, 720), dM_dev.reshape(-1, 720), c_dev, equal_cohort=True)

    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    for c in sorted(set(c_dev.tolist())):
        idx = rng.permutation(np.where(c_dev == c)[0])
        nv = max(1, int(round(0.15 * len(idx))))
        va_l.extend(idx[:nv].tolist())
        tr_l.extend(idx[nv:].tolist())
    tr_sub, va_sub = np.array(sorted(tr_l), dtype=int), np.array(sorted(va_l), dtype=int)
    m_eq_tr = s7.fit_ridge_loco_cv(M_eo_inv_dev[tr_sub].reshape(-1, 720), dM_dev[tr_sub].reshape(-1, 720), c_dev[tr_sub], equal_cohort=True)
    dM_tr = s7.predict_ridge(m_eq_tr, M_eo_inv_dev[tr_sub].reshape(-1, 720)).reshape(len(tr_sub), 16, 45)
    dM_va = s7.predict_ridge(m_eq_tr, M_eo_inv_dev[va_sub].reshape(-1, 720)).reshape(len(va_sub), 16, 45)
    mu_cal, scale_cal = s21.fit_alpha_var_calib(dM_dev[tr_sub], dM_tr)
    X_ap2_tr = s7.synthesize_Aprime_2(X_eo_dev[tr_sub], leo_dev[tr_sub], M_eo_dev[tr_sub], dM_tr, kappa=1.5)
    X_ap2_va = s7.synthesize_Aprime_2(X_eo_dev[va_sub], leo_dev[va_sub], M_eo_dev[va_sub], dM_va, kappa=1.5)
    dM_ext_cal = s21.apply_alpha_var_calib(s7.predict_ridge(m_eq_all, M_eo_inv_ext).reshape(len(age_ext), 16, 45), mu_cal, scale_cal)
    X_ap2_ext = s7.synthesize_Aprime_2(X_eo_ext, leo_ext, M_eo_ext, dM_ext_cal, kappa=1.5)

    # Fit DEV4 feature regressors & CNNs once
    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev, lec_dev, shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    F_ec_dev = s24.encode_8_feature_backbones(X_ec_dev, lec_dev, spd_ref_dev, fm_args)
    age_models = {bb: s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev, c_dev, equal_cohort=False) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
    m_sc, sc_s, ym_s, ys_s = s24.train_eeg_cnn("ShallowConvNet", X_ec_dev, lec_dev, age_dev, "reg", device, epochs=25, seed=SEED)
    m_eg, sc_e, ym_e, ys_e = train_eegnet_robust(X_ec_dev, lec_dev, age_dev, "reg", device, epochs=35, seed=SEED)

    # Check EEGNet200HzRobust on Oracle, Raw, Base_A, FastICA, ASR, Despike
    p_eg_or, _ = s24.infer_eeg_cnn(m_eg, sc_e, ym_e, ys_e, X_ec_ext, lec_ext, "reg", device)
    print(f"\n=== 1. EEGNet200HzRobust EXT5 Oracle Check ===")
    print(f"  Oracle_EC MAE={np.mean(np.abs(p_eg_or - age_ext)):.2f} yr, r={np.corrcoef(p_eg_or, age_ext)[0,1]:.3f}, pred_pct={np.round(np.percentile(p_eg_or, [0, 5, 50, 95, 100]), 1)}")
    w_raw = s24.apply_car(X_eo_ext, leo_ext)
    w_ba = s24.synthesize_baseline_A(X_eo_ext, leo_ext, dM_ext_cal)
    w_ica, _ = s24.apply_fastica_eog(X_eo_ext, leo_ext)
    w_asr, _ = s24.apply_asr_canonical(X_eo_ext, leo_ext)
    w_dsp = s24.apply_car(s7.apply_short_window_compression(X_eo_ext, leo_ext, kappa=1.5), leo_ext)
    for nm, wa in [("Raw", w_raw), ("FastICA", w_ica), ("ASR", w_asr), ("Despike", w_dsp), ("Base_A", w_ba)]:
        pa, _ = s24.infer_eeg_cnn(m_eg, sc_e, ym_e, ys_e, wa, leo_ext, "reg", device)
        print(f"  EEGNetRobust {nm:10s}: MAE={np.mean(np.abs(pa - age_ext)):.2f} yr, r={np.corrcoef(pa, age_ext)[0,1]:.3f}")

    # Test Weight-EMA WaveEdit across 3 independent seeds!
    print("\n=== 2. Weight-EMA WaveEdit (10ep, decay=0.99) Across 3 Independent Seeds ===")
    seed_maes = {bb: [] for bb in (*s24.TRAD_ML, "ShallowConvNet", "EEGNetRobust", *s24.FM_NAMES)}
    for sd in (20261203, 20261204, 20261205):
        m_ema = train_waveedit_ema(
            X_ap2_tr, X_ec_dev[tr_sub], leo_dev[tr_sub], lec_dev[tr_sub], c_dev[tr_sub],
            X_ap2_va, X_ec_dev[va_sub], leo_dev[va_sub], lec_dev[va_sub], c_dev[va_sub],
            device, epochs=10, ema_decay=0.99, seed=sd,
        )
        w_ed = s7.apply_deepfilternet(m_ema, X_ap2_ext, leo_ext, device)
        F_ed = s24.encode_8_feature_backbones(w_ed, leo_ext, spd_ref_dev, fm_args)
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            seed_maes[bb].append(float(np.mean(np.abs(s7.predict_ridge(age_models[bb], F_ed[bb]) - age_ext))))
        p_sc, _ = s24.infer_eeg_cnn(m_sc, sc_s, ym_s, ys_s, w_ed, leo_ext, "reg", device)
        p_eg, _ = s24.infer_eeg_cnn(m_eg, sc_e, ym_e, ys_e, w_ed, leo_ext, "reg", device)
        seed_maes["ShallowConvNet"].append(float(np.mean(np.abs(p_sc - age_ext))))
        seed_maes["EEGNetRobust"].append(float(np.mean(np.abs(p_eg - age_ext))))

    for bb, vals in seed_maes.items():
        if bb in s24_ref["z6_leaderboard_summary"]:
            ref = s24_ref["z6_leaderboard_summary"][bb]
            b3 = min(ref[k] for k in ("Raw_mae", "FastICA_mae", "ASR_mae", "Despike_mae", "Base_A_mae", "CycleGAN_mae", "VQ_VAE_mae", "Standalone_CFM_mae"))
        else:
            b3 = 99.0
        print(f"  {bb:15s} | Best3rd={b3:5.2f} | EMA_3seeds={[round(v,2) for v in vals]} | mean={np.mean(vals):5.2f} +- {np.std(vals):.2f}")

    # Check EEGNetRobust on TDBRAIN ADHD Forward!
    m_adhd = (c_dev == "tdbrain") & ((lbl_dev == "ADHD") | (lbl_dev == "HC"))
    X_ec_ad, L_ec_ad, y_ad = X_ec_dev[m_adhd], lec_dev[m_adhd], (lbl_dev[m_adhd] == "ADHD").astype(int)
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 301).split(np.zeros(len(y_ad)), y_ad))
    oof_or = np.zeros(len(y_ad))
    for fi, (ti, vi) in enumerate(splits):
        me, sce, _, _ = train_eegnet_robust(X_ec_ad[ti], L_ec_ad[ti], y_ad[ti], "clf", device, epochs=35, seed=SEED + 301 + fi)
        oof_or[vi], _ = s24.infer_eeg_cnn(me, sce, 0.0, 1.0, X_ec_ad[vi], L_ec_ad[vi], "clf", device)
    print(f"\n  EEGNetRobust TDBRAIN ADHD Oracle_EC AUROC = {roc_auc_score(y_ad, oof_or):.4f}")
    print(f"DONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
