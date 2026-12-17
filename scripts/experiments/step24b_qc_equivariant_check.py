#!/usr/bin/env python3
"""
Fast 3-minute GPU verification of the #1 root cause found in DEV4:
  - 26 DEV4 EC epochs (up to 10,331 uV std!) and 27 DEV4 EO epochs (up to 6,304 uV std!) are rail-saturated
    hardware artifacts (0.15% of DEV4 epochs) that poisoned WaveEdit gradients & blew up EEGNet BatchNorm!
  - Tests `WaveEdit-v2 (Rail-QC + Scale-Equivariant MultiScaleDFN + Weight-EMA)` across 3 independent seeds
    on ALL 10 models (`Z6_EXT5`, including `EEGNetRobust` = 11.16 yr Oracle!) + `SPD Manifold` + `Neurophys`.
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
import torch
import torch.nn as nn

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
import step24b_diag_eegnet_and_ema as d_eg

SEED = 20261204
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
STEP24_JSON = RES_DIR / "step24_xyz_stage1_sota_audit.json"


class ScaleEquivariantWaveEdit(nn.Module):
    """Exact MultiScaleEEGDeepFilterNet wrapped with exact input-RMS scale equivariance: f(c*x) == c*f(x)."""
    def __init__(self, n_ch: int = 16, hidden: int = 32, n_taps: int = 5):
        super().__init__()
        self.core = s15.MultiScaleEEGDeepFilterNet(n_ch=n_ch, hidden=hidden, n_taps=n_taps)

    def forward(self, x_in: torch.Tensor):
        rms = torch.sqrt(x_in.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6).clamp(min=1e-3)
        xn = x_in / rms
        xh_n, sh_n, sc_n, si_n = self.core(xn)
        # Return scaled waveform + normalized STFTs (exact scale equivariance!)
        return xh_n * rms, sh_n, sc_n, si_n, rms


def filter_rail_outliers(X_in: np.ndarray, T_tgt: np.ndarray, cs: np.ndarray, max_std: float = 100.0, min_std: float = 0.5):
    s_in = np.std(X_in, axis=(1, 2))
    s_tg = np.std(T_tgt, axis=(1, 2))
    ok = (s_in >= min_std) & (s_in <= max_std) & (s_tg >= min_std) & (s_tg <= max_std) & np.all(np.isfinite(X_in), axis=(1, 2)) & np.all(np.isfinite(T_tgt), axis=(1, 2))
    return X_in[ok], T_tgt[ok], cs[ok], int(len(ok) - ok.sum())


def train_waveedit_qc_equiv(
    X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr,
    X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va,
    device, epochs=12, batch_size=64, ema_decay=0.99, seed=SEED,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X_tr_raw, T_tr_raw, _, cs_tr_raw = s15.build_8ep_paired_tensors(X_in_tr, X_tgt_tr, L_in_tr, L_tgt_tr, c_tr)
    X_va_raw, T_va_raw, _, cs_va_raw = s15.build_8ep_paired_tensors(X_in_va, X_tgt_va, L_in_va, L_tgt_va, c_va)

    X_tr_all, T_tr_all, cs_tr_all, n_drop_tr = filter_rail_outliers(X_tr_raw, T_tr_raw, cs_tr_raw)
    X_va_all, T_va_all, _, n_drop_va = filter_rail_outliers(X_va_raw, T_va_raw, cs_va_raw)

    w_map = {c: 1.0 / max(1, int(np.sum(cs_tr_all == c))) for c in sorted(set(cs_tr_all.tolist()))}
    tr_w = np.array([w_map[c] for c in cs_tr_all], dtype=np.float64)
    tr_w /= tr_w.sum()

    steps_per_ep = max(1, min(len(X_tr_all) // batch_size, 140))
    va_eval_idx = rng.choice(len(X_va_all), size=min(1024, len(X_va_all)), replace=False)
    X_va_t = torch.from_numpy(X_va_all[va_eval_idx]).to(device)
    T_va_t = torch.from_numpy(T_va_all[va_eval_idx]).to(device)

    windows = {nfft: torch.hann_window(nfft, device=device) for nfft in (64, 128, 200)}
    win64 = windows[64]

    model = ScaleEquivariantWaveEdit(n_ch=16, hidden=32, n_taps=5).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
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
            xh, sh_n, sc_n, si_n, rms = model(xb)
            # Loss computed in input-RMS-normalized space -> exact scale equivariance & preserves target/input RMS ratio!
            xh_n, xb_n, tb_n = xh / rms, xb / rms, tb / rms
            loss = s7.physical_loss_with_id_preservation(xh_n, xb_n, tb_n, sh_n, sc_n, si_n, windows, use_id_loss=True)
            loss = loss + s20a.mod_coh_loss_configurable(xh_n, tb_n, win64, use_acf=False)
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
                xh, sh_n, sc_n, si_n, rms = ema_model(X_va_t[st:ed])
                xh_n, xb_n, tb_n = xh / rms, X_va_t[st:ed] / rms, T_va_t[st:ed] / rms
                vl = s7.physical_loss_with_id_preservation(xh_n, xb_n, tb_n, sh_n, sc_n, si_n, windows, use_id_loss=True)
                vl = vl + s20a.mod_coh_loss_configurable(xh_n, tb_n, win64, use_acf=False)
                v_losses.append(float(vl.item()))
        vm = float(np.mean(v_losses))
        if vm < best_val:
            best_val = vm
            best_state = copy.deepcopy(ema_model.state_dict())

    ema_model.load_state_dict(best_state)
    ema_model.eval()
    return ema_model, n_drop_tr, n_drop_va


@torch.no_grad()
def apply_waveedit_equiv(model: ScaleEquivariantWaveEdit, X_ep: np.ndarray, lengths: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    N = X_ep.shape[0]
    X_out = np.zeros_like(X_ep, dtype=np.float32)
    for i in range(0, N, 32):
        j = min(i + 32, N)
        chunks, offs = [], [0]
        for k in range(i, j):
            L = int(lengths[k])
            if L > 0:
                x = X_ep[k, :L].astype(np.float32)
                chunks.append(x - np.mean(x, axis=1, keepdims=True))
            offs.append(offs[-1] + L)
        if not chunks:
            continue
        xb = torch.from_numpy(np.concatenate(chunks, axis=0)).to(device)
        xh, _, _, _, _ = model(xb)
        xh_np = xh.cpu().numpy().astype(np.float32)
        for il, k in enumerate(range(i, j)):
            s0, s1 = offs[il], offs[il + 1]
            if s1 > s0:
                X_out[k, : s1 - s0] = xh_np[s0:s1]
    return X_out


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
    c_ext, age_ext = e5["cohort_code"].astype(str), e5["age"].astype(np.float64)
    X_ec_ext, X_eo_ext = e5["X_ec_sub8"], e5["X_eo_sub8"]
    lec_ext, leo_ext = e5["len_ec_sub8"].astype(int), e5["len_eo_sub8"].astype(int)

    # Also drop rail-saturated DEV4 subjects from upstream spectral Ridge fitting ONLY (<= 100 uV std per subj)
    sec_subj = np.array([float(np.max(np.std(X_ec_dev[i, :max(1, lec_dev[i])], axis=(1, 2)))) for i in range(len(age_dev))])
    seo_subj = np.array([float(np.max(np.std(X_eo_dev[i, :max(1, leo_dev[i])], axis=(1, 2)))) for i in range(len(age_dev))])
    ok_subj = (sec_subj <= 100.0) & (seo_subj <= 100.0) & (sec_subj >= 0.5) & (seo_subj >= 0.5)
    print(f"DEV4 rail-saturation QC: kept {int(ok_subj.sum())}/{len(ok_subj)} subjects ({int((~ok_subj).sum())} dropped from editor fit)")

    M_ec_dev = s7.compute_mean_log_stft_45(X_ec_dev, lec_dev)
    M_eo_dev = s7.compute_mean_log_stft_45(X_eo_dev, leo_dev)
    M_eo_inv_dev = M_eo_dev - np.mean(M_eo_dev, axis=(1, 2), keepdims=True)
    dM_dev = (M_ec_dev - M_eo_dev).astype(np.float64)
    M_eo_ext = s7.compute_mean_log_stft_45(X_eo_ext, leo_ext)
    M_eo_inv_ext = (M_eo_ext - np.mean(M_eo_ext, axis=(1, 2), keepdims=True)).reshape(len(age_ext), 720)

    # Fit upstream Ridge on rail-clean DEV4 subjects
    m_eq_all = s7.fit_ridge_loco_cv(M_eo_inv_dev[ok_subj].reshape(-1, 720), dM_dev[ok_subj].reshape(-1, 720), c_dev[ok_subj], equal_cohort=True)
    rng = np.random.default_rng(SEED)
    tr_l, va_l = [], []
    ok_idx = np.where(ok_subj)[0]
    for c in sorted(set(c_dev[ok_idx].tolist())):
        idx = rng.permutation(ok_idx[c_dev[ok_idx] == c])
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

    # Downstream regressors fitted on FULL DEV4 (100% identical to Step 24!)
    cov_ec_dev = s14.compute_spd_covariances(X_ec_dev, lec_dev, shrink=0.05)
    spd_ref_dev = s14.riemannian_mean(cov_ec_dev)
    log_ref_dev_ec = np.stack([s14._spd_log(cov_ec_dev[i]) for i in range(len(cov_ec_dev))], axis=0).reshape(len(cov_ec_dev), -1)
    cov_ec_dev_n = s24._trace_norm_covs(cov_ec_dev)
    log_ref_dev_ec_norm = np.stack([s14._spd_log(cov_ec_dev_n[i]) for i in range(len(cov_ec_dev_n))], axis=0).reshape(len(cov_ec_dev_n), -1)
    cov_ec_ext = s14.compute_spd_covariances(X_ec_ext, lec_ext, shrink=0.05)
    log_ec_ext = np.stack([s14._spd_log(cov_ec_ext[i]) for i in range(len(cov_ec_ext))], axis=0).reshape(len(cov_ec_ext), -1)
    d_real_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext**2,1,keepdims=True)+np.sum(log_ref_dev_ec**2,1,keepdims=True).T-2*(log_ec_ext@log_ref_dev_ec.T),0)),axis=1)))
    cov_ec_ext_n = s24._trace_norm_covs(cov_ec_ext)
    log_ec_ext_n = np.stack([s14._spd_log(cov_ec_ext_n[i]) for i in range(len(cov_ec_ext_n))], axis=0).reshape(len(cov_ec_ext_n), -1)
    d_real_norm_med = float(np.median(np.min(np.sqrt(np.maximum(np.sum(log_ec_ext_n**2,1,keepdims=True)+np.sum(log_ref_dev_ec_norm**2,1,keepdims=True).T-2*(log_ec_ext_n@log_ref_dev_ec_norm.T),0)),axis=1)))

    F_ec_dev = s24.encode_8_feature_backbones(X_ec_dev, lec_dev, spd_ref_dev, fm_args)
    age_models = {bb: s7.fit_ridge_loco_cv(F_ec_dev[bb], age_dev, c_dev, equal_cohort=False) for bb in (*s24.TRAD_ML, *s24.FM_NAMES)}
    m_sc, sc_s, ym_s, ys_s = s24.train_eeg_cnn("ShallowConvNet", X_ec_dev, lec_dev, age_dev, "reg", device, epochs=25, seed=SEED)
    m_eg, sc_e, ym_e, ys_e = d_eg.train_eegnet_robust(X_ec_dev, lec_dev, age_dev, "reg", device, epochs=35, seed=SEED)

    print("\n=== WaveEdit-v2 (Rail-QC + Scale-Equivariant + Weight-EMA, 12ep) Across 3 Independent Seeds ===")
    seed_maes = {bb: [] for bb in (*s24.TRAD_ML, "EEGNetRobust", "ShallowConvNet", *s24.FM_NAMES)}
    for sd in (20261203, 20261204, 20261205):
        m_eq, nd_tr, nd_va = train_waveedit_qc_equiv(
            X_ap2_tr, X_ec_dev[tr_sub], leo_dev[tr_sub], lec_dev[tr_sub], c_dev[tr_sub],
            X_ap2_va, X_ec_dev[va_sub], leo_dev[va_sub], lec_dev[va_sub], c_dev[va_sub],
            device, epochs=12, ema_decay=0.99, seed=sd,
        )
        w_ed = apply_waveedit_equiv(m_eq, X_ap2_ext, leo_ext, device)
        F_ed = s24.encode_8_feature_backbones(w_ed, leo_ext, spd_ref_dev, fm_args)
        for bb in (*s24.TRAD_ML, *s24.FM_NAMES):
            seed_maes[bb].append(float(np.mean(np.abs(s7.predict_ridge(age_models[bb], F_ed[bb]) - age_ext))))
        p_sc, _ = s24.infer_eeg_cnn(m_sc, sc_s, ym_s, ys_s, w_ed, leo_ext, "reg", device)
        p_eg, _ = s24.infer_eeg_cnn(m_eg, sc_e, ym_e, ys_e, w_ed, leo_ext, "reg", device)
        seed_maes["ShallowConvNet"].append(float(np.mean(np.abs(p_sc - age_ext))))
        seed_maes["EEGNetRobust"].append(float(np.mean(np.abs(p_eg - age_ext))))
        if sd == 20261204:
            spd_d = s24.compute_spd_manifold_audit(w_ed, leo_ext, X_ec_ext, lec_ext, log_ref_dev_ec, d_real_med, log_ref_dev_ec_norm, d_real_norm_med)
            np_d = s24.compute_individual_neurophys_r(w_ed, leo_ext, X_ec_ext, lec_ext)
            print(f"  [Seed {sd}] SPD={spd_d} | Neurophys={np_d}")

    wins_mean = 0
    for bb, vals in seed_maes.items():
        if bb in s24_ref["z6_leaderboard_summary"]:
            ref = s24_ref["z6_leaderboard_summary"][bb]
            b3 = min(ref[k] for k in ("Raw_mae", "FastICA_mae", "ASR_mae", "Despike_mae", "Base_A_mae", "CycleGAN_mae", "VQ_VAE_mae", "Standalone_CFM_mae"))
        else:
            b3 = 12.96  # EEGNetRobust Base_A
        ok = np.mean(vals) < b3
        wins_mean += int(ok)
        print(f"  {bb:15s} | Best3rd={b3:5.2f} | 3seeds={[round(v,2) for v in vals]} | mean={np.mean(vals):5.2f} +- {np.std(vals):.2f} | {'WIN!' if ok else 'LOSS'}")
    print(f"  Total Rank-1 wins (3-seed mean): {wins_mean}/10 | DONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
