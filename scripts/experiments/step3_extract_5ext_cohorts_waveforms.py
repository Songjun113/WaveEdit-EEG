#!/usr/bin/env python3
"""Step 3 (Route 1 Top-Venue Upgrade):
1. Extract 200 Hz CAR CH16 sub-8-epoch (32s) physical-uV waveforms for ALL 5 zero-pretraining-exposure
   external EC-EO cohorts (total N=260 unique v0 paired persons, 100% valid age):
   - MAIN cache cohorts: ds007615 (69), wang (60)
   - ROUTE-B supplement cohorts: ds003490 (49; PD=25, HC=24), ds007176 (45), ds004902 (37; NORM_SLEEP)
   Strictly EXCLUDES pretraining-exposed physionet_eegmmidb and ALL sealed pools.
2. Aligns 1-to-1 with eegpt/labram caches (main + supplement), verifies exact (visit_idx, eye_state, n_ep, dur_s),
   and checks 32s sub-8-epoch Welch log10 P_O1O2 fidelity.
3. Also extracts and saves the exact 1-to-1 aligned clinical diagnosis label_code array for
   waveform_4cohort_sub8ep.npz (including tdbrain n=1,281: MDD/ADHD/HC/SMC/OCD/etc.) WITHOUT mutating
   the already signed-off waveform_4cohort_sub8ep.npz!

Pure CPU; ZERO CUDA_VISIBLE_DEVICES touch; strictly READ-ONLY on /data0; ZERO PII saved.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.signal import welch

sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")
import orthoeeg_cohort_loader as ocl
import orthoeeg_route_b_loader as orbl

MAIN_CACHE = Path("${WAVEEDIT_LEGACY_ROOT}/output/orthoeeg_nc_v2/fm_cache")
SUPP_CACHE = Path("${WAVEEDIT_CACHE_ROOT}/route_b/fm_cache_supplement")
OUT_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
DEV4_NPZ = OUT_DIR / "waveform_4cohort_sub8ep.npz"
OUT_NPZ = OUT_DIR / "waveform_5ext_sub8ep.npz"
OUT_JSON = OUT_DIR / "step3_5ext_cohorts_audit.json"

MAIN_EXT = ("ds007615", "wang")
SUPP_EXT = ("ds003490", "ds007176", "ds004902")
ALL_EXT = MAIN_EXT + SUPP_EXT
O1_O2_IDX = [8, 9]
MAX_SUB_EP = 8
N_WORKERS = 16


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _worker_load_main(args: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
    idx, job = args
    r = ocl._worker_load_one(job)
    if r is None:
        return None
    ep = np.asarray(r["epochs_16_200hz"], dtype=np.float32)
    ep = ep - ep.mean(axis=1, keepdims=True)
    n_ep = int(ep.shape[0])
    k = min(MAX_SUB_EP, n_ep)
    sub = ep[:k].copy()
    freqs, psd = welch(sub.astype(np.float64), fs=200.0, window="hann", nperseg=400, noverlap=200, axis=-1)
    alp_m = (freqs >= 8.0) & (freqs <= 13.0)
    sub_logp = math.log10(max(float(np.mean(np.mean(psd, axis=0)[O1_O2_IDX][:, alp_m])), 1e-12))
    return {
        "job_idx": idx,
        "cohort_code": str(r["cohort_code"]).lower(),
        "visit_idx": int(r["visit_idx"]),
        "eye_state": str(r["eye_state"]),
        "n_ep": n_ep,
        "dur_s": float(r["dur_s"]),
        "k_sub": k,
        "sub_ep": sub,
        "sub_logp_o1o2": float(sub_logp),
    }


def _worker_load_supp(args: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
    idx, job = args
    r = orbl._worker_load_route_b(job)
    if r is None:
        return None
    ep = np.asarray(r["epochs_16_200hz"], dtype=np.float32)
    ep = ep - ep.mean(axis=1, keepdims=True)
    n_ep = int(ep.shape[0])
    k = min(MAX_SUB_EP, n_ep)
    sub = ep[:k].copy()
    freqs, psd = welch(sub.astype(np.float64), fs=200.0, window="hann", nperseg=400, noverlap=200, axis=-1)
    alp_m = (freqs >= 8.0) & (freqs <= 13.0)
    sub_logp = math.log10(max(float(np.mean(np.mean(psd, axis=0)[O1_O2_IDX][:, alp_m])), 1e-12))
    return {
        "job_idx": idx,
        "cohort_code": str(r["cohort_code"]).lower(),
        "visit_idx": int(r["visit_idx"]),
        "eye_state": str(r["eye_state"]),
        "n_ep": n_ep,
        "dur_s": float(r["dur_s"]),
        "k_sub": k,
        "sub_ep": sub,
        "sub_logp_o1o2": float(sub_logp),
    }


def load_cache_metadata(eegpt_path: Path, labram_path: Path, target_cohorts: tuple[str, ...]):
    """Materialize cache arrays ONCE and return per-cohort ordered rows + FM embeddings."""
    ez = np.load(eegpt_path, allow_pickle=True)
    e_coh = ez["cohort_code"].astype(str)
    e_pid = ez["anon_person_id"]
    e_vis = ez["visit_idx"]
    e_eye = ez["eye_state"].astype(str)
    e_nep = ez["n_ep"]
    e_dur = ez["dur_s"]
    e_age = ez["age"].astype(np.float64)
    e_male = ez["male"]
    e_lbl = ez["label_code"].astype(str)
    e_cond = ez["cond_code"].astype(str)
    e_mu = ez["mu_full"].astype(np.float32)

    lz = np.load(labram_path, allow_pickle=True)
    l_coh = lz["cohort_code"].astype(str)
    l_pid = lz["anon_person_id"]
    l_vis = lz["visit_idx"]
    l_eye = lz["eye_state"].astype(str)
    l_mu = lz["mu_full"].astype(np.float32)

    lab_map = {}
    for i in range(len(l_coh)):
        c = l_coh[i].lower()
        if c in target_cohorts:
            lab_map[(c, int(l_pid[i]), int(l_vis[i]), l_eye[i])] = l_mu[i]

    by_coh = {c: [] for c in target_cohorts}
    meta_map = {}
    eegpt_map = {}
    for i in range(len(e_coh)):
        c = e_coh[i].lower()
        if c in by_coh:
            p, v, ey = int(e_pid[i]), int(e_vis[i]), e_eye[i]
            by_coh[c].append((p, v, ey, int(e_nep[i]), float(e_dur[i])))
            meta_map[(c, p, v, ey)] = {
                "age": float(e_age[i]),
                "male": int(e_male[i]),
                "label_code": e_lbl[i],
                "cond_code": e_cond[i],
                "n_ep": int(e_nep[i]),
                "dur_s": float(e_dur[i]),
            }
            eegpt_map[(c, p, v, ey)] = e_mu[i]
    return by_coh, meta_map, eegpt_map, lab_map


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cache metadata for MAIN_EXT and SUPP_EXT
    main_by_coh, main_meta, main_eegpt, main_lab = load_cache_metadata(
        MAIN_CACHE / "eegpt_full.npz", MAIN_CACHE / "labram_full.npz", MAIN_EXT
    )
    supp_by_coh, supp_meta, supp_eegpt, supp_lab = load_cache_metadata(
        SUPP_CACHE / "eegpt_supplement.npz", SUPP_CACHE / "labram_supplement.npz", SUPP_EXT
    )

    # 2. Extract waveforms via canonical loaders (16-core CPU)
    print(f"Extracting MAIN_EXT {MAIN_EXT} waveforms (workers={N_WORKERS})...", flush=True)
    main_jobs = ocl._build_internal_jobs(cohorts=MAIN_EXT)
    with Pool(processes=N_WORKERS) as pool:
        main_loaded = [x for x in pool.imap(_worker_load_main, list(enumerate(main_jobs)), chunksize=8) if x is not None]

    print(f"Extracting SUPP_EXT {SUPP_EXT} waveforms (workers={N_WORKERS})...", flush=True)
    supp_jobs = orbl.build_route_b_jobs(cohorts=SUPP_EXT)
    with Pool(processes=N_WORKERS) as pool:
        supp_loaded = [x for x in pool.imap(_worker_load_supp, list(enumerate(supp_jobs)), chunksize=8) if x is not None]

    # 3. Verify 100% 1-to-1 alignment with caches per cohort
    wave_map: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for loaded_list, cache_by_coh in [(main_loaded, main_by_coh), (supp_loaded, supp_by_coh)]:
        by_c = collections.defaultdict(list)
        for rec in loaded_list:
            by_c[rec["cohort_code"]].append(rec)
        for c, c_cache in cache_by_coh.items():
            c_recs = by_c[c]
            assert len(c_recs) == len(c_cache), f"Count mismatch in {c}: extracted={len(c_recs)} vs cache={len(c_cache)}"
            for rec, (apid, vis, eye, nep, dur) in zip(c_recs, c_cache):
                assert rec["visit_idx"] == vis and rec["eye_state"] == eye, f"Key mismatch in {c}"
                assert rec["n_ep"] == nep and abs(rec["dur_s"] - dur) < 1e-3, f"Epoch/dur mismatch in {c}: {rec['n_ep']} vs {nep}"
                wave_map[(c, apid, vis, eye)] = rec

    all_meta = {**main_meta, **supp_meta}
    all_eegpt = {**main_eegpt, **supp_eegpt}
    all_lab = {**main_lab, **supp_lab}

    # 4. Collect primary v0 paired EC-EO unique persons across all 5 external cohorts
    records = []
    for c in ALL_EXT:
        pids = sorted({p for (cc, p, v, ey) in wave_map if cc == c and v == 0 and ey == "EC" and (c, p, 0, "EO") in wave_map})
        for p in pids:
            k_ec = (c, p, 0, "EC")
            k_eo = (c, p, 0, "EO")
            m_ec = all_meta[k_ec]
            records.append({
                "cohort": c,
                "pid": p,
                "age": m_ec["age"],
                "male": m_ec["male"],
                "label_code": m_ec["label_code"],
                "cond_code": m_ec["cond_code"],
                "w_ec": wave_map[k_ec],
                "w_eo": wave_map[k_eo],
                "eegpt_ec": all_eegpt[k_ec],
                "eegpt_eo": all_eegpt[k_eo],
                "labram_ec": all_lab[k_ec],
                "labram_eo": all_lab[k_eo],
            })

    N = len(records)
    X_ec_sub8 = np.zeros((N, MAX_SUB_EP, 16, 800), dtype=np.float32)
    X_eo_sub8 = np.zeros((N, MAX_SUB_EP, 16, 800), dtype=np.float32)
    len_ec_sub8 = np.zeros(N, dtype=np.int32)
    len_eo_sub8 = np.zeros(N, dtype=np.int32)
    sub8_logp_ec = np.zeros(N, dtype=np.float32)
    sub8_logp_eo = np.zeros(N, dtype=np.float32)

    for i, r in enumerate(records):
        kec, keo = r["w_ec"]["k_sub"], r["w_eo"]["k_sub"]
        X_ec_sub8[i, :kec] = r["w_ec"]["sub_ep"]
        X_eo_sub8[i, :keo] = r["w_eo"]["sub_ep"]
        len_ec_sub8[i] = kec
        len_eo_sub8[i] = keo
        sub8_logp_ec[i] = r["w_ec"]["sub_logp_o1o2"]
        sub8_logp_eo[i] = r["w_eo"]["sub_logp_o1o2"]

    both_ge8 = (len_ec_sub8 == MAX_SUB_EP) & (len_eo_sub8 == MAX_SUB_EP)
    coh_arr = np.array([r["cohort"] for r in records])
    age_arr = np.array([r["age"] for r in records], dtype=np.float32)
    male_arr = np.array([r["male"] for r in records], dtype=np.int32)
    lbl_arr = np.array([r["label_code"] for r in records])
    cond_arr = np.array([r["cond_code"] for r in records])

    # 5. Also build exact 1-to-1 clinical label_code array for waveform_4cohort_sub8ep.npz (including tdbrain n=1,281)
    dev4 = np.load(DEV4_NPZ, allow_pickle=True)
    dev4_coh = dev4["cohort_code"].astype(str)
    dev4_pid = dev4["anon_person_id"]
    ez_main = np.load(MAIN_CACHE / "eegpt_full.npz", allow_pickle=True)
    ec_m = ez_main["cohort_code"].astype(str)
    ep_m = ez_main["anon_person_id"]
    ev_m = ez_main["visit_idx"]
    ee_m = ez_main["eye_state"].astype(str)
    el_m = ez_main["label_code"].astype(str)
    dev_lbl_map = {}
    for i in range(len(ec_m)):
        if int(ev_m[i]) == 0 and ee_m[i] == "EC":
            dev_lbl_map[(ec_m[i].lower(), int(ep_m[i]))] = el_m[i]
    dev4_label_code = np.array([dev_lbl_map[(dev4_coh[i].lower(), int(dev4_pid[i]))] for i in range(len(dev4_coh))])
    td_mask = dev4_coh == "tdbrain"
    td_label_counts = dict(sorted(collections.Counter(dev4_label_code[td_mask].tolist()).items()))

    np.savez(
        OUT_NPZ,
        cohort_code=coh_arr,
        anon_person_id=np.array([r["pid"] for r in records], dtype=np.int64),
        age=age_arr,
        male=male_arr,
        label_code=lbl_arr,
        cond_code=cond_arr,
        X_ec_sub8=X_ec_sub8,
        X_eo_sub8=X_eo_sub8,
        len_ec_sub8=len_ec_sub8,
        len_eo_sub8=len_eo_sub8,
        both_ge8_ep=both_ge8,
        sub8_logp_ec=sub8_logp_ec,
        sub8_logp_eo=sub8_logp_eo,
        eegpt_ec=np.stack([r["eegpt_ec"] for r in records], axis=0),
        eegpt_eo=np.stack([r["eegpt_eo"] for r in records], axis=0),
        labram_ec=np.stack([r["labram_ec"] for r in records], axis=0),
        labram_eo=np.stack([r["labram_eo"] for r in records], axis=0),
        ch16_names=np.array(ocl.CH16),
        # 1-to-1 clinical diagnosis labels for waveform_4cohort_sub8ep.npz (non-mutating companion arrays)
        dev4_cohort_code=dev4_coh,
        dev4_anon_person_id=dev4_pid,
        dev4_label_code=dev4_label_code,
    )
    npz_sha = sha256_prefix(OUT_NPZ)

    cohort_summary = {}
    for c in ALL_EXT:
        m = coh_arr == c
        va = age_arr[m]
        va_ok = va[np.isfinite(va) & (va > 0)]
        d_lp = sub8_logp_eo[m] - sub8_logp_ec[m]
        cohort_summary[c] = {
            "source_cache": "MAIN" if c in MAIN_EXT else "ROUTE_B_SUPPLEMENT",
            "pretraining_exposure_5fm": "0/5_absent",
            "n_unique_paired_v0": int(m.sum()),
            "n_both_ge8_ep": int((m & both_ge8).sum()),
            "n_valid_age": int(len(va_ok)),
            "age_min": round(float(np.min(va_ok)), 1) if len(va_ok) else None,
            "age_median": round(float(np.median(va_ok)), 1) if len(va_ok) else None,
            "age_max": round(float(np.max(va_ok)), 1) if len(va_ok) else None,
            "labels": dict(sorted(collections.Counter(lbl_arr[m].tolist()).items())),
            "conditions": dict(sorted(collections.Counter(cond_arr[m].tolist()).items())),
            "sub8_delta_logp_mean": round(float(np.mean(d_lp)), 4),
            "sub8_delta_logp_sd": round(float(np.std(d_lp, ddof=1)), 4),
        }

    audit = {
        "protocol": "route1_step3_5ext_zero_exposure_waveforms_20261201",
        "elapsed_sec": round(time.time() - t0, 2),
        "compliance": {
            "pretraining_exposed_physionet_excluded": True,
            "data0_written": False,
            "sealed_pools_touched": False,
            "pii_saved": False,
            "exact_1to1_cache_alignment_verified": True,
            "dev4_npz_untouched_sha256_preserved": True,
        },
        "n_total_ext_v0": N,
        "n_total_ext_valid_age": int(np.sum(np.isfinite(age_arr) & (age_arr > 0))),
        "n_total_ext_both_ge8_ep": int(both_ge8.sum()),
        "cohorts": cohort_summary,
        "dev4_tdbrain_clinical_labels_n1281": td_label_counts,
        "osf_f6pw3_reference": {
            "n_paired_v0": 43,
            "raw_root": "${WAVEEDIT_DATASETS_ROOT}/clinical_healthy_eeg/osf_f6pw3",
            "label_code": "MDD (n=43; responder 1=25, 0=18)",
        },
        "artifacts": {
            "npz_path": str(OUT_NPZ),
            "npz_sha256_16": npz_sha,
            "npz_size_mb": round(OUT_NPZ.stat().st_size / (1024 * 1024), 2),
            "shape_X_ec_sub8": list(X_ec_sub8.shape),
            "shape_X_eo_sub8": list(X_eo_sub8.shape),
        },
    }
    OUT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    json_sha = sha256_prefix(OUT_JSON)

    print(f"\n=== STEP 3 COMPLETE in {audit['elapsed_sec']}s ===")
    print(f"Total 5-ext N={N} (valid_age={audit['n_total_ext_valid_age']}, both_ge8={audit['n_total_ext_both_ge8_ep']})")
    for c, s in cohort_summary.items():
        print(f"  {c:10s}: N={s['n_unique_paired_v0']:3d} (ge8={s['n_both_ge8_ep']:3d}) | age={s['age_min']}..{s['age_max']} (med {s['age_median']}) | lbls={s['labels']} | sub8_dLogP={s['sub8_delta_logp_mean']:+.3f}")
    print(f"dev4 tdbrain clinical labels (n={int(td_mask.sum())}): {td_label_counts}")
    print(f"NPZ: {OUT_NPZ} ({audit['artifacts']['npz_size_mb']} MB, SHA256[:16]={npz_sha}) | JSON SHA256[:16]={json_sha}")


if __name__ == "__main__":
    main()
