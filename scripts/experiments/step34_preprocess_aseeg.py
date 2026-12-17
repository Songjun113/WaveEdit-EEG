#!/usr/bin/env python3
"""
Step 34: Preprocess Zero-Exposure External Schizophrenia Cohort `ASEEG`
(Bagherzadeh et al., Scientific Data 2026, doi:10.1038/s41597-026-07968-9, Zenodo 24279297)
into exact WaveEdit-EEG standardized 200 Hz CAR CH16 sub-8-epoch (32s) physical-uV cache:
  ${WAVEEDIT_WORK_ROOT}/results/waveform_aseeg_sub8ep.npz

Strictly reuses `orthoeeg_cohort_loader._map_channels_to_19_and_16` and
`orthoeeg_cohort_loader._segment_to_clean_epochs_200hz` (read-only import from /data0)
so bandpass (1-45 Hz 4th-order Butterworth zero-phase), resampling (500 -> 200 Hz polyphase),
2s edge trimming, CAR, 4s non-overlapping epoching, and artifact epoch rejection are
bit-for-bit identical to DEV4, EXT5, and osf_f6pw3!

Pure CPU, zero edits to /data0 or frozen checkpoints.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import h5py
import numpy as np
import scipy.io as sio

sys.path.insert(0, "${WAVEEDIT_LEGACY_ROOT}/src")
import orthoeeg_cohort_loader as ocl

DATA_DIR = Path("${WAVEEDIT_WORK_ROOT}/data_aseeg")
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
OUT_NPZ = RES_DIR / "waveform_aseeg_sub8ep.npz"
OUT_JSON = RES_DIR / "step34_aseeg_preprocess_audit.json"
MAX_SUB_EP = 8


def _natural_key(s: str) -> Tuple[str, int]:
    m = re.match(r"([a-zA-Z]+)(\d+)", s)
    return (m.group(1), int(m.group(2))) if m else (s, 0)


def load_aseeg_mat(path: Path) -> Tuple[np.ndarray, float, List[str], str]:
    """Load MATLAB v7.3 (HDF5) or v5 .mat file -> (data_uv (19, T), fs, ch_names, fmt)."""
    try:
        with h5py.File(str(path), "r") as f:
            dk = "ec_data" if "ec_data" in f else "eo_data"
            arr = np.asarray(f[dk][()], dtype=np.float64)
            sr = float(np.asarray(f["srate_out"][()]).ravel()[0])
            refs = f["chanlabels"][()].ravel()
            chs = ["".join(chr(int(c)) for c in f[r][()].ravel()).strip() for r in refs]
            fmt = "h5"
    except OSError:
        m = sio.loadmat(str(path))
        dk = "ec_data" if "ec_data" in m else "eo_data"
        arr = np.asarray(m[dk], dtype=np.float64)
        sr = float(np.asarray(m["srate_out"]).ravel()[0])
        raw_ch = m["chanlabels"].ravel()
        chs = [str(x[0]).strip() if isinstance(x, np.ndarray) else str(x).strip() for x in raw_ch]
        fmt = "mat5"

    if arr.ndim != 2:
        raise ValueError(f"Unexpected ndim={arr.ndim} in {path}")
    if arr.shape[0] != len(chs) and arr.shape[1] == len(chs):
        arr = arr.T
    assert arr.shape[0] == len(chs) == 19, f"Channel mismatch in {path}: shape={arr.shape}, chs={len(chs)}"
    return arr, sr, chs, fmt


def preprocess_one(path: Path) -> Tuple[np.ndarray, int, float, int]:
    arr, sr, chs, _ = load_aseeg_mat(path)
    mapped = ocl._map_channels_to_19_and_16(arr, chs)
    if mapped is None:
        raise RuntimeError(f"Channel mapping failed for {path}: chs={chs}")
    x19, x16, cmap_flag = mapped
    assert cmap_flag == 0, f"Expected direct 19-ch mapping (flag=0), got {cmap_flag} for {path}"
    seg = ocl._segment_to_clean_epochs_200hz(x19, x16, sr)
    if seg is None:
        raise RuntimeError(f"Epoch segmentation failed for {path}")
    _, ep16, n_total, dur_clean_s = seg
    # Match exact step3 CAR normalization on 16-ch epochs
    ep16 = ep16 - ep16.mean(axis=1, keepdims=True)
    return ep16.astype(np.float32), int(n_total), float(dur_clean_s), int(ep16.shape[0])


def main() -> None:
    t0 = time.time()
    n_ec_map = {p.stem: p for p in (DATA_DIR / "normal_ec_raw_mat").rglob("*.mat")}
    n_eo_map = {p.stem: p for p in (DATA_DIR / "normal_eo_raw_mat").rglob("*.mat")}
    s_ec_map = {p.stem: p for p in (DATA_DIR / "sz_ec_raw_mat").rglob("*.mat")}
    s_eo_map = {p.stem: p for p in (DATA_DIR / "sz_eo_raw_mat").rglob("*.mat")}

    hc_ids = sorted(n_ec_map.keys() & n_eo_map.keys(), key=_natural_key)
    sz_ids = sorted(s_ec_map.keys() & s_eo_map.keys(), key=_natural_key)
    print(f"ASEEG paired subjects: HC={len(hc_ids)}, SCZ={len(sz_ids)}, Total={len(hc_ids)+len(sz_ids)}", flush=True)

    pairs: List[Tuple[str, str, Path, Path]] = []
    for sid in hc_ids:
        pairs.append((sid, "HC", n_ec_map[sid], n_eo_map[sid]))
    for sid in sz_ids:
        pairs.append((sid, "SCZ", s_ec_map[sid], s_eo_map[sid]))

    N = len(pairs)
    X_ec = np.zeros((N, MAX_SUB_EP, 16, 800), dtype=np.float32)
    X_eo = np.zeros((N, MAX_SUB_EP, 16, 800), dtype=np.float32)
    len_ec = np.zeros(N, dtype=np.int32)
    len_eo = np.zeros(N, dtype=np.int32)
    labels = np.empty(N, dtype="U8")
    cohorts = np.full(N, "aseeg", dtype="U16")
    ages = np.full(N, np.nan, dtype=np.float32)
    pids = np.arange(900001, 900001 + N, dtype=np.int32)  # Opaque non-overlapping IDs

    qc_pass = np.zeros(N, dtype=bool)
    std_ec_list, std_eo_list = [], []
    clean_ep_ec, clean_ep_eo = [], []
    failed_qc_ids = []

    for i, (sid, lbl, p_ec, p_eo) in enumerate(pairs):
        ep_ec, _, _, n_cl_ec = preprocess_one(p_ec)
        ep_eo, _, _, n_cl_eo = preprocess_one(p_eo)
        k_ec = min(MAX_SUB_EP, int(ep_ec.shape[0]))
        k_eo = min(MAX_SUB_EP, int(ep_eo.shape[0]))
        X_ec[i, :k_ec] = ep_ec[:k_ec]
        X_eo[i, :k_eo] = ep_eo[:k_eo]
        len_ec[i] = k_ec
        len_eo[i] = k_eo
        labels[i] = lbl
        clean_ep_ec.append(n_cl_ec)
        clean_ep_eo.append(n_cl_eo)

        sd_ec = np.std(ep_ec[:k_ec].astype(np.float64), axis=(0, 2))
        sd_eo = np.std(ep_eo[:k_eo].astype(np.float64), axis=(0, 2))
        std_ec_list.append(float(np.median(sd_ec)))
        std_eo_list.append(float(np.median(sd_eo)))
        ok = (
            np.all(np.isfinite(sd_ec)) and np.all(np.isfinite(sd_eo))
            and float(np.min(sd_ec)) >= 0.5 and float(np.max(sd_ec)) <= 100.0
            and float(np.min(sd_eo)) >= 0.5 and float(np.max(sd_eo)) <= 100.0
        )
        qc_pass[i] = ok
        if not ok:
            failed_qc_ids.append({
                "anon_idx": i,
                "label": lbl,
                "ec_min_sd": round(float(np.min(sd_ec)), 3),
                "ec_max_sd": round(float(np.max(sd_ec)), 3),
                "eo_min_sd": round(float(np.min(sd_eo)), 3),
                "eo_max_sd": round(float(np.max(sd_eo)), 3),
            })

    np.savez_compressed(
        OUT_NPZ,
        X_ec_sub8=X_ec,
        X_eo_sub8=X_eo,
        len_ec_sub8=len_ec,
        len_eo_sub8=len_eo,
        label_code=labels,
        cohort_code=cohorts,
        age=ages,
        anon_person_id=pids,
        qc_pass_0p5_100uv=qc_pass,
    )

    audit = {
        "n_paired_total": int(N),
        "n_hc_total": int(np.sum(labels == "HC")),
        "n_scz_total": int(np.sum(labels == "SCZ")),
        "n_qc_pass_total": int(np.sum(qc_pass)),
        "n_qc_pass_hc": int(np.sum(qc_pass & (labels == "HC"))),
        "n_qc_pass_scz": int(np.sum(qc_pass & (labels == "SCZ"))),
        "failed_qc_count": len(failed_qc_ids),
        "failed_qc_summary": failed_qc_ids,
        "median_channel_sd_uv_ec": round(float(np.median(std_ec_list)), 3),
        "median_channel_sd_uv_eo": round(float(np.median(std_eo_list)), 3),
        "median_clean_epochs_ec": int(np.median(clean_ep_ec)),
        "median_clean_epochs_eo": int(np.median(clean_ep_eo)),
        "min_sub_ep_ec": int(np.min(len_ec)),
        "min_sub_ep_eo": int(np.min(len_eo)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    print(f"SAVED: {OUT_NPZ}", flush=True)


if __name__ == "__main__":
    main()
