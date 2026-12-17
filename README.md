# WaveEdit-EEG

**Official code, locked public-cohort checkpoints, and de-identified source data for:**

> **Test-time EEG waveform editing aligns physiological states before clinical decoding**  
> Songjun Du†, Junyi Xie†, Guifeng Deng, Sihao Chen, Shuying Rao, and Haiteng Jiang*  
> *Target journal: npj Digital Medicine*

---

## Overview

Clinical resting-state electroencephalography (EEG) models expect patients to remain in one prescribed physiological state (such as eyes closed, rested, and free of active tasks), yet routine outpatients frequently cannot comply. **WaveEdit-EEG** is a lightweight, architecture- and label-agnostic pre-inference waveform editing framework designed for single-patient CPU deployment alongside frozen clinical decoders:

- **Dual-track clinical safety**: Track 1 archives the raw microvolt EEG untouched for clinician visual review; Track 2 edits an independent single-patient 16-channel copy before frozen decoding.
- **112-parameter dual-cue safety router (`6.6 KiB`)**: Combines posterior spectral features (99 parameters) with non-alpha frontal ocular-EMG cues (13 parameters), plus an optional development-calibrated **slowing-safe mode** for pathological slowing and older cohorts.
- **Two-stage physical waveform editor**: Stage 1 applies pre-CAR ocular clipping, individualized spectral-shift prediction, and zero-phase FIR filtering; Stage 2 applies scale-equivariant complex depthwise filtering and residual rectified flow refinement with exact identity bypass `f(x | 0) = x`.
- **Unified four-state extension (`WaveEdit-MultiState`)**: One state-conditioned network covering eyes open/closed, 2-hour cognitive fatigue, sleep deprivation, active visual task, and sequential compound editing in `0.58–1.30 s` per 5-minute CPU recording.

---

## Repository Structure

```text
WaveEdit-EEG/
├── checkpoints/                  # Locked non-clinical public-cohort weights + SHA-256 ledger
│   ├── waveedit_v4_dev4_locked.pt              (14.3 MB, 4-cohort public development editor)
│   ├── waveedit_v4_3src_loco_locked.pt         (14.3 MB, 3-cohort TDBRAIN-excluded editor)
│   ├── pathology_safe_router_dev4_locked.pt    (6.6 KB, 112-parameter dual-cue router)
│   ├── waveedit_multistate_no4902_prototype.pt (2.6 MB, unified 4-state prototype)
│   ├── slowing_safe_router_params.json         (Development-calibrated slowing-safe thresholds)
│   ├── SHA256SUMS.txt
│   └── verify_checkpoints.py
├── scripts/
│   ├── experiments/              # Core model, router, multi-state editor, and evaluation harnesses
│   └── figures/                  # Scripts for Figures 1–5, Supplementary Fig. 1, and Tables 1–3
├── source_data/                  # De-identified aggregate source data underlying Figs. 2–5 & Tables 1–3
├── examples/
│   └── demo_single_patient_cpu.py
├── requirements.txt
└── LICENSE
```

---

## Quickstart & Checkpoint Verification

### 1. Environment setup

```bash
conda create -n waveedit-eeg python=3.10 -y
conda activate waveedit-eeg
pip install -r requirements.txt
```

### 2. Verify locked checkpoint SHA-256 integrity

Every checkpoint included in `checkpoints/` was trained exclusively on public research cohorts (zero hospital clinical data) and matches the cryptographic SHA-256 digests reported in **Supplementary Note 1**:

```bash
python checkpoints/verify_checkpoints.py
```

Expected locked digests:

| Checkpoint | Training Scope | SHA-256 |
|---|---|---|
| `waveedit_v4_dev4_locked.pt` | 4 public development cohorts (zero external/hospital exposure) | `c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199` |
| `waveedit_v4_3src_loco_locked.pt` | 3 public cohorts (TDBRAIN excluded for clinical boundary audit) | `4b13c6417e1d2cef4f7b1142d428c2993336357b3a46b2095e3d888bc8aec79a` |
| `pathology_safe_router_dev4_locked.pt` | 4 public cohorts (112 parameters: 99 spectral + 13 ocular-EMG) | `b110d6c9cb65d8597a443d68e79e6ac5cc9a38969d57a995d1c7ef72d475c7f7` |

### 3. Single-patient CPU inference smoke test

```bash
python examples/demo_single_patient_cpu.py
```

---

## Key Scripts Mapping

| Manuscript Component | Script(s) in `scripts/` |
|---|---|
| WaveEdit-EEG two-stage architecture & locked checkpoints | `experiments/step42_method_upgrade_ocular_and_adaptive_prior.py` |
| 112-parameter dual-cue ocular-EMG safety router | `experiments/step44_pathology_safe_router_and_v4_crosscenter.py` |
| Unified 4-state `WaveEdit-MultiState` & 4-state router audit | `experiments/step54a_multistate_upgrade_and_router_audit.py` |
| Head-to-head vs multi-state pooled training & CPU latency | `experiments/step54b_multistate_pooled_training_head2head.py`, `experiments/step54c_cpu_deployment_benchmark.py` |
| Unified single-truth alignment, ablations & PD decomposition | `experiments/step55_reviewer_remediation_audit.py`, `experiments/step56_unified_single_truth_alignment.py` |
| Age stratification, slowing-safe mode, same-site PD & 5 non-FMs | `experiments/step57_sol_remediation_and_protgate.py` |
| Dual-hospital clinical audits (requires authorized private data) | `experiments/step58a_hangzhou7_clinical_hamd_and_meds.py`, `experiments/step58b_huaxi_external_ec_audit.py` |
| Tables 1–3 & Figures 1–5 + Supplementary Fig. 1 | `figures/build_tables_v7.py`, `figures/make_fig1.py`–`make_fig5.py`, `figures/make_supp_figs.py` |

To run evaluation scripts against your local copy of the 19 public EEG datasets, configure the data root environment variables (`WAVEEDIT_WORK_ROOT`, `WAVEEDIT_DATASETS_ROOT`, `WAVEEDIT_REPORT_ROOT`).

---

## Data Availability & Clinical Ethics Notice

- **Public datasets**: All 19 public EEG cohorts (3,218 participants across 4 physiological state transitions) are openly available from OpenNeuro, Scientific Data, OSF, and their original institutional repositories (itemized in Supplementary Table 1 of the manuscript).
- **No private clinical data included**: This repository contains **zero** individual-level clinical recordings, patient identifiers, HAMD-24 records, or electronic health records from Hospital A (Affiliated Mental Health Center & Hangzhou Seventh People's Hospital, Zhejiang University School of Medicine; Ethics approval no. `2023-053-02`) or Hospital B (West China Hospital, Sichuan University; Ethics approval no. `2026-1972`). Only de-identified aggregate summary tables and figure source arrays (`source_data/`) and checkpoints trained strictly on public cohorts (`checkpoints/`) are released here.

---

## License

This codebase is released under the [MIT License](LICENSE).
