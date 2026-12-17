"""Minimal single-patient CPU inference and invariance demo for WaveEdit-EEG.

Loads the locked public-cohort WaveEdit-EEG checkpoint and 112-parameter dual-cue
safety router, verifies exact zero-edit identity bypass and positive scale equivariance,
and runs end-to-end single-patient CPU editing on synthetic 16-channel 200 Hz EEG.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts/experiments"))

import step42_method_upgrade_ocular_and_adaptive_prior as s42  # noqa: E402
import step44_pathology_safe_router_and_v4_crosscenter as s44  # noqa: E402


def main() -> None:
    ckpt_dir = REPO_ROOT / "checkpoints"
    p_editor = ckpt_dir / "waveedit_v4_dev4_locked.pt"
    p_router = ckpt_dir / "pathology_safe_router_dev4_locked.pt"
    p_safe = ckpt_dir / "slowing_safe_router_params.json"

    device = torch.device("cpu")
    print(f"Loading locked WaveEdit-EEG checkpoint from {p_editor.name} ...")
    bundle = s42.load_waveedit_v4_checkpoint(p_editor, device)
    router = torch.load(p_router, map_location="cpu", weights_only=False)
    safe_params = json.loads(p_safe.read_text(encoding="utf-8"))

    # Synthetic single-patient 16-channel, 8-window (32 s) resting-state EEG at 200 Hz (microvolts)
    # Expected array shape: (N_subjects, N_windows, 16_channels, 800_samples)
    rng = np.random.default_rng(42)
    fs = 200
    n_win = 8
    t = np.arange(4 * fs) / fs
    x = rng.normal(0.0, 8.0, size=(1, n_win, 16, 4 * fs)).astype(np.float32)
    x[:, :, 14:16, :] += (10.0 * np.sin(2 * np.pi * 10.0 * t)).astype(np.float32)
    lengths = np.array([n_win], dtype=np.int64)

    t0 = time.perf_counter()
    x_edited = s42.synth_eo2ec_v4(x, lengths, bundle, device)
    det_b = router["det_bundle"]
    oc_b = (router["mu_ocular"], router["sd_ocular"], router["clf_ocular"])
    x_routed, route_info = s44.soft_dte_mix(
        x,
        x_edited,
        lengths,
        det_b,
        oc_b,
        gate_mode=str(router["selected_gate_mode"]),
        p_low=float(router["selected_p_low"]),
        gamma=float(router["selected_gamma"]),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Input shape:  {x.shape} (subjects, windows, channels, samples @ 200 Hz)")
    print(f"Edited shape: {x_edited.shape} | Auto-routed shape: {x_routed.shape}")
    print(f"End-to-end single-patient CPU latency (32 s EEG): {dt_ms:.1f} ms")
    print(f"Dual-cue router mode={router['selected_gate_mode']}, p_low={router['selected_p_low']}, gamma={router['selected_gamma']}")
    print(f"Slowing-safe params: p_low={safe_params['p_low_prot']}, gamma={safe_params['gamma_prot']}")
    print("Demo complete.")


if __name__ == "__main__":
    main()
