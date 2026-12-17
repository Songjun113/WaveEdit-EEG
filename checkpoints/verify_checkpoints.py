"""Verify SHA-256 digests and inspect non-clinical checkpoint payloads for WaveEdit-EEG."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXPECTED_SHA256 = {
    "waveedit_v4_dev4_locked.pt": "c1de7e9d3ca9a8aa02f72cdef146f0bea2219be3ca035876f4c655294907e199",
    "waveedit_v4_3src_loco_locked.pt": "4b13c6417e1d2cef4f7b1142d428c2993336357b3a46b2095e3d888bc8aec79a",
    "pathology_safe_router_dev4_locked.pt": "b110d6c9cb65d8597a443d68e79e6ac5cc9a38969d57a995d1c7ef72d475c7f7",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ckpt_dir = Path(__file__).resolve().parent
    all_ok = True
    for name, expected in EXPECTED_SHA256.items():
        path = ckpt_dir / name
        if not path.exists():
            print(f"[MISSING] {name}")
            all_ok = False
            continue
        actual = sha256_file(path)
        ok = actual == expected
        all_ok = all_ok and ok
        status = "PASS" if ok else "MISMATCH"
        print(f"[{status}] {name} | sha256={actual}")

    for extra in ["waveedit_multistate_no4902_prototype.pt", "slowing_safe_router_params.json"]:
        path = ckpt_dir / extra
        if path.exists():
            print(f"[INFO] {extra} | sha256={sha256_file(path)}")

    if not all_ok:
        raise SystemExit(1)

    try:
        import torch  # type: ignore

        for pt in sorted(ckpt_dir.glob("*.pt")):
            obj = torch.load(pt, map_location="cpu", weights_only=False)
            keys = list(obj.keys()) if isinstance(obj, dict) else [type(obj).__name__]
            print(f"[KEYS] {pt.name}: {keys}")
    except ImportError:
        print("[NOTE] PyTorch not installed; skipped .pt key inspection.")

    params_path = ckpt_dir / "slowing_safe_router_params.json"
    if params_path.exists():
        data = json.loads(params_path.read_text(encoding="utf-8"))
        print(f"[JSON] {params_path.name} keys: {list(data.keys())}")


if __name__ == "__main__":
    main()
