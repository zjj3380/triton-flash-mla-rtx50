"""Benchmark 1: Empirical RTX 5060 Ti Roofline Calibration.

Outputs: results/hardware_roofline.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flash_mla.hardware import calibrate_gpu_roofline


def main():
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = calibrate_gpu_roofline()
    data = spec.to_dict()
    out_path = out_dir / "hardware_roofline.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Empirical GPU Roofline Calibration ===")
    for k, v in data.items():
        print(f"  {k:28s}: {v}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
