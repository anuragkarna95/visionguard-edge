#!/usr/bin/env python3
"""Convert WideResNet50-2 PatchCore ONNX model to compressed OpenVINO FP16 IR and benchmark speedup."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import settings
from backend.engine import INPUT_SIZE


def main() -> int:
    onnx_path = settings.MODELS_DIR / "wide_resnet50_2_patchcore.onnx"
    ir_xml = settings.MODELS_DIR / "wide_resnet50_2_patchcore_fp16.xml"

    if not onnx_path.exists():
        print(f"ERROR: ONNX model not found at {onnx_path}. Run scripts/run_evals.py first.", file=sys.stderr)
        return 1

    from openvino import Core, save_model

    core = Core()
    model = core.read_model(str(onnx_path))
    save_model(model, str(ir_xml), compress_to_fp16=True)

    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)
    ir_bin = ir_xml.with_suffix(".bin")
    ir_mb = (ir_xml.stat().st_size + ir_bin.stat().st_size) / (1024 * 1024)

    dummy = np.random.randn(1, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)

    def _bench(path: Path) -> float:
        compiled = core.compile_model(core.read_model(str(path)), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        for _ in range(5):
            compiled([dummy])
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            compiled([dummy])
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times))

    ms_onnx = _bench(onnx_path)
    ms_fp16 = _bench(ir_xml)

    print("=== OpenVINO FP16 IR Optimization Report ===")
    print(f"  FP32 ONNX Size : {onnx_mb:.1f} MB  | Mean Latency: {ms_onnx:.2f} ms ({1000/ms_onnx:.1f} FPS)")
    print(f"  FP16 IR Size   : {ir_mb:.1f} MB  | Mean Latency: {ms_fp16:.2f} ms ({1000/ms_fp16:.1f} FPS)")
    print(f"  Size Reduction : {((onnx_mb - ir_mb) / onnx_mb) * 100:.1f}%")
    print(f"  Saved IR       : {ir_xml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
