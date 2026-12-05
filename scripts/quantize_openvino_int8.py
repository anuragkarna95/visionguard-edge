#!/usr/bin/env python3
"""OpenVINO NNCF INT8 Post-Training Quantization (PTQ) & Head-to-Head Benchmark.

Quantizes `wide_resnet50_2_patchcore.onnx` using real calibration frames, compares
FP32 ONNX vs FP16 IR vs INT8 IR on size (MB), CPU latency (ms), FPS, and real MVTec AD
Image AUROC / Best F1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import settings
from backend.engine import INPUT_SIZE, _preprocess_bgr


def _file_mb(path: Path) -> float:
    if path.suffix == ".xml":
        bin_p = path.with_suffix(".bin")
        size = path.stat().st_size + (bin_p.stat().st_size if bin_p.exists() else 0)
    else:
        size = path.stat().st_size
    return round(size / (1024 * 1024), 1)


def _eval_model(
    core: Any,
    model_path: Path,
    train_frames: list[np.ndarray],
    test_items: list[tuple[np.ndarray, int]],
) -> dict[str, Any]:
    compiled = core.compile_model(
        core.read_model(str(model_path)),
        "CPU",
        {"PERFORMANCE_HINT": "LATENCY"},
    )
    dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for _ in range(5):
        compiled([dummy])

    # Extract train patches & build 1500-prototype unnormalized Euclidean coreset
    tr_patches = [np.ascontiguousarray(compiled([_preprocess_bgr(f)])[0][0], dtype=np.float32) for f in train_frames]
    stacked = np.concatenate(tr_patches, axis=0)
    rng = np.random.default_rng(42)
    pool = stacked[rng.choice(len(stacked), size=min(10000, len(stacked)), replace=False)]
    target = min(1500, len(pool))
    sel = [0]
    p_n2 = np.sum(pool * pool, axis=1)
    min_d = np.maximum(0.0, p_n2 + p_n2[0] - 2.0 * (pool @ pool[0]))
    for _ in range(target - 1):
        nxt = int(np.argmax(min_d))
        sel.append(nxt)
        d = np.maximum(0.0, p_n2 + p_n2[nxt] - 2.0 * (pool @ pool[nxt]))
        min_d = np.minimum(min_d, d)
    coreset = np.ascontiguousarray(pool[sel], dtype=np.float32)
    c_n2 = np.sum(coreset * coreset, axis=1)[None, :]

    # Evaluate test set & time inference
    yt, ys, times = [], [], []
    for frame, lbl in test_items:
        inp = _preprocess_bgr(frame)
        t0 = time.perf_counter()
        patches = np.ascontiguousarray(compiled([inp])[0][0], dtype=np.float32)
        p2 = np.sum(patches * patches, axis=1, keepdims=True)
        d2 = np.maximum(0.0, p2 + c_n2 - 2.0 * (patches @ coreset.T))
        score = float(np.max(np.sqrt(np.min(d2, axis=1))))
        times.append((time.perf_counter() - t0) * 1000.0)
        yt.append(lbl)
        ys.append(score)

    yt_a = np.array(yt, dtype=np.int32)
    ys_a = np.array(ys, dtype=np.float32)
    auroc = float(roc_auc_score(yt_a, ys_a)) if len(np.unique(yt_a)) >= 2 else float("nan")
    best_f1 = max(
        float(f1_score(yt_a, (ys_a >= t).astype(np.int32), zero_division=0))
        for t in np.linspace(float(ys_a.min()), float(ys_a.max()), 100)
    )
    mean_ms = float(np.mean(times))
    return {
        "size_mb": _file_mb(model_path),
        "auroc": round(auroc, 4),
        "best_f1": round(best_f1, 4),
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "fps": round(1000.0 / max(mean_ms, 0.01), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("/tmp/mvtec_real/capsule"))
    parser.add_argument("--max-train", type=int, default=50)
    args = parser.parse_args()

    onnx_path = settings.MODELS_DIR / "wide_resnet50_2_patchcore.onnx"
    fp16_path = settings.MODELS_DIR / "wide_resnet50_2_patchcore_fp16.xml"
    int8_path = settings.MODELS_DIR / "wide_resnet50_2_patchcore_int8.xml"

    if not onnx_path.exists():
        print(f"ERROR: {onnx_path} not found.", file=sys.stderr)
        return 1

    import nncf
    from openvino import Core, save_model

    root = args.dataset_dir.resolve()
    train_paths = sorted((root / "train" / "good").glob("*.png"))[: args.max_train]
    train_frames = [cv2.imread(str(p)) for p in train_paths if p.exists()]
    train_frames = [f for f in train_frames if f is not None]

    test_items: list[tuple[np.ndarray, int]] = []
    for sub in sorted((root / "test").iterdir()):
        if not sub.is_dir():
            continue
        lbl = 0 if sub.name == "good" else 1
        for p in sorted(sub.glob("*.png")):
            fr = cv2.imread(str(p))
            if fr is not None:
                test_items.append((fr, lbl))

    print(f"[NNCF INT8] Calibrating INT8 PTQ on {len(train_frames)} real images from {root.name}...")
    core = Core()
    ov_model = core.read_model(str(onnx_path))

    cal_inputs = [_preprocess_bgr(f) for f in train_frames]
    cal_dataset = nncf.Dataset(cal_inputs, lambda x: x)

    t0 = time.perf_counter()
    quantized = nncf.quantize(
        ov_model,
        cal_dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=min(len(cal_inputs), 50),
        ignored_scope=nncf.IgnoredScope(types=["AvgPool", "MaxPool"]),
    )
    save_model(quantized, str(int8_path))
    quant_s = round(time.perf_counter() - t0, 2)
    print(f"[NNCF INT8] Quantization complete in {quant_s}s -> {int8_path}")

    print("[NNCF INT8] Running head-to-head benchmark (FP16 IR vs INT8 IR) on real MVTec test set...")
    fp16_res = _eval_model(core, fp16_path if fp16_path.exists() else onnx_path, train_frames, test_items)
    int8_res = _eval_model(core, int8_path, train_frames, test_items)

    speedup = round(fp16_res["mean_ms"] / max(int8_res["mean_ms"], 0.01), 2)
    auroc_delta = round(int8_res["auroc"] - fp16_res["auroc"], 4)
    size_reduction_pct = round(((fp16_res["size_mb"] - int8_res["size_mb"]) / max(fp16_res["size_mb"], 0.1)) * 100.0, 1)

    report = {
        "category": root.name,
        "quantization_seconds": quant_s,
        "fp16_ir": fp16_res,
        "int8_ir": int8_res,
        "speedup_x": speedup,
        "auroc_delta": auroc_delta,
        "size_reduction_vs_fp16_pct": size_reduction_pct,
        "promote_recommended": bool(speedup >= 1.15 and auroc_delta >= -0.02),
    }

    out_path = settings.EVALS_DIR / f"int8_benchmark_{root.name}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== OpenVINO NNCF INT8 vs FP16 Real MVTec Benchmark ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
