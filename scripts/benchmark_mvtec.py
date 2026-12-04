#!/usr/bin/env python3
"""MVTec AD Benchmark CLI for VisionGuard Edge PatchCore Engine.

Calibrates on up to 30 golden normal images from `<category>/train/good` and evaluates
all `<category>/test/*` images, reporting Image AUROC, F1, average latency (ms), and FPS.

Usage:
    .venv/bin/python scripts/benchmark_mvtec.py --dataset-dir /path/to/mvtec/bottle
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

# Ensure workspace root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import settings
from backend.engine import PatchCoreEngine

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def collect_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMG_EXTS)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark VisionGuard Edge PatchCore on an MVTec AD category."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to MVTec AD category directory (containing train/good and test/).",
    )
    parser.add_argument(
        "--sku",
        type=str,
        default=None,
        help="SKU name for calibration artifacts (defaults to category folder name).",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=30,
        help="Number of golden normal images used for calibration (default: 30).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.ANOMALY_THRESHOLD,
        help="Decision threshold for F1 score (default: ANOMALY_THRESHOLD).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save benchmark metrics as JSON.",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    train_good_dir = dataset_dir / "train" / "good"
    test_dir = dataset_dir / "test"

    if not train_good_dir.is_dir() or not test_dir.is_dir():
        print(
            f"ERROR: Expected MVTec AD structure '{train_good_dir}' and '{test_dir}'.",
            file=sys.stderr,
        )
        return 1

    sku = args.sku or f"mvtec_{dataset_dir.name}"
    train_images = collect_images(train_good_dir)[: args.max_train]
    if len(train_images) < 3:
        print(f"ERROR: Found only {len(train_images)} training images in {train_good_dir}.", file=sys.stderr)
        return 1

    print(f"[VisionGuard Edge] Initializing PatchCoreEngine (WideResNet50-2)...")
    engine = PatchCoreEngine(settings, lazy_backbone=False)
    backend_name = engine.ensure_backbone_ready(timeout=300.0)
    print(f"[VisionGuard Edge] Active Runtime Backend: {backend_name}")

    # Copy selected golden images into a temporary calibration directory
    with tempfile.TemporaryDirectory(prefix="vg_mvtec_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for p in train_images:
            shutil.copy2(p, tmp_path / p.name)

        print(f"[VisionGuard Edge] Calibrating SKU '{sku}' on {len(train_images)} golden images...")
        cal_meta = engine.calibrate_line(sku=sku, image_dir=tmp_path)
        print(
            f"[VisionGuard Edge] Calibration done in {cal_meta['elapsed_seconds']}s "
            f"(coreset={cal_meta['coreset_size']} prototypes)"
        )

    # Evaluate test set
    y_true: list[int] = []
    y_scores: list[float] = []
    latencies_ms: list[float] = []

    subfolders = sorted(p for p in test_dir.iterdir() if p.is_dir())
    if not subfolders:
        print(f"ERROR: No test subfolders found in {test_dir}.", file=sys.stderr)
        return 1

    t_eval_start = time.perf_counter()
    for sub in subfolders:
        label = 0 if sub.name.lower() == "good" else 1
        for img_path in collect_images(sub):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            res = engine.inspect_frame(frame, threshold=args.threshold, render_overlay=False)
            y_true.append(label)
            y_scores.append(res.anomaly_score)
            latencies_ms.append(res.inference_ms)
    total_eval_s = time.perf_counter() - t_eval_start

    y_true_arr = np.array(y_true, dtype=np.int32)
    y_score_arr = np.array(y_scores, dtype=np.float32)

    if len(np.unique(y_true_arr)) < 2:
        auroc = float("nan")
    else:
        auroc = float(roc_auc_score(y_true_arr, y_score_arr))

    preds_at_thresh = (y_score_arr >= args.threshold).astype(np.int32)
    f1_at_thresh = float(f1_score(y_true_arr, preds_at_thresh, zero_division=0))

    # Sweep thresholds to also report optimal F1
    best_f1 = 0.0
    best_t = args.threshold
    for t in np.linspace(0.05, 0.95, 91):
        f1_val = float(f1_score(y_true_arr, (y_score_arr >= t).astype(np.int32), zero_division=0))
        if f1_val > best_f1:
            best_f1 = f1_val
            best_t = float(t)

    avg_latency_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = (1000.0 / avg_latency_ms) if avg_latency_ms > 0 else 0.0

    summary = {
        "category": dataset_dir.name,
        "sku": sku,
        "runtime_backend": backend_name,
        "train_images": len(train_images),
        "test_images": len(y_true),
        "calibration_seconds": cal_meta["elapsed_seconds"],
        "image_auroc": round(auroc, 4) if not np.isnan(auroc) else None,
        "f1_at_threshold": round(f1_at_thresh, 4),
        "threshold": args.threshold,
        "best_f1": round(best_f1, 4),
        "best_threshold": round(best_t, 2),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "fps": round(fps, 1),
        "total_eval_seconds": round(total_eval_s, 2),
    }

    print("\n================ MVTec AD Benchmark Report ================")
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")
    print("===========================================================\n")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
