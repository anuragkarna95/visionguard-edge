#!/usr/bin/env python3
"""Head-to-Head Benchmark: DINOv2-Reg4 ViT-Small + SimpleNet Adapter vs WideResNet50-2 on Real MVTec AD."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import settings
from backend.dinov2_simplenet import DINOv2SimpleNetEngine


def _best_f1(yt: np.ndarray, ys: np.ndarray) -> float:
    lo, hi = float(np.min(ys)), float(np.max(ys))
    best = 0.0
    for t in np.linspace(lo, hi, 100):
        f1 = float(f1_score(yt, (ys >= t).astype(np.int32), zero_division=0))
        if f1 > best:
            best = f1
    return round(best, 4)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("/tmp/mvtec_real/capsule"))
    parser.add_argument("--max-train", type=int, default=50)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    root = args.dataset_dir.resolve()
    train_paths = sorted((root / "train" / "good").glob("*.png"))[: args.max_train]
    if not train_paths:
        print(f"ERROR: No training images found in {root / 'train' / 'good'}", file=sys.stderr)
        return 1

    train_frames = [cv2.imread(str(p)) for p in train_paths]
    engine = DINOv2SimpleNetEngine(models_dir=settings.MODELS_DIR, img_size=args.img_size)
    cal = engine.calibrate(train_frames)

    ir_mb = (
        engine.ir_fp16_path.stat().st_size + engine.ir_fp16_path.with_suffix(".bin").stat().st_size
    ) / (1024 * 1024)

    yt, y_sn, y_knn = [], [], []
    sn_ms, hyb_ms, head_ms = [], [], []

    for sub in sorted((root / "test").iterdir()):
        if not sub.is_dir():
            continue
        lbl = 0 if sub.name == "good" else 1
        for p in sorted(sub.glob("*.png")):
            fr = cv2.imread(str(p))
            if fr is None:
                continue
            out = engine.score_frame(fr)
            yt.append(lbl)
            y_sn.append(out["simplenet_score"])
            y_knn.append(out["coreset_score"])
            sn_ms.append(out["total_simplenet_ms"])
            hyb_ms.append(out["total_hybrid_ms"])
            head_ms.append(out["simplenet_head_ms"])

    yt_a = np.array(yt, dtype=np.int32)
    sn_a = np.array(y_sn, dtype=np.float32)
    knn_a = np.array(y_knn, dtype=np.float32)

    # Normalize each to [0, 1] for hybrid ensemble
    sn_n = (sn_a - sn_a.min()) / max(float(sn_a.max() - sn_a.min()), 1e-6)
    knn_n = (knn_a - knn_a.min()) / max(float(knn_a.max() - knn_a.min()), 1e-6)
    hyb_a = 0.35 * sn_n + 0.65 * knn_n

    report = {
        "category": root.name,
        "backbone": "vit_small_patch14_reg4_dinov2 (OpenVINO FP16 IR)",
        "img_size": args.img_size,
        "fp16_ir_size_mb": round(ir_mb, 1),
        "train_images": len(train_frames),
        "test_images": len(yt),
        "calibration_seconds": cal["total_calibration_seconds"],
        "simplenet_only": {
            "auroc": round(float(roc_auc_score(yt_a, sn_a)), 4),
            "best_f1": _best_f1(yt_a, sn_a),
            "mean_ms": round(float(np.mean(sn_ms)), 2),
            "head_only_ms": round(float(np.mean(head_ms)), 3),
            "fps": round(1000.0 / float(np.mean(sn_ms)), 1),
        },
        "dinov2_coreset": {
            "auroc": round(float(roc_auc_score(yt_a, knn_a)), 4),
            "best_f1": _best_f1(yt_a, knn_a),
            "mean_ms": round(float(np.mean(hyb_ms)), 2),
            "fps": round(1000.0 / float(np.mean(hyb_ms)), 1),
        },
        "hybrid_dinov2_simplenet": {
            "auroc": round(float(roc_auc_score(yt_a, hyb_a)), 4),
            "best_f1": _best_f1(yt_a, hyb_a),
            "mean_ms": round(float(np.mean(hyb_ms)), 2),
            "fps": round(1000.0 / float(np.mean(hyb_ms)), 1),
        },
    }

    out_path = settings.EVALS_DIR / f"dinov2_simplenet_{root.name}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== DINOv2-Reg4 ViT-Small + SimpleNet Real MVTec Benchmark ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
