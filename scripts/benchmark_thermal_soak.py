#!/usr/bin/env python3
"""Sustained CPU Thermal-Soak Benchmark for VisionGuard Edge.

Runs continuous sequential inference on local CPU with optional foveated 2x micro-zoom
and strided OCR active simultaneously. Measures first-window vs final-window p50/p95/p99
latency (ms), throughput (FPS), thermal throttling drift (%), and peak RSS memory (MB).

Usage:
    .venv/bin/python scripts/benchmark_thermal_soak.py --duration-sec 30 --enable-foveated --enable-ocr
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import settings
from backend.engine import SecondaryInspector, VisionGuardEngine


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    if platform.system() == "Darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024.0, 2)


def _synth_frame(rng: np.random.Generator, inject_borderline: bool = False) -> np.ndarray:
    img = np.full((480, 640, 3), (24, 27, 32), dtype=np.uint8)
    cv2.rectangle(img, (200, 155), (440, 325), (170, 176, 184), -1)
    cv2.circle(img, (320, 240), 28, (42, 46, 52), -1)
    cv2.putText(img, "LOT-VG2026A EXP:2027-12", (218, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 45, 52), 1)
    if inject_borderline:
        # Subtle scuff that lands in borderline zone to exercise foveated 2x micro-zoom
        cv2.line(img, (260, 210), (310, 250), (95, 95, 130), 3)
    noise = rng.normal(0, 2.0, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _window_stats(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0, "fps": 0.0}
    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "count": int(arr.size),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "fps": round(1000.0 / max(mean_ms, 0.01), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionGuard Edge CPU Thermal-Soak Benchmark")
    parser.add_argument("--duration-sec", type=int, default=120, help="Soak duration in seconds")
    parser.add_argument("--enable-foveated", action="store_true", help="Enable 2x foveated micro-zoom path")
    parser.add_argument("--enable-ocr", action="store_true", help="Enable strided OCR + OpenCV SecondaryInspector")
    args = parser.parse_args()

    rng = np.random.default_rng(2026)
    engine = VisionGuardEngine(settings, lazy_backbone=False)
    runtime = engine.ensure_backbone_ready(timeout=180.0)
    secondary = SecondaryInspector(settings) if args.enable_ocr else None

    # Calibrate on 8 synthetic golden frames if foveated coreset is requested and not present
    if args.enable_foveated and engine._fovea_coreset is None:
        with tempfile.TemporaryDirectory(prefix="vg_soak_") as tmp:
            tdir = Path(tmp)
            for i in range(8):
                cv2.imwrite(str(tdir / f"g_{i:02d}.jpg"), _synth_frame(rng, inject_borderline=False))
            engine.calibrate_line(sku="thermal_soak_sku", image_dir=tdir)
    elif not args.enable_foveated:
        engine._fovea_coreset = None

    # Warmup 3 frames
    for _ in range(3):
        engine.inspect_frame(_synth_frame(rng), render_overlay=False)

    duration = max(5, int(args.duration_sec))
    window_span = min(60.0, duration / 2.0)

    print(
        f"[Thermal Soak] Starting {duration}s CPU soak on '{runtime}' "
        f"(foveated={args.enable_foveated}, ocr={args.enable_ocr})..."
    )

    t_start = time.perf_counter()
    first_win: list[float] = []
    final_win: list[float] = []
    all_lat: list[float] = []
    frame_idx = 0

    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= duration:
            break
        frame_idx += 1
        frame = _synth_frame(rng, inject_borderline=(args.enable_foveated and frame_idx % 3 == 0))
        t0 = time.perf_counter()
        _ = engine.inspect_frame(frame, render_overlay=False)
        if secondary is not None:
            _ = secondary.inspect(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        all_lat.append(dt_ms)

        if elapsed <= window_span:
            first_win.append(dt_ms)
        if elapsed >= (duration - window_span):
            final_win.append(dt_ms)

    first_stats = _window_stats(first_win)
    final_stats = _window_stats(final_win)
    overall_stats = _window_stats(all_lat)

    # Thermal throttling drift (% increase in p50 latency from first window to final window)
    drift_pct = (
        round(((final_stats["p50_ms"] - first_stats["p50_ms"]) / max(first_stats["p50_ms"], 0.01)) * 100.0, 2)
        if first_stats["p50_ms"] > 0
        else 0.0
    )

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "runtime_backend": runtime,
        "duration_sec": duration,
        "enable_foveated": bool(args.enable_foveated),
        "enable_ocr": bool(args.enable_ocr),
        "total_frames": len(all_lat),
        "peak_rss_mb": _peak_rss_mb(),
        "thermal_throttling_drift_pct": drift_pct,
        "first_window": first_stats,
        "final_window": final_stats,
        "overall": overall_stats,
    }

    out_path = settings.DATA_DIR / "thermal_soak_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ CPU THERMAL-SOAK REPORT ================")
    print(f"  Runtime Backend : {runtime}")
    print(f"  Duration        : {duration}s ({len(all_lat)} frames)")
    print(f"  First Window    : p50={first_stats['p50_ms']}ms  p95={first_stats['p95_ms']}ms  p99={first_stats['p99_ms']}ms  ({first_stats['fps']} FPS)")
    print(f"  Final Window    : p50={final_stats['p50_ms']}ms  p95={final_stats['p95_ms']}ms  p99={final_stats['p99_ms']}ms  ({final_stats['fps']} FPS)")
    print(f"  Thermal Drift   : {drift_pct:+.2f}%")
    print(f"  Peak RSS Memory : {report['peak_rss_mb']} MB")
    print(f"  Report Saved    : {out_path}")
    print("=========================================================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
