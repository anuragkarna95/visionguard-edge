#!/usr/bin/env python3
"""VisionGuard Edge — 4-Pillar Automated Benchmark & Evaluation Suite.

Evaluates:
  1. Visual Anomaly Detection (Image AUROC, Best F1, Precision, Recall, FPR, per-defect recall)
  2. Edge Inference Latency & Throughput SLA (Mean, P50, P95, P99 ms, FPS)
  3. PLC Rejector Determinism SLA (Mean, P95, Max < 10ms)
  4. Autonomous Closed-Loop Drift Detection & Self-Healing

Saves machine-readable report to `data/evals/latest_eval_report.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.alerts import AlertDispatcher
from backend.audio_fusion import MultimodalKalmanFusion
from backend.autonomous import AutonomousSupervisor
from backend.causal_conformal import (
    AdaptiveConformalCalibrator,
    CostOptimalController,
    TransportLagCausalEngine,
)
from backend.config import Settings, settings
from backend.database import InspectionDatabase
from backend.engine import PatchCoreEngine, SecondaryInspector
from backend.plc_trigger import PLCController
from backend.rsi_engine import RSIEvolutionManager


def _render_industrial_part(
    rng: np.random.Generator,
    defect_type: str = "good",
    brightness_shift: int = 0,
) -> np.ndarray:
    """Synthesize a realistic 640x480 industrial metal housing with optional controlled defects."""
    w, h = 640, 480
    frame = np.full((h, w, 3), (24, 27, 32), dtype=np.uint8)

    # Conveyor slats
    slat_off = int(rng.integers(0, 48))
    for x in range(-48, w + 48, 48):
        cv2.line(frame, (x + slat_off, 40), (x + slat_off, h - 40), (36, 40, 48), 2)
    cv2.line(frame, (0, 40), (w, 40), (70, 78, 90), 3)
    cv2.line(frame, (0, h - 40), (w, h - 40), (70, 78, 90), 3)

    # Housing with slight natural conveyor jitter
    jx = int(rng.integers(-6, 7))
    jy = int(rng.integers(-5, 6))
    pw, ph = 240, 170
    x1 = (w - pw) // 2 + jx
    y1 = (h - ph) // 2 + jy
    x2, y2 = x1 + pw, y1 + ph

    base_tone = int(np.clip(168 + brightness_shift + int(rng.integers(-4, 5)), 80, 235))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (base_tone, base_tone + 6, base_tone + 12), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (215, 222, 230), 2)

    # 4 corner mounting holes
    holes = [(x1 + 26, y1 + 26), (x2 - 26, y1 + 26), (x1 + 26, y2 - 26), (x2 - 26, y2 - 26)]
    for idx, (cx, cy) in enumerate(holes):
        if defect_type == "missing_hole" and idx == 1:
            continue
        cv2.circle(frame, (cx, cy), 10, (32, 36, 42), -1)
        cv2.circle(frame, (cx, cy), 10, (110, 118, 128), 2)

    # Center bearing ring
    cv2.circle(frame, (x1 + pw // 2, y1 + ph // 2), 34, (130, 138, 148), 6)
    cv2.circle(frame, (x1 + pw // 2, y1 + ph // 2), 20, (42, 46, 52), -1)

    # Laser markings
    cv2.putText(frame, "LOT-VG2026A", (x1 + 48, y1 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 45, 52), 1, cv2.LINE_AA)
    cv2.putText(frame, "EXP:2027-12", (x1 + 52, y2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 45, 52), 1, cv2.LINE_AA)

    # Controlled defect injections
    if defect_type == "scratch":
        p1 = (x1 + int(rng.integers(45, 80)), y1 + int(rng.integers(45, 80)))
        p2 = (x1 + int(rng.integers(155, 205)), y1 + int(rng.integers(105, 140)))
        cv2.line(frame, p1, p2, (20, 20, 190), 6)
        cv2.line(frame, (p1[0] + 2, p1[1] - 2), (p2[0] + 2, p2[1] - 2), (240, 240, 255), 2)
    elif defect_type == "burn_spot":
        cx = x1 + int(rng.integers(75, 175))
        cy = y1 + int(rng.integers(55, 125))
        cv2.circle(frame, (cx, cy), 22, (20, 35, 155), -1)
        cv2.circle(frame, (cx, cy), 11, (15, 15, 28), -1)
    elif defect_type == "contamination":
        pts = np.array(
            [
                [x1 + 130, y1 + 45],
                [x1 + 195, y1 + 55],
                [x1 + 185, y1 + 115],
                [x1 + 125, y1 + 100],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [pts], (35, 65, 25))
    elif defect_type == "edge_chip":
        pts = np.array([[x2 - 42, y1], [x2, y1], [x2, y1 + 42]], dtype=np.int32)
        cv2.fillPoly(frame, [pts], (24, 27, 32))

    noise = rng.normal(0, 2.0, frame.shape).astype(np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def run_vision_eval(engine: PatchCoreEngine, quick: bool = False) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    n_train = 20 if quick else 30
    n_good_test = 20 if quick else 30
    defect_types = ["scratch", "burn_spot", "contamination", "edge_chip", "missing_hole"]
    n_per_defect = 4 if quick else 6

    with tempfile.TemporaryDirectory(prefix="vg_eval_") as tmp:
        train_dir = Path(tmp) / "train_good"
        train_dir.mkdir()
        for i in range(n_train):
            cv2.imwrite(str(train_dir / f"good_{i:03d}.jpg"), _render_industrial_part(rng, "good"))

        cal_meta = engine.calibrate_line(sku="eval_benchmark_sku", image_dir=train_dir)

    y_true: list[int] = []
    y_scores: list[float] = []
    per_class_scores: dict[str, list[float]] = {"good": []}
    for dt in defect_types:
        per_class_scores[dt] = []

    for _ in range(n_good_test):
        res = engine.inspect_frame(_render_industrial_part(rng, "good"), render_overlay=False)
        y_true.append(0)
        y_scores.append(res.anomaly_score)
        per_class_scores["good"].append(res.anomaly_score)

    for dt in defect_types:
        for _ in range(n_per_defect):
            res = engine.inspect_frame(_render_industrial_part(rng, dt), render_overlay=False)
            y_true.append(1)
            y_scores.append(res.anomaly_score)
            per_class_scores[dt].append(res.anomaly_score)

    yt = np.array(y_true, dtype=np.int32)
    ys = np.array(y_scores, dtype=np.float32)
    auroc = float(roc_auc_score(yt, ys))

    best_f1, best_t = 0.0, 0.55
    for t in np.linspace(0.05, 0.95, 91):
        f1 = float(f1_score(yt, (ys >= t).astype(np.int32), zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)

    preds = (ys >= best_t).astype(np.int32)
    precision = float(precision_score(yt, preds, zero_division=0))
    recall = float(recall_score(yt, preds, zero_division=0))
    fp = int(np.sum((preds == 1) & (yt == 0)))
    tn = int(np.sum((preds == 0) & (yt == 0)))
    fpr = fp / max(fp + tn, 1)

    per_class_mean = {k: round(float(np.mean(v)), 4) for k, v in per_class_scores.items()}

    return {
        "train_images": n_train,
        "test_images": len(y_true),
        "calibration_seconds": cal_meta["elapsed_seconds"],
        "coreset_size": cal_meta["coreset_size"],
        "image_auroc": round(auroc, 4),
        "best_f1": round(best_f1, 4),
        "best_threshold": round(best_t, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "per_class_mean_score": per_class_mean,
        "gate_passed": auroc >= 0.90 and best_f1 >= 0.85,
    }


def run_latency_eval(engine: PatchCoreEngine, n_frames: int = 40) -> dict[str, Any]:
    rng = np.random.default_rng(99)
    sample = _render_industrial_part(rng, "good")
    # Warmup
    for _ in range(5):
        engine.inspect_frame(sample, render_overlay=False)

    latencies: list[float] = []
    for _ in range(n_frames):
        res = engine.inspect_frame(sample, render_overlay=False)
        latencies.append(res.inference_ms)

    arr = np.array(latencies, dtype=np.float32)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    p99_ms = float(np.percentile(arr, 99))
    fps = 1000.0 / max(mean_ms, 0.01)

    return {
        "frames_measured": n_frames,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "p99_ms": round(p99_ms, 2),
        "fps": round(fps, 1),
        "gate_passed": mean_ms <= 160.0,
    }


def run_plc_eval(n_pulses: int = 20) -> dict[str, Any]:
    plc = PLCController(settings)
    latencies: list[float] = []
    try:
        for _ in range(n_pulses):
            evt = plc.trigger_reject(pulse_ms=10)
            latencies.append(float(evt["latency_ms"]))
            time.sleep(0.012)
    finally:
        plc.close()

    arr = np.array(latencies, dtype=np.float32)
    max_ms = float(np.max(arr))
    return {
        "mode": settings.PLC_MODE,
        "pulses_tested": n_pulses,
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(max_ms, 3),
        "sla_limit_ms": 10.0,
        "gate_passed": max_ms < 10.0,
    }


def run_autonomy_drift_eval(engine: PatchCoreEngine) -> dict[str, Any]:
    """Verify AutonomousSupervisor detects a drift storm and self-heals the threshold."""
    with tempfile.TemporaryDirectory(prefix="vg_drift_") as tmp:
        db = InspectionDatabase(Path(tmp) / "drift_test.db")
        plc = PLCController(settings)
        alerts = AlertDispatcher(settings)
        sec = SecondaryInspector(settings)
        thresh_box = {"val": 0.55}

        sup = AutonomousSupervisor(
            settings=settings,
            grabber=None,
            engine=engine,
            secondary=sec,
            plc=plc,
            alerts=alerts,
            db=db,
            get_thresholds=lambda: (thresh_box["val"], 0.85),
            set_threshold=lambda v: thresh_box.__setitem__("val", v),
        )

        # Inject simulated drift storm (70% false-positive rate with elevated scores)
        for i in range(60):
            score = 0.62 if i % 10 < 7 else 0.30
            sup._scores_win.append(score)
            sup._defects_win.append(1 if score >= thresh_box["val"] else 0)
            sup._latency_win.append(14.0)

        sup._evaluate_drift_and_heal()
        events = db.get_autonomous_events(limit=5)
        healed = sup.drift_recoveries >= 1 and thresh_box["val"] > 0.55
        plc.close()
        db.close()

        return {
            "initial_threshold": 0.55,
            "adapted_threshold": thresh_box["val"],
            "drift_index": sup.drift_index,
            "drift_recoveries": sup.drift_recoveries,
            "events_logged": len(events),
            "gate_passed": healed,
        }


def run_kalman_fusion_eval() -> dict[str, Any]:
    """Pillar 5: Verify Multimodal Linear Kalman Filter noise suppression & cross-modal correlation."""
    rng = np.random.default_rng(7)
    kf = MultimodalKalmanFusion(process_noise_q=0.02, r_vision=0.08, r_audio=0.18, corr_window=60)

    # True latent signal: calm (0.12) for 30 ticks, correlated fault (0.85) for 20 ticks, calm (0.12) for 20 ticks
    true_sig = np.concatenate([np.full(30, 0.12), np.full(20, 0.85), np.full(20, 0.12)])
    vis_obs = np.clip(true_sig + rng.normal(0.0, 0.08, size=true_sig.size), 0.0, 1.0)
    aud_obs = np.clip(true_sig + rng.normal(0.0, 0.10, size=true_sig.size), 0.0, 1.0)

    # Inject a single-frame false-positive visual glitch on frame 12 (audio stays calm)
    vis_obs[12] = 0.88

    fused_scores: list[float] = []
    correlated_fault_hits = 0
    final_corr = 0.0

    for v, a in zip(vis_obs, aud_obs):
        out = kf.update(float(v), float(a), threshold=0.55, dt=0.05)
        fused_scores.append(float(out["kalman_score"]))
        if out["fusion_state"] == "CORRELATED_FAULT":
            correlated_fault_hits += 1
        final_corr = float(out["vision_audio_corr"])

    fused_arr = np.array(fused_scores, dtype=np.float64)
    raw_vis_rmse = float(np.sqrt(np.mean((vis_obs - true_sig) ** 2)))
    fused_rmse = float(np.sqrt(np.mean((fused_arr - true_sig) ** 2)))
    glitch_suppressed = fused_arr[12] < 0.55  # Single-sensor glitch should NOT trigger false reject

    return {
        "raw_vision_rmse": round(raw_vis_rmse, 4),
        "kalman_fused_rmse": round(fused_rmse, 4),
        "vision_audio_corr": round(final_corr, 3),
        "correlated_fault_hits": correlated_fault_hits,
        "single_glitch_suppressed": bool(glitch_suppressed),
        "gate_passed": bool(final_corr >= 0.70 and glitch_suppressed and correlated_fault_hits >= 15),
    }


def run_causal_conformal_eval() -> dict[str, Any]:
    """Pillar 6: Prove online discovery of 1.5s upstream lag (30 steps @ 50ms) + Conformal FPR SLA."""
    rng = np.random.default_rng(101)
    true_lag_steps = 30  # 30 * 0.05s = 1.50s conveyor travel time
    n = 220

    # Upstream high-frequency bearing chatter bursts at t = 40..60 and t = 120..145
    high_band = np.clip(0.08 + rng.normal(0.0, 0.02, size=n), 0.01, 1.0)
    high_band[40:60] = np.clip(0.78 + rng.normal(0.0, 0.04, size=20), 0.0, 1.0)
    high_band[120:145] = np.clip(0.84 + rng.normal(0.0, 0.04, size=25), 0.0, 1.0)
    low_band = np.clip(0.30 + rng.normal(0.0, 0.03, size=n), 0.01, 1.0)
    mid_band = np.clip(0.20 + rng.normal(0.0, 0.03, size=n), 0.01, 1.0)

    # Downstream visual defect appears `true_lag_steps` later
    vis = np.clip(0.10 + rng.normal(0.0, 0.025, size=n), 0.0, 1.0)
    vis[true_lag_steps:] = np.clip(
        0.92 * high_band[:-true_lag_steps] + rng.normal(0.0, 0.03, size=n - true_lag_steps),
        0.0,
        1.0,
    )

    causal = TransportLagCausalEngine(max_lag_steps=50, sample_dt=0.05, window=220)
    out = {}
    for i in range(n):
        out = causal.update(
            float(vis[i]),
            {"low": float(low_band[i]), "mid": float(mid_band[i]), "high": float(high_band[i])},
        )

    lag_err_s = abs(float(out["best_lag_seconds"]) - 1.50)

    # Adaptive Conformal Prediction FPR guarantee test under normal stream with mild shift
    acp = AdaptiveConformalCalibrator(target_alpha=0.05, gamma=0.04, window=200)
    acp.seed_calibration_scores(rng.normal(0.18, 0.04, size=40).clip(0.01, 0.99))
    conf_out = {}
    for i in range(120):
        # Introduce gradual +0.06 illumination drift on normal parts
        score = float(np.clip(rng.normal(0.18 + 0.0005 * i, 0.04), 0.01, 0.99))
        conf_out = acp.update(score, is_true_defect=False)

    gate_passed = bool(
        lag_err_s <= 0.15
        and out["causal_band"] == "high"
        and out["peak_corr"] >= 0.80
        and conf_out["sla_guaranteed"]
    )
    return {
        "true_lag_seconds": 1.50,
        "discovered_lag_seconds": out["best_lag_seconds"],
        "lag_error_seconds": round(lag_err_s, 3),
        "causal_band": out["causal_band"],
        "peak_corr": out["peak_corr"],
        "granger_f_stat": out["granger_f_stat"],
        "conformal_empirical_fpr": conf_out["empirical_fpr"],
        "conformal_target_alpha": conf_out["target_alpha"],
        "conformal_sla_guaranteed": conf_out["sla_guaranteed"],
        "gate_passed": gate_passed,
    }


def run_neural_rsi_eval() -> dict[str, Any]:
    """Pillar 7: Multi-generation Eval-Gated Neural RSI proving cost reduction & safe promotion."""
    rng = np.random.default_rng(314)
    n = 320
    # 7 features: [vision, low_lag, mid_lag, high_lag, kalman, vel, conf_p]
    # Non-linear interaction defect: occurs when vision is moderately high AND upstream high_lag is elevated
    x = rng.uniform(0.05, 0.45, size=(n, 7)).astype(np.float32)
    y = np.zeros(n, dtype=np.int32)
    # 35% true defects with non-linear cross-modal signature that linear baseline under-detects
    def_idx = rng.choice(n, size=int(n * 0.35), replace=False)
    for idx in def_idx:
        x[idx, 0] = rng.uniform(0.38, 0.62)  # moderate vision score
        x[idx, 3] = rng.uniform(0.65, 0.95)  # strong lagged HF bearing acoustic spike
        x[idx, 4] = rng.uniform(0.42, 0.68)  # kalman score
        x[idx, 5] = rng.uniform(0.08, 0.35)  # positive velocity
        x[idx, 6] = rng.uniform(0.01, 0.08)  # tiny conformal p-value
        y[idx] = 1

    rsi = RSIEvolutionManager(c_escape=120.0, c_scrap=4.0, max_latency_ms=2.0)
    gens = [rsi.evolve_generation(eval_data=(x, y)) for _ in range(3)]

    baseline_cost = gens[0]["champion_metrics"]["expected_cost_per_100"]
    promoted_gens = [g for g in gens if g["decision"] == "PROMOTED"]
    best_cost = min(
        [baseline_cost] + [g["challenger_metrics"]["expected_cost_per_100"] for g in promoted_gens]
    )
    final_f1 = (
        promoted_gens[-1]["challenger_metrics"]["f1"]
        if promoted_gens
        else gens[0]["champion_metrics"]["f1"]
    )
    final_lat = (
        promoted_gens[-1]["challenger_metrics"]["latency_ms"]
        if promoted_gens
        else gens[0]["champion_metrics"]["latency_ms"]
    )

    # Verify rollback works and then re-promote is safe
    rb = rsi.rollback()

    gate_passed = bool(
        len(promoted_gens) >= 1
        and best_cost < baseline_cost
        and final_f1 >= 0.90
        and final_lat <= 2.0
        and rb["rolled_back"]
    )
    return {
        "generations_run": len(gens),
        "promotions": len(promoted_gens),
        "baseline_cost_per_100": baseline_cost,
        "best_rsi_cost_per_100": best_cost,
        "cost_reduction_pct": round(((baseline_cost - best_cost) / max(baseline_cost, 1e-6)) * 100.0, 1),
        "final_f1": final_f1,
        "final_latency_ms": final_lat,
        "rollback_verified": rb["rolled_back"],
        "gate_passed": gate_passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionGuard Edge Automated Eval Suite")
    parser.add_argument("--quick", action="store_true", help="Run faster eval preset")
    args = parser.parse_args()

    print("[VisionGuard Evals] Initializing PatchCoreEngine (WideResNet50-2)...")
    engine = PatchCoreEngine(settings, lazy_backbone=False)
    runtime_backend = engine.ensure_backbone_ready(timeout=240.0)
    print(f"[VisionGuard Evals] Active Runtime Backend: {runtime_backend}")

    print("[VisionGuard Evals] Pillar 1/4: Running Visual Anomaly Detection Eval...")
    vision_eval = run_vision_eval(engine, quick=args.quick)

    print("[VisionGuard Evals] Pillar 2/4: Running Edge Latency & Throughput Eval...")
    latency_eval = run_latency_eval(engine, n_frames=25 if args.quick else 50)

    print("[VisionGuard Evals] Pillar 3/4: Running PLC Determinism (<10ms) Eval...")
    plc_eval = run_plc_eval(n_pulses=15 if args.quick else 25)

    print("[VisionGuard Evals] Pillar 4/5: Running Autonomous Drift-Recovery Eval...")
    autonomy_eval = run_autonomy_drift_eval(engine)

    print("[VisionGuard Evals] Pillar 5/7: Running Multimodal Audio + Kalman Fusion Eval...")
    kalman_eval = run_kalman_fusion_eval()

    print("[VisionGuard Evals] Pillar 6/7: Running Causal Lag Discovery + Conformal SLA Eval...")
    causal_eval = run_causal_conformal_eval()

    print("[VisionGuard Evals] Pillar 7/7: Running Multi-Generation Neural RSI Eval...")
    rsi_eval = run_neural_rsi_eval()

    all_passed = bool(
        vision_eval["gate_passed"]
        and latency_eval["gate_passed"]
        and plc_eval["gate_passed"]
        and autonomy_eval["gate_passed"]
        and kalman_eval["gate_passed"]
        and causal_eval["gate_passed"]
        and rsi_eval["gate_passed"]
    )

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "runtime_backend": runtime_backend,
        "all_gates_passed": all_passed,
        "vision_eval": vision_eval,
        "latency_eval": latency_eval,
        "plc_eval": plc_eval,
        "autonomy_eval": autonomy_eval,
        "kalman_eval": kalman_eval,
        "causal_eval": causal_eval,
        "rsi_eval": rsi_eval,
    }

    settings.EVALS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = settings.EVALS_DIR / "latest_eval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ VISIONGUARD EDGE EVAL SCORECARD ================")
    print(f"  Runtime Backend      : {runtime_backend}")
    print(f"  1. Vision AUROC / F1 : {vision_eval['image_auroc']:.4f} / {vision_eval['best_f1']:.4f}  [{'PASS' if vision_eval['gate_passed'] else 'FAIL'}]")
    print(f"  2. Edge Latency      : mean={latency_eval['mean_ms']}ms  p95={latency_eval['p95_ms']}ms  ({latency_eval['fps']} FPS)  [{'PASS' if latency_eval['gate_passed'] else 'FAIL'}]")
    print(f"  3. PLC Determinism   : mean={plc_eval['mean_ms']}ms  max={plc_eval['max_ms']}ms (<10ms SLA)  [{'PASS' if plc_eval['gate_passed'] else 'FAIL'}]")
    print(f"  4. Autonomy Drift    : {autonomy_eval['initial_threshold']} -> {autonomy_eval['adapted_threshold']} (recoveries={autonomy_eval['drift_recoveries']})  [{'PASS' if autonomy_eval['gate_passed'] else 'FAIL'}]")
    print(f"  5. Kalman Fusion     : r={kalman_eval['vision_audio_corr']:.3f}  glitch_suppressed={kalman_eval['single_glitch_suppressed']}  hits={kalman_eval['correlated_fault_hits']}  [{'PASS' if kalman_eval['gate_passed'] else 'FAIL'}]")
    print(f"  6. Causal+Conformal  : lag={causal_eval['discovered_lag_seconds']}s (true 1.5s)  band={causal_eval['causal_band']}  FPR={causal_eval['conformal_empirical_fpr']:.3f}  [{'PASS' if causal_eval['gate_passed'] else 'FAIL'}]")
    print(f"  7. Neural RSI (3gen) : $/100 {rsi_eval['baseline_cost_per_100']} -> {rsi_eval['best_rsi_cost_per_100']} (-{rsi_eval['cost_reduction_pct']}%)  F1={rsi_eval['final_f1']:.4f}  [{'PASS' if rsi_eval['gate_passed'] else 'FAIL'}]")
    print(f"  OVERALL VERDICT      : {'ALL 7 GATES PASSED' if all_passed else 'GATE FAILURE'}")
    print(f"  Report Saved         : {out_path}")
    print("=================================================================\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
