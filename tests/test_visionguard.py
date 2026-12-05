"""Automated pytest Unit & Integration Suite for VisionGuard Edge."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from backend.audio_fusion import MultimodalKalmanFusion
from backend.causal_conformal import (
    AdaptiveConformalCalibrator,
    CostOptimalController,
    TransportLagCausalEngine,
)
from backend.config import Settings
from backend.copilot import GroundedPlantCopilot, format_prometheus_metrics
from backend.database import InspectionDatabase
from backend.plc_trigger import PLCController
from backend.rsi_engine import RSIEvolutionManager


def test_sqlite_wal_oee_and_rsi_audit(tmp_path: Path) -> None:
    db = InspectionDatabase(tmp_path / "test.db")
    try:
        i1 = db.log_inspection(sku="sku_a", anomaly_score=0.12, is_defect=False, inference_ms=25.0)
        i2 = db.log_inspection(sku="sku_a", anomaly_score=0.88, is_defect=True, inference_ms=30.0, plc_ms=0.05)
        assert i2 > i1

        d1 = db.log_defect(
            inspection_id=i2,
            sku="sku_a",
            anomaly_score=0.88,
            severity="CRITICAL",
            image_filename="test.jpg",
            bbox=[10, 10, 40, 40],
        )
        db.update_vlm_result(d1, status="ANALYZED", root_cause="Surface gouge", confidence=0.92)
        defects = db.get_recent_defects(limit=5)
        assert len(defects) == 1
        assert defects[0]["vlm_root_cause"] == "Surface gouge"

        oee = db.get_shift_oee(hours=8)
        assert oee["total"] == 2
        assert oee["passed"] == 1
        assert oee["rejected"] == 1
        assert oee["pass_pct"] == 50.0

        db.log_rsi_generation(
            {
                "generation": 1,
                "parent_version": "v0_baseline",
                "challenger_version": "v1_neural_rsi",
                "active_version": "v1_neural_rsi",
                "decision": "PROMOTED",
            }
        )
        gens = db.get_rsi_generations(limit=5)
        assert len(gens) == 1 and gens[0]["decision"] == "PROMOTED"
    finally:
        db.close()


def test_plc_sub_10ms_trigger_and_auto_deenergize() -> None:
    cfg = Settings(PLC_MODE="SIMULATED", PLC_PULSE_MS=20)
    plc = PLCController(cfg)
    try:
        evt = plc.trigger_reject(pulse_ms=20)
        assert evt["triggered"] is True
        assert evt["latency_ms"] < 10.0
        assert plc.status()["coil_energized"] is True
        time.sleep(0.05)
        assert plc.status()["coil_energized"] is False
    finally:
        plc.close()


def test_kalman_sensor_fusion_suppresses_single_sensor_glitch() -> None:
    kf = MultimodalKalmanFusion(process_noise_q=0.02, r_vision=0.08, r_audio=0.18)
    for _ in range(15):
        kf.update(0.10, 0.10, threshold=0.55, dt=0.05)
    # Single-frame visual glitch while audio stays calm
    glitch = kf.update(0.85, 0.10, threshold=0.55, dt=0.05)
    assert glitch["kalman_score"] < 0.55
    assert glitch["fusion_state"] == "VISUAL_ONLY"


def test_transport_lag_causal_discovery_and_conformal_sla() -> None:
    rng = np.random.default_rng(42)
    n = 180
    true_lag = 20  # 20 * 0.05s = 1.00s
    high = np.clip(0.08 + rng.normal(0.0, 0.02, size=n), 0.01, 1.0)
    high[35:55] = 0.85
    high[100:120] = 0.88
    vis = np.clip(0.10 + rng.normal(0.0, 0.02, size=n), 0.0, 1.0)
    vis[true_lag:] = np.clip(0.9 * high[:-true_lag] + rng.normal(0.0, 0.02, size=n - true_lag), 0.0, 1.0)

    causal = TransportLagCausalEngine(max_lag_steps=40, sample_dt=0.05, window=180)
    res = {}
    for i in range(n):
        res = causal.update(float(vis[i]), {"low": 0.2, "mid": 0.2, "high": float(high[i])})
    assert abs(res["best_lag_seconds"] - 1.0) <= 0.10
    assert res["causal_band"] == "high"
    assert res["peak_corr"] > 0.80

    acp = AdaptiveConformalCalibrator(target_alpha=0.05, gamma=0.04, window=150)
    acp.seed_calibration_scores(rng.normal(0.15, 0.03, size=30).clip(0.01, 0.99))
    conf = {}
    for i in range(80):
        conf = acp.update(float(np.clip(rng.normal(0.15 + 0.0004 * i, 0.03), 0.01, 0.99)), is_true_defect=False)
    assert conf["sla_guaranteed"] is True


def test_neural_rsi_promotion_and_rollback() -> None:
    rng = np.random.default_rng(7)
    n = 240
    x = rng.uniform(0.05, 0.40, size=(n, 7)).astype(np.float32)
    y = np.zeros(n, dtype=np.int32)
    idx = rng.choice(n, size=80, replace=False)
    x[idx, 0] = rng.uniform(0.40, 0.60, size=80)
    x[idx, 3] = rng.uniform(0.70, 0.95, size=80)
    x[idx, 4] = rng.uniform(0.45, 0.65, size=80)
    x[idx, 6] = rng.uniform(0.01, 0.06, size=80)
    y[idx] = 1

    rsi = RSIEvolutionManager(c_escape=120.0, c_scrap=4.0, max_latency_ms=5.0)
    g1 = rsi.evolve_generation(eval_data=(x, y))
    assert g1["decision"] == "PROMOTED"
    assert g1["challenger_metrics"]["expected_cost_per_100"] < g1["champion_metrics"]["expected_cost_per_100"]

    rb = rsi.rollback()
    assert rb["rolled_back"] is True
    assert rb["active_version"] == "v0_baseline"


def test_grounded_copilot_and_prometheus_metrics() -> None:
    econ = CostOptimalController().evaluate(p_defect=0.80, kalman_velocity=0.1, hf_energy=0.2)
    assert econ["optimal_reject"] is True
    snap = {
        "oee": {"total": 100, "passed": 92, "rejected": 8, "pass_pct": 92.0, "avg_inference_ms": 34.0},
        "causal": {"best_lag_seconds": 1.5, "causal_band": "high", "peak_corr": 0.91, "granger_f_stat": 12.4},
        "economics": econ,
        "rsi": {"active_version": "v1_neural_rsi", "generation": 1, "experience_samples": 120, "rollback_depth": 1},
        "plc": {"active_mode": "SIMULATED", "coil_address": "0x01", "last_trigger_ms": 0.005},
        "engine": {"active_sku": "bottle_v1", "runtime_backend": "openvino_cpu_fp16"},
        "autonomous": {"phase": "MONITORING", "cycles_completed": 100, "drift_index": 0.05, "p95_latency_ms": 36.0},
        "kalman": {"kalman_score": 0.14},
    }
    copilot = GroundedPlantCopilot()
    qa = copilot.answer_question("What is our current shift yield?", snap)
    assert qa["grounded"] is True
    assert "92.00%" in qa["answer"]

    prom = format_prometheus_metrics(snap)
    assert "visionguard_inspections_total 100" in prom
    assert "visionguard_causal_lag_seconds 1.500" in prom


def test_part_presence_gate_skips_static_belt() -> None:
    from backend.autonomous import PartPresenceGate

    gate = PartPresenceGate(motion_threshold=3.0, heartbeat_s=10.0)
    empty_belt = np.full((240, 320, 3), 30, dtype=np.uint8)
    part_frame = empty_belt.copy()
    part_frame[60:180, 90:230] = 200

    # First frame triggers, next 9 static frames are skipped
    assert gate.should_inspect(empty_belt, enabled=True) is True
    skipped = sum(not gate.should_inspect(empty_belt, enabled=True) for _ in range(9))
    assert skipped == 9
    # New part entering frame triggers immediately
    assert gate.should_inspect(part_frame, enabled=True) is True
    assert gate.compute_saved_pct() >= 80.0
