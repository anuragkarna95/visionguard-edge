"""Deterministic Audit Remediation Verification Tests for VisionGuard Edge."""

from __future__ import annotations

import json
import time
from multiprocessing import shared_memory
from pathlib import Path

import cv2
import numpy as np

from backend.alerts import AlertDispatcher
from backend.autonomous import ActiveLearningGovernanceGate, AutonomousSupervisor
from backend.config import Settings
from backend.database import InspectionDatabase
from backend.engine import SecondaryInspector
from backend.plc_trigger import PLCController, RejectScheduler
from backend.worker import InferenceWorker


class _StubEngine:
    active_sku = "audit_sku"

    def status(self) -> dict:
        return {"calibrated": True, "backbone_ready": True}


def test_autonomous_cannot_relax_past_005_and_alarms_on_spike(tmp_path: Path) -> None:
    cfg = Settings(
        MODELS_DIR=tmp_path / "models",
        DB_PATH=tmp_path / "audit.db",
        PLC_MODE="SIMULATED",
        ADVISORY_ONLY=True,
        AUTO_CALIBRATE_ON_BOOT=False,
        AUTONOMOUS_MAX_DELTA=0.05,
        DRIFT_WINDOW_SIZE=40,
        DRIFT_REJECT_CEILING=0.45,
    )
    sku_dir = cfg.MODELS_DIR / "audit_sku"
    sku_dir.mkdir(parents=True, exist_ok=True)
    (sku_dir / "model_meta.json").write_text(json.dumps({"baseline_threshold": 0.55}), encoding="utf-8")

    db = InspectionDatabase(cfg.DB_PATH)
    plc = PLCController(cfg)
    alerts = AlertDispatcher(cfg)
    sec = SecondaryInspector(cfg)
    thresh_box = {"val": 0.55}

    sup = AutonomousSupervisor(
        settings=cfg,
        grabber=None,
        engine=_StubEngine(),
        secondary=sec,
        plc=plc,
        alerts=alerts,
        db=db,
        get_thresholds=lambda: (thresh_box["val"], 0.80),
        set_threshold=lambda v: thresh_box.__setitem__("val", v),
    )
    try:
        # 1. Verify hard-clamp never exceeds ±0.05 around calibrated baseline (0.55)
        assert sup.apply_clamped_threshold(0.85) == 0.60
        assert sup.apply_clamped_threshold(0.20) == 0.50
        sup.apply_clamped_threshold(0.55)

        # 2. Inject reject-rate spike (80% defects) -> MUST NOT relax threshold; MUST trigger LINE_ALARM + Coil 0x02
        for i in range(40):
            score = 0.72 if i % 5 != 0 else 0.20
            sup._scores_win.append(score)
            sup._defects_win.append(1 if score >= 0.55 else 0)
            sup._latency_win.append(20.0)

        sup._evaluate_drift_and_heal()
        assert thresh_box["val"] == 0.55  # Threshold NOT relaxed
        assert sup.phase == "LINE_ALARM"
        assert plc.status()["alarm_tower_energized"] is True  # Coil 0x02 energized
        assert len(sup.pending_diagnostic_proposals) == 1
        assert sup.pending_diagnostic_proposals[0]["requires_human_approval"] is True
    finally:
        plc.close()
        db.close()


def test_active_learning_blocks_unverified_crops(tmp_path: Path) -> None:
    gate = ActiveLearningGovernanceGate(min_confidence=0.60, max_hamming_dup=4)
    rng = np.random.default_rng(7)
    img1 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img2 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)

    # 1. Unreviewed VLM crop (missing verified_by_human=True) MUST be rejected
    ok_unverified, reason, _ = gate.validate_crop(img1, {"confidence": 0.95, "defect_confirmed": True})
    assert ok_unverified is False
    assert "UNVERIFIED" in reason

    # 2. Low-confidence even if human-verified MUST be rejected
    ok_low_conf, reason2, _ = gate.validate_crop(img1, {"verified_by_human": True, "confidence": 0.35})
    assert ok_low_conf is False
    assert "LOW_CONFIDENCE" in reason2

    # 3. Human-verified + high-confidence crop is approved
    ok_good, _, _ = gate.validate_crop(img1, {"verified_by_human": True, "confidence": 0.90})
    assert ok_good is True

    # 4. Perceptual-hash duplicate of img1 MUST be blocked
    ok_dup, reason_dup, _ = gate.validate_crop(img1.copy(), {"verified_by_human": True, "confidence": 0.92})
    assert ok_dup is False
    assert "DUPLICATE" in reason_dup

    # 5. Directory filter only returns verified unique crops
    al_dir = tmp_path / "active_learning" / "sku_x"
    al_dir.mkdir(parents=True)
    cv2.imwrite(str(al_dir / "c_unverified.jpg"), img2)
    (al_dir / "c_unverified.json").write_text(
        json.dumps({"crop_file": "c_unverified.jpg", "confidence": 0.95, "verified_by_human": False}),
        encoding="utf-8",
    )
    cv2.imwrite(str(al_dir / "c_verified.jpg"), img2)
    (al_dir / "c_verified.json").write_text(
        json.dumps({"crop_file": "c_verified.jpg", "confidence": 0.95, "verified_by_human": True}),
        encoding="utf-8",
    )
    fresh_gate = ActiveLearningGovernanceGate(min_confidence=0.60)
    approved = fresh_gate.filter_directory(tmp_path / "active_learning")
    assert len(approved) == 1
    assert approved[0][1]["crop_file"] == "c_verified.jpg"


def test_encoder_and_velocity_reject_scheduler() -> None:
    # Part A: ENCODER mode (variable speed + multiple in-flight parts)
    cfg_enc = Settings(
        PLC_MODE="SIMULATED",
        PLC_PULSE_MS=10,
        TRACKING_MODE="ENCODER",
        CAMERA_TO_EJECTOR_TICKS=100,
    )
    plc_enc = PLCController(cfg_enc)
    sched_enc = RejectScheduler(plc=plc_enc, settings=cfg_enc)
    try:
        r1 = sched_enc.schedule_reject(score=0.88, severity="CRITICAL")
        assert r1["scheduled"] is True and r1["target_encoder_tick"] == 100
        sched_enc.advance_encoder(40)  # current tick = 40
        r2 = sched_enc.schedule_reject(score=0.77, severity="WARNING")
        assert r2["target_encoder_tick"] == 140
        assert plc_enc.status()["trigger_count"] == 0  # Neither part reached ejector yet

        sched_enc.advance_encoder(60)  # current tick = 100 -> Part 1 fires!
        assert plc_enc.status()["trigger_count"] == 1
        assert sched_enc.status()["in_flight_queue"] == 1

        sched_enc.advance_encoder(40)  # current tick = 140 -> Part 2 fires!
        assert plc_enc.status()["trigger_count"] == 2
        assert sched_enc.status()["in_flight_queue"] == 0
    finally:
        sched_enc.close()
        plc_enc.close()

    # Part B: VELOCITY mode (distance / belt speed - inference_ms) + reject verify fault
    cfg_vel = Settings(
        PLC_MODE="SIMULATED",
        PLC_PULSE_MS=10,
        TRACKING_MODE="VELOCITY",
        CAMERA_TO_EJECTOR_MM=100.0,
        BELT_SPEED_MM_S=1000.0,  # 100ms travel time
        REJECT_VERIFY_TIMEOUT_MS=40,
    )
    plc_vel = PLCController(cfg_vel)
    sched_vel = RejectScheduler(plc=plc_vel, settings=cfg_vel)
    try:
        res = sched_vel.schedule_reject(score=0.91, severity="CRITICAL", inference_ms=20.0)
        assert res["scheduled"] is True
        assert 75.0 <= res["delay_ms"] <= 85.0  # 100ms - 20ms = 80ms
        assert plc_vel.status()["trigger_count"] == 0  # Not fired immediately
        time.sleep(0.11)
        assert plc_vel.status()["trigger_count"] == 1  # Fired after velocity-compensated delay
        time.sleep(0.06)
        assert sched_vel.status()["last_fault"] == "REJECT_VERIFY_FAULT"
    finally:
        sched_vel.close()
        plc_vel.close()


def test_shared_memory_worker_isolation() -> None:
    worker = InferenceWorker(
        source="synthetic",
        width=320,
        height=240,
        target_fps=20,
        lazy_backbone=True,
    )
    shm_name = worker.shm_name
    worker.start()
    try:
        deadline = time.perf_counter() + 10.0
        frame = None
        seq = 0
        while time.perf_counter() < deadline:
            frame, seq = worker.read_latest_frame()
            if frame is not None and seq >= 2:
                break
            time.sleep(0.05)

        assert frame is not None
        assert frame.shape == (240, 320, 3)
        assert seq >= 2
        telemetry = worker.read_latest_telemetry()
        assert telemetry is not None and telemetry["seq"] >= 1
    finally:
        worker.stop()

    assert worker.is_alive() is False
    # Verify zero leaked SharedMemory segment after shutdown
    leaked = False
    try:
        probe = shared_memory.SharedMemory(name=shm_name)
        probe.close()
        leaked = True
    except FileNotFoundError:
        leaked = False
    assert leaked is False
