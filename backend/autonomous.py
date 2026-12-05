"""Autonomous Closed-Loop Supervisor for VisionGuard Edge.

Runs 24/7 headless inspection, zero-touch boot auto-calibration, drift detection,
closed-loop threshold self-healing, PLC actuation, alert dispatch, and VLM escalation
independently of whether any HMI browser client is connected.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from backend.alerts import AlertDispatcher
from backend.audio_fusion import AudioGrabber, AudioMetrics, MultimodalKalmanFusion
from backend.causal_conformal import (
    AdaptiveConformalCalibrator,
    CostOptimalController,
    TransportLagCausalEngine,
)
from backend.config import Settings
from backend.database import InspectionDatabase
from backend.engine import PatchCoreEngine, SecondaryInspector, escalate_to_vlm
from backend.plc_trigger import PLCController, RejectScheduler
from backend.rsi_engine import RSIEvolutionManager

logger = logging.getLogger("visionguard.autonomous")


def _safe_sku(sku: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", sku).strip("_") or "default_sku"


class PartPresenceGate:
    """Sub-millisecond motion/presence gate that skips redundant inference on empty/static belts."""

    def __init__(self, motion_threshold: float = 2.5, heartbeat_s: float = 2.0) -> None:
        self.motion_threshold = float(motion_threshold)
        self.heartbeat_s = float(heartbeat_s)
        self._prev_small: Optional[np.ndarray] = None
        self._last_trigger_t: float = 0.0
        self.frames_seen: int = 0
        self.frames_skipped: int = 0

    def should_inspect(self, frame_bgr: np.ndarray, enabled: bool) -> bool:
        self.frames_seen += 1
        if not enabled:
            return True

        small = cv2.resize(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY),
            (160, 120),
            interpolation=cv2.INTER_AREA,
        )
        now = time.perf_counter()
        if self._prev_small is None:
            self._prev_small = small
            self._last_trigger_t = now
            return True

        diff = float(np.mean(cv2.absdiff(small, self._prev_small)))
        self._prev_small = small
        if diff >= self.motion_threshold or (now - self._last_trigger_t) >= self.heartbeat_s:
            self._last_trigger_t = now
            return True

        self.frames_skipped += 1
        return False

    def compute_saved_pct(self) -> float:
        if self.frames_seen == 0:
            return 0.0
        return round((self.frames_skipped / self.frames_seen) * 100.0, 1)


class ActiveLearningGovernanceGate:
    """Governance gate for `data/active_learning/`: blocks unverified, low-conf, or duplicate crops."""

    def __init__(self, min_confidence: float = 0.60, max_hamming_dup: int = 4) -> None:
        self.min_confidence = float(min_confidence)
        self.max_hamming_dup = int(max_hamming_dup)
        self._seen_hashes: list[int] = []

    @staticmethod
    def compute_dhash(image_bgr: np.ndarray) -> int:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        diff = small[:, 1:] > small[:, :-1]
        bits = 0
        for b in diff.flatten():
            bits = (bits << 1) | int(bool(b))
        return bits

    @staticmethod
    def _hamming(a: int, b: int) -> int:
        return int((a ^ b).bit_count())

    def validate_crop(
        self,
        crop_bgr: np.ndarray,
        metadata: dict[str, Any],
    ) -> tuple[bool, str, str]:
        """Return (allowed, reason, phash_hex). Strictly requires verified_by_human == True."""
        if metadata.get("verified_by_human") is not True:
            return False, "REJECTED_UNVERIFIED: explicit verified_by_human=true required", ""

        conf = float(metadata.get("confidence", 0.0))
        if conf < self.min_confidence:
            return False, f"REJECTED_LOW_CONFIDENCE: {conf:.2f} < {self.min_confidence:.2f}", ""

        phash = self.compute_dhash(crop_bgr)
        for existing in self._seen_hashes:
            if self._hamming(phash, existing) <= self.max_hamming_dup:
                return False, "REJECTED_DUPLICATE: perceptual hash collision", f"{phash:016x}"

        self._seen_hashes.append(phash)
        return True, "APPROVED_FOR_CORESET", f"{phash:016x}"

    def filter_directory(self, active_learning_dir: Path) -> list[tuple[np.ndarray, dict[str, Any]]]:
        """Scan an active_learning directory and return ONLY human-verified, unique, high-conf crops."""
        approved: list[tuple[np.ndarray, dict[str, Any]]] = []
        for label_file in sorted(Path(active_learning_dir).rglob("*.json")):
            try:
                meta = json.loads(label_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            crop_name = meta.get("crop_file")
            crop_path = label_file.parent / crop_name if crop_name else label_file.with_suffix(".jpg")
            if not crop_path.exists():
                continue
            img = cv2.imread(str(crop_path))
            if img is None:
                continue
            ok, _reason, _phash = self.validate_crop(img, meta)
            if ok:
                approved.append((img, meta))
        return approved


def _draw_hud(
    frame_bgr: np.ndarray,
    *,
    is_defect: bool,
    severity: str,
    score: float,
    fps: float,
    inference_ms: float,
    plc_ms: float,
    sku: str,
    autonomous_mode: str,
) -> np.ndarray:
    """Render high-contrast industrial HUD banner directly onto the frame."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]

    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, 38), (12, 16, 22), -1)
    cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)

    status_color = (
        (40, 220, 95)
        if not is_defect
        else ((0, 0, 255) if severity == "CRITICAL" else (0, 165, 255))
    )
    status_label = "PASS" if not is_defect else f"FAIL [{severity}]"

    cv2.rectangle(annotated, (8, 6), (162, 32), status_color, -1)
    cv2.putText(
        annotated,
        status_label,
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (10, 14, 18),
        2,
        cv2.LINE_AA,
    )

    hud_text = (
        f"AUTO:{autonomous_mode} | {sku} | S:{score:.2f} | "
        f"{fps:.1f}FPS | {inference_ms:.1f}ms"
    )
    cv2.putText(
        annotated,
        hud_text,
        (170, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (230, 238, 248),
        1,
        cv2.LINE_AA,
    )
    return annotated


class AutonomousSupervisor:
    """Closed-loop autonomous edge controller for VisionGuard Edge."""

    def __init__(
        self,
        *,
        settings: Settings,
        grabber: Any,
        engine: PatchCoreEngine,
        secondary: SecondaryInspector,
        plc: PLCController,
        alerts: AlertDispatcher,
        db: InspectionDatabase,
        get_thresholds: Callable[[], tuple[float, float]],
        set_threshold: Callable[[float], None],
        audio_grabber: Optional[AudioGrabber] = None,
        kalman_fusion: Optional[MultimodalKalmanFusion] = None,
        causal_engine: Optional[TransportLagCausalEngine] = None,
        conformal: Optional[AdaptiveConformalCalibrator] = None,
        cost_controller: Optional[CostOptimalController] = None,
        rsi_manager: Optional[RSIEvolutionManager] = None,
        reject_scheduler: Optional[RejectScheduler] = None,
    ) -> None:
        self.settings = settings
        self.grabber = grabber
        self.engine = engine
        self.secondary = secondary
        self.plc = plc
        self.reject_scheduler = reject_scheduler
        self.alerts = alerts
        self.db = db
        self._get_thresholds = get_thresholds
        self._set_threshold = set_threshold
        self.audio_grabber = audio_grabber
        self.kalman_fusion = kalman_fusion or MultimodalKalmanFusion(
            process_noise_q=settings.KALMAN_Q,
            r_vision=settings.KALMAN_R_VISION,
            r_audio=settings.KALMAN_R_AUDIO,
        )
        self.causal_engine = causal_engine or TransportLagCausalEngine()
        self.conformal = conformal or AdaptiveConformalCalibrator()
        self.cost_controller = cost_controller or CostOptimalController()
        self.rsi_manager = rsi_manager or RSIEvolutionManager(db_log_cb=db.log_rsi_generation)
        self.al_gate = ActiveLearningGovernanceGate(min_confidence=0.60)
        self.part_gating_enabled: bool = settings.PART_GATING_ENABLED
        self.presence_gate = PartPresenceGate(
            motion_threshold=settings.PART_MOTION_THRESHOLD,
            heartbeat_s=settings.PART_HEARTBEAT_SECONDS,
        )
        self.baseline_threshold: float = self._load_baseline_threshold()
        self.max_delta: float = min(0.05, float(settings.AUTONOMOUS_MAX_DELTA))
        self.pending_diagnostic_proposals: list[dict[str, Any]] = []

        self.enabled: bool = settings.AUTONOMOUS_ENABLED
        self.phase: str = "INITIALIZING"
        self.cycles_completed: int = 0
        self.auto_calibrations: int = 0
        self.drift_recoveries: int = 0
        self.drift_index: float = 0.0
        self.sla_breaches: int = 0
        self.live_fps: float = 0.0

        self._scores_win: deque[float] = deque(maxlen=settings.DRIFT_WINDOW_SIZE)
        self._defects_win: deque[int] = deque(maxlen=settings.DRIFT_WINDOW_SIZE)
        self._latency_win: deque[float] = deque(maxlen=settings.DRIFT_WINDOW_SIZE)

        self._last_defect_saved_at: float = 0.0
        self._last_drift_action_at: float = 0.0
        self._last_sla_warn_at: float = 0.0
        self._boot_cal_attempted: bool = False

        self._latest_packet: Optional[dict[str, Any]] = None
        self._latest_seq: int = 0
        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._resilient_runner(), name="autonomous-supervisor")
            logger.info("AutonomousSupervisor started (enabled=%s)", self.enabled)

    async def _resilient_runner(self) -> None:
        """Auto-restarting watchdog wrapper so no transient exception can ever stall inspection."""
        while not self._stop_event.is_set():
            try:
                await self._loop()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("AutonomousSupervisor loop crashed (%s); auto-restarting in 0.5s", exc)
                await asyncio.sleep(0.5)

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.phase = "MONITORING" if self.enabled else "PAUSED"
        self.db.log_autonomous_event(
            event_type="MODE_CHANGE",
            severity="INFO",
            message=f"Autonomous mode {'ENABLED' if self.enabled else 'PAUSED'} by operator.",
            metrics={"enabled": self.enabled},
        )

    def get_latest_packet(self) -> tuple[Optional[dict[str, Any]], int]:
        return self._latest_packet, self._latest_seq

    async def _run_auto_calibration(self, reason: str) -> None:
        """Harvest clean golden frames from the live line and calibrate PatchCore automatically."""
        sku = self.engine.active_sku
        self.phase = "AUTO_CALIBRATING"
        self.db.log_autonomous_event(
            event_type="AUTO_CALIBRATION_START",
            severity="INFO",
            message=f"Autonomous calibration started for SKU '{sku}' ({reason}).",
            metrics={"sku": sku, "target_frames": self.settings.AUTO_CALIBRATE_FRAMES},
        )

        # Wait up to 90s for WideResNet50-2 ONNX/OpenVINO backbone to finish initializing
        await asyncio.to_thread(self.engine.ensure_backbone_ready, 90.0)

        # Harvest candidate frames and reject outlier frames (e.g., transient defects during capture)
        sample_target = self.settings.AUTO_CALIBRATE_FRAMES
        candidate_count = int(sample_target * 1.4)
        candidates: list[np.ndarray] = []
        last_fid = -1
        deadline = time.perf_counter() + 15.0

        while len(candidates) < candidate_count and time.perf_counter() < deadline:
            if self._stop_event.is_set():
                return
            frame, fid = self.grabber.get_latest_frame()
            if frame is not None and fid != last_fid:
                last_fid = fid
                candidates.append(frame)
            await asyncio.sleep(0.05)

        if len(candidates) < 6:
            self.phase = "MONITORING"
            self.db.log_autonomous_event(
                event_type="AUTO_CALIBRATION_SKIPPED",
                severity="WARNING",
                message="Insufficient live frames for autonomous calibration.",
                metrics={"captured": len(candidates)},
            )
            return

        # Select the cleanest `sample_target` frames closest to the median image (filters out periodic defects)
        small = np.stack([cv2.resize(f, (64, 48)) for f in candidates], axis=0).astype(np.float32)
        median_img = np.median(small, axis=0)
        diffs = np.mean(np.abs(small - median_img), axis=(1, 2, 3))
        keep_idx = np.argsort(diffs)[:sample_target]

        auto_dir = self.settings.CALIBRATION_DIR / f"{_safe_sku(sku)}_auto"
        auto_dir.mkdir(parents=True, exist_ok=True)
        for old in auto_dir.glob("*.jpg"):
            old.unlink(missing_ok=True)
        for i, idx in enumerate(keep_idx):
            cv2.imwrite(
                str(auto_dir / f"auto_golden_{i + 1:03d}.jpg"),
                candidates[int(idx)],
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )

        try:
            meta = await asyncio.to_thread(self.engine.calibrate_line, sku, auto_dir)
            self.auto_calibrations += 1
            self._scores_win.clear()
            self._defects_win.clear()
            self.db.log_autonomous_event(
                event_type="AUTO_CALIBRATION_COMPLETE",
                severity="INFO",
                message=(
                    f"Auto-calibrated SKU '{sku}' on {meta['num_images']} clean frames "
                    f"in {meta['elapsed_seconds']}s ({meta['runtime_backend']})."
                ),
                metrics=meta,
            )
        except Exception as exc:
            logger.warning("Autonomous calibration failed: %s", exc)
            self.db.log_autonomous_event(
                event_type="AUTO_CALIBRATION_ERROR",
                severity="WARNING",
                message=f"Auto-calibration error: {exc}",
            )
        finally:
            self.phase = "MONITORING"

    def _load_baseline_threshold(self) -> float:
        """Load calibrated baseline_threshold from model_meta.json (fallback to current threshold)."""
        sku = _safe_sku(getattr(self.engine, "active_sku", self.settings.ACTIVE_SKU))
        meta_path = self.settings.MODELS_DIR / sku / "model_meta.json"
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                if "baseline_threshold" in data:
                    return float(data["baseline_threshold"])
            except Exception:
                pass
        cur, _ = self._get_thresholds()
        return float(cur)

    def apply_clamped_threshold(self, proposed_threshold: float) -> float:
        """Hard-clamp any automated threshold adjustment to ±0.05 around baseline_threshold."""
        lo = max(0.15, self.baseline_threshold - self.max_delta)
        hi = min(0.90, self.baseline_threshold + self.max_delta)
        clamped = round(float(np.clip(proposed_threshold, lo, hi)), 4)
        self._set_threshold(clamped)
        return clamped

    def _evaluate_drift_and_heal(self) -> None:
        """Audit-hardened drift monitor: NEVER relaxes threshold on spike; raises LINE_ALARM + Coil 0x02."""
        if len(self._scores_win) < max(20, self.settings.DRIFT_WINDOW_SIZE // 2):
            self.drift_index = 0.0
            return

        scores = np.array(self._scores_win, dtype=np.float32)
        defects = np.array(self._defects_win, dtype=np.float32)
        reject_rate = float(np.mean(defects))
        p50_score = float(np.median(scores))
        p95_lat = float(np.percentile(self._latency_win, 95)) if self._latency_win else 0.0

        self.drift_index = round(
            float(np.clip(0.6 * reject_rate + 0.4 * max(0.0, p50_score - 0.20) * 2.0, 0.0, 1.0)),
            3,
        )

        now = time.perf_counter()
        if p95_lat > self.settings.LATENCY_SLA_MS and (now - self._last_sla_warn_at) > 60.0:
            self._last_sla_warn_at = now
            self.sla_breaches += 1
            self.db.log_autonomous_event(
                event_type="SLA_WARNING",
                severity="WARNING",
                message=f"P95 inference latency {p95_lat:.1f}ms exceeded SLA {self.settings.LATENCY_SLA_MS:.1f}ms.",
                metrics={"p95_latency_ms": round(p95_lat, 2), "sla_ms": self.settings.LATENCY_SLA_MS},
            )

        if (
            reject_rate > self.settings.DRIFT_REJECT_CEILING
            and (now - self._last_drift_action_at) >= self.settings.DRIFT_COOLDOWN_SECONDS
        ):
            self._last_drift_action_at = now
            cur_thresh, _ = self._get_thresholds()
            # Audit Remediation: DO NOT relax threshold or auto-recalibrate on reject spike!
            # Transition to LINE_ALARM, energize Coil 0x02 (Alarm Tower), and queue human diagnostic proposal.
            self.phase = "LINE_ALARM"
            self.drift_recoveries += 1
            alarm_evt = self.plc.trigger_alarm_tower(True)
            proposal = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "type": "DIAGNOSTIC_PROPOSAL_READ_ONLY",
                "requires_human_approval": True,
                "current_threshold": cur_thresh,
                "baseline_threshold": self.baseline_threshold,
                "clamped_bounds": [
                    round(self.baseline_threshold - self.max_delta, 4),
                    round(self.baseline_threshold + self.max_delta, 4),
                ],
                "reject_rate": round(reject_rate, 3),
                "p50_score": round(p50_score, 3),
                "alarm_tower": alarm_evt,
                "recommended_action": "Inspect conveyor lighting/optics and approve recalibration via HMI.",
            }
            self.pending_diagnostic_proposals.append(proposal)
            self.db.log_autonomous_event(
                event_type="LINE_ALARM",
                severity="CRITICAL",
                message=(
                    f"LINE_ALARM: Reject spike ({reject_rate*100:.1f}%) detected; Coil 0x02 energized. "
                    f"Threshold held at {cur_thresh:.2f} (human diagnostic approval required)."
                ),
                metrics=proposal,
            )
            self._defects_win.clear()

    async def _loop(self) -> None:
        last_fid = -1
        fps_t0 = time.perf_counter()
        fps_frames = 0
        self.phase = "MONITORING"

        while not self._stop_event.is_set():
            try:
                if not self.enabled:
                    self.phase = "PAUSED"
                    await asyncio.sleep(0.15)
                    continue

                # Automatic zero-touch recalibration from unverified live frames is disabled by default
                if (
                    self.settings.AUTO_CALIBRATE_ON_BOOT
                    and not self.settings.ADVISORY_ONLY
                    and not self._boot_cal_attempted
                    and not self.engine.status()["calibrated"]
                    and self.engine.status()["backbone_ready"]
                ):
                    self._boot_cal_attempted = True
                    await self._run_auto_calibration(reason="explicit opt-in boot calibration")
                    continue

                frame, fid = self.grabber.get_latest_frame()
                if frame is None or fid == last_fid:
                    await asyncio.sleep(0.01)
                    continue
                last_fid = fid

                if not self.presence_gate.should_inspect(frame, self.part_gating_enabled):
                    await asyncio.sleep(0.01)
                    continue

                thresh, crit = self._get_thresholds()
                result = await asyncio.to_thread(
                    self.engine.inspect_frame,
                    frame,
                    thresh,
                    crit,
                    True,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Autonomous loop recovered from transient error: %s", exc)
                await asyncio.sleep(0.2)
                continue
            sec = await asyncio.to_thread(self.secondary.inspect, frame)

            # Multimodal Audio + Linear Kalman Sensor Fusion
            audio_m = (
                self.audio_grabber.get_latest_metrics()
                if self.audio_grabber is not None
                else AudioMetrics()
            )
            kf = self.kalman_fusion.update(
                result.anomaly_score,
                audio_m.audio_score,
                threshold=thresh,
            )
            fused_score = float(kf["kalman_score"])

            # Self-Discovering Causal Lag + Adaptive Conformal + Neural RSI + Cost/RUL
            causal_out = self.causal_engine.update(
                result.anomaly_score,
                {"low": audio_m.band_low, "mid": audio_m.band_mid, "high": audio_m.band_high},
            )
            conf_out = self.conformal.update(fused_score)
            lag_b = causal_out["lagged_audio_bands"]
            rsi_features = [
                result.anomaly_score,
                float(lag_b["low"]),
                float(lag_b["mid"]),
                float(lag_b["high"]),
                fused_score,
                float(kf["kalman_velocity"]),
                float(conf_out["conformal_p_value"]),
            ]
            rsi_prob = self.rsi_manager.predict_proba(rsi_features)
            econ_out = self.cost_controller.evaluate(
                rsi_prob,
                float(kf["kalman_velocity"]),
                float(audio_m.hf_energy_ratio),
            )

            # Advisory-only mode: advanced telemetry loops remain strictly read-only/advisory
            if self.settings.ADVISORY_ONLY:
                decision_score = float(result.anomaly_score)
                fused_defect = decision_score >= thresh
                fused_severity = (
                    "CRITICAL"
                    if decision_score >= crit
                    else ("WARNING" if fused_defect else "OK")
                )
            else:
                decision_score = fused_score
                fused_defect = fused_score >= thresh or kf["fusion_state"] == "CORRELATED_FAULT"
                fused_severity = (
                    "CRITICAL"
                    if (fused_score >= crit or kf["fusion_state"] == "CORRELATED_FAULT")
                    else ("WARNING" if fused_defect else "OK")
                )

            # Feed clear normal / defect observations into advisory RSI experience buffer
            if decision_score <= 0.25:
                self.rsi_manager.add_experience(rsi_features, 0)
            elif decision_score >= max(thresh + 0.12, 0.72):
                self.rsi_manager.add_experience(rsi_features, 1)

            plc_ms = 0.0
            plc_triggered = False
            if fused_defect:
                if self.reject_scheduler is not None:
                    sched_evt = self.reject_scheduler.schedule_reject(
                        score=decision_score,
                        severity=fused_severity,
                        inference_ms=result.inference_ms,
                    )
                    if sched_evt.get("fired_immediately") and "plc_event" in sched_evt:
                        plc_ms = float(sched_evt["plc_event"]["latency_ms"])
                    plc_triggered = True
                else:
                    plc_evt = self.plc.trigger_reject()
                    plc_ms = float(plc_evt["latency_ms"])
                    plc_triggered = True

            self.cycles_completed += 1
            self._scores_win.append(decision_score)
            self._defects_win.append(1 if fused_defect else 0)
            self._latency_win.append(result.inference_ms)
            self._evaluate_drift_and_heal()

            fps_frames += 1
            now = time.perf_counter()
            if now - fps_t0 >= 0.5:
                self.live_fps = fps_frames / (now - fps_t0)
                fps_frames = 0
                fps_t0 = now

            display_img = result.overlay_bgr if result.overlay_bgr is not None else frame
            annotated = _draw_hud(
                display_img,
                is_defect=fused_defect,
                severity=fused_severity,
                score=fused_score,
                fps=self.live_fps,
                inference_ms=result.inference_ms,
                plc_ms=plc_ms,
                sku=self.engine.active_sku,
                autonomous_mode=self.phase,
            )

            ok, jpg_buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue
            jpg_bytes = jpg_buf.tobytes()

            inspection_id = self.db.log_inspection(
                sku=self.engine.active_sku,
                anomaly_score=fused_score,
                is_defect=fused_defect,
                inference_ms=result.inference_ms,
                plc_ms=plc_ms,
                ocr_text=sec.ocr_text,
                item_count=sec.item_count,
                width_mm=sec.width_mm,
                height_mm=sec.height_mm,
                secondary_pass=sec.secondary_pass,
            )

            if fused_defect and (now - self._last_defect_saved_at) >= 1.5:
                self._last_defect_saved_at = now
                ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                fname = f"defect_{_safe_sku(self.engine.active_sku)}_{ts_tag}.jpg"
                (self.settings.DEFECTS_DIR / fname).write_bytes(jpg_bytes)

                uncertain = (
                    self.settings.VLM_UNCERTAIN_LOW
                    <= fused_score
                    <= self.settings.VLM_UNCERTAIN_HIGH
                )
                defect_id = self.db.log_defect(
                    inspection_id=inspection_id,
                    sku=self.engine.active_sku,
                    anomaly_score=fused_score,
                    severity=fused_severity,
                    image_filename=fname,
                    bbox=result.bbox,
                    vlm_status="QUEUED" if uncertain else "NOT_REQUIRED",
                )

                asyncio.create_task(
                    self.alerts.dispatch_defect_alert(
                        sku=self.engine.active_sku,
                        anomaly_score=fused_score,
                        severity=fused_severity,
                        jpeg_bytes=jpg_bytes,
                        caption_extra=f"Kalman:{fused_score:.2f} | Corr:{kf['vision_audio_corr']:.2f} | PLC:{plc_ms:.2f}ms",
                    )
                )

                if uncertain:
                    asyncio.create_task(
                        escalate_to_vlm(
                            settings=self.settings,
                            frame_bgr=frame.copy(),
                            bbox=result.bbox,
                            sku=self.engine.active_sku,
                            anomaly_score=fused_score,
                            defect_id=defect_id,
                            db_update_cb=self.db.update_vlm_result,
                        )
                    )

            self._latest_packet = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "frame_b64": base64.b64encode(jpg_bytes).decode("ascii"),
                "sku": self.engine.active_sku,
                "anomaly_score": fused_score,
                "vision_score": result.anomaly_score,
                "threshold": thresh,
                "critical_threshold": crit,
                "is_defect": fused_defect,
                "severity": fused_severity,
                "bbox": result.bbox,
                "fps": round(self.live_fps, 1),
                "inference_ms": result.inference_ms,
                "plc_ms": plc_ms,
                "plc_triggered": plc_triggered,
                "runtime_backend": result.runtime_backend,
                "calibrated": result.calibrated,
                "audio": {
                    "audio_score": audio_m.audio_score,
                    "rms_db": audio_m.rms_db,
                    "spectral_centroid_hz": audio_m.spectral_centroid_hz,
                    "hf_energy_ratio": audio_m.hf_energy_ratio,
                    "active_mode": audio_m.active_mode,
                },
                "kalman": kf,
                "causal": {
                    "best_lag_seconds": causal_out["best_lag_seconds"],
                    "causal_band": causal_out["causal_band"],
                    "peak_corr": causal_out["peak_corr"],
                    "granger_f_stat": causal_out["granger_f_stat"],
                    "causal_confidence": causal_out["causal_confidence"],
                },
                "conformal": conf_out,
                "economics": econ_out,
                "rsi": {
                    "active_version": self.rsi_manager.champion_version,
                    "generation": self.rsi_manager.generation,
                    "p_defect": round(rsi_prob, 4),
                    "experience_samples": self.rsi_manager.status()["experience_samples"],
                },
                "autonomous": {
                    "enabled": self.enabled,
                    "phase": self.phase,
                    "drift_index": self.drift_index,
                    "cycles_completed": self.cycles_completed,
                },
                "secondary": {
                    "ocr_text": sec.ocr_text,
                    "batch_code": sec.batch_code,
                    "expiry_date": sec.expiry_date,
                    "ocr_pass": sec.ocr_pass,
                    "item_count": sec.item_count,
                    "count_pass": sec.count_pass,
                    "width_mm": sec.width_mm,
                    "height_mm": sec.height_mm,
                    "dim_pass": sec.dim_pass,
                    "secondary_pass": sec.secondary_pass,
                },
            }
            self._latest_seq += 1
            await asyncio.sleep(0.005)

    def status(self) -> dict[str, Any]:
        p50_lat = round(float(np.percentile(self._latency_win, 50)), 2) if self._latency_win else 0.0
        p95_lat = round(float(np.percentile(self._latency_win, 95)), 2) if self._latency_win else 0.0
        reject_rate = round(float(np.mean(self._defects_win)) * 100.0, 2) if self._defects_win else 0.0
        return {
            "enabled": self.enabled,
            "phase": self.phase,
            "cycles_completed": self.cycles_completed,
            "live_fps": round(self.live_fps, 1),
            "drift_index": self.drift_index,
            "rolling_reject_pct": reject_rate,
            "p50_latency_ms": p50_lat,
            "p95_latency_ms": p95_lat,
            "latency_sla_ms": self.settings.LATENCY_SLA_MS,
            "sla_breaches": self.sla_breaches,
            "auto_calibrations": self.auto_calibrations,
            "drift_recoveries": self.drift_recoveries,
            "part_gating_enabled": self.part_gating_enabled,
            "compute_saved_pct": self.presence_gate.compute_saved_pct(),
            "recent_events": self.db.get_autonomous_events(limit=8),
        }
