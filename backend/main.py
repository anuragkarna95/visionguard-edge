"""VisionGuard Edge — FastAPI Backend, Zero-Backlog FrameGrabber, and WebSocket HMI Stream."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.alerts import AlertDispatcher
from backend.audio_fusion import AudioGrabber, MultimodalKalmanFusion
from backend.autonomous import AutonomousSupervisor
from backend.causal_conformal import (
    AdaptiveConformalCalibrator,
    CostOptimalController,
    TransportLagCausalEngine,
)
from backend.config import settings
from backend.copilot import GroundedPlantCopilot, format_prometheus_metrics
from backend.database import InspectionDatabase
from backend.engine import PatchCoreEngine, SecondaryInspector
from backend.plc_trigger import PLCController
from backend.rsi_engine import RSIEvolutionManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("visionguard.main")


class FrameGrabber:
    """Zero-backlog frame capture thread supporting webcam, RTSP, video, folder, and synthetic conveyor."""

    def __init__(self, source: str, width: int = 640, height: int = 480, target_fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.target_fps = max(1, target_fps)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._source_str = str(source)
        self._active_mode = "INITIALIZING"
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._capture_fps = 0.0
        self._last_error: Optional[str] = None
        self._reload_requested = threading.Event()
        self._synth_tick = 0

        self._thread = threading.Thread(target=self._run, name="frame-grabber", daemon=True)
        self._thread.start()

    def set_source(self, new_source: str) -> None:
        with self._lock:
            self._source_str = str(new_source)
            self._last_error = None
            self._reload_requested.set()

    def get_latest_frame(self) -> tuple[Optional[np.ndarray], int]:
        with self._lock:
            if self._latest_frame is None:
                return None, self._frame_id
            return self._latest_frame.copy(), self._frame_id

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "configured_source": self._source_str,
                "active_mode": self._active_mode,
                "frame_id": self._frame_id,
                "capture_fps": round(self._capture_fps, 1),
                "resolution": f"{self.width}x{self.height}",
                "last_error": self._last_error,
            }

    def _generate_synthetic_conveyor_frame(self) -> np.ndarray:
        """Render a realistic dark industrial conveyor belt with moving metal part & periodic defects."""
        self._synth_tick += 1
        w, h = self.width, self.height
        frame = np.full((h, w, 3), (24, 27, 32), dtype=np.uint8)

        # Conveyor belt slats moving left-to-right
        offset = (self._synth_tick * 6) % 48
        for x in range(-48, w + 48, 48):
            cv2.line(frame, (x + offset, 40), (x + offset, h - 40), (36, 40, 48), 2)
        cv2.line(frame, (0, 40), (w, 40), (70, 78, 90), 3)
        cv2.line(frame, (0, h - 40), (w, h - 40), (70, 78, 90), 3)

        # Brushed aluminum housing centered with subtle jitter
        jx = int(math.sin(self._synth_tick * 0.15) * 4)
        jy = int(math.cos(self._synth_tick * 0.12) * 3)
        pw, ph = 240, 170
        x1 = (w - pw) // 2 + jx
        y1 = (h - ph) // 2 + jy
        x2, y2 = x1 + pw, y1 + ph

        cv2.rectangle(frame, (x1, y1), (x2, y2), (168, 176, 184), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (215, 222, 230), 2)
        # Mounting bore holes
        for cx, cy in ((x1 + 26, y1 + 26), (x2 - 26, y1 + 26), (x1 + 26, y2 - 26), (x2 - 26, y2 - 26)):
            cv2.circle(frame, (cx, cy), 10, (32, 36, 42), -1)
            cv2.circle(frame, (cx, cy), 10, (110, 118, 128), 2)

        # Center precision bearing ring
        cv2.circle(frame, (x1 + pw // 2, y1 + ph // 2), 34, (130, 138, 148), 6)
        cv2.circle(frame, (x1 + pw // 2, y1 + ph // 2), 20, (42, 46, 52), -1)

        # Laser-etched batch/expiry marking
        cv2.putText(
            frame,
            "LOT-VG2026A",
            (x1 + 48, y1 + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (40, 45, 52),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "EXP:2027-12",
            (x1 + 52, y2 - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (40, 45, 52),
            1,
            cv2.LINE_AA,
        )

        # Inject a periodic simulated surface defect (scratch / burn / dent) every ~120 frames
        cycle = self._synth_tick % 120
        if 95 <= cycle <= 112:
            # High-contrast surface gouge / burn mark
            cv2.line(frame, (x1 + 65, y1 + 55), (x1 + 175, y1 + 125), (20, 20, 180), 6)
            cv2.circle(frame, (x1 + 145, y1 + 98), 18, (25, 35, 165), -1)
            cv2.circle(frame, (x1 + 145, y1 + 98), 10, (15, 15, 30), -1)

        # Subtle sensor noise
        noise = np.random.normal(0, 2.0, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return frame

    def _open_source(self, source_str: str) -> tuple[str, Any]:
        """Attempt to open webcam, RTSP stream, video file, or image folder."""
        cleaned = source_str.strip()
        if cleaned.lower() == "synthetic":
            return "SYNTHETIC_CONVEYOR", None

        path = Path(cleaned)
        if path.is_dir():
            imgs = sorted(
                p
                for p in path.glob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            if imgs:
                return "FOLDER_REPLAY", imgs
            self._last_error = f"Folder {cleaned} has no readable images; using synthetic conveyor."
            return "SYNTHETIC_CONVEYOR", None

        cap_arg: Any = int(cleaned) if cleaned.isdigit() else cleaned
        cap = cv2.VideoCapture(cap_arg)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, test_frame = cap.read()
            if ok and test_frame is not None:
                mode = (
                    "WEBCAM"
                    if cleaned.isdigit()
                    else ("RTSP_STREAM" if cleaned.lower().startswith("rtsp://") else "VIDEO_FILE")
                )
                return mode, cap
            cap.release()

        self._last_error = f"Source '{cleaned}' unavailable; running synthetic conveyor fallback."
        logger.warning(self._last_error)
        return "SYNTHETIC_CONVEYOR", None

    def _run(self) -> None:
        mode, handle = self._open_source(self._source_str)
        with self._lock:
            self._active_mode = mode
        folder_idx = 0
        frame_interval = 1.0 / self.target_fps
        fps_t0 = time.perf_counter()
        fps_frames = 0

        while not self._stop_event.is_set():
            if self._reload_requested.is_set():
                self._reload_requested.clear()
                if isinstance(handle, cv2.VideoCapture):
                    handle.release()
                mode, handle = self._open_source(self._source_str)
                folder_idx = 0
                with self._lock:
                    self._active_mode = mode

            loop_start = time.perf_counter()
            frame: Optional[np.ndarray] = None

            if mode == "FOLDER_REPLAY" and isinstance(handle, list) and handle:
                img = cv2.imread(str(handle[folder_idx % len(handle)]))
                folder_idx += 1
                if img is not None:
                    frame = cv2.resize(img, (self.width, self.height))
                time.sleep(frame_interval)
            elif mode in {"WEBCAM", "RTSP_STREAM", "VIDEO_FILE"} and isinstance(
                handle, cv2.VideoCapture
            ):
                ok, raw = handle.read()
                if not ok or raw is None:
                    if mode == "VIDEO_FILE":
                        handle.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    # Re-open or fallback
                    handle.release()
                    mode, handle = "SYNTHETIC_CONVEYOR", None
                    with self._lock:
                        self._active_mode = mode
                        self._last_error = "Camera stream lost; switched to synthetic conveyor."
                    continue
                if raw.shape[1] != self.width or raw.shape[0] != self.height:
                    frame = cv2.resize(raw, (self.width, self.height))
                else:
                    frame = raw
            else:
                frame = self._generate_synthetic_conveyor_frame()
                elapsed = time.perf_counter() - loop_start
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)

            if frame is not None:
                with self._lock:
                    self._latest_frame = frame
                    self._frame_id += 1
                fps_frames += 1
                now = time.perf_counter()
                if now - fps_t0 >= 1.0:
                    with self._lock:
                        self._capture_fps = fps_frames / (now - fps_t0)
                    fps_frames = 0
                    fps_t0 = now

        if isinstance(handle, cv2.VideoCapture):
            handle.release()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=2.0)


# --- Pydantic Request Schemas ---
class ThresholdUpdate(BaseModel):
    anomaly_threshold: float = Field(..., ge=0.05, le=0.99)
    critical_threshold: Optional[float] = Field(default=None, ge=0.10, le=0.99)


class SourceUpdate(BaseModel):
    source: str = Field(..., min_length=1)


class PLCTestRequest(BaseModel):
    pulse_ms: Optional[int] = Field(default=None, ge=5, le=2000)


class CalibrateCaptureRequest(BaseModel):
    sku: str = Field(default="default_sku", min_length=1, max_length=64)
    count: int = Field(default=30, ge=3, le=100)
    interval_ms: int = Field(default=80, ge=20, le=1000)


class CalibrateTrainRequest(BaseModel):
    sku: str = Field(default="default_sku", min_length=1, max_length=64)


class AutonomousToggleRequest(BaseModel):
    enabled: bool


class CopilotQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


# --- Runtime App State ---
class AppState:
    db: InspectionDatabase
    plc: PLCController
    alerts: AlertDispatcher
    engine: PatchCoreEngine
    secondary: SecondaryInspector
    grabber: FrameGrabber
    audio_grabber: AudioGrabber
    kalman_fusion: MultimodalKalmanFusion
    causal_engine: TransportLagCausalEngine
    conformal: AdaptiveConformalCalibrator
    cost_controller: CostOptimalController
    rsi_manager: RSIEvolutionManager
    copilot: GroundedPlantCopilot
    supervisor: AutonomousSupervisor
    anomaly_threshold: float
    critical_threshold: float
    eval_running: bool = False
    calibration_capture_progress: dict[str, Any] = {
        "capturing": False,
        "sku": "default_sku",
        "captured": 0,
        "target": 30,
    }


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_directories()
    state.anomaly_threshold = settings.ANOMALY_THRESHOLD
    state.critical_threshold = settings.CRITICAL_THRESHOLD
    state.db = InspectionDatabase(settings.DB_PATH)
    state.plc = PLCController(settings)
    state.alerts = AlertDispatcher(settings)
    state.engine = PatchCoreEngine(settings, lazy_backbone=True)
    state.secondary = SecondaryInspector(settings)
    state.grabber = FrameGrabber(
        source=settings.VIDEO_SOURCE,
        width=settings.FRAME_WIDTH,
        height=settings.FRAME_HEIGHT,
        target_fps=settings.TARGET_FPS,
    )
    state.audio_grabber = AudioGrabber(
        source=settings.AUDIO_SOURCE if settings.AUDIO_ENABLED else "synthetic",
        sample_rate=settings.AUDIO_SAMPLE_RATE,
    )
    state.kalman_fusion = MultimodalKalmanFusion(
        process_noise_q=settings.KALMAN_Q,
        r_vision=settings.KALMAN_R_VISION,
        r_audio=settings.KALMAN_R_AUDIO,
    )
    state.causal_engine = TransportLagCausalEngine()
    state.conformal = AdaptiveConformalCalibrator()
    state.cost_controller = CostOptimalController()
    state.rsi_manager = RSIEvolutionManager(db_log_cb=state.db.log_rsi_generation)
    state.copilot = GroundedPlantCopilot()
    state.supervisor = AutonomousSupervisor(
        settings=settings,
        grabber=state.grabber,
        engine=state.engine,
        secondary=state.secondary,
        plc=state.plc,
        alerts=state.alerts,
        db=state.db,
        get_thresholds=lambda: (state.anomaly_threshold, state.critical_threshold),
        set_threshold=lambda val: setattr(state, "anomaly_threshold", val),
        audio_grabber=state.audio_grabber,
        kalman_fusion=state.kalman_fusion,
        causal_engine=state.causal_engine,
        conformal=state.conformal,
        cost_controller=state.cost_controller,
        rsi_manager=state.rsi_manager,
    )
    state.supervisor.start()
    logger.info("VisionGuard Edge started on http://0.0.0.0:8000 (Autonomous=%s)", settings.AUTONOMOUS_ENABLED)
    yield
    await state.supervisor.stop()
    state.audio_grabber.stop()
    state.grabber.stop()
    state.plc.close()
    await state.alerts.close()
    state.db.close()
    logger.info("VisionGuard Edge shut down cleanly.")


app = FastAPI(title=settings.APP_NAME, version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount(
    "/static/defects",
    StaticFiles(directory=str(settings.DEFECTS_DIR)),
    name="defects_static",
)


def _safe_sku(sku: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", sku).strip("_") or "default_sku"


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
) -> np.ndarray:
    """Render high-contrast industrial HUD banner directly onto the streamed frame."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]

    # Top translucent bar
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, 38), (12, 16, 22), -1)
    cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)

    status_color = (40, 220, 95) if not is_defect else ((0, 0, 255) if severity == "CRITICAL" else (0, 165, 255))
    status_label = "PASS" if not is_defect else f"FAIL [{severity}]"

    cv2.rectangle(annotated, (8, 6), (168, 32), status_color, -1)
    cv2.putText(
        annotated,
        status_label,
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (10, 14, 18),
        2,
        cv2.LINE_AA,
    )

    hud_text = f"SKU:{sku} | SCORE:{score:.3f} | {fps:.1f} FPS | INF:{inference_ms:.1f}ms | PLC:{plc_ms:.2f}ms"
    cv2.putText(
        annotated,
        hud_text,
        (178, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 238, 248),
        1,
        cv2.LINE_AA,
    )
    return annotated


@app.get("/")
async def serve_dashboard() -> FileResponse:
    index_path = settings.FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return {
        "app": settings.APP_NAME,
        "status": "ONLINE",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "anomaly_threshold": state.anomaly_threshold,
            "critical_threshold": state.critical_threshold,
            "vlm_uncertain_low": settings.VLM_UNCERTAIN_LOW,
            "vlm_uncertain_high": settings.VLM_UNCERTAIN_HIGH,
        },
        "camera": state.grabber.status(),
        "audio": state.audio_grabber.status(),
        "kalman": state.kalman_fusion.status(),
        "causal": state.causal_engine.status(),
        "economics": state.cost_controller.status(),
        "rsi": state.rsi_manager.status(),
        "engine": state.engine.status(),
        "plc": state.plc.status(),
        "autonomous": state.supervisor.status(),
        "oee": state.db.get_shift_oee(hours=8),
    }


@app.get("/api/autonomous/status")
async def api_autonomous_status() -> dict[str, Any]:
    return state.supervisor.status()


@app.post("/api/autonomous/toggle")
async def api_autonomous_toggle(payload: AutonomousToggleRequest) -> dict[str, Any]:
    state.supervisor.set_enabled(payload.enabled)
    return {"ok": True, "autonomous": state.supervisor.status()}


@app.post("/api/config/gating")
async def api_toggle_part_gating(payload: AutonomousToggleRequest) -> dict[str, Any]:
    state.supervisor.part_gating_enabled = bool(payload.enabled)
    return {
        "ok": True,
        "part_gating_enabled": state.supervisor.part_gating_enabled,
        "compute_saved_pct": state.supervisor.presence_gate.compute_saved_pct(),
    }


@app.post("/api/autonomous/recalibrate")
async def api_autonomous_recalibrate() -> dict[str, Any]:
    asyncio.create_task(state.supervisor._run_auto_calibration(reason="manual API trigger"))
    return {"started": True, "autonomous": state.supervisor.status()}


@app.get("/api/evals/latest")
async def api_evals_latest() -> dict[str, Any]:
    report_path = settings.EVALS_DIR / "latest_eval_report.json"
    if not report_path.exists():
        return {"available": False, "running": state.eval_running, "report": None}
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return {"available": True, "running": state.eval_running, "report": report}
    except Exception as exc:
        return {"available": False, "running": state.eval_running, "error": str(exc)}


@app.post("/api/evals/run")
async def api_evals_run() -> dict[str, Any]:
    if state.eval_running:
        return {"started": False, "running": True, "message": "Evaluation suite already running."}

    eval_script = Path(__file__).resolve().parent.parent / "scripts" / "run_evals.py"
    if not eval_script.exists():
        raise HTTPException(status_code=404, detail="scripts/run_evals.py not found")

    def _run_subprocess() -> None:
        state.eval_running = True
        try:
            subprocess.run(
                [sys.executable, str(eval_script), "--quick"],
                cwd=str(eval_script.parent.parent),
                check=False,
            )
        finally:
            state.eval_running = False

    threading.Thread(target=_run_subprocess, name="eval-runner", daemon=True).start()
    return {"started": True, "running": True, "message": "Automated evaluation suite started."}


@app.post("/api/config/threshold")
async def api_update_threshold(payload: ThresholdUpdate) -> dict[str, Any]:
    state.anomaly_threshold = round(payload.anomaly_threshold, 3)
    if payload.critical_threshold is not None:
        state.critical_threshold = round(
            max(payload.critical_threshold, state.anomaly_threshold + 0.05), 3
        )
    return {
        "updated": True,
        "anomaly_threshold": state.anomaly_threshold,
        "critical_threshold": state.critical_threshold,
    }


@app.post("/api/config/source")
async def api_update_source(payload: SourceUpdate) -> dict[str, Any]:
    state.grabber.set_source(payload.source)
    await asyncio.sleep(0.15)
    return {"updated": True, "camera": state.grabber.status()}


@app.post("/api/config/audio")
async def api_update_audio_source(payload: SourceUpdate) -> dict[str, Any]:
    state.audio_grabber.set_source(payload.source)
    await asyncio.sleep(0.15)
    return {"updated": True, "audio": state.audio_grabber.status()}


@app.get("/api/fusion/status")
async def api_fusion_status() -> dict[str, Any]:
    return {
        "audio": state.audio_grabber.status(),
        "kalman": state.kalman_fusion.status(),
    }


@app.get("/api/causal/status")
async def api_causal_status() -> dict[str, Any]:
    return {
        "causal": state.causal_engine.status(),
        "economics": state.cost_controller.status(),
    }


@app.get("/api/rsi/status")
async def api_rsi_status() -> dict[str, Any]:
    return {
        "rsi": state.rsi_manager.status(),
        "db_generations": state.db.get_rsi_generations(limit=10),
    }


@app.post("/api/rsi/evolve")
async def api_rsi_evolve() -> dict[str, Any]:
    record = await asyncio.to_thread(state.rsi_manager.evolve_generation)
    return {"ok": True, "generation_result": record, "rsi": state.rsi_manager.status()}


@app.post("/api/rsi/rollback")
async def api_rsi_rollback() -> dict[str, Any]:
    res = state.rsi_manager.rollback()
    return {"ok": res["rolled_back"], "rollback": res, "rsi": state.rsi_manager.status()}


@app.get("/api/report/shift")
async def api_shift_report() -> dict[str, Any]:
    snapshot = await api_status()
    return state.copilot.build_shift_report(snapshot)


@app.post("/api/copilot/ask")
async def api_copilot_ask(payload: CopilotQuestionRequest) -> dict[str, Any]:
    snapshot = await api_status()
    return state.copilot.answer_question(payload.question, snapshot)


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics() -> PlainTextResponse:
    snapshot = await api_status()
    return PlainTextResponse(
        content=format_prometheus_metrics(snapshot),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/api/plc/test")
async def api_plc_test(payload: Optional[PLCTestRequest] = None) -> dict[str, Any]:
    pulse_ms = payload.pulse_ms if payload is not None else None
    result = state.plc.trigger_reject(pulse_ms=pulse_ms)
    return {"ok": True, "plc_event": result, "plc_status": state.plc.status()}


@app.post("/api/calibrate/capture")
async def api_calibrate_capture(payload: CalibrateCaptureRequest) -> dict[str, Any]:
    sku = _safe_sku(payload.sku)
    sku_dir = settings.CALIBRATION_DIR / sku
    sku_dir.mkdir(parents=True, exist_ok=True)
    # Clear old frames for fresh golden set
    for old in sku_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)

    state.calibration_capture_progress = {
        "capturing": True,
        "sku": sku,
        "captured": 0,
        "target": payload.count,
    }

    captured = 0
    interval_s = payload.interval_ms / 1000.0
    deadline = time.perf_counter() + max(10.0, payload.count * interval_s * 3.0)
    last_frame_id = -1

    while captured < payload.count and time.perf_counter() < deadline:
        frame, fid = state.grabber.get_latest_frame()
        if frame is not None and fid != last_frame_id:
            last_frame_id = fid
            out_file = sku_dir / f"golden_{captured + 1:03d}.jpg"
            cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            captured += 1
            state.calibration_capture_progress["captured"] = captured
        await asyncio.sleep(interval_s)

    state.calibration_capture_progress["capturing"] = False
    return {
        "ok": captured >= 3,
        "sku": sku,
        "captured": captured,
        "target": payload.count,
        "image_dir": str(sku_dir),
    }


@app.post("/api/calibrate/train")
async def api_calibrate_train(payload: CalibrateTrainRequest) -> dict[str, Any]:
    sku = _safe_sku(payload.sku)
    sku_dir = settings.CALIBRATION_DIR / sku
    if not sku_dir.exists() or len(list(sku_dir.glob("*.jpg"))) < 3:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough calibration images for SKU '{sku}'. Capture frames first.",
        )

    def _run_training() -> None:
        try:
            state.engine.calibrate_line(sku=sku, image_dir=sku_dir)
        except Exception as exc:
            logger.exception("Calibration failed for SKU '%s'", sku)
            state.engine.calibration_state.update(
                {"status": "ERROR", "message": str(exc), "progress": 0}
            )

    threading.Thread(target=_run_training, name=f"calibrate-{sku}", daemon=True).start()
    return {
        "started": True,
        "sku": sku,
        "status": state.engine.calibration_state,
    }


@app.get("/api/calibrate/status")
async def api_calibrate_status() -> dict[str, Any]:
    return {
        "capture": state.calibration_capture_progress,
        "training": state.engine.calibration_state,
        "engine": {
            "active_sku": state.engine.active_sku,
            "calibrated": state.engine.status()["calibrated"],
            "runtime_backend": state.engine.status()["runtime_backend"],
        },
    }


@app.get("/api/oee")
async def api_oee() -> dict[str, Any]:
    return state.db.get_shift_oee(hours=8)


@app.post("/api/oee/reset")
async def api_oee_reset() -> dict[str, Any]:
    reset_at = state.db.reset_shift_stats()
    return {"reset": True, "shift_started_at": reset_at, "oee": state.db.get_shift_oee(hours=8)}


@app.get("/api/defects")
async def api_defects(limit: int = 24) -> dict[str, Any]:
    return {"defects": state.db.get_recent_defects(limit=min(max(limit, 1), 100))}


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    """Real-time annotated video + telemetry fan-out from the AutonomousSupervisor loop."""
    await websocket.accept()
    last_seq = -1
    try:
        while True:
            packet, seq = state.supervisor.get_latest_packet()
            if packet is None or seq == last_seq:
                await asyncio.sleep(0.015)
                continue
            last_seq = seq
            await websocket.send_json(packet)
            await asyncio.sleep(0.005)
    except WebSocketDisconnect:
        logger.info("HMI WebSocket client disconnected")
    except Exception as exc:
        logger.warning("WebSocket stream closed with error: %s", exc)
