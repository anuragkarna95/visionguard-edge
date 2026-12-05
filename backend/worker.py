"""Process-Isolated Real-Time Inference & PLC Worker using Zero-Copy SharedMemory.

Isolates FrameGrabber, VisionGuardEngine (OpenVINO InferRequest share_inputs=True),
and PLCController/RejectScheduler in a dedicated `multiprocessing.Process` so WebSocket
clients, SQLite writes, and OCR bursts in FastAPI cannot stall real-time inference or PLC actuation.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import time
from datetime import datetime, timezone
from multiprocessing import shared_memory
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger("visionguard.worker")


def _worker_entry(
    *,
    shm_name: str,
    frame_shape: tuple[int, int, int],
    seq_counter: Any,
    stop_event: Any,
    telemetry_queue: Any,
    source: str,
    target_fps: int,
    threshold: float,
    critical_threshold: float,
    lazy_backbone: bool,
) -> None:
    """Isolated child process entry point (macOS spawn-safe)."""
    import math

    from backend.config import Settings
    from backend.engine import VisionGuardEngine
    from backend.plc_trigger import PLCController, RejectScheduler

    h, w, c = frame_shape
    shm = shared_memory.SharedMemory(name=shm_name)
    shm_frame = np.ndarray((h, w, c), dtype=np.uint8, buffer=shm.buf)

    cfg = Settings(VIDEO_SOURCE=source, FRAME_WIDTH=w, FRAME_HEIGHT=h, TARGET_FPS=target_fps)
    plc = PLCController(cfg)
    scheduler = RejectScheduler(plc=plc, settings=cfg)
    # In lazy_backbone mode, boot immediately with fast fallback and load OpenVINO asynchronously
    if lazy_backbone:
        engine = VisionGuardEngine.__new__(VisionGuardEngine)
        from backend.engine import _FallbackPatchExtractor

        engine._fallback = _FallbackPatchExtractor()
        engine._ov_compiled = None
        engine._ov_infer_request = None
        engine._ort_session = None
        engine._runtime_backend = "opencv_fallback"
        engine._lock = __import__("threading").RLock()
        engine._coreset = None
        engine._fovea_coreset = None
        engine._score_low = 0.12
        engine._score_high = 0.65
        engine._fovea_low = 0.12
        engine._fovea_high = 0.65
        engine._calibrated = False
        engine._baseline_buffer = []
        engine.settings = cfg
        engine.active_sku = cfg.ACTIVE_SKU
        engine.onnx_path = cfg.MODELS_DIR / "wide_resnet50_2_patchcore.onnx"
        engine.ir_fp16_path = cfg.MODELS_DIR / "wide_resnet50_2_patchcore_fp16.xml"
        engine._backbone_ready = __import__("threading").Event()
        engine._backbone_error = None
        if engine.onnx_path.exists() or engine.ir_fp16_path.exists():
            __import__("threading").Thread(
                target=engine._load_onnx_runtime,
                name="worker-ov-loader",
                daemon=True,
            ).start()
    else:
        engine = VisionGuardEngine(cfg, lazy_backbone=False)

    tick = 0
    frame_interval = 1.0 / max(1, target_fps)

    def _synthetic_frame() -> np.ndarray:
        nonlocal tick
        tick += 1
        img = np.full((h, w, 3), (24, 27, 32), dtype=np.uint8)
        off = (tick * 6) % 48
        for x in range(-48, w + 48, 48):
            cv2.line(img, (x + off, 40), (x + off, h - 40), (36, 40, 48), 2)
        jx = int(math.sin(tick * 0.15) * 4)
        jy = int(math.cos(tick * 0.12) * 3)
        pw, ph = min(240, w // 2), min(170, h // 2)
        x1, y1 = (w - pw) // 2 + jx, (h - ph) // 2 + jy
        cv2.rectangle(img, (x1, y1), (x1 + pw, y1 + ph), (168, 176, 184), -1)
        cv2.circle(img, (x1 + pw // 2, y1 + ph // 2), max(12, ph // 5), (42, 46, 52), -1)
        if 95 <= (tick % 120) <= 112:
            cv2.line(img, (x1 + 30, y1 + 30), (x1 + pw - 30, y1 + ph - 30), (20, 20, 180), 5)
        return img

    cap = None
    if source.strip().lower() != "synthetic":
        cap_arg: Any = int(source) if source.isdigit() else source
        c_obj = cv2.VideoCapture(cap_arg)
        if c_obj.isOpened():
            c_obj.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap = c_obj

    try:
        while not stop_event.is_set():
            t0 = time.perf_counter()
            raw = None
            if cap is not None:
                ok, fr = cap.read()
                if ok and fr is not None:
                    raw = cv2.resize(fr, (w, h)) if (fr.shape[1] != w or fr.shape[0] != h) else fr
            if raw is None:
                raw = _synthetic_frame()

            res = engine.inspect_frame(raw, threshold=threshold, critical_threshold=critical_threshold, render_overlay=True)
            plc_ms = 0.0
            if res.is_defect:
                s_evt = scheduler.schedule_reject(
                    score=res.anomaly_score,
                    severity=res.severity,
                    inference_ms=res.inference_ms,
                )
                if s_evt.get("fired_immediately") and "plc_event" in s_evt:
                    plc_ms = float(s_evt["plc_event"]["latency_ms"])

            out_frame = res.overlay_bgr if res.overlay_bgr is not None else raw
            if out_frame.shape != (h, w, c):
                out_frame = cv2.resize(out_frame, (w, h))

            # Zero-copy write into shared memory + atomic sequence increment
            np.copyto(shm_frame, out_frame)
            with seq_counter.get_lock():
                seq_counter.value += 1
                seq_val = int(seq_counter.value)

            packet = {
                "seq": seq_val,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "anomaly_score": res.anomaly_score,
                "is_defect": res.is_defect,
                "severity": res.severity,
                "inference_ms": res.inference_ms,
                "plc_ms": plc_ms,
                "runtime_backend": res.runtime_backend,
                "bbox": res.bbox,
            }
            # Non-blocking bounded queue (maxsize=4): drop oldest if consumer is slow
            try:
                telemetry_queue.put_nowait(packet)
            except queue.Full:
                try:
                    telemetry_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    telemetry_queue.put_nowait(packet)
                except queue.Full:
                    pass

            elapsed = time.perf_counter() - t0
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    finally:
        if cap is not None:
            cap.release()
        scheduler.close()
        plc.close()
        shm.close()


class InferenceWorker:
    """Process-isolated real-time inference worker with zero-copy SharedMemory & bounded telemetry."""

    def __init__(
        self,
        *,
        source: str = "synthetic",
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        threshold: float = 0.55,
        critical_threshold: float = 0.80,
        lazy_backbone: bool = True,
    ) -> None:
        self.source = source
        self.frame_shape = (int(height), int(width), 3)
        self.target_fps = int(target_fps)
        self.threshold = float(threshold)
        self.critical_threshold = float(critical_threshold)
        self.lazy_backbone = bool(lazy_backbone)

        self._ctx = mp.get_context("spawn")
        nbytes = self.frame_shape[0] * self.frame_shape[1] * self.frame_shape[2]
        self._shm = shared_memory.SharedMemory(create=True, size=nbytes)
        self.shm_name = self._shm.name
        self._shm_view = np.ndarray(self.frame_shape, dtype=np.uint8, buffer=self._shm.buf)
        self._shm_view.fill(0)

        self._seq_counter = self._ctx.Value("q", 0)
        self._stop_event = self._ctx.Event()
        self._telemetry_queue = self._ctx.Queue(maxsize=4)
        self._proc: Optional[mp.Process] = None
        self._cleaned = False

    def start(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._stop_event.clear()
        self._proc = self._ctx.Process(
            target=_worker_entry,
            kwargs={
                "shm_name": self.shm_name,
                "frame_shape": self.frame_shape,
                "seq_counter": self._seq_counter,
                "stop_event": self._stop_event,
                "telemetry_queue": self._telemetry_queue,
                "source": self.source,
                "target_fps": self.target_fps,
                "threshold": self.threshold,
                "critical_threshold": self.critical_threshold,
                "lazy_backbone": self.lazy_backbone,
            },
            name="visionguard-inference-worker",
            daemon=True,
        )
        self._proc.start()
        logger.info("InferenceWorker process started (pid=%s, shm=%s)", self._proc.pid, self.shm_name)

    def read_latest_frame(self) -> tuple[Optional[np.ndarray], int]:
        """Zero-backlog read of latest frame from SharedMemory."""
        with self._seq_counter.get_lock():
            seq = int(self._seq_counter.value)
        if seq <= 0:
            return None, 0
        return self._shm_view.copy(), seq

    def read_latest_telemetry(self) -> Optional[dict[str, Any]]:
        """Drain bounded queue to return freshest telemetry packet without blocking."""
        latest = None
        while True:
            try:
                latest = self._telemetry_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def stop(self) -> None:
        """Gracefully terminate worker and unlink SharedMemory (zero leaked segments)."""
        self._stop_event.set()
        if self._proc is not None:
            self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
            self._proc = None

        if not self._cleaned:
            self._cleaned = True
            try:
                self._shm.close()
            except Exception:
                pass
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            except Exception as exc:
                logger.warning("SharedMemory unlink warning: %s", exc)
            try:
                self._telemetry_queue.close()
            except Exception:
                pass
            logger.info("InferenceWorker stopped & SharedMemory unlinked (%s)", self.shm_name)
