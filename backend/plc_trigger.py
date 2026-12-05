"""Sub-10ms PLC Rejector Controller supporting MODBUS_TCP, USB_SERIAL, and SIMULATED GPIO."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

from backend.config import Settings

logger = logging.getLogger("visionguard.plc")

# Standard 1-channel USB relay binary commands (LCUS-1 / CH340)
_USB_RELAY_ON = bytes([0xA0, 0x01, 0x01, 0xA2])
_USB_RELAY_OFF = bytes([0xA0, 0x01, 0x00, 0xA1])


class PLCController:
    """Deterministic sub-10ms rejector driver with non-blocking pulse de-energizer thread."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.requested_mode = settings.PLC_MODE
        self.active_mode = settings.PLC_MODE
        self.coil_address = settings.PLC_COIL_ADDRESS
        self.alarm_coil_address = settings.ALARM_TOWER_COIL_ADDRESS
        self.pulse_ms = settings.PLC_PULSE_MS

        self._io_lock = threading.Lock()
        self._pulse_lock = threading.Lock()
        self._pulse_event = threading.Event()
        self._stop_event = threading.Event()
        self._deenergize_deadline: float = 0.0

        self._coil_energized = False
        self._alarm_tower_energized = False
        self._trigger_count = 0
        self._last_trigger_ms = 0.0
        self._last_error: Optional[str] = None

        self._modbus_client: Any = None
        self._serial_client: Any = None

        self._init_hardware()

        self._worker = threading.Thread(
            target=self._deenergize_worker,
            name="plc-pulse-worker",
            daemon=True,
        )
        self._worker.start()

    def _init_hardware(self) -> None:
        """Initialize configured PLC transport, falling back to SIMULATED on hardware failure."""
        if self.requested_mode == "MODBUS_TCP":
            try:
                from pymodbus.client import ModbusTcpClient

                client = ModbusTcpClient(
                    host=self.settings.MODBUS_HOST,
                    port=self.settings.MODBUS_PORT,
                    timeout=0.05,
                )
                if client.connect():
                    self._modbus_client = client
                    self.active_mode = "MODBUS_TCP"
                    logger.info(
                        "PLC connected via MODBUS_TCP (%s:%s, coil=0x%02X)",
                        self.settings.MODBUS_HOST,
                        self.settings.MODBUS_PORT,
                        self.coil_address,
                    )
                    return
                raise ConnectionError(
                    f"Unable to connect to Modbus TCP {self.settings.MODBUS_HOST}:{self.settings.MODBUS_PORT}"
                )
            except Exception as exc:
                self._last_error = f"MODBUS_TCP fallback to SIMULATED: {exc}"
                logger.warning(self._last_error)
                self.active_mode = "SIMULATED"

        elif self.requested_mode == "USB_SERIAL":
            try:
                import serial

                ser = serial.Serial(
                    port=self.settings.SERIAL_PORT,
                    baudrate=self.settings.SERIAL_BAUDRATE,
                    timeout=0.05,
                    write_timeout=0.05,
                )
                self._serial_client = ser
                self.active_mode = "USB_SERIAL"
                logger.info(
                    "PLC connected via USB_SERIAL (%s @ %d baud)",
                    self.settings.SERIAL_PORT,
                    self.settings.SERIAL_BAUDRATE,
                )
                return
            except Exception as exc:
                self._last_error = f"USB_SERIAL fallback to SIMULATED: {exc}"
                logger.warning(self._last_error)
                self.active_mode = "SIMULATED"
        else:
            self.active_mode = "SIMULATED"
            logger.info(
                "PLC running in SIMULATED GPIO mode (coil=0x%02X, pulse=%dms)",
                self.coil_address,
                self.pulse_ms,
            )

    def _write_coil(self, state: bool, address: Optional[int] = None) -> None:
        """Low-level coil write executed under I/O lock."""
        coil = self.coil_address if address is None else int(address)
        with self._io_lock:
            if self.active_mode == "MODBUS_TCP" and self._modbus_client is not None:
                try:
                    self._modbus_client.write_coil(
                        address=coil,
                        value=state,
                    )
                except Exception as exc:
                    self._last_error = f"MODBUS write error (0x{coil:02X}): {exc}"
                    logger.error(self._last_error)
            elif self.active_mode == "USB_SERIAL" and self._serial_client is not None and coil == self.coil_address:
                try:
                    self._serial_client.write(_USB_RELAY_ON if state else _USB_RELAY_OFF)
                    self._serial_client.flush()
                except Exception as exc:
                    self._last_error = f"USB_SERIAL write error: {exc}"
                    logger.error(self._last_error)

            if coil == self.coil_address:
                self._coil_energized = state
            elif coil == self.alarm_coil_address:
                self._alarm_tower_energized = state

    def trigger_alarm_tower(self, energized: bool = True) -> dict[str, Any]:
        """Energize or clear Coil 0x02 (Alarm Tower / Line-Alarm Stack Light)."""
        t0 = time.perf_counter()
        self._write_coil(bool(energized), address=self.alarm_coil_address)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "alarm_tower_energized": self._alarm_tower_energized,
            "coil_address": f"0x{self.alarm_coil_address:02X}",
            "latency_ms": latency_ms,
        }

    def trigger_reject(self, pulse_ms: Optional[int] = None) -> dict[str, Any]:
        """Immediately energize coil 0x01 and schedule non-blocking de-energize."""
        duration_ms = int(pulse_ms if pulse_ms is not None else self.pulse_ms)
        t0 = time.perf_counter()

        self._write_coil(True)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        deadline = time.perf_counter() + (duration_ms / 1000.0)

        with self._pulse_lock:
            self._deenergize_deadline = max(self._deenergize_deadline, deadline)
            self._trigger_count += 1
            self._last_trigger_ms = latency_ms
            self._pulse_event.set()

        return {
            "triggered": True,
            "mode": self.active_mode,
            "coil_address": f"0x{self.coil_address:02X}",
            "pulse_ms": duration_ms,
            "latency_ms": latency_ms,
            "trigger_count": self._trigger_count,
        }

    def _deenergize_worker(self) -> None:
        """Background worker that de-energizes the rejector coil after pulse_ms."""
        while not self._stop_event.is_set():
            triggered = self._pulse_event.wait(timeout=0.5)
            if not triggered or self._stop_event.is_set():
                continue

            while not self._stop_event.is_set():
                with self._pulse_lock:
                    remaining = self._deenergize_deadline - time.perf_counter()
                    if remaining <= 0:
                        self._pulse_event.clear()
                        break
                time.sleep(min(remaining, 0.005))

            if not self._stop_event.is_set():
                self._write_coil(False)

    def status(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "active_mode": self.active_mode,
            "coil_address": f"0x{self.coil_address:02X}",
            "alarm_coil_address": f"0x{self.alarm_coil_address:02X}",
            "pulse_ms": self.pulse_ms,
            "coil_energized": self._coil_energized,
            "alarm_tower_energized": self._alarm_tower_energized,
            "trigger_count": self._trigger_count,
            "last_trigger_ms": self._last_trigger_ms,
            "last_error": self._last_error,
        }

    def close(self) -> None:
        self._stop_event.set()
        self._pulse_event.set()
        if self._coil_energized:
            self._write_coil(False)
        if self._alarm_tower_energized:
            self._write_coil(False, address=self.alarm_coil_address)
        if self._modbus_client is not None:
            try:
                self._modbus_client.close()
            except Exception:
                pass
        if self._serial_client is not None:
            try:
                self._serial_client.close()
            except Exception:
                pass


@dataclass
class ScheduledReject:
    """In-flight defective part tracked between camera station and physical ejector."""

    score: float
    severity: str
    enqueued_at: float
    target_time: Optional[float] = None
    target_encoder_tick: Optional[int] = None


class RejectScheduler:
    """Distance / Encoder-Tracked FIFO Reject Queue with optional reject-bin photo-eye verification.

    Supports:
      - TRACKING_MODE="ENCODER": Fires Coil 0x01 when `current_tick >= target_encoder_tick`.
      - TRACKING_MODE="VELOCITY": Computes `delay = camera_to_ejector_mm / belt_speed_mm_s - inference_s`
        using `time.perf_counter()`. When `camera_to_ejector_mm == 0.0`, fires immediately.
    """

    def __init__(self, plc: PLCController, settings: Settings) -> None:
        self.plc = plc
        self.tracking_mode = settings.TRACKING_MODE
        self.camera_to_ejector_mm = float(settings.CAMERA_TO_EJECTOR_MM)
        self.belt_speed_mm_s = max(float(settings.BELT_SPEED_MM_S), 1.0)
        self.camera_to_ejector_ticks = int(settings.CAMERA_TO_EJECTOR_TICKS)
        self.reject_verify_timeout_ms = int(settings.REJECT_VERIFY_TIMEOUT_MS)

        self._lock = threading.Lock()
        self._queue: deque[ScheduledReject] = deque()
        self._pending_verifications: deque[float] = deque()
        self._current_encoder_tick: int = 0
        self._fired_count: int = 0
        self._verify_fault_count: int = 0
        self._last_fault: Optional[str] = None
        self._last_fire_event: Optional[dict[str, Any]] = None

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker = threading.Thread(
            target=self._run_loop,
            name="reject-scheduler",
            daemon=True,
        )
        self._worker.start()

    def _fire_now(self, item: ScheduledReject) -> dict[str, Any]:
        evt = self.plc.trigger_reject()
        with self._lock:
            self._fired_count += 1
            self._last_fire_event = {**evt, "score": item.score, "severity": item.severity}
            if self.reject_verify_timeout_ms > 0:
                deadline = time.perf_counter() + (self.reject_verify_timeout_ms / 1000.0)
                self._pending_verifications.append(deadline)
        return evt

    def schedule_reject(
        self,
        *,
        score: float,
        severity: str,
        inference_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Enqueue a defect for distance/encoder-compensated rejection (or fire immediately if 0)."""
        now = time.perf_counter()
        if self.tracking_mode == "ENCODER":
            with self._lock:
                target_tick = self._current_encoder_tick + self.camera_to_ejector_ticks
                if self.camera_to_ejector_ticks <= 0:
                    item = ScheduledReject(score=score, severity=severity, enqueued_at=now, target_encoder_tick=target_tick)
                    immediate = True
                else:
                    self._queue.append(
                        ScheduledReject(
                            score=score,
                            severity=severity,
                            enqueued_at=now,
                            target_encoder_tick=target_tick,
                        )
                    )
                    immediate = False
            if immediate:
                return {"scheduled": False, "fired_immediately": True, "plc_event": self._fire_now(item)}
            self._wake_event.set()
            return {"scheduled": True, "mode": "ENCODER", "target_encoder_tick": target_tick}

        # VELOCITY mode
        if self.camera_to_ejector_mm <= 0.0:
            item = ScheduledReject(score=score, severity=severity, enqueued_at=now, target_time=now)
            return {"scheduled": False, "fired_immediately": True, "plc_event": self._fire_now(item)}

        travel_s = self.camera_to_ejector_mm / max(self.belt_speed_mm_s, 1.0)
        compensated_delay = max(0.0, travel_s - (max(0.0, inference_ms) / 1000.0))
        target_t = now + compensated_delay
        with self._lock:
            self._queue.append(
                ScheduledReject(
                    score=score,
                    severity=severity,
                    enqueued_at=now,
                    target_time=target_t,
                )
            )
        self._wake_event.set()
        return {
            "scheduled": True,
            "mode": "VELOCITY",
            "delay_ms": round(compensated_delay * 1000.0, 2),
        }

    def advance_encoder(self, delta_ticks: int) -> int:
        """Advance conveyor encoder count by `delta_ticks` and trigger any due rejects."""
        with self._lock:
            self._current_encoder_tick += int(delta_ticks)
            tick = self._current_encoder_tick
        self._process_due_items()
        return tick

    def set_encoder_tick(self, tick: int) -> int:
        with self._lock:
            self._current_encoder_tick = int(tick)
        self._process_due_items()
        return int(tick)

    def confirm_reject_photoeye(self) -> bool:
        """Called when the reject-bin photo-eye confirms a kicked part entered the bin."""
        with self._lock:
            if self._pending_verifications:
                self._pending_verifications.popleft()
                return True
            return False

    def _process_due_items(self) -> None:
        now = time.perf_counter()
        due: list[ScheduledReject] = []
        with self._lock:
            while self._queue:
                head = self._queue[0]
                if self.tracking_mode == "ENCODER":
                    if head.target_encoder_tick is not None and self._current_encoder_tick >= head.target_encoder_tick:
                        due.append(self._queue.popleft())
                    else:
                        break
                else:
                    if head.target_time is not None and now >= head.target_time:
                        due.append(self._queue.popleft())
                    else:
                        break

            # Check reject-bin photo-eye verification timeouts
            while self._pending_verifications and now > self._pending_verifications[0]:
                self._pending_verifications.popleft()
                self._verify_fault_count += 1
                self._last_fault = "REJECT_VERIFY_FAULT"
                logger.error("REJECT_VERIFY_FAULT: fired reject not confirmed by bin photo-eye!")

        for item in due:
            self._fire_now(item)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._process_due_items()
            self._wake_event.wait(timeout=0.003)
            self._wake_event.clear()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tracking_mode": self.tracking_mode,
                "camera_to_ejector_mm": self.camera_to_ejector_mm,
                "belt_speed_mm_s": self.belt_speed_mm_s,
                "camera_to_ejector_ticks": self.camera_to_ejector_ticks,
                "current_encoder_tick": self._current_encoder_tick,
                "in_flight_queue": len(self._queue),
                "fired_count": self._fired_count,
                "verify_fault_count": self._verify_fault_count,
                "last_fault": self._last_fault,
                "last_fire_event": self._last_fire_event,
            }

    def close(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self._worker.join(timeout=1.5)
