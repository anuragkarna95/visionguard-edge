"""Sub-10ms PLC Rejector Controller supporting MODBUS_TCP, USB_SERIAL, and SIMULATED GPIO."""

from __future__ import annotations

import logging
import threading
import time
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
        self.pulse_ms = settings.PLC_PULSE_MS

        self._io_lock = threading.Lock()
        self._pulse_lock = threading.Lock()
        self._pulse_event = threading.Event()
        self._stop_event = threading.Event()
        self._deenergize_deadline: float = 0.0

        self._coil_energized = False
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

    def _write_coil(self, state: bool) -> None:
        """Low-level coil write executed under I/O lock."""
        with self._io_lock:
            if self.active_mode == "MODBUS_TCP" and self._modbus_client is not None:
                try:
                    self._modbus_client.write_coil(
                        address=self.coil_address,
                        value=state,
                    )
                except Exception as exc:
                    self._last_error = f"MODBUS write error: {exc}"
                    logger.error(self._last_error)
            elif self.active_mode == "USB_SERIAL" and self._serial_client is not None:
                try:
                    self._serial_client.write(_USB_RELAY_ON if state else _USB_RELAY_OFF)
                    self._serial_client.flush()
                except Exception as exc:
                    self._last_error = f"USB_SERIAL write error: {exc}"
                    logger.error(self._last_error)

            self._coil_energized = state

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
            "pulse_ms": self.pulse_ms,
            "coil_energized": self._coil_energized,
            "trigger_count": self._trigger_count,
            "last_trigger_ms": self._last_trigger_ms,
            "last_error": self._last_error,
        }

    def close(self) -> None:
        self._stop_event.set()
        self._pulse_event.set()
        if self._coil_energized:
            self._write_coil(False)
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
