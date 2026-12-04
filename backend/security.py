"""Double-Hard 4-Control Verification Layer for VisionGuard Edge.

Implements:
  1. InvariantVerifier: Pure-Python pre/post bounds validator (threshold [0.15, 0.90],
     max hourly delta <= 0.10, PLC cooldown >= 500 ms).
  2. HashChainedAuditLog: Tamper-evident SHA-256 hash-chained JSONL ledger.
  3. KillSwitch: Sub-0.1ms atomic file + threading.Event emergency stop.
  4. HysteresisMonitor: 3-consecutive-window breach detector preventing agent chatter.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

GENESIS_HASH = "0" * 64


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_config_hash(config_state: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of mutable control-plane configuration."""
    return sha256_hex(canonical_json(config_state))


class InvariantVerifier:
    """Pure-Python pre- and post-execution invariant checker for agent mutations."""

    MIN_THRESHOLD = 0.15
    MAX_THRESHOLD = 0.90
    MAX_HOURLY_DELTA = 0.10
    MIN_PLC_COOLDOWN_MS = 500

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # Rolling list of (monotonic_ts, abs_delta) over the last 3600 seconds
        self._threshold_deltas: deque[tuple[float, float]] = deque()
        self._last_plc_action_t: float = 0.0

    def _prune_deltas(self, now: float) -> float:
        while self._threshold_deltas and (now - self._threshold_deltas[0][0]) > 3600.0:
            self._threshold_deltas.popleft()
        return sum(d for _, d in self._threshold_deltas)

    def verify_pre(
        self,
        *,
        action: str,
        params: dict[str, Any],
        current_state: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """Validate invariants BEFORE executing any proposed mutation."""
        violations: list[str] = []
        now = time.monotonic()

        with self._lock:
            if action == "GUARD_THRESHOLD":
                target = float(params.get("threshold", current_state.get("anomaly_threshold", 0.55)))
                current = float(current_state.get("anomaly_threshold", 0.55))
                if not (self.MIN_THRESHOLD <= target <= self.MAX_THRESHOLD):
                    violations.append(
                        f"Threshold {target:.3f} outside hard bounds [{self.MIN_THRESHOLD}, {self.MAX_THRESHOLD}]."
                    )
                delta = abs(target - current)
                used_delta = self._prune_deltas(now)
                if (used_delta + delta) > (self.MAX_HOURLY_DELTA + 1e-6):
                    violations.append(
                        f"Cumulative hourly threshold delta {used_delta + delta:.3f} exceeds max {self.MAX_HOURLY_DELTA:.2f}/hr."
                    )

            elif action == "GUARD_PLC_COOLDOWN":
                cooldown_ms = int(params.get("cooldown_ms", 0))
                if cooldown_ms < self.MIN_PLC_COOLDOWN_MS:
                    violations.append(
                        f"PLC cooldown {cooldown_ms}ms violates minimum {self.MIN_PLC_COOLDOWN_MS}ms."
                    )

            elif action == "PLC_TRIGGER":
                elapsed_ms = (now - self._last_plc_action_t) * 1000.0
                min_cd = max(
                    self.MIN_PLC_COOLDOWN_MS,
                    int(current_state.get("plc_cooldown_ms", self.MIN_PLC_COOLDOWN_MS)),
                )
                if self._last_plc_action_t > 0 and elapsed_ms < min_cd:
                    violations.append(
                        f"PLC trigger cooldown active ({elapsed_ms:.0f}ms < {min_cd}ms)."
                    )

            elif action == "ABSORB":
                count = int(params.get("count", 10))
                if not (1 <= count <= 100):
                    violations.append(f"Absorb frame count {count} outside bounds [1, 100].")

        return len(violations) == 0, violations

    def verify_post(
        self,
        *,
        action: str,
        previous_state: dict[str, Any],
        new_state: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """Validate invariants AFTER execution and record consumed budgets."""
        violations: list[str] = []
        now = time.monotonic()

        with self._lock:
            new_t = float(new_state.get("anomaly_threshold", 0.55))
            if not (self.MIN_THRESHOLD <= new_t <= self.MAX_THRESHOLD):
                violations.append(f"Post-state threshold {new_t:.3f} breached hard bounds.")

            new_cd = int(new_state.get("plc_cooldown_ms", self.MIN_PLC_COOLDOWN_MS))
            if new_cd < self.MIN_PLC_COOLDOWN_MS:
                violations.append(f"Post-state PLC cooldown {new_cd}ms < {self.MIN_PLC_COOLDOWN_MS}ms.")

            if not violations:
                if action == "GUARD_THRESHOLD":
                    old_t = float(previous_state.get("anomaly_threshold", new_t))
                    delta = abs(new_t - old_t)
                    if delta > 0:
                        self._threshold_deltas.append((now, delta))
                elif action == "PLC_TRIGGER":
                    self._last_plc_action_t = now

        return len(violations) == 0, violations

    def status(self) -> dict[str, Any]:
        with self._lock:
            used = self._prune_deltas(time.monotonic())
            return {
                "threshold_bounds": [self.MIN_THRESHOLD, self.MAX_THRESHOLD],
                "max_hourly_delta": self.MAX_HOURLY_DELTA,
                "used_hourly_delta": round(used, 4),
                "remaining_hourly_delta": round(max(0.0, self.MAX_HOURLY_DELTA - used), 4),
                "min_plc_cooldown_ms": self.MIN_PLC_COOLDOWN_MS,
            }


class HashChainedAuditLog:
    """Tamper-evident SHA-256 hash-chained JSONL audit log."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._head_hash = self._load_head_hash()

    def _load_head_hash(self) -> str:
        if not self.log_path.exists():
            return GENESIS_HASH
        last_line = ""
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last_line = line.strip()
        if not last_line:
            return GENESIS_HASH
        try:
            return str(json.loads(last_line).get("entry_hash", GENESIS_HASH))
        except Exception:
            return GENESIS_HASH

    def append(
        self,
        *,
        event_type: str,
        actor: str,
        action: str,
        status: str,
        payload: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Append a cryptographically chained JSONL entry."""
        with self._lock:
            prev_hash = self._head_hash
            body = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "actor": actor,
                "action": action,
                "status": status,
                "payload": payload or {},
            }
            entry_hash = sha256_hex(prev_hash + canonical_json(body))
            record = {
                **body,
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
            }
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(canonical_json(record) + "\n")
                fh.flush()
            self._head_hash = entry_hash
            return record

    def verify_chain(self) -> dict[str, Any]:
        """Verify cryptographic integrity of every line from genesis to head."""
        with self._lock:
            if not self.log_path.exists():
                return {
                    "valid": True,
                    "entries": 0,
                    "tampered_line": None,
                    "head_hash": GENESIS_HASH,
                    "error": None,
                }

            expected_prev = GENESIS_HASH
            count = 0
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line_no, raw in enumerate(fh, start=1):
                    text = raw.strip()
                    if not text:
                        continue
                    count += 1
                    try:
                        rec = json.loads(text)
                    except json.JSONDecodeError as exc:
                        return {
                            "valid": False,
                            "entries": count,
                            "tampered_line": line_no,
                            "head_hash": expected_prev,
                            "error": f"Corrupt JSON at line {line_no}: {exc}",
                        }

                    prev_h = rec.get("prev_hash")
                    entry_h = rec.get("entry_hash")
                    if prev_h != expected_prev:
                        return {
                            "valid": False,
                            "entries": count,
                            "tampered_line": line_no,
                            "head_hash": expected_prev,
                            "error": f"Chain link mismatch at line {line_no}.",
                        }

                    body = {
                        k: v for k, v in rec.items() if k not in ("prev_hash", "entry_hash")
                    }
                    recomputed = sha256_hex(prev_h + canonical_json(body))
                    if recomputed != entry_h:
                        return {
                            "valid": False,
                            "entries": count,
                            "tampered_line": line_no,
                            "head_hash": expected_prev,
                            "error": f"Hash tamper detected at line {line_no}.",
                        }
                    expected_prev = entry_h

            return {
                "valid": True,
                "entries": count,
                "tampered_line": None,
                "head_hash": expected_prev,
                "error": None,
            }

    def tail(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            if not self.log_path.exists():
                return []
            lines: deque[str] = deque(maxlen=max(1, limit))
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        lines.append(line.strip())
            out: list[dict[str, Any]] = []
            for raw in reversed(lines):
                try:
                    out.append(json.loads(raw))
                except json.JSONDecodeError:
                    continue
            return out


class KillSwitch:
    """Sub-0.1ms atomic emergency stop backed by `data/KILL_SWITCH` + `threading.Event`."""

    def __init__(self, flag_path: Path) -> None:
        self.flag_path = Path(flag_path)
        self.flag_path.parent.mkdir(parents=True, exist_ok=True)
        self._event = threading.Event()
        self._reason: str = ""
        self._updated_at: Optional[str] = None
        if self.flag_path.exists():
            self._event.set()
            self._reason = self.flag_path.read_text(encoding="utf-8").strip() or "LOCKDOWN_FILE_PRESENT"

    def is_active(self) -> bool:
        """Checked in <0.1ms using in-memory Event (synchronized with file flag)."""
        if self._event.is_set():
            return True
        if self.flag_path.exists():
            self._event.set()
            return True
        return False

    def engage(self, reason: str = "Operator lockdown") -> dict[str, Any]:
        self._reason = reason
        self._updated_at = datetime.now(timezone.utc).isoformat()
        self.flag_path.write_text(f"{self._updated_at} | {reason}\n", encoding="utf-8")
        self._event.set()
        return self.status()

    def release(self, operator: str = "operator") -> dict[str, Any]:
        self._event.clear()
        if self.flag_path.exists():
            self.flag_path.unlink(missing_ok=True)
        self._reason = f"Released by {operator}"
        self._updated_at = datetime.now(timezone.utc).isoformat()
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "active": self.is_active(),
            "flag_path": str(self.flag_path),
            "reason": self._reason,
            "updated_at": self._updated_at,
        }


class HysteresisMonitor:
    """Sliding-window event trigger requiring 3 consecutive breaching windows before wake."""

    def __init__(
        self,
        *,
        consecutive_required: int = 3,
        reject_rate_limit: float = 0.25,
        drift_limit: float = 0.50,
    ) -> None:
        self.consecutive_required = max(1, int(consecutive_required))
        self.reject_rate_limit = float(reject_rate_limit)
        self.drift_limit = float(drift_limit)
        self._streak: int = 0
        self._history: deque[dict[str, Any]] = deque(maxlen=20)

    def observe(self, *, reject_rate: float, drift_index: float) -> dict[str, Any]:
        breached = bool(reject_rate > self.reject_rate_limit or drift_index > self.drift_limit)
        if breached:
            self._streak += 1
        else:
            self._streak = 0

        should_wake = self._streak >= self.consecutive_required
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reject_rate": round(float(reject_rate), 4),
            "drift_index": round(float(drift_index), 4),
            "breached": breached,
            "consecutive_breaches": self._streak,
            "should_wake": should_wake,
        }
        self._history.append(entry)
        return entry

    def status(self) -> dict[str, Any]:
        return {
            "consecutive_required": self.consecutive_required,
            "current_streak": self._streak,
            "should_wake": self._streak >= self.consecutive_required,
            "reject_rate_limit": self.reject_rate_limit,
            "drift_limit": self.drift_limit,
            "recent_windows": list(self._history)[-5:],
        }
