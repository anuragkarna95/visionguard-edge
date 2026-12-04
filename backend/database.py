"""Thread-safe SQLite (WAL mode) persistence for inspections, defects, and Shift OEE."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class InspectionDatabase:
    """Thread-safe SQLite database configured in WAL mode for high-frequency edge logging."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute("PRAGMA foreign_keys=ON;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS shift_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    shift_started_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    is_defect INTEGER NOT NULL,
                    inference_ms REAL NOT NULL,
                    plc_ms REAL DEFAULT 0.0,
                    ocr_text TEXT DEFAULT '',
                    item_count INTEGER DEFAULT 0,
                    width_mm REAL DEFAULT 0.0,
                    height_mm REAL DEFAULT 0.0,
                    secondary_pass INTEGER DEFAULT 1
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_inspections_timestamp
                ON inspections (timestamp);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS defects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inspection_id INTEGER,
                    timestamp TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    image_filename TEXT NOT NULL,
                    bbox_json TEXT DEFAULT '[]',
                    vlm_status TEXT DEFAULT 'NOT_REQUIRED',
                    vlm_root_cause TEXT DEFAULT '',
                    vlm_confidence REAL DEFAULT 0.0,
                    vlm_action TEXT DEFAULT '',
                    vlm_raw_json TEXT DEFAULT '',
                    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE SET NULL
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_defects_timestamp
                ON defects (timestamp DESC);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS autonomous_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metrics_json TEXT DEFAULT '{}'
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_autonomous_events_ts
                ON autonomous_events (timestamp DESC);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS rsi_generations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    parent_version TEXT NOT NULL,
                    challenger_version TEXT NOT NULL,
                    active_version TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    champion_metrics_json TEXT DEFAULT '{}',
                    challenger_metrics_json TEXT DEFAULT '{}',
                    mutation_json TEXT DEFAULT '{}'
                );
                """
            )
            cur.execute("SELECT shift_started_at FROM shift_meta WHERE id = 1;")
            if cur.fetchone() is None:
                cur.execute(
                    "INSERT INTO shift_meta (id, shift_started_at) VALUES (1, ?);",
                    (_utc_now_iso(),),
                )
            self._conn.commit()

    def log_inspection(
        self,
        *,
        sku: str,
        anomaly_score: float,
        is_defect: bool,
        inference_ms: float,
        plc_ms: float = 0.0,
        ocr_text: str = "",
        item_count: int = 0,
        width_mm: float = 0.0,
        height_mm: float = 0.0,
        secondary_pass: bool = True,
    ) -> int:
        """Record a single frame inspection and return its row ID."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO inspections (
                    timestamp, sku, anomaly_score, is_defect, inference_ms,
                    plc_ms, ocr_text, item_count, width_mm, height_mm, secondary_pass
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    _utc_now_iso(),
                    sku,
                    float(anomaly_score),
                    1 if is_defect else 0,
                    float(inference_ms),
                    float(plc_ms),
                    ocr_text,
                    int(item_count),
                    float(width_mm),
                    float(height_mm),
                    1 if secondary_pass else 0,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def log_defect(
        self,
        *,
        inspection_id: Optional[int],
        sku: str,
        anomaly_score: float,
        severity: str,
        image_filename: str,
        bbox: Optional[list[int]] = None,
        vlm_status: str = "NOT_REQUIRED",
        vlm_root_cause: str = "",
        vlm_confidence: float = 0.0,
        vlm_action: str = "",
    ) -> int:
        """Record a defect event with its saved snapshot filename."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO defects (
                    inspection_id, timestamp, sku, anomaly_score, severity,
                    image_filename, bbox_json, vlm_status, vlm_root_cause,
                    vlm_confidence, vlm_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    inspection_id,
                    _utc_now_iso(),
                    sku,
                    float(anomaly_score),
                    severity,
                    image_filename,
                    json.dumps(bbox or []),
                    vlm_status,
                    vlm_root_cause,
                    float(vlm_confidence),
                    vlm_action,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_vlm_result(
        self,
        defect_id: int,
        *,
        status: str,
        root_cause: str,
        confidence: float = 0.0,
        recommended_action: str = "",
        raw_payload: Optional[dict[str, Any]] = None,
    ) -> None:
        """Update a defect record with asynchronous VLM root-cause analysis."""
        with self._lock:
            self._conn.execute(
                """
                UPDATE defects
                SET vlm_status = ?,
                    vlm_root_cause = ?,
                    vlm_confidence = ?,
                    vlm_action = ?,
                    vlm_raw_json = ?
                WHERE id = ?;
                """,
                (
                    status,
                    root_cause,
                    float(confidence),
                    recommended_action,
                    json.dumps(raw_payload or {}),
                    int(defect_id),
                ),
            )
            self._conn.commit()

    def get_shift_oee(self, hours: int = 8) -> dict[str, Any]:
        """Compute 8-hour (or since last manual reset) Shift OEE metrics."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT shift_started_at FROM shift_meta WHERE id = 1;")
            row = cur.fetchone()
            reset_iso = row["shift_started_at"] if row else _utc_now_iso()

            window_start = datetime.now(timezone.utc) - timedelta(hours=hours)
            reset_dt = datetime.fromisoformat(reset_iso)
            effective_start = max(window_start, reset_dt).isoformat()

            cur.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN is_defect = 0 THEN 1 ELSE 0 END) AS passed,
                    SUM(CASE WHEN is_defect = 1 THEN 1 ELSE 0 END) AS rejected,
                    AVG(inference_ms) AS avg_inference_ms,
                    AVG(CASE WHEN plc_ms > 0 THEN plc_ms ELSE NULL END) AS avg_plc_ms
                FROM inspections
                WHERE timestamp >= ?;
                """,
                (effective_start,),
            )
            stats = cur.fetchone()
            total = int(stats["total"] or 0)
            passed = int(stats["passed"] or 0)
            rejected = int(stats["rejected"] or 0)
            pass_pct = round((passed / total) * 100.0, 2) if total > 0 else 100.0
            reject_pct = round((rejected / total) * 100.0, 2) if total > 0 else 0.0
            avg_inf = round(float(stats["avg_inference_ms"] or 0.0), 2)
            avg_plc = round(float(stats["avg_plc_ms"] or 0.0), 2)

            return {
                "window_hours": hours,
                "shift_started_at": effective_start,
                "total": total,
                "passed": passed,
                "rejected": rejected,
                "pass_pct": pass_pct,
                "reject_pct": reject_pct,
                "avg_inference_ms": avg_inf,
                "avg_plc_ms": avg_plc,
            }

    def reset_shift_stats(self) -> str:
        """Reset the shift OEE aggregation window to now."""
        now_iso = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE shift_meta SET shift_started_at = ? WHERE id = 1;",
                (now_iso,),
            )
            self._conn.commit()
        return now_iso

    def get_recent_defects(self, limit: int = 24) -> list[dict[str, Any]]:
        """Return recent defects ordered newest-first for the HMI Defect Gallery."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT
                    id, inspection_id, timestamp, sku, anomaly_score, severity,
                    image_filename, bbox_json, vlm_status, vlm_root_cause,
                    vlm_confidence, vlm_action
                FROM defects
                ORDER BY id DESC
                LIMIT ?;
                """,
                (int(limit),),
            )
            results: list[dict[str, Any]] = []
            for r in cur.fetchall():
                try:
                    bbox = json.loads(r["bbox_json"] or "[]")
                except json.JSONDecodeError:
                    bbox = []
                results.append(
                    {
                        "id": r["id"],
                        "inspection_id": r["inspection_id"],
                        "timestamp": r["timestamp"],
                        "sku": r["sku"],
                        "anomaly_score": round(float(r["anomaly_score"]), 4),
                        "severity": r["severity"],
                        "image_filename": r["image_filename"],
                        "image_url": f"/static/defects/{r['image_filename']}",
                        "bbox": bbox,
                        "vlm_status": r["vlm_status"],
                        "vlm_root_cause": r["vlm_root_cause"],
                        "vlm_confidence": round(float(r["vlm_confidence"] or 0.0), 3),
                        "vlm_action": r["vlm_action"],
                    }
                )
            return results

    def log_autonomous_event(
        self,
        *,
        event_type: str,
        severity: str,
        message: str,
        metrics: Optional[dict[str, Any]] = None,
    ) -> int:
        """Record an autonomous supervisor action (auto-calibration, drift recovery, SLA alert)."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO autonomous_events (timestamp, event_type, severity, message, metrics_json)
                VALUES (?, ?, ?, ?, ?);
                """,
                (
                    _utc_now_iso(),
                    event_type,
                    severity,
                    message,
                    json.dumps(metrics or {}),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_autonomous_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent autonomous decisions and self-healing actions."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT id, timestamp, event_type, severity, message, metrics_json
                FROM autonomous_events
                ORDER BY id DESC
                LIMIT ?;
                """,
                (int(limit),),
            )
            out: list[dict[str, Any]] = []
            for r in cur.fetchall():
                try:
                    metrics = json.loads(r["metrics_json"] or "{}")
                except json.JSONDecodeError:
                    metrics = {}
                out.append(
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "event_type": r["event_type"],
                        "severity": r["severity"],
                        "message": r["message"],
                        "metrics": metrics,
                    }
                )
            return out

    def log_rsi_generation(self, record: dict[str, Any]) -> int:
        """Persist an auditable RSI Champion-Challenger generation result."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO rsi_generations (
                    timestamp, generation, parent_version, challenger_version,
                    active_version, decision, champion_metrics_json,
                    challenger_metrics_json, mutation_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(record.get("timestamp", _utc_now_iso())),
                    int(record.get("generation", 0)),
                    str(record.get("parent_version", "")),
                    str(record.get("challenger_version", "")),
                    str(record.get("active_version", "")),
                    str(record.get("decision", "REJECTED")),
                    json.dumps(record.get("champion_metrics", {})),
                    json.dumps(record.get("challenger_metrics", {})),
                    json.dumps(record.get("mutation", {})),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_rsi_generations(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT id, timestamp, generation, parent_version, challenger_version,
                       active_version, decision, champion_metrics_json,
                       challenger_metrics_json, mutation_json
                FROM rsi_generations
                ORDER BY id DESC
                LIMIT ?;
                """,
                (int(limit),),
            )
            rows = []
            for r in cur.fetchall():
                rows.append(
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "generation": r["generation"],
                        "parent_version": r["parent_version"],
                        "challenger_version": r["challenger_version"],
                        "active_version": r["active_version"],
                        "decision": r["decision"],
                        "champion_metrics": json.loads(r["champion_metrics_json"] or "{}"),
                        "challenger_metrics": json.loads(r["challenger_metrics_json"] or "{}"),
                        "mutation": json.loads(r["mutation_json"] or "{}"),
                    }
                )
            return rows

    def close(self) -> None:
        with self._lock:
            self._conn.close()
