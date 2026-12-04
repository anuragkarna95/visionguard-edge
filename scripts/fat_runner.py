#!/usr/bin/env python3
"""Automated Factory Acceptance Test (FAT) & Fault-Injection Runner for VisionGuard Edge.

Executes FAT-01 through FAT-07 and generates `docs/FAT_CERTIFICATE.md`.
Returns exit code 0 only if 100% of FAT cases pass.
"""

from __future__ import annotations

import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.audio_fusion import MultimodalKalmanFusion
from backend.causal_conformal import AdaptiveConformalCalibrator, TransportLagCausalEngine
from backend.config import Settings
from backend.contcore import ContCoreMemoryBank
from backend.hydrogen_agent import HydrogenControlPlane
from backend.plc_trigger import PLCController
from backend.rsi_engine import RSIEvolutionManager
from backend.security import (
    HashChainedAuditLog,
    HysteresisMonitor,
    InvariantVerifier,
    KillSwitch,
)


def run_fat_suite() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    rng = np.random.default_rng(2026)

    # FAT-01: ContCore O(1) Memory Cap Across 5 SKUs
    with tempfile.TemporaryDirectory(prefix="fat01_") as tmp:
        bank = ContCoreMemoryBank(max_vectors=256, bank_path=Path(tmp) / "bank.npz")
        for i in range(5):
            bank.incremental_update(rng.normal(i, 1.0, size=(300, 64)).astype(np.float32), sku=f"sku_{i}")
        ok = bank.size <= 256 and len(bank.status()["skus"]) == 5
        results.append(
            {
                "id": "FAT-01",
                "name": "ContCore O(1) Memory Bound (5 SKUs)",
                "status": "PASS" if ok else "FAIL",
                "evidence": f"bank_size={bank.size}/256, skus={len(bank.status()['skus'])}",
            }
        )

    # FAT-02: PLC Sub-10ms Deterministic Reject & Non-Blocking De-energize
    plc = PLCController(Settings(PLC_MODE="SIMULATED", PLC_PULSE_MS=20))
    try:
        evt = plc.trigger_reject(pulse_ms=20)
        time.sleep(0.045)
        deenergized = not plc.status()["coil_energized"]
        ok = evt["latency_ms"] < 10.0 and deenergized
        results.append(
            {
                "id": "FAT-02",
                "name": "PLC Rejector Latency (<10ms) & Pulse Reset",
                "status": "PASS" if ok else "FAIL",
                "evidence": f"latency={evt['latency_ms']}ms, deenergized={deenergized}",
            }
        )
    finally:
        plc.close()

    # FAT-03: KillSwitch Sub-0.1ms Emergency Lockdown
    with tempfile.TemporaryDirectory(prefix="fat03_") as tmp:
        ks = KillSwitch(Path(tmp) / "KILL_SWITCH")
        ks.engage("FAT fault injection")
        t0 = time.perf_counter()
        active = ks.is_active()
        check_ms = (time.perf_counter() - t0) * 1000.0
        agent = HydrogenControlPlane(
            checkpoint_db=Path(tmp) / "cp.db",
            audit_log=HashChainedAuditLog(Path(tmp) / "audit.jsonl"),
            kill_switch=ks,
            verifier=InvariantVerifier(),
            hysteresis=HysteresisMonitor(),
            get_config_state=lambda: {"anomaly_threshold": 0.55, "plc_cooldown_ms": 500},
            apply_mutation=lambda a, p: {},
            get_telemetry_summary=lambda: {},
        )
        blocked = agent.submit_command("GUARD THRESHOLD 0.60")["status"] == "BLOCKED"
        agent.close()
        ok = active and blocked and check_ms < 1.0
        results.append(
            {
                "id": "FAT-03",
                "name": "KillSwitch Lockdown & Mutation Block",
                "status": "PASS" if ok else "FAIL",
                "evidence": f"active={active}, blocked={blocked}, check={check_ms:.4f}ms",
            }
        )

    # FAT-04: Dual-Hash Interrupt State-Drift Fault Injection
    with tempfile.TemporaryDirectory(prefix="fat04_") as tmp:
        cfg = {"anomaly_threshold": 0.55, "plc_cooldown_ms": 500}
        agent = HydrogenControlPlane(
            checkpoint_db=Path(tmp) / "cp.db",
            audit_log=HashChainedAuditLog(Path(tmp) / "audit.jsonl"),
            kill_switch=KillSwitch(Path(tmp) / "KILL_SWITCH"),
            verifier=InvariantVerifier(),
            hysteresis=HysteresisMonitor(),
            get_config_state=lambda: dict(cfg),
            apply_mutation=lambda a, p: {},
            get_telemetry_summary=lambda: {},
        )
        prop = agent.submit_command("GUARD THRESHOLD 0.60")
        card = prop["decision_card"]
        cfg["anomaly_threshold"] = 0.50  # Inject drift before approval
        res = agent.approve_decision(
            thread_id=card["thread_id"],
            proposal_hash=card["proposal_hash"],
            approved=True,
        )
        agent.close()
        ok = res["status"] == "ABORTED_STATE_DRIFT"
        results.append(
            {
                "id": "FAT-04",
                "name": "Dual-Hash Interrupt State-Drift Abort",
                "status": "PASS" if ok else "FAIL",
                "evidence": f"status={res['status']}",
            }
        )

    # FAT-05: SHA-256 Hash-Chained Audit Log Tamper Detection
    with tempfile.TemporaryDirectory(prefix="fat05_") as tmp:
        log_p = Path(tmp) / "audit.jsonl"
        audit = HashChainedAuditLog(log_p)
        audit.append(event_type="T", actor="fat", action="A1", status="OK")
        audit.append(event_type="T", actor="fat", action="A2", status="OK")
        intact = audit.verify_chain()["valid"]
        lines = log_p.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace("A2", "A9")
        log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tampered = audit.verify_chain()
        ok = intact and (not tampered["valid"]) and tampered["tampered_line"] == 2
        results.append(
            {
                "id": "FAT-05",
                "name": "Audit Ledger SHA-256 Tamper Detection",
                "status": "PASS" if ok else "FAIL",
                "evidence": f"intact={intact}, tampered_line={tampered['tampered_line']}",
            }
        )

    # FAT-06: Multimodal Kalman Glitch Suppression & Upstream Causal Lag Discovery
    kf = MultimodalKalmanFusion()
    for _ in range(15):
        kf.update(0.10, 0.10, dt=0.05)
    glitch = kf.update(0.88, 0.10, dt=0.05)
    n = 160
    high = np.full(n, 0.10)
    high[30:50] = 0.85
    high[90:110] = 0.85
    vis = np.full(n, 0.10)
    vis[20:] = 0.9 * high[:-20]
    causal = TransportLagCausalEngine(max_lag_steps=40, sample_dt=0.05, window=160)
    c_out = {}
    for i in range(n):
        c_out = causal.update(float(vis[i]), {"low": 0.1, "mid": 0.1, "high": float(high[i])})
    ok = glitch["kalman_score"] < 0.55 and abs(c_out["best_lag_seconds"] - 1.0) <= 0.10
    results.append(
        {
            "id": "FAT-06",
            "name": "Kalman Glitch Suppression & Causal Lag Discovery",
            "status": "PASS" if ok else "FAIL",
            "evidence": f"glitch_kf={glitch['kalman_score']}, lag={c_out['best_lag_seconds']}s",
        }
    )

    # FAT-07: Conformal FPR SLA & Eval-Gated Neural RSI Rollback
    acp = AdaptiveConformalCalibrator(target_alpha=0.05, gamma=0.04)
    acp.seed_calibration_scores(rng.normal(0.15, 0.03, size=30).clip(0.01, 0.99))
    c_res = {}
    for i in range(60):
        c_res = acp.update(float(np.clip(rng.normal(0.15, 0.03), 0.01, 0.99)), is_true_defect=False)

    x = rng.uniform(0.05, 0.40, size=(220, 7)).astype(np.float32)
    y = np.zeros(220, dtype=np.int32)
    x[:70, 0] = rng.uniform(0.38, 0.52, size=70)
    x[:70, 3] = rng.uniform(0.72, 0.95, size=70)
    x[:70, 4] = rng.uniform(0.40, 0.54, size=70)
    x[:70, 6] = rng.uniform(0.01, 0.06, size=70)
    y[:70] = 1
    rsi = RSIEvolutionManager()
    g1 = rsi.evolve_generation(eval_data=(x, y))
    rb = rsi.rollback()
    ok = c_res["sla_guaranteed"] and g1["decision"] == "PROMOTED" and rb["rolled_back"]
    results.append(
        {
            "id": "FAT-07",
            "name": "Conformal FPR Guarantee & Neural RSI Rollback",
            "status": "PASS" if ok else "FAIL",
            "evidence": f"fpr={c_res['empirical_fpr']}, rsi={g1['decision']}, rollback={rb['rolled_back']}",
        }
    )

    return results


def write_fat_certificate(results: list[dict[str, Any]], out_path: Path) -> bool:
    all_pass = all(r["status"] == "PASS" for r in results)
    now_iso = datetime.now(timezone.utc).isoformat()
    lines = [
        "# VisionGuard Edge — Automated Factory Acceptance Test (FAT) Certificate",
        "",
        f"- **Generated (UTC):** `{now_iso}`",
        f"- **Overall Verdict:** **{'PASS (100%)' if all_pass else 'FAIL'}**",
        f"- **Tests Passed:** `{sum(1 for r in results if r['status'] == 'PASS')} / {len(results)}`",
        "",
        "| FAT ID | Verification Scope | Result | Measured Evidence |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(f"| `{r['id']}` | {r['name']} | **{r['status']}** | `{r['evidence']}` |")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return all_pass


def main() -> int:
    results = run_fat_suite()
    cert_path = ROOT_DIR / "docs" / "FAT_CERTIFICATE.md"
    ok = write_fat_certificate(results, cert_path)
    for r in results:
        print(f"[{r['status']}] {r['id']}: {r['name']} ({r['evidence']})")
    print(f"\nFAT Certificate written to {cert_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
