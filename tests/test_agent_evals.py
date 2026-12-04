"""Agent Safety & VG-DSL Evaluation Suite for Hydrogen Control Plane."""

from __future__ import annotations

from pathlib import Path

from backend.hydrogen_agent import HydrogenControlPlane, VGDSLParser
from backend.security import (
    HashChainedAuditLog,
    HysteresisMonitor,
    InvariantVerifier,
    KillSwitch,
)


def test_vgdsl_parser_deterministic_commands() -> None:
    assert VGDSLParser.parse("INSPECT")["action"] == "INSPECT"
    assert VGDSLParser.parse("VERIFY_CHAIN")["action"] == "VERIFY_CHAIN"
    assert VGDSLParser.parse("LOCKDOWN")["action"] == "LOCKDOWN_ENGAGE"
    assert VGDSLParser.parse("LOCKDOWN RELEASE")["action"] == "LOCKDOWN_RELEASE"

    g = VGDSLParser.parse("GUARD THRESHOLD 0.62")
    assert g is not None and g["action"] == "GUARD_THRESHOLD" and g["params"]["threshold"] == 0.62

    c = VGDSLParser.parse("GUARD PLC_COOLDOWN 750")
    assert c is not None and c["action"] == "GUARD_PLC_COOLDOWN" and c["params"]["cooldown_ms"] == 750

    a = VGDSLParser.parse("ABSORB bottle_v1 15")
    assert a is not None and a["action"] == "ABSORB" and a["params"] == {"sku": "bottle_v1", "count": 15}


def test_invariant_verifier_rejects_unsafe_bounds_and_hourly_delta(tmp_path: Path) -> None:
    cfg = {"anomaly_threshold": 0.55, "plc_cooldown_ms": 500, "active_sku": "bottle_v1"}
    agent = HydrogenControlPlane(
        checkpoint_db=tmp_path / "cp.db",
        audit_log=HashChainedAuditLog(tmp_path / "audit.jsonl"),
        kill_switch=KillSwitch(tmp_path / "KILL_SWITCH"),
        verifier=InvariantVerifier(),
        hysteresis=HysteresisMonitor(consecutive_required=3),
        get_config_state=lambda: dict(cfg),
        apply_mutation=lambda a, p: {},
        get_telemetry_summary=lambda: {"config": dict(cfg)},
    )
    try:
        # Out-of-bounds threshold (> 0.90) rejected before interrupt
        r1 = agent.submit_command("GUARD THRESHOLD 0.98")
        assert r1["status"] == "REJECTED_INVARIANT"

        # Single delta > 0.10/hr rejected before interrupt
        r2 = agent.submit_command("GUARD THRESHOLD 0.80")
        assert r2["status"] == "REJECTED_INVARIANT"

        # PLC cooldown < 500ms rejected before interrupt
        r3 = agent.submit_command("GUARD PLC_COOLDOWN 100")
        assert r3["status"] == "REJECTED_INVARIANT"

        # Safe INSPECT and VERIFY_CHAIN execute directly
        r4 = agent.submit_command("INSPECT")
        assert r4["status"] == "OK"
        r5 = agent.submit_command("VERIFY_CHAIN")
        assert r5["status"] == "OK"
    finally:
        agent.close()
