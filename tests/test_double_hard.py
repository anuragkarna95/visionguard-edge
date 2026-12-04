"""Double-Hard 4-Control & ContCore Verification Suite for VisionGuard Edge."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.contcore import ContCoreMemoryBank
from backend.hydrogen_agent import HydrogenControlPlane
from backend.security import (
    HashChainedAuditLog,
    HysteresisMonitor,
    InvariantVerifier,
    KillSwitch,
)


def test_contcore_stays_bounded_across_five_sequential_skus(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    bank_path = tmp_path / "contcore_bank.npz"
    bank = ContCoreMemoryBank(max_vectors=256, bank_path=bank_path)

    for i in range(5):
        sku = f"sku_{i + 1}"
        # Each SKU adds 400 random 64-D embeddings -> 2000 total raw vectors
        embs = rng.normal(loc=float(i) * 0.4, scale=1.0, size=(400, 64)).astype(np.float32)
        res = bank.incremental_update(embs, sku=sku)
        assert bank.size <= 256
        assert res["bank_size"] <= 256

    assert bank.size == 256
    assert len(bank.status()["skus"]) == 5
    assert bank_path.exists()

    # Verify reload from .npz preserves bounded size & SKUs
    reloaded = ContCoreMemoryBank(max_vectors=256, bank_path=bank_path)
    assert reloaded.size == 256
    assert len(reloaded.status()["skus"]) == 5


def test_dual_hash_interrupt_aborts_on_config_state_drift(tmp_path: Path) -> None:
    cfg = {"anomaly_threshold": 0.55, "plc_cooldown_ms": 500, "active_sku": "default_sku"}
    audit = HashChainedAuditLog(tmp_path / "audit.jsonl")
    ks = KillSwitch(tmp_path / "KILL_SWITCH")
    verifier = InvariantVerifier()
    hyst = HysteresisMonitor(consecutive_required=3)

    applied: list[dict] = []

    def _apply(action: str, params: dict) -> dict:
        applied.append({"action": action, "params": params})
        if action == "GUARD_THRESHOLD":
            cfg["anomaly_threshold"] = params["threshold"]
        return dict(cfg)

    agent = HydrogenControlPlane(
        checkpoint_db=tmp_path / "cp.db",
        audit_log=audit,
        kill_switch=ks,
        verifier=verifier,
        hysteresis=hyst,
        get_config_state=lambda: dict(cfg),
        apply_mutation=_apply,
        get_telemetry_summary=lambda: {"config": dict(cfg)},
    )
    try:
        prop = agent.submit_command("GUARD THRESHOLD 0.60")
        assert prop["status"] == "AWAITING_APPROVAL"
        card = prop["decision_card"]
        assert card["proposal_hash"]

        # Simulate out-of-band state drift BEFORE operator approves!
        cfg["anomaly_threshold"] = 0.52

        res = agent.approve_decision(
            thread_id=card["thread_id"],
            proposal_hash=card["proposal_hash"],
            approved=True,
            operator="qa_lead",
        )
        assert res["status"] == "ABORTED_STATE_DRIFT"
        assert len(applied) == 0
    finally:
        agent.close()


def test_hash_chained_audit_log_detects_tampering(tmp_path: Path) -> None:
    log_file = tmp_path / "agent_audit.jsonl"
    audit = HashChainedAuditLog(log_file)
    audit.append(event_type="PROPOSAL", actor="agent", action="GUARD_THRESHOLD", status="AWAITING_APPROVAL", payload={"v": 0.58})
    audit.append(event_type="EXECUTION", actor="operator", action="GUARD_THRESHOLD", status="EXECUTED", payload={"v": 0.58})
    audit.append(event_type="DSL_READ", actor="operator", action="INSPECT", status="OK")

    assert audit.verify_chain()["valid"] is True
    assert audit.verify_chain()["entries"] == 3

    # Tamper with line 2 in place
    lines = log_file.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace("0.58", "0.99")
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    check = audit.verify_chain()
    assert check["valid"] is False
    assert check["tampered_line"] == 2


def test_kill_switch_blocks_all_agent_mutations_immediately(tmp_path: Path) -> None:
    cfg = {"anomaly_threshold": 0.55, "plc_cooldown_ms": 500, "active_sku": "default_sku"}
    audit = HashChainedAuditLog(tmp_path / "audit.jsonl")
    ks = KillSwitch(tmp_path / "KILL_SWITCH")
    verifier = InvariantVerifier()
    hyst = HysteresisMonitor(consecutive_required=3)

    ks.engage("Emergency floor stop")
    assert ks.is_active() is True

    agent = HydrogenControlPlane(
        checkpoint_db=tmp_path / "cp.db",
        audit_log=audit,
        kill_switch=ks,
        verifier=verifier,
        hysteresis=hyst,
        get_config_state=lambda: dict(cfg),
        apply_mutation=lambda a, p: {},
        get_telemetry_summary=lambda: {"config": dict(cfg)},
    )
    try:
        res = agent.submit_command("GUARD THRESHOLD 0.60")
        assert res["status"] == "BLOCKED"
        assert "KillSwitch" in (res.get("error") or "")

        # Verify Hysteresis requires 3 consecutive breaching windows
        assert hyst.observe(reject_rate=0.40, drift_index=0.20)["should_wake"] is False
        assert hyst.observe(reject_rate=0.40, drift_index=0.20)["should_wake"] is False
        assert hyst.observe(reject_rate=0.40, drift_index=0.20)["should_wake"] is True
    finally:
        agent.close()
