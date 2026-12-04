"""Hydrogen Control Plane — OpenAI-Compatible LangGraph Agent with VG-DSL & Dual-Hash Interrupts.

Supports ANY OpenAI-compatible LLM endpoint (Gemini, Ollama, OpenRouter, vLLM, OpenAI)
via `ChatOpenAI(base_url, api_key, model)`, deterministic VG-DSL commands, SQLite-backed
LangGraph `StateGraph` (`SqliteSaver`), Dual-Hash `interrupt()` approval cards, and
full 4-control verification (`InvariantVerifier`, `HashChainedAuditLog`, `KillSwitch`, `HysteresisMonitor`).
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from backend.security import (
    HashChainedAuditLog,
    HysteresisMonitor,
    InvariantVerifier,
    KillSwitch,
    canonical_json,
    compute_config_hash,
    sha256_hex,
)

logger = logging.getLogger("visionguard.hydrogen")


class AgentGraphState(TypedDict, total=False):
    thread_id: str
    raw_command: str
    action: str
    params: dict[str, Any]
    proposal_hash: str
    config_hash_at_proposal: str
    decision_card: dict[str, Any]
    approval: dict[str, Any]
    execution_result: dict[str, Any]
    status: str
    error: str


def compute_proposal_hash(
    *,
    thread_id: str,
    action: str,
    params: dict[str, Any],
    current_config_hash: str,
) -> str:
    payload = {
        "thread_id": thread_id,
        "action": action,
        "params": params,
        "current_config_hash": current_config_hash,
    }
    return sha256_hex(canonical_json(payload))


class VGDSLParser:
    """Deterministic parser for VG-DSL: INSPECT, GUARD, ABSORB, VERIFY_CHAIN, LOCKDOWN."""

    @staticmethod
    def parse(text: str) -> Optional[dict[str, Any]]:
        cleaned = text.strip()
        if not cleaned:
            return None
        upper = cleaned.upper()

        if upper == "INSPECT" or upper.startswith("INSPECT "):
            return {"verb": "INSPECT", "action": "INSPECT", "params": {}, "mutating": False}

        if upper == "VERIFY_CHAIN" or upper.startswith("VERIFY_CHAIN "):
            return {"verb": "VERIFY_CHAIN", "action": "VERIFY_CHAIN", "params": {}, "mutating": False}

        if upper == "LOCKDOWN" or upper.startswith("LOCKDOWN "):
            parts = cleaned.split(maxsplit=1)
            arg = parts[1].strip() if len(parts) > 1 else ""
            if arg.upper() in {"RELEASE", "OFF", "UNLOCK"}:
                return {"verb": "LOCKDOWN", "action": "LOCKDOWN_RELEASE", "params": {}, "mutating": False}
            return {
                "verb": "LOCKDOWN",
                "action": "LOCKDOWN_ENGAGE",
                "params": {"reason": arg or "VG-DSL LOCKDOWN command"},
                "mutating": False,
            }

        # GUARD THRESHOLD 0.60 | GUARD 0.60 | GUARD PLC_COOLDOWN 600
        m_thresh = re.match(
            r"^GUARD(?:\s+THRESHOLD)?\s+([0-9]*\.?[0-9]+)$",
            cleaned,
            re.IGNORECASE,
        )
        if m_thresh:
            return {
                "verb": "GUARD",
                "action": "GUARD_THRESHOLD",
                "params": {"threshold": round(float(m_thresh.group(1)), 4)},
                "mutating": True,
            }

        m_cd = re.match(
            r"^GUARD\s+PLC_COOLDOWN\s+(\d+)$",
            cleaned,
            re.IGNORECASE,
        )
        if m_cd:
            return {
                "verb": "GUARD",
                "action": "GUARD_PLC_COOLDOWN",
                "params": {"cooldown_ms": int(m_cd.group(1))},
                "mutating": True,
            }

        # ABSORB [sku] [count]
        m_abs = re.match(
            r"^ABSORB(?:\s+([A-Za-z0-9_\-]+))?(?:\s+(\d+))?$",
            cleaned,
            re.IGNORECASE,
        )
        if m_abs:
            sku = m_abs.group(1) or "default_sku"
            count = int(m_abs.group(2)) if m_abs.group(2) else 10
            return {
                "verb": "ABSORB",
                "action": "ABSORB",
                "params": {"sku": sku, "count": count},
                "mutating": True,
            }

        return None


class HydrogenControlPlane:
    """Double-Hard LangGraph + VG-DSL + OpenAI-compatible control plane."""

    def __init__(
        self,
        *,
        checkpoint_db: Path,
        audit_log: HashChainedAuditLog,
        kill_switch: KillSwitch,
        verifier: InvariantVerifier,
        hysteresis: HysteresisMonitor,
        get_config_state: Callable[[], dict[str, Any]],
        apply_mutation: Callable[[str, dict[str, Any]], dict[str, Any]],
        get_telemetry_summary: Callable[[], dict[str, Any]],
        llm_base_url: str = "",
        llm_api_key: str = "",
        llm_model: str = "gemini-2.5-flash",
    ) -> None:
        self.checkpoint_db = Path(checkpoint_db)
        self.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        self.audit = audit_log
        self.kill_switch = kill_switch
        self.verifier = verifier
        self.hysteresis = hysteresis
        self._get_config_state = get_config_state
        self._apply_mutation = apply_mutation
        self._get_telemetry = get_telemetry_summary

        self.llm_base_url = llm_base_url
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model

        self._lock = threading.RLock()
        self._pending_cards: dict[str, dict[str, Any]] = {}

        self._cp_conn = sqlite3.connect(str(self.checkpoint_db), check_same_thread=False)
        self._checkpointer = SqliteSaver(self._cp_conn)
        self._graph = self._build_graph()

    def configure_llm(self, *, base_url: str, api_key: str, model: str) -> dict[str, Any]:
        with self._lock:
            self.llm_base_url = base_url.strip()
            self.llm_api_key = api_key.strip()
            self.llm_model = model.strip() or self.llm_model
        self.audit.append(
            event_type="CONFIG",
            actor="operator",
            action="CONFIGURE_LLM",
            status="APPLIED",
            payload={"base_url": self.llm_base_url, "model": self.llm_model},
        )
        return self.llm_status()

    def llm_status(self) -> dict[str, Any]:
        return {
            "base_url": self.llm_base_url,
            "model": self.llm_model,
            "api_key_configured": bool(self.llm_api_key),
        }

    def _get_chat_llm(self) -> Any:
        if not self.llm_api_key:
            return None
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "api_key": self.llm_api_key,
            "model": self.llm_model,
            "temperature": 0.1,
            "timeout": 12.0,
        }
        if self.llm_base_url:
            kwargs["base_url"] = self.llm_base_url
        return ChatOpenAI(**kwargs)

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentGraphState)

        def propose_node(state: AgentGraphState) -> dict[str, Any]:
            if self.kill_switch.is_active():
                self.audit.append(
                    event_type="SECURITY",
                    actor="hydrogen_agent",
                    action=state["action"],
                    status="BLOCKED_KILL_SWITCH",
                    payload=state.get("params", {}),
                )
                return {
                    "status": "BLOCKED",
                    "error": "KillSwitch is ACTIVE. All agent mutations are blocked.",
                }

            current_cfg = self._get_config_state()
            cfg_hash = compute_config_hash(current_cfg)
            ok, violations = self.verifier.verify_pre(
                action=state["action"],
                params=state.get("params", {}),
                current_state=current_cfg,
            )
            if not ok:
                self.audit.append(
                    event_type="INVARIANT",
                    actor="hydrogen_agent",
                    action=state["action"],
                    status="REJECTED_PRE_INVARIANT",
                    payload={"params": state.get("params", {}), "violations": violations},
                )
                return {
                    "status": "REJECTED_INVARIANT",
                    "error": "; ".join(violations),
                }

            prop_hash = compute_proposal_hash(
                thread_id=state["thread_id"],
                action=state["action"],
                params=state.get("params", {}),
                current_config_hash=cfg_hash,
            )

            diff: dict[str, Any] = {}
            risk = "MEDIUM"
            summary = f"Proposed {state['action']}"
            if state["action"] == "GUARD_THRESHOLD":
                old_t = current_cfg.get("anomaly_threshold")
                new_t = state["params"]["threshold"]
                diff = {"anomaly_threshold": {"before": old_t, "after": new_t}}
                risk = "HIGH" if abs(float(new_t) - float(old_t)) >= 0.07 else "MEDIUM"
                summary = f"Adjust anomaly threshold {old_t} -> {new_t}"
            elif state["action"] == "GUARD_PLC_COOLDOWN":
                old_c = current_cfg.get("plc_cooldown_ms")
                new_c = state["params"]["cooldown_ms"]
                diff = {"plc_cooldown_ms": {"before": old_c, "after": new_c}}
                risk = "MEDIUM"
                summary = f"Set PLC cooldown {old_c}ms -> {new_c}ms"
            elif state["action"] == "ABSORB":
                diff = {
                    "contcore_absorb": {
                        "sku": state["params"]["sku"],
                        "frames": state["params"]["count"],
                    }
                }
                risk = "LOW"
                summary = f"Incrementally absorb {state['params']['count']} normal frames into ContCore for SKU '{state['params']['sku']}'"

            card = {
                "thread_id": state["thread_id"],
                "proposal_hash": prop_hash,
                "config_hash_at_proposal": cfg_hash,
                "action": state["action"],
                "params": state.get("params", {}),
                "diff": diff,
                "risk_level": risk,
                "summary": summary,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "status": "AWAITING_APPROVAL",
            }
            self.audit.append(
                event_type="PROPOSAL",
                actor="hydrogen_agent",
                action=state["action"],
                status="AWAITING_APPROVAL",
                payload={"thread_id": state["thread_id"], "proposal_hash": prop_hash, "diff": diff},
            )
            return {
                "proposal_hash": prop_hash,
                "config_hash_at_proposal": cfg_hash,
                "decision_card": card,
                "status": "AWAITING_APPROVAL",
            }

        def route_after_propose(state: AgentGraphState) -> str:
            if state.get("status") != "AWAITING_APPROVAL":
                return END
            return "approval_gate"

        def approval_gate_node(state: AgentGraphState) -> dict[str, Any]:
            # LangGraph native interrupt pauses graph execution and emits DecisionCard
            human_decision = interrupt(state["decision_card"])
            return {"approval": human_decision}

        def execute_node(state: AgentGraphState) -> dict[str, Any]:
            approval = state.get("approval", {})
            approved = bool(approval.get("approved", False))
            operator = str(approval.get("operator", "operator"))

            if not approved:
                self.audit.append(
                    event_type="APPROVAL",
                    actor=operator,
                    action=state["action"],
                    status="DENIED",
                    payload={"thread_id": state["thread_id"], "proposal_hash": state["proposal_hash"]},
                )
                return {"status": "DENIED", "execution_result": {"executed": False, "reason": "Denied by operator"}}

            # 1. Re-check KillSwitch (<0.1ms)
            if self.kill_switch.is_active():
                self.audit.append(
                    event_type="SECURITY",
                    actor=operator,
                    action=state["action"],
                    status="ABORTED_KILL_SWITCH",
                    payload={"thread_id": state["thread_id"]},
                )
                return {
                    "status": "ABORTED_KILL_SWITCH",
                    "error": "KillSwitch engaged before approval execution.",
                    "execution_result": {"executed": False, "reason": "KillSwitch active"},
                }

            # 2. Dual-Hash verification: re-compute current_config_hash & proposal_hash
            live_cfg = self._get_config_state()
            live_cfg_hash = compute_config_hash(live_cfg)
            expected_prop_hash = compute_proposal_hash(
                thread_id=state["thread_id"],
                action=state["action"],
                params=state.get("params", {}),
                current_config_hash=live_cfg_hash,
            )
            supplied_hash = str(approval.get("proposal_hash", state["proposal_hash"]))

            if live_cfg_hash != state["config_hash_at_proposal"] or supplied_hash != expected_prop_hash:
                self.audit.append(
                    event_type="SECURITY",
                    actor=operator,
                    action=state["action"],
                    status="ABORTED_STATE_DRIFT",
                    payload={
                        "thread_id": state["thread_id"],
                        "expected_config_hash": state["config_hash_at_proposal"],
                        "live_config_hash": live_cfg_hash,
                    },
                )
                return {
                    "status": "ABORTED_STATE_DRIFT",
                    "error": "Configuration state drifted between proposal and approval; mutation aborted.",
                    "execution_result": {"executed": False, "reason": "Dual-Hash state drift detected"},
                }

            # 3. Re-verify InvariantVerifier pre-execution
            ok_pre, pre_v = self.verifier.verify_pre(
                action=state["action"],
                params=state.get("params", {}),
                current_state=live_cfg,
            )
            if not ok_pre:
                return {
                    "status": "ABORTED_INVARIANT",
                    "error": "; ".join(pre_v),
                    "execution_result": {"executed": False, "violations": pre_v},
                }

            # 4. Execute mutation & verify post-invariants
            prev_cfg = dict(live_cfg)
            exec_res = self._apply_mutation(state["action"], state.get("params", {}))
            post_cfg = self._get_config_state()
            ok_post, post_v = self.verifier.verify_post(
                action=state["action"],
                previous_state=prev_cfg,
                new_state=post_cfg,
            )
            final_status = "EXECUTED" if ok_post else "POST_INVARIANT_WARNING"
            self.audit.append(
                event_type="EXECUTION",
                actor=operator,
                action=state["action"],
                status=final_status,
                payload={
                    "thread_id": state["thread_id"],
                    "proposal_hash": state["proposal_hash"],
                    "result": exec_res,
                    "post_violations": post_v,
                },
            )
            return {
                "status": final_status,
                "execution_result": {"executed": True, "result": exec_res, "post_violations": post_v},
            }

        builder.add_node("propose", propose_node)
        builder.add_node("approval_gate", approval_gate_node)
        builder.add_node("execute", execute_node)
        builder.add_edge(START, "propose")
        builder.add_conditional_edges("propose", route_after_propose)
        builder.add_edge("approval_gate", "execute")
        builder.add_edge("execute", END)
        return builder.compile(checkpointer=self._checkpointer)

    def submit_command(self, command_text: str, actor: str = "operator") -> dict[str, Any]:
        """Parse VG-DSL (or fall back to OpenAI-compatible ChatOpenAI) and execute/propose."""
        parsed = VGDSLParser.parse(command_text)

        # Direct safe / read-only VG-DSL verbs
        if parsed is not None and not parsed["mutating"]:
            action = parsed["action"]
            if action == "INSPECT":
                telemetry = self._get_telemetry()
                self.audit.append(
                    event_type="DSL_READ",
                    actor=actor,
                    action="INSPECT",
                    status="OK",
                )
                return {
                    "mode": "VG-DSL",
                    "action": "INSPECT",
                    "status": "OK",
                    "message": "Live telemetry snapshot retrieved.",
                    "data": telemetry,
                }

            if action == "VERIFY_CHAIN":
                chain = self.audit.verify_chain()
                return {
                    "mode": "VG-DSL",
                    "action": "VERIFY_CHAIN",
                    "status": "OK" if chain["valid"] else "TAMPERED",
                    "message": (
                        f"Audit chain verified ({chain['entries']} entries, intact)."
                        if chain["valid"]
                        else f"Audit tamper detected at line {chain['tampered_line']}!"
                    ),
                    "data": chain,
                }

            if action == "LOCKDOWN_ENGAGE":
                ks = self.kill_switch.engage(parsed["params"]["reason"])
                self.audit.append(
                    event_type="SECURITY",
                    actor=actor,
                    action="LOCKDOWN_ENGAGE",
                    status="ENGAGED",
                    payload=ks,
                )
                return {
                    "mode": "VG-DSL",
                    "action": "LOCKDOWN_ENGAGE",
                    "status": "LOCKED",
                    "message": "KillSwitch ENGAGED. All autonomous & agent mutations are blocked.",
                    "data": ks,
                }

            if action == "LOCKDOWN_RELEASE":
                ks = self.kill_switch.release(operator=actor)
                self.audit.append(
                    event_type="SECURITY",
                    actor=actor,
                    action="LOCKDOWN_RELEASE",
                    status="RELEASED",
                    payload=ks,
                )
                return {
                    "mode": "VG-DSL",
                    "action": "LOCKDOWN_RELEASE",
                    "status": "RELEASED",
                    "message": "KillSwitch released.",
                    "data": ks,
                }

        # Mutating VG-DSL verb -> route through LangGraph Dual-Hash interrupt()
        if parsed is not None and parsed["mutating"]:
            return self._propose_via_graph(
                raw_command=command_text,
                action=parsed["action"],
                params=parsed["params"],
            )

        # Free-form natural language -> use OpenAI-compatible ChatOpenAI if configured, else grounded reply
        telemetry = self._get_telemetry()
        llm = self._get_chat_llm()
        if llm is not None:
            try:
                prompt = (
                    "You are Hydrogen, the VisionGuard Edge Industrial AI Commander. "
                    "Answer concisely using ONLY this live JSON telemetry. If the user wants a "
                    "configuration change, tell them the exact VG-DSL command "
                    "(GUARD THRESHOLD <val>, GUARD PLC_COOLDOWN <ms>, ABSORB <sku> <n>, LOCKDOWN, VERIFY_CHAIN).\n\n"
                    f"TELEMETRY: {canonical_json(telemetry)}\nUSER: {command_text}"
                )
                resp = llm.invoke(prompt)
                reply = str(getattr(resp, "content", resp))
                return {
                    "mode": "LLM",
                    "model": self.llm_model,
                    "status": "OK",
                    "message": reply,
                    "data": {"llm": self.llm_status()},
                }
            except Exception as exc:
                logger.warning("ChatOpenAI call failed: %s", exc)
                return {
                    "mode": "LLM_FALLBACK",
                    "status": "ERROR",
                    "message": f"LLM endpoint error ({exc}). Use VG-DSL commands: INSPECT, GUARD THRESHOLD 0.60, ABSORB default_sku 10, VERIFY_CHAIN, LOCKDOWN.",
                }

        return {
            "mode": "VG-DSL_HELP",
            "status": "OK",
            "message": (
                "No LLM API key configured (set in Settings Drawer). Supported deterministic VG-DSL commands: "
                "INSPECT | GUARD THRESHOLD <0.15-0.90> | GUARD PLC_COOLDOWN <ms> | ABSORB <sku> <n> | VERIFY_CHAIN | LOCKDOWN"
            ),
            "data": telemetry,
        }

    def _propose_via_graph(
        self,
        *,
        raw_command: str,
        action: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        thread_id = f"vg-{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": thread_id}}
        init_state: AgentGraphState = {
            "thread_id": thread_id,
            "raw_command": raw_command,
            "action": action,
            "params": params,
        }
        with self._lock:
            result = self._graph.invoke(init_state, config=config)

        if "__interrupt__" in result and result["__interrupt__"]:
            intr = result["__interrupt__"][0]
            card = dict(getattr(intr, "value", intr))
            with self._lock:
                self._pending_cards[thread_id] = card
            return {
                "mode": "LANGGRAPH_INTERRUPT",
                "status": "AWAITING_APPROVAL",
                "thread_id": thread_id,
                "decision_card": card,
                "message": f"Approval required: {card.get('summary', action)}",
            }

        return {
            "mode": "LANGGRAPH",
            "status": result.get("status", "REJECTED"),
            "thread_id": thread_id,
            "error": result.get("error"),
            "message": result.get("error") or result.get("status", "Rejected"),
        }

    def approve_decision(
        self,
        *,
        thread_id: str,
        proposal_hash: str,
        approved: bool = True,
        operator: str = "operator",
    ) -> dict[str, Any]:
        """Resume interrupted LangGraph thread with Dual-Hash drift verification."""
        config = {"configurable": {"thread_id": thread_id}}
        with self._lock:
            result = self._graph.invoke(
                Command(
                    resume={
                        "approved": approved,
                        "proposal_hash": proposal_hash,
                        "operator": operator,
                    }
                ),
                config=config,
            )
            self._pending_cards.pop(thread_id, None)

        return {
            "thread_id": thread_id,
            "status": result.get("status", "UNKNOWN"),
            "error": result.get("error"),
            "execution_result": result.get("execution_result", {}),
        }

    def pending_decisions(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._pending_cards.values())

    def close(self) -> None:
        try:
            self._cp_conn.close()
        except Exception:
            pass
