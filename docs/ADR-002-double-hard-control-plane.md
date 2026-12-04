# ADR-002: Double-Hard 4-Control LangGraph Plane with VG-DSL

- **Status:** Accepted
- **Decision:** Route all agent mutations through a SQLite-checkpointed LangGraph `StateGraph` protected by 4 pure-Python controls: `InvariantVerifier`, `HashChainedAuditLog` (SHA-256 JSONL), `<0.1ms` `KillSwitch`, and 3-window `HysteresisMonitor`, plus Dual-Hash `interrupt()` state-drift verification.
- **Consequences:** Zero silent config drift, tamper-evident compliance audit trail, and model-agnostic OpenAI-compatible LLM support.
