#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

TMP_DIR="$(mktemp -d -t vg_backup_restore_XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[Backup/Restore Gate] Backing up SQLite WAL DB and Hash-Chained Audit Log to ${TMP_DIR}..."

"${PYTHON_BIN}" - "${ROOT_DIR}" "${TMP_DIR}" <<'PY'
import shutil
import sqlite3
import sys
from pathlib import Path

root = Path(sys.argv[1])
tmp = Path(sys.argv[2])
sys.path.insert(0, str(root))

from backend.database import InspectionDatabase
from backend.security import HashChainedAuditLog

db_src = root / "data" / "visionguard.db"
audit_src = root / "data" / "agent_audit.jsonl"

# Ensure files exist cleanly before backup test
if not db_src.exists():
    tmp_db = InspectionDatabase(db_src)
    tmp_db.close()

if not audit_src.exists():
    tmp_audit = HashChainedAuditLog(audit_src)
    tmp_audit.append(event_type="INIT", actor="release_gate", action="BACKUP_SEED", status="OK")

# Online SQLite backup API (power-cycle safe even in WAL mode)
db_dst = tmp / "visionguard_restored.db"
src_conn = sqlite3.connect(str(db_src))
dst_conn = sqlite3.connect(str(db_dst))
with dst_conn:
    src_conn.backup(dst_conn)
src_conn.close()

# Verify SQLite PRAGMA integrity_check
integrity = dst_conn.execute("PRAGMA integrity_check;").fetchone()[0]
row_count = dst_conn.execute("SELECT COUNT(*) FROM inspections;").fetchone()[0]
dst_conn.close()
assert integrity == "ok", f"SQLite integrity check failed: {integrity}"

# Restore and verify SHA-256 hash-chained audit log
audit_dst = tmp / "agent_audit_restored.jsonl"
shutil.copy2(audit_src, audit_dst)
restored_audit = HashChainedAuditLog(audit_dst)
chain = restored_audit.verify_chain()
assert chain["valid"] is True, f"Audit chain invalid after restore: {chain}"

print(f"[PASS] SQLite PRAGMA integrity_check=ok ({row_count} inspection rows restored)")
print(f"[PASS] HashChainedAuditLog verify_chain=valid ({chain['entries']} entries verified)")
PY
