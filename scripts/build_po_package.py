#!/usr/bin/env python3
"""Strict, Zero-Bypass Purchase Order (PO) Deliverable Packager for VisionGuard Edge.

Executes 5 sequential hard gates and ABORTS immediately (non-zero exit, no bundle)
if any gate fails:
  1. Code & Security Hygiene Gate (ruff + secret scan + OPERATION_MODE == "SHADOW")
  2. Double-Hard Test Suite Gate (pytest -v --junitxml=data/po_pytest.xml)
  3. Automated FAT & Fault-Injection Gate (fat_runner.py -> FAT-01..FAT-07 100% PASS)
  4. Backup & Power-Cycle Restore Gate (backup_restore_test.sh)
  5. Cryptographic Bundle & Handover Dossier Generation (releases/<PO_NUMBER>/)
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"sk-[A-Za-z0-9]{24,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
]


def _python_bin() -> str:
    venv_py = ROOT_DIR / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.exists() else sys.executable


def _ruff_bin() -> str:
    venv_ruff = ROOT_DIR / ".venv" / "bin" / "ruff"
    return str(venv_ruff) if venv_ruff.exists() else "ruff"


def _pytest_bin() -> str:
    venv_pt = ROOT_DIR / ".venv" / "bin" / "pytest"
    return str(venv_pt) if venv_pt.exists() else "pytest"


def _run_cmd(cmd: list[str], label: str) -> subprocess.CompletedProcess[str]:
    print(f"\n>>> [{label}] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), text=True, capture_output=True)
    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} FAILED with exit code {proc.returncode}")
    return proc


def gate_1_hygiene_and_security() -> None:
    """Gate 1: ruff check + zero hardcoded secrets + OPERATION_MODE defaults to SHADOW."""
    _run_cmd([_ruff_bin(), "check", "backend", "tests", "scripts"], "GATE 1: RUFF")

    # Secret scan across backend/ and frontend-app/src/
    scan_roots = [ROOT_DIR / "backend", ROOT_DIR / "frontend-app" / "src"]
    findings: list[str] = []
    for base in scan_roots:
        if not base.exists():
            continue
        for file_path in base.rglob("*"):
            if not file_path.is_file() or file_path.suffix not in {".py", ".js", ".jsx", ".ts", ".tsx", ".css"}:
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    findings.append(f"Potential hardcoded secret in {file_path.relative_to(ROOT_DIR)}")
    if findings:
        raise RuntimeError("GATE 1 FAILED (Secret scan): " + "; ".join(findings))

    # Verify OPERATION_MODE defaults to SHADOW
    sys.path.insert(0, str(ROOT_DIR))
    from backend.config import Settings

    default_mode = Settings.model_fields["OPERATION_MODE"].default
    if default_mode != "SHADOW":
        raise RuntimeError(f"GATE 1 FAILED: OPERATION_MODE default is '{default_mode}', expected 'SHADOW'.")
    print("[PASS] GATE 1: Ruff clean, zero hardcoded secrets, OPERATION_MODE default == 'SHADOW'.")


def gate_2_double_hard_pytest() -> dict[str, int]:
    """Gate 2: Run full pytest suite with JUnit XML output."""
    junit_path = ROOT_DIR / "data" / "po_pytest.xml"
    junit_path.parent.mkdir(parents=True, exist_ok=True)
    _run_cmd(
        [_pytest_bin(), "-v", f"--junitxml={junit_path}"],
        "GATE 2: DOUBLE-HARD PYTEST",
    )
    tree = ET.parse(junit_path)
    root = tree.getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    tests = int(suite.attrib.get("tests", 0))
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))
    if tests == 0 or failures > 0 or errors > 0:
        raise RuntimeError(f"GATE 2 FAILED: tests={tests}, failures={failures}, errors={errors}")
    print(f"[PASS] GATE 2: {tests}/{tests} pytest cases passed (JUnit XML saved to {junit_path}).")
    return {"tests": tests, "failures": failures, "errors": errors}


def gate_3_automated_fat() -> dict[str, str]:
    """Gate 3: Run fat_runner.py and parse docs/FAT_CERTIFICATE.md for 100% PASS on FAT-01..FAT-07."""
    _run_cmd([_python_bin(), "scripts/fat_runner.py"], "GATE 3: AUTOMATED FAT")
    cert_path = ROOT_DIR / "docs" / "FAT_CERTIFICATE.md"
    if not cert_path.exists():
        raise RuntimeError("GATE 3 FAILED: docs/FAT_CERTIFICATE.md not generated.")
    content = cert_path.read_text(encoding="utf-8")
    fat_results: dict[str, str] = {}
    for i in range(1, 8):
        fid = f"FAT-0{i}"
        m = re.search(rf"\|\s*`{fid}`\s*\|[^|]+\|\s*\*\*(PASS|FAIL)\*\*\s*\|", content)
        if not m or m.group(1) != "PASS":
            raise RuntimeError(f"GATE 3 FAILED: {fid} did not PASS in docs/FAT_CERTIFICATE.md.")
        fat_results[fid] = m.group(1)
    print(f"[PASS] GATE 3: 100% PASS verified across FAT-01..FAT-07 ({len(fat_results)}/7).")
    return fat_results


def gate_4_backup_restore() -> None:
    """Gate 4: Run backup_restore_test.sh verifying SQLite integrity + audit hash chain."""
    script = ROOT_DIR / "scripts" / "backup_restore_test.sh"
    if not script.exists():
        raise RuntimeError("GATE 4 FAILED: scripts/backup_restore_test.sh not found.")
    _run_cmd(["bash", str(script)], "GATE 4: BACKUP & POWER-CYCLE RESTORE")
    print("[PASS] GATE 4: Backup & power-cycle restore integrity verified.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def gate_5_build_bundle(
    *,
    po_number: str,
    customer: str,
    sku: str,
    pytest_stats: dict[str, int],
    fat_results: dict[str, str],
) -> Path:
    """Gate 5: Generate tamper-evident releases/<PO_NUMBER>/ handover bundle + MANIFEST.sha256."""
    safe_po = re.sub(r"[^A-Za-z0-9_\-]", "_", po_number).strip("_")
    release_dir = ROOT_DIR / "releases" / safe_po
    if release_dir.exists():
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)

    # Copy documentation artifacts
    doc_candidates = [
        ROOT_DIR / "docs" / "FAT_CERTIFICATE.md",
        ROOT_DIR / "docs" / "HARDWARE_BOM_AND_WIRING.md",
        ROOT_DIR / "docs" / "OPERATOR_SOP.md",
        ROOT_DIR / "docs" / "SAT_PROTOCOL_TEMPLATE.md",
        ROOT_DIR / "EVAL_REPORT.md",
    ]
    doc_candidates.extend(sorted((ROOT_DIR / "docs").glob("ADR-001-*.md")))
    doc_candidates.extend(sorted((ROOT_DIR / "docs").glob("ADR-002-*.md")))

    copied_docs: list[str] = []
    for src in doc_candidates:
        if src.exists():
            shutil.copy2(src, release_dir / src.name)
            copied_docs.append(src.name)

    # Copy standalone zero-dependency offline verifier
    verifier_src = ROOT_DIR / "scripts" / "verify_po_bundle.py"
    shutil.copy2(verifier_src, release_dir / "verify_po_bundle.py")

    # Generate PO_HANDOVER_DOSSIER.md
    now_iso = datetime.now(timezone.utc).isoformat()
    hw_profile = f"{platform.system()} {platform.release()} ({platform.machine()}) · Python {platform.python_version()}"
    dossier = f"""# VisionGuard Edge — Purchase Order Handover Dossier

- **PO Number:** `{po_number}`
- **Customer:** {customer}
- **Target SKU:** `{sku}`
- **Release Timestamp (UTC):** `{now_iso}`
- **Hardware / Runtime Profile:** `{hw_profile}`
- **Default Commissioning Mode:** `OPERATION_MODE=SHADOW` (Zero-Risk Line Safety)

---

## 1. Automated Verification Summary (All 5 Hard Gates Passed)

| Gate | Scope | Measured Result | Verdict |
| --- | --- | --- | --- |
| **Gate 1** | Ruff Hygiene, Secret Scan & `OPERATION_MODE=SHADOW` | 0 lint errors, 0 secrets | **PASS** |
| **Gate 2** | Double-Hard `pytest` Suite (`data/po_pytest.xml`) | `{pytest_stats['tests']} / {pytest_stats['tests']}` passed (`0` failures) | **PASS** |
| **Gate 3** | Automated FAT & Fault Injection (`FAT-01`..`FAT-07`) | `{len(fat_results)} / 7` passed (100%) | **PASS** |
| **Gate 4** | Power-Cycle Backup & Restore Integrity | SQLite `PRAGMA integrity_check=ok` + SHA-256 chain valid | **PASS** |
| **Gate 5** | Cryptographic Manifest (`MANIFEST.sha256`) | Offline verifier `verify_po_bundle.py` bundled | **PASS** |

---

## 2. Included Engineering & Compliance Deliverables
{chr(10).join(f"- `{name}`" for name in copied_docs)}
- `MANIFEST.sha256`
- `verify_po_bundle.py` (run offline: `python verify_po_bundle.py`)

---

## 3. Commercial Payment Milestone Schedule

| Milestone | Trigger Event | Allocation | Status |
| --- | --- | --- | --- |
| **M1 — Delivery & FAT** | 100% FAT-01..07 Pass + Verified PO Bundle Handover | 40% | **READY FOR SIGN-OFF** |
| **M2 — Shadow Pilot** | 48-hr Shadow Mode Commissioning on Plant Line (`SAT-02`) | 30% | Pending Site Install |
| **M3 — Production Cutover** | Live `MODBUS_TCP` / Relay Sign-Off (`SAT-03..05`) | 30% | Pending SAT |

---

## 4. Formal Acceptance & Dual Sign-Off

| Role | Name | Signature | Date |
| --- | --- | --- | --- |
| **Vendor Delivery Lead** | ______________________ | ______________________ | __________ |
| **Buyer Quality Head** | ______________________ | ______________________ | __________ |
| **Buyer Plant Manager** | ______________________ | ______________________ | __________ |
"""
    (release_dir / "PO_HANDOVER_DOSSIER.md").write_text(dossier, encoding="utf-8")

    # Build MANIFEST.sha256 covering backend/, scripts/, requirements.txt, Dockerfile, and releases/<PO_NUMBER>/
    files_to_hash: list[Path] = []
    for folder in (ROOT_DIR / "backend", ROOT_DIR / "scripts", release_dir):
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix == ".pyc" or p.name == "MANIFEST.sha256":
                continue
            files_to_hash.append(p)
    for single in (ROOT_DIR / "requirements.txt", ROOT_DIR / "Dockerfile"):
        if single.exists():
            files_to_hash.append(single)

    manifest_lines = [
        f"# VisionGuard Edge Cryptographic Release Manifest — PO {po_number} ({now_iso})"
    ]
    for fpath in sorted(set(files_to_hash)):
        rel = fpath.relative_to(ROOT_DIR).as_posix()
        manifest_lines.append(f"{_sha256(fpath)}  {rel}")

    (release_dir / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"[PASS] GATE 5: Tamper-evident PO bundle created at {release_dir} ({len(files_to_hash)} hashed files).")
    return release_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionGuard Edge Double-Hard PO Deliverable Packager")
    parser.add_argument("--po-number", required=True, help="Purchase Order identifier (e.g. PO-2026-001)")
    parser.add_argument("--customer", required=True, help="Customer organization name")
    parser.add_argument("--sku", required=True, help="Target production SKU")
    args = parser.parse_args()

    try:
        gate_1_hygiene_and_security()
        pytest_stats = gate_2_double_hard_pytest()
        fat_results = gate_3_automated_fat()
        gate_4_backup_restore()
        bundle_dir = gate_5_build_bundle(
            po_number=args.po_number,
            customer=args.customer,
            sku=args.sku,
            pytest_stats=pytest_stats,
            fat_results=fat_results,
        )
        print(f"\n=== PO PACKAGE READY: {bundle_dir} ===")
        return 0
    except Exception as exc:
        print(f"\n[ABORTED] PO Packaging Halted: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
