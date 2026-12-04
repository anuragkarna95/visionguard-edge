#!/usr/bin/env python3
"""Standalone Zero-Dependency Cryptographic Verifier for VisionGuard Edge PO Bundles.

Usage (offline by buyer IT/OT team):
    python verify_po_bundle.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    bundle_dir = Path(__file__).resolve().parent
    manifest_path = bundle_dir / "MANIFEST.sha256"
    if not manifest_path.exists():
        print(f"ERROR: MANIFEST.sha256 not found in {bundle_dir}", file=sys.stderr)
        return 1

    # Repo root is two levels above `releases/<PO_NUMBER>/`
    repo_root = bundle_dir.parent.parent
    checked = 0
    failures: list[str] = []

    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2:
            failures.append(f"Line {line_no}: malformed entry '{line}'")
            continue
        expected_hash, rel_path = parts
        target = repo_root / rel_path
        if not target.exists():
            # Also allow verifying standalone extracted bundle files relative to bundle_dir
            alt = bundle_dir / Path(rel_path).name
            if alt.exists() and rel_path.startswith("releases/"):
                target = alt
            else:
                failures.append(f"MISSING: {rel_path}")
                continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            failures.append(f"MISMATCH: {rel_path} (expected {expected_hash[:12]}..., got {actual_hash[:12]}...)")
        checked += 1

    if failures:
        print(f"[FAIL] PO Bundle Verification FAILED ({len(failures)} error(s) across {checked} files):")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(f"[PASS] Cryptographic integrity 100% verified ({checked}/{checked} SHA-256 checksums matched).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
