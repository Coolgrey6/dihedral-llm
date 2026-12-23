"""SHA-256 content-addressable run receipts, inspired by Dihedral Verify .car files."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_receipt(
    out_path: str,
    *,
    kind: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    files: Optional[Iterable[str]] = None,
    notes: str = "",
) -> Dict[str, Any]:
    artifacts = []
    for path in files or []:
        if os.path.isfile(path):
            artifacts.append(
                {
                    "path": path,
                    "sha256": sha256_file(path),
                    "bytes": os.path.getsize(path),
                }
            )
    receipt = {
        "schema": "dihedral-llm.car.v1",
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "metrics": metrics,
        "artifacts": artifacts,
        "notes": notes
        or "SHA-256 receipt of a training or evaluation run. Provenance only; not a quality certificate.",
    }
    blob = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["bundle_sha256"] = sha256_bytes(blob)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
    return receipt
