"""Deterministic SHA-256 Merkle evidence manifest builder & verifier."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone


def sha256_canonical(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_merkle_root(hashes: list[str]) -> str:
    if not hashes:
        return hashlib.sha256(b"").hexdigest()
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        nxt = []
        for i in range(0, len(level), 2):
            nxt.append(hashlib.sha256((level[i] + level[i + 1]).encode("utf-8")).hexdigest())
        level = nxt
    return level[0]


def build_manifest(records: list[dict], metadata: dict) -> dict:
    leaves = [{"id": r["id"], "sha256": sha256_canonical(r)} for r in records]
    root = compute_merkle_root([l["sha256"] for l in leaves])
    body = {
        "schema": "axioreth.evidence-manifest.v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "record_count": len(leaves),
        "merkle_root": root,
        "leaves": leaves,
    }
    body["manifest_sha256"] = sha256_canonical({k: v for k, v in body.items() if k != "manifest_sha256"})
    return body


def verify_manifest(manifest: dict, records: list[dict]) -> bool:
    leaves = [sha256_canonical(r) for r in records]
    if compute_merkle_root(leaves) != manifest.get("merkle_root"):
        return False
    expected = sha256_canonical({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    return expected == manifest.get("manifest_sha256")
