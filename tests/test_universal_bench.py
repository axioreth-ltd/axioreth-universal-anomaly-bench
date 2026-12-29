"""Verification tests for AXIORETH Universal Anomaly Benchmark Suite (v1.3.2)."""
import json
from pathlib import Path
import numpy as np
from axioreth_universal_bench.engine import AxiorethUniversalEngine, AxiorethAdaptiveCascade, SingleFeatureMaxZ

RES_PATH = Path(__file__).resolve().parents[1] / "results" / "benchmark_results.json"

def test_engines_fit_score_deterministic():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(0.0, 1.0, size=(120, 6))
    X_te = np.vstack([rng.normal(0.0, 1.0, size=(20, 6)), rng.normal(5.0, 1.0, size=(10, 6))])
    for cls in (AxiorethUniversalEngine, AxiorethAdaptiveCascade, SingleFeatureMaxZ):
        d1, d2 = cls().fit(X_tr), cls().fit(X_tr)
        s1, s2 = d1.score(X_te), d2.score(X_te)
        assert np.allclose(s1, s2)
        assert float(np.mean(s1[20:])) > float(np.mean(s1[:20]))

def test_results_schema_and_documented_tracks():
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    assert data["version"] == "1.3.2"
    tracks = {r["track"] for r in data["records"]}
    assert tracks == {"nab_all_real_public", "uci_robot_execution_failures_real", "uci_german_credit_real_fair"}
    assert "SingleFeatureMaxZ" in {r["detector"] for r in data["records"]}


def test_results_merkle_and_evidence_manifest_match_shipped_results():
    import hashlib
    import sys
    sys.path.insert(0, str(RES_PATH.parents[1] / "src"))
    from axioreth_universal_bench.merkle import verify_manifest

    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    stored = data.pop("merkle_root_sha256")
    assert hashlib.sha256(json.dumps(data, indent=2).encode("utf-8")).hexdigest() == stored
    manifest = json.loads((RES_PATH.parent / "evidence_manifest.json").read_text(encoding="utf-8"))
    recs = [dict(r, id=f"{r['track']}__{r['detector']}") for r in data["records"]]
    assert verify_manifest(manifest, recs) is True
    assert manifest["metadata"]["results_merkle_root_sha256"] == stored
    root = RES_PATH.parents[1]
    assert not (root / "data" / "uci_audit_risk.csv").exists()
    assert not (root / "data" / "auto_insurance_claims_fraud.csv").exists()
