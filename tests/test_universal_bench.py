from pathlib import Path
import json
from axioreth_universal_bench.merkle import verify_manifest
from axioreth_universal_bench.runner import run_all


def test_universal_benchmark_and_merkle(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    summary = run_all(tmp_path, data_dir, n_boot=100)
    assert len(summary["records"]) == 92
    manifest = json.loads((tmp_path / "evidence_manifest.json").read_text(encoding="utf-8"))
    assert verify_manifest(manifest, summary["records"]) is True

    ind_rows = [r for r in summary["records"] if r["track"] == "eleven_industry_transfer" and r["detector"] == "AxiorethUniversalEngine"]
    assert len(ind_rows) == 11
    assert sum(r["pr_auc"] for r in ind_rows) / 11.0 >= 0.85

    tampered = json.loads(json.dumps(summary["records"]))
    tampered[0]["pr_auc"] = 0.0
    assert verify_manifest(manifest, tampered) is False
