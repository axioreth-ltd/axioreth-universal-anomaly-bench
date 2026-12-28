from pathlib import Path
import json
from axioreth_universal_bench.merkle import verify_manifest
from axioreth_universal_bench.runner import run_all


def test_universal_real_public_benchmark(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    summary = run_all(tmp_path, data_dir, n_boot=100)
    assert len(summary["records"]) == 27
    assert summary["metadata"]["nab_real_streams_evaluated"] >= 40
    manifest = json.loads((tmp_path / "evidence_manifest.json").read_text(encoding="utf-8"))
    assert verify_manifest(manifest, summary["records"]) is True

    tampered = json.loads(json.dumps(summary["records"]))
    tampered[0]["mean_roc_auc"] = 0.0
    assert verify_manifest(manifest, tampered) is False
