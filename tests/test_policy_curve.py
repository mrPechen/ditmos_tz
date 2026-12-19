import json
import subprocess
import sys

from conftest import make_synthetic_train
from ditmos.policy_curve import compute_policy_curve


def test_policy_curve_computes_curve_and_threshold(tiny_artifact_dir, tmp_path):
    train = make_synthetic_train(300, seed=42)
    path = tmp_path / "train.csv"
    train.to_csv(path, index=False)
    out = compute_policy_curve(path, tiny_artifact_dir)
    assert [row["budget"] for row in out["curve"]] == [0.01, 0.02, 0.05, 0.1, 0.2]
    for row in out["curve"]:
        assert row["alert_share"] <= row["budget"] + 1e-12
        if row["precision"] is not None:
            assert 0.0 <= row["precision"] <= 1.0
        if row["recall"] is not None:
            assert 0.0 <= row["recall"] <= 1.0
    thr = out["threshold_policy_calibration_q95"]
    assert 0.0 <= thr["eval_alert_share"] <= 1.0
    assert thr["eval_alert_count"] >= 0
    json.dumps(out, allow_nan=False)

    out_path = tmp_path / "curve.json"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/policy_curve.py",
            "--train",
            str(path),
            "--artifact",
            str(tiny_artifact_dir),
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(out_path.read_text(encoding="utf-8")) == out
