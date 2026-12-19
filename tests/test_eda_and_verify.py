import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from conftest import make_mini_batch, make_synthetic_train
from ditmos.eda import run_eda
from ditmos.verify import verify_unlabeled


def _write_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    df.to_csv(path, index=index)


def test_eda_ignores_test_label_and_computes_split_preview(tmp_path):
    train = make_synthetic_train(200, seed=42)
    test = make_mini_batch(40, seed=55, with_label=True)
    test_a = test.copy()
    test_a["label"] = 1
    test_b = test.drop(columns=["label"]).copy()
    test_c = test.copy()
    test_c["label"] = 0
    pa, pb, pc = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    _write_csv(train, tmp_path / "train.csv", index=True)
    _write_csv(test_a, pa, index=True)
    _write_csv(test_b, pb, index=True)
    _write_csv(test_c, pc, index=True)

    res_a = run_eda(tmp_path / "train.csv", pa)
    res_b = run_eda(tmp_path / "train.csv", pb)
    res_c = run_eda(tmp_path / "train.csv", pc)
    assert res_a == res_b == res_c
    assert "label_rate" in res_a["train"]
    assert "label_rate" not in json.dumps(res_a["test"])
    assert "label" not in json.dumps(res_a["test"]).lower() or "label_ignored" in res_a
    assert res_a["comparison"]["new_ids_in_test"] == 40
    assert "split_preview" in res_a
    sp = res_a["split_preview"]
    assert (
        sp["fit_rows"] > 0 and sp["calibration_rows"] > 0 and sp["evaluation_rows"] > 0
    )
    assert set(sp["positive_rate"].keys()) == {"fit", "calibration", "evaluation"}
    json.dumps(res_a, allow_nan=False)


def test_eda_cli_runs(tmp_path):
    train = make_synthetic_train(60, seed=42)
    test = make_mini_batch(10, seed=55)
    tr = tmp_path / "train.csv"
    te = tmp_path / "test.csv"
    out = tmp_path / "eda.json"
    _write_csv(train, tr)
    _write_csv(test, te)
    res = subprocess.run(
        [
            sys.executable,
            "scripts/eda.py",
            "--train",
            str(tr),
            "--test",
            str(te),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["train"]["rows"] == 60
    assert payload["test"]["rows"] == 10


def test_verify_unlabeled_acceptance_checks(tiny_artifact_dir, tmp_path):
    batch = make_mini_batch(25, seed=77)
    inp = tmp_path / "t1.csv"
    _write_csv(batch, inp)
    summary = verify_unlabeled(inp, tiny_artifact_dir)
    assert summary["ok"] is True
    assert all(summary["checks"].values())
    assert summary["rows"] == 25
    assert summary["expected_k"] == 1  # floor(0.05 * 25) = 1
    assert summary["alert_count"] == 1

    # label values in the file must not affect verification outcome
    with_label = batch.copy()
    with_label["label"] = 1
    inp2 = tmp_path / "t1_label.csv"
    _write_csv(with_label, inp2)
    summary2 = verify_unlabeled(inp2, tiny_artifact_dir)
    assert summary2["ok"] is True
    assert summary2["rows"] == 25
    assert summary2["alert_count"] == 1


def test_verify_unlabeled_cli(tiny_artifact_dir, tmp_path):
    batch = make_mini_batch(10, seed=78)
    inp = tmp_path / "t1.csv"
    _write_csv(batch, inp)
    out = tmp_path / "verify.json"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/verify_unlabeled.py",
            "--input",
            str(inp),
            "--artifact",
            str(tiny_artifact_dir),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
