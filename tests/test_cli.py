import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

from conftest import make_mini_batch


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "ditmos", *args],
        capture_output=True,
        text=True,
    )


def _write_df(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def test_predict_cli_success_outputs_columns_order_and_report(
    tiny_artifact_dir, tmp_path
):
    batch = make_mini_batch(12, seed=3)
    inp = tmp_path / "batch.csv"
    out = tmp_path / "out.csv"
    report = tmp_path / "report.json"
    _write_df(batch, inp)
    res = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(inp),
        "--output",
        str(out),
        "--report",
        str(report),
    )
    assert res.returncode == 0, res.stderr
    pred = pd.read_csv(out, dtype={"id": str})
    assert list(pred.columns) == ["id", "score", "alert"]
    assert pred["id"].tolist() == batch["id"].tolist()
    assert len(pred) == len(batch)
    assert pred["score"].between(0, 1).all()
    assert pred["alert"].sum() == math.floor(0.05 * len(batch))
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["verdict"] in {"accepted", "accepted_with_warnings"}
    assert "metrics" in payload and "errors" in payload and "warnings" in payload


def test_predict_cli_ignores_label_and_extra_columns(tiny_artifact_dir, tmp_path):
    batch = make_mini_batch(10, seed=4)
    inp_clean = tmp_path / "clean.csv"
    inp_extra = tmp_path / "extra.csv"
    out_clean = tmp_path / "out_clean.csv"
    out_extra = tmp_path / "out_extra.csv"
    report_extra = tmp_path / "report_extra.json"
    _write_df(batch, inp_clean)
    extra = batch.copy()
    extra["label"] = 1
    extra["extra"] = "x"
    extra["Unnamed: 0"] = range(len(extra))
    _write_df(extra, inp_extra)

    r1 = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(inp_clean),
        "--output",
        str(out_clean),
    )
    r2 = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(inp_extra),
        "--output",
        str(out_extra),
        "--report",
        str(report_extra),
    )
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    a = pd.read_csv(out_clean, dtype={"id": str})
    b = pd.read_csv(out_extra, dtype={"id": str})
    pd.testing.assert_frame_equal(a, b)
    payload = json.loads(report_extra.read_text(encoding="utf-8"))
    codes = {(w["code"], w.get("column")) for w in payload["warnings"]}
    assert ("ignored_column", "label") in codes
    assert ("ignored_extra_column", "extra") in codes


def test_predict_cli_structural_error_preserves_existing_output(
    tiny_artifact_dir, tmp_path
):
    batch = make_mini_batch(5, seed=5)
    bad = batch.drop(columns=["data7"])
    inp = tmp_path / "bad.csv"
    out = tmp_path / "out.csv"
    report = tmp_path / "report.json"
    _write_df(bad, inp)
    out.write_text("SENTINEL", encoding="utf-8")
    res = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(inp),
        "--output",
        str(out),
        "--report",
        str(report),
    )
    assert res.returncode != 0
    assert out.read_text(encoding="utf-8") == "SENTINEL"
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["verdict"] == "rejected"
    assert any(
        e["code"] == "missing_column" and e.get("column") == "data7"
        for e in payload["errors"]
    )


def test_predict_cli_path_collision_fails_before_reading(tiny_artifact_dir, tmp_path):
    batch = make_mini_batch(5, seed=6)
    inp = tmp_path / "batch.csv"
    _write_df(batch, inp)
    original = inp.read_text(encoding="utf-8")
    res = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(inp),
        "--output",
        str(inp),
    )
    assert res.returncode != 0
    assert inp.read_text(encoding="utf-8") == original


def test_prepare_cli_strips_only_label_and_preserves_other_columns(
    tiny_artifact_dir, tmp_path
):
    batch = make_mini_batch(6, seed=7)
    batch["label"] = [0, 1, 0, 1, 0, 1]
    batch["extra"] = "e"
    inp = tmp_path / "test_binar.csv"
    out = tmp_path / "test_features.csv"
    batch.to_csv(inp, index=True)  # creates empty-name index column
    original = inp.read_text(encoding="utf-8")
    res = _run_cli("prepare", "--input", str(inp), "--output", str(out))
    assert res.returncode == 0, res.stderr
    assert inp.read_text(encoding="utf-8") == original
    with open(inp, newline="", encoding="utf-8") as f:
        header_in = next(csv.reader(f))
    with open(out, newline="", encoding="utf-8") as f:
        rows_out = list(csv.reader(f))
    header_out = rows_out[0]
    assert "label" in header_in and "label" not in header_out
    assert header_out == [h for h in header_in if h != "label"]
    assert len(rows_out) == 1 + len(batch)
    assert "extra" in header_out
    # prepared slice accepted by predict
    pred_out = tmp_path / "pred.csv"
    r = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(out),
        "--output",
        str(pred_out),
    )
    assert r.returncode == 0, r.stderr
    pred = pd.read_csv(pred_out, dtype={"id": str})
    assert pred["id"].tolist() == batch["id"].tolist()


def test_prepare_cli_collision_and_missing_input(tmp_path):
    inp = tmp_path / "t.csv"
    inp.write_text("id,data16\n1,10\n", encoding="utf-8")
    r = _run_cli("prepare", "--input", str(inp), "--output", str(inp))
    assert r.returncode != 0
    assert inp.read_text(encoding="utf-8") == "id,data16\n1,10\n"
    r2 = _run_cli(
        "prepare",
        "--input",
        str(tmp_path / "missing.csv"),
        "--output",
        str(tmp_path / "o.csv"),
    )
    assert r2.returncode != 0


def test_predict_cli_requires_existing_artifact(tmp_path):
    inp = tmp_path / "b.csv"
    _write_df(make_mini_batch(3, seed=8), inp)
    out = tmp_path / "o.csv"
    res = _run_cli(
        "predict",
        "--model-dir",
        str(tmp_path / "no_art"),
        "--input",
        str(inp),
        "--output",
        str(out),
    )
    assert res.returncode != 0
    assert not out.exists()


def test_predict_cli_without_report_prints_full_json_to_stderr(
    tiny_artifact_dir, tmp_path
):
    inp = tmp_path / "b.csv"
    out = tmp_path / "o.csv"
    _write_df(make_mini_batch(6, seed=9), inp)
    res = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(inp),
        "--output",
        str(out),
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stderr)
    assert payload["verdict"] in {"accepted", "accepted_with_warnings"}
    assert "metrics" in payload and "warnings" in payload and "errors" in payload


def test_predict_cli_missing_input_returns_1_and_long_header_returns_2(
    tiny_artifact_dir, tmp_path
):
    out = tmp_path / "o.csv"
    res = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(tmp_path / "missing.csv"),
        "--output",
        str(out),
    )
    assert res.returncode == 1
    assert not out.exists()

    bad = tmp_path / "long_header.csv"
    bad.write_text("a" * 131073 + "\n1\n", encoding="utf-8")
    res2 = _run_cli(
        "predict",
        "--model-dir",
        str(tiny_artifact_dir),
        "--input",
        str(bad),
        "--output",
        str(out),
    )
    assert res2.returncode == 2
    assert not out.exists()
