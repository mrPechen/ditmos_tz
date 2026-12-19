import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

import ditmos.io as io_module
from conftest import make_mini_batch
from ditmos.artifact import load_artifact, save_artifact
from ditmos.features import FeatureTransformer
from ditmos.predict import predict_frame, predict_source
from ditmos.schema import LABEL_COL


def test_read_snapshot_csv_never_selects_label_values():
    batch = make_mini_batch(4, seed=11)
    payload = batch.to_csv(index=False).encode()
    read = io_module.read_snapshot_csv(payload, include_label=False)
    assert read.df is not None
    assert "label" not in read.df.columns
    assert read.dropped_columns == []

    with_label = batch.copy()
    with_label[LABEL_COL] = 1
    payload2 = with_label.to_csv(index=False).encode()
    captured = {}
    real_read_csv = io_module.pd.read_csv

    def spy_read_csv(*args, **kwargs):
        captured["usecols"] = list(kwargs.get("usecols") or [])
        return real_read_csv(*args, **kwargs)

    io_module.pd.read_csv = spy_read_csv
    try:
        read2 = io_module.read_snapshot_csv(payload2, include_label=False)
    finally:
        io_module.pd.read_csv = real_read_csv
    assert read2.df is not None
    assert "label" not in captured["usecols"]
    assert read2.dropped_columns == ["label"]
    assert "label" not in read2.df.columns


def test_predictions_invariant_to_label_values_and_csv_projection(
    tiny_artifact, tmp_path
):
    batch = make_mini_batch(8, seed=12)
    clean_csv = batch.to_csv(index=False).encode()
    with_label = batch.copy()
    with_label[LABEL_COL] = 1
    label_csv = with_label.to_csv(index=False).encode()
    r1, p1 = predict_source(clean_csv, tiny_artifact)
    r2, p2 = predict_source(label_csv, tiny_artifact)
    assert p1 is not None and p2 is not None
    pd.testing.assert_frame_equal(p1, p2)


def test_score_clean_frame_rejects_label_column(tiny_artifact):
    from ditmos.predict import score_clean_frame

    batch = make_mini_batch(3, seed=13)
    clean = batch.copy()
    clean[LABEL_COL] = 0
    with pytest.raises(ValueError):
        score_clean_frame(clean, tiny_artifact)


def test_inference_modules_have_no_label_value_access():
    root = Path(__file__).resolve().parents[1] / "src" / "ditmos"
    inference_modules = [
        root / "features.py",
        root / "policy.py",
        root / "predict.py",
        root / "services" / "prediction_service.py",
        root / "handlers" / "prediction_handler.py",
        root / "api.py",
        root / "middleware.py",
    ]
    # Единственные разрешённые упоминания label в инференсе — защитный guard в score_clean_frame и докстринги.
    allowed_fragments = {
        'if "label" in clean.columns:',
        'raise ValueError("label must never reach scoring")',
        "label values are ignored if present",
        "label dropped before load",
        "include_label=False",
        'h != "label"',
    }
    offenders = []
    for path in inference_modules:
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if "label" not in line.lower():
                continue
            if any(fragment in line for fragment in allowed_fragments):
                continue
            if line.strip().startswith(("#", '"', "'")):
                continue
            if (
                "подпис" in line.lower()
                or "метк" in line.lower()
                or "размет" in line.lower()
            ):
                continue
            offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert (
        offenders == []
    ), f"unexpected label references in inference modules: {offenders}"


def test_artifact_contains_no_id_to_label_mapping_and_no_raw_ids(
    tmp_path, tiny_artifact
):
    art_dir = tmp_path / "art"
    save_artifact(tiny_artifact, art_dir)
    all_json = "\n".join(p.read_text(encoding="utf-8") for p in art_dir.glob("*.json"))
    assert "id_to_label" not in all_json
    assert "dev00000" not in all_json
    assert "label_rate" not in all_json
    loaded = load_artifact(art_dir)
    assert all(len(h) == 16 for h in loaded.known_id_hashes)
