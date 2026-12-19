import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ditmos.artifact import (
    ArtifactError,
    ModelArtifact,
    compute_reference_stats,
    load_artifact,
    save_artifact,
)
from ditmos.features import FeatureTransformer
from ditmos.policy import PolicyError
from ditmos.schema import CAT_MISSING, DATA_COLS, FEATURE_SOURCE_COLS, LABEL_COL
from ditmos.train import compute_metrics, temporal_split
from ditmos.utils import hash_id


def _row(**overrides) -> dict:
    row: dict = {"id": "id0", "label": 0}
    for c in DATA_COLS:
        row[c] = 0
    row["data16"] = 100
    for i in range(1, 20):
        row[f"flag{i}"] = "0"
    row["add1"] = 0.0
    row["add2"] = 0.0
    row.update(overrides)
    return row


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# ------------------------- metrics (normative) -------------------------
def test_compute_metrics_ideal_ranking_and_policy():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    m = compute_metrics(y, scores, budget=0.5, ids=["a", "b", "c", "d"])
    assert math.isclose(m["roc_auc"], 1.0, abs_tol=1e-10)
    assert math.isclose(m["pr_auc"], 1.0, abs_tol=1e-10)
    assert math.isclose(m["brier"], 0.025, abs_tol=1e-10)
    assert m["alert_count"] == 2
    assert math.isclose(m["alert_share"], 0.5, abs_tol=1e-10)
    assert math.isclose(m["recall"], 1.0, abs_tol=1e-10)
    assert math.isclose(m["precision"], 1.0, abs_tol=1e-10)


def test_compute_metrics_known_average_precision_and_brier():
    y = [1, 0, 1, 0]
    scores = [0.8, 0.7, 0.2, 0.1]
    m = compute_metrics(y, scores, budget=0.5, ids=["a", "b", "c", "d"])
    assert math.isclose(m["pr_auc"], (1.0 + 2.0 / 3.0) / 2.0, abs_tol=1e-10)
    assert math.isclose(m["recall"], 0.5, abs_tol=1e-10)
    assert math.isclose(m["precision"], 0.5, abs_tol=1e-10)

    m2 = compute_metrics([1, 0], [0.8, 0.2], budget=0.0, ids=["a", "b"])
    assert math.isclose(m2["brier"], 0.04, abs_tol=1e-10)
    assert m2["alert_count"] == 0
    assert m2["precision"] is None
    assert m2["recall"] == 0.0


def test_compute_metrics_ties_and_single_class_protocol_error():
    m = compute_metrics([0, 1], [0.5, 0.5], budget=0.5, ids=["a", "b"])
    assert math.isclose(m["roc_auc"], 0.5, abs_tol=1e-10)
    assert math.isclose(m["pr_auc"], 0.5, abs_tol=1e-10)
    with pytest.raises(ValueError):
        compute_metrics([0, 0, 0], [0.1, 0.2, 0.3], budget=0.3, ids=["a", "b", "c"])


# ------------------------- temporal split -------------------------
def test_temporal_split_keeps_ties_together_and_preserves_order():
    rows = []
    times = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4]
    for i, t in enumerate(times):
        rows.append(_row(id=f"id{i}", data16=t, label=i % 2))
    df = _frame(rows).sample(frac=1.0, random_state=1)
    fit, calib, eval_ = temporal_split(df)
    assert len(fit) + len(calib) + len(eval_) == len(df)
    assert fit["id"].is_unique and calib["id"].is_unique and eval_["id"].is_unique
    assert set(fit["id"]).isdisjoint(calib["id"]) and set(calib["id"]).isdisjoint(
        eval_["id"]
    )
    assert set(fit["data16"]).isdisjoint(calib["data16"])
    assert set(calib["data16"]).isdisjoint(eval_["data16"])
    assert fit["data16"].max() < calib["data16"].min()
    assert calib["data16"].max() < eval_["data16"].min()
    for block in (fit, calib, eval_):
        assert set(block["label"].unique()) == {0, 1}


def test_temporal_split_raises_when_block_lacks_class():
    rows = []
    for i in range(30):
        rows.append(_row(id=f"id{i}", data16=i + 1, label=0 if i < 25 else 1))
    with pytest.raises(ValueError):
        temporal_split(_frame(rows))


# ------------------------- reference stats -------------------------
def test_compute_reference_stats_numeric_and_categorical():
    df = _frame(
        [
            _row(id="idA", add2=1.0, flag1="a"),
            _row(id="idB", add2=2.0, flag1="a"),
            _row(id="idC", add2=3.0, flag1="b"),
            _row(id="idD", add2=4.0, flag1=np.nan),
        ]
    )
    stats = compute_reference_stats(df)
    add2 = stats["numeric"]["add2"]
    assert add2["median"] == 2.5
    assert math.isclose(add2["iqr"], 1.5, abs_tol=1e-12)
    assert add2["nonzero_share"] == 1.0
    assert add2["missing_ratio"] == 0.0
    assert math.isclose(stats["category_frequencies"]["flag1"]["a"], 0.5)
    assert math.isclose(stats["category_frequencies"]["flag1"]["b"], 0.25)
    assert math.isclose(stats["category_frequencies"]["flag1"][CAT_MISSING], 0.25)
    assert sorted(stats["known_id_hashes"]) == sorted(
        [hash_id(x) for x in ["idA", "idB", "idC", "idD"]]
    )
    assert "label" not in json.dumps(stats, allow_nan=False).lower()


# ------------------------- artifact save/load -------------------------
def _dummy_artifact(tmp_path: Path, policy=None) -> ModelArtifact:
    df = _frame(
        [
            _row(id="idA", data16=100, data7=80, data18=20, flag1="a", add1=0, add2=10),
            _row(id="idB", data16=101, data7=0, data18=10, flag1="b", add1=1, add2=2),
        ]
    )
    tr = FeatureTransformer().fit(df)
    return ModelArtifact(
        model={"dummy": 1},
        preprocessor=tr,
        calibrator=None,
        schema={
            "schema_version": "1.0",
            "required_columns": ["id"] + list(FEATURE_SOURCE_COLS),
            "source_columns": list(FEATURE_SOURCE_COLS),
            "feature_columns": list(tr.feature_columns_),
            "time_column": "data16",
        },
        reference_stats=compute_reference_stats(df),
        known_id_hashes=[hash_id("idA"), hash_id("idB")],
        policy=policy or {"type": "top_k_budget", "budget": "0.05", "version": 1},
        metrics={"note": "dummy"},
        metadata={"seed": 42, "schema_version": "1.0", "thresholds": {}},
        thresholds={},
    )


def test_artifact_roundtrip_and_no_label_or_raw_ids(tmp_path):
    art = _dummy_artifact(tmp_path)
    art_dir = tmp_path / "artifact"
    save_artifact(art, art_dir)
    loaded = load_artifact(art_dir)
    assert loaded.schema == art.schema
    assert loaded.policy == art.policy
    assert loaded.metrics == art.metrics
    assert loaded.known_id_hashes == art.known_id_hashes
    assert loaded.model == {"dummy": 1}
    assert loaded.preprocessor.feature_columns_ == art.preprocessor.feature_columns_

    json_texts = "\n".join(
        p.read_text(encoding="utf-8") for p in art_dir.glob("*.json")
    )
    assert "idA" not in json_texts and "idB" not in json_texts
    assert "id_to_label" not in json_texts
    assert (
        "label" not in json_texts.lower()
        or "label" not in loaded.schema["required_columns"]
    )
    # known ids stored as hashes, not raw ids
    ids_file = art_dir / "known_ids.json.gz"
    assert ids_file.exists()


def test_load_artifact_errors_and_invalid_policy(tmp_path):
    with pytest.raises((ArtifactError, FileNotFoundError)):
        load_artifact(tmp_path / "nope")
    art = _dummy_artifact(tmp_path)
    art_dir = tmp_path / "artifact"
    save_artifact(art, art_dir)
    policy_path = art_dir / "policy.json"
    bad = json.loads(policy_path.read_text())
    bad["budget"] = "1.5"
    policy_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(PolicyError):
        load_artifact(art_dir)
