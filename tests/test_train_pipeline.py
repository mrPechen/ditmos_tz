import math

import numpy as np
import pandas as pd
import pytest

from conftest import make_mini_batch, make_synthetic_train
from ditmos.artifact import load_artifact, save_artifact
from ditmos.policy import PolicyError
from ditmos.predict import predict_frame
from ditmos.schema import LABEL_COL
from ditmos.train import temporal_split, train_pipeline


SMALL_LGBM = {"n_estimators": 12, "num_leaves": 7, "min_child_samples": 5}


def _scores_from_artifact(artifact, df):
    clean = df.copy()
    X = artifact.preprocessor.transform(clean)
    raw = artifact.model.predict_proba(X)[:, 1]
    return artifact.calibrator.predict(raw)


def test_train_pipeline_builds_self_contained_artifact():
    df = make_synthetic_train(300, seed=42)
    art = train_pipeline(df, alert_budget=0.05, seed=7, lgbm_params=SMALL_LGBM)
    assert art.schema["schema_version"] == "1.0"
    assert "label" not in art.schema["required_columns"]
    assert "label" not in art.schema["source_columns"]
    assert "label" not in art.schema["feature_columns"]
    assert art.policy == {"type": "top_k_budget", "budget": "0.05", "version": 1}
    assert art.metrics["definitions"]["pr_auc"] == "average_precision_score"
    split = art.metrics["split"]
    assert (
        split["fit_rows"] > 0
        and split["calibration_rows"] > 0
        and split["evaluation_rows"] > 0
    )
    assert split["fit_rows"] + split["calibration_rows"] + split[
        "evaluation_rows"
    ] == len(df)
    assert "raw" in art.metrics["baseline"] and "calibrated" in art.metrics["baseline"]
    assert "raw" in art.metrics["final"] and "calibrated" in art.metrics["final"]
    for model_name in ["baseline", "final"]:
        for stage in ["raw", "calibrated"]:
            m = art.metrics[model_name][stage]
            assert 0.0 <= m["roc_auc"] <= 1.0
            assert 0.0 <= m["brier"] <= 1.0
    ev = art.metrics["policy"]["evaluation"]
    assert ev["alert_share"] <= 0.05 + 1e-12
    assert ev["alert_count"] == math.floor(0.05 * split["evaluation_rows"])
    assert art.metrics["calibration"]["method"] == "isotonic"
    assert "final_brier_before" in art.metrics["calibration"]
    assert "final_brier_after" in art.metrics["calibration"]
    assert art.metadata["seed"] == 7
    assert len(art.known_id_hashes) == len(df)
    assert "label" not in str(art.reference_stats).lower()
    assert "id_to_label" not in str(art.metadata).lower()


def test_train_pipeline_rejects_invalid_budget():
    df = make_synthetic_train(60, seed=1)
    with pytest.raises(PolicyError):
        train_pipeline(df, alert_budget=1.5)


def test_train_pipeline_same_seed_is_reproducible(tmp_path):
    df = make_synthetic_train(200, seed=11)
    batch = make_mini_batch(8, seed=5)
    a1 = train_pipeline(df, seed=3, lgbm_params=SMALL_LGBM)
    a2 = train_pipeline(df, seed=3, lgbm_params=SMALL_LGBM)
    s1 = _scores_from_artifact(a1, batch)
    s2 = _scores_from_artifact(a2, batch)
    np.testing.assert_allclose(s1, s2, rtol=0, atol=0)
    r1, p1 = predict_frame(batch, a1)
    r2, p2 = predict_frame(batch, a2)
    pd.testing.assert_frame_equal(p1, p2)
    art_dir = tmp_path / "art"
    save_artifact(a1, art_dir)
    loaded = load_artifact(art_dir)
    s3 = _scores_from_artifact(loaded, batch)
    np.testing.assert_allclose(s1, s3, rtol=0, atol=0)


def test_evaluation_labels_permutation_does_not_change_trained_model():
    df = make_synthetic_train(300, seed=42)
    fit1, calib1, eval1 = temporal_split(df)
    df2 = df.copy()
    permuted = eval1[LABEL_COL].to_numpy()[::-1].copy()
    if set(permuted) != {0, 1}:
        permuted = 1 - permuted
    df2.loc[eval1.index, LABEL_COL] = permuted
    # Ensure evaluation block still has both classes after permutation
    _, _, eval2 = temporal_split(df2)
    assert set(eval2[LABEL_COL].unique()) == {0, 1}

    a1 = train_pipeline(df, seed=9, lgbm_params=SMALL_LGBM)
    a2 = train_pipeline(df2, seed=9, lgbm_params=SMALL_LGBM)
    assert a1.preprocessor.feature_columns_ == a2.preprocessor.feature_columns_
    assert a1.preprocessor.categories_ == a2.preprocessor.categories_
    assert a1.preprocessor.rare_categories_ == a2.preprocessor.rare_categories_
    assert a1.policy == a2.policy
    batch = make_mini_batch(10, seed=77)
    s1 = _scores_from_artifact(a1, batch)
    s2 = _scores_from_artifact(a2, batch)
    np.testing.assert_allclose(s1, s2, rtol=0, atol=0)
    # evaluation metrics may legitimately differ while model/policy stay identical
    assert "final" in a1.metrics and "final" in a2.metrics


def test_inference_is_frozen_and_score_independent_of_batch_and_id():
    df = make_synthetic_train(250, seed=42)
    art = train_pipeline(df, seed=5, lgbm_params=SMALL_LGBM)
    batch = make_mini_batch(10, seed=99)
    state_before = (
        list(art.preprocessor.feature_columns_),
        {k: list(v) for k, v in art.preprocessor.categories_.items()},
        str(art.model),
        dict(art.policy),
    )
    r_all, pred_all = predict_frame(batch, art)
    assert pred_all is not None
    state_after = (
        list(art.preprocessor.feature_columns_),
        {k: list(v) for k, v in art.preprocessor.categories_.items()},
        str(art.model),
        dict(art.policy),
    )
    assert state_before == state_after

    # individual score independent of batch composition and row order
    one = batch.iloc[[3]].copy()
    r_one, pred_one = predict_frame(one, art)
    assert pred_one is not None
    assert pred_one.loc[0, "score"] == pytest.approx(
        pred_all.loc[3, "score"], abs=1e-12
    )

    shuffled = batch.iloc[::-1].reset_index(drop=True)
    _, pred_shuf = predict_frame(shuffled, art)
    merged = pred_shuf.merge(
        pred_all[["id", "score"]], on="id", suffixes=("_shuf", "_orig")
    )
    assert len(merged) == len(batch)
    np.testing.assert_allclose(
        merged["score_shuf"], merged["score_orig"], rtol=0, atol=1e-12
    )

    # replacing id does not change score
    renamed = one.copy()
    renamed["id"] = "completely-other-id"
    _, pred_renamed = predict_frame(renamed, art)
    assert pred_renamed.loc[0, "score"] == pytest.approx(
        pred_one.loc[0, "score"], abs=1e-12
    )

    # replacing label values does not change predictions
    with_wrong_label = batch.copy()
    with_wrong_label[LABEL_COL] = 1
    _, pred_wrong = predict_frame(with_wrong_label, art)
    pd.testing.assert_frame_equal(pred_all, pred_wrong)


def test_unknown_categories_and_new_devices_still_scored():
    df = make_synthetic_train(300, seed=42)
    art = train_pipeline(df, seed=5, lgbm_params=SMALL_LGBM)
    batch = make_mini_batch(12, seed=123)
    report, pred = predict_frame(batch, art)
    assert pred is not None
    assert report.metrics["new_ids_count"] == 12
    assert len(pred) == 12
    assert list(pred.columns) == ["id", "score", "alert"]
    assert pred["id"].tolist() == batch["id"].tolist()
    assert pred["score"].between(0, 1).all()
    assert pred["alert"].sum() == math.floor(0.05 * len(batch))
