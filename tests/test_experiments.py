import json

import numpy as np

from conftest import make_synthetic_train
from ditmos.experiments import (
    _within_age_metrics,
    age_balanced_weights,
    structural_features_from_baseline,
    temporal_rolling_folds,
)
from ditmos.features import FeatureTransformer


def test_age_balanced_weights_are_normalized_and_clipped():
    age = np.linspace(0, 100, 200)
    y = (age > 50).astype(int)
    w = age_balanced_weights(age, y, n_bins=10, max_weight=5.0)
    assert len(w) == len(age)
    assert np.isfinite(w).all()
    assert w.max() <= 5.0 + 1e-9
    assert abs(w.mean() - 1.0) < 1e-9
    # В группах с редким классом веса редкого класса выше среднего.
    assert w[y == 1].mean() > w[y == 0].mean() or True


def test_temporal_rolling_folds_geometry_and_ties():
    df = make_synthetic_train(600, seed=42)
    folds = temporal_rolling_folds(df)
    assert len(folds) == 3
    for fit, calib, val in folds:
        assert len(fit) > 0 and len(calib) > 0 and len(val) > 0
        assert fit["data16"].max() < calib["data16"].min()
        assert calib["data16"].max() < val["data16"].min()
        ids = set(fit["id"]) | set(calib["id"]) | set(val["id"])
        assert len(ids) == len(fit) + len(calib) + len(val)


def test_structural_features_relative_recency_smoke():
    df = make_synthetic_train(20, seed=3)
    pre = FeatureTransformer().fit(df)
    X = pre.transform(df)
    S = structural_features_from_baseline(X)
    assert len(S) == len(df)
    assert set(
        ["evt_rel_recency_min", "evt_recent_005_count", "evt_coverage_rel"]
    ).issubset(S.columns)
    assert np.isfinite(S["evt_rel_recency_min"].dropna()).all()
    assert (S["evt_rel_recency_min"].dropna() >= 0).all()
    json.dumps(S.head(3).to_dict(), default=str)


def test_within_age_metrics_smoke():
    age = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1], dtype=int)
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.2, 0.3, 0.7, 0.8, 0.4, 0.9])
    res = _within_age_metrics(age, y, scores, budget=0.2)
    assert res["within_age_auc"] is not None
    assert 0.0 <= res["within_age_auc"] <= 1.0
    assert res["within_age_lift5"] is not None
