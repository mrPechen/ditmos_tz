"""Training protocol: temporal split, metrics, fit/calibration/evaluation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

from ditmos.artifact import ModelArtifact, compute_reference_stats
from ditmos.features import FeatureTransformer
from ditmos.policy import (
    DEFAULT_ALERT_BUDGET,
    apply_policy,
    build_policy_dict,
    validate_budget,
)
from ditmos.schema import (
    FEATURE_SOURCE_COLS,
    ID_COL,
    LABEL_COL,
    REQUIRED_SNAPSHOT_COLUMNS,
    SCHEMA_VERSION,
    TIME_COL,
)
from ditmos.validation import DEFAULT_THRESHOLDS


def compute_metrics(
    y_true: Sequence[Any],
    scores: Sequence[Any],
    budget: Any,
    ids: Sequence[str],
) -> dict[str, Any]:
    """Compute classification/calibration/policy metrics (PR-AUC = average precision)."""
    y = np.asarray(list(y_true), dtype=int)
    s = np.asarray(list(scores), dtype=float)
    if len(y) != len(s) or len(y) != len(ids):
        raise ValueError("y_true, scores and ids must have the same length")
    if len(y) == 0:
        raise ValueError("cannot compute metrics on empty data")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("both classes are required for ROC-AUC/PR-AUC protocol")
    roc = float(roc_auc_score(y, s))
    pr = float(average_precision_score(y, s))
    brier = float(np.mean((s - y) ** 2))
    alerts, k = apply_policy(ids, s.tolist(), budget)
    alerts_arr = np.asarray(alerts, dtype=int)
    positives = y == 1
    tp = int(((alerts_arr == 1) & positives).sum())
    n_pos = int(positives.sum())
    alert_count = int(alerts_arr.sum())
    precision = None if alert_count == 0 else float(tp / alert_count)
    recall = None if n_pos == 0 else float(tp / n_pos)
    return {
        "n_rows": int(len(y)),
        "positive_rate": float(y.mean()),
        "roc_auc": roc,
        "pr_auc": pr,
        "brier": brier,
        "alert_count": alert_count,
        "alert_share": float(alert_count / len(y)),
        "recall": recall,
        "precision": precision,
        "k": int(k),
    }


def temporal_split(
    df: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic chronological split by data16 with tie-safe boundaries."""
    for col in (ID_COL, TIME_COL, LABEL_COL):
        if col not in df.columns:
            raise ValueError(f"missing required training column: {col}")
    if len(df) < 3:
        raise ValueError("not enough rows for temporal split")
    work = df.copy()
    work[ID_COL] = work[ID_COL].map(lambda v: "" if pd.isna(v) else str(v).strip())
    if (work[ID_COL] == "").any():
        raise ValueError("empty id in training data")
    if not work[ID_COL].is_unique:
        raise ValueError("duplicate id in training data")
    times = pd.to_numeric(work[TIME_COL], errors="coerce")
    if times.isna().any() or not np.all(np.isfinite(times.to_numpy(dtype=float))):
        raise ValueError("data16 must be numeric and finite in training data")
    work[TIME_COL] = times
    labels = pd.to_numeric(work[LABEL_COL], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("label must contain only 0/1 values")
    work[LABEL_COL] = labels.astype(int)
    if len(set(work[LABEL_COL].unique())) < 2:
        raise ValueError("both classes are required in training data")

    sorted_df = work.sort_values([TIME_COL, ID_COL], kind="mergesort").reset_index(
        drop=True
    )
    n = len(sorted_df)
    if not (
        ratios[0] > 0
        and ratios[1] > 0
        and ratios[2] > 0
        and abs(sum(ratios) - 1.0) < 1e-9
    ):
        raise ValueError("split ratios must be positive and sum to 1")
    targets = [int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))]

    # Group boundaries: index after the last row of each equal-data16 group.
    group_ends: list[int] = []
    values = sorted_df[TIME_COL].to_numpy()
    for idx in range(1, n):
        if values[idx] != values[idx - 1]:
            group_ends.append(idx)
    group_ends.append(n)

    cuts = []
    for target in targets:
        cut = next((end for end in group_ends if end >= target), None)
        if cut is None:
            raise ValueError(
                "cannot place split boundary without splitting equal data16"
            )
        cuts.append(cut)
    cut1, cut2 = cuts
    if not (0 < cut1 < cut2 < n):
        raise ValueError(
            "temporal split produced empty or degenerate blocks; cannot split safely"
        )

    fit = sorted_df.iloc[:cut1].copy()
    calib = sorted_df.iloc[cut1:cut2].copy()
    eval_ = sorted_df.iloc[cut2:].copy()
    blocks = (fit, calib, eval_)
    for name, block in zip(["fit", "calibration", "evaluation"], blocks):
        if len(block) == 0:
            raise ValueError(f"{name} block is empty")
        if set(block[LABEL_COL].unique()) != {0, 1}:
            raise ValueError(f"{name} block must contain both classes")
    assert set(fit[ID_COL]).isdisjoint(calib[ID_COL])
    assert set(calib[ID_COL]).isdisjoint(eval_[ID_COL])
    assert fit[TIME_COL].max() <= calib[TIME_COL].min()
    assert calib[TIME_COL].max() <= eval_[TIME_COL].min()
    return fit, calib, eval_


DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "n_jobs": 1,
    "verbose": -1,
}


def _library_versions() -> dict[str, str]:
    from importlib import metadata

    versions: dict[str, str] = {}
    for pkg in ["pandas", "numpy", "scikit-learn", "lightgbm", "joblib"]:
        try:
            versions[pkg] = metadata.version(pkg)
        except Exception:
            versions[pkg] = "unknown"
    return versions


def _fit_baseline(X_fit: pd.DataFrame, y_fit: np.ndarray, seed: int) -> Pipeline:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    model.fit(X_fit, y_fit)
    return model


def _predict_proba_safe(model: Any, X: pd.DataFrame) -> np.ndarray:
    probs = model.predict_proba(X)
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 2:
        return probs[:, 1]
    return probs


def _calibrate(raw_calib: np.ndarray, y_calib: np.ndarray) -> IsotonicRegression:
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal.fit(raw_calib, y_calib)
    return cal


def _apply_calibrator(
    calibrator: IsotonicRegression | None, raw: np.ndarray
) -> np.ndarray:
    if calibrator is None:
        return np.clip(np.asarray(raw, dtype=float), 0.0, 1.0)
    return np.clip(np.asarray(calibrator.predict(raw), dtype=float), 0.0, 1.0)


def train_pipeline(
    train_df: pd.DataFrame,
    *,
    alert_budget: Any = DEFAULT_ALERT_BUDGET,
    seed: int = 42,
    min_category_frequency: float = 0.005,
    thresholds: dict[str, Any] | None = None,
    lgbm_params: dict[str, Any] | None = None,
) -> ModelArtifact:
    """Train baseline + LightGBM with isolated fit/calibration/evaluation blocks."""
    dec_budget = validate_budget(alert_budget)
    policy = build_policy_dict(dec_budget)
    if not isinstance(train_df, pd.DataFrame):
        raise TypeError("train_df must be a pandas DataFrame")
    for col in [ID_COL, LABEL_COL] + list(FEATURE_SOURCE_COLS):
        if col not in train_df.columns:
            raise ValueError(f"missing required training column: {col}")
    if train_df[LABEL_COL].isna().any():
        raise ValueError("label must not contain missing values")

    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update({k: float(v) for k, v in thresholds.items()})

    fit_df, calib_df, eval_df = temporal_split(train_df)

    preprocessor = FeatureTransformer(min_category_frequency=min_category_frequency)
    preprocessor.fit(fit_df)

    X_fit = preprocessor.transform(fit_df)
    X_calib = preprocessor.transform(calib_df)
    X_eval = preprocessor.transform(eval_df)
    y_fit = fit_df[LABEL_COL].to_numpy(dtype=int)
    y_calib = calib_df[LABEL_COL].to_numpy(dtype=int)
    y_eval = eval_df[LABEL_COL].to_numpy(dtype=int)
    ids_eval = eval_df[ID_COL].astype(str).tolist()

    # Baseline model and calibrator (frozen on fit/calibration only)
    baseline = _fit_baseline(X_fit, y_fit, seed)
    base_raw_calib = _predict_proba_safe(baseline, X_calib)
    base_calibrator = _calibrate(base_raw_calib, y_calib)
    base_raw_eval = _predict_proba_safe(baseline, X_eval)
    base_cal_eval = _apply_calibrator(base_calibrator, base_raw_eval)

    # Final model: fixed params/iterations, no eval usage
    params = dict(DEFAULT_LGBM_PARAMS)
    if lgbm_params:
        params.update(lgbm_params)
    params["random_state"] = seed
    final_model = LGBMClassifier(**params)
    final_model.fit(X_fit, y_fit)
    final_raw_calib = _predict_proba_safe(final_model, X_calib)
    final_calibrator = _calibrate(final_raw_calib, y_calib)
    final_raw_eval = _predict_proba_safe(final_model, X_eval)
    final_cal_eval = _apply_calibrator(final_calibrator, final_raw_eval)

    baseline_metrics = {
        "raw": compute_metrics(y_eval, base_raw_eval, dec_budget, ids_eval),
        "calibrated": compute_metrics(y_eval, base_cal_eval, dec_budget, ids_eval),
    }
    final_metrics = {
        "raw": compute_metrics(y_eval, final_raw_eval, dec_budget, ids_eval),
        "calibrated": compute_metrics(y_eval, final_cal_eval, dec_budget, ids_eval),
    }

    reference_stats = compute_reference_stats(train_df)
    known_ids = list(reference_stats.get("known_id_hashes", []))

    split_info = {
        "fit_rows": int(len(fit_df)),
        "calibration_rows": int(len(calib_df)),
        "evaluation_rows": int(len(eval_df)),
        "fit_data16": [float(fit_df[TIME_COL].min()), float(fit_df[TIME_COL].max())],
        "calibration_data16": [
            float(calib_df[TIME_COL].min()),
            float(calib_df[TIME_COL].max()),
        ],
        "evaluation_data16": [
            float(eval_df[TIME_COL].min()),
            float(eval_df[TIME_COL].max()),
        ],
        "positive_rate": {
            "fit": float(fit_df[LABEL_COL].mean()),
            "calibration": float(calib_df[LABEL_COL].mean()),
            "evaluation": float(eval_df[LABEL_COL].mean()),
        },
    }

    final_eval = final_metrics["calibrated"]
    policy_metrics = {
        "type": policy["type"],
        "budget": policy["budget"],
        "evaluation": {
            "n_rows": final_eval["n_rows"],
            "alert_count": final_eval["alert_count"],
            "alert_share": final_eval["alert_share"],
            "recall": final_eval["recall"],
            "precision": final_eval["precision"],
            "positive_rate": final_eval["positive_rate"],
        },
    }

    metrics = {
        "definitions": {
            "pr_auc": "average_precision_score",
            "roc_auc": "sklearn.metrics.roc_auc_score",
            "brier": "mean((score - label)^2)",
        },
        "split": split_info,
        "baseline": baseline_metrics,
        "final": final_metrics,
        "calibration": {
            "method": "isotonic",
            "final_brier_before": final_metrics["raw"]["brier"],
            "final_brier_after": final_metrics["calibrated"]["brier"],
            "baseline_brier_before": baseline_metrics["raw"]["brier"],
            "baseline_brier_after": baseline_metrics["calibrated"]["brier"],
        },
        "policy": policy_metrics,
    }

    schema = {
        "schema_version": SCHEMA_VERSION,
        "required_columns": list(REQUIRED_SNAPSHOT_COLUMNS),
        "source_columns": list(FEATURE_SOURCE_COLS),
        "feature_columns": list(preprocessor.feature_columns_),
        "time_column": TIME_COL,
    }
    metadata = {
        "seed": int(seed),
        "schema_version": SCHEMA_VERSION,
        "alert_budget": str(dec_budget),
        "min_category_frequency": float(min_category_frequency),
        "lgbm_params": {k: v for k, v in params.items()},
        "library_versions": _library_versions(),
        "thresholds": dict(th),
    }
    return ModelArtifact(
        model=final_model,
        preprocessor=preprocessor,
        calibrator=final_calibrator,
        schema=schema,
        reference_stats=reference_stats,
        known_id_hashes=known_ids,
        policy=policy,
        metrics=metrics,
        metadata=metadata,
        thresholds=th,
    )
