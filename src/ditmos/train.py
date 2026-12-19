"""Training protocol: temporal split, metrics, fit/calibration/evaluation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ditmos.policy import DEFAULT_ALERT_BUDGET, apply_policy
from ditmos.schema import ID_COL, LABEL_COL, TIME_COL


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

    sorted_df = work.sort_values([TIME_COL, ID_COL], kind="mergesort").reset_index(drop=True)
    n = len(sorted_df)
    if not (ratios[0] > 0 and ratios[1] > 0 and ratios[2] > 0 and abs(sum(ratios) - 1.0) < 1e-9):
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
            raise ValueError("cannot place split boundary without splitting equal data16")
        cuts.append(cut)
    cut1, cut2 = cuts
    if not (0 < cut1 < cut2 < n):
        raise ValueError("temporal split produced empty or degenerate blocks; cannot split safely")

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
