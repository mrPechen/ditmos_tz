"""Воспроизводимый расчёт кривой recall/precision vs бюджет и сравнение с порогом."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ditmos.artifact import load_artifact
from ditmos.io import read_snapshot_csv
from ditmos.predict import fit_categories_from_preprocessor, score_clean_frame
from ditmos.schema import LABEL_COL, REQUIRED_SNAPSHOT_COLUMNS
from ditmos.train import compute_metrics, temporal_split
from ditmos.utils import to_jsonable
from ditmos.validation import validate_snapshot

DEFAULT_BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20)


def compute_policy_curve(
    train_path: str | Path,
    artifact_dir: str | Path,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    """
    Посчитать кривую recall/precision vs бюджет на evaluation-блоке T.

    :param train_path: путь к train CSV с label (момент T)
    :param artifact_dir: каталог обученного артефакта
    :param budgets: список долей алертов
    :return: JSON-совместимый словарь curve и threshold-эксперимента
    """
    artifact = load_artifact(artifact_dir)
    read = read_snapshot_csv(train_path, include_label=True)
    if read.read_error or read.df is None:
        raise ValueError(f"cannot read train CSV: {read.read_error}")
    df = read.df
    _, calib, eval_ = temporal_split(df)
    fit_categories = fit_categories_from_preprocessor(artifact.preprocessor)
    report, clean = validate_snapshot(
        eval_,
        required_columns=artifact.schema["required_columns"]
        or REQUIRED_SNAPSHOT_COLUMNS,
        fit_categories=fit_categories,
        reference_stats=artifact.reference_stats,
        thresholds=artifact.thresholds or None,
    )
    if clean is None:
        raise ValueError("evaluation block failed validation")
    pred = score_clean_frame(clean, artifact)
    y_eval = eval_.loc[clean.index, LABEL_COL].to_numpy(dtype=int)
    scores = pred["score"].to_numpy(dtype=float)
    ids = pred["id"].astype(str).tolist()

    curve: list[dict[str, Any]] = []
    for budget in budgets:
        m = compute_metrics(y_eval, scores, budget, ids)
        curve.append(
            {
                "budget": float(budget),
                "alert_share": m["alert_share"],
                "recall": m["recall"],
                "precision": m["precision"],
                "alert_count": m["alert_count"],
            }
        )

    # Порог, выбранный на calibration как q95 (5% алертов), применяем на evaluation.
    X_calib = artifact.preprocessor.transform(calib)
    raw_calib = np.asarray(artifact.model.predict_proba(X_calib)[:, 1], dtype=float)
    calib_scores = (
        np.asarray(artifact.calibrator.predict(raw_calib), dtype=float)
        if artifact.calibrator is not None
        else raw_calib
    )
    threshold = float(np.quantile(calib_scores, 0.95))
    X_eval = artifact.preprocessor.transform(eval_)
    raw_eval = np.asarray(artifact.model.predict_proba(X_eval)[:, 1], dtype=float)
    eval_scores = (
        np.asarray(artifact.calibrator.predict(raw_eval), dtype=float)
        if artifact.calibrator is not None
        else raw_eval
    )
    alerts_thr = (eval_scores >= threshold).astype(int)
    tp = int(((alerts_thr == 1) & (y_eval == 1)).sum())
    positives = int(y_eval.sum())
    alert_count = int(alerts_thr.sum())
    threshold_policy = {
        "threshold_from_calibration_q95": threshold,
        "eval_alert_share": float(alerts_thr.mean()),
        "eval_alert_count": alert_count,
        "precision": float(tp / alert_count) if alert_count else None,
        "recall": float(tp / positives) if positives else None,
    }
    return to_jsonable(
        {
            "curve": curve,
            "threshold_policy_calibration_q95": threshold_policy,
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI для scripts/policy_curve.py."""
    import argparse

    parser = argparse.ArgumentParser(prog="policy_curve")
    parser.add_argument("--train", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    result = compute_policy_curve(args.train, args.artifact)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0
