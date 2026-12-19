"""Локальная эксплуатационная проверка полного label-free T+1 (не оценка качества)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from ditmos.artifact import load_artifact
from ditmos.policy import compute_k
from ditmos.predict import predict_source
from ditmos.utils import to_jsonable


def _read_input_ids(input_path: str | Path) -> list[str]:
    """Независимо прочитать только колонку id входного CSV, сохраняя порядок строк."""
    with open(input_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if "id" not in header:
            raise ValueError("input CSV has no id column")
        id_idx = header.index("id")
        ids: list[str] = []
        for row in reader:
            if not row:
                continue
            value = row[id_idx] if id_idx < len(row) else ""
            ids.append(value.strip())
        return ids


def verify_unlabeled(
    input_path: str | Path,
    artifact_dir: str | Path,
    *,
    strict: bool = False,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """
    Проверить контракт и sanity предсказаний на полном label-free срезе T+1.

    :param input_path: путь к label-free CSV T+1
    :param artifact_dir: каталог артефакта модели
    :param strict: строгий режим drift-валидации
    :param max_rows: опциональный лимит строк
    :return: JSON-совместимый отчёт с чек-листом
    """
    artifact = load_artifact(artifact_dir)
    report, pred = predict_source(
        input_path, artifact, strict=strict, max_rows=max_rows
    )
    if pred is None or report.verdict == "rejected":
        return to_jsonable(
            {
                "ok": False,
                "verdict": report.verdict,
                "errors": report.errors,
                "warnings_count": len(report.warnings),
            }
        )

    n = len(pred)
    budget = artifact.policy["budget"]
    expected_k = compute_k(budget, n)
    scores = pred["score"].to_numpy(dtype=float)
    finite_and_range = bool(
        np.isfinite(scores).all() and np.all((scores >= 0.0) & (scores <= 1.0))
    )
    ids = pred["id"].astype(str).tolist()
    input_ids = _read_input_ids(input_path)
    ranked = sorted(range(n), key=lambda i: (-float(scores[i]), ids[i]))
    expected_ids = {ids[i] for i in ranked[:expected_k]} if expected_k > 0 else set()
    actual_ids = set(pred.loc[pred["alert"] == 1, "id"].astype(str).tolist())
    report_dict = report.to_dict()
    required_metrics = {
        "rows",
        "anomaly_row_ratio",
        "new_ids_count",
        "new_ids_ratio",
        "numeric",
        "thresholds",
    }
    drift_report_fields_present = bool(
        required_metrics.issubset(set(report_dict.get("metrics", {}).keys()))
        and isinstance(report_dict.get("triggered_conditions"), list)
        and isinstance(report_dict.get("warnings"), list)
    )
    checks = {
        "row_count_matches_report": int(report.metrics.get("rows", -1)) == n,
        "id_order_matches_input": input_ids == ids,
        "columns_exact": list(pred.columns) == ["id", "score", "alert"],
        "ids_unique": bool(pred["id"].is_unique),
        "scores_finite_in_range": finite_and_range,
        "alert_count_exact": int(pred["alert"].sum()) == expected_k,
        "top_k_membership": actual_ids == expected_ids,
        "output_has_no_label": "label" not in pred.columns,
        "drift_report_fields_present": drift_report_fields_present,
        "verdict_not_rejected": report.verdict != "rejected",
    }
    return to_jsonable(
        {
            "ok": all(checks.values()),
            "checks": checks,
            "verdict": report.verdict,
            "rows": n,
            "expected_k": expected_k,
            "alert_count": int(pred["alert"].sum()),
            "warning_count": len(report.warnings),
            "triggered_conditions": len(report.triggered_conditions),
        }
    )
