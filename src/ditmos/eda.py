"""Разведочный анализ train и признаков T+1 без чтения label тестового среза."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ditmos.features import canonical_category
from ditmos.io import read_snapshot_csv
from ditmos.schema import ADD_COLS, DATA_COLS, FLAG_COLS, ID_COL, LABEL_COL, TIME_COL
from ditmos.train import temporal_split
from ditmos.utils import to_jsonable


def _numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Привести колонку к числам для описательной статистики."""
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _basic_numeric_stats(series: pd.Series) -> dict[str, Any]:
    """Мини-сводка распределения числового признака."""
    vals = series.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return {
            "min": None,
            "median": None,
            "max": None,
            "nonzero_share": 0.0,
            "missing_ratio": 1.0,
        }
    return {
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "max": float(np.max(finite)),
        "nonzero_share": float(np.mean(finite != 0)),
        "missing_ratio": float(series.isna().mean()),
    }


def _algebra_checks(df: pd.DataFrame) -> dict[str, Any]:
    """Проверить функциональные зависимости между колонками (только признаки)."""
    data16 = _numeric_series(df, TIME_COL)
    event_cols = [f"data{i}" for i in range(1, 16)]
    event_nums = pd.concat([_numeric_series(df, c) for c in event_cols], axis=1)
    max_ev = event_nums.max(axis=1)
    d17 = _numeric_series(df, "data17")
    add2 = _numeric_series(df, "add2")
    flag19 = _numeric_series(df, "flag19")
    flag18 = _numeric_series(df, "flag18")
    data12 = _numeric_series(df, "data12")
    data9 = _numeric_series(df, "data9")

    eq_data17_train_formula = (d17 - (data16 - max_ev)).abs() < 1e-9
    sum17 = d17 + max_ev
    top_share = float(sum17.value_counts(normalize=True).iloc[0]) if len(sum17) else 0.0
    return {
        "data17_eq_data16_minus_max_event_share": (
            float(eq_data17_train_formula.mean()) if len(df) else 0.0
        ),
        "data17_plus_max_event_unique": int(sum17.nunique()),
        "data17_plus_max_event_top_share": top_share,
        "data17_plus_max_event_top_value": (
            float(sum17.value_counts().index[0]) if len(sum17) else None
        ),
        "add2_times_flag19_eq_data16_share": (
            float(((add2 * flag19 - data16).abs() < 1e-6).mean()) if len(df) else 0.0
        ),
        "flag18_eq_data12_minus_data9_share": (
            float((flag18 - (data12 - data9)).abs().lt(1e-9).mean()) if len(df) else 0.0
        ),
    }


def _dataset_stats(df: pd.DataFrame, include_label: bool) -> dict[str, Any]:
    """Собрать статистики одного среза; для T+1 label сюда не попадает никогда."""
    n = len(df)
    stats: dict[str, Any] = {
        "rows": int(n),
        "unique_ids": int(df[ID_COL].astype(str).str.strip().nunique()),
        TIME_COL: _basic_numeric_stats(_numeric_series(df, TIME_COL)),
        "nonzero_share": {},
        "future_events": {},
        "negative_events": {},
        "flag_cardinality": {},
        "flag_top_values": {},
        "add": {},
        "algebra_checks": _algebra_checks(df),
    }
    if include_label and LABEL_COL in df.columns:
        stats["label_rate"] = float(
            pd.to_numeric(df[LABEL_COL], errors="coerce").mean()
        )
    time_vals = _numeric_series(df, TIME_COL)
    for col in DATA_COLS:
        series = _numeric_series(df, col)
        stats["nonzero_share"][col] = (
            float(((series != 0) & series.notna()).mean()) if n else 0.0
        )
        if col != TIME_COL:
            stats["future_events"][col] = int((series > time_vals).sum())
            stats["negative_events"][col] = int((series < 0).sum())
    for flag in FLAG_COLS:
        vals = df[flag].map(canonical_category)
        counts = vals.value_counts()
        stats["flag_cardinality"][flag] = int(counts.size)
        stats["flag_top_values"][flag] = {
            str(k): int(v) for k, v in counts.head(5).items()
        }
    for col in ADD_COLS:
        stats["add"][col] = _basic_numeric_stats(_numeric_series(df, col))
    return stats


def _split_preview(train_df: pd.DataFrame) -> dict[str, Any]:
    """Проверить реализуемость хронологического split на реальном train (только train)."""
    try:
        fit, calib, eval_ = temporal_split(train_df)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "fit_rows": int(len(fit)),
        "calibration_rows": int(len(calib)),
        "evaluation_rows": int(len(eval_)),
        "fit_data16": [float(fit[TIME_COL].min()), float(fit[TIME_COL].max())],
        "calibration_data16": [
            float(calib[TIME_COL].min()),
            float(calib[TIME_COL].max()),
        ],
        "evaluation_data16": [
            float(eval_[TIME_COL].min()),
            float(eval_[TIME_COL].max()),
        ],
        "positive_rate": {
            "fit": float(fit[LABEL_COL].mean()),
            "calibration": float(calib[LABEL_COL].mean()),
            "evaluation": float(eval_[LABEL_COL].mean()),
        },
        "ids_unique_and_disjoint": bool(
            fit[ID_COL].is_unique
            and calib[ID_COL].is_unique
            and eval_[ID_COL].is_unique
            and set(fit[ID_COL]).isdisjoint(calib[ID_COL])
            and set(calib[ID_COL]).isdisjoint(eval_[ID_COL])
        ),
    }


def run_eda(train_path: str | Path, test_path: str | Path) -> dict[str, Any]:
    """
    Посчитать EDA-метрики train и label-free признаков T+1.

    :param train_path: путь к train CSV (момент T с label)
    :param test_path: путь к test CSV (T+1); label значения вырезаются до чтения
    :return: JSON-совместимый словарь статистик
    :raises ValueError: если входные файлы не читаются
    """
    train_read = read_snapshot_csv(train_path, include_label=True)
    if train_read.read_error or train_read.duplicate_headers or train_read.df is None:
        raise ValueError(
            f"cannot read train CSV: {train_read.read_error or train_read.duplicate_headers}"
        )
    if LABEL_COL not in train_read.df.columns:
        raise ValueError("train CSV must contain label")
    train_df = train_read.df

    # label тестового среза исключается на уровне чтения (usecols) и не попадает в статистики.
    test_read = read_snapshot_csv(test_path, include_label=False)
    if test_read.read_error or test_read.duplicate_headers or test_read.df is None:
        raise ValueError(
            f"cannot read test CSV: {test_read.read_error or test_read.duplicate_headers}"
        )
    test_df = test_read.df
    if LABEL_COL in test_df.columns:  # защитная проверка: сюда label попасть не должен
        raise ValueError("internal error: label leaked into test features")

    train_ids = set(train_df[ID_COL].astype(str).str.strip())
    test_ids = set(test_df[ID_COL].astype(str).str.strip())
    common = sorted(train_ids & test_ids)
    comparison: dict[str, Any] = {
        "common_ids": len(common),
        "new_ids_in_test": len(test_ids - train_ids),
        "missing_ids_in_test": len(train_ids - test_ids),
    }
    if common:
        tr_part = train_df.assign(
            _id=train_df[ID_COL].astype(str).str.strip()
        ).set_index("_id")
        te_part = test_df.assign(_id=test_df[ID_COL].astype(str).str.strip()).set_index(
            "_id"
        )
        deltas = (
            _numeric_series(te_part.loc[common], TIME_COL).to_numpy()
            - _numeric_series(tr_part.loc[common], TIME_COL).to_numpy()
        )
        comparison["data16_shift"] = {
            "min": float(np.min(deltas)),
            "median": float(np.median(deltas)),
            "max": float(np.max(deltas)),
        }
        comparison["add2_median_train"] = _basic_numeric_stats(
            _numeric_series(train_df, "add2")
        )["median"]
        comparison["add2_median_test"] = _basic_numeric_stats(
            _numeric_series(test_df, "add2")
        )["median"]

    result: dict[str, Any] = {
        "label_ignored_for_test": True,
        "train": _dataset_stats(train_df, include_label=True),
        "test": _dataset_stats(test_df, include_label=False),
        "comparison": comparison,
        "split_preview": _split_preview(train_df),
    }
    return to_jsonable(result)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI для scripts/eda.py."""
    parser = argparse.ArgumentParser(
        prog="eda", description="EDA for T and T+1 snapshots"
    )
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        result = run_eda(args.train, args.test)
    except Exception as exc:
        print(f"EDA failed: {exc}")
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0
