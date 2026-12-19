"""Input snapshot validation, anomaly handling and drift report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ditmos.features import canonical_category
from ditmos.schema import (
    ADD_COLS,
    CAT_MISSING,
    DATA_COLS,
    ID_COL,
    REQUIRED_SNAPSHOT_COLUMNS,
    TIME_COL,
)
from ditmos.utils import hash_id, to_jsonable

DEFAULT_THRESHOLDS: dict[str, float] = {
    "unknown_to_model_ratio": 0.05,
    "new_vs_train_ratio": 0.2,
    "category_tv_distance": 0.25,
    "numeric_median_iqr_shift": 0.5,
    "nonzero_share_shift": 0.1,
    "missing_ratio_increase": 0.1,
    "anomaly_row_ratio": 0.05,
}

NUMERIC_COLS = DATA_COLS + ADD_COLS


@dataclass
class ValidationReport:
    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    verdict: str = "accepted"
    triggered_conditions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "errors": self.errors,
                "warnings": self.warnings,
                "metrics": self.metrics,
                "verdict": self.verdict,
                "triggered_conditions": self.triggered_conditions,
            }
        )

    @classmethod
    def accepted_empty(cls) -> "ValidationReport":
        return cls(verdict="accepted")


def _row_indices(mask: pd.Series) -> list[int]:
    idx = np.flatnonzero(mask.to_numpy())
    return [int(i) for i in idx[:20]]


def _issue(
    code: str,
    message: str,
    *,
    column: str | None = None,
    rows: list[int] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "message": message}
    if column is not None:
        out["column"] = column
    if rows is not None:
        out["rows"] = rows
        out["count"] = len(rows)
    out.update(extra)
    return out


def _breach(
    metric: str,
    column: str | None,
    observed: Any,
    threshold: Any,
    reference: Any = None,
    strict: bool = False,
) -> dict[str, Any]:
    item = _issue(
        "drift_threshold_exceeded",
        f"metric {metric} exceeded threshold",
        column=column,
        metric=metric,
        observed=observed,
        threshold=threshold,
        reference=reference,
        severity="error" if strict else "warning",
    )
    return item


def validate_snapshot(
    df: pd.DataFrame | None,
    *,
    required_columns: Sequence[str] = REQUIRED_SNAPSHOT_COLUMNS,
    fit_categories: dict[str, Sequence[str]] | None = None,
    reference_stats: dict[str, Any] | None = None,
    strict: bool = False,
    thresholds: dict[str, float] | None = None,
    dropped_columns: Sequence[str] | None = None,
    duplicate_headers: Sequence[str] | None = None,
    read_error: str | None = None,
) -> tuple[ValidationReport, pd.DataFrame | None]:
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update({k: float(v) for k, v in thresholds.items()})
    required = list(required_columns)
    warnings: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    triggered: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    for col in dropped_columns or []:
        warnings.append(
            _issue("ignored_column", f"column '{col}' is ignored", column=col)
        )

    if read_error:
        errors.append(_issue("read_error", read_error))
        return (
            ValidationReport(errors=errors, warnings=warnings, verdict="rejected"),
            None,
        )
    if duplicate_headers:
        errors.append(
            _issue(
                "duplicate_header",
                "duplicate column headers detected",
                rows=[],
                columns=list(duplicate_headers),
            )
        )
        return (
            ValidationReport(errors=errors, warnings=warnings, verdict="rejected"),
            None,
        )
    if df is None or not isinstance(df, pd.DataFrame):
        errors.append(_issue("read_error", "no input table"))
        return (
            ValidationReport(errors=errors, warnings=warnings, verdict="rejected"),
            None,
        )

    # Missing required columns
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        for c in missing_cols:
            errors.append(
                _issue("missing_column", f"required column '{c}' is missing", column=c)
            )
        return (
            ValidationReport(errors=errors, warnings=warnings, verdict="rejected"),
            None,
        )

    # Extra columns (label is always ignored; dropped_columns may list it)
    known = set(required) | set(dropped_columns or []) | {"label"}
    for col in df.columns:
        if col not in known:
            warnings.append(
                _issue("ignored_extra_column", f"column '{col}' is ignored", column=col)
            )
    if "label" in df.columns and "label" not in (dropped_columns or []):
        warnings.append(
            _issue("ignored_column", "column 'label' is ignored", column="label")
        )

    n = len(df)
    metrics["rows"] = n

    # id normalization
    raw_ids = df[ID_COL]
    id_str = raw_ids.map(lambda v: "" if pd.isna(v) else str(v).strip())
    empty_id = id_str == ""
    if empty_id.any():
        errors.append(
            _issue(
                "empty_id",
                "empty id values",
                column=ID_COL,
                rows=_row_indices(empty_id),
            )
        )
    dup_id = id_str.duplicated(keep=False) & ~empty_id
    if dup_id.any():
        errors.append(
            _issue(
                "duplicate_id",
                "duplicate ids after normalization",
                column=ID_COL,
                rows=_row_indices(dup_id),
            )
        )

    clean = pd.DataFrame(index=df.index)
    clean[ID_COL] = id_str

    # Numeric coercion & structural checks
    for col in NUMERIC_COLS:
        raw = df[col]
        num = pd.to_numeric(raw, errors="coerce")
        raw_str = raw.astype("string").str.strip()
        nonempty = raw.notna() & (raw_str != "") & (~raw_str.str.lower().isin(["nan"]))
        invalid = nonempty & num.isna()
        if invalid.any():
            errors.append(
                _issue(
                    "invalid_numeric",
                    f"non-numeric value in '{col}'",
                    column=col,
                    rows=_row_indices(invalid),
                )
            )
        num_float = pd.to_numeric(num, errors="coerce").astype(float)
        arr = num_float.to_numpy(dtype=float)
        inf_mask = pd.Series(np.isinf(arr), index=df.index) & ~num_float.isna()
        if inf_mask.any():
            errors.append(
                _issue(
                    "infinite_value",
                    f"infinite value in '{col}'",
                    column=col,
                    rows=_row_indices(inf_mask),
                )
            )
        clean[col] = num_float
        if col == TIME_COL:
            bad_t = num_float.isna() | (num_float <= 0) | inf_mask
            if bad_t.any():
                errors.append(
                    _issue(
                        "invalid_data16",
                        "data16 must be positive finite",
                        column=TIME_COL,
                        rows=_row_indices(bad_t),
                    )
                )

    for flag in [c for c in required if c.startswith("flag")]:
        clean[flag] = df[flag].map(canonical_category)

    if errors:
        return (
            ValidationReport(errors=errors, warnings=warnings, verdict="rejected"),
            None,
        )

    clean = clean[required]

    # Recoverable anomalies
    anomaly_mask = pd.Series(False, index=clean.index)
    for col in NUMERIC_COLS:
        missing = clean[col].isna()
        if missing.any():
            warnings.append(
                _issue(
                    "missing_values",
                    f"missing values in '{col}'",
                    column=col,
                    rows=_row_indices(missing),
                    count=int(missing.sum()),
                    ratio=float(missing.mean()),
                )
            )
        if col != TIME_COL and missing.all():
            warnings.append(
                _issue(
                    "empty_numeric_column",
                    f"column '{col}' is fully empty",
                    column=col,
                    rows=_row_indices(missing),
                    count=int(missing.sum()),
                    ratio=1.0,
                )
            )
    for i in range(1, 19):
        if i == 16:
            continue
        col = f"data{i}"
        raw = clean[col]
        future = raw.notna() & (raw > clean[TIME_COL])
        negative = raw.notna() & (raw < 0)
        if future.any():
            warnings.append(
                _issue(
                    "future_event",
                    f"events after data16 in '{col}' are masked",
                    column=col,
                    rows=_row_indices(future),
                    count=int(future.sum()),
                    ratio=float(future.mean()),
                )
            )
        if negative.any():
            warnings.append(
                _issue(
                    "negative_event",
                    f"negative event timestamps in '{col}' are masked",
                    column=col,
                    rows=_row_indices(negative),
                    count=int(negative.sum()),
                    ratio=float(negative.mean()),
                )
            )
        anomaly_mask = anomaly_mask | future | negative
    anomaly_ratio = float(anomaly_mask.mean()) if n else 0.0
    metrics["anomaly_row_ratio"] = anomaly_ratio

    def record_condition(
        metric_name: str,
        column: str | None,
        observed: Any,
        threshold: Any,
        reference: Any = None,
    ) -> None:
        cond = _breach(
            metric_name, column, observed, threshold, reference, strict=strict
        )
        triggered.append(cond)
        if strict:
            errors.append(cond)
        else:
            warnings.append(cond)

    if anomaly_ratio > th["anomaly_row_ratio"]:
        record_condition(
            "anomaly_row_ratio", None, anomaly_ratio, th["anomaly_row_ratio"], 0.0
        )

    # New ids relative to full T hashes
    if reference_stats is not None and "known_id_hashes" in reference_stats:
        known = set(reference_stats.get("known_id_hashes") or [])
        hashes = id_str.map(hash_id)
        new_mask = ~hashes.isin(known)
        new_count = int(new_mask.sum())
        new_ratio = float(new_mask.mean()) if n else 0.0
        metrics["new_ids_count"] = new_count
        metrics["new_ids_ratio"] = new_ratio
        if new_count > 0:
            warnings.append(
                _issue(
                    "new_ids",
                    "new device ids absent from training snapshot",
                    column=ID_COL,
                    rows=_row_indices(new_mask),
                    count=new_count,
                    ratio=new_ratio,
                )
            )

    # Category drift
    ref_cat = (reference_stats or {}).get("category_frequencies", {})
    fit_cats = fit_categories or {}
    # flag18 — числовая производная data12 - data9, поэтому категориальный drift к нему не применяем.
    only_flags = [c for c in required if c.startswith("flag") and c != "flag18"]
    for flag in only_flags:
        values = clean[flag]
        nonmissing = values != CAT_MISSING
        flag_metrics: dict[str, Any] = {}
        missing_cat_mask = values == CAT_MISSING
        if missing_cat_mask.any():
            warnings.append(
                _issue(
                    "missing_category",
                    f"missing categorical values in '{flag}'",
                    column=flag,
                    rows=_row_indices(missing_cat_mask),
                    count=int(missing_cat_mask.sum()),
                    ratio=float(missing_cat_mask.mean()) if n else 0.0,
                )
            )
        if flag in fit_cats:
            fit_set = set(str(x) for x in fit_cats.get(flag, []))
            unknown_mask = nonmissing & ~values.isin(fit_set)
            u_count = int(unknown_mask.sum())
            u_ratio = float(u_count / n) if n else 0.0
            flag_metrics["unknown_to_model_count"] = u_count
            flag_metrics["unknown_to_model_ratio"] = u_ratio
            if u_count > 0:
                warnings.append(
                    _issue(
                        "unknown_category",
                        f"unknown categories in '{flag}'",
                        column=flag,
                        rows=_row_indices(unknown_mask),
                        count=u_count,
                        ratio=u_ratio,
                    )
                )
                if u_ratio > th["unknown_to_model_ratio"]:
                    record_condition(
                        "unknown_to_model_ratio",
                        flag,
                        u_ratio,
                        th["unknown_to_model_ratio"],
                        0.0,
                    )
        if flag in ref_cat and ref_cat[flag] is not None:
            ref_freq = {str(k): float(v) for k, v in ref_cat[flag].items()}
            ref_set = set(ref_freq)
            new_mask = nonmissing & ~values.isin(ref_set)
            n_count = int(new_mask.sum())
            n_ratio = float(n_count / n) if n else 0.0
            flag_metrics["new_vs_train_count"] = n_count
            flag_metrics["new_vs_train_ratio"] = n_ratio
            if n_count > 0:
                warnings.append(
                    _issue(
                        "new_category",
                        f"categories new relative to full train in '{flag}'",
                        column=flag,
                        rows=_row_indices(new_mask),
                        count=n_count,
                        ratio=n_ratio,
                    )
                )
                if n_ratio > th["new_vs_train_ratio"]:
                    record_condition(
                        "new_vs_train_ratio",
                        flag,
                        n_ratio,
                        th["new_vs_train_ratio"],
                        0.0,
                    )
            obs_counts = (
                values.value_counts(normalize=True) if n else pd.Series(dtype=float)
            )
            obs_freq = {str(k): float(v) for k, v in obs_counts.items()}
            union = set(ref_freq) | set(obs_freq)
            tv = 0.5 * sum(
                abs(obs_freq.get(k, 0.0) - ref_freq.get(k, 0.0)) for k in union
            )
            flag_metrics["category_tv_distance"] = float(tv)
            if tv > th["category_tv_distance"]:
                record_condition(
                    "category_tv_distance",
                    flag,
                    float(tv),
                    th["category_tv_distance"],
                    0.0,
                )
        if flag_metrics:
            metrics[flag] = flag_metrics

    # Numeric drift
    ref_num = (reference_stats or {}).get("numeric", {})
    for col, ref in ref_num.items():
        if col not in clean.columns:
            continue
        cur = clean[col].astype(float)
        cur_missing_ratio = float(cur.isna().mean()) if n else 0.0
        ref_missing_ratio = float(ref.get("missing_ratio", 0.0))
        col_metrics: dict[str, Any] = {
            "missing_ratio": cur_missing_ratio,
            "reference_missing_ratio": ref_missing_ratio,
        }
        if cur_missing_ratio - ref_missing_ratio > th["missing_ratio_increase"]:
            record_condition(
                "missing_ratio_increase",
                col,
                cur_missing_ratio - ref_missing_ratio,
                th["missing_ratio_increase"],
                ref_missing_ratio,
            )
        ref_min = ref.get("min")
        ref_max = ref.get("max")
        if (
            col in ADD_COLS
            and ref_min is not None
            and ref_max is not None
            and cur.notna().any()
        ):
            out_mask = cur.notna() & ((cur < float(ref_min)) | (cur > float(ref_max)))
            oob_count = int(out_mask.sum())
            if oob_count > 0:
                warnings.append(
                    _issue(
                        "out_of_range_add",
                        f"values outside training range in '{col}'",
                        column=col,
                        rows=_row_indices(out_mask),
                        count=oob_count,
                        ratio=float(oob_count / n) if n else 0.0,
                        min=float(ref_min),
                        max=float(ref_max),
                    )
                )
            col_metrics["out_of_range_count"] = oob_count
            col_metrics["out_of_range_ratio"] = float(oob_count / n) if n else 0.0
        if cur.notna().any():
            cur_med = float(np.nanmedian(cur.to_numpy(dtype=float)))
            ref_med = float(ref.get("median", 0.0))
            ref_iqr = float(ref.get("iqr", 0.0))
            if ref_iqr > 0:
                shift = abs(cur_med - ref_med) / ref_iqr
            else:
                shift = 0.0 if cur_med == ref_med else float("inf")
            cur_nonzero = float(((cur != 0) & cur.notna()).mean()) if n else 0.0
            ref_nonzero = float(ref.get("nonzero_share", 0.0))
            col_metrics.update(
                {
                    "median": cur_med,
                    "median_shift_iqr": shift,
                    "nonzero_share": cur_nonzero,
                    "reference_nonzero_share": ref_nonzero,
                }
            )
            if shift > th["numeric_median_iqr_shift"]:
                record_condition(
                    "median_shift_iqr",
                    col,
                    shift,
                    th["numeric_median_iqr_shift"],
                    ref_med,
                )
            if ref_nonzero == 0.0:
                triggered_nonzero = cur_nonzero > 0.0
            else:
                triggered_nonzero = (
                    abs(cur_nonzero - ref_nonzero) > th["nonzero_share_shift"]
                )
            if triggered_nonzero:
                record_condition(
                    "nonzero_share_shift",
                    col,
                    cur_nonzero,
                    th["nonzero_share_shift"],
                    ref_nonzero,
                )
        else:
            col_metrics.update(
                {"median": None, "median_shift_iqr": None, "nonzero_share": 0.0}
            )
        metrics.setdefault("numeric", {})[col] = col_metrics

    metrics["thresholds"] = dict(th)

    if errors:
        verdict = "rejected"
        clean_out = None
    elif warnings:
        verdict = "accepted_with_warnings"
        clean_out = clean
    else:
        verdict = "accepted"
        clean_out = clean

    report = ValidationReport(
        errors=errors,
        warnings=warnings,
        metrics=metrics,
        verdict=verdict,
        triggered_conditions=triggered,
    )
    return report, clean_out
