import json

import numpy as np
import pandas as pd
import pytest

from ditmos.schema import DATA_COLS, FEATURE_SOURCE_COLS, REQUIRED_SNAPSHOT_COLUMNS
from ditmos.utils import hash_id
from ditmos.validation import (
    DEFAULT_THRESHOLDS,
    ValidationReport,
    validate_snapshot,
)


def _row(**overrides) -> dict:
    row: dict = {"id": "id0"}
    for c in DATA_COLS:
        row[c] = 0
    row["data16"] = 100
    for i in range(1, 20):
        row[f"flag{i}"] = "0"
    row["add1"] = 0.0
    row["add2"] = 0.0
    row.update(overrides)
    return row


def _df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _validate(df, **kwargs):
    params = dict(
        required_columns=list(REQUIRED_SNAPSHOT_COLUMNS),
        fit_categories=None,
        reference_stats=None,
        strict=False,
        thresholds=dict(DEFAULT_THRESHOLDS),
    )
    params.update(kwargs)
    return validate_snapshot(df, **params)


def _reference(
    add2_median=100.0,
    add2_iqr=10.0,
    data15_nonzero=0.0,
    flag1_freq=None,
    known_ids=None,
):
    return {
        "numeric": {
            "add2": {
                "median": add2_median,
                "iqr": add2_iqr,
                "missing_ratio": 0.0,
                "nonzero_share": 1.0,
            },
            "data15": {
                "median": 0.0,
                "iqr": 0.0,
                "missing_ratio": 0.0,
                "nonzero_share": data15_nonzero,
            },
        },
        "category_frequencies": {"flag1": dict(flag1_freq or {"0": 1.0})},
        "known_id_hashes": list(known_ids or [hash_id("id0")]),
    }


def test_missing_required_column_rejected():
    df = _df([_row()]).drop(columns=["data7"])
    report, clean = _validate(df)
    assert report.verdict == "rejected"
    assert clean is None
    assert any(
        e["code"] == "missing_column" and e["column"] == "data7" for e in report.errors
    )


def test_structural_errors_read_and_header():
    df = _df([_row()])
    report, clean = _validate(df, read_error="empty file")
    assert report.verdict == "rejected" and clean is None
    assert report.errors[0]["code"] == "read_error"

    report2, clean2 = _validate(df, duplicate_headers=["id"])
    assert report2.verdict == "rejected" and clean2 is None
    assert report2.errors[0]["code"] == "duplicate_header"


def test_empty_and_duplicate_ids_rejected_after_strip():
    df = _df([_row(id=" a "), _row(id="a"), _row(id="")])
    report, clean = _validate(df)
    assert report.verdict == "rejected" and clean is None
    codes = {e["code"] for e in report.errors}
    assert "duplicate_id" in codes and "empty_id" in codes


def test_invalid_numeric_inf_and_invalid_data16():
    df = _df([_row(data16="abc")])
    report, clean = _validate(df)
    assert report.verdict == "rejected" and clean is None
    assert any(
        e["code"] in {"invalid_numeric", "invalid_data16"} and e["column"] == "data16"
        for e in report.errors
    )

    df2 = _df([_row(add2="inf")])
    report2, _ = _validate(df2)
    assert any(
        e["code"] == "infinite_value" and e["column"] == "add2" for e in report2.errors
    )

    for bad in [0, -5, None]:
        df3 = _df([_row(data16=bad)])
        report3, _ = _validate(df3)
        assert report3.verdict == "rejected"

    df4 = _df([_row(add2="not-a-number")])
    report4, _ = _validate(df4)
    assert any(
        e["code"] == "invalid_numeric" and e["column"] == "add2" for e in report4.errors
    )


def test_missing_column_vs_fully_empty_numeric_column():
    df_missing = _df([_row()]).drop(columns=["add2"])
    report_m, clean_m = _validate(df_missing)
    assert report_m.verdict == "rejected" and clean_m is None
    assert any(
        e["code"] == "missing_column" and e["column"] == "add2" for e in report_m.errors
    )

    df_empty = _df([_row(add2=None), _row(id="id1", add2=None)])
    report_e, clean_e = _validate(df_empty, reference_stats=_reference())
    assert report_e.verdict != "rejected"
    assert clean_e is not None
    codes = [w["code"] for w in report_e.warnings]
    assert "empty_numeric_column" in codes
    assert any(
        w["code"] == "missing_values" and w["column"] == "add2"
        for w in report_e.warnings
    )


def test_label_and_extra_columns_ignored_and_dropped():
    df = _df([_row(label=1, extra="x"), _row(id="id1", label=0, extra="y")])
    df["Unnamed: 0"] = [0, 1]
    report, clean = _validate(
        df, dropped_columns=["label"], reference_stats=_reference()
    )
    assert report.verdict in {"accepted", "accepted_with_warnings"}
    assert clean is not None
    assert "label" not in clean.columns and "extra" not in clean.columns
    codes = {(w["code"], w["column"]) for w in report.warnings}
    assert ("ignored_column", "label") in codes
    assert ("ignored_extra_column", "extra") in codes
    assert ("ignored_extra_column", "Unnamed: 0") in codes


def test_recoverable_anomalies_and_metrics():
    df = _df(
        [
            _row(id="new1", data7=-5, data2=150),
            _row(id="new2", flag1="b"),
            _row(id="new3", flag1="zzz"),
        ]
    )
    report, clean = _validate(
        df,
        fit_categories={"flag1": ["a"]},
        reference_stats=_reference(
            flag1_freq={"a": 0.8, "b": 0.2}, known_ids=[hash_id("id0")]
        ),
        thresholds={
            "unknown_to_model_ratio": 0.9,
            "new_vs_train_ratio": 0.9,
            "category_tv_distance": 0.99,
            "numeric_median_iqr_shift": 99.0,
            "nonzero_share_shift": 99.0,
            "missing_ratio_increase": 99.0,
            "anomaly_row_ratio": 0.99,
        },
    )
    assert clean is not None
    codes = [w["code"] for w in report.warnings]
    assert "negative_event" in codes and "future_event" in codes
    neg_w = next(w for w in report.warnings if w["code"] == "negative_event")
    assert neg_w["count"] == 1
    assert report.metrics["new_ids_count"] == 3
    assert (
        report.metrics["flag1"]["unknown_to_model_count"] == 3
    )  # 0, b, zzz are absent from fit categories [a]
    assert (
        report.metrics["flag1"]["new_vs_train_count"] == 2
    )  # 0 and zzz are absent from full-train frequencies


def test_drift_boundary_exactly_at_threshold_is_not_exceeded_above_is_warning_and_strict_error():
    ref = _reference(add2_median=100.0, add2_iqr=10.0)
    exact = _df([_row(id="id0", add2=105.0), _row(id="id1", add2=105.0)])
    report_exact, clean_exact = _validate(exact, reference_stats=ref)
    assert clean_exact is not None
    assert not any(
        w.get("code") == "drift_threshold_exceeded" for w in report_exact.warnings
    )

    above = _df([_row(id="id0", add2=105.1), _row(id="id1", add2=105.1)])
    report_soft, _ = _validate(above, reference_stats=ref)
    assert report_soft.verdict == "accepted_with_warnings"
    drift_warnings = [
        w for w in report_soft.warnings if w.get("code") == "drift_threshold_exceeded"
    ]
    assert drift_warnings and any(
        w["metric"] == "median_shift_iqr" and w["column"] == "add2"
        for w in drift_warnings
    )
    assert report_soft.triggered_conditions

    report_strict, clean_strict = _validate(above, reference_stats=ref, strict=True)
    assert report_strict.verdict == "rejected"
    assert clean_strict is None
    assert any(
        e.get("code") == "drift_threshold_exceeded" for e in report_strict.errors
    )


def test_future_nonzero_in_zero_column_triggers_drift_from_zero():
    ref = _reference(data15_nonzero=0.0)
    df = _df([_row(id="id0", data15=50), _row(id="id1")])
    report, _ = _validate(df, reference_stats=ref)
    assert report.verdict in {"accepted_with_warnings", "rejected"}
    conds = [
        c
        for c in report.triggered_conditions
        if c["metric"] == "nonzero_share_shift" and c["column"] == "data15"
    ]
    assert conds and conds[0]["reference"] == 0.0 and conds[0]["observed"] > 0


def test_category_frequency_divergence_triggers_drift():
    ref = _reference(flag1_freq={"a": 1.0})
    df = _df([_row(id="id0", flag1="a"), _row(id="id1", flag1="b")])
    report, _ = _validate(df, reference_stats=ref)
    conds = [
        c
        for c in report.triggered_conditions
        if c["metric"] == "category_tv_distance" and c["column"] == "flag1"
    ]
    assert conds and abs(conds[0]["observed"] - 0.5) < 1e-12


def test_report_json_serializable_with_nulls_not_nan():
    df = _df([_row(id="id0", add2=None)])
    report, _ = _validate(df, reference_stats=_reference())
    payload = report.to_dict()
    text = json.dumps(payload, allow_nan=False)
    parsed = json.loads(text)
    assert parsed["verdict"] == report.verdict
    assert isinstance(parsed["metrics"], dict)


def test_report_dataclass_and_thresholds_exposed():
    assert isinstance(DEFAULT_THRESHOLDS, dict)
    report = ValidationReport.accepted_empty()
    assert report.verdict == "accepted"
