import math
from pathlib import Path

import numpy as np
import pandas as pd

from ditmos.features import FeatureTransformer, FLAG_COLS, source_feature_columns
from ditmos.schema import DATA_COLS, FEATURE_SOURCE_COLS


GOLDEN_DIR = Path(__file__).parent / "golden"


def _empty_row() -> dict:
    row: dict = {}
    for c in DATA_COLS:
        row[c] = 0
    for i in range(1, 20):
        row[f"flag{i}"] = "0"
    row["add1"] = 0.0
    row["add2"] = 0.0
    return row


def _row(**overrides) -> dict:
    row = _empty_row()
    row.update(overrides)
    return row


def _train_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.insert(0, "id", [f"id{i}" for i in range(len(df))])
    return df


def test_golden_feature_cases_match_hand_calculated_values():
    cases = pd.read_csv(GOLDEN_DIR / "feature_cases.csv", keep_default_na=True)
    expected = pd.read_csv(GOLDEN_DIR / "feature_expected.csv", keep_default_na=False)
    fit_df = _train_frame(
        [
            _row(data16=100, data7=80, data18=20, flag1="a", add1=0, add2=10),
            _row(data16=50, data7=50, data2=50, data18=50, flag1="b", add1=1, add2=1),
        ]
    )
    tr = FeatureTransformer().fit(fit_df)
    rows = []
    case_ids = cases["case_id"].tolist()
    for _, case in cases.iterrows():
        row = _empty_row()
        row["data16"] = case["data16"]
        row["data7"] = case["data7"]
        row["data2"] = case["data2"]
        row["data18"] = case["data18"]
        row["flag1"] = case["flag1"]
        row["add1"] = np.nan if pd.isna(case["add1"]) else case["add1"]
        row["add2"] = np.nan if pd.isna(case["add2"]) else case["add2"]
        rows.append(row)
    out = tr.transform(pd.DataFrame(rows))
    out.index = case_ids
    for _, exp in expected.iterrows():
        actual = out.loc[exp["case_id"], exp["feature"]]
        if exp["expected"] == "nan":
            assert pd.isna(
                actual
            ), f"{exp['case_id']}.{exp['feature']} expected NaN, got {actual}"
        else:
            expected_val = float(exp["expected"])
            assert math.isclose(
                float(actual), expected_val, rel_tol=0, abs_tol=1e-10
            ), (
                exp["case_id"],
                exp["feature"],
                actual,
                expected_val,
            )


def test_transform_is_deterministic_and_ignores_id_label_and_extra_columns():
    df = _train_frame(
        [
            _row(data16=100, data7=80, data18=20, flag1="a", add1=0, add2=10),
            _row(data16=120, data7=0, data18=10, flag1="b", add1=5, add2=2),
        ]
    )
    tr = FeatureTransformer().fit(df)
    a = tr.transform(df)
    b = tr.transform(df.copy())
    pd.testing.assert_frame_equal(a, b)
    with_ids = df.copy()
    with_ids["id"] = ["changed1", "changed2"]
    with_ids["label"] = [1, 0]
    with_ids["extra"] = ["x", "y"]
    c = tr.transform(with_ids)
    pd.testing.assert_frame_equal(a, c)


def test_unknown_category_and_negative_flag18_numeric_are_handled():
    train_df = _train_frame(
        [
            _row(data16=100, flag1="a", flag18=-22698),
            _row(data16=100, flag1="a", flag18=-22698),
            _row(data16=100, flag1="a", flag18=-22698),
        ]
    )
    tr = FeatureTransformer().fit(train_df)
    out = tr.transform(
        pd.DataFrame(
            [
                _row(data16=100, flag1="never_seen", flag18=-99999),
                _row(data16=100, flag1="a", flag18=-22698),
            ]
        )
    )
    assert out.loc[0, "flag1=<UNKNOWN>"] == 1
    assert out.loc[0, "flag18_value"] == -99999
    assert out.loc[1, "flag1=a"] == 1
    assert out.loc[1, "flag18_value"] == -22698
    assert out.loc[1, "flag1=<UNKNOWN>"] == 0
    assert not any(c.startswith("flag18=") for c in out.columns)


def _scalar_reference(rows: list[dict]) -> pd.DataFrame:
    """Independent scalar reference for risky numeric transforms."""
    records = []
    for row in rows:
        data16 = float(row["data16"])
        recs: dict = {}
        valid_count = future_count = negative_count = 0
        recencies = []
        valid_raws = []
        for i in range(1, 16):
            c = f"data{i}"
            val = row[c]
            is_missing = val is None or (isinstance(val, float) and math.isnan(val))
            raw = 0.0 if is_missing else float(val)
            has = 1.0 if raw != 0 else 0.0
            future = 1.0 if raw > data16 else 0.0
            negative = 1.0 if raw < 0 else 0.0
            valid = 1.0 if (raw > 0 and raw <= data16) else 0.0
            rec = data16 - raw if valid else float("nan")
            recs[f"{c}_has"] = has
            recs[f"{c}_valid"] = valid
            recs[f"{c}_future"] = future
            recs[f"{c}_negative"] = negative
            recs[f"{c}_recency"] = rec
            if valid:
                valid_count += 1
                recencies.append(rec)
                valid_raws.append(raw)
            future_count += int(future)
            negative_count += int(negative)
        recs["event_count_valid"] = float(valid_count)
        recs["event_count_future"] = float(future_count)
        recs["event_count_negative"] = float(negative_count)
        recs["recency_min"] = min(recencies) if recencies else float("nan")
        recs["recency_max"] = max(recencies) if recencies else float("nan")
        recs["recency_mean"] = (
            sum(recencies) / len(recencies) if recencies else float("nan")
        )
        recs["last_event_recency"] = (
            data16 - max(valid_raws) if valid_raws else float("nan")
        )
        val18 = row["data18"]
        missing18 = val18 is None or (isinstance(val18, float) and math.isnan(val18))
        raw18 = 0.0 if missing18 else float(val18)
        valid18 = raw18 > 0 and raw18 <= data16
        recs["data18_valid"] = 1.0 if valid18 else 0.0
        recs["data18_future"] = 1.0 if (not missing18 and raw18 > data16) else 0.0
        recs["data18_negative"] = 1.0 if (not missing18 and raw18 < 0) else 0.0
        recs["device_age"] = (data16 - raw18) if valid18 else float("nan")
        recs["flag18_value"] = float(row["flag18"])
        add1 = row["add1"]
        add1_missing = add1 is None or (isinstance(add1, float) and math.isnan(add1))
        if add1_missing:
            recs["add1_log"] = float("nan")
            recs["add1_is_zero"] = 0.0
            recs["add1_missing"] = 1.0
        else:
            add1 = float(add1)
            recs["add1_log"] = math.log1p(add1) if add1 >= 0 else float("nan")
            recs["add1_is_zero"] = 1.0 if add1 == 0 else 0.0
            recs["add1_missing"] = 0.0
        records.append(recs)
    return pd.DataFrame(records)


def test_numeric_features_match_independent_scalar_reference():
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(100):
        data16 = int(rng.integers(50, 200))
        row = _empty_row()
        row["data16"] = data16
        for i in [1, 2, 4, 7, 8, 12, 15]:
            v = int(rng.integers(0, 250))
            if rng.random() < 0.15:
                v = -v
            row[f"data{i}"] = v
        row["data18"] = int(rng.integers(0, 250))
        row["add1"] = float(rng.choice([0, 0.5, 3, 100]))
        row["add2"] = float(rng.normal(5000, 1000))
        rows.append(row)
    df = pd.DataFrame(rows)
    tr = FeatureTransformer().fit(df)
    out = tr.transform(df)
    ref = _scalar_reference(rows)
    for col in ref.columns:
        np.testing.assert_allclose(
            out[col].to_numpy(dtype=float),
            ref[col].to_numpy(dtype=float),
            rtol=0,
            atol=1e-10,
            equal_nan=True,
            err_msg=col,
        )


def test_metamorphic_timestamp_shift_preserves_recency():
    base = _empty_row()
    base["data16"] = 100
    base["data7"] = 65
    base["data1"] = 90
    base["data18"] = 20
    shifted = dict(base)
    for c in DATA_COLS:
        if c != "data16" and base[c] != 0:
            shifted[c] = base[c] + 1000
    shifted["data16"] = base["data16"] + 1000
    df = pd.DataFrame([base, shifted])
    tr = FeatureTransformer().fit(df)
    out = tr.transform(df)
    for c in DATA_COLS:
        if c == "data16" or c in {"data17"}:
            continue
        if c == "data18":
            v0 = out.loc[0, "device_age"]
            v1 = out.loc[1, "device_age"]
        else:
            v0 = out.loc[0, f"{c}_recency"]
            v1 = out.loc[1, f"{c}_recency"]
        if pd.isna(v0):
            assert pd.isna(v1), c
        else:
            assert math.isclose(float(v0), float(v1), abs_tol=1e-12), c
    assert out.loc[0, "event_count_valid"] == out.loc[1, "event_count_valid"]


def test_changing_future_event_magnitude_does_not_affect_recency_and_aggregates():
    a = _empty_row()
    a["data16"] = 100
    a["data7"] = 120
    a["data2"] = 90
    b = dict(a)
    b["data7"] = 999
    df = pd.DataFrame([a, b])
    tr = FeatureTransformer().fit(df)
    out = tr.transform(df)
    for col in [
        "data7_recency",
        "data2_recency",
        "event_count_valid",
        "recency_min",
        "recency_max",
        "recency_mean",
    ]:
        assert (pd.isna(out.loc[0, col]) and pd.isna(out.loc[1, col])) or out.loc[
            0, col
        ] == out.loc[1, col]
    assert out.loc[0, "data7_future"] == out.loc[1, "data7_future"] == 1
    assert out.loc[0, "event_count_future"] == out.loc[1, "event_count_future"] == 1


def test_fully_empty_optional_numeric_column_does_not_crash():
    df = _train_frame([_row(data16=100, add1=np.nan), _row(data16=101, add1=np.nan)])
    tr = FeatureTransformer().fit(df)
    out = tr.transform(df)
    assert (
        "add2" not in out.columns
    )  # add2 — производная data16/flag19, не модельный признак
    assert out["add1_missing"].tolist() == [1.0, 1.0]


def test_source_feature_columns_constant_excludes_label():
    assert "label" not in source_feature_columns()
    assert "data16" in source_feature_columns()
    assert set(FEATURE_SOURCE_COLS) == set(source_feature_columns())
    assert len(FLAG_COLS) == 19


def test_serialized_transformer_roundtrip(tmp_path):
    import joblib

    df = _train_frame(
        [
            _row(data16=100, data7=80, data18=20, flag1="a", add1=0, add2=10),
            _row(data16=120, data7=0, data18=10, flag1="b", add1=5, add2=2),
        ]
    )
    tr = FeatureTransformer().fit(df)
    expected = tr.transform(df)
    path = tmp_path / "tr.joblib"
    joblib.dump(tr, path)
    loaded = joblib.load(path)
    actual = loaded.transform(df)
    pd.testing.assert_frame_equal(expected, actual)
