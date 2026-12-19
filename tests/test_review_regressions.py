import numpy as np
import pandas as pd

from conftest import make_mini_batch, make_row
from ditmos.io import read_snapshot_csv
from ditmos.policy import compute_k
from ditmos.schema import REQUIRED_SNAPSHOT_COLUMNS
from ditmos.utils import hash_id
from ditmos.validation import DEFAULT_THRESHOLDS, validate_snapshot
from ditmos.verify import verify_unlabeled


def test_csv_flag_values_preserve_strings_and_na_like_ids():
    batch = make_mini_batch(6, seed=41)
    batch["flag1"] = ["00", "NA", "NULL", "1", "2", "3"]
    batch.loc[1, "id"] = "NA"
    payload = batch.to_csv(index=False).encode()
    read = read_snapshot_csv(payload, include_label=False)
    assert read.df is not None
    assert read.df["flag1"].tolist() == ["00", "NA", "NULL", "1", "2", "3"]
    assert "NA" in read.df["id"].tolist()


def test_score_independent_of_csv_batch_dtype_inference(tiny_artifact):
    from ditmos.predict import predict_source

    base = make_mini_batch(4, seed=42)
    base["flag1"] = ["00", "1", "2", "3"]
    with_extra = pd.concat(
        [base, pd.DataFrame([{**base.iloc[0].to_dict(), "id": "extra", "flag1": "X"}])],
        ignore_index=True,
    )
    r1, p1 = predict_source(base.to_csv(index=False).encode(), tiny_artifact)
    r2, p2 = predict_source(with_extra.to_csv(index=False).encode(), tiny_artifact)
    assert p1 is not None and p2 is not None
    merged = p1.merge(p2, on="id", suffixes=("_a", "_b"))
    assert len(merged) == len(base)
    np.testing.assert_allclose(merged["score_a"], merged["score_b"], rtol=0, atol=1e-12)


def test_header_csv_error_is_controlled_not_exception():
    long_header = ("a" * 131073 + "\n1\n").encode()
    read = read_snapshot_csv(long_header, include_label=False)
    assert read.df is None
    assert read.read_error


def test_compute_k_extreme_decimal_precision():
    assert compute_k("0.49999999999999999999999999999", 2) == 0
    assert compute_k("0.99999999999999999999999999999", 1) == 0
    assert compute_k("0.5", 2) == 1


def _reference_for_diag():
    return {
        "numeric": {
            "add2": {
                "median": 100.0,
                "iqr": 10.0,
                "min": 90.0,
                "max": 110.0,
                "nonzero_share": 1.0,
                "missing_ratio": 0.0,
            }
        },
        "category_frequencies": {},
        "known_id_hashes": [hash_id("id0")],
    }


def test_single_add_outlier_warning_even_if_median_unchanged():
    rows = [make_row(id=f"id{i}", add2=100.0) for i in range(20)]
    rows[0]["add2"] = 1000.0
    df = pd.DataFrame(rows)
    report, clean = validate_snapshot(
        df,
        required_columns=list(REQUIRED_SNAPSHOT_COLUMNS),
        reference_stats=_reference_for_diag(),
        thresholds={**DEFAULT_THRESHOLDS, "numeric_median_iqr_shift": 100.0},
    )
    assert clean is not None
    median_cond = [
        c for c in report.triggered_conditions if c["metric"] == "median_shift_iqr"
    ]
    assert median_cond == []
    oob = [w for w in report.warnings if w["code"] == "out_of_range_add"]
    assert len(oob) == 1
    assert oob[0]["column"] == "add2" and oob[0]["count"] == 1
    assert oob[0]["min"] == 90.0 and oob[0]["max"] == 110.0


def test_new_ids_and_missing_category_have_explicit_warnings():
    rows = [make_row(id="id0", flag1=np.nan), make_row(id="new_id", flag1="")]
    report, clean = validate_snapshot(
        pd.DataFrame(rows),
        required_columns=list(REQUIRED_SNAPSHOT_COLUMNS),
        reference_stats=_reference_for_diag(),
        thresholds=DEFAULT_THRESHOLDS,
    )
    assert clean is not None
    warnings = report.warnings
    new_id_warnings = [w for w in warnings if w["code"] == "new_ids"]
    assert len(new_id_warnings) == 1 and new_id_warnings[0]["count"] == 1
    missing_cat = [w for w in warnings if w["code"] == "missing_category"]
    assert len(missing_cat) == 1
    assert missing_cat[0]["column"] == "flag1" and missing_cat[0]["count"] == 2


def test_verify_unlabeled_detects_reordered_output(
    tiny_artifact_dir, tmp_path, monkeypatch
):
    import ditmos.verify as verify_module

    batch = make_mini_batch(10, seed=77)
    inp = tmp_path / "t1.csv"
    batch.to_csv(inp, index=False)
    real_predict = verify_module.predict_source

    def shuffled_predict(source, artifact, **kwargs):
        report, pred = real_predict(source, artifact, **kwargs)
        assert pred is not None
        return report, pred.iloc[::-1].reset_index(drop=True)

    monkeypatch.setattr(verify_module, "predict_source", shuffled_predict)
    summary = verify_unlabeled(inp, tiny_artifact_dir)
    assert summary["ok"] is False
    assert summary["checks"]["id_order_matches_input"] is False
