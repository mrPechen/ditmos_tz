"""Train-only исследовательские эксперименты (rolling validation, age-balanced, structural)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from ditmos.features import FeatureTransformer
from ditmos.io import read_snapshot_csv
from ditmos.schema import ID_COL, LABEL_COL, TIME_COL
from ditmos.train import compute_metrics
from ditmos.utils import to_jsonable

EVENT_INDICES = list(range(1, 16))


def _cuts_by_fraction(
    sorted_times: np.ndarray, fractions: Sequence[float]
) -> list[int]:
    """Найти границы срезов по квантилям, не разрывая одинаковые data16."""
    n = len(sorted_times)
    group_ends: list[int] = []
    for idx in range(1, n):
        if sorted_times[idx] != sorted_times[idx - 1]:
            group_ends.append(idx)
    group_ends.append(n)
    cuts: list[int] = []
    for frac in fractions:
        target = int(n * frac)
        cut = next((end for end in group_ends if end >= target), n)
        cuts.append(cut)
    # Делаем границы строго возрастающими и в пределах (0, n).
    fixed: list[int] = []
    prev = 0
    for cut in cuts:
        cut = max(cut, prev + 1)
        fixed.append(cut)
        prev = cut
    return fixed


def temporal_rolling_folds(
    df: pd.DataFrame,
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Построить 3 rolling-фолда: fit/calibration/validation по data16.

    Последние 20% отсортированных строк остаются вне rolling-фолдов.
    """
    work = df.copy()
    work[TIME_COL] = pd.to_numeric(work[TIME_COL], errors="coerce")
    work = work.sort_values([TIME_COL, ID_COL], kind="mergesort").reset_index(drop=True)
    cuts = _cuts_by_fraction(work[TIME_COL].to_numpy(), [0.4, 0.5, 0.6, 0.7, 0.8])
    c40, c50, c60, c70, c80 = cuts
    fold_specs = [
        (0, c40, c40, c50, c50, c60),
        (0, c50, c50, c60, c60, c70),
        (0, c60, c60, c70, c70, c80),
    ]
    folds = []
    for f0, f1, c0, c1, v0, v1 in fold_specs:
        fit = work.iloc[f0:f1].copy()
        calib = work.iloc[c0:c1].copy()
        val = work.iloc[v0:v1].copy()
        folds.append((fit, calib, val))
    return folds


def age_balanced_weights(
    age: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: int = 15,
    max_weight: float = 5.0,
) -> np.ndarray:
    """Веса, балансирующие долю классов внутри возрастных групп."""
    age_arr = np.asarray(age, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    valid = np.isfinite(age_arr) & np.isfinite(y_arr)
    weights = np.ones(len(age_arr), dtype=float)
    if valid.sum() == 0:
        return weights
    try:
        bins = pd.qcut(
            age_arr[valid],
            q=min(n_bins, max(2, len(np.unique(age_arr[valid])))),
            duplicates="drop",
        )
    except ValueError:
        bins = pd.Series(["all"] * int(valid.sum()))
    bin_series = pd.Series(bins)
    for key in bin_series.unique():
        bin_idx = np.flatnonzero(valid)[(bin_series == key).to_numpy()]
        p = float(y_arr[bin_idx].mean())
        p = float(np.clip(p, 0.01, 0.99))
        w = np.where(
            y_arr[bin_idx] == 1.0,
            1.0 / (2.0 * p),
            1.0 / (2.0 * (1.0 - p)),
        )
        weights[bin_idx] = np.clip(w, 0.0, max_weight)
    if weights.mean() > 0:
        weights = weights / weights.mean()
    return weights


def structural_features_from_baseline(X: pd.DataFrame) -> pd.DataFrame:
    """Относительные и структурные признаки событий из матрицы схемы 1.1."""
    rec_cols = [f"data{i}_recency" for i in EVENT_INDICES]
    val_cols = [f"data{i}_valid" for i in EVENT_INDICES]
    rec = X[rec_cols].to_numpy(dtype=float)
    valid_raw = X[val_cols].to_numpy(dtype=float) > 0.5
    valid = valid_raw & np.isfinite(rec)
    age = X["device_age"].to_numpy(dtype=float)
    age_safe = np.where(np.isfinite(age) & (age > 0), age, np.nan)
    age_broadcast = age_safe[:, None]

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rel = rec / age_broadcast
        rel_valid = np.where(valid, rel, np.nan)
        rel_min = np.nanmin(rel_valid, axis=1)
        rel_max = np.nanmax(rel_valid, axis=1)
        rel_mean = np.nanmean(rel_valid, axis=1)
        any_valid = valid.sum(axis=1) > 0
        rel_min = np.where(any_valid & np.isfinite(age), rel_min, np.nan)
        rel_max = np.where(any_valid & np.isfinite(age), rel_max, np.nan)
        rel_mean = np.where(any_valid & np.isfinite(age), rel_mean, np.nan)

    features: dict[str, np.ndarray] = {
        "evt_rel_recency_min": rel_min,
        "evt_rel_recency_max": rel_max,
        "evt_rel_recency_mean": rel_mean,
    }
    for q_name, q in [("001", 0.01), ("005", 0.05), ("010", 0.10)]:
        threshold = q * age_broadcast
        count = np.sum(
            valid & np.isfinite(threshold) & (rec <= threshold), axis=1
        ).astype(float)
        features[f"evt_recent_{q_name}_count"] = np.where(
            np.isfinite(age), count, np.nan
        )

    # Покрытие истории событиями: (max recency - min recency) / age при >=2 событиях.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rec_for_min = np.where(valid, rec, np.nan)
        r_min = np.nanmin(rec_for_min, axis=1)
        r_max = np.nanmax(rec_for_min, axis=1)
        coverage = (r_max - r_min) / age_safe
        counts = valid.sum(axis=1)
        features["evt_coverage_rel"] = np.where(
            (counts >= 2) & np.isfinite(coverage), coverage, np.nan
        )

    # Интервалы между соседними наблюдаемыми событиями.
    sorted_rec = np.sort(np.where(valid, rec, np.nan), axis=1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        diffs = np.diff(sorted_rec, axis=1)
        finite_diffs = np.where(np.isfinite(diffs), diffs, np.nan)
        gap_median = np.nanmedian(finite_diffs, axis=1)
        gap_max = np.nanmax(finite_diffs, axis=1)
        has_gap = np.isfinite(gap_median) & (counts >= 2)
        gap_median = np.where(has_gap, gap_median, np.nan)
        gap_max = np.where(np.isfinite(gap_max) & (counts >= 2), gap_max, np.nan)
        features["evt_gap_median_rel"] = gap_median / age_safe
        features["evt_gap_max_rel"] = gap_max / age_safe
        features["evt_last_to_median_gap"] = np.where(
            has_gap & (gap_median > 0), gap_max / gap_median, np.nan
        )
    return pd.DataFrame(features, index=X.index)


def _within_age_metrics(
    age: np.ndarray,
    y: np.ndarray,
    scores: np.ndarray,
    budget: float = 0.05,
) -> dict[str, Any]:
    """Average conditional AUC и lift@5% внутри квартилей возраста."""
    valid = np.isfinite(age) & np.isfinite(y) & np.isfinite(scores)
    if valid.sum() == 0:
        return {"within_age_auc": None, "within_age_lift5": None, "bins": []}
    work = pd.DataFrame({"age": age[valid], "y": y[valid], "p": scores[valid]})
    try:
        q = pd.qcut(work["age"], q=4, duplicates="drop")
    except ValueError:
        q = pd.Series(["all"] * len(work))
    aucs: list[float] = []
    lifts: list[float] = []
    bins: list[dict[str, Any]] = []
    for key in pd.Series(q).unique():
        group = work[(pd.Series(q) == key).to_numpy()]
        if len(group) == 0 or group["y"].nunique() < 2:
            continue
        auc = float(roc_auc_score(group["y"], group["p"]))
        k = max(1, int(np.floor(budget * len(group))))
        top = group.nlargest(k, "p")
        precision = float(top["y"].mean())
        prevalence = float(group["y"].mean())
        lift = precision / prevalence if prevalence > 0 else None
        aucs.append(auc)
        if lift is not None:
            lifts.append(lift)
        bins.append(
            {
                "bin": str(key),
                "rows": int(len(group)),
                "prevalence": prevalence,
                "auc": auc,
                "precision_at_budget": precision,
                "lift_at_budget": lift,
            }
        )
    return {
        "within_age_auc": float(np.mean(aucs)) if aucs else None,
        "within_age_lift5": float(np.mean(lifts)) if lifts else None,
        "bins": bins,
    }


def _evaluate_fold(
    y: np.ndarray,
    age: np.ndarray,
    ids: Sequence[str],
    scores: np.ndarray,
    budget: float = 0.05,
) -> dict[str, Any]:
    met = compute_metrics(y, scores, budget, ids)
    prevalence = float(np.mean(y)) if len(y) else 0.0
    precision = met["precision"]
    lift = (
        float(precision / prevalence)
        if precision is not None and prevalence > 0
        else None
    )
    denom = min(1.0, prevalence / budget) - prevalence if budget > 0 else 0.0
    gain = (
        float((precision - prevalence) / denom)
        if precision is not None and denom > 0
        else None
    )
    wa = _within_age_metrics(age, y, scores, budget=budget)
    return {
        "n_rows": int(len(y)),
        "positive_rate": prevalence,
        "roc_auc": met["roc_auc"],
        "pr_auc": met["pr_auc"],
        "brier": met["brier"],
        "precision_at_budget": precision,
        "recall_at_budget": met["recall"],
        "alert_share": met["alert_share"],
        "lift_at_budget": lift,
        "gain_at_budget": gain,
        "within_age_auc": wa["within_age_auc"],
        "within_age_lift5": wa["within_age_lift5"],
        "within_age_bins": wa["bins"],
    }


def _fit_lgbm(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_calib: pd.DataFrame,
    y_calib: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[Any, IsotonicRegression]:
    params = {
        "n_estimators": 80,
        "learning_rate": 0.07,
        "num_leaves": 31,
        "min_child_samples": 50,
        "n_jobs": 1,
        "verbose": -1,
        "random_state": 42,
    }
    model = LGBMClassifier(**params)
    model.fit(X_fit, y_fit, sample_weight=sample_weight)
    raw_cal = model.predict_proba(X_calib)[:, 1]
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal.fit(raw_cal, y_calib)
    return model, cal


def _predict(model: Any, cal: IsotonicRegression, X: pd.DataFrame) -> np.ndarray:
    raw = model.predict_proba(X)[:, 1]
    return np.clip(cal.predict(raw), 0.0, 1.0)


def run_model_experiments(train_df: pd.DataFrame) -> dict[str, Any]:
    """
    Сравнить на rolling-валидации: baseline 1.1, age-balanced, structural M1/M2.

    Модели и метрики считаются только по train; test label не используется.
    """
    folds = temporal_rolling_folds(train_df)
    candidates = ["baseline_1_1", "age_balanced", "structural_m1", "structural_m2"]
    fold_results: dict[str, list[dict[str, Any]]] = {c: [] for c in candidates}
    for fold_idx, (fit_df, calib_df, val_df) in enumerate(folds, start=1):
        pre = FeatureTransformer().fit(fit_df)
        X_fit = pre.transform(fit_df)
        X_cal = pre.transform(calib_df)
        X_val = pre.transform(val_df)
        y_fit = fit_df[LABEL_COL].to_numpy(dtype=int)
        y_cal = calib_df[LABEL_COL].to_numpy(dtype=int)
        y_val = val_df[LABEL_COL].to_numpy(dtype=int)
        ids_val = val_df[ID_COL].astype(str).tolist()
        age_val = X_val["device_age"].to_numpy(dtype=float)
        age_fit = X_fit["device_age"].to_numpy(dtype=float)

        # M0 baseline
        model, cal = _fit_lgbm(X_fit, y_fit, X_cal, y_cal)
        score = _predict(model, cal, X_val)
        fold_results["baseline_1_1"].append(
            _evaluate_fold(y_val, age_val, ids_val, score)
        )

        # Age-balanced
        weights = age_balanced_weights(age_fit, y_fit)
        model_ab, cal_ab = _fit_lgbm(X_fit, y_fit, X_cal, y_cal, sample_weight=weights)
        score_ab = _predict(model_ab, cal_ab, X_val)
        fold_results["age_balanced"].append(
            _evaluate_fold(y_val, age_val, ids_val, score_ab)
        )

        # Structural features
        S_fit = structural_features_from_baseline(X_fit)
        S_cal = structural_features_from_baseline(X_cal)
        S_val = structural_features_from_baseline(X_val)
        recency_cols = [
            c
            for c in X_fit.columns
            if c.endswith("_recency")
            or c in {"recency_min", "recency_max", "recency_mean", "last_event_recency"}
        ]
        base_static_cols = [c for c in X_fit.columns if c not in recency_cols]
        X_fit_m1 = pd.concat([X_fit[base_static_cols], S_fit], axis=1)
        X_cal_m1 = pd.concat([X_cal[base_static_cols], S_cal], axis=1)
        X_val_m1 = pd.concat([X_val[base_static_cols], S_val], axis=1)
        model_m1, cal_m1 = _fit_lgbm(X_fit_m1, y_fit, X_cal_m1, y_cal)
        score_m1 = _predict(model_m1, cal_m1, X_val_m1)
        fold_results["structural_m1"].append(
            _evaluate_fold(y_val, age_val, ids_val, score_m1)
        )

        X_fit_m2 = pd.concat([X_fit, S_fit], axis=1)
        X_cal_m2 = pd.concat([X_cal, S_cal], axis=1)
        X_val_m2 = pd.concat([X_val, S_val], axis=1)
        model_m2, cal_m2 = _fit_lgbm(X_fit_m2, y_fit, X_cal_m2, y_cal)
        score_m2 = _predict(model_m2, cal_m2, X_val_m2)
        fold_results["structural_m2"].append(
            _evaluate_fold(y_val, age_val, ids_val, score_m2)
        )

    # Сводка по фолдам и заранее зафиксированные критерии кандидата.
    baseline = fold_results["baseline_1_1"]
    summary: dict[str, Any] = {}
    for cand in candidates:
        rows = fold_results[cand]
        means = {
            key: (
                float(np.mean([r[key] for r in rows if r[key] is not None]))
                if any(r[key] is not None for r in rows)
                else None
            )
            for key in [
                "roc_auc",
                "pr_auc",
                "brier",
                "precision_at_budget",
                "recall_at_budget",
                "lift_at_budget",
                "within_age_auc",
                "within_age_lift5",
            ]
        }
        folds_summary = [
            {
                "fold": i + 1,
                "n_rows": r["n_rows"],
                "positive_rate": r["positive_rate"],
                "roc_auc": r["roc_auc"],
                "brier": r["brier"],
                "precision_at_budget": r["precision_at_budget"],
                "recall_at_budget": r["recall_at_budget"],
                "lift_at_budget": r["lift_at_budget"],
                "within_age_auc": r["within_age_auc"],
                "within_age_lift5": r["within_age_lift5"],
            }
            for i, r in enumerate(rows)
        ]
        entry: dict[str, Any] = {"mean": means, "folds": folds_summary}
        if cand != "baseline_1_1":
            cond_auc_improved = sum(
                1
                for b, c in zip(baseline, rows)
                if c["within_age_auc"] is not None
                and b["within_age_auc"] is not None
                and (c["within_age_auc"] - b["within_age_auc"]) >= 0.01
            )
            cond_lift_improved = sum(
                1
                for b, c in zip(baseline, rows)
                if c["within_age_lift5"] is not None
                and b["within_age_lift5"] is not None
                and b["within_age_lift5"] > 0
                and (c["within_age_lift5"] / b["within_age_lift5"] - 1.0) >= 0.05
            )
            global_lift_change = (
                (means["lift_at_budget"] / baseline[0]["lift_at_budget"] - 1.0)
                if means["lift_at_budget"] is not None and baseline[0]["lift_at_budget"]
                else None
            )
            brier_change = (
                means["brier"] - float(np.mean([r["brier"] for r in baseline]))
                if means["brier"] is not None
                else None
            )
            criteria = {
                "conditional_auc_improved_folds": int(cond_auc_improved),
                "conditional_lift_improved_folds": int(cond_lift_improved),
                "mean_within_age_auc_delta": (
                    means["within_age_auc"]
                    - float(np.mean([r["within_age_auc"] for r in baseline]))
                    if means["within_age_auc"] is not None
                    else None
                ),
                "mean_within_age_lift_delta_rel": (
                    means["within_age_lift5"]
                    / float(np.mean([r["within_age_lift5"] for r in baseline]))
                    - 1.0
                    if means["within_age_lift5"] is not None
                    else None
                ),
                "mean_global_lift_delta_rel": global_lift_change,
                "brier_degradation": brier_change,
                "pass_rule": bool(
                    (cond_auc_improved >= 2 or cond_lift_improved >= 2)
                    and (global_lift_change is None or global_lift_change >= -0.05)
                    and (brier_change is None or brier_change <= 0.02)
                ),
            }
            entry["criteria"] = criteria
        summary[cand] = entry
    return to_jsonable(
        {
            "folds": len(folds),
            "candidate_criteria": (
                "improvement conditional AUC >=0.01 or conditional lift@5 >=5% "
                "on >=2 of 3 folds; global lift drop <=5%; Brier degradation <=0.02"
            ),
            "candidates": summary,
        }
    )


def run_model_experiments_from_path(train_path: str | Path) -> dict[str, Any]:
    """Прочитать train и запустить исследовательские эксперименты (без test label)."""
    read = read_snapshot_csv(train_path, include_label=True)
    if read.read_error or read.df is None:
        raise ValueError(f"cannot read train CSV: {read.read_error}")
    return run_model_experiments(read.df)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI для scripts/model_experiments.py."""
    import argparse

    parser = argparse.ArgumentParser(prog="model_experiments")
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    result = run_model_experiments_from_path(args.train)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0
