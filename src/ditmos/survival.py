"""Train-only исследование current-status survival и prevalence vs incidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ditmos.io import read_snapshot_csv
from ditmos.schema import LABEL_COL, TIME_COL
from ditmos.train import temporal_split
from ditmos.utils import to_jsonable


def _generate_survival_population(
    n: int,
    seed: int,
    delta: float,
) -> dict[str, np.ndarray]:
    """Сгенерировать независимую популяцию с процессом первого события (экспоненциальный)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, n)
    age = rng.uniform(0.2, 6.0, n)
    rate = np.exp(0.9 * x)
    tau = rng.exponential(scale=1.0 / rate)
    y_prevalence_t = (tau <= age).astype(int)
    y_incident_next = ((tau > age) & (tau <= age + delta)).astype(int)
    return {
        "x": x,
        "age": age,
        "rate": rate,
        "tau": tau,
        "y_t": y_prevalence_t,
        "y_next": y_incident_next,
    }


def fit_current_status_weibull(
    age: np.ndarray,
    covariates: np.ndarray | None = None,
    y: np.ndarray | None = None,
    *,
    l2: float = 1e-4,
) -> dict[str, Any]:
    """
    MLE для current-status Weibull PH: H(a|x)=exp(b0+beta*x)*a^k.

    :param age: возраст устройств
    :param covariates: матрица ковариат (n, d) или None
    :param y: бинарный статус «событие уже произошло к возрасту»
    :param l2: L2-регуляризация коэффициентов ковариат
    :return: параметры модели и статус оптимизации
    """
    age_arr = np.clip(np.asarray(age, dtype=float), 1e-9, None)
    y_arr = np.asarray(y, dtype=float)
    if covariates is None:
        cov = np.zeros((len(age_arr), 0), dtype=float)
    else:
        cov = np.asarray(covariates, dtype=float)
        if cov.ndim == 1:
            cov = cov[:, None]
    log_age = np.log(age_arr)
    d = cov.shape[1]

    def nll(theta: np.ndarray) -> float:
        log_k = float(np.clip(theta[0], -5.0, 5.0))
        k = float(np.exp(log_k))
        b0 = float(theta[1])
        beta = theta[2:]
        eta = b0 + (cov @ beta if d else 0.0)
        log_h = np.clip(eta + k * log_age, -30.0, 30.0)
        h = np.exp(log_h)
        # log(1-exp(-H)) численно устойчиво: при малых H ~ log(H)
        log_one_minus = np.where(
            h > 1e-8, np.log(-np.expm1(-h)), np.log(np.maximum(h, 1e-300))
        )
        ll = np.sum(y_arr * log_one_minus - (1.0 - y_arr) * h)
        reg = l2 * float(np.sum(beta**2)) if d else 0.0
        return float(-ll + reg)

    init = np.zeros(2 + d, dtype=float)
    res = minimize(nll, init, method="L-BFGS-B")
    theta = res.x
    beta = [float(v) for v in theta[2:]] if d else []
    return {
        "log_k": float(theta[0]),
        "k": float(np.exp(np.clip(theta[0], -5.0, 5.0))),
        "b0": float(theta[1]),
        "beta": beta,
        "success": bool(res.success),
        "neg_log_likelihood": float(res.fun),
    }


def predict_current_status(
    age: np.ndarray,
    covariates: np.ndarray | None,
    params: dict[str, Any],
) -> np.ndarray:
    """Вернуть F(a|x)=1-exp(-H(a|x)) для параметров Weibull PH."""
    age_arr = np.clip(np.asarray(age, dtype=float), 1e-9, None)
    if covariates is None:
        cov = np.zeros((len(age_arr), 0), dtype=float)
    else:
        cov = np.asarray(covariates, dtype=float)
        if cov.ndim == 1:
            cov = cov[:, None]
    beta = np.asarray(params.get("beta", []), dtype=float)
    eta = float(params["b0"]) + (cov @ beta if len(beta) and cov.shape[1] else 0.0)
    k = float(np.exp(np.clip(params["log_k"], -5.0, 5.0)))
    h = np.exp(np.clip(eta + k * np.log(age_arr), -30.0, 30.0))
    return 1.0 - np.exp(-h)


def interval_risk_weibull(
    age: np.ndarray,
    covariates: np.ndarray | None,
    params: dict[str, Any],
    delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть (безусловный риск за интервал, условный hazard при выживании до age)."""
    a = np.clip(np.asarray(age, dtype=float), 1e-9, None)
    f_a = predict_current_status(a, covariates, params)
    f_next = predict_current_status(a + float(delta), covariates, params)
    unconditional = np.clip(f_next - f_a, 0.0, 1.0)
    survived = np.clip(1.0 - f_a, 1e-12, 1.0)
    conditional = np.clip((f_next - f_a) / survived, 0.0, 1.0)
    return unconditional, conditional


def run_synthetic_prevalence_incidence(
    n: int = 6000,
    seed: int = 42,
    delta: float = 1.0,
) -> dict[str, Any]:
    """
    Синтетическое сравнение prevalence и incidence в равных информационных условиях.

    :param n: размер независимых train и eval выборок
    :param seed: seed генератора
    :param delta: горизонт следующего интервала
    :return: JSON-совместимые метрики
    """
    train_pop = _generate_survival_population(n, seed, delta)
    eval_pop = _generate_survival_population(n, seed + 10_000, delta)

    x_tr, age_tr, yt_tr = train_pop["x"], train_pop["age"], train_pop["y_t"]
    x_ev, age_ev, yt_ev = eval_pop["x"], eval_pop["age"], eval_pop["y_t"]
    y_next = eval_pop["y_next"]

    # Prevalence classifier: признаки (age, x), метка T.
    prev_model = LogisticRegression(max_iter=1000).fit(np.c_[age_tr, x_tr], yt_tr)
    prev_score_t = prev_model.predict_proba(np.c_[age_ev, x_ev])[:, 1]
    prev_score_next = prev_model.predict_proba(np.c_[age_ev + delta, x_ev])[:, 1]
    prev_score_next_with_status = np.where(yt_ev == 1, 0.0, prev_score_next)

    # Fitted current-status Weibull с известной ковариатой x (без истинных параметров).
    fitted = fit_current_status_weibull(age_tr, x_tr[:, None], yt_tr, l2=1e-4)
    f_status = predict_current_status(age_ev, x_ev[:, None], fitted)
    _, cond_fitted = interval_risk_weibull(age_ev, x_ev[:, None], fitted, delta)
    uncond_fitted, _ = interval_risk_weibull(age_ev, x_ev[:, None], fitted, delta)
    fitted_cond_with_status = np.where(yt_ev == 1, 0.0, cond_fitted)

    # Oracle: истинные параметры процесса (k=1, b0=0, beta=0.9).
    cond_oracle = np.where(yt_ev == 1, 0.0, 1.0 - np.exp(-eval_pop["rate"] * delta))

    def auc(y: np.ndarray, score: np.ndarray) -> float | None:
        if len(np.unique(y)) < 2:
            return None
        return float(roc_auc_score(y, score))

    survived_eval = yt_ev == 0
    return to_jsonable(
        {
            "n": int(n),
            "seed": int(seed),
            "delta": float(delta),
            "positive_rate_T": float(yt_ev.mean()),
            "incident_rate_next": float(y_next.mean()),
            "fitted_weibull": fitted,
            "prevalence_model_auc_on_T": auc(yt_ev, prev_score_t),
            "prevalence_model_auc_on_next_incident": auc(y_next, prev_score_next),
            "prevalence_with_status_auc_on_next_incident": auc(
                y_next, prev_score_next_with_status
            ),
            "fitted_survival_auc_on_current_status": auc(yt_ev, f_status),
            "fitted_survival_unconditional_auc_on_next_incident": auc(
                y_next, uncond_fitted
            ),
            "fitted_survival_conditional_auc_on_next_incident": auc(
                y_next, cond_fitted
            ),
            "fitted_survival_with_status_auc_on_next_incident": auc(
                y_next, fitted_cond_with_status
            ),
            "oracle_hazard_auc_on_next_incident": auc(y_next, cond_oracle),
            "survived_only": {
                "rows": int(survived_eval.sum()),
                "incident_rate": (
                    float(y_next[survived_eval].mean()) if survived_eval.any() else None
                ),
                "prevalence_auc": auc(
                    y_next[survived_eval], prev_score_next[survived_eval]
                ),
                "fitted_survival_auc": auc(
                    y_next[survived_eval], cond_fitted[survived_eval]
                ),
                "oracle_auc": auc(y_next[survived_eval], cond_oracle[survived_eval]),
            },
        }
    )


def _age_series(df: pd.DataFrame) -> pd.Series:
    data16 = pd.to_numeric(df[TIME_COL], errors="coerce")
    data18 = pd.to_numeric(df["data18"], errors="coerce")
    return data16 - data18


def _age_table(age: pd.Series, y: pd.Series) -> list[dict[str, Any]]:
    valid = age.notna() & y.notna()
    age_v = age[valid]
    y_v = y[valid]
    if len(age_v) == 0:
        return []
    try:
        bins = pd.qcut(age_v, q=min(10, max(2, age_v.nunique())), duplicates="drop")
    except ValueError:
        bins = pd.Series(["all"] * len(age_v), index=age_v.index)
    out: list[dict[str, Any]] = []
    for key, group_idx in pd.Series(bins, index=age_v.index).groupby(
        bins, observed=True
    ):
        group = y_v.loc[group_idx.index]
        out.append(
            {
                "age_bin": str(key),
                "count": int(len(group)),
                "positive_rate": float(group.mean()),
            }
        )
    return out


def _cohort_stability(df: pd.DataFrame, age: pd.Series, y: pd.Series) -> dict[str, Any]:
    """Возраст-стандартизованные доли позитивов по когортам data18."""
    data18 = pd.to_numeric(df["data18"], errors="coerce")
    valid = age.notna() & y.notna() & data18.notna()
    if valid.sum() == 0 or data18[valid].nunique() < 2:
        return {"cohorts": [], "note": "not enough cohorts"}
    work = pd.DataFrame({"age": age[valid], "y": y[valid], "data18": data18[valid]})
    cohorts = pd.qcut(
        work["data18"], q=min(4, work["data18"].nunique()), duplicates="drop"
    )
    age_bins = pd.qcut(work["age"], q=min(8, work["age"].nunique()), duplicates="drop")
    work["cohort"] = cohorts
    work["age_bin"] = age_bins
    table = work.pivot_table(
        index="cohort", columns="age_bin", values="y", aggfunc="mean", observed=True
    )
    counts = work.pivot_table(
        index="cohort", columns="age_bin", values="y", aggfunc="count", observed=True
    )
    # Общие возрастные бин-ы, где есть данные во всех когортах.
    common_bins = [c for c in table.columns if table[c].notna().all()]
    rows: list[dict[str, Any]] = []
    for cohort in table.index:
        vals = {str(b): float(table.loc[cohort, b]) for b in common_bins}
        raw_rate = float(work.loc[work["cohort"] == cohort, "y"].mean())
        rows.append(
            {
                "data18_bin": str(cohort),
                "count": int(len(work[work["cohort"] == cohort])),
                "raw_positive_rate": raw_rate,
                "age_standardized_rate": (
                    float(np.mean([vals[str(b)] for b in common_bins]))
                    if common_bins
                    else None
                ),
                "age_bin_rates": vals,
            }
        )
    return {
        "cohorts": rows,
        "common_age_bins": [str(b) for b in common_bins],
        "coverage_note": (
            "none" if not common_bins else f"{len(common_bins)} common age bins"
        ),
        "counts_by_bin": {
            str(cohort): {str(b): int(counts.loc[cohort, b]) for b in common_bins}
            for cohort in counts.index
        },
    }


def analyze_current_status(
    df: pd.DataFrame,
    *,
    delta: float = 600.0,
) -> dict[str, Any]:
    """
    Проверить допущения current-status survival на train (только train, без test label).

    :param df: train DataFrame с data16, data18, label
    :param delta: горизонт для примера hazard
    :return: JSON-совместимый отчёт
    """
    y = pd.to_numeric(df[LABEL_COL], errors="coerce")
    age = _age_series(df)
    valid = age.notna() & y.notna() & (age >= 0)
    df_v = df.loc[valid].copy()
    y_v = y.loc[valid].astype(int)
    age_v = age.loc[valid].astype(float)

    age_table = _age_table(age_v, y_v)

    eval_metrics: dict[str, Any] = {
        "brier": None,
        "roc_auc": None,
        "rows": 0,
        "positive_rate": None,
        "weibull_age_only": None,
    }
    hazard_examples: list[dict[str, Any]] = []
    try:
        fit_df, _, eval_df = temporal_split(df_v.assign(**{LABEL_COL: y_v}))
        fit_age = _age_series(fit_df).to_numpy(dtype=float)
        eval_age = _age_series(eval_df).to_numpy(dtype=float)
        y_fit = fit_df[LABEL_COL].to_numpy(dtype=int)
        y_eval = eval_df[LABEL_COL].to_numpy(dtype=int)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(fit_age, y_fit)
        pred_eval = np.clip(iso.predict(eval_age), 0.0, 1.0)
        eval_metrics = {
            "rows": int(len(eval_df)),
            "positive_rate": float(y_eval.mean()),
            "brier": float(np.mean((pred_eval - y_eval) ** 2)),
            "roc_auc": (
                float(roc_auc_score(y_eval, pred_eval))
                if len(np.unique(y_eval)) > 1
                else None
            ),
            "weibull_age_only": None,
        }
        # Weibull current-status age-only.
        weib = fit_current_status_weibull(fit_age, None, y_fit)
        pred_weib = predict_current_status(eval_age, None, weib)
        eval_metrics["weibull_age_only"] = {
            "params": weib,
            "brier": float(np.mean((pred_weib - y_eval) ** 2)),
            "roc_auc": (
                float(roc_auc_score(y_eval, pred_weib))
                if len(np.unique(y_eval)) > 1
                else None
            ),
        }
        # Примеры интервального риска по изотонине и Weibull.
        for q in [0.25, 0.5, 0.75, 0.9]:
            a = float(np.quantile(age_v.to_numpy(dtype=float), q))
            f_a = float(np.clip(iso.predict([a])[0], 0.0, 1.0))
            f_next = float(np.clip(iso.predict([a + delta])[0], 0.0, 1.0))
            denom = max(1.0 - f_a, 1e-12)
            w_a = float(predict_current_status(np.array([a]), None, weib)[0])
            w_next = float(predict_current_status(np.array([a + delta]), None, weib)[0])
            hazard_examples.append(
                {
                    "age_quantile": q,
                    "age": a,
                    "isotonic_F_age": f_a,
                    "isotonic_F_age_plus_delta": f_next,
                    "isotonic_hazard": float(max(0.0, (f_next - f_a) / denom)),
                    "weibull_F_age": w_a,
                    "weibull_F_age_plus_delta": w_next,
                    "weibull_hazard": float(
                        max(0.0, (w_next - w_a) / max(1.0 - w_a, 1e-12))
                    ),
                }
            )
    except ValueError as exc:
        eval_metrics["error"] = str(exc)

    return to_jsonable(
        {
            "rows": int(len(df)),
            "valid_age_rows": int(valid.sum()),
            "age_table": age_table,
            "cohort_stability": _cohort_stability(df, age, y),
            "current_status_eval": eval_metrics,
            "hazard_examples": hazard_examples,
            "assumptions": [
                "label означает первое необратимое событие, наступившее к возрасту data16-data18",
                "возраст является корректной экспозицией риска",
                "когорты устройств сопоставимы, нет существенного выбытия",
                "признаки не являются следствием уже наступившего события",
                "повторные события либо невозможны, либо не смешиваются с первым",
            ],
            "not_validated": [
                "необратимость события нельзя проверить по одному поперечному срезу",
                "нет размеченного перехода T->T+1 для проверки hazard на новых событиях",
            ],
        }
    )


def run_survival_hypothesis(
    train_path: str | Path, *, delta: float = 600.0
) -> dict[str, Any]:
    """Запустить train-only исследование survival-гипотезы и синтетическую демонстрацию."""
    read = read_snapshot_csv(train_path, include_label=True)
    if read.read_error or read.df is None:
        raise ValueError(f"cannot read train CSV: {read.read_error}")
    return to_jsonable(
        {
            "real_train": analyze_current_status(read.df, delta=delta),
            "synthetic_prevalence_vs_incidence": run_synthetic_prevalence_incidence(),
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI для scripts/survival_hypothesis.py."""
    import argparse

    parser = argparse.ArgumentParser(prog="survival_hypothesis")
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--delta", type=float, default=600.0)
    args = parser.parse_args(argv)
    result = run_survival_hypothesis(args.train, delta=args.delta)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0
