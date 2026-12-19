import json

from conftest import make_synthetic_train
from ditmos.survival import (
    analyze_current_status,
    interval_risk_weibull,
    predict_current_status,
    run_synthetic_prevalence_incidence,
)


def test_synthetic_prevalence_vs_incidence_equal_information():
    res = run_synthetic_prevalence_incidence(n=6000, seed=42, delta=1.0)
    assert set(res) >= {
        "n",
        "seed",
        "delta",
        "prevalence_model_auc_on_T",
        "prevalence_model_auc_on_next_incident",
        "prevalence_with_status_auc_on_next_incident",
        "fitted_survival_with_status_auc_on_next_incident",
        "oracle_hazard_auc_on_next_incident",
    }
    # Prevalence-модель хорошо ранжирует состояние T, но плохо — новые события.
    assert res["prevalence_model_auc_on_T"] > 0.8
    assert res["prevalence_model_auc_on_next_incident"] < 0.6
    # Fitted survival (без oracle-параметров) должна приближаться к oracle при равной информации.
    assert res["fitted_survival_with_status_auc_on_next_incident"] > 0.85
    assert res["oracle_hazard_auc_on_next_incident"] > 0.9
    gap = abs(
        res["fitted_survival_with_status_auc_on_next_incident"]
        - res["oracle_hazard_auc_on_next_incident"]
    )
    assert gap < 0.08
    # Восстановление параметра формы k~1 (экспоненциальный процесс).
    k_hat = res["fitted_weibull"]["k"]
    assert abs(k_hat - 1.0) / 1.0 < 0.2
    json.dumps(res, allow_nan=False)


def test_weibull_interval_risk_formula():
    params = {"log_k": 0.0, "b0": 0.0, "beta": [0.5], "k": 1.0}
    import numpy as np

    age = np.array([1.0, 2.0])
    cov = np.array([[0.0], [1.0]])
    f_a = predict_current_status(age, cov, params)
    assert np.all((f_a > 0) & (f_a < 1))
    uncond, cond = interval_risk_weibull(age, cov, params, delta=0.5)
    assert np.all(uncond >= 0) and np.all(cond >= 0)
    assert np.all(cond >= uncond - 1e-12)


def test_analyze_current_status_on_synthetic_train():
    df = make_synthetic_train(300, seed=42)
    res = analyze_current_status(df, delta=600.0)
    assert res["rows"] == 300
    assert "age_table" in res and len(res["age_table"]) > 0
    ev = res["current_status_eval"]
    assert ev["brier"] is not None and 0.0 <= ev["brier"] <= 1.0
    assert ev["roc_auc"] is None or 0.0 <= ev["roc_auc"] <= 1.0
    assert ev["weibull_age_only"] is not None
    assert "cohort_stability" in res
    assert "age_standardized_rate" in res["cohort_stability"]["cohorts"][0]
    assert "hazard_examples" in res and len(res["hazard_examples"]) > 0
    json.dumps(res, allow_nan=False)
