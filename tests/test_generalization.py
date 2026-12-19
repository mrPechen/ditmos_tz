import numpy as np
import pandas as pd

from conftest import make_synthetic_train
from ditmos.schema import LABEL_COL
from ditmos.train import train_pipeline


SMALL_LGBM = {"n_estimators": 12, "num_leaves": 7, "min_child_samples": 5}


def test_synthetic_informative_signal_learned():
    df = make_synthetic_train(800, seed=123, informative=True)
    art = train_pipeline(df, seed=11, lgbm_params=SMALL_LGBM)
    roc_raw = art.metrics["final"]["raw"]["roc_auc"]
    roc_cal = art.metrics["final"]["calibrated"]["roc_auc"]
    assert max(roc_raw, roc_cal) > 0.8, (roc_raw, roc_cal)


def test_synthetic_independent_label_is_near_random():
    df = make_synthetic_train(2000, seed=777, informative=True)
    rng = np.random.default_rng(2024)
    df[LABEL_COL] = rng.integers(0, 2, size=len(df))
    art = train_pipeline(df, seed=12, lgbm_params=SMALL_LGBM)
    roc_raw = art.metrics["final"]["raw"]["roc_auc"]
    roc_cal = art.metrics["final"]["calibrated"]["roc_auc"]
    assert 0.45 <= roc_raw <= 0.55, roc_raw
    assert 0.45 <= roc_cal <= 0.55, roc_cal
