from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ditmos.schema import DATA_COLS, ID_COL, LABEL_COL, TIME_COL


def make_row(**overrides) -> dict:
    row: dict = {ID_COL: "id0", LABEL_COL: 0}
    for c in DATA_COLS:
        row[c] = 0
    row[TIME_COL] = 100
    for i in range(1, 20):
        row[f"flag{i}"] = "0"
    row["add1"] = 0.0
    row["add2"] = 0.0
    row.update(overrides)
    return row


def make_synthetic_train(
    n: int = 300, seed: int = 42, informative: bool = True
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        t = 1000 + i
        label = 1 if i % 5 in (0, 1) else 0
        row = {ID_COL: f"dev{i:05d}", LABEL_COL: label}
        for c in DATA_COLS:
            row[c] = 0
        for i_flag in range(1, 20):
            row[f"flag{i_flag}"] = "0"
        row[TIME_COL] = t
        row["data18"] = t - int(rng.integers(10, 400))
        if rng.random() < 0.85:
            row["data1"] = t - int(rng.integers(1, 300))
        if informative:
            if label == 1:
                row["data7"] = t - int(rng.integers(0, 5))
            else:
                row["data7"] = (
                    0 if rng.random() < 0.6 else t - int(rng.integers(300, 900))
                )
            row["flag1"] = (
                "a"
                if (label == 1 and rng.random() < 0.75)
                else str(rng.choice(["a", "b", "c"]))
            )
        else:
            if rng.random() < 0.7:
                row["data7"] = t - int(rng.integers(0, 500))
            row["flag1"] = str(rng.choice(["a", "b", "c"]))
        if rng.random() < 0.3:
            row["data2"] = t - int(rng.integers(1, 400))
        row["flag2"] = int(rng.random() < 0.8)
        row["flag3"] = 1
        row["flag4"] = int(rng.random() < 0.9)
        row["flag5"] = int(rng.random() < 0.8)
        row["flag18"] = str(rng.choice(["0", "-22698", "-22848"]))
        row["flag19"] = str(rng.choice(["2", "3", "4", "5"]))
        row["add1"] = float(rng.choice([0.0, 0.0, 10.0, 100.0, 1000.0]))
        row["add2"] = float(rng.normal(5000 + 800 * label, 500))
        rows.append(row)
    return pd.DataFrame(rows)


def make_mini_batch(
    n: int = 16,
    seed: int = 123,
    with_label: bool = False,
    new_ids: bool = True,
    include_edges: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    base = make_synthetic_train(n=n, seed=seed, informative=True).drop(
        columns=[LABEL_COL]
    )
    for i, rec in base.iterrows():
        row = rec.to_dict()
        row[ID_COL] = f"new{i:05d}" if new_ids else f"dev{i:05d}"
        row[TIME_COL] = 3000 + i
        for c in DATA_COLS:
            if c != TIME_COL:
                v = row[c]
                if v != 0:
                    row[c] = int(3000 + i - rng.integers(0, 200))
        row["flag1"] = "zzz" if i == 0 else row["flag1"]
        if include_edges and i == 1:
            row["data2"] = int(row[TIME_COL]) + 50  # future event
            row["data7"] = -5  # negative event
        if include_edges and i == 2:
            row["add2"] = np.nan
            row["flag18"] = "-99999"
        rows.append(row)
    df = pd.DataFrame(rows)
    if with_label:
        df[LABEL_COL] = (np.arange(n) % 3 == 0).astype(int)
    return df


def make_golden_train(n: int = 800, seed: int = 202) -> pd.DataFrame:
    """Синтетический train с шумовой вероятностной меткой для регрессионного golden."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        row = make_row(id=f"g{i:05d}", label=0)
        t = 2000 + i
        row[TIME_COL] = t
        recent = rng.random() < 0.45
        row["data7"] = (
            t - int(rng.integers(0, 15))
            if recent
            else (0 if rng.random() < 0.5 else t - int(rng.integers(50, 400)))
        )
        for col in ["data1", "data2", "data4", "data8"]:
            if rng.random() < 0.6:
                row[col] = t - int(rng.integers(1, 300))
        row["data18"] = t - int(rng.integers(50, 600))
        row["flag1"] = str(rng.choice(["a", "b", "c"], p=[0.4, 0.3, 0.3]))
        row["flag4"] = int(rng.random() < 0.8)
        row["flag5"] = int(rng.random() < 0.7)
        row["flag18"] = str(rng.choice(["0", "-22698", "-22848", "-23000"]))
        row["flag19"] = str(rng.choice(["2", "3", "4", "5", "6"]))
        row["add1"] = float(rng.choice([0.0, 0.0, 10.0, 100.0, 1000.0]))
        row["add2"] = float(rng.normal(5000, 1200))
        logit = (
            -0.7
            + 1.1 * recent
            + 0.8 * (row["flag1"] == "a")
            + 0.0005 * (row["add2"] - 5000)
            + 0.5 * row["flag4"]
            + rng.normal(0, 1.3)
        )
        row[LABEL_COL] = int(logit > 0.2)
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synthetic_train_df() -> pd.DataFrame:
    return make_synthetic_train(300, seed=42, informative=True)


@pytest.fixture(scope="session")
def synthetic_batch_df() -> pd.DataFrame:
    return make_mini_batch(16, seed=123, with_label=False)


@pytest.fixture(scope="session")
def tiny_artifact(synthetic_train_df):
    from ditmos.train import train_pipeline

    return train_pipeline(
        synthetic_train_df,
        alert_budget=0.05,
        seed=7,
        lgbm_params={"n_estimators": 12, "num_leaves": 7, "min_child_samples": 5},
    )


@pytest.fixture(scope="session")
def tiny_artifact_dir(tiny_artifact, tmp_path_factory) -> Path:
    from ditmos.artifact import save_artifact

    path = tmp_path_factory.mktemp("tiny_artifact")
    save_artifact(tiny_artifact, path)
    return path


@pytest.fixture(scope="session")
def golden_artifact():
    from ditmos.train import train_pipeline

    return train_pipeline(
        make_golden_train(800, seed=202),
        alert_budget=0.05,
        seed=17,
        lgbm_params={
            "n_estimators": 25,
            "num_leaves": 15,
            "min_child_samples": 10,
            "learning_rate": 0.1,
        },
    )


@pytest.fixture(scope="session")
def golden_artifact_dir(golden_artifact, tmp_path_factory) -> Path:
    from ditmos.artifact import save_artifact

    path = tmp_path_factory.mktemp("golden_artifact")
    save_artifact(golden_artifact, path)
    return path
