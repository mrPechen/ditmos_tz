"""Feature engineering and fitted preprocessing transformer."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ditmos.schema import (
    CAT_MISSING,
    CAT_RARE,
    CAT_UNKNOWN,
    FEATURE_SOURCE_COLS,
    FLAG_COLS,
    TIME_COL,
)

# События data1..data15. data16 — текущее время среза, data17 — производная
# (в train: data16 - max(data1..15), в T+1 формула меняется), data18 — время включения.
EVENT_DATA_INDICES: list[int] = list(range(1, 16))
# flag18 — числовая разность data12 - data9, а не категориальный флаг.
CATEGORICAL_FLAG_COLS: list[str] = [c for c in FLAG_COLS if c != "flag18"]


def source_feature_columns() -> list[str]:
    """Return fixed allowed source feature columns (never includes label/id)."""
    return list(FEATURE_SOURCE_COLS)


def canonical_category(value: Any) -> str:
    """Canonicalize categorical value as a trimmed string; NaN/empty -> missing."""
    if value is None:
        return CAT_MISSING
    if isinstance(value, str):
        s = value.strip()
        if s == "" or s.lower() in {"nan", "none", "<na>"}:
            return CAT_MISSING
        return s
    try:
        if pd.isna(value):
            return CAT_MISSING
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isfinite(f) and f.is_integer():
            return str(int(f))
        return str(f)
    return str(value).strip()


def _safe_name(value: str) -> str:
    return value


class FeatureTransformer(BaseEstimator, TransformerMixin):
    """Deterministic raw-snapshot -> numeric feature matrix transformer."""

    def __init__(self, min_category_frequency: float = 0.005) -> None:
        self.min_category_frequency = float(min_category_frequency)

    # -------------------------- fitting --------------------------
    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureTransformer":
        df = self._check_frame(X)
        self._data16(df)

        self.categories_: dict[str, list[str]] = {}
        self.rare_categories_: dict[str, list[str]] = {}
        n = len(df)
        # Обучаем категории только для настоящих категориальных флагов.
        for col in CATEGORICAL_FLAG_COLS:
            canon = [canonical_category(v) for v in df[col].tolist()]
            counts: dict[str, int] = {}
            for val in canon:
                if val == CAT_MISSING:
                    continue
                counts[val] = counts.get(val, 0) + 1
            kept: list[str] = []
            rare: list[str] = []
            for val in sorted(counts):
                share = counts[val] / n if n else 0.0
                if share >= self.min_category_frequency:
                    kept.append(val)
                else:
                    rare.append(val)
            self.categories_[col] = kept
            self.rare_categories_[col] = rare

        self.feature_columns_ = self._build_feature_columns()
        return self

    def _check_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureTransformer expects a pandas DataFrame")
        missing = [c for c in FEATURE_SOURCE_COLS if c not in X.columns]
        if missing:
            raise ValueError(f"missing source feature columns: {missing}")
        return X

    @staticmethod
    def _data16(df: pd.DataFrame) -> np.ndarray:
        vals = pd.to_numeric(df[TIME_COL], errors="coerce").to_numpy(dtype=float)
        if np.any(~np.isfinite(vals)) or np.any(vals <= 0):
            raise ValueError("data16 must contain positive finite numbers")
        return vals

    @staticmethod
    def _numeric_feature_columns() -> list[str]:
        cols: list[str] = []
        for i in EVENT_DATA_INDICES:
            c = f"data{i}"
            cols.extend(
                [
                    f"{c}_has",
                    f"{c}_valid",
                    f"{c}_future",
                    f"{c}_negative",
                    f"{c}_recency",
                ]
            )
        cols.extend(
            [
                "event_count_valid",
                "event_count_future",
                "event_count_negative",
                "recency_min",
                "recency_max",
                "recency_mean",
                "last_event_recency",
                "data18_valid",
                "data18_future",
                "data18_negative",
                "device_age",
                "flag18_value",
                "add1_log",
                "add1_is_zero",
                "add1_missing",
            ]
        )
        return cols

    def _build_feature_columns(self) -> list[str]:
        cols = self._numeric_feature_columns()
        for flag in CATEGORICAL_FLAG_COLS:
            for cat in self.categories_[flag]:
                cols.append(f"{flag}={_safe_name(cat)}")
            cols.append(f"{flag}={CAT_RARE}")
            cols.append(f"{flag}={CAT_UNKNOWN}")
            cols.append(f"{flag}={CAT_MISSING}")
        return cols

    # -------------------------- transform --------------------------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_columns_"):
            raise RuntimeError("FeatureTransformer is not fitted")
        df = self._check_frame(X)
        data16 = self._data16(df)
        n = len(df)
        out: dict[str, np.ndarray] = {}

        valid_matrix = []
        future_matrix = []
        negative_matrix = []
        recency_matrix = []
        valid_raw_stack = []

        # === ШАГ 1: События data1..data15 в едином каноническом виде ===
        for i in EVENT_DATA_INDICES:
            c = f"data{i}"
            raw = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            notna = ~np.isnan(raw)
            has = ((raw != 0) & notna).astype(float)
            valid = (raw > 0) & (raw <= data16) & notna
            future = (raw > data16) & notna
            negative = (raw < 0) & notna
            recency = np.where(valid, data16 - raw, np.nan)
            out[f"{c}_has"] = has
            out[f"{c}_valid"] = valid.astype(float)
            out[f"{c}_future"] = future.astype(float)
            out[f"{c}_negative"] = negative.astype(float)
            out[f"{c}_recency"] = recency
            valid_matrix.append(valid.astype(float))
            future_matrix.append(future.astype(float))
            negative_matrix.append(negative.astype(float))
            recency_matrix.append(recency)
            valid_raw_stack.append(np.where(valid, raw, -np.inf))

        v = np.vstack(valid_matrix)
        counts = v.sum(axis=0)
        any_valid = counts > 0
        out["event_count_valid"] = counts
        out["event_count_future"] = np.vstack(future_matrix).sum(axis=0)
        out["event_count_negative"] = np.vstack(negative_matrix).sum(axis=0)
        rec_stack = np.vstack(recency_matrix)
        rec_for_sum = np.where(np.isnan(rec_stack), 0.0, rec_stack)
        sums = rec_for_sum.sum(axis=0)
        rmin = np.where(v > 0, rec_stack, np.inf).min(axis=0)
        rmax = np.where(v > 0, rec_stack, -np.inf).max(axis=0)
        out["recency_min"] = np.where(any_valid, rmin, np.nan)
        out["recency_max"] = np.where(any_valid, rmax, np.nan)
        out["recency_mean"] = np.where(any_valid, sums / np.maximum(counts, 1), np.nan)
        # Каноническая давность последнего события (вместо сломанного data17).
        last_raw = np.vstack(valid_raw_stack).max(axis=0)
        out["last_event_recency"] = np.where(any_valid, data16 - last_raw, np.nan)

        # === ШАГ 2: data18 — время включения, отдельная экспозиция (возраст) ===
        raw18 = pd.to_numeric(df["data18"], errors="coerce").to_numpy(dtype=float)
        notna18 = ~np.isnan(raw18)
        valid18 = (raw18 > 0) & (raw18 <= data16) & notna18
        future18 = (raw18 > data16) & notna18
        negative18 = (raw18 < 0) & notna18
        out["data18_valid"] = valid18.astype(float)
        out["data18_future"] = future18.astype(float)
        out["data18_negative"] = negative18.astype(float)
        out["device_age"] = np.where(valid18, data16 - raw18, np.nan)

        # === ШАГ 3: flag18 — числовая разность data12 - data9 (не категория) ===
        f18 = pd.to_numeric(df["flag18"], errors="coerce").to_numpy(dtype=float)
        out["flag18_value"] = f18

        # === ШАГ 4: add1 ===
        add1 = pd.to_numeric(df["add1"], errors="coerce").to_numpy(dtype=float)
        add1_missing = np.isnan(add1)
        out["add1_log"] = np.where(
            ~add1_missing & (add1 >= 0), np.log1p(np.clip(add1, 0, None)), np.nan
        )
        out["add1_is_zero"] = ((~add1_missing) & (add1 == 0)).astype(float)
        out["add1_missing"] = add1_missing.astype(float)

        # === ШАГ 5: категориальные флаги (кроме производного flag18) ===
        for flag in CATEGORICAL_FLAG_COLS:
            kept = set(self.categories_[flag])
            rare = set(self.rare_categories_[flag])
            values = [canonical_category(v) for v in df[flag].tolist()]
            cols = {cat: np.zeros(n, dtype=float) for cat in self.categories_[flag]}
            cols[CAT_RARE] = np.zeros(n, dtype=float)
            cols[CAT_UNKNOWN] = np.zeros(n, dtype=float)
            cols[CAT_MISSING] = np.zeros(n, dtype=float)
            for idx, val in enumerate(values):
                if val == CAT_MISSING:
                    cols[CAT_MISSING][idx] = 1.0
                elif val in kept:
                    cols[val][idx] = 1.0
                elif val in rare:
                    cols[CAT_RARE][idx] = 1.0
                else:
                    cols[CAT_UNKNOWN][idx] = 1.0
            for cat, arr in cols.items():
                out[f"{flag}={_safe_name(cat)}"] = arr

        result = pd.DataFrame(
            {col: out[col] for col in self.feature_columns_}, index=df.index
        )
        return result
