"""Small shared utilities: stable id hashing and JSON-safe conversion."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


def hash_id(value: Any) -> str:
    """Stable compact hash for device id used only for new-device diagnostics."""
    return hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).hexdigest()


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN values to JSON-safe objects."""
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return f
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    try:
        import pandas as pd  # local import to avoid hard dependency in type check

        if obj is pd.NA or obj is pd.NaT:
            return None
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
    except Exception:
        pass
    try:
        if obj != obj:  # NaN-like
            return None
    except Exception:
        pass
    return str(obj)
