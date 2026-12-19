"""Model artifact persistence and reference statistics."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ditmos.features import canonical_category
from ditmos.policy import validate_policy_dict
from ditmos.schema import ADD_COLS, DATA_COLS, FLAG_COLS
from ditmos.utils import hash_id, to_jsonable


class ArtifactError(RuntimeError):
    """Raised when artifact is missing or malformed."""


@dataclass
class ModelArtifact:
    model: Any
    preprocessor: Any
    calibrator: Any
    schema: dict[str, Any]
    reference_stats: dict[str, Any]
    known_id_hashes: list[str]
    policy: dict[str, Any]
    metrics: dict[str, Any]
    metadata: dict[str, Any]
    thresholds: dict[str, Any]


def compute_reference_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute full-train diagnostic statistics for drift checks (no label)."""
    numeric: dict[str, Any] = {}
    for col in DATA_COLS + ADD_COLS:
        if col not in df.columns:
            continue
        raw = pd.to_numeric(df[col], errors="coerce").astype(float)
        n = len(raw)
        finite_vals = raw[np.isfinite(raw.to_numpy(dtype=float))]
        if len(finite_vals) > 0:
            arr = finite_vals.to_numpy(dtype=float)
            median = float(np.median(arr))
            q1 = float(np.percentile(arr, 25))
            q3 = float(np.percentile(arr, 75))
            iqr = q3 - q1
            min_val = float(np.min(arr))
            max_val = float(np.max(arr))
        else:
            median = q1 = q3 = iqr = 0.0
            min_val = max_val = None
        nonzero_share = (
            float(((raw != 0) & raw.notna() & np.isfinite(raw)).mean()) if n else 0.0
        )
        missing_ratio = float(raw.isna().mean()) if n else 0.0
        numeric[col] = {
            "median": median,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "min": min_val,
            "max": max_val,
            "nonzero_share": nonzero_share,
            "missing_ratio": missing_ratio,
        }

    category_frequencies: dict[str, dict[str, float]] = {}
    for flag in FLAG_COLS:
        if flag not in df.columns:
            continue
        vals = df[flag].map(canonical_category)
        counts = vals.value_counts(normalize=True)
        category_frequencies[flag] = {
            str(k): float(v) for k, v in sorted(counts.items())
        }

    known_id_hashes: list[str] = []
    if "id" in df.columns:
        known_id_hashes = sorted(
            {hash_id("" if pd.isna(v) else str(v).strip()) for v in df["id"].tolist()}
        )
    return {
        "numeric": numeric,
        "category_frequencies": category_frequencies,
        "known_id_hashes": known_id_hashes,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_artifact(artifact: ModelArtifact, artifact_dir: str | Path) -> Path:
    path = Path(artifact_dir)
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": artifact.model,
            "preprocessor": artifact.preprocessor,
            "calibrator": artifact.calibrator,
        },
        path / "model.joblib",
    )
    _write_json(path / "schema.json", artifact.schema)
    _write_json(path / "reference_stats.json", artifact.reference_stats)
    _write_json(path / "policy.json", artifact.policy)
    _write_json(path / "metrics.json", artifact.metrics)
    metadata = dict(artifact.metadata or {})
    metadata["thresholds"] = dict(artifact.thresholds or {})
    _write_json(path / "metadata.json", metadata)
    with gzip.open(path / "known_ids.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(sorted(set(str(x) for x in artifact.known_id_hashes)), fh)
    return path


def load_artifact(artifact_dir: str | Path) -> ModelArtifact:
    path = Path(artifact_dir)
    if not path.is_dir():
        raise ArtifactError(f"artifact directory not found: {path}")
    required_files = [
        "model.joblib",
        "schema.json",
        "reference_stats.json",
        "policy.json",
        "metrics.json",
        "metadata.json",
        "known_ids.json.gz",
    ]
    missing = [f for f in required_files if not (path / f).exists()]
    if missing:
        raise ArtifactError(f"artifact is missing files: {missing}")
    try:
        bundle = joblib.load(path / "model.joblib")
    except Exception as exc:
        raise ArtifactError(f"cannot load model bundle: {exc}") from exc
    policy = _read_json(path / "policy.json")
    validate_policy_dict(policy)
    metadata = _read_json(path / "metadata.json")
    schema = _read_json(path / "schema.json")
    reference_stats = _read_json(path / "reference_stats.json")
    metrics = _read_json(path / "metrics.json")
    with gzip.open(path / "known_ids.json.gz", "rt", encoding="utf-8") as fh:
        known_ids = json.load(fh)
    thresholds = dict(metadata.get("thresholds") or {})
    return ModelArtifact(
        model=bundle["model"],
        preprocessor=bundle["preprocessor"],
        calibrator=bundle.get("calibrator"),
        schema=schema,
        reference_stats=reference_stats,
        known_id_hashes=list(known_ids),
        policy=policy,
        metrics=metrics,
        metadata=metadata,
        thresholds=thresholds,
    )
