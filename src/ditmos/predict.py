"""Inference core: shared by CLI and FastAPI."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ditmos.artifact import ModelArtifact
from ditmos.features import FeatureTransformer
from ditmos.io import read_snapshot_csv
from ditmos.policy import apply_policy, validate_budget
from ditmos.schema import FLAG_COLS, ID_COL
from ditmos.utils import to_jsonable
from ditmos.validation import ValidationReport, validate_snapshot


def fit_categories_from_preprocessor(
    preprocessor: FeatureTransformer,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for flag in FLAG_COLS:
        cats = list(preprocessor.categories_.get(flag, []))
        rare = list(preprocessor.rare_categories_.get(flag, []))
        out[flag] = sorted(set(str(c) for c in cats) | set(str(c) for c in rare))
    return out


def score_clean_frame(clean: pd.DataFrame, artifact: ModelArtifact) -> pd.DataFrame:
    """Score already validated/cleaned feature frame (no fit/adaptation)."""
    if "label" in clean.columns:
        raise ValueError("label must never reach scoring")
    X = artifact.preprocessor.transform(clean)
    raw = artifact.model.predict_proba(X)[:, 1]
    raw = np.asarray(raw, dtype=float)
    if artifact.calibrator is not None:
        scores = np.asarray(artifact.calibrator.predict(raw), dtype=float)
    else:
        scores = raw
    scores = np.clip(scores, 0.0, 1.0)
    if not np.all(np.isfinite(scores)):
        raise ValueError("non-finite scores produced")
    ids = clean[ID_COL].astype(str).tolist()
    alerts, _ = apply_policy(ids, scores.tolist(), artifact.policy["budget"])
    return pd.DataFrame({"id": ids, "score": scores.astype(float), "alert": alerts})


def predict_frame(
    df: pd.DataFrame,
    artifact: ModelArtifact,
    *,
    strict: bool = False,
    thresholds: dict[str, float] | None = None,
    dropped_columns: list[str] | None = None,
) -> tuple[ValidationReport, pd.DataFrame | None]:
    """Validate and score a DataFrame; label values are ignored if present."""
    validate_budget(artifact.policy["budget"])
    fit_categories = fit_categories_from_preprocessor(artifact.preprocessor)
    report, clean = validate_snapshot(
        df,
        required_columns=artifact.schema["required_columns"],
        fit_categories=fit_categories,
        reference_stats=artifact.reference_stats,
        strict=strict,
        thresholds=(
            thresholds if thresholds is not None else (artifact.thresholds or None)
        ),
        dropped_columns=dropped_columns,
    )
    if clean is None:
        return report, None
    pred = score_clean_frame(clean, artifact)
    return report, pred


def predict_source(
    source: Any,
    artifact: ModelArtifact,
    *,
    strict: bool = False,
    thresholds: dict[str, float] | None = None,
    max_rows: int | None = None,
) -> tuple[ValidationReport, pd.DataFrame | None]:
    """Read arbitrary CSV (label dropped before load) and score it."""
    read = read_snapshot_csv(source, include_label=False, max_rows=max_rows)
    if read.read_error or read.duplicate_headers or read.df is None:
        report, clean = validate_snapshot(
            read.df,
            required_columns=artifact.schema["required_columns"],
            fit_categories=fit_categories_from_preprocessor(artifact.preprocessor),
            reference_stats=artifact.reference_stats,
            strict=strict,
            thresholds=(
                thresholds if thresholds is not None else (artifact.thresholds or None)
            ),
            dropped_columns=read.dropped_columns,
            duplicate_headers=read.duplicate_headers or None,
            read_error=read.read_error,
        )
        return report, None
    return predict_frame(
        read.df,
        artifact,
        strict=strict,
        thresholds=thresholds,
        dropped_columns=read.dropped_columns,
    )


def atomic_write_csv(df: pd.DataFrame, output_path: str | Path) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent)
    )
    os.close(fd)
    try:
        df.to_csv(tmp_name, index=False)
        os.replace(tmp_name, out)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_report_json(report: ValidationReport, report_path: str | Path) -> None:
    p = Path(report_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            to_jsonable(report.to_dict()), ensure_ascii=False, indent=2, allow_nan=False
        ),
        encoding="utf-8",
    )


def check_path_collisions(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path | None = None,
) -> None:
    paths = [Path(input_path).resolve(), Path(output_path).resolve()]
    if report_path is not None:
        paths.append(Path(report_path).resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("input, output and report paths must differ")


def prepare_slice(input_path: str | Path, output_path: str | Path) -> None:
    """Write label-free copy preserving all other columns/headers exactly."""
    inp = Path(input_path)
    out = Path(output_path)
    check_path_collisions(inp, out)
    if not inp.exists():
        raise FileNotFoundError(f"input file not found: {inp}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent)
    )
    os.close(fd)
    wrote_header = False
    try:
        with (
            open(inp, "r", encoding="utf-8-sig", newline="") as fin,
            open(tmp_name, "w", encoding="utf-8", newline="") as fout,
        ):
            reader = csv.reader(fin)
            writer = csv.writer(fout)
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError("empty input file")
            keep_idx = [i for i, h in enumerate(header) if h != "label"]
            writer.writerow([header[i] for i in keep_idx])
            wrote_header = True
            for row in reader:
                if len(row) == 0:
                    continue
                writer.writerow([row[i] if i < len(row) else "" for i in keep_idx])
        if not wrote_header:
            raise ValueError("no header written")
        os.replace(tmp_name, out)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
