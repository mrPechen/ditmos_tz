"""CSV input helpers with early label removal and safe header checks."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ditmos.schema import FLAG_COLS, ID_COL


class RowsLimitExceeded(ValueError):
    """Raised when CSV row count exceeds configured limit."""


@dataclass
class CsvReadResult:
    df: pd.DataFrame | None
    headers: list[str] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)
    duplicate_headers: list[str] = field(default_factory=list)
    read_error: str | None = None


def normalize_headers(raw_headers: list[str]) -> list[str]:
    normalized: list[str] = []
    for idx, h in enumerate(raw_headers):
        name = "" if h is None else str(h)
        if name == "":
            name = f"Unnamed: {idx}"
        normalized.append(name)
    return normalized


def find_duplicate_headers(headers: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for h in headers:
        if h in seen:
            dups.add(h)
        seen.add(h)
    return sorted(dups)


def _to_text_stream(source: Any) -> tuple[io.StringIO | None, Any, bool]:
    """Return (StringIO if bytes-like loaded, stream/path for pandas, opened_here)."""
    if isinstance(source, (str, Path)):
        return None, Path(source), False
    if isinstance(source, (bytes, bytearray)):
        text = bytes(source).decode("utf-8-sig")
        return io.StringIO(text), None, False
    if hasattr(source, "read"):
        data = source.read()
        if isinstance(data, bytes):
            text = data.decode("utf-8-sig")
        else:
            text = str(data)
        return io.StringIO(text), None, False
    raise TypeError("unsupported CSV source type")


def read_snapshot_csv(
    source: Any,
    *,
    include_label: bool = False,
    max_rows: int | None = None,
) -> CsvReadResult:
    """Read CSV while excluding `label` values unless explicitly requested."""
    header_text_buffer: io.StringIO | None = None
    path: Path | None = None
    opened_file = None
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                return CsvReadResult(df=None, read_error=f"file not found: {path}")
            opened_file = open(path, "r", encoding="utf-8-sig", newline="")
            reader = csv.reader(opened_file)
            try:
                raw_header = next(reader)
            except StopIteration:
                return CsvReadResult(df=None, read_error="empty file")
            except (csv.Error, UnicodeDecodeError, OSError) as exc:
                return CsvReadResult(
                    df=None, read_error=f"cannot read CSV header: {exc}"
                )
            opened_file.seek(0)
            data_stream: Any = opened_file
        else:
            try:
                header_text_buffer, _, _ = _to_text_stream(source)
            except UnicodeDecodeError:
                return CsvReadResult(df=None, read_error="cannot decode CSV as UTF-8")
            if header_text_buffer is None:
                return CsvReadResult(df=None, read_error="unsupported CSV source")
            header_text_buffer.seek(0)
            reader = csv.reader(header_text_buffer)
            try:
                raw_header = next(reader)
            except StopIteration:
                return CsvReadResult(df=None, read_error="empty file")
            except csv.Error as exc:
                return CsvReadResult(
                    df=None, read_error=f"cannot read CSV header: {exc}"
                )
            header_text_buffer.seek(0)
            data_stream = header_text_buffer

        if not raw_header or all(
            (h is None or str(h).strip() == "") for h in raw_header
        ):
            return CsvReadResult(df=None, read_error="empty header")

        headers = normalize_headers(raw_header)
        duplicates = find_duplicate_headers(headers)
        dropped = ["label"] if ("label" in headers and not include_label) else []
        if duplicates:
            return CsvReadResult(
                df=None,
                headers=headers,
                dropped_columns=dropped,
                duplicate_headers=duplicates,
            )

        usecols = [h for h in headers if not (h == "label" and not include_label)]
        # Фиксируем строковые типы для id и категориальных флагов: иначе pandas
        # выводит тип по содержимому батча и score зависит от состава батча.
        dtype: dict[str, Any] = {}
        for col in usecols:
            if col == ID_COL or col in FLAG_COLS:
                dtype[col] = str
        try:
            df = pd.read_csv(
                data_stream,
                usecols=usecols,
                dtype=dtype or None,
                keep_default_na=False,
                na_filter=False,
                nrows=(max_rows + 1) if max_rows is not None else None,
            )
        except pd.errors.EmptyDataError:
            return CsvReadResult(
                df=None,
                headers=headers,
                dropped_columns=dropped,
                read_error="empty file",
            )
        except Exception as exc:  # malformed CSV etc.
            return CsvReadResult(
                df=None,
                headers=headers,
                dropped_columns=dropped,
                read_error=f"cannot parse CSV: {exc}",
            )
        if max_rows is not None and len(df) > max_rows:
            raise RowsLimitExceeded(f"row limit exceeded: more than {max_rows} rows")
        if len(df) == 0:
            return CsvReadResult(
                df=None,
                headers=headers,
                dropped_columns=dropped,
                read_error="empty file",
            )
        return CsvReadResult(df=df, headers=headers, dropped_columns=dropped)
    finally:
        if opened_file is not None:
            opened_file.close()
