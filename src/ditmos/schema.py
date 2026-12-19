"""Data contract constants shared by the pipeline."""

from __future__ import annotations

DATA_COLS: list[str] = [f"data{i}" for i in range(1, 19)]
FLAG_COLS: list[str] = [f"flag{i}" for i in range(1, 20)]
ADD_COLS: list[str] = ["add1", "add2"]
FEATURE_SOURCE_COLS: list[str] = DATA_COLS + FLAG_COLS + ADD_COLS
ID_COL = "id"
TIME_COL = "data16"
LABEL_COL = "label"
REQUIRED_SNAPSHOT_COLUMNS: list[str] = [ID_COL] + FEATURE_SOURCE_COLS

CAT_UNKNOWN = "<UNKNOWN>"
CAT_MISSING = "<MISSING>"
CAT_RARE = "<RARE>"

SCHEMA_VERSION = "1.0"
