#!/usr/bin/env python
"""CLI локальной проверки полного label-free T+1: scripts/verify_unlabeled.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ditmos.verify import verify_unlabeled


def main(argv: Sequence[str] | None = None) -> int:
    """Запустить acceptance-проверки и вернуть код 0 при успехе."""
    parser = argparse.ArgumentParser(prog="verify_unlabeled")
    parser.add_argument("--input", required=True, help="label-free CSV T+1")
    parser.add_argument("--artifact", required=True, help="каталог артефакта модели")
    parser.add_argument("--output", default=None, help="куда сохранить JSON отчёт")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    try:
        summary = verify_unlabeled(
            args.input,
            args.artifact,
            strict=args.strict,
            max_rows=args.max_rows,
        )
    except Exception as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0 if summary.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
