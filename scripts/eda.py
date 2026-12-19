#!/usr/bin/env python
"""CLI-обёртка EDA: python scripts/eda.py --train ... --test ... [--output ...]."""

from __future__ import annotations

import sys

from ditmos.eda import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
