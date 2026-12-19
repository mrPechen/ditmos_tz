#!/usr/bin/env python
"""CLI train-only модельных экспериментов: scripts/model_experiments.py."""

from __future__ import annotations

import sys

from ditmos.experiments import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
