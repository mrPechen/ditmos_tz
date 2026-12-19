#!/usr/bin/env python
"""CLI train-only исследования current-status survival: scripts/survival_hypothesis.py."""

from __future__ import annotations

import sys

from ditmos.survival import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
