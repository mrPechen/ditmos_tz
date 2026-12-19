#!/usr/bin/env python
"""CLI воспроизводимого расчёта policy curve: scripts/policy_curve.py."""

from __future__ import annotations

import sys

from ditmos.policy_curve import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
