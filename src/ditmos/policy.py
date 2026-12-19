"""Alert policy: Top-K by budget, deterministic tie-breaking, batch-scoped."""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Sequence


DEFAULT_ALERT_BUDGET = 0.05
POLICY_TYPE = "top_k_budget"


class PolicyError(ValueError):
    """Raised for invalid policy parameters or inputs."""


def validate_budget(budget: Any) -> Decimal:
    """Validate and return an exact decimal representation of alert budget."""
    if isinstance(budget, bool):
        raise PolicyError("budget must be a finite number in [0, 1]")
    try:
        dec = budget if isinstance(budget, Decimal) else Decimal(str(budget))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise PolicyError("budget must be a finite number in [0, 1]") from exc
    if not dec.is_finite() or dec < Decimal("0") or dec > Decimal("1"):
        raise PolicyError("budget must be a finite number in [0, 1]")
    return dec


def compute_k(budget: Any, n_rows: int) -> int:
    """Return K = floor(B * N) using exact rational arithmetic."""
    dec = validate_budget(budget)
    if n_rows < 0:
        raise PolicyError("n_rows must be non-negative")
    if n_rows == 0:
        return 0
    frac = Fraction(dec)
    return (frac.numerator * int(n_rows)) // frac.denominator


def _validated_scores(scores: Iterable[Any], ids: Sequence[str]) -> list[float]:
    vals: list[float] = []
    for value in scores:
        try:
            f = float(value)
        except (TypeError, ValueError) as exc:
            raise PolicyError("scores must be finite numbers") from exc
        if not math.isfinite(f):
            raise PolicyError("scores must be finite numbers")
        vals.append(f)
    if len(vals) != len(ids):
        raise PolicyError("ids and scores must have the same length")
    return vals


def apply_policy(
    ids: Sequence[str],
    scores: Iterable[Any],
    budget: Any = DEFAULT_ALERT_BUDGET,
) -> tuple[list[int], int]:
    """Apply Top-K policy and return (alerts in input order, K)."""
    dec_budget = validate_budget(budget)
    clean_ids = [str(i) for i in ids]
    vals = _validated_scores(scores, clean_ids)
    n = len(clean_ids)
    k = compute_k(dec_budget, n)
    if k == 0:
        return [0] * n, 0
    order = sorted(range(n), key=lambda i: (-vals[i], clean_ids[i]))
    selected = set(order[:k])
    alerts = [1 if i in selected else 0 for i in range(n)]
    return alerts, k


def build_policy_dict(budget: Any = DEFAULT_ALERT_BUDGET) -> dict[str, Any]:
    dec = validate_budget(budget)
    return {"type": POLICY_TYPE, "budget": str(dec), "version": 1}


def validate_policy_dict(policy: dict[str, Any]) -> None:
    if not isinstance(policy, dict) or policy.get("type") != POLICY_TYPE:
        raise PolicyError("unsupported policy type")
    if "budget" not in policy:
        raise PolicyError("policy is missing budget")
    validate_budget(policy["budget"])
