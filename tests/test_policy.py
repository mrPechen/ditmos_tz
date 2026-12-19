import json
from decimal import Decimal
from pathlib import Path

import pytest

from ditmos.policy import (
    PolicyError,
    apply_policy,
    compute_k,
    validate_budget,
)

GOLDEN = Path(__file__).parent / "golden" / "policy_cases.json"


def test_compute_k_decimal_budget_boundary():
    assert compute_k(0.29, 100) == 29
    assert compute_k(0.4, 5) == 2
    assert compute_k(0.2, 3) == 0
    assert compute_k(Decimal("0.05"), 100) == 5


@pytest.mark.parametrize("budget", [-0.01, 1.01, float("nan"), float("inf"), "abc"])
def test_validate_budget_rejects_invalid(budget):
    with pytest.raises(PolicyError):
        validate_budget(budget)


def test_apply_policy_matches_normative_golden_cases():
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for name, case in cases.items():
        alerts, k = apply_policy(case["ids"], case["scores"], case["budget"])
        assert list(alerts) == case["expected_alerts"], name
        assert sum(alerts) == sum(case["expected_alerts"]), name


def test_apply_policy_returns_exactly_floor_bn_and_input_order():
    ids = [f"id{i:03d}" for i in range(100)]
    scores = [(i % 17) / 17.0 for i in range(100)]
    alerts, k = apply_policy(ids, scores, 0.29)
    assert k == 29
    assert sum(alerts) == 29
    # Independent Top-K check by unrounded score desc, id asc
    ranked = sorted(range(100), key=lambda i: (-scores[i], ids[i]))
    expected = [1 if i in set(ranked[:29]) else 0 for i in range(100)]
    assert list(alerts) == expected


def test_apply_policy_rounding_does_not_change_selection():
    ids = ["a", "b", "c"]
    scores = [0.70000001, 0.70000002, 0.1]
    alerts, k = apply_policy(ids, scores, 0.34)
    assert k == 1
    assert list(alerts) == [0, 1, 0]


def test_apply_policy_rejects_non_finite_scores():
    with pytest.raises(PolicyError):
        apply_policy(["a"], [float("nan")], 0.5)
