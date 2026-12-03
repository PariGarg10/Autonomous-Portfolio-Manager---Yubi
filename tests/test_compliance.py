"""Unit tests: each compliance rule fires on exactly the condition it guards."""

import numpy as np
import pytest

from apms.agents.compliance import (ComplianceAgent, breach_magnitude, check_orders, check_state,
                                    improves)
from apms.domain import Order, Side
from conftest import PRICES, holdings

OK_BALANCED = {"GOVT_S": 0.15, "CORP_IG": 0.15, "GOVT_L": 0.10, "EQ_US": 0.18, "EQ_HLTH": 0.12,
               "EQ_DIV": 0.15, "GOLD": 0.10}


def rules(v):
    return {x.rule for x in v}


def test_compliant_portfolio_passes(ref, balanced):
    u, c = holdings(ref, OK_BALANCED)
    assert check_state(u, c, PRICES, balanced, ref) == []


def test_concentration(ref, balanced):
    w = dict(OK_BALANCED, EQ_US=0.25, EQ_HLTH=0.05)
    u, c = holdings(ref, w)
    assert rules(check_state(u, c, PRICES, balanced, ref)) == {"CONCENTRATION"}


def test_unsuitable_holding(ref, conservative):
    u, c = holdings(ref, {"GOVT_S": 0.25, "MUNI": 0.25, "GOVT_L": 0.2, "EQ_TECH": 0.1, "EQ_DIV": 0.1})
    assert "UNSUITABLE_HOLDING" in rules(check_state(u, c, PRICES, conservative, ref))


def test_restricted_and_excluded(ref):
    from apms.clients import mandate_for_profile
    m = mandate_for_profile("X", 3, frozenset({"tobacco"}))
    w = dict(OK_BALANCED, EQ_HLTH=0.06, EQ_TOBC=0.06)
    u, c = holdings(ref, w)
    assert rules(check_state(u, c, PRICES, m, ref)) == {"EXCLUDED_SECTOR_HOLDING"}
    ref.set_restricted("GOLD", True)
    assert "RESTRICTED_HOLDING" in rules(check_state(u, c, PRICES, m, ref))


def test_class_bands_cash_and_risk_score(ref, balanced):
    u, c = holdings(ref, {"EQ_US": 0.2, "EQ_HLTH": 0.2, "EQ_FIN": 0.2, "EQ_DIV": 0.2, "GOLD": 0.19})
    r = rules(check_state(u, c, PRICES, balanced, ref))
    assert {"CLASS_BAND_LOW", "CLASS_BAND_HIGH", "LIQUIDITY_RESERVE"} <= r
    u, c = holdings(ref, {"EQ_TECH": 0.2, "EQ_SMALL": 0.2, "EQ_EM": 0.2, "CORP_HY": 0.2, "EM_DEBT": 0.15})
    assert "RISK_SCORE" in rules(check_state(u, c, PRICES, balanced, ref))


def test_short_and_negative_cash(ref, balanced):
    u, c = holdings(ref, OK_BALANCED)
    u2 = u.copy()
    u2[0] = -1
    assert "SHORT_POSITION" in rules(check_state(u2, c, PRICES, balanced, ref))
    assert "NEGATIVE_CASH" in rules(check_state(u, -1.0, PRICES, balanced, ref))


def test_limits_are_inclusive_at_boundary(ref, balanced):
    w = dict(OK_BALANCED, EQ_US=0.20, EQ_HLTH=0.10)  # exactly at the 20% cap
    u, c = holdings(ref, w)
    assert check_state(u, c, PRICES, balanced, ref) == []


def test_empty_account_is_not_a_breach(ref, balanced):
    assert check_state(np.zeros(ref.n), 0.0, PRICES, balanced, ref) == []


def test_order_rules(ref, conservative):
    u, _ = holdings(ref, {"GOVT_S": 0.2})
    i, j = ref.index["GOVT_S"], ref.index["EQ_TECH"]
    assert rules(check_orders([Order(j, Side.BUY, 1.0)], u, conservative, ref)) == {"UNSUITABLE_TRADE"}
    assert rules(check_orders([Order(j, Side.SELL, 1.0)], u, conservative, ref)) == {"OVERSELL"}
    assert rules(check_orders([Order(i, Side.SELL, u[i] * 2)], u, conservative, ref)) == {"OVERSELL"}
    assert rules(check_orders([Order(i, Side.BUY, 1.0), Order(i, Side.SELL, 1.0)], u, conservative,
                              ref)) == {"WASH_TRADE"}
    assert "INVALID_ORDER" in rules(check_orders([Order(i, Side.BUY, -1.0)], u, conservative, ref))
    assert "INVALID_ORDER" in rules(check_orders([Order(i, Side.BUY, float("nan"))], u, conservative, ref))
    assert "DUPLICATE_ORDER" in rules(check_orders([Order(i, Side.BUY, 1.0)] * 2, u, conservative, ref))
    # Selling an unsuitable holding is always allowed.
    u[j] = 10
    assert check_orders([Order(j, Side.SELL, 10.0)], u, conservative, ref) == []


def test_review_rejects_breaching_batch_and_signs_good_one(ref, balanced):
    agent = ComplianceAgent(ref, b"k")
    u, c = holdings(ref, OK_BALANCED)
    i = ref.index["EQ_US"]
    bad = agent.review("T1", 0, balanced, u, c, PRICES, [Order(i, Side.BUY, 0.05 * 1e6 / PRICES[i])], 0.0)
    assert bad.approved is None and "CONCENTRATION" in rules(bad.violations)
    good = agent.review("T1", 0, balanced, u, c, PRICES, [Order(i, Side.BUY, 1.0)], 0.0)
    assert good.approved is not None and good.approved.signature


def test_withdrawal_that_overdraws_is_rejected(ref, balanced):
    agent = ComplianceAgent(ref, b"k")
    u, c = holdings(ref, OK_BALANCED)
    r = agent.review("T1", 0, balanced, u, c, PRICES, [], -c - 1.0)
    assert r.approved is None and "NEGATIVE_CASH" in rules(r.violations)


def test_remediation_prefers_suitability(ref, conservative):
    """Selling an unsuitable holding is an improvement even if it leaves cash over its band."""
    u, c = holdings(ref, {"GOVT_S": 0.25, "MUNI": 0.25, "EQ_TECH": 0.25, "EQ_DIV": 0.2})
    before = breach_magnitude(u, c, PRICES, conservative, ref)
    j = ref.index["EQ_TECH"]
    agent = ComplianceAgent(ref, b"k")
    r = agent.review("T0", 0, conservative, u, c, PRICES, [Order(j, Side.SELL, float(u[j]))], 0.0,
                     remediation=True)
    assert r.approved is not None
    after = breach_magnitude(r.approved.expected.units, r.approved.expected.cash, PRICES, conservative, ref)
    assert improves(before, after) and after[0] == 0.0
    # ... but remediation never permits an unsuitable buy.
    r = agent.review("T0", 0, conservative, u, c, PRICES, [Order(j, Side.BUY, 1.0)], 0.0, remediation=True)
    assert r.approved is None


@pytest.mark.parametrize("before,after,expected", [
    ((0.2, 0.0), (0.0, 0.3), True),
    ((0.0, 0.3), (0.0, 0.1), True),
    ((0.0, 0.1), (0.0, 0.1), False),
    ((0.0, 0.1), (0.01, 0.0), False),
])
def test_improves_is_lexicographic(before, after, expected):
    assert improves(before, after) is expected
