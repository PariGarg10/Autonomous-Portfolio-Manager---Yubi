"""Execution can only book what compliance signed, and booking conserves value."""

from dataclasses import replace

import numpy as np
import pytest

from apms.agents.compliance import ComplianceAgent
from apms.agents.execution import Account, ExecutionAgent, UnauthorisedTradeError
from apms.domain import Order, Side
from apms.transition import apply_batch, nav
from conftest import PRICES, holdings


def setup(ref, balanced):
    comp, exe = ComplianceAgent(ref, b"key"), ExecutionAgent(ref, b"key")
    u, c = holdings(ref, {"GOVT_S": 0.15, "CORP_IG": 0.15, "GOVT_L": 0.10, "EQ_US": 0.18,
                          "EQ_HLTH": 0.12, "EQ_DIV": 0.15, "GOLD": 0.10})
    acct = Account("T1", u.copy(), c)
    i = ref.index["EQ_US"]
    batch = comp.review("T1", 3, balanced, u, c, PRICES, [Order(i, Side.BUY, 10.0)], 0.0).approved
    return comp, exe, acct, batch


def test_signed_batch_books_exact_approved_state(ref, balanced):
    _, exe, acct, batch = setup(ref, balanced)
    exe.execute(batch, acct)
    assert np.array_equal(acct.units, batch.expected.units) and acct.cash == batch.expected.cash


def test_tampered_orders_rejected(ref, balanced):
    _, exe, acct, batch = setup(ref, balanced)
    forged = replace(batch, orders=(Order(ref.index["CRYPTO"], Side.BUY, 1e6),))
    with pytest.raises(UnauthorisedTradeError):
        exe.execute(forged, acct)


def test_wrong_key_or_wrong_account_rejected(ref, balanced):
    _, _, acct, batch = setup(ref, balanced)
    with pytest.raises(UnauthorisedTradeError):
        ExecutionAgent(ref, b"other-key").execute(batch, acct)
    with pytest.raises(UnauthorisedTradeError):
        ExecutionAgent(ref, b"key").execute(batch, Account("T2", acct.units, acct.cash))


def test_replay_is_a_no_op(ref, balanced):
    """Re-delivering the batch just booked changes nothing (idempotent); see test_concurrency.py."""
    _, exe, acct, batch = setup(ref, balanced)
    exe.execute(batch, acct)
    units, cash = acct.units.copy(), acct.cash
    exe.execute(batch, acct)  # replay
    assert np.array_equal(acct.units, units) and acct.cash == cash
    assert exe.batches == 1 and exe.duplicates_suppressed == 1


def test_value_conservation(ref):
    rng = np.random.default_rng(0)
    for _ in range(200):
        units = rng.uniform(0, 100, ref.n)
        cash = float(rng.uniform(0, 1e4))
        orders = []
        for i in rng.choice(ref.n, size=6, replace=False):
            if rng.random() < 0.5 and units[i] > 0:
                orders.append(Order(int(i), Side.SELL, float(units[i] * rng.uniform(0.1, 1))))
            else:
                orders.append(Order(int(i), Side.BUY, float(rng.uniform(0.1, 10))))
        flow = float(rng.uniform(-100, 100))
        r = apply_batch(units, cash, PRICES, orders, flow, ref.cost)
        assert nav(r.units, r.cash, PRICES) == pytest.approx(nav(units, cash, PRICES) + flow - r.costs, rel=1e-12)
        assert r.costs >= 0


def test_full_sell_leaves_exact_zero(ref):
    units = np.zeros(ref.n)
    units[0] = 0.1 + 0.2  # classic float dust
    r = apply_batch(units, 0.0, PRICES, [Order(0, Side.SELL, float(units[0]))], 0.0, ref.cost)
    assert r.units[0] == 0.0
