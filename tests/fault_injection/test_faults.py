"""Fault injection: break one part of the system at a time and check that it fails closed.

"Fails closed" means: when an agent breaks, nothing unapproved or unsuitable is booked,
an account in breach is escalated the same day (never a silent breach), the failure is
in the audit ledger, and every other client carries on normally.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apms.agents.compliance import ComplianceAgent
from apms.agents.execution import Account, ExecutionAgent, UnauthorisedTradeError
from apms.domain import Order, Side
from apms.scenarios import CashFlow, RatingChange, Scenario
from conftest import PRICES, holdings
from helpers import assert_hard_invariants, build_custom

KEY = b"f" * 32
OK = {"GOVT_S": 0.15, "CORP_IG": 0.15, "GOVT_L": 0.10, "EQ_US": 0.18, "EQ_HLTH": 0.12, "EQ_DIV": 0.15, "GOLD": 0.10}


class Boom(RuntimeError):
    """The injected failure."""


def entries(res, kind):
    return [e for e in res.ledger.entries if e["kind"] == kind]


def executed_days(res, client=None):
    return {e["day"] for e in entries(res, "EXECUTED") if client is None or e["client"] == client}


def fail_on_calls(obj, name, calls):
    """Make ``obj.name`` raise on the given call numbers (0-based); pass through otherwise."""
    real = getattr(obj, name)
    count = [0]
    fired: list[int] = []
    lock = threading.Lock()

    def wrapper(*a, **k):
        with lock:
            n = count[0]
            count[0] += 1
        if n in calls:
            fired.append(n)
            raise Boom(f"{name} call {n}")
        return real(*a, **k)

    setattr(obj, name, wrapper)
    return fired


# --------------------------------------------------------------------- optimiser
def test_optimizer_nan(monkeypatch):
    """Both numerical optimisers return NaN/inf: the PM falls back to the LP point,
    and no NaN ever reaches an order or an account."""
    import apms.agents.portfolio_manager as pm

    def nan(*a, **k):
        return np.full(len(PRICES) + 1, np.nan)

    def inf(*a, **k):
        return np.full(len(PRICES) + 1, np.inf)

    monkeypatch.setattr(pm, "solve_mean_variance", nan)
    monkeypatch.setattr(pm, "solve_min_variance", inf)
    res = build_custom(Scenario("nan")).run()
    assert_hard_invariants(res)
    methods = {e["data"]["method"] for e in entries(res, "EXECUTED")}
    assert methods and all(m.startswith(("feasible_lp", "hold", "remediation")) for m in methods)
    for b in res.books:
        assert np.all(np.isfinite(b.account.units)) and np.isfinite(b.account.cash)


# ----------------------------------------------------------------------- research
def test_research_failure_uses_last_valid_forecast():
    orch = build_custom(Scenario("research"))
    fail_on_calls(orch.research, "forecast", set(range(10, 15)))  # days 10..14
    res = orch.run()
    assert_hard_invariants(res)
    failed = [e for e in entries(res, "AGENT_FAILURE") if e["data"]["agent"] == "research"]
    assert [e["day"] for e in failed] == [10, 11, 12, 13, 14]
    assert all(e["data"]["error"] == "Boom" for e in failed)


def test_research_failure_on_day_one_halts_trading_until_a_forecast_exists():
    orch = build_custom(Scenario("research0"))
    fail_on_calls(orch.research, "forecast", {0})
    res = orch.run()
    assert_hard_invariants(res)  # the all-cash account is escalated, not silently in breach
    assert 0 not in executed_days(res)
    assert 1 in executed_days(res)  # initial funding happens as soon as a forecast exists
    assert {e["data"]["cause"] for e in entries(res, "ESCALATION") if e["day"] == 0} == {"no_forecast"}


def test_risk_agent_failure_keeps_yesterdays_risk_state():
    orch = build_custom(Scenario("risk"))
    fail_on_calls(orch.risk, "update_market", set(range(20, 30)))
    res = orch.run()
    assert_hard_invariants(res)
    assert len([e for e in entries(res, "AGENT_FAILURE") if e["data"]["agent"] == "risk"]) == 10


# --------------------------------------------------------------------- compliance
def test_compliance_unavailable_books_nothing_for_that_client():
    orch = build_custom(Scenario("comp"))
    victim = orch.books[2].spec.client_id
    real = orch.compliance.review

    def review(client_id, day, *a, **k):
        if client_id == victim and 0 <= day <= 5:
            raise Boom("compliance down")
        return real(client_id, day, *a, **k)

    orch.compliance.review = review
    res = orch.run()
    assert_hard_invariants(res)
    assert not executed_days(res, victim) & set(range(6))  # fail closed: no approval, no trade
    assert executed_days(res, orch.books[0].spec.client_id) & set(range(6))  # others unaffected
    fails = [e for e in entries(res, "AGENT_FAILURE") if e["client"] == victim]
    assert fails and all(e["day"] <= 5 for e in fails)


# ---------------------------------------------------------------------- execution
def test_crash_between_approve_and_book_then_retry(ref, balanced):
    """The desk crashes after Compliance signed but before (or after) Execution booked.
    Retrying the same signed batch books it at most once."""
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    u, c = holdings(ref, OK)
    acct = Account("T1", u.copy(), c)
    batch = comp.review("T1", 3, balanced, u, c, PRICES, [Order(ref.index["EQ_US"], Side.BUY, 10.0)],
                        0.0).approved
    # Crash before booking: nothing happened, the retry books once.
    first = exe.execute(batch, acct, balanced)
    # Crash after booking (the acknowledgement was lost): the retry is a no-op.
    again = exe.execute(batch, acct, balanced)
    assert again is first and exe.batches == 1 and exe.duplicates_suppressed == 1
    assert np.array_equal(acct.units, batch.expected.units) and acct.cash == batch.expected.cash


def test_tampered_signature_is_rejected(ref, balanced):
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    u, c = holdings(ref, OK)
    acct = Account("T1", u.copy(), c)
    batch = comp.review("T1", 3, balanced, u, c, PRICES, [Order(ref.index["EQ_US"], Side.BUY, 10.0)],
                        0.0).approved
    flipped = ("0" if batch.signature[0] != "0" else "1") + batch.signature[1:]
    from dataclasses import replace

    with pytest.raises(UnauthorisedTradeError, match="signature"):
        exe.execute(replace(batch, signature=flipped), acct, balanced)
    assert np.array_equal(acct.units, u) and acct.cash == c and exe.batches == 0


def test_execution_crash_mid_run_fails_closed():
    orch = build_custom(Scenario("exe"))
    fired = fail_on_calls(orch.execution, "execute", {0, 3, 10})  # call 0 = a client's initial funding
    res = orch.run()
    assert_hard_invariants(res)  # the unfunded all-cash account is escalated, not silently in breach
    assert fired == [0, 3, 10]
    assert len([e for e in entries(res, "AGENT_FAILURE") if e["data"]["agent"] == "desk"]) == 3


# ------------------------------------------------------------------------- events
def test_duplicate_event_is_applied_once():
    def scenario(times):
        sc = Scenario("dup")
        for _ in range(times):
            sc.add(10, RatingChange("CORP_IG", 3))
            sc.add(12, CashFlow("C001", 0.25))
        return sc

    once, twice = build_custom(scenario(1)).run(), build_custom(scenario(2)).run()
    assert [b.nav_end for b in once.books] == [b.nav_end for b in twice.books]
    dup = entries(twice, "DUPLICATE_EVENT_IGNORED")
    assert [(e["day"], e["data"]["event"]) for e in dup] == [(10, "RatingChange"), (12, "CashFlow")]
    assert_hard_invariants(twice)


# ------------------------------------------------------------------------- prices
def test_stale_prices_halt_trading_until_the_feed_refreshes():
    """Days 20-22 repeat day 19's closes for every instrument (a stuck feed)."""
    def freeze(market):
        b = market.burn_in
        for t in (20, 21, 22):
            market.prices[b + t] = market.prices[b + 19]

    sc = Scenario("stale")
    sc.add(21, CashFlow("C002", -0.10))  # a withdrawal requested while the feed is stuck
    res = build_custom(sc, market_edit=freeze).run()
    assert_hard_invariants(res)
    assert [e["day"] for e in entries(res, "PRICE_FEED_STALE")] == [20, 21, 22]
    assert not executed_days(res) & {20, 21, 22}  # no trade on prices that cannot be trusted
    paid = [e for e in entries(res, "EXECUTED") if e["client"] == "C002" and e["data"]["cash_flow"] < 0]
    assert paid and min(e["day"] for e in paid) >= 23  # the withdrawal is paid once prices refresh


# ----------------------------------------------------------------- chaos (property)
AGENTS = {"research": ("research", "forecast"), "risk": ("risk", "update_market"),
          "pm": ("pm", "candidates"), "compliance": ("compliance", "review"),
          "execution": ("execution", "execute")}


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(agent=st.sampled_from(sorted(AGENTS)), calls=st.sets(st.integers(0, 150), min_size=1, max_size=4))
def test_random_agent_kill(agent, calls):
    """Kill a random agent at random moments of a 60-day, 5-client run: the safety
    invariants hold and every failure is in the (valid) ledger."""
    orch = build_custom(Scenario("chaos"), n_days=60, n_clients=5)
    owner, method = AGENTS[agent]
    fired = fail_on_calls(getattr(orch, owner), method, calls)
    res = orch.run()
    s = res.stats
    assert s["unsuitable_trades"] == 0 and s["unapproved_or_negative_bookings"] == 0
    assert s["silent_breach_days"] == 0
    assert_hard_invariants(res)
    assert s["agent_failures"] == len(entries(res, "AGENT_FAILURE")) == len(fired)
