"""The independent verifier: rule boundaries, agreement with apply_batch, and proof it catches bugs."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apms.agents.compliance import ApprovedBatch, ComplianceAgent
from apms.agents.execution import Account, ExecutionAgent, VerifierRejection
from apms.clients import mandate_for_profile
from apms.domain import Order, Side
from apms.report import invariant_failures
from apms.scenarios import Scenario
from apms.transition import apply_batch, batch_digest, state_hash
from apms.universe import DEFAULT_UNIVERSE, ReferenceData
from apms.verifier import HARD, SOFT, Claimed, IndependentVerifier
from conftest import PRICES, holdings
from helpers import assert_hard_invariants, run_custom

KEY = b"v" * 32
OK = {"GOVT_S": 0.15, "CORP_IG": 0.15, "GOVT_L": 0.10, "EQ_US": 0.18, "EQ_HLTH": 0.12, "EQ_DIV": 0.15, "GOLD": 0.10}


def rules(res, severity=None):
    return {f.rule for f in res.findings if severity is None or f.severity == severity}


def forge(ref, comp, units, cash, orders, flow=0.0, day=3, impact=None, cid="T1"):
    """A batch signed with the real key but never reviewed: a compromised or buggy Compliance."""
    exp = apply_batch(units, cash, PRICES, orders, flow, ref.cost, impact=impact)
    base = state_hash(units, cash)
    digest = batch_digest(cid, day, orders, flow, PRICES, base, impact)
    return ApprovedBatch(cid, day, tuple(orders), flow, PRICES.copy(), digest, comp.sign(digest), exp, base,
                         impact)


@pytest.fixture
def v(ref):
    return IndependentVerifier(ref)


# ----------------------------------------------------------------- HARD rule boundaries
def test_buy_at_the_rating_ceiling_passes_one_above_fails(ref, v, balanced):
    u, c = holdings(ref, OK)
    at = v.verify(u, c, [Order(ref.index["EQ_TECH"], Side.BUY, 1.0)], 0.0, PRICES, balanced)  # rating 4 = ceiling
    above = v.verify(u, c, [Order(ref.index["CRYPTO"], Side.BUY, 1.0)], 0.0, PRICES, balanced)  # rating 5
    assert "INELIGIBLE_BUY" not in rules(at) and at.ok
    assert "INELIGIBLE_BUY" in rules(above, HARD) and not above.ok


def test_sanctioned_and_excluded_buys_are_hard(ref, v, balanced):
    u, c = holdings(ref, OK)
    ref.set_restricted("EQ_US", True)
    assert "INELIGIBLE_BUY" in rules(v.verify(u, c, [Order(ref.index["EQ_US"], Side.BUY, 1.0)], 0.0, PRICES,
                                              balanced), HARD)
    no_tobacco = replace(balanced, excluded_sectors=frozenset({"tobacco"}))
    r = v.verify(u, c, [Order(ref.index["EQ_TOBC"], Side.BUY, 1.0)], 0.0, PRICES, no_tobacco)
    assert "INELIGIBLE_BUY" in rules(r, HARD)
    # Selling a sanctioned holding is the cure, never a violation.
    assert v.verify(u, c, [Order(ref.index["EQ_US"], Side.SELL, u[ref.index["EQ_US"]])], 0.0, PRICES,
                    balanced).ok


def test_selling_exactly_the_holding_passes_a_hair_more_fails(ref, v, balanced):
    u, c = holdings(ref, OK)
    i = ref.index["EQ_US"]
    exact = v.verify(u, c, [Order(i, Side.SELL, u[i])], 0.0, PRICES, balanced)
    assert exact.ok and exact.post_units[i] == 0.0
    more = v.verify(u, c, [Order(i, Side.SELL, u[i] * (1 + 1e-9))], 0.0, PRICES, balanced)
    assert {"OVERSELL", "NEGATIVE_POSITION"} <= rules(more, HARD)


def test_spending_all_cash_passes_one_dollar_more_fails(ref, v):
    u, c = holdings(ref, OK)
    i = ref.index["GOVT_S"]
    per_unit = PRICES[i] * (1 + ref.cost[i])
    fits = v.verify(u, c, [Order(i, Side.BUY, (c - 1.0) / per_unit)], 0.0, PRICES, None)
    over = v.verify(u, c, [Order(i, Side.BUY, (c + 1.0) / per_unit)], 0.0, PRICES, None)
    assert fits.ok and "NEGATIVE_CASH" in rules(over, HARD)


def test_participation_allowance_boundary(ref, v):
    u, c = holdings(ref, OK)
    i = ref.index["EQ_US"]
    cap = np.full(ref.n, 10_000.0)
    assert v.verify(u, c, [Order(i, Side.SELL, 9_999.0 / PRICES[i])], 0.0, PRICES, None, capacity=cap).ok
    r = v.verify(u, c, [Order(i, Side.SELL, 10_001.0 / PRICES[i])], 0.0, PRICES, None, capacity=cap)
    assert "PARTICIPATION_LIMIT" in rules(r, HARD)


def test_settlement_overdraft_with_mixed_cycles(balanced):
    slow = ReferenceData(tuple(replace(x, settle_days=2) if x.ticker == "EQ_US" else x for x in DEFAULT_UNIVERSE))
    v = IndependentVerifier(slow)
    u, c = holdings(slow, OK)  # $50k settled cash
    i, j = slow.index["EQ_US"], slow.index["EQ_HLTH"]
    orders = [Order(i, Side.SELL, 60_000 / PRICES[i]), Order(j, Side.BUY, 60_000 / PRICES[j])]
    assert "SETTLEMENT_OVERDRAFT" in rules(v.verify(u, c, orders, 0.0, PRICES, balanced, pending={}), HARD)
    small = [Order(i, Side.SELL, 40_000 / PRICES[i]), Order(j, Side.BUY, 40_000 / PRICES[j])]
    assert v.verify(u, c, small, 0.0, PRICES, balanced, pending={}).ok


def test_malformed_orders(ref, v):
    u, c = holdings(ref, OK)
    for bad in ([Order(99, Side.BUY, 1.0)], [Order(0, Side.BUY, -1.0)], [Order(0, Side.BUY, float("nan"))],
                [Order(0, Side.BUY, 1.0), Order(0, Side.BUY, 1.0)]):
        assert "MALFORMED_ORDER" in rules(v.verify(u, c, bad, 0.0, PRICES, None), HARD)


def test_disagreement_tolerance_is_one_part_in_a_billion(ref, v, balanced):
    u, c = holdings(ref, OK)
    orders = [Order(ref.index["EQ_US"], Side.BUY, 50.0)]
    exp = apply_batch(u, c, PRICES, orders, 0.0, ref.cost)
    nav = 1_000_000.0
    same = v.verify(u, c, orders, 0.0, PRICES, balanced, claimed=Claimed(exp.units, exp.cash + 1e-4, exp.costs))
    off = v.verify(u, c, orders, 0.0, PRICES, balanced,
                   claimed=Claimed(exp.units, exp.cash + 2e-9 * nav, exp.costs))
    assert same.ok and not same.disagreement
    assert off.disagreement and "DISAGREEMENT" in rules(off, HARD)


# ---------------------------------------------------------------- SOFT rule boundaries
def test_concentration_exactly_at_the_cap_is_fine_just_above_is_soft(ref, v, balanced):
    u, c = holdings(ref, {**OK, "EQ_US": 0.20})
    c = 1_000_000.0 - float(u @ PRICES)
    assert "CONCENTRATION" not in rules(v.verify(u, c, [], 0.0, PRICES, balanced))
    u2, c2 = holdings(ref, {**OK, "EQ_US": 0.2001})
    r = v.verify(u2, c2, [], 0.0, PRICES, balanced)
    assert "CONCENTRATION" in rules(r, SOFT) and r.ok  # reported, never blocking


def test_band_reserve_and_risk_score_are_soft(ref, v, balanced):
    u, c = holdings(ref, {"CRYPTO": 0.15, "EQ_TECH": 0.2, "EQ_SMALL": 0.2, "EQ_EM": 0.2, "CORP_HY": 0.24})
    r = v.verify(u, c, [], 0.0, PRICES, balanced)
    assert {"CLASS_BAND", "LIQUIDITY_RESERVE", "RISK_SCORE", "UNSUITABLE_HOLDING"} <= rules(r, SOFT)
    assert r.ok


# ------------------------------------------------- agreement with the shared transition
def test_agrees_with_apply_batch_including_impact_and_settlement(ref, v, balanced):
    rng = np.random.default_rng(5)
    for _ in range(200):
        u = rng.uniform(0, 2000, ref.n)
        c = float(rng.uniform(0, 2e5))
        impact = rng.uniform(0, 1e-5, ref.n)
        orders = [Order(int(i), Side.SELL, float(u[i] * rng.uniform(0.1, 1.0))) for i in range(0, ref.n, 3)]
        orders += [Order(int(i), Side.BUY, float(rng.uniform(1, 40))) for i in range(1, ref.n, 4)]
        flow = float(rng.uniform(-5e4, 5e4))
        pending = {1: float(rng.uniform(-1e3, 1e3))}
        exp = apply_batch(u, c, PRICES, orders, flow, ref.cost, impact=impact, pending=pending, day=1,
                          lags=ref.settle_days)
        r = v.verify(u, c, orders, flow, PRICES, None, impact=impact, pending=pending, day=1,
                     claimed=Claimed(exp.units, exp.cash, exp.costs, exp.pending))
        assert not r.disagreement and "CONSERVATION" not in rules(r)


# ------------------------------------------------------------------- property test
N = len(DEFAULT_UNIVERSE)


def compliant_start(mandate, ref, direction, mix):
    """A random compliant portfolio: a mix of two vertices of the mandate's feasible set
    (linear constraints, so any mix of feasible points is feasible), with a 3pp buffer."""
    from scipy.optimize import linprog

    from apms.optim import build_constraints

    cons = build_constraints(mandate, ref, 0.03, 0.01)

    def vertex(c):
        r = linprog(np.append(c, 0.0), A_ub=cons.a_ub, b_ub=cons.b_ub, A_eq=np.ones((1, cons.n + 1)),
                    b_eq=[1.0], bounds=cons.bounds, method="highs")
        return r.x

    return mix * vertex(np.asarray(direction)) + (1 - mix) * vertex(-np.asarray(direction))


order_st = st.lists(st.tuples(st.integers(0, N - 1), st.sampled_from([Side.BUY, Side.SELL]),
                              st.floats(0.01, 1.0)), max_size=5)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(profile=st.integers(1, 5), direction=st.lists(st.floats(-1, 1), min_size=N, max_size=N),
       mix=st.floats(0, 1), raw=order_st, flow=st.floats(-0.05, 0.05))
def test_property_compliance_approval_implies_verifier_ok_and_hard_implies_refusal(profile, direction, mix, raw,
                                                                                   flow):
    ref = ReferenceData(DEFAULT_UNIVERSE)
    mandate = mandate_for_profile("T1", profile)
    nav0 = 1_000_000.0
    x = compliant_start(mandate, ref, direction, mix)
    u = np.maximum(x[:-1], 0.0) * nav0 / PRICES
    c = nav0 - float(u @ PRICES)
    # Small trades (up to 10% of a holding, or 2% of NAV), some of them deliberately bad
    # (ineligible buys, buys the cash cannot fund).
    seen, orders = set(), []
    for i, side, f in raw:
        if (i, side) in seen or (i, Side.BUY if side is Side.SELL else Side.SELL) in seen:
            continue
        seen.add((i, side))
        q = u[i] * 0.1 * f if side is Side.SELL else 0.02 * nav0 * f / PRICES[i]
        if q > 0:
            orders.append(Order(i, side, float(q)))
    cash_flow = flow * nav0
    comp, exe, v = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY), IndependentVerifier(ref)

    # (a) Whatever Compliance approves, the verifier agrees with and finds no HARD problem in.
    r = comp.review("T1", 3, mandate, u, c, PRICES, orders, cash_flow)
    if r.approved is not None:
        APPROVED.append(1)
        e = r.approved.expected
        check = v.verify(u, c, orders, cash_flow, PRICES, mandate, claimed=Claimed(e.units, e.cash, e.costs))
        assert check.ok and not check.disagreement, check.violations

    # (b) Even a batch signed without review is refused whenever the verifier finds a HARD problem.
    forged = forge(ref, comp, u, c, orders, cash_flow)
    check = v.verify(u, c, orders, cash_flow, PRICES, mandate)
    acct = Account("T1", u.copy(), c)
    if check.ok:
        exe.execute(forged, acct, mandate)
    else:
        HARD_SEEN.append(1)
        with pytest.raises(VerifierRejection):
            exe.execute(forged, acct, mandate)
        assert np.array_equal(acct.units, u) and acct.cash == c  # nothing booked


APPROVED: list[int] = []
HARD_SEEN: list[int] = []


def test_property_test_exercised_both_branches():
    """Guards against a vacuous property test: both branches must have been hit many times."""
    test_property_compliance_approval_implies_verifier_ok_and_hard_implies_refusal()
    assert len(APPROVED) >= 30 and len(HARD_SEEN) >= 30, (len(APPROVED), len(HARD_SEEN))


# ------------------------------------------------ the verifier catches common-mode bugs
def test_compromised_compliance_cannot_book_an_ineligible_buy(ref, balanced):
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    u, c = holdings(ref, OK)
    acct = Account("T1", u.copy(), c)
    batch = forge(ref, comp, u, c, [Order(ref.index["CRYPTO"], Side.BUY, 10.0)])  # signed, never reviewed
    with pytest.raises(VerifierRejection, match="INELIGIBLE_BUY"):
        exe.execute(batch, acct, balanced)
    assert exe.verifier_rejections == 1 and np.array_equal(acct.units, u)


def _buggy_apply_batch(real):
    """apply_batch with one injected bug: the fee on buy orders is dropped."""
    def bugged(units, cash, prices, orders, cash_flow, cost_rate, **kw):
        free_buys = cost_rate.copy()
        if any(o.side is Side.BUY for o in orders):
            free_buys[[o.instrument for o in orders if o.side is Side.BUY]] = 0.0
        return real(units, cash, prices, orders, cash_flow, free_buys, **kw)
    return bugged


def test_mutation_bug_in_shared_transition_is_caught(monkeypatch):
    """Compliance and Execution share the same buggy transition and agree with each other;
    only the independent verifier notices. The run fails its invariant gate."""
    import apms.agents.compliance as comp_mod
    import apms.agents.execution as exe_mod

    bugged = _buggy_apply_batch(comp_mod.apply_batch)
    monkeypatch.setattr(comp_mod, "apply_batch", bugged)
    monkeypatch.setattr(exe_mod, "apply_batch", bugged)
    res = run_custom(Scenario("mutant"), n_days=30, n_clients=4)
    s = res.stats
    assert s["verifier_disagreements"] > 0 and s["verifier_rejections"] >= s["verifier_disagreements"]
    assert s["batches_executed"] == 0  # every buggy batch was refused: the system failed closed
    kinds = {e["kind"] for e in res.ledger.entries}
    assert "VERIFIER_REJECT" in kinds and "EXECUTED" not in kinds
    inv = {"silent_breach_days": 0, "unsuitable_trades": 0, "unapproved_or_negative_bookings": 0,
           "ledger_chain_valid": True, **{k: s[k] for k in ("verifier_rejections", "verifier_disagreements")}}
    assert "verifier disagreements with the approved state" in invariant_failures(inv)


def test_without_bugs_the_verifier_never_fires():
    res = run_custom(Scenario("clean"), n_days=30, n_clients=4)
    assert_hard_invariants(res)
    assert res.stats["verifier_rejections"] == 0 and res.stats["verifier_checks"] > 0



def test_post_trade_suitability_audit_does_not_rely_on_the_shared_eligibility_rule(monkeypatch):
    """Break ``ReferenceData.eligible`` (used by the PM's optimiser and by Compliance) so that it
    allows everything. The post-trade audit uses the verifier's own rules, so it still knows a
    conservative client may not hold CRYPTO; and the run still books nothing unsuitable."""
    from apms import universe
    from apms.clients import ClientSpec

    monkeypatch.setattr(universe.ReferenceData, "eligible", lambda self, mandate: np.ones(self.n, dtype=bool))
    from helpers import build_custom

    orch = build_custom(Scenario("broken-eligibility"), [ClientSpec("K", "K", 1e6, mandate_for_profile("K", 1))],
                        n_days=30)
    crypto = orch.ref.index["CRYPTO"]
    assert orch.ref.eligible(orch.books[0].mandate)[crypto]  # the shared rule is broken...
    assert orch.auditor.may_hold(crypto, orch.books[0].mandate) is not None  # ...the audit is not
    res = orch.run()
    assert res.stats["unsuitable_trades"] == 0
    held = {orch.ref.tickers[i] for i in np.flatnonzero(res.books[0].account.units > 0)}
    assert "CRYPTO" not in held
