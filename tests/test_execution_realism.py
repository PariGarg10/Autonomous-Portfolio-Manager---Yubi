"""Execution realism: square-root market impact, participation limits, T+1 settlement."""

from dataclasses import replace

import numpy as np
import pytest

from apms import runner
from apms.agents.compliance import ComplianceAgent, check_state
from apms.agents.execution import Account, ExecutionAgent, UnauthorisedTradeError
from apms.agents.portfolio_manager import PortfolioManagerAgent
from apms.clients import generate_clients
from apms.config import SimConfig
from apms.domain import Order, Side
from apms.market import MarketSimulator
from apms.orchestrator import Orchestrator
from apms.scenarios import Restriction, Scenario
from apms.transition import apply_batch, nav, settle_due, settled_cash, settlement_low_point, trade_cost
from apms.universe import DEFAULT_UNIVERSE, ReferenceData
from conftest import PRICES, holdings
from helpers import assert_hard_invariants

KEY = b"k" * 32
OK = {"GOVT_S": 0.15, "CORP_IG": 0.15, "GOVT_L": 0.10, "EQ_US": 0.18, "EQ_HLTH": 0.12, "EQ_DIV": 0.15, "GOLD": 0.10}


# ----------------------------------------------------------------- market impact
def test_impact_follows_the_square_root_law():
    k = 1e-6
    _, small = trade_cost(1e6, 0.0, k)
    _, big = trade_cost(4e6, 0.0, k)
    assert big / 4e6 == pytest.approx(2 * small / 1e6)  # 4x the size -> 2x the cost rate
    assert trade_cost(1e6, 5e-4, 0.0) == (500.0, 0.0)  # no impact coefficient -> fee only


def test_impact_is_charged_and_value_is_conserved(ref):
    rng = np.random.default_rng(3)
    impact = rng.uniform(1e-7, 1e-5, ref.n)
    for _ in range(100):
        units = rng.uniform(0, 1000, ref.n)
        cash = float(rng.uniform(0, 1e5))
        orders = [Order(int(i), Side.SELL, float(units[i] * 0.5)) for i in range(0, ref.n, 3)]
        orders += [Order(int(i), Side.BUY, float(rng.uniform(1, 50))) for i in range(1, ref.n, 3)]
        with_impact = apply_batch(units, cash, PRICES, orders, 0.0, ref.cost, impact=impact)
        without = apply_batch(units, cash, PRICES, orders, 0.0, ref.cost)
        assert with_impact.costs == pytest.approx(without.costs + with_impact.impact_costs)
        assert with_impact.impact_costs > 0
        assert nav(with_impact.units, with_impact.cash, PRICES) == pytest.approx(
            nav(units, cash, PRICES) - with_impact.costs, rel=1e-12)


def test_impact_coefficients_are_signed(ref, balanced):
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    u, c = holdings(ref, OK)
    acct = Account("T1", u.copy(), c)
    impact = np.full(ref.n, 1e-6)
    batch = comp.review("T1", 3, balanced, u, c, PRICES, [Order(ref.index["EQ_US"], Side.BUY, 10.0)], 0.0,
                        impact=impact).approved
    with pytest.raises(UnauthorisedTradeError):
        exe.execute(replace(batch, impact=impact / 100), acct)  # cheaper fills than approved
    exe.execute(batch, acct)
    assert np.array_equal(acct.units, batch.expected.units)


# ----------------------------------------------------------- participation limit
def test_order_above_the_allowance_is_refused_even_for_remediation(ref, balanced):
    comp = ComplianceAgent(ref, KEY)
    u, c = holdings(ref, OK)
    cap = np.full(ref.n, 5_000.0)
    big = [Order(ref.index["EQ_US"], Side.SELL, 10_000.0 / PRICES[ref.index["EQ_US"]])]
    for remediation in (False, True):
        r = comp.review("T1", 3, balanced, u, c, PRICES, big, 0.0, remediation, capacity=cap)
        assert r.approved is None and r.violations[0].rule == "PARTICIPATION_LIMIT"
    small = [Order(ref.index["EQ_US"], Side.SELL, 4_000.0 / PRICES[ref.index["EQ_US"]])]
    assert comp.review("T1", 3, balanced, u, c, PRICES, small, 0.0, capacity=cap).approved is not None


def test_pm_orders_are_clipped_to_the_allowance(ref):
    pm = PortfolioManagerAgent(ref, 0.03, 0.02, 0.005, 2.0)
    u, c = holdings(ref, {"EQ_US": 0.6})
    target = np.zeros(ref.n)
    target[ref.index["GOVT_S"]] = 0.6
    cap = np.full(ref.n, 20_000.0)
    orders = pm.orders_for(target, 0.4, u, c, PRICES, 0.0, 0.0, cap, np.full(ref.n, 1e-6))
    assert orders and all(o.units * PRICES[o.instrument] <= cap[o.instrument] * (1 + 1e-12) for o in orders)


# ------------------------------------------------------------------- settlement
def test_trades_settle_next_day_and_withdrawals_are_paid_next_day(ref):
    u, c = holdings(ref, {"EQ_US": 0.5})
    i, j = ref.index["EQ_US"], ref.index["GOVT_S"]
    r = apply_batch(u, c, PRICES, [Order(i, Side.SELL, 100.0), Order(j, Side.BUY, 50.0)], -1_000.0, ref.cost,
                    pending={}, day=7, lags=ref.settle_days)
    sell = 100.0 * PRICES[i] * (1 - ref.cost[i])
    buy = 50.0 * PRICES[j] * (1 + ref.cost[j])
    assert r.pending == {8: pytest.approx(sell - buy - 1_000.0)}  # everything nets on T+1
    assert settled_cash(r.cash, r.pending) == pytest.approx(c)  # nothing has settled yet
    assert settle_due(r.pending, 7) == r.pending and settle_due(r.pending, 8) == {}


def test_mixed_settlement_cycles_cannot_overdraw(ref, balanced):
    """Selling a T+2 fund to buy a T+1 fund with the proceeds would overdraw on T+1."""
    slow = ReferenceData(tuple(replace(x, settle_days=2) if x.ticker == "EQ_US" else x
                               for x in DEFAULT_UNIVERSE))
    comp = ComplianceAgent(slow, KEY)
    u, cash = holdings(slow, OK)  # 5% = $50k settled cash
    i, j = slow.index["EQ_US"], slow.index["EQ_HLTH"]
    orders = [Order(i, Side.SELL, 60_000.0 / PRICES[i]), Order(j, Side.BUY, 60_000.0 / PRICES[j])]
    r = comp.review("T1", 3, balanced, u, cash, PRICES, orders, 0.0, pending={})
    assert r.approved is None and any(v.rule == "SETTLEMENT_OVERDRAFT" for v in r.violations)
    same_cycle = ComplianceAgent(ReferenceData(DEFAULT_UNIVERSE), KEY)  # both T+1: nets, allowed
    assert same_cycle.review("T1", 3, balanced, u, cash, PRICES, orders, 0.0, pending={}).approved is not None


def test_settlement_low_point():
    assert settlement_low_point(100.0, {5: -150.0, 6: 200.0}) == pytest.approx(-100.0)  # settled 50, then -150
    assert check_state(np.zeros(len(DEFAULT_UNIVERSE)), 100.0, PRICES, _any_mandate(),
                       ReferenceData(DEFAULT_UNIVERSE), {5: -150.0, 6: 200.0})[0].rule == "SETTLEMENT_OVERDRAFT"


def _any_mandate():
    from apms.clients import mandate_for_profile
    return mandate_for_profile("T", 3)


# --------------------------------------------------------------- whole system
def _illiquid_run(n_days=60):
    """A sanction on the most widely held fund, in a market 1000x less liquid than default."""
    thin = tuple(replace(x, adv_usd=x.adv_usd / 1000) for x in DEFAULT_UNIVERSE)
    ref = ReferenceData(thin)
    rng = np.random.default_rng(11)
    clients = generate_clients(8, rng)
    scen = Scenario("sanction")
    scen.add(10, Restriction("EQ_US", True))
    market = MarketSimulator(thin).generate(n_days, 252, rng)
    cfg = SimConfig(n_days=n_days, n_clients=8, scenario="sanction", desk_threads=1)
    return Orchestrator(cfg, ref, clients, market, scen).run(), ref


def test_forced_sale_beyond_one_day_is_cured_over_days_and_never_silent():
    res, ref = _illiquid_run()
    assert_hard_invariants(res)  # incl. no participation breach, every breach-day escalated
    assert res.stats["liquidity_escalation_days"] > 0
    assert res.stats["mandate_amendments"] == 0  # liquidity is not a mandate problem
    i = ref.index["EQ_US"]
    held_after = {}
    for e in res.ledger.entries:
        if e["kind"] == "EXECUTED" and e["day"] >= 10:
            for tk, side, _q in e["data"]["orders"]:
                assert not (tk == "EQ_US" and side == "BUY")
    for b in res.books:
        held_after[b.spec.client_id] = b.account.units[i]
    assert all(v == 0.0 for v in held_after.values())  # fully sold by the end
    causes = {e["data"]["cause"] for e in res.ledger.entries if e["kind"] == "ESCALATION"}
    assert causes == {"liquidity"}


def _run(**kw):
    return runner.run(replace(SimConfig(), n_clients=20, n_days=80, scenario="adversarial", **kw))


def test_capacity_scales_with_firm_size():
    small, huge = _run(), _run(aum_scale=1000.0)
    for r in (small, huge):
        assert_hard_invariants(r)
    bps = [r.stats["impact_costs"] / r.stats["traded_notional"] * 1e4 for r in (small, huge)]
    assert bps[1] > 5 * bps[0]  # sqrt(1000)~32x per order, less after orders are clipped/split
    assert huge.stats["liquidity_escalation_days"] >= small.stats["liquidity_escalation_days"]


def test_frictionless_mode_still_works():
    r = _run(realistic_execution=False)
    assert_hard_invariants(r)
    assert r.stats["impact_costs"] == 0.0 and all(not b.account.pending for b in r.books)


def test_withdrawals_are_paid_in_full_eventually():
    r = _run(aum_scale=1000.0)
    assert r.stats["unpaid_client_flows_at_end"] == pytest.approx(0.0, abs=1.0)


def test_capacity_study_cli(tmp_path):
    from apms import capacity
    out = tmp_path / "cap.json"
    assert capacity.main(["--scales", "100", "--days", "40", "--workers", "2", "--out", str(out)]) == 0
    import json
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["run"] for r in rows] == ["frictionless", "x100"]
    assert rows[1]["impact_bps_of_traded"] > rows[0]["impact_bps_of_traded"] == 0.0
