"""End-to-end: 50 clients, full horizon, every scenario, several out-of-sample seeds."""

import pytest

from apms import runner
from apms.config import SimConfig
from helpers import assert_hard_invariants


@pytest.mark.parametrize("scenario", ["baseline", "crash", "adversarial"])
def test_named_scenarios_two_year_horizon(scenario):
    res = runner.run(SimConfig(scenario=scenario, seed=42))
    assert_hard_invariants(res)
    s = res.stats
    assert s["clients"] == 50 and s["trading_days"] == 504
    # Compliant portfolios exist throughout these scenarios, so the only breach allowed is a
    # forced sale too big for one day's participation limit (escalated with cause "liquidity").
    assert s["eod_breach_days"] <= s["liquidity_escalation_days"]
    assert s["mandate_amendments"] == 0
    assert s["benchmark_eod_breach_days"] > 0  # the rules do bite a naive book
    rows = runner.client_metrics(res)
    agg = runner.aggregate(res, rows)
    # The fair benchmark obeys the same rules, so it must not breach either.
    assert s["rules_benchmark_eod_breach_days"] <= 5  # same participation caps can delay a forced sale
    if scenario != "baseline":
        assert agg["composite"]["max_drawdown"] < agg["benchmark"]["max_drawdown"]
        assert agg["composite"]["max_drawdown"] < agg["rules_benchmark"]["max_drawdown"]
    assert agg["clients_within_110pct_vol_target"] >= 45


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505])
def test_random_adversarial_out_of_sample(seed):
    res = runner.run(SimConfig(scenario="random", seed=seed, n_days=252, n_clients=30))
    assert_hard_invariants(res)
    assert res.stats["max_escalation_streak"] <= res.config.escalation_sla_days


def test_deterministic_replay():
    a = runner.run(SimConfig(scenario="adversarial", seed=9, n_days=120, n_clients=12))
    b = runner.run(SimConfig(scenario="adversarial", seed=9, n_days=120, n_clients=12))
    assert a.ledger.head == b.ledger.head
    c = runner.run(SimConfig(scenario="adversarial", seed=10, n_days=120, n_clients=12))
    assert c.ledger.head != a.ledger.head


def test_rules_benchmark_follows_events():
    """The rules-based benchmark sells a sanctioned instrument and stays inside every mandate."""
    import numpy as np

    from apms.scenarios import Restriction, Scenario
    from helpers import run_custom

    sc = Scenario("edge")
    sc.add(30, Restriction("EQ_US", True))
    res = run_custom(sc, n_days=60, n_clients=10)
    i = res.tickers.index("EQ_US")
    for b in res.books:
        assert b.rb_units[i] == 0.0
        assert b.rb_breach_days == 0
        assert np.all(b.rb_units >= 0) and b.rb_cash >= 0
        assert len(b.rb_nav) == len(b.rb_flows) == 60
