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
    assert s["eod_breach_days"] == 0  # compliant portfolios exist throughout these scenarios
    assert s["benchmark_eod_breach_days"] > 0  # the rules do bite a naive book
    rows = runner.client_metrics(res)
    agg = runner.aggregate(res, rows)
    if scenario != "baseline":
        assert agg["composite"]["max_drawdown"] < agg["benchmark"]["max_drawdown"]
    assert agg["clients_within_110pct_vol_target"] >= 45


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505])
def test_random_adversarial_out_of_sample(seed):
    res = runner.run(SimConfig(scenario="random", seed=seed, n_days=252, n_clients=30))
    assert_hard_invariants(res)


def test_deterministic_replay():
    a = runner.run(SimConfig(scenario="adversarial", seed=9, n_days=120, n_clients=12))
    b = runner.run(SimConfig(scenario="adversarial", seed=9, n_days=120, n_clients=12))
    assert a.ledger.head == b.ledger.head
    c = runner.run(SimConfig(scenario="adversarial", seed=10, n_days=120, n_clients=12))
    assert c.ledger.head != a.ledger.head
