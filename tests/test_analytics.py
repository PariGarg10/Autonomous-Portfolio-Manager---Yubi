"""Calibration, risk-matching, tail estimation, ablation switches and sharding."""

from dataclasses import replace

import numpy as np
import pytest

from apms import runner
from apms.agents.research import Forecast, estimate_tail_dof
from apms.agents.risk import RiskAgent
from apms.clients import mandate_for_profile
from apms.config import SimConfig
from apms.metrics import kupiec_pof, risk_calibration, risk_matched


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    assert kupiec_pof(50, 1000, 0.05) > 0.5  # exactly the expected rate
    assert kupiec_pof(100, 1000, 0.05) < 0.001  # double the expected rate
    assert kupiec_pof(0, 1000, 0.05) < 0.001  # never breaching is also miscalibrated
    assert 0.0 <= kupiec_pof(3, 10, 0.01) <= 1.0


def test_calibration_of_a_perfect_model():
    rng = np.random.default_rng(0)
    sig = [rng.uniform(0.002, 0.02, 2000) for _ in range(5)]
    # realised return of day t+1 drawn with the vol predicted at day t
    real = [np.concatenate([[0.0], rng.normal(0, s[:-1])]) for s in sig]
    q = [np.tile([1.6448536, 2.3263479], (len(s), 1)) for s in sig]
    c = risk_calibration(sig, real, quantiles=q)
    assert c["z_std"] == pytest.approx(1.0, abs=0.03)
    assert c["var95_exception_rate"] == pytest.approx(0.05, abs=0.006)
    assert c["var99_kupiec_p"] > 0.01
    for b in c["curve"]:
        assert b["realised_vol"] == pytest.approx(b["predicted_vol"], rel=0.1)


def test_risk_matched_hits_target_vol_and_never_levers():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0004, 0.012, 504)
    m = risk_matched(r, 0.08, 0.035)
    assert m.std(ddof=1) * np.sqrt(252) == pytest.approx(0.08, rel=1e-6)
    low = rng.normal(0.0, 0.001, 504)
    assert np.array_equal(risk_matched(low, 0.2, 0.035), low)  # k capped at 1: no leverage


def test_tail_dof_tells_fat_from_thin_tails():
    rng = np.random.default_rng(2)
    normal = rng.normal(0, 0.01, (500, 10))
    fat = rng.standard_t(5, (500, 10)) * 0.01
    assert estimate_tail_dof(normal) >= 15
    assert estimate_tail_dof(fat) < 12
    assert Forecast(np.zeros(1), np.eye(1), 5.0).var_multiplier(0.99) > \
        Forecast(np.zeros(1), np.eye(1), 30.0).var_multiplier(0.99)


def test_risk_agent_switch():
    m = mandate_for_profile("X", 3)
    on, off = RiskAgent(), RiskAgent(enabled=False)
    for a in (on, off):
        a.market_stressed = True
    assert on.vol_budget("X", m) < m.target_vol
    assert off.vol_budget("X", m) == m.target_vol


@pytest.mark.parametrize("flags", [{"use_signal": False}, {"use_risk_agent": False}, {"use_vol_target": False}])
def test_ablation_variants_keep_every_invariant(flags):
    from helpers import assert_hard_invariants

    res = runner.run(replace(SimConfig(), scenario="adversarial", seed=11, n_days=150, n_clients=15, **flags))
    assert_hard_invariants(res)


def test_sharded_run_is_identical_to_single_process():
    cfg = replace(SimConfig(), scenario="adversarial", seed=5, n_days=120, n_clients=12)
    single = runner.run(cfg)
    shards = runner.run_sharded(cfg, 3)
    a = {b.spec.client_id: (b.nav_end, b.account.cash, b.account.units.tolist()) for b in single.books}
    b = {x.spec.client_id: (x.nav_end, x.account.cash, x.account.units.tolist()) for s in shards for x in s.books}
    assert a == b
    assert sum(len(s.books) for s in shards) == 12
