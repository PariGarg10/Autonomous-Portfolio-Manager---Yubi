"""Property tests: whatever the forecasts, every PM candidate is inside the mandate."""

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apms.agents.compliance import ComplianceAgent
from apms.agents.portfolio_manager import PortfolioManagerAgent
from apms.agents.research import Forecast
from apms.clients import ESG_SECTORS, mandate_for_profile
from apms.optim import build_constraints, solve_feasible
from apms.universe import DEFAULT_UNIVERSE, ReferenceData

N = len(DEFAULT_UNIVERSE)


def random_forecast(rng):
    a = rng.normal(size=(N, N)) * 0.05
    cov = a @ a.T + np.diag(rng.uniform(0.0004, 0.3, N))
    mu = rng.uniform(-0.1, 0.3, N)
    return Forecast(mu, cov)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(profile=st.integers(1, 5), seed=st.integers(0, 10_000),
       excl=st.sets(st.sampled_from(ESG_SECTORS)),
       single=st.sampled_from([None, 0.15, 0.2]))
def test_every_candidate_respects_mandate(profile, seed, excl, single):
    rng = np.random.default_rng(seed)
    ref = ReferenceData(DEFAULT_UNIVERSE)
    m = mandate_for_profile("P", profile, frozenset(excl), single)
    pm = PortfolioManagerAgent(ref, 0.035, 0.02, 0.005, 2.0)
    fc = random_forecast(rng)
    cur = rng.dirichlet(np.ones(N + 1))
    comp = ComplianceAgent(ref, b"k")
    prices = rng.uniform(5, 500, N)
    nav = 1e6
    seen = 0
    for cand in pm.candidates(m, fc, cur[:-1], float(cur[-1]), vol_cap=float(rng.uniform(0.02, 0.3))):
        seen += 1
        assert cand.weights.min() >= 0 and abs(cand.weights.sum() + cand.cash - 1) < 1e-7
        assert not np.any((cand.weights > 0) & ~ref.eligible(m))
        # From an all-cash account the orders to reach the candidate must be approved.
        orders = pm.orders_for(cand.weights, cand.cash, np.zeros(N), nav, prices, 0.0, 0.0)
        assert comp.review("P", 0, m, np.zeros(N), nav, prices, orders, 0.0).approved is not None
    assert seen >= 1


def test_vol_cap_respected_when_feasible(ref):
    rng = np.random.default_rng(1)
    fc = random_forecast(rng)
    m = mandate_for_profile("P", 5)
    pm = PortfolioManagerAgent(ref, 0.035, 0.02, 0.005, 2.0)
    cand = next(pm.candidates(m, fc, np.zeros(N), 1.0, vol_cap=0.25))
    if cand.method == "mean_variance":
        assert np.sqrt(cand.weights @ fc.cov @ cand.weights) <= 0.25 * (1 + 1e-4)


def test_infeasible_mandate_detected(ref):
    m = mandate_for_profile("P", 1)
    for t in ("GOVT_S", "MUNI", "GOVT_L", "CORP_IG"):
        ref.set_restricted(t, True)
    assert solve_feasible(build_constraints(m, ref, 0.0, 0.0), ref.ratings) is None


def test_buffer_keeps_targets_inside_limits(ref):
    m = mandate_for_profile("P", 3)
    cons = build_constraints(m, ref, 0.02, 0.005)
    x = solve_feasible(cons, ref.ratings)
    assert x[:-1].max() <= m.max_single_weight - 0.02 + 1e-9
