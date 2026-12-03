import numpy as np

from apms.clients import ClientSpec, generate_clients
from apms.config import SimConfig
from apms.market import MarketSimulator
from apms.orchestrator import Orchestrator
from apms.scenarios import Scenario
from apms.universe import DEFAULT_UNIVERSE, ReferenceData


def run_custom(scenario: Scenario, clients: list[ClientSpec] | None = None, n_days: int = 120,
               seed: int = 7, n_clients: int = 10, **cfg):
    config = SimConfig(seed=seed, n_days=n_days, n_clients=n_clients, scenario=scenario.name, **cfg)
    ref = ReferenceData(DEFAULT_UNIVERSE)
    rng = np.random.default_rng(seed)
    clients = clients if clients is not None else generate_clients(n_clients, rng)
    market = MarketSimulator(DEFAULT_UNIVERSE, forced_regimes=scenario.forced_regimes,
                             price_shocks=scenario.price_shocks).generate(n_days, 252, rng)
    return Orchestrator(config, ref, clients, market, scenario).run()


def assert_hard_invariants(res):
    from apms.ledger import verify

    s = res.stats
    assert s["silent_breach_days"] == 0, s
    assert s["unsuitable_trades"] == 0, s
    assert s["unapproved_or_negative_bookings"] == 0, s
    assert s.get("participation_breaches", 0) == 0, s
    assert verify(res.ledger.entries)
    for b in res.books:
        assert np.all(b.account.units >= 0) and b.account.cash >= 0
        assert len(b.nav_end) == res.config.n_days
    # Every breach-day is an escalated day (no silent breach), and no escalation
    # streak outlives the review-desk SLA (an amendment starts a new episode).
    esc, amended, traded, breach_ok = {}, {}, set(), set()
    for e in res.ledger.entries:
        if e["kind"] == "EXECUTED":  # no account is ever booked twice in a day
            assert (e["client"], e["day"]) not in traded, e
            traded.add((e["client"], e["day"]))
        if e["kind"] == "ESCALATION":
            breach_ok.add((e["client"], e["day"]))
            if e["data"].get("cause", "mandate") == "mandate":  # liquidity cures have no amendment SLA
                esc.setdefault(e["client"], []).append(e["day"])
        if e["kind"] == "MANDATE_AMENDED":
            amended.setdefault(e["client"], set()).add(e["day"])
        if e["kind"] == "EOD_BREACH":
            assert (e["client"], e["day"]) in breach_ok, e
    for client, days in esc.items():
        streak = 1
        for a, b in zip(days[:-1], days[1:], strict=True):
            streak = streak + 1 if b == a + 1 and a not in amended.get(client, ()) else 1
            assert streak <= res.config.escalation_sla_days, (client, days)


def build_custom(scenario: Scenario, clients: list[ClientSpec] | None = None, n_days: int = 60,
                 seed: int = 7, n_clients: int = 5, market_edit=None, **cfg) -> Orchestrator:
    """Like run_custom, but returns the orchestrator unrun (so a test can break one of its parts).
    Single desk thread, so an injected failure hits a deterministic point."""
    cfg.setdefault("desk_threads", 1)
    config = SimConfig(seed=seed, n_days=n_days, n_clients=n_clients, scenario=scenario.name, **cfg)
    ref = ReferenceData(DEFAULT_UNIVERSE)
    rng = np.random.default_rng(seed)
    clients = clients if clients is not None else generate_clients(n_clients, rng)
    market = MarketSimulator(DEFAULT_UNIVERSE, forced_regimes=scenario.forced_regimes,
                             price_shocks=scenario.price_shocks).generate(n_days, 252, rng)
    if market_edit is not None:
        market_edit(market)
    return Orchestrator(config, ref, clients, market, scenario)
