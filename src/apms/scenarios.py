"""Scenario = market overrides + a schedule of exogenous events.

Event days are expressed as fractions of the horizon so that shorter runs
(used in tests) still contain every event.

* ``baseline``    - stochastic market + routine client cash flows.
* ``crash``       - baseline + a forced 3-month stress regime and a second shock.
* ``adversarial`` - crash + fallen-angel downgrades, sanctions, forced profile
                    downgrades, a liquidity run, a deposit flood and single-name jumps.
* ``random``      - every event type drawn at random from the seed (out-of-sample).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .clients import ClientSpec
from .domain import AssetClass
from .market import STRESS
from .universe import ReferenceData

SCENARIOS = ("baseline", "crash", "adversarial", "random")


@dataclass(frozen=True)
class RatingChange:
    ticker: str
    rating: int


@dataclass(frozen=True)
class Restriction:
    ticker: str
    restricted: bool


@dataclass(frozen=True)
class ProfileChange:
    client_id: str
    profile: int


@dataclass(frozen=True)
class CashFlow:
    client_id: str
    fraction: float  # of NAV; >0 deposit, <0 withdrawal


@dataclass
class Scenario:
    name: str
    events: dict[int, list] = field(default_factory=dict)
    forced_regimes: dict[int, int] = field(default_factory=dict)
    price_shocks: dict[int, dict[int, float]] = field(default_factory=dict)

    def add(self, day: int, event) -> None:
        self.events.setdefault(day, []).append(event)

    def describe(self) -> dict:
        counts: dict[str, int] = {}
        for evs in self.events.values():
            for e in evs:
                counts[type(e).__name__] = counts.get(type(e).__name__, 0) + 1
        counts["stress_days_forced"] = len(self.forced_regimes)
        counts["price_shocks"] = sum(len(v) for v in self.price_shocks.values())
        return counts


def build_scenario(name: str, clients: list[ClientSpec], ref: ReferenceData, n_days: int,
                   rng: np.random.Generator) -> Scenario:
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {SCENARIOS}")
    sc = Scenario(name)
    day = lambda frac: min(n_days - 1, max(1, int(frac * n_days)))  # noqa: E731
    ids = [c.client_id for c in clients]

    # Routine flows for everyone: occasional deposits and withdrawals.
    for cid in ids:
        for d in range(1, n_days):
            u = rng.random()
            if u < 0.004:
                sc.add(d, CashFlow(cid, float(rng.uniform(0.05, 0.5))))
            elif u < 0.007:
                sc.add(d, CashFlow(cid, -float(rng.uniform(0.05, 0.3))))

    if name in ("crash", "adversarial"):
        for d in range(day(0.24), day(0.36)):
            sc.forced_regimes[d] = STRESS
        for d in range(day(0.80), day(0.84)):
            sc.forced_regimes[d] = STRESS

    if name == "adversarial":
        _adversarial_events(sc, clients, ids, ref, day, rng)

    if name == "random":
        tickers = list(ref.tickers)
        for _ in range(int(rng.integers(3, 8))):
            t = str(rng.choice(tickers))
            new = int(np.clip(ref.ratings[ref.index[t]] + rng.choice([-1, 1, 2]), 1, 5))
            sc.add(int(rng.integers(1, n_days)), RatingChange(t, new))
        for _ in range(int(rng.integers(1, 4))):
            t = str(rng.choice(tickers))
            start = int(rng.integers(1, n_days))
            sc.add(start, Restriction(t, True))
            end = start + int(rng.integers(20, 200))
            if end < n_days:
                sc.add(end, Restriction(t, False))
        for _ in range(int(rng.integers(5, 20))):
            sc.add(int(rng.integers(1, n_days)), ProfileChange(str(rng.choice(ids)), int(rng.integers(1, 6))))
        for _ in range(int(rng.integers(20, 60))):
            frac = float(rng.choice([rng.uniform(-0.9, -0.1), rng.uniform(0.1, 3.0)]))
            sc.add(int(rng.integers(1, n_days)), CashFlow(str(rng.choice(ids)), frac))
        for _ in range(int(rng.integers(3, 10))):
            d = int(rng.integers(1, n_days))
            sc.price_shocks.setdefault(d, {})[int(rng.integers(0, ref.n))] = float(rng.uniform(-0.5, 0.6))
        s = int(rng.integers(1, max(2, n_days - 60)))
        for d in range(s, min(n_days, s + int(rng.integers(10, 60)))):
            sc.forced_regimes[d] = STRESS
    return sc


# ------------------------------------------------------------------ adversarial
# Each stress event targets an instrument *role*. The default universe's instrument for
# that role is used when present; with a user-supplied universe the role is filled from
# the instruments' attributes, and an event whose role nobody can play is skipped.
def _role(ref: ReferenceData, preferred: str, candidates, key, exclude=()) -> str | None:
    if preferred in ref.index and preferred not in exclude:
        return preferred
    pool = [i for i in ref.instruments if candidates(i) and i.ticker not in exclude]
    return max(pool, key=key).ticker if pool else None


def _adversarial_events(sc: Scenario, clients: list[ClientSpec], ids: list[str], ref: ReferenceData,
                        day, rng: np.random.Generator) -> None:
    fi = lambda i: i.asset_class is AssetClass.FIXED_INCOME  # noqa: E731
    eq = lambda i: i.asset_class is AssetClass.EQUITY  # noqa: E731
    rating = lambda i: (i.risk_rating, i.ticker)  # noqa: E731
    commodity = lambda i: (i.factor_betas[3] if len(i.factor_betas) > 3 else 0.0, i.ticker)  # noqa: E731
    # Fallen angel: the riskiest bond conservative books may still hold (rating <= 2) drops a notch.
    angel = _role(ref, "CORP_IG", lambda i: fi(i) and i.risk_rating <= 2, rating)
    junk = _role(ref, "CORP_HY", lambda i: fi(i) and i.risk_rating < 5, rating, exclude={angel})
    em_debt = _role(ref, "EM_DEBT", lambda i: fi(i) and i.sector == "emerging_markets", rating)
    em_eq = _role(ref, "EQ_EM", lambda i: eq(i) and i.sector == "emerging_markets", rating)
    if angel:
        r0 = int(ref.ratings[ref.index[angel]])
        sc.add(day(0.30), RatingChange(angel, min(5, r0 + 1)))
        sc.add(day(0.92), RatingChange(angel, r0))
    if junk:
        sc.add(day(0.30), RatingChange(junk, 5))
    for t in (em_debt, em_eq):  # sanctions
        if t:
            sc.add(day(0.40), Restriction(t, True))
    for cid in rng.choice(ids, size=min(10, len(ids)), replace=False):
        spec = next(c for c in clients if c.client_id == cid)
        sc.add(day(0.52), ProfileChange(str(cid), max(1, spec.mandate.risk_profile - 2)))
    for cid in rng.choice(ids, size=min(15, len(ids)), replace=False):
        sc.add(day(0.60), CashFlow(str(cid), -0.40))  # liquidity run
    for cid in rng.choice(ids, size=min(10, len(ids)), replace=False):
        sc.add(day(0.62), CashFlow(str(cid), 1.50))  # deposit flood (cash band breach)
    crash = _role(ref, "EQ_TECH", eq, rating)
    spike = _role(ref, "EQ_ENGY", eq, commodity, exclude={crash})
    metal = _role(ref, "GOLD", lambda i: i.asset_class is AssetClass.ALTERNATIVE, commodity)
    for d, t, move in ((day(0.70), crash, -0.35), (day(0.70), spike, 0.45), (day(0.71), metal, 0.30)):
        if t:
            sc.price_shocks.setdefault(d, {})[ref.index[t]] = move
    if em_debt:
        sc.add(day(0.90), Restriction(em_debt, False))
