"""Client book: mandate templates per risk profile, generation, JSON (de)serialisation."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .domain import AssetClass, Mandate

C, FI, EQ, ALT = AssetClass.CASH, AssetClass.FIXED_INCOME, AssetClass.EQUITY, AssetClass.ALTERNATIVE

PROFILE_NAMES = {1: "conservative", 2: "moderately_conservative", 3: "balanced", 4: "growth", 5: "aggressive"}

# Template IPS per risk profile.
_TEMPLATES = {
    1: dict(bands={C: (0.05, 0.30), FI: (0.50, 0.85), EQ: (0.00, 0.25), ALT: (0.00, 0.10)},
            max_risk=2, single=0.25, score=1.9, vol=0.05, dd=0.06, gamma=12.0),
    2: dict(bands={C: (0.03, 0.25), FI: (0.35, 0.70), EQ: (0.15, 0.45), ALT: (0.00, 0.15)},
            max_risk=3, single=0.25, score=2.5, vol=0.08, dd=0.10, gamma=8.0),
    3: dict(bands={C: (0.02, 0.20), FI: (0.20, 0.55), EQ: (0.30, 0.65), ALT: (0.00, 0.20)},
            max_risk=4, single=0.20, score=3.0, vol=0.11, dd=0.15, gamma=5.0),
    4: dict(bands={C: (0.01, 0.15), FI: (0.05, 0.35), EQ: (0.50, 0.85), ALT: (0.00, 0.25)},
            max_risk=4, single=0.20, score=3.4, vol=0.15, dd=0.22, gamma=3.0),
    5: dict(bands={C: (0.01, 0.15), FI: (0.00, 0.25), EQ: (0.55, 0.95), ALT: (0.00, 0.30)},
            max_risk=5, single=0.15, score=3.8, vol=0.20, dd=0.30, gamma=2.0),
}

ESG_SECTORS = ("tobacco", "defense", "fossil_fuels", "digital_assets")


def mandate_for_profile(
    client_id: str,
    profile: int,
    excluded_sectors: frozenset[str] = frozenset(),
    single_override: float | None = None,
    min_cash: float | None = None,
) -> Mandate:
    t = _TEMPLATES[profile]
    cash_lo = t["bands"][C][0]
    return Mandate(
        client_id=client_id,
        risk_profile=profile,
        max_instrument_risk=t["max_risk"],
        max_single_weight=single_override or t["single"],
        class_bands=dict(t["bands"]),
        min_cash=max(cash_lo, min_cash or 0.0),
        max_risk_score=t["score"],
        target_vol=t["vol"],
        max_drawdown_tolerance=t["dd"],
        risk_aversion=t["gamma"],
        excluded_sectors=frozenset(excluded_sectors),
    ).validate()


def rebase_mandate(m: Mandate, new_profile: int, keep_overrides: bool = True) -> Mandate:
    """Suitability review moved the client to a new profile.

    Sector exclusions always carry over. A personal tighter single-name cap carries
    over only if ``keep_overrides`` (the orchestrator drops it, with an audit entry,
    when the combination would be infeasible).
    """
    base = mandate_for_profile(m.client_id, new_profile, m.excluded_sectors)
    single = min(base.max_single_weight, m.max_single_weight) if keep_overrides else base.max_single_weight
    return replace(base, max_single_weight=single, min_cash=max(base.min_cash, m.min_cash)).validate()


def amend_for_feasibility(m: Mandate, ref, buffer: float) -> Mandate | None:
    """Smallest relaxation (in this order) that makes the mandate feasible with a normal buffer.

    1. raise the single-name cap in 5pp steps (up to 50%);
    2. lower each investable class floor to what its eligible instruments can reach;
    3. raise the cash ceiling to absorb whatever cannot be invested.
    Suitability (ratings, restrictions, exclusions) is never relaxed.
    """
    from .optim import build_constraints, solve_feasible

    def ok(x: Mandate) -> bool:
        return solve_feasible(build_constraints(x, ref, buffer, buffer / 4), ref.ratings) is not None

    single = m.max_single_weight
    while single < 0.5 - 1e-12:
        single = min(0.5, round(single + 0.05, 10))
        cand = replace(m, max_single_weight=single)
        if ok(cand):
            return cand.validate()
    bands = dict(m.class_bands)
    eligible = ref.eligible(m)
    for cls in (FI, EQ, ALT):
        lo, hi = bands[cls]
        reach = float((ref.class_masks[cls] & eligible).sum()) * max(single - buffer, 0.0)
        if reach < lo + buffer:
            bands[cls] = (max(0.0, reach - 2 * buffer), hi)
    floors = sum(bands[c][0] for c in (FI, EQ, ALT))
    bands[C] = (bands[C][0], max(bands[C][1], min(1.0, 1.0 - floors)))
    cand = replace(m, max_single_weight=single, class_bands=bands)
    try:
        cand.validate()
    except ValueError:
        return None
    return cand if ok(cand) else None


@dataclass(frozen=True)
class ClientSpec:
    client_id: str
    name: str
    initial_capital: float
    mandate: Mandate
    monthly_withdrawal: float = 0.0  # fraction of NAV paid out every 21 trading days


def generate_clients(n: int, rng: np.random.Generator) -> list[ClientSpec]:
    """Diverse synthetic book: all five profiles, ESG exclusions, income needs, size skew."""
    out = []
    profiles = rng.permutation(np.resize(np.arange(1, 6), n))  # balanced coverage of profiles
    for k in range(n):
        cid = f"C{k + 1:03d}"
        profile = int(profiles[k])
        excluded: set[str] = set()
        if rng.random() < 0.35:
            excluded = set(rng.choice(ESG_SECTORS, size=int(rng.integers(1, 4)), replace=False))
        single = None
        if profile >= 3 and rng.random() < 0.25:
            single = float(rng.choice([0.10, 0.12, 0.15]))
        income = float(rng.choice([0.0, 0.0, 0.002, 0.004])) if profile <= 3 else 0.0
        mandate = mandate_for_profile(cid, profile, frozenset(excluded), single, min_cash=None)
        capital = float(np.round(np.exp(rng.normal(np.log(750_000), 0.9)), 2))
        out.append(ClientSpec(cid, f"Client {k + 1:03d} ({PROFILE_NAMES[profile]})",
                              max(capital, 25_000.0), mandate, income))
    return out


# --- JSON ------------------------------------------------------------------

def mandate_to_json(m: Mandate) -> dict:
    return {
        "client_id": m.client_id,
        "risk_profile": m.risk_profile,
        "max_instrument_risk": m.max_instrument_risk,
        "max_single_weight": m.max_single_weight,
        "class_bands": {c.value: list(b) for c, b in m.class_bands.items()},
        "min_cash": m.min_cash,
        "max_risk_score": m.max_risk_score,
        "target_vol": m.target_vol,
        "max_drawdown_tolerance": m.max_drawdown_tolerance,
        "risk_aversion": m.risk_aversion,
        "excluded_sectors": sorted(m.excluded_sectors),
    }


def mandate_from_json(d: dict) -> Mandate:
    if "class_bands" not in d:  # shorthand: just a profile + optional restrictions
        return mandate_for_profile(d["client_id"], int(d["risk_profile"]),
                                   frozenset(d.get("excluded_sectors", ())),
                                   d.get("max_single_weight"), d.get("min_cash"))
    return Mandate(
        client_id=d["client_id"],
        risk_profile=int(d["risk_profile"]),
        max_instrument_risk=int(d["max_instrument_risk"]),
        max_single_weight=float(d["max_single_weight"]),
        class_bands={AssetClass(k): (float(v[0]), float(v[1])) for k, v in d["class_bands"].items()},
        min_cash=float(d["min_cash"]),
        max_risk_score=float(d["max_risk_score"]),
        target_vol=float(d["target_vol"]),
        max_drawdown_tolerance=float(d["max_drawdown_tolerance"]),
        risk_aversion=float(d["risk_aversion"]),
        excluded_sectors=frozenset(d.get("excluded_sectors", ())),
    ).validate()


def clients_to_json(clients: list[ClientSpec]) -> list[dict]:
    return [
        {
            "client_id": c.client_id,
            "name": c.name,
            "initial_capital": c.initial_capital,
            "monthly_withdrawal": c.monthly_withdrawal,
            "mandate": mandate_to_json(c.mandate),
        }
        for c in clients
    ]


def load_clients(path: str | Path) -> list[ClientSpec]:
    rows = json.loads(Path(path).read_text())
    out = []
    seen = set()
    for r in rows:
        md = dict(r["mandate"])
        md.setdefault("client_id", r["client_id"])
        if r["client_id"] in seen:
            raise ValueError(f"duplicate client_id {r['client_id']}")
        seen.add(r["client_id"])
        cap = float(r["initial_capital"])
        if not cap > 0:
            raise ValueError(f"{r['client_id']}: initial_capital must be positive")
        out.append(ClientSpec(r["client_id"], r.get("name", r["client_id"]), cap,
                              mandate_from_json(md), float(r.get("monthly_withdrawal", 0.0))))
    return out
