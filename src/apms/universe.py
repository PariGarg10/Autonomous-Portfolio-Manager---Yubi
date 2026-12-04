"""Default investable universe and the mutable reference data compliance reads.

Market factors (order of ``factor_betas``): EQUITY, RATES (bond-price), CREDIT, COMMODITY.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .domain import AssetClass, Instrument, Mandate

FACTORS = ("equity", "rates", "credit", "commodity")

_FI, _EQ, _ALT = AssetClass.FIXED_INCOME, AssetClass.EQUITY, AssetClass.ALTERNATIVE

_BASE_UNIVERSE: tuple[Instrument, ...] = (
    Instrument("GOVT_S", "Short Govt Bond Fund", _FI, "government", 1, (0.0, 0.3, 0.0, 0.0), 0.005, 0.0, 2),
    Instrument("MUNI", "Municipal Bond Fund", _FI, "government", 1, (0.0, 0.5, 0.1, 0.0), 0.010, 0.0, 3),
    Instrument("GOVT_L", "Long Govt Bond Fund", _FI, "government", 2, (0.0, 1.3, 0.0, 0.0), 0.010, 0.0, 3),
    Instrument("CORP_IG", "Investment Grade Credit", _FI, "corporate_credit", 2, (0.05, 0.7, 0.6, 0.0), 0.010, 0.0, 4),
    Instrument("CORP_HY", "High Yield Credit", _FI, "corporate_credit", 4, (0.3, 0.3, 1.5, 0.0), 0.030, 0.0, 15),
    Instrument("EM_DEBT", "EM Sovereign Debt", _FI, "emerging_markets", 4, (0.3, 0.5, 1.4, 0.2), 0.050, 0.0, 15),
    Instrument("EQ_US", "US Large Cap Equity", _EQ, "broad_equity", 3, (1.0, 0.0, 0.0, 0.0), 0.030, 0.0, 3),
    Instrument("EQ_DIV", "Dividend Equity", _EQ, "broad_equity", 2, (0.75, 0.2, 0.0, 0.0), 0.040, 0.0, 4),
    Instrument("EQ_TECH", "Technology Equity", _EQ, "technology", 4, (1.3, 0.0, 0.0, 0.0), 0.120, 0.01, 5),
    Instrument("EQ_HLTH", "Healthcare Equity", _EQ, "healthcare", 3, (0.8, 0.0, 0.0, 0.0), 0.100, 0.0, 5),
    Instrument("EQ_FIN", "Financials Equity", _EQ, "financials", 3, (1.1, 0.0, 0.3, 0.0), 0.100, 0.0, 5),
    Instrument("EQ_ENGY", "Energy Equity", _EQ, "fossil_fuels", 4, (0.9, 0.0, 0.0, 0.8), 0.150, 0.0, 6),
    Instrument("EQ_TOBC", "Tobacco Equity", _EQ, "tobacco", 3, (0.6, 0.1, 0.0, 0.0), 0.100, 0.0, 6),
    Instrument("EQ_DEFN", "Defense Equity", _EQ, "defense", 3, (0.8, 0.0, 0.0, 0.0), 0.120, 0.0, 6),
    Instrument("EQ_SMALL", "Small Cap Equity", _EQ, "broad_equity", 4, (1.2, 0.0, 0.2, 0.0), 0.100, 0.0, 8),
    Instrument("EQ_EM", "Emerging Markets Equity", _EQ, "emerging_markets", 4, (1.1, 0.0, 0.2, 0.3), 0.140, 0.0, 12),
    Instrument("GOLD", "Gold", _ALT, "commodities", 3, (0.0, 0.2, 0.0, 0.6), 0.120, 0.0, 8),
    Instrument("REIT", "Real Estate (REIT)", _ALT, "real_estate", 3, (0.8, 0.4, 0.2, 0.0), 0.100, 0.0, 8),
    Instrument("INFRA", "Listed Infrastructure", _ALT, "infrastructure", 3, (0.6, 0.3, 0.0, 0.1), 0.080, 0.0, 8),
    Instrument("CRYPTO", "Digital Assets", _ALT, "digital_assets", 5, (1.5, 0.0, 0.0, 0.0), 0.550, 0.05, 50),
)

# Average daily traded value (USD), of the order of the proxy fund each instrument maps to
# (data/real/SOURCE.json), e.g. SPY ~ $30bn, HYG ~ $1.5bn, ITA ~ $60m, IGF ~ $20m.
# It drives market impact and the participation limit; see transition.py.
_ADV_USD = {
    "GOVT_S": 3e8, "MUNI": 3e8, "GOVT_L": 2e9, "CORP_IG": 2e9, "CORP_HY": 1.5e9, "EM_DEBT": 4e8,
    "EQ_US": 3e10, "EQ_DIV": 2e8, "EQ_TECH": 1.5e9, "EQ_HLTH": 1e9, "EQ_FIN": 2e9, "EQ_ENGY": 2e9,
    "EQ_TOBC": 5e8, "EQ_DEFN": 6e7, "EQ_SMALL": 5e9, "EQ_EM": 2e9, "GOLD": 1.5e9, "REIT": 5e8,
    "INFRA": 2e7, "CRYPTO": 2e10,
}
DEFAULT_UNIVERSE: tuple[Instrument, ...] = tuple(replace(i, adv_usd=_ADV_USD[i.ticker]) for i in _BASE_UNIVERSE)


@dataclass
class ReferenceData:
    """Instrument master + mutable compliance reference data (ratings, restricted list).

    Ratings and the restricted list change through events during the simulation;
    every agent reads the *same* object so there is a single source of truth.
    """

    instruments: tuple[Instrument, ...]
    ratings: np.ndarray = field(init=False)
    restricted: np.ndarray = field(init=False)  # bool mask (firm-wide sanctions list)

    def __post_init__(self) -> None:
        tickers = [i.ticker for i in self.instruments]
        if len(set(tickers)) != len(tickers):
            raise ValueError("duplicate tickers in universe")
        self.tickers = tuple(tickers)
        self.index = {t: k for k, t in enumerate(tickers)}
        self.n = len(self.instruments)
        self.ratings = np.array([i.risk_rating for i in self.instruments], dtype=float)
        self.restricted = np.zeros(self.n, dtype=bool)
        self.cost = np.array([i.cost_bps for i in self.instruments], dtype=float) / 1e4
        self.adv = np.array([i.adv_usd for i in self.instruments], dtype=float)
        self.settle_days = np.array([i.settle_days for i in self.instruments], dtype=int)
        if np.any(self.adv <= 0) or np.any(self.settle_days < 0):
            raise ValueError("adv_usd must be > 0 and settle_days >= 0")
        self.sectors = tuple(i.sector for i in self.instruments)
        classes = [i.asset_class for i in self.instruments]
        if AssetClass.CASH in classes:
            raise ValueError("cash is held as a balance, not as an instrument")
        self.class_masks = {c: np.array([k == c for k in classes]) for c in AssetClass}

    # --- events -----------------------------------------------------------
    def set_rating(self, ticker: str, rating: int) -> None:
        if not 1 <= rating <= 5:
            raise ValueError(f"rating must be 1..5, got {rating}")
        self.ratings[self.index[ticker]] = rating

    def set_restricted(self, ticker: str, restricted: bool) -> None:
        self.restricted[self.index[ticker]] = restricted

    # --- queries ----------------------------------------------------------
    def sector_mask(self, sectors: frozenset[str]) -> np.ndarray:
        return np.array([s in sectors for s in self.sectors], dtype=bool)

    def eligible(self, mandate: Mandate) -> np.ndarray:
        """Instruments this client may buy *and* hold today."""
        return (
            (self.ratings <= mandate.max_instrument_risk)
            & ~self.restricted
            & ~self.sector_mask(mandate.excluded_sectors)
        )

    def snapshot(self) -> dict:
        return {
            "ratings": {t: int(r) for t, r in zip(self.tickers, self.ratings, strict=True)},
            "restricted": [t for t, r in zip(self.tickers, self.restricted, strict=True) if r],
        }


def universe_to_json(instruments: tuple[Instrument, ...]) -> list[dict]:
    return [
        {
            "ticker": i.ticker,
            "name": i.name,
            "asset_class": i.asset_class.value,
            "sector": i.sector,
            "risk_rating": i.risk_rating,
            "factor_betas": list(i.factor_betas),
            "idio_vol": i.idio_vol,
            "alpha": i.alpha,
            "cost_bps": i.cost_bps,
            "adv_usd": i.adv_usd,
            "settle_days": i.settle_days,
        }
        for i in instruments
    ]


def load_universe(path: str | Path) -> tuple[Instrument, ...]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for r in rows:
        betas = tuple(float(b) for b in r.get("factor_betas", (0.0,) * len(FACTORS)))
        if len(betas) != len(FACTORS):
            raise ValueError(f"{r['ticker']}: need {len(FACTORS)} factor betas")
        out.append(
            Instrument(
                ticker=r["ticker"],
                name=r.get("name", r["ticker"]),
                asset_class=AssetClass(r["asset_class"]),
                sector=r.get("sector", "other"),
                risk_rating=int(r["risk_rating"]),
                factor_betas=betas,
                idio_vol=float(r.get("idio_vol", 0.1)),
                alpha=float(r.get("alpha", 0.0)),
                cost_bps=float(r.get("cost_bps", 5.0)),
                adv_usd=float(r.get("adv_usd", 5e8)),
                settle_days=int(r.get("settle_days", 1)),
            )
        )
    return tuple(out)
