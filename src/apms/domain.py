"""Core domain types: instruments, client mandates (IPS), orders, violations.

Everything here is plain data. Behaviour lives in the agents; the single
state-transition function lives in ``transition.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


class AssetClass(str, Enum):
    CASH = "cash"
    FIXED_INCOME = "fixed_income"
    EQUITY = "equity"
    ALTERNATIVE = "alternative"


INVESTABLE_CLASSES = (AssetClass.FIXED_INCOME, AssetClass.EQUITY, AssetClass.ALTERNATIVE)
ALL_CLASSES = (AssetClass.CASH,) + INVESTABLE_CLASSES

# Risk rating used for cash in the portfolio risk score (1 = lowest risk).
CASH_RISK_RATING = 1.0


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class Instrument:
    ticker: str
    name: str
    asset_class: AssetClass
    sector: str
    risk_rating: int  # 1 (lowest) .. 5 (highest); can be changed by events
    factor_betas: tuple[float, ...]  # exposure to market factors (simulator only)
    idio_vol: float  # annual idiosyncratic vol (simulator only)
    alpha: float = 0.0  # annual drift on top of factor premia (simulator only)
    cost_bps: float = 5.0  # one-way transaction cost (spread + commission)
    adv_usd: float = 5e8  # average daily traded value, USD (liquidity: impact and participation)
    settle_days: int = 1  # trade settles T + settle_days (US funds and ETFs: T+1 since May 2024)


class MandateError(ValueError):
    """Raised when a mandate is internally inconsistent (cannot ever be satisfied)."""


@dataclass(frozen=True)
class Mandate:
    """A client's Investment Policy Statement, as machine-checkable limits."""

    client_id: str
    risk_profile: int  # 1 conservative .. 5 aggressive
    max_instrument_risk: int  # suitability: no instrument rated above this
    max_single_weight: float  # concentration per instrument
    class_bands: Mapping[AssetClass, tuple[float, float]]  # incl. CASH
    min_cash: float  # liquidity reserve (fraction of NAV)
    max_risk_score: float  # NAV-weighted average risk rating ceiling
    target_vol: float  # annualised ex-ante vol target (soft, RiskAgent)
    max_drawdown_tolerance: float  # triggers de-risking (soft, RiskAgent)
    risk_aversion: float  # mean-variance gamma
    excluded_sectors: frozenset[str] = field(default_factory=frozenset)

    def validate(self) -> Mandate:
        if not 1 <= self.risk_profile <= 5:
            raise MandateError(f"{self.client_id}: risk_profile must be 1..5")
        if not 1 <= self.max_instrument_risk <= 5:
            raise MandateError(f"{self.client_id}: max_instrument_risk must be 1..5")
        if not 0 < self.max_single_weight <= 1:
            raise MandateError(f"{self.client_id}: max_single_weight must be in (0, 1]")
        for cls in ALL_CLASSES:
            if cls not in self.class_bands:
                raise MandateError(f"{self.client_id}: missing band for {cls.value}")
            lo, hi = self.class_bands[cls]
            if not 0 <= lo <= hi <= 1:
                raise MandateError(f"{self.client_id}: bad band {cls.value}=({lo},{hi})")
        lo_sum = sum(self.class_bands[c][0] for c in ALL_CLASSES)
        hi_sum = sum(self.class_bands[c][1] for c in ALL_CLASSES)
        if lo_sum > 1 + 1e-12 or hi_sum < 1 - 1e-12:
            raise MandateError(f"{self.client_id}: class bands cannot sum to 100%")
        if not 0 <= self.min_cash <= self.class_bands[AssetClass.CASH][1]:
            raise MandateError(f"{self.client_id}: min_cash outside cash band")
        if self.max_risk_score < CASH_RISK_RATING:
            raise MandateError(f"{self.client_id}: max_risk_score below cash rating")
        if self.target_vol <= 0 or self.risk_aversion <= 0:
            raise MandateError(f"{self.client_id}: target_vol and risk_aversion must be > 0")
        return self


@dataclass(frozen=True)
class Order:
    instrument: int  # index into the universe
    side: Side
    units: float

    def canonical(self) -> str:
        return f"{self.instrument}:{self.side.value}:{float(self.units).hex()}"


@dataclass(frozen=True)
class Violation:
    rule: str
    detail: str

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.rule}: {self.detail}"
