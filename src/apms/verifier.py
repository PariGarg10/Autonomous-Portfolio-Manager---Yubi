"""Independent verifier: a second, separately written check of every batch before it is booked.

Compliance and Execution both rely on ``transition.apply_batch`` and ``check_state``.
A bug there would be a *common-mode* failure: both would agree on a wrong answer.
This module re-derives everything from the raw instrument master, on purpose without
importing ``transition`` or ``agents.compliance`` and in a different style (scalar
loops, cash movements as an explicit list), so the two implementations can only
agree if both are right.

For a batch it recomputes, from the pre-trade state:

* the post-trade units, cash, costs (fee + square-root impact) and settlement schedule;
* value conservation: NAV after = NAV before + cash flow - costs (at the same prices).

It then classifies findings:

* **HARD** (trade validity; Execution refuses to book): malformed order, a BUY of an
  instrument the client may not hold (rating above the ceiling, sanctioned, excluded
  sector), selling more than is held, negative trade-date cash, settled cash that
  would go negative on a future settlement date, an order above today's
  participation allowance, a conservation failure, and any disagreement with the
  state Compliance approved (``claimed``).
* **SOFT** (mandate limits on the post-trade state; reported only): concentration,
  class bands, liquidity reserve, risk-score ceiling, still holding something
  unsuitable. These can legitimately be present after a remediation batch that
  Compliance approved because it strictly reduces a breach no trade can fully cure.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .domain import CASH_RISK_RATING, AssetClass, Mandate, Order, Side
from .universe import ReferenceData

HARD = "HARD"
SOFT = "SOFT"
WITHDRAWAL_LAG_DAYS = 1  # the client is paid on the next business day
REL_TOL = 1e-9
WEIGHT_TOL = 1e-9


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # HARD (blocks booking) or SOFT (reported only)
    detail: str

    def __str__(self) -> str:
        return f"{self.severity} {self.rule} {self.detail}"


@dataclass(frozen=True)
class VerifierResult:
    findings: tuple[Finding, ...]
    post_units: np.ndarray
    post_cash: float
    post_pending: dict[int, float]
    costs: float
    disagreement: bool = False  # the claimed (approved) state differs from the re-derived one

    @property
    def ok(self) -> bool:
        return not any(f.severity == HARD for f in self.findings)

    @property
    def hard(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == HARD]

    @property
    def violations(self) -> list[str]:
        return [str(f) for f in self.findings]


@dataclass(frozen=True)
class Claimed:
    """The post-trade state another component computed, to be cross-checked."""

    units: np.ndarray
    cash: float
    costs: float
    pending: Mapping[int, float] = field(default_factory=dict)


def _close(a: float, b: float, scale: float) -> bool:
    return abs(a - b) <= REL_TOL * max(1.0, abs(scale))


class IndependentVerifier:
    def __init__(self, ref: ReferenceData):
        # Static instrument data read straight from the master, not from derived arrays.
        self._ref = ref  # live ratings and sanctions list (event-driven reference data)
        self._tickers = [i.ticker for i in ref.instruments]
        self._fee = [i.cost_bps / 10_000.0 for i in ref.instruments]
        self._klass = [i.asset_class for i in ref.instruments]
        self._sector = [i.sector for i in ref.instruments]
        self._lag = [i.settle_days for i in ref.instruments]

    # ------------------------------------------------------------ helpers
    def _may_hold(self, i: int, mandate: Mandate) -> str | None:
        """Why client may not hold instrument i (None if it may)."""
        if self._ref.ratings[i] > mandate.max_instrument_risk:
            return f"rating {int(self._ref.ratings[i])} > ceiling {mandate.max_instrument_risk}"
        if self._ref.restricted[i]:
            return "sanctioned"
        if self._sector[i] in mandate.excluded_sectors:
            return f"excluded sector {self._sector[i]}"
        return None

    def verify(
        self,
        pre_units: np.ndarray,
        pre_cash: float,
        orders: Sequence[Order],
        cash_flow: float,
        prices: np.ndarray,
        mandate: Mandate | None,
        *,
        impact: np.ndarray | None = None,
        capacity: np.ndarray | None = None,
        pending: Mapping[int, float] | None = None,
        day: int = 0,
        claimed: Claimed | None = None,
    ) -> VerifierResult:
        found: list[Finding] = []
        n = len(self._tickers)
        units = [float(x) for x in pre_units]
        settle = pending is not None
        schedule: dict[int, float] = dict(pending) if settle else {}
        moves: list[float] = []  # every cash movement of the batch, in booking order
        costs = 0.0

        def leg(i: int, gross: float) -> float:
            fee = gross * self._fee[i]
            k = 0.0 if impact is None else float(impact[i])
            return fee + (k * gross ** 1.5 if k > 0 and gross > 0 else 0.0)

        def due(lag: int, amount: float) -> None:
            if settle and lag > 0 and amount != 0.0:
                schedule[day + lag] = schedule.get(day + lag, 0.0) + amount

        seen: set[tuple[int, Side]] = set()
        valid: list[Order] = []
        for o in orders:
            i = o.instrument
            if not (isinstance(i, (int, np.integer)) and 0 <= i < n):
                found.append(Finding("MALFORMED_ORDER", HARD, f"unknown instrument {i}"))
                continue
            if not (math.isfinite(o.units) and o.units > 0):
                found.append(Finding("MALFORMED_ORDER", HARD, f"{self._tickers[i]} units={o.units}"))
                continue
            if (i, o.side) in seen:
                found.append(Finding("MALFORMED_ORDER", HARD, f"two {o.side.value} orders for {self._tickers[i]}"))
            seen.add((i, o.side))
            valid.append(o)
            if capacity is not None:
                notional = o.units * float(prices[i])
                if notional > float(capacity[i]) * (1 + 1e-9) + 1e-6:
                    found.append(Finding("PARTICIPATION_LIMIT", HARD,
                                         f"{self._tickers[i]} {notional:,.0f} > allowance {float(capacity[i]):,.0f}"))

        # Sells first, then the client's cash flow, then buys (the documented booking order).
        for o in valid:
            if o.side is not Side.SELL:
                continue
            i = o.instrument
            if o.units > units[i]:
                found.append(Finding("OVERSELL", HARD, f"{self._tickers[i]} sell {o.units} > held {units[i]}"))
            units[i] = 0.0 if o.units == float(pre_units[i]) else units[i] - o.units
            gross = o.units * float(prices[i])
            c = leg(i, gross)
            costs += c
            moves.append(gross - c)
            due(self._lag[i], gross - c)
        moves.append(float(cash_flow))
        if cash_flow < 0:
            due(WITHDRAWAL_LAG_DAYS, float(cash_flow))
        for o in valid:
            if o.side is not Side.BUY:
                continue
            i = o.instrument
            if mandate is not None:
                why = self._may_hold(i, mandate)
                if why:
                    found.append(Finding("INELIGIBLE_BUY", HARD, f"{self._tickers[i]}: {why}"))
            units[i] += o.units
            gross = o.units * float(prices[i])
            c = leg(i, gross)
            costs += c
            moves.append(-(gross + c))
            due(self._lag[i], -(gross + c))

        cash = float(pre_cash)
        for m in moves:
            cash += m
        post = np.array(units)
        if np.any(post < 0):
            found.append(Finding("NEGATIVE_POSITION", HARD,
                                 ",".join(self._tickers[i] for i in np.flatnonzero(post < 0))))
        if cash < 0:
            found.append(Finding("NEGATIVE_CASH", HARD, f"cash {cash:,.2f}"))
        if settle:
            settled = cash - sum(schedule.values())
            low = settled
            for d in sorted(schedule):
                settled += schedule[d]
                low = min(low, settled)
            if low < -1e-6:
                found.append(Finding("SETTLEMENT_OVERDRAFT", HARD, f"settled cash falls to {low:,.2f}"))

        # Conservation: value only leaves through the client's cash flow and trading costs.
        nav_pre = float(pre_cash) + sum(float(pre_units[i]) * float(prices[i]) for i in range(n))
        nav_post = cash + sum(units[i] * float(prices[i]) for i in range(n))
        if not _close(nav_post, nav_pre + float(cash_flow) - costs, nav_pre):
            found.append(Finding("CONSERVATION", HARD,
                                 f"NAV {nav_pre:,.2f} -> {nav_post:,.2f}, expected change {cash_flow - costs:,.2f}"))

        disagreement = False
        if claimed is not None:
            diffs = []
            scale = max(abs(nav_pre), 1.0)
            if len(claimed.units) != n or any(
                    not _close(float(claimed.units[i]), units[i], max(units[i], 1.0)) for i in range(n)):
                diffs.append("units")
            if not _close(claimed.cash, cash, scale):
                diffs.append(f"cash {claimed.cash:,.6f} vs {cash:,.6f}")
            if not _close(claimed.costs, costs, scale):
                diffs.append(f"costs {claimed.costs:,.6f} vs {costs:,.6f}")
            got = {d: a for d, a in schedule.items()}
            if settle and (set(claimed.pending) != set(got)
                           or any(not _close(claimed.pending[d], got[d], scale) for d in got)):
                diffs.append("settlement schedule")
            if diffs:
                disagreement = True
                found.append(Finding("DISAGREEMENT", HARD, "approved state differs: " + "; ".join(diffs)))

        if mandate is not None:
            found.extend(self._mandate_limits(units, cash, prices, mandate))
        return VerifierResult(tuple(found), post, cash, schedule, costs, disagreement)

    def _mandate_limits(self, units: list[float], cash: float, prices: np.ndarray,
                        mandate: Mandate) -> list[Finding]:
        """SOFT: mandate limits on the post-trade holdings (reported, never blocking)."""
        values = [units[i] * float(prices[i]) for i in range(len(units))]
        nav = cash + sum(values)
        if nav <= 0:
            return []
        out: list[Finding] = []
        by_class = {k: 0.0 for k in AssetClass}
        score = cash / nav * CASH_RISK_RATING
        for i, v in enumerate(values):
            w = v / nav
            by_class[self._klass[i]] += w
            score += w * float(self._ref.ratings[i])
            if w > mandate.max_single_weight + WEIGHT_TOL:
                out.append(Finding("CONCENTRATION", SOFT,
                                   f"{self._tickers[i]} {w:.3f} > cap {mandate.max_single_weight:.3f}"))
            if units[i] > 0:
                why = self._may_hold(i, mandate)
                if why:
                    out.append(Finding("UNSUITABLE_HOLDING", SOFT, f"{self._tickers[i]}: {why}"))
        by_class[AssetClass.CASH] = cash / nav
        for k, (lo, hi) in mandate.class_bands.items():
            if by_class[k] < lo - WEIGHT_TOL or by_class[k] > hi + WEIGHT_TOL:
                out.append(Finding("CLASS_BAND", SOFT, f"{k.value} {by_class[k]:.3f} outside [{lo:.3f}, {hi:.3f}]"))
        if cash / nav < mandate.min_cash - WEIGHT_TOL:
            out.append(Finding("LIQUIDITY_RESERVE", SOFT, f"cash {cash / nav:.3f} < {mandate.min_cash:.3f}"))
        if score > mandate.max_risk_score + WEIGHT_TOL:
            out.append(Finding("RISK_SCORE", SOFT, f"{score:.3f} > ceiling {mandate.max_risk_score:.3f}"))
        return out
