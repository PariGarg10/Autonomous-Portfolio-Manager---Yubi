"""ComplianceAgent: the only component that can authorise a trade.

* ``check_state``  - mandate rules on a holdings snapshot (used pre-trade on the
  simulated post-trade state, and end-of-day as an independent audit).
* ``check_orders`` - trade-level rules (suitability of buys, oversell, wash trades).
* ``review``       - both of the above on a proposed batch; on success returns an
  ``ApprovedBatch`` carrying an HMAC that ExecutionAgent verifies. Execution has
  no code path that books an unsigned or altered batch.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..domain import CASH_RISK_RATING, INVESTABLE_CLASSES, AssetClass, Mandate, Order, Side, Violation
from ..transition import TransitionResult, apply_batch, batch_digest, settlement_low_point, state_hash
from ..universe import ReferenceData

WEIGHT_EPS = 1e-9


@dataclass(frozen=True)
class ApprovedBatch:
    client_id: str
    day: int
    orders: tuple[Order, ...]
    cash_flow: float
    prices: np.ndarray
    digest: str
    signature: str
    expected: TransitionResult
    base_state: str = ""  # state_hash of the account compliance checked the batch against
    impact: np.ndarray | None = None  # market-impact coefficients the costs were computed with


@dataclass(frozen=True)
class Review:
    approved: ApprovedBatch | None
    violations: tuple[Violation, ...]


def portfolio_weights(units: np.ndarray, cash: float, prices: np.ndarray) -> tuple[np.ndarray, float, float]:
    value = units * prices
    nav = float(cash + value.sum())
    if nav <= 0:
        return np.zeros_like(value), 0.0, nav
    return value / nav, cash / nav, nav


def check_state(
    units: np.ndarray, cash: float, prices: np.ndarray, mandate: Mandate, ref: ReferenceData,
    pending: Mapping[int, float] | None = None,
) -> list[Violation]:
    v: list[Violation] = []
    if np.any(~np.isfinite(units)) or not np.isfinite(cash):
        return [Violation("INVALID_STATE", "non-finite holdings or cash")]
    if np.any(units < 0):
        bad = [ref.tickers[i] for i in np.flatnonzero(units < 0)]
        v.append(Violation("SHORT_POSITION", f"negative units in {bad}"))
    if cash < 0:
        v.append(Violation("NEGATIVE_CASH", f"cash={cash:.2f} (no leverage permitted)"))
    if pending:
        low = settlement_low_point(cash, pending)
        if low < -1e-6:
            v.append(Violation("SETTLEMENT_OVERDRAFT", f"settled cash would fall to {low:.2f}"))
    w, c, nav = portfolio_weights(units, cash, prices)
    if nav <= 0:
        if np.any(units > 0) or cash != 0:
            v.append(Violation("INSOLVENT", f"nav={nav:.2f}"))
        return v  # closed/empty account: nothing else to check

    held = units > 0
    unsuitable = held & (ref.ratings > mandate.max_instrument_risk)
    if unsuitable.any():
        v.append(Violation("UNSUITABLE_HOLDING", _names(ref, unsuitable)))
    restricted = held & ref.restricted
    if restricted.any():
        v.append(Violation("RESTRICTED_HOLDING", _names(ref, restricted)))
    excluded = held & ref.sector_mask(mandate.excluded_sectors)
    if excluded.any():
        v.append(Violation("EXCLUDED_SECTOR_HOLDING", _names(ref, excluded)))
    conc = w > mandate.max_single_weight + WEIGHT_EPS
    if conc.any():
        v.append(Violation("CONCENTRATION", f"{_names(ref, conc)} > {mandate.max_single_weight:.2%}"))
    for cls in (AssetClass.CASH,) + INVESTABLE_CLASSES:
        lo, hi = mandate.class_bands[cls]
        x = c if cls is AssetClass.CASH else float(w[ref.class_masks[cls]].sum())
        if x < lo - WEIGHT_EPS:
            v.append(Violation("CLASS_BAND_LOW", f"{cls.value}={x:.4f} < {lo:.4f}"))
        if x > hi + WEIGHT_EPS:
            v.append(Violation("CLASS_BAND_HIGH", f"{cls.value}={x:.4f} > {hi:.4f}"))
    if c < mandate.min_cash - WEIGHT_EPS:
        v.append(Violation("LIQUIDITY_RESERVE", f"cash={c:.4f} < {mandate.min_cash:.4f}"))
    score = float(w @ ref.ratings + c * CASH_RISK_RATING)
    if score > mandate.max_risk_score + WEIGHT_EPS:
        v.append(Violation("RISK_SCORE", f"{score:.3f} > {mandate.max_risk_score:.3f}"))
    return v


def breach_magnitude(
    units: np.ndarray, cash: float, prices: np.ndarray, mandate: Mandate, ref: ReferenceData
) -> tuple[float, float]:
    """Size of a mandate breach as (suitability, limits), both in NAV-weight units.

    Compared lexicographically: reducing what the client must not hold at all
    (unsuitable, restricted or excluded instruments) always comes before limit
    slack (bands, concentration, cash, risk score). Excess cash is the safe side.
    Used only to judge remediation batches when no compliant portfolio exists.
    """
    w, c, nav = portfolio_weights(units, cash, prices)
    if nav <= 0:
        return 0.0, 0.0
    bad = (ref.ratings > mandate.max_instrument_risk) | ref.restricted | ref.sector_mask(mandate.excluded_sectors)
    suitability = float(w[bad & (units > 0)].sum())
    m = float(np.clip(w - mandate.max_single_weight, 0, None).sum())
    for cls in (AssetClass.CASH,) + INVESTABLE_CLASSES:
        lo, hi = mandate.class_bands[cls]
        x = c if cls is AssetClass.CASH else float(w[ref.class_masks[cls]].sum())
        m += max(0.0, lo - x) + max(0.0, x - hi)
    m += max(0.0, mandate.min_cash - c)
    m += max(0.0, float(w @ ref.ratings + c * CASH_RISK_RATING) - mandate.max_risk_score) / 5
    return suitability, m


def improves(before: tuple[float, float], after: tuple[float, float], eps: float = 1e-6) -> bool:
    if after[0] < before[0] - eps:
        return True
    return after[0] <= before[0] + eps and after[1] < before[1] - eps


HARD_STATE_RULES = {"SHORT_POSITION", "NEGATIVE_CASH", "INSOLVENT", "INVALID_STATE", "SETTLEMENT_OVERDRAFT"}


def check_orders(
    orders: Sequence[Order], units: np.ndarray, mandate: Mandate, ref: ReferenceData,
    prices: np.ndarray | None = None, capacity: np.ndarray | None = None,
) -> list[Violation]:
    v: list[Violation] = []
    eligible = ref.eligible(mandate)
    sides: dict[int, set[Side]] = {}
    for o in orders:
        if not (0 <= o.instrument < ref.n):
            v.append(Violation("INVALID_ORDER", f"unknown instrument {o.instrument}"))
            continue
        name = ref.tickers[o.instrument]
        if not np.isfinite(o.units) or o.units <= 0:
            v.append(Violation("INVALID_ORDER", f"{name}: units={o.units}"))
            continue
        sides.setdefault(o.instrument, set()).add(o.side)
        if o.side is Side.BUY and not eligible[o.instrument]:
            v.append(Violation("UNSUITABLE_TRADE", f"BUY {name} not eligible for {mandate.client_id}"))
        if o.side is Side.SELL and o.units > units[o.instrument]:
            v.append(Violation("OVERSELL", f"SELL {name} {o.units} > held {units[o.instrument]}"))
        if capacity is not None and prices is not None:
            notional = o.units * prices[o.instrument]
            if notional > capacity[o.instrument] * (1 + 1e-9) + 1e-6:
                v.append(Violation("PARTICIPATION_LIMIT",
                                   f"{o.side.value} {name} {notional:,.0f} > today's allowance "
                                   f"{capacity[o.instrument]:,.0f}"))
    for idx, s in sides.items():
        if len(s) > 1:
            v.append(Violation("WASH_TRADE", f"buy and sell {ref.tickers[idx]} in one batch"))
    counts: dict[tuple[int, Side], int] = {}
    for o in orders:
        counts[(o.instrument, o.side)] = counts.get((o.instrument, o.side), 0) + 1
    if any(n > 1 for n in counts.values()):
        v.append(Violation("DUPLICATE_ORDER", "more than one order per instrument and side"))
    return v


def _names(ref: ReferenceData, mask: np.ndarray) -> str:
    return ",".join(ref.tickers[i] for i in np.flatnonzero(mask))


class ComplianceAgent:
    def __init__(self, ref: ReferenceData, signing_key: bytes):
        self.ref = ref
        self._key = signing_key
        self.reviews = 0
        self.rejections = 0
        self._counter_lock = threading.Lock()  # reviews run concurrently, one per client desk

    def sign(self, digest: str) -> str:
        return hmac.new(self._key, digest.encode(), hashlib.sha256).hexdigest()

    def review(
        self,
        client_id: str,
        day: int,
        mandate: Mandate,
        units: np.ndarray,
        cash: float,
        prices: np.ndarray,
        orders: Sequence[Order],
        cash_flow: float,
        remediation: bool = False,
        *,
        impact: np.ndarray | None = None,
        capacity: np.ndarray | None = None,
        pending: Mapping[int, float] | None = None,
    ) -> Review:
        """Approve iff every trade rule passes and the post-trade state is compliant.

        ``remediation=True`` is only for accounts where no compliant portfolio
        exists today (escalated to a human). The batch is then approved iff
        every trade rule still passes, no hard state rule (short, negative cash)
        is broken, and the breach is strictly smaller after the trade than before.
        Trade-level suitability is never relaxed.

        With execution realism on: ``impact`` prices market impact into the
        simulated costs, ``capacity`` (USD per instrument) is today's participation
        allowance for this account, and ``pending`` is its unsettled cash; the
        post-trade settlement schedule must never overdraw the account.
        """
        with self._counter_lock:
            self.reviews += 1
        orders = tuple(orders)
        violations = check_orders(orders, units, mandate, self.ref, prices, capacity)
        settle = pending is not None
        if not violations:
            result = apply_batch(units, cash, prices, orders, cash_flow, self.ref.cost, impact=impact,
                                 pending=pending, day=day, lags=self.ref.settle_days if settle else None)
            violations = check_state(result.units, result.cash, prices, mandate, self.ref,
                                     result.pending if settle else None)
            if remediation and violations:
                hard = [v for v in violations if v.rule in HARD_STATE_RULES]
                before = breach_magnitude(units, cash, prices, mandate, self.ref)
                # (settlement and participation are hard rules: never relaxed for remediation)
                after = breach_magnitude(result.units, result.cash, prices, mandate, self.ref)
                if hard:
                    violations = hard
                elif improves(before, after):
                    violations = []
                else:
                    violations.append(Violation(
                        "NO_IMPROVEMENT",
                        f"breach (suitability, limits) {before[0]:.4f},{before[1]:.4f} -> "
                        f"{after[0]:.4f},{after[1]:.4f}"))
        if violations:
            with self._counter_lock:
                self.rejections += 1
            return Review(None, tuple(violations))
        base = state_hash(units, cash, pending) + (":settle" if settle else "")
        digest = batch_digest(client_id, day, orders, cash_flow, prices, base, impact)
        batch = ApprovedBatch(client_id, day, orders, float(cash_flow), prices.copy(), digest,
                              self.sign(digest), result, base, None if impact is None else impact.copy())
        return Review(batch, ())
