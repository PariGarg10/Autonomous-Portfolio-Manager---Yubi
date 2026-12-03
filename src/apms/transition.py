"""The single, pure state-transition function of an account.

Compliance uses it to *simulate* a batch before approving it, and Execution uses
it to *apply* the approved batch. Because both call the same deterministic
function with the same inputs, the state compliance approved is bit-for-bit the
state that gets booked: there is no pre-trade / post-trade divergence.

Order of operations inside a batch: sells -> external cash flow -> buys.
If the final cash is >= 0 then every intermediate cash balance is >= 0 too,
because buys only ever decrease cash.

Execution realism (all optional, so the frictionless model stays available):

* **Market impact** (square-root law). Trading notional Q in an instrument with
  daily volatility sigma and average daily traded value V costs, on top of the
  fee, a fraction ``Y * sigma * sqrt(Q / V)`` of Q. Callers pass the per-instrument
  coefficient ``impact = Y * sigma / sqrt(V)``, so the cost fraction is
  ``impact * sqrt(Q)``: a trade 4x larger pays 2x the rate.
* **Settlement.** Holdings change on the trade date (trade-date accounting, as
  in any portfolio system) but cash moves on the settlement date: each order
  settles ``T + lags[instrument]``, a withdrawal is paid ``T + 1`` and a deposit
  is available at once. ``pending`` maps settlement day -> net cash still to
  settle; ``cash`` is the trade-date balance, so settled cash = cash - sum(pending).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .domain import Order, Side

WITHDRAWAL_SETTLE_DAYS = 1


@dataclass(frozen=True)
class TransitionResult:
    units: np.ndarray
    cash: float
    costs: float  # fees + market impact
    traded_notional: float
    impact_costs: float = 0.0
    pending: dict[int, float] = field(default_factory=dict)  # settlement day -> net cash


def trade_cost(gross: float, fee_rate: float, impact_coef: float) -> tuple[float, float]:
    """(fee, impact) in currency for one order of notional ``gross``."""
    fee = gross * fee_rate
    impact = gross * impact_coef * np.sqrt(gross) if impact_coef > 0 and gross > 0 else 0.0
    return fee, float(impact)


def apply_batch(
    units: np.ndarray,
    cash: float,
    prices: np.ndarray,
    orders: Sequence[Order],
    cash_flow: float,
    cost_rate: np.ndarray,
    *,
    impact: np.ndarray | None = None,
    pending: Mapping[int, float] | None = None,
    day: int = 0,
    lags: np.ndarray | None = None,
) -> TransitionResult:
    u = units.astype(float, copy=True)
    c = float(cash)
    costs = impact_costs = notional = 0.0
    pend = dict(pending) if pending else {}

    def settle(lag: int, amount: float) -> None:
        if lags is not None and lag > 0 and amount != 0.0:
            pend[day + lag] = pend.get(day + lag, 0.0) + amount

    def cost_of(i: int, gross: float) -> tuple[float, float]:
        return trade_cost(gross, cost_rate[i], 0.0 if impact is None else float(impact[i]))

    for o in orders:
        if o.side is Side.SELL:
            # Selling the full position books exactly zero (no float dust).
            q = o.units
            u[o.instrument] = 0.0 if q == units[o.instrument] else u[o.instrument] - q
            gross = q * prices[o.instrument]
            fee, imp = cost_of(o.instrument, gross)
            c += gross - fee - imp
            costs += fee + imp
            impact_costs += imp
            notional += gross
            settle(int(lags[o.instrument]) if lags is not None else 0, gross - fee - imp)
    c += cash_flow
    if cash_flow < 0:
        settle(WITHDRAWAL_SETTLE_DAYS, cash_flow)  # client is paid on the next business day
    for o in orders:
        if o.side is Side.BUY:
            gross = o.units * prices[o.instrument]
            fee, imp = cost_of(o.instrument, gross)
            u[o.instrument] += o.units
            c -= gross + fee + imp
            costs += fee + imp
            impact_costs += imp
            notional += gross
            settle(int(lags[o.instrument]) if lags is not None else 0, -(gross + fee + imp))
    return TransitionResult(u, c, costs, notional, impact_costs, pend)


def settle_due(pending: Mapping[int, float], today: int) -> dict[int, float]:
    """Pending settlements after today's have settled (they move into settled cash)."""
    return {d: a for d, a in pending.items() if d > today}


def settled_cash(cash: float, pending: Mapping[int, float]) -> float:
    return float(cash - sum(pending.values()))


def settlement_low_point(cash: float, pending: Mapping[int, float]) -> float:
    """Lowest settled-cash balance over every future settlement date (must stay >= 0)."""
    bal = settled_cash(cash, pending)
    low = bal
    for d in sorted(pending):
        bal += pending[d]
        low = min(low, bal)
    return float(low)


def nav(units: np.ndarray, cash: float, prices: np.ndarray) -> float:
    return float(cash + units @ prices)


def state_hash(units: np.ndarray, cash: float, pending: Mapping[int, float] | None = None) -> str:
    """Fingerprint of an account's holdings, cash and unsettled cash (exact, bit-level)."""
    h = hashlib.sha256(np.ascontiguousarray(units, dtype=np.float64).tobytes())
    h.update(float(cash).hex().encode())
    for d in sorted(pending or {}):
        h.update(f"|{d}:{float(pending[d]).hex()}".encode())
    return h.hexdigest()


def batch_digest(client_id: str, day: int, orders: Sequence[Order], cash_flow: float,
                 prices: np.ndarray, base_state: str = "", impact: np.ndarray | None = None) -> str:
    """What compliance signs: who, when, which orders, at which prices and impact costs,
    and the exact account state the batch was checked against (so it cannot be booked
    onto any other state)."""
    h = hashlib.sha256()
    h.update(f"{client_id}|{day}|{float(cash_flow).hex()}|{base_state}|".encode())
    h.update("|".join(o.canonical() for o in orders).encode())
    h.update(prices.astype(np.float64).tobytes())
    if impact is not None:
        h.update(b"impact")
        h.update(np.ascontiguousarray(impact, dtype=np.float64).tobytes())
    return h.hexdigest()
