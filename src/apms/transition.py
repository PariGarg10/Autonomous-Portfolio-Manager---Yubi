"""The single, pure state-transition function of an account.

Compliance uses it to *simulate* a batch before approving it, and Execution uses
it to *apply* the approved batch. Because both call the same deterministic
function with the same inputs, the state compliance approved is bit-for-bit the
state that gets booked: there is no pre-trade / post-trade divergence.

Settlement order inside a batch: sells -> external cash flow -> buys.
If the final cash is >= 0 then every intermediate cash balance is >= 0 too,
because buys only ever decrease cash.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .domain import Order, Side


@dataclass(frozen=True)
class TransitionResult:
    units: np.ndarray
    cash: float
    costs: float
    traded_notional: float


def apply_batch(
    units: np.ndarray,
    cash: float,
    prices: np.ndarray,
    orders: Sequence[Order],
    cash_flow: float,
    cost_rate: np.ndarray,
) -> TransitionResult:
    u = units.astype(float, copy=True)
    c = float(cash)
    costs = 0.0
    notional = 0.0
    for o in orders:
        if o.side is Side.SELL:
            # Selling the full position books exactly zero (no float dust).
            q = o.units
            u[o.instrument] = 0.0 if q == units[o.instrument] else u[o.instrument] - q
            gross = q * prices[o.instrument]
            fee = gross * cost_rate[o.instrument]
            c += gross - fee
            costs += fee
            notional += gross
    c += cash_flow
    for o in orders:
        if o.side is Side.BUY:
            gross = o.units * prices[o.instrument]
            fee = gross * cost_rate[o.instrument]
            u[o.instrument] += o.units
            c -= gross + fee
            costs += fee
            notional += gross
    return TransitionResult(u, c, costs, notional)


def nav(units: np.ndarray, cash: float, prices: np.ndarray) -> float:
    return float(cash + units @ prices)


def batch_digest(client_id: str, day: int, orders: Sequence[Order], cash_flow: float,
                 prices: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{client_id}|{day}|{float(cash_flow).hex()}|".encode())
    h.update("|".join(o.canonical() for o in orders).encode())
    h.update(prices.astype(np.float64).tobytes())
    return h.hexdigest()
