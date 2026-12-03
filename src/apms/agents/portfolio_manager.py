"""PortfolioManagerAgent: target weights per client, and orders to reach them.

It proposes an ordered list of candidate targets, best first:

1. ``mean_variance``  - max  mu'x - gamma/2 x'Sx - k|x - x_now|^2  subject to the
                         buffered mandate and the RiskAgent's vol budget;
2. ``min_variance``    - lowest-risk portfolio inside the buffered mandate
                         (used when the vol budget is infeasible, e.g. in a crash);
3. ``feasible_lp``     - any point inside the buffered mandate (LP, HiGHS);
4. the same three with progressively thinner buffers (for mandates left with
   almost no room after downgrades / restrictions). The buffer never reaches
   zero: a target sitting exactly on a limit is pushed over it by trading costs.

With execution realism on, every candidate is also *reachable today*: each
instrument's weight is boxed to what the participation limit lets the account
trade (``box``), and order sizing includes market impact.

The PM is *not* trusted: every candidate still has to pass ComplianceAgent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..domain import Mandate, Order, Side
from ..optim import build_constraints, solve_feasible, solve_mean_variance, solve_min_variance, with_trade_box
from ..universe import ReferenceData
from .research import Forecast


def _sane(x: np.ndarray | None, cons) -> bool:
    """A solver result is used only if it is finite and inside the constraints (a solver
    returning NaN/inf, or garbage, falls through to the next, simpler method)."""
    return x is not None and bool(np.all(np.isfinite(x))) and cons.feasible(x, tol=1e-7)


@dataclass(frozen=True)
class Candidate:
    method: str
    weights: np.ndarray  # instruments
    cash: float


class PortfolioManagerAgent:
    def __init__(self, ref: ReferenceData, rf: float, buffer: float, cash_buffer: float,
                 turnover_penalty: float):
        self.ref = ref
        self.rf = rf
        self.buffer = buffer
        self.cash_buffer = cash_buffer
        self.turnover_penalty = turnover_penalty

    def candidates(self, mandate: Mandate, fc: Forecast, current: np.ndarray, current_cash: float,
                   vol_cap: float, box: tuple[np.ndarray, np.ndarray] | None = None):
        """Yields candidates lazily so the cheap path costs one solve."""
        x0 = np.append(current, current_cash)
        tiers = ((self.buffer, self.cash_buffer, ""),
                 (self.buffer / 4, self.cash_buffer / 2, "_thin"),
                 (min(0.002, self.buffer / 10), min(0.001, self.cash_buffer / 5), "_minimal"))
        for buf, cbuf, tag in tiers:
            cons = build_constraints(mandate, self.ref, buf, cbuf)
            if box is not None:
                cons = with_trade_box(cons, *box)
                if cons is None:  # the mandate cannot be reached within today's liquidity
                    continue
            feasible = solve_feasible(cons, self.ref.ratings)
            if feasible is None:
                continue
            start = x0 if cons.feasible(x0, tol=1e-9) else feasible
            x = solve_mean_variance(cons, fc.mu, self.rf, fc.cov, mandate.risk_aversion, x0, start,
                                    vol_cap, self.turnover_penalty)
            if _sane(x, cons):
                yield Candidate("mean_variance" + tag, x[:-1], float(x[-1]))
            x = solve_min_variance(cons, fc.cov, feasible)
            if _sane(x, cons):
                yield Candidate("min_variance" + tag, x[:-1], float(x[-1]))
            yield Candidate("feasible_lp" + tag, feasible[:-1], float(feasible[-1]))

    def orders_for(self, target: np.ndarray, target_cash: float, units: np.ndarray, cash: float,
                   prices: np.ndarray, cash_flow: float, min_trade: float,
                   capacity: np.ndarray | None = None, impact: np.ndarray | None = None) -> list[Order]:
        """Orders that move the account to ``target`` after ``cash_flow``.

        Buys are scaled down (never up) so that cash after costs stays at or above
        the target cash weight; positions with a zero target are sold in full.
        Every order is clipped to ``capacity`` (USD), and costs include market impact
        (estimated at full size, so the scaled-down buys can only cost less).
        """
        cost = self.ref.cost
        cap = np.full(len(target), np.inf) if capacity is None else capacity
        k = np.zeros(len(target)) if impact is None else impact

        def rate(i: int, gross: float) -> float:
            return float(cost[i] + k[i] * np.sqrt(max(gross, 0.0)))

        value = units * prices
        nav_after_flow = float(cash + value.sum() + cash_flow)
        if nav_after_flow <= 0:
            return [Order(i, Side.SELL, float(units[i])) for i in np.flatnonzero(units > 0)]
        delta = target * nav_after_flow - value
        orders: list[Order] = []
        sells = 0.0
        sell_costs = 0.0
        for i in np.flatnonzero(delta < 0):
            if target[i] == 0.0:
                q = float(units[i])
            else:
                if -delta[i] < min_trade:
                    continue
                q = float(min(-delta[i] / prices[i], units[i]))
            if q * prices[i] > cap[i]:
                q = float(cap[i] / prices[i])  # rest of the sale continues on later days
            if q > 0:
                orders.append(Order(int(i), Side.SELL, q))
                sells += q * prices[i]
                sell_costs += q * prices[i] * rate(i, q * prices[i])
        delta = np.minimum(delta, cap)
        buy_idx = [i for i in np.flatnonzero(delta > 0) if delta[i] >= min_trade]
        buys = float(sum(delta[i] for i in buy_idx))
        buy_costs = float(sum(delta[i] * rate(i, delta[i]) for i in buy_idx))
        if buys > 0:
            available = cash + cash_flow + sells - sell_costs - target_cash * nav_after_flow
            scale = min(1.0, max(0.0, available / (buys + buy_costs)))
            for i in buy_idx:
                q = float(delta[i] * scale / prices[i])
                if q > 0:
                    orders.append(Order(int(i), Side.BUY, q))
        return orders
