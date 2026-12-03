"""Mandate -> constraint set, and the three solvers the PortfolioManager falls back through.

Decision vector x = [w_1 .. w_n, c] (instrument weights, cash weight), sum(x) = 1.
All mandate rules except suitability are linear in x, so they become
A_ub x <= b_ub plus bounds. The ex-ante volatility target is the only
non-linear (convex quadratic) constraint.

Targets are built with an inner *buffer* inside every compliance limit, so that
normal day-to-day price drift does not push a freshly rebalanced portfolio
across a hard limit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize

from .domain import CASH_RISK_RATING, INVESTABLE_CLASSES, AssetClass, Mandate
from .universe import ReferenceData

DUST = 1e-5  # weights below this are treated as zero (avoid micro-orders)


@dataclass(frozen=True)
class Constraints:
    a_ub: np.ndarray
    b_ub: np.ndarray
    bounds: list[tuple[float, float]]
    n: int

    def feasible(self, x: np.ndarray, tol: float = 1e-8) -> bool:
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        return bool(
            abs(x.sum() - 1.0) <= tol
            and np.all(x >= lo - tol)
            and np.all(x <= hi + tol)
            and np.all(self.a_ub @ x <= self.b_ub + tol)
        )


def build_constraints(mandate: Mandate, ref: ReferenceData, buffer: float, cash_buffer: float) -> Constraints:
    n = ref.n
    eligible = ref.eligible(mandate)
    single = max(mandate.max_single_weight - buffer, 0.0)
    bounds = [(0.0, single if eligible[i] else 0.0) for i in range(n)]

    cash_lo, cash_hi = mandate.class_bands[AssetClass.CASH]
    cb = max(0.0, min(cash_buffer, (cash_hi - cash_lo) / 4))
    c_lo = max(cash_lo, mandate.min_cash) + (cb if max(cash_lo, mandate.min_cash) > 0 else 0.0)
    c_hi = cash_hi - (cb if cash_hi < 1 else 0.0)
    if c_lo > c_hi:
        c_lo = c_hi = 0.5 * (c_lo + c_hi)
    bounds.append((c_lo, c_hi))

    rows, rhs = [], []
    for cls in INVESTABLE_CLASSES:
        lo, hi = mandate.class_bands[cls]
        b = max(0.0, min(buffer, (hi - lo) / 4))  # never negative (inverted band)
        mask = np.append(ref.class_masks[cls], False).astype(float)
        if lo > 0:
            rows.append(-mask)
            rhs.append(-(lo + b))
        if hi < 1:
            rows.append(mask)
            rhs.append(hi - b)
    # Portfolio risk score.
    rows.append(np.append(ref.ratings, CASH_RISK_RATING))
    rhs.append(mandate.max_risk_score - min(0.05, 2 * buffer))
    return Constraints(np.array(rows), np.array(rhs), bounds, n)


def with_trade_box(cons: Constraints, lo: np.ndarray, hi: np.ndarray) -> Constraints | None:
    """Intersect instrument bounds with what can be traded today (liquidity box).

    ``lo``/``hi`` are the lowest/highest weight each instrument can reach today given
    the participation limit. Returns None if some instrument cannot get inside its
    mandate bounds today (e.g. a downgraded position larger than one day's capacity).
    """
    bounds = []
    for i, (a, b) in enumerate(cons.bounds[:-1]):
        a2, b2 = max(a, float(lo[i])), min(b, float(hi[i]))
        if a2 > b2 + 1e-12:
            return None
        bounds.append((a2, max(a2, b2)))
    bounds.append(cons.bounds[-1])
    return Constraints(cons.a_ub, cons.b_ub, bounds, cons.n)


def _eq(n: int) -> dict:
    return {"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(n + 1)}


def solve_feasible(cons: Constraints, ratings: np.ndarray) -> np.ndarray | None:
    """LP: the lowest-risk-score point satisfying every linear constraint (or None)."""
    c = np.append(ratings, CASH_RISK_RATING)
    res = linprog(c, A_ub=cons.a_ub, b_ub=cons.b_ub, A_eq=np.ones((1, cons.n + 1)), b_eq=[1.0],
                  bounds=cons.bounds, method="highs")
    if res.status != 0:
        return None
    return clean(res.x, cons)


def solve_mean_variance(
    cons: Constraints, mu: np.ndarray, rf: float, cov: np.ndarray, gamma: float,
    x0: np.ndarray, start: np.ndarray, vol_cap: float | None, turnover_penalty: float,
) -> np.ndarray | None:
    n = cons.n
    m = np.append(mu, rf)
    s = np.zeros((n + 1, n + 1))
    s[:n, :n] = cov

    def f(x):
        d = x - x0
        return -m @ x + 0.5 * gamma * x @ s @ x + turnover_penalty * d @ d

    def g(x):
        return -m + gamma * s @ x + 2 * turnover_penalty * (x - x0)

    constraints = [_eq(n), {"type": "ineq", "fun": lambda x: cons.b_ub - cons.a_ub @ x,
                            "jac": lambda x: -cons.a_ub}]
    if vol_cap is not None:
        cap2 = vol_cap**2
        constraints.append({"type": "ineq", "fun": lambda x: cap2 - x @ s @ x,
                            "jac": lambda x: -2 * s @ x})
    res = minimize(f, start, jac=g, method="SLSQP", bounds=cons.bounds, constraints=constraints,
                   options={"maxiter": 100, "ftol": 1e-9})
    if not res.success:
        return None
    x = clean(res.x, cons)
    if x is None:
        return None
    if vol_cap is not None and float(np.sqrt(x[:n] @ cov @ x[:n])) > vol_cap * (1 + 1e-4):
        return None
    return x


def solve_min_variance(cons: Constraints, cov: np.ndarray, start: np.ndarray) -> np.ndarray | None:
    n = cons.n
    s = np.zeros((n + 1, n + 1))
    s[:n, :n] = cov
    res = minimize(lambda x: x @ s @ x, start, jac=lambda x: 2 * s @ x, method="SLSQP",
                   bounds=cons.bounds,
                   constraints=[_eq(n), {"type": "ineq", "fun": lambda x: cons.b_ub - cons.a_ub @ x,
                                         "jac": lambda x: -cons.a_ub}],
                   options={"maxiter": 100, "ftol": 1e-12})
    return clean(res.x, cons) if res.success else None


def clean(x: np.ndarray, cons: Constraints) -> np.ndarray | None:
    """Clip solver noise, drop dust positions into cash, and re-verify feasibility."""
    x = np.array(x, dtype=float)
    hi = np.array([b[1] for b in cons.bounds])
    lo = np.array([b[0] for b in cons.bounds])
    x = np.clip(x, lo, hi)
    w = x[: cons.n]
    w[w < DUST] = 0.0
    x[cons.n] = 1.0 - w.sum()
    return x if cons.feasible(x, tol=1e-7) else None


def solve_least_violation(mandate: Mandate, ref: ReferenceData, buffer: float = 0.002) -> np.ndarray | None:
    """Remediation target when no compliant portfolio exists.

    Hard: only eligible instruments, each at most the single-name cap.
    Soft (with slack, minimised): class bands, cash band, liquidity reserve, risk score.
    Always feasible, so the system can still move *toward* compliance.
    """
    cons = build_constraints(mandate, ref, buffer, buffer / 2)
    n = cons.n
    k = cons.a_ub.shape[0]
    c_lo, c_hi = cons.bounds[n]
    # Variables: [x (n+1), slack for each A_ub row (k), cash-low slack, cash-high slack]
    a_ub = np.zeros((k + 2, n + 1 + k + 2))
    a_ub[:k, : n + 1] = cons.a_ub
    a_ub[:k, n + 1: n + 1 + k] = -np.eye(k)
    a_ub[k, n] = -1.0  # -c - s_lo <= -c_lo
    a_ub[k, n + 1 + k] = -1.0
    a_ub[k + 1, n] = 1.0  # c - s_hi <= c_hi
    a_ub[k + 1, n + 2 + k] = -1.0
    b_ub = np.concatenate([cons.b_ub, [-c_lo, c_hi]])
    a_eq = np.zeros((1, n + 1 + k + 2))
    a_eq[0, : n + 1] = 1.0
    # Risk-score slack is in rating units (~5x a weight), so weigh it down.
    cost = np.concatenate([np.zeros(n + 1), np.ones(k), [1.0, 1.0]])
    cost[n + k] = 0.2
    bounds = cons.bounds[:n] + [(0.0, 1.0)] + [(0.0, None)] * (k + 2)
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status != 0:
        return None
    x = np.clip(res.x[: n + 1], 0.0, None)
    x[:n][x[:n] < DUST] = 0.0
    x[n] = 1.0 - x[:n].sum()
    return x


def solve_closest(cons: Constraints, policy: np.ndarray) -> np.ndarray | None:
    """LP: the point inside the (buffered) mandate closest in L1 to a policy portfolio.

    Used by the rules-based benchmark: "hold the simple model mix, but only as far as
    the rules allow". Variables [x (n+1), d (n+1)] with d >= |x - policy|, minimise sum(d).
    """
    m = cons.n + 1
    eye = np.eye(m)
    a_ub = np.vstack([
        np.hstack([cons.a_ub, np.zeros((cons.a_ub.shape[0], m))]),
        np.hstack([eye, -eye]),  # x - d <= p
        np.hstack([-eye, -eye]),  # -x - d <= -p
    ])
    b_ub = np.concatenate([cons.b_ub, policy, -policy])
    a_eq = np.hstack([np.ones((1, m)), np.zeros((1, m))])
    cost = np.concatenate([np.zeros(m), np.ones(m)])
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0],
                  bounds=list(cons.bounds) + [(0.0, None)] * m, method="highs")
    if res.status != 0:
        return None
    return clean(res.x[:m], cons)
