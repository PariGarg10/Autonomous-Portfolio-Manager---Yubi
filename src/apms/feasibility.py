"""Why is a mandate infeasible, and what is the smallest change that fixes it?

Every mandate rule except suitability is linear in the portfolio weights, so the
question is a linear program. Each relaxable limit gets an *elastic slack* (how far
it may move), and the LP minimises the total slack:

    min  sum(slack)          (risk-score slack weighted 0.2: it is in rating units, ~5x a weight)
    s.t. w_i <= cap + s_cap                   for every eligible instrument
         w_i = 0                              for every ineligible instrument (never relaxed)
         sum(w in class) >= floor - s_floor   and   <= ceiling + s_ceiling
         cash >= cash floor - s_cash_floor    and   <= cash ceiling + s_cash_ceiling
         rating . w + cash <= max score + s_score
         sum(w) + cash = 1

If the minimum is 0 the mandate is feasible. Otherwise every limit with a positive
slack is a **conflict**, and the slack is the **minimal relaxation** (in the L1 sense:
the smallest total change; it need not be unique). Limits that are tight at the
optimum with a non-zero shadow price are reported as what each conflict runs into,
e.g. "equity floor 30% vs only 1 eligible equity fund x 20% cap".

The limits are built with the same inner buffers as ``optim.build_constraints``, so
"feasible" here means exactly what the portfolio manager's LP means by it (tested).
Suitability (ratings, sanctions, sector exclusions) is never relaxed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linprog

from .domain import CASH_RISK_RATING, INVESTABLE_CLASSES, AssetClass, Mandate
from .universe import ReferenceData

TOL = 1e-9
ROUND = 1e-4  # relaxations are rounded *up* to 0.01pp, so the amended mandate is truly feasible


@dataclass(frozen=True)
class Conflict:
    name: str  # e.g. CLASS_FLOOR:equity, CONCENTRATION, CASH_CEILING, RISK_SCORE
    limit: float  # the mandate's current value of this limit
    required_relaxation: float  # how far it must move (weights, or rating points for RISK_SCORE)
    against: tuple[str, ...] = ()  # the tight limits it conflicts with

    def describe(self) -> str:
        unit = "" if self.name == "RISK_SCORE" else "pp"
        size = self.required_relaxation if unit == "" else self.required_relaxation * 100
        vs = f"  vs  {', '.join(self.against)}" if self.against else ""
        return f"{self.name} limit={self.limit:.3f}{vs} -> relax by {size:.2f}{unit}"


@dataclass(frozen=True)
class FeasibilityReport:
    feasible: bool
    conflicts: tuple[Conflict, ...]
    eligible: int  # instruments the client may hold

    def text(self, client: str = "", day: int | None = None) -> str:
        if self.feasible:
            return f"MANDATE FEASIBLE  client={client}"
        head = f"MANDATE INFEASIBLE  client={client}" + (f" day={day}" if day is not None else "")
        lines = [head] + [f"  {c.describe()}" for c in self.conflicts]
        return "\n".join(lines + ["No trade executed. Escalation raised."])

    def to_json(self) -> list[dict]:
        return [{"rule": c.name, "limit": round(c.limit, 6), "relax_by": round(c.required_relaxation, 6),
                 "against": list(c.against)} for c in self.conflicts]


def _limits(mandate: Mandate, buffer: float, cash_buffer: float):
    """The mandate's limits with the PM's inner buffers (mirrors optim.build_constraints)."""
    cap = max(mandate.max_single_weight - buffer, 0.0)
    cash_lo, cash_hi = mandate.class_bands[AssetClass.CASH]
    cb = max(0.0, min(cash_buffer, (cash_hi - cash_lo) / 4))
    floor = max(cash_lo, mandate.min_cash)
    c_lo = floor + (cb if floor > 0 else 0.0)
    c_hi = cash_hi - (cb if cash_hi < 1 else 0.0)
    if c_lo > c_hi:
        c_lo = c_hi = 0.5 * (c_lo + c_hi)
    classes = {}
    for cls in INVESTABLE_CLASSES:
        lo, hi = mandate.class_bands[cls]
        b = max(0.0, min(buffer, (hi - lo) / 4))
        classes[cls] = (lo + b if lo > 0 else None, hi - b if hi < 1 else None)
    score = mandate.max_risk_score - min(0.05, 2 * buffer)
    return cap, c_lo, c_hi, classes, score


def diagnose(mandate: Mandate, ref: ReferenceData, buffer: float = 0.0,
             cash_buffer: float = 0.0) -> FeasibilityReport:
    n = ref.n
    eligible = ref.eligible(mandate)
    cap, c_lo, c_hi, classes, score = _limits(mandate, buffer, cash_buffer)

    # Rows: (name, coefficients on x=[w, c], rhs, slack weight, current mandate value)
    rows: list[tuple[str, np.ndarray, float, float, float]] = []
    for i in np.flatnonzero(eligible):
        a = np.zeros(n + 1)
        a[i] = 1.0
        rows.append(("CONCENTRATION", a, cap, 1.0, mandate.max_single_weight))
    for cls, (lo, hi) in classes.items():
        mask = np.append(ref.class_masks[cls], False).astype(float)
        if lo is not None:
            rows.append((f"CLASS_FLOOR:{cls.value}", -mask, -lo, 1.0, mandate.class_bands[cls][0]))
        if hi is not None:
            rows.append((f"CLASS_CEILING:{cls.value}", mask, hi, 1.0, mandate.class_bands[cls][1]))
    e_cash = np.zeros(n + 1)
    e_cash[n] = 1.0
    rows.append(("CASH_FLOOR", -e_cash, -c_lo, 1.0, max(mandate.class_bands[AssetClass.CASH][0], mandate.min_cash)))
    rows.append(("CASH_CEILING", e_cash, c_hi, 1.0, mandate.class_bands[AssetClass.CASH][1]))
    rows.append(("RISK_SCORE", np.append(ref.ratings, CASH_RISK_RATING), score, 0.2, mandate.max_risk_score))

    # One slack per named limit (all CONCENTRATION rows share one: the cap is a single number).
    names = list(dict.fromkeys(r[0] for r in rows))
    k = len(names)
    a_ub = np.zeros((len(rows), n + 1 + k))
    b_ub = np.zeros(len(rows))
    for j, (name, a, rhs, _, _) in enumerate(rows):
        a_ub[j, : n + 1] = a
        a_ub[j, n + 1 + names.index(name)] = -1.0
        b_ub[j] = rhs
    weight = {r[0]: r[3] for r in rows}
    current = {r[0]: r[4] for r in rows}
    cost = np.concatenate([np.zeros(n + 1), [weight[nm] for nm in names]])
    bounds = [(0.0, 1.0 if eligible[i] else 0.0) for i in range(n)] + [(0.0, 1.0)] + [(0.0, None)] * k
    a_eq = np.zeros((1, n + 1 + k))
    a_eq[0, : n + 1] = 1.0
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status != 0:  # cannot happen (every limit is elastic); report rather than guess
        return FeasibilityReport(False, (Conflict("UNSOLVED", 0.0, float("nan")),), int(eligible.sum()))
    slack = res.x[n + 1:]
    if float(cost[n + 1:] @ slack) <= TOL:
        return FeasibilityReport(True, (), int(eligible.sum()))

    # What each conflict runs into: limits that are tight, not relaxed, and carry a shadow price.
    duals = res.ineqlin.marginals
    tight: list[str] = []
    for j, (name, *_rest) in enumerate(rows):
        if slack[names.index(name)] <= TOL and abs(duals[j]) > 1e-9:
            tight.append(_label(name, current[name]))
    held_out = int((~eligible).sum())
    if held_out and any(abs(m) > 1e-9 for m in res.upper.marginals[:n][~eligible]):
        tight.append(f"ELIGIBILITY ({int(eligible.sum())} of {n} instruments allowed)")
    tight = list(dict.fromkeys(tight))
    conflicts = tuple(
        Conflict(nm, current[nm], float(np.ceil(slack[j] / ROUND) * ROUND), tuple(tight))
        for j, nm in enumerate(names) if slack[j] > TOL)
    return FeasibilityReport(False, conflicts, int(eligible.sum()))


def _label(name: str, value: float) -> str:
    return f"{name} {value:.3f}"


def apply_relaxation(mandate: Mandate, report: FeasibilityReport) -> Mandate:
    """The mandate with exactly the reported relaxations applied (suitability untouched)."""
    cap = mandate.max_single_weight
    bands = dict(mandate.class_bands)
    min_cash, score = mandate.min_cash, mandate.max_risk_score
    for c in report.conflicts:
        d = c.required_relaxation
        if c.name == "CONCENTRATION":
            cap = min(1.0, cap + d)
        elif c.name.startswith("CLASS_FLOOR:"):
            cls = AssetClass(c.name.split(":")[1])
            bands[cls] = (max(0.0, bands[cls][0] - d), bands[cls][1])
        elif c.name.startswith("CLASS_CEILING:"):
            cls = AssetClass(c.name.split(":")[1])
            bands[cls] = (bands[cls][0], min(1.0, bands[cls][1] + d))
        elif c.name == "CASH_FLOOR":
            lo, hi = bands[AssetClass.CASH]
            new_floor = max(0.0, max(lo, min_cash) - d)
            bands[AssetClass.CASH] = (min(lo, new_floor), hi)
            min_cash = min(min_cash, new_floor)
        elif c.name == "CASH_CEILING":
            lo, hi = bands[AssetClass.CASH]
            bands[AssetClass.CASH] = (lo, min(1.0, hi + d))
        elif c.name == "RISK_SCORE":
            score += d
    return replace(mandate, max_single_weight=cap, class_bands=bands, min_cash=min_cash, max_risk_score=score)


def minimal_amendment(mandate: Mandate, ref: ReferenceData, buffer: float,
                      cash_buffer: float) -> tuple[Mandate, FeasibilityReport] | None:
    """Relax by exactly what ``diagnose`` reports (at the PM's normal buffers), re-checking.

    Buffers that scale with a band's width can shift slightly when the band moves, so
    the diagnosis is repeated on the amended mandate (at most three rounds)."""
    first = diagnose(mandate, ref, buffer, cash_buffer)
    if first.feasible:
        return mandate, first
    m, report = mandate, first
    for _ in range(3):
        try:
            m = apply_relaxation(m, report).validate()
        except ValueError:
            return None
        report = diagnose(m, ref, buffer, cash_buffer)
        if report.feasible:
            return m, first
    return None
