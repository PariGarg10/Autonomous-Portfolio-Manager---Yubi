"""The two benchmark books, run beside the agents on the same prices, events and flows.

A mixin of ``Orchestrator``:

* rules-based model portfolio ("rb_"): a fixed mix projected into the mandate, rebalanced
  quarterly and whenever a rule is broken, every batch through compliance;
* static model portfolio ("bench_"): the same mix chosen once, never checked against the rules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .agents.compliance import check_state
from .config import MAX_WITHDRAWAL_FRACTION
from .domain import INVESTABLE_CLASSES, Mandate
from .optim import build_constraints, solve_closest, solve_least_violation, with_trade_box
from .transition import apply_batch, nav

if TYPE_CHECKING:
    from .orchestrator import ClientBook


class BenchmarkBooks:
    def _model_portfolio(self, m: Mandate) -> tuple[np.ndarray, float]:
        """Naive static benchmark: band mid-points, equal split, inception eligibility."""
        w = np.zeros(self.ref.n)
        elig = self.ref.eligible(m)
        for cls in INVESTABLE_CLASSES:
            idx = np.flatnonzero(self.ref.class_masks[cls] & elig)
            if len(idx):
                lo, hi = m.class_bands[cls]
                w[idx] = min((lo + hi) / 2 / len(idx), m.max_single_weight)
        return w, 1.0 - w.sum()

    def _benchmark_step(self, t, b: ClientBook, prices, flow, impact=None) -> None:
        """Static mix that ignores every rule (including participation limits); pays impact."""
        rebalance = t % 63 == 0 or (b.bench_cash + flow < 0)
        if rebalance:
            orders = self.pm.orders_for(b.bench_policy, b.bench_policy_cash, b.bench_units, b.bench_cash,
                                        prices, flow, 0.0, None, impact)
            res = apply_batch(b.bench_units, b.bench_cash, prices, orders, flow, self.ref.cost, impact=impact)
            b.bench_units, b.bench_cash = res.units, res.cash
        else:
            b.bench_cash += flow
        if check_state(b.bench_units, b.bench_cash, prices, b.mandate, self.ref):
            b.bench_breach_days += 1
        b.bench_nav.append(nav(b.bench_units, b.bench_cash, prices))

    def _rules_benchmark_step(self, t, b: ClientBook, prices, frac: float, changed: bool, impact=None) -> None:
        """Rules-based model portfolio: same rules, gate, costs, liquidity and settlement as the
        agents; no research, risk or optimiser agent."""
        m = b.mandate
        real = self.cfg.realistic_execution
        cap = b.capacity if real else None
        pending = b.rb_pending if real else None
        nav_now = nav(b.rb_units, b.rb_cash, prices)
        requested = frac * nav_now + b.rb_unpaid
        flow = max(requested, -MAX_WITHDRAWAL_FRACTION * nav_now)
        deposit = 0.0
        if real and flow > 0:  # credited on arrival, exactly as for the agents
            b.rb_cash += flow
            deposit, requested, flow = flow, 0.0, 0.0
        exceptions = check_state(b.rb_units, b.rb_cash, prices, m, self.ref, pending)
        applied = 0.0

        def review(orders, f, remediation=False):
            return self.rb_compliance.review(b.spec.client_id, t, m, b.rb_units, b.rb_cash, prices, orders, f,
                                             remediation, impact=impact, capacity=cap, pending=pending)

        def take(r) -> None:
            b.rb_units, b.rb_cash = r.approved.expected.units, r.approved.expected.cash
            if real:
                b.rb_pending = r.approved.expected.pending

        if t % 63 == 0 or flow or deposit or exceptions or changed:
            policy, policy_cash = self._model_portfolio(m)  # current eligibility
            p = np.append(policy, policy_cash)
            booked = False
            for f in self._flow_attempts(flow):
                box = self._box(b.rb_units, prices, nav_now + f, cap)
                for buf, cbuf in ((self.cfg.compliance_buffer, self.cfg.cash_buffer),
                                  (self.cfg.compliance_buffer / 4, self.cfg.cash_buffer / 2),
                                  (min(0.002, self.cfg.compliance_buffer / 10), 0.001)):
                    cons = build_constraints(m, self.ref, buf, cbuf)
                    if box is not None:
                        cons = with_trade_box(cons, *box)
                        if cons is None:
                            continue
                    x = solve_closest(cons, p)
                    if x is None:
                        continue
                    orders = self.pm.orders_for(x[:-1], float(x[-1]), b.rb_units, b.rb_cash, prices, f, 0.0,
                                                cap, impact)
                    r = review(orders, f)
                    if r.approved is not None:
                        take(r)
                        b.rb_rebalances += 1
                        applied = f
                        booked = True
                        break
                if booked:
                    break
            if not booked and exceptions:
                b.rb_escalation_days += 1
                x = solve_least_violation(m, self.ref)
                if x is not None:
                    orders = self.pm.orders_for(x[:-1], float(x[-1]), b.rb_units, b.rb_cash, prices, 0.0, 0.0,
                                                cap, impact)
                    r = review(orders, 0.0, remediation=True)
                    if r.approved is not None:
                        take(r)
        b.rb_unpaid = 0.0 if abs(requested - applied) < 0.01 else requested - applied
        if check_state(b.rb_units, b.rb_cash, prices, m, self.ref, b.rb_pending if real else None):
            b.rb_breach_days += 1
        b.rb_nav.append(nav(b.rb_units, b.rb_cash, prices))
        b.rb_flows.append(applied + deposit)
