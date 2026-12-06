"""Mandate lifecycle for the orchestrator: onboarding, feasibility, profile changes and the review desk.

A mixin of ``Orchestrator`` (it uses the orchestrator's reference data, config and ledger).
The review desk: a mandate escalated as infeasible for ``escalation_sla_days`` days gets the
minimal relaxation that makes it feasible again (``feasibility.minimal_amendment``). In
production that is a proposal the client signs; the simulation records it as accepted.
Suitability (ratings, sanctions, exclusions) is never amended.
"""

from __future__ import annotations

import zlib
from typing import TYPE_CHECKING

import numpy as np

from .agents.execution import Account
from .clients import ClientSpec, rebase_mandate
from .domain import Mandate
from .feasibility import diagnose, minimal_amendment

if TYPE_CHECKING:
    from .orchestrator import ClientBook


def _mandate_changes(old: Mandate, new: Mandate) -> dict:
    """Before/after of every limit an amendment changed."""
    out: dict = {}
    for f in ("max_single_weight", "min_cash", "max_risk_score"):
        if getattr(old, f) != getattr(new, f):
            out[f] = [round(getattr(old, f), 6), round(getattr(new, f), 6)]
    for c, band in new.class_bands.items():
        if old.class_bands[c] != band:
            out[f"band:{c.value}"] = [[round(x, 6) for x in old.class_bands[c]], [round(x, 6) for x in band]]
    return out


class MandateDesk:
    def _onboard(self, clients: list[ClientSpec]) -> None:
        from .orchestrator import ClientBook  # runtime import: orchestrator imports this module

        seen: set[str] = set()
        for spec in clients:
            if spec.client_id in seen:  # two books on one account would be a double-trading hazard
                self.rejected.append(spec.client_id)
                self._log(-1, "ONBOARDING_REJECTED", spec.client_id, reason="duplicate client id")
                continue
            seen.add(spec.client_id)
            diag = diagnose(spec.mandate, self.ref)
            if not diag.feasible:
                self.rejected.append(spec.client_id)
                self._log(-1, "ONBOARDING_REJECTED", spec.client_id,
                          reason="mandate infeasible with current universe", conflicts=diag.to_json())
                continue
            acct = Account(spec.client_id, np.zeros(self.ref.n), float(spec.initial_capital))
            # Review day from the client id, not list position: a client gets the same schedule
            # however the book is sharded across processes.
            stagger = zlib.crc32(spec.client_id.encode()) % self.cfg.rebalance_interval
            book = ClientBook(spec, spec.mandate, acct, stagger=stagger)
            if self.cfg.realistic_execution:
                # Liquidity is shared pro rata to committed capital, as a fraction of the whole
                # firm (not of this process's shard), so the firm never trades more than
                # participation_cap x ADV in any instrument, and sharding changes nothing.
                firm = self.cfg.firm_capital or sum(c.initial_capital for c in clients)
                book.capacity = self.cfg.participation_cap * self.ref.adv * spec.initial_capital / firm
            book.bench_units = np.zeros(self.ref.n)
            book.bench_cash = float(spec.initial_capital)
            book.bench_policy, book.bench_policy_cash = self._model_portfolio(spec.mandate)
            book.rb_units = np.zeros(self.ref.n)
            book.rb_cash = float(spec.initial_capital)
            self.books.append(book)
            self._log(-1, "ONBOARDED", spec.client_id, capital=spec.initial_capital,
                               profile=spec.mandate.risk_profile,
                               excluded=sorted(spec.mandate.excluded_sectors))

    def _feasible(self, m: Mandate) -> bool:
        return self._diagnose(m).feasible

    def _diagnose(self, m: Mandate):
        """Same buffers as the PM's thinnest candidate tier: infeasible here = no target exists."""
        return diagnose(m, self.ref, 0.002, 0.001)

    def _new_mandate(self, t: int, old: Mandate, profile: int) -> Mandate:
        """Accept a profile change; drop personal overrides if they make it infeasible."""
        new = rebase_mandate(old, profile)
        relaxed = False
        if not self._feasible(new):
            candidate = rebase_mandate(old, profile, keep_overrides=False)
            if self._feasible(candidate):
                new, relaxed = candidate, True
        self._log(t, "MANDATE_CHANGE", old.client_id, profile=profile,
                           single_name_cap=new.max_single_weight, override_relaxed=relaxed,
                           feasible=self._feasible(new))
        return new

    def _review_desk(self, t: int, b: ClientBook) -> None:
        """Simulated human review: applies exactly the minimal relaxation that ``feasibility``
        computes (at the PM's normal buffers, so the amended mandate has room to trade).

        In production this is a ticket that needs client sign-off; here it is applied
        automatically after the escalation SLA so that infeasible windows are bounded.
        Suitability (ratings, sanctions, exclusions) is never relaxed.
        """
        old = b.mandate
        fix = minimal_amendment(old, self.ref, self.cfg.compliance_buffer, self.cfg.cash_buffer)
        if fix is None:
            self._log(t, "MANDATE_AMENDMENT_FAILED", old.client_id)
            return
        new, report = fix
        b.mandate = new
        b.amendments += 1
        b.consecutive_escalations = 0
        # In production this is a proposal the client signs before it takes effect; the
        # simulation records it as accepted (no client exists to ask). Suitability is never amended.
        self._log(t, "MANDATE_AMENDED", old.client_id, actor="review_desk(simulated)",
                  client_signoff="required; simulated as accepted",
                  conflicts=report.to_json(), changes=_mandate_changes(old, new))
