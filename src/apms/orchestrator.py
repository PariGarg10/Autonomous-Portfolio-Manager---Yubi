"""Orchestrator: runs the agents over the simulated horizon.

Daily cycle (all trades execute at today's close):

  1. MarketFeed reveals today's closes (no lookahead).
  2. Reference/mandate events are applied (downgrades, sanctions, profile changes).
  3. RiskAgent updates market regime and each client's drawdown state.
  4. For each client, the orchestrator decides whether to rebalance:
     scheduled date, cash flow, passive compliance exception (drift / event),
     drift from target, risk-state change, mandate or reference change.
  5. Rebalance: PM proposes candidates -> ComplianceAgent reviews the simulated
     post-trade state -> ExecutionAgent books the signed batch.
  6. End of day: ComplianceAgent independently re-audits every account. Any
     violation here is a *breach* (the headline metric that must be zero).

Concurrency. Steps 3-6 for each client form one "desk" task. Desks run
concurrently on a thread pool (``desk_threads``). Shared inputs (prices, events,
forecast) are fixed before the desks start and are read-only. Each desk touches
only its own account and writes ledger entries to its own journal; the journals
are committed in a fixed client order afterwards, so the ledger is bit-identical
for any thread count or interleaving. ExecutionAgent adds a per-account lock,
compare-and-swap on the approved state, and idempotent re-delivery, so no
account can be traded twice.

Two benchmarks run side by side on the same prices, events and flows:

* rules-based model portfolio ("rb_"): a fixed mix (class band mid-points split
  equally across eligible instruments), projected into the mandate, rebalanced
  quarterly and whenever a rule is broken, every batch through compliance.
  It follows every rule but has no research, risk or optimiser agent, so
  agent-system vs rules-based isolates the value of those agents.
* static model portfolio ("bench_"): the same fixed mix chosen once at
  inception, rebalanced quarterly, never checked against the rules. It shows what
  happens without a compliance layer at all.
"""

from __future__ import annotations

import secrets
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .agents.compliance import ComplianceAgent, check_state, portfolio_weights
from .agents.execution import Account, ExecutionAgent
from .agents.portfolio_manager import PortfolioManagerAgent
from .agents.research import Forecast, ResearchAgent
from .agents.risk import RiskAgent
from .clients import ClientSpec, amend_for_feasibility, rebase_mandate
from .config import SimConfig
from .domain import INVESTABLE_CLASSES, Mandate, Side
from .ledger import AuditLedger
from .market import TRADING_DAYS, MarketFeed, MarketPath
from .optim import build_constraints, solve_closest, solve_feasible, solve_least_violation
from .scenarios import CashFlow, ProfileChange, RatingChange, Restriction, Scenario
from .transition import apply_batch, nav
from .universe import ReferenceData

MAX_WITHDRAWAL_FRACTION = 0.95


def _pct_ms(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q) * 1e3) if xs else 0.0


@dataclass(frozen=True)
class _Day:
    """Everything a client desk reads about today. Shared read-only by all desks."""

    t: int
    prices: np.ndarray
    rf_daily: float
    flows_frac: dict[str, float]
    changed_clients: frozenset[str]
    ref_changed: bool
    regime_flip: bool
    forecast: Forecast
    var_q: tuple[float, float]


@dataclass
class ClientBook:
    spec: ClientSpec
    mandate: Mandate
    account: Account
    stagger: int
    target: np.ndarray | None = None
    nav_end: list[float] = field(default_factory=list)
    pred_sigma: list[float] = field(default_factory=list)  # ex-ante daily vol of end-of-day holdings
    pred_q: list[tuple[float, float]] = field(default_factory=list)  # VaR95 / VaR99 multipliers of sigma
    pred_mu: list[float] = field(default_factory=list)  # ex-ante expected daily return of tonight's holdings
    flows: list[float] = field(default_factory=list)
    rebalances: int = 0
    cures: int = 0
    escalations: int = 0
    deferred_flows: int = 0
    turnover: float = 0.0
    costs: float = 0.0
    notional: float = 0.0
    unsuitable_trades: int = 0  # found by the independent post-trade audit (must be 0)
    unapproved_bookings: int = 0  # booked state short or overdrawn (must be 0)
    latency: list[float] = field(default_factory=list)  # seconds per rebalance decision
    journal: list[tuple] = field(default_factory=list)  # this desk's ledger entries for today
    breach_days: int = 0
    silent_breach_days: int = 0  # breach without a same-day escalation (must be 0)
    escalated_day: int = -1
    consecutive_escalations: int = 0
    amendments: int = 0
    methods: dict[str, int] = field(default_factory=dict)
    # naive benchmark
    bench_units: np.ndarray | None = None
    bench_cash: float = 0.0
    bench_policy: np.ndarray | None = None
    bench_policy_cash: float = 0.0
    bench_nav: list[float] = field(default_factory=list)
    bench_breach_days: int = 0
    # rules-based benchmark
    rb_units: np.ndarray | None = None
    rb_cash: float = 0.0
    rb_nav: list[float] = field(default_factory=list)
    rb_flows: list[float] = field(default_factory=list)
    rb_breach_days: int = 0
    rb_escalation_days: int = 0
    rb_rebalances: int = 0


@dataclass
class RunResult:
    config: SimConfig
    scenario: Scenario
    books: list[ClientBook]
    ledger: AuditLedger
    rejected_clients: list[str]
    stats: dict
    tickers: tuple[str, ...]
    regimes: np.ndarray


class Orchestrator:
    def __init__(self, config: SimConfig, ref: ReferenceData, clients: list[ClientSpec],
                 market: MarketPath, scenario: Scenario):
        self.cfg = config
        self.ref = ref
        self.market = market
        self.scenario = scenario
        self.feed = MarketFeed(market)
        key = secrets.token_bytes(32)  # shared only by Compliance (sign) and Execution (verify)
        self.compliance = ComplianceAgent(ref, key)
        self.rb_compliance = ComplianceAgent(ref, secrets.token_bytes(32))  # benchmark's own gate
        self.execution = ExecutionAgent(ref, key)
        self.research = ResearchAgent(config.risk_free_rate,
                                      signal_weight=0.2 if config.use_signal else 0.0)
        self.risk = RiskAgent(enabled=config.use_risk_agent)
        self.pm = PortfolioManagerAgent(ref, config.risk_free_rate, config.compliance_buffer,
                                        config.cash_buffer, config.turnover_penalty)
        self.ledger = AuditLedger()
        self.books: list[ClientBook] = []
        self.rejected: list[str] = []
        self._q_cache: dict[float, tuple[float, float]] = {}
        self._tl = threading.local()  # which desk's journal the current thread writes to
        self._onboard(clients)

    # ------------------------------------------------------------------ setup
    def _onboard(self, clients: list[ClientSpec]) -> None:
        seen: set[str] = set()
        for spec in clients:
            if spec.client_id in seen:  # two books on one account would be a double-trading hazard
                self.rejected.append(spec.client_id)
                self._log(-1, "ONBOARDING_REJECTED", spec.client_id, reason="duplicate client id")
                continue
            seen.add(spec.client_id)
            cons = build_constraints(spec.mandate, self.ref, 0.0, 0.0)
            if solve_feasible(cons, self.ref.ratings) is None:
                self.rejected.append(spec.client_id)
                self._log(-1, "ONBOARDING_REJECTED", spec.client_id,
                                   reason="mandate infeasible with current universe")
                continue
            acct = Account(spec.client_id, np.zeros(self.ref.n), float(spec.initial_capital))
            # Review day from the client id, not list position: a client gets the same schedule
            # however the book is sharded across processes.
            stagger = zlib.crc32(spec.client_id.encode()) % self.cfg.rebalance_interval
            book = ClientBook(spec, spec.mandate, acct, stagger=stagger)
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
        return solve_feasible(build_constraints(m, self.ref, 0.002, 0.001), self.ref.ratings) is not None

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
        """Simulated human review: the smallest documented relaxation that restores feasibility.

        In production this is a ticket that needs client sign-off; here it is applied
        automatically after the escalation SLA so that infeasible windows are bounded.
        """
        old = b.mandate
        new = amend_for_feasibility(old, self.ref, self.cfg.compliance_buffer)
        if new is None:
            self._log(t, "MANDATE_AMENDMENT_FAILED", old.client_id)
            return
        b.mandate = new
        b.amendments += 1
        b.consecutive_escalations = 0
        self._log(t, "MANDATE_AMENDED", old.client_id, actor="review_desk(simulated)",
                           single_name_cap=[old.max_single_weight, new.max_single_weight],
                           class_bands={c.value: [list(old.class_bands[c]), list(new.class_bands[c])]
                                        for c in new.class_bands if old.class_bands[c] != new.class_bands[c]})

    def _var_q(self, fc) -> tuple[float, float]:
        key = round(fc.tail_dof, 6)
        if key not in self._q_cache:
            self._q_cache[key] = (fc.var_multiplier(0.95), fc.var_multiplier(0.99))
        return self._q_cache[key]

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

    # -------------------------------------------------------------- main loop
    def run(self) -> RunResult:
        threads = self.cfg.desk_threads
        pool = ThreadPoolExecutor(threads, thread_name_prefix="desk") if threads > 1 else None
        try:
            return self._run(pool)
        finally:
            if pool is not None:
                pool.shutdown()

    def _run(self, pool: ThreadPoolExecutor | None) -> RunResult:
        t0 = time.perf_counter()
        rf_daily = self.cfg.risk_free_rate / TRADING_DAYS
        for t in range(self.feed.n_days):
            prices = self.feed.advance()
            rate = self.feed.rate()
            if rate is not None:  # real data: today's T-bill yield, never a future one
                rf_daily = rate / TRADING_DAYS
                self.research.rf = self.pm.rf = rate
            flows_frac: dict[str, float] = {}
            changed_clients: set[str] = set()
            ref_changed = False
            for ev in self.scenario.events.get(t, []):
                if isinstance(ev, RatingChange):
                    self.ref.set_rating(ev.ticker, ev.rating)
                    ref_changed = True
                    self._log(t, "RATING_CHANGE", None, ticker=ev.ticker, rating=ev.rating)
                elif isinstance(ev, Restriction):
                    self.ref.set_restricted(ev.ticker, ev.restricted)
                    ref_changed = True
                    self._log(t, "RESTRICTION", None, ticker=ev.ticker, restricted=ev.restricted)
                elif isinstance(ev, ProfileChange):
                    changed_clients.add(ev.client_id)
                    for b in self.books:
                        if b.spec.client_id == ev.client_id:
                            b.mandate = self._new_mandate(t, b.mandate, ev.profile)
                elif isinstance(ev, CashFlow):
                    flows_frac[ev.client_id] = flows_frac.get(ev.client_id, 0.0) + ev.fraction
            regime_flip = self.risk.update_market(self.feed.history())
            if regime_flip:
                self._log(t, "REGIME", None, stressed=self.risk.market_stressed)
            fc = self.research.forecast(self.feed.history())
            day = _Day(t, prices, rf_daily, flows_frac, frozenset(changed_clients), ref_changed,
                       regime_flip, fc, self._var_q(fc))
            # Client desks work concurrently: each touches only its own account and journal.
            if pool is None:
                for b in self.books:
                    self._desk(b, day)
            else:
                list(pool.map(lambda b, d=day: self._desk(b, d), self.books))
            # Commit the desks' journals in a fixed order, so the ledger is identical
            # whatever order the threads finished in.
            for b in self.books:
                for entry in b.journal:
                    self.ledger.append(entry[0], entry[1], entry[2], **entry[3])
                b.journal.clear()

        elapsed = time.perf_counter() - t0
        stats = self._stats(elapsed)
        # Wall-clock time is the only non-deterministic number; keep it out of the hash chain.
        self._log(self.feed.n_days, "RUN_COMPLETE", None,
                           **{k: v for k, v in stats.items()
                              if k not in ("runtime_seconds", "desk_threads") and not k.startswith("decision_latency")})
        return RunResult(self.cfg, self.scenario, self.books, self.ledger, self.rejected, stats,
                         self.ref.tickers, self.market.regimes[self.market.burn_in:])


    def _desk(self, b: ClientBook, day: _Day) -> None:
        """One client's whole trading day: risk, triggers, rebalance, audit, records."""
        self._tl.journal = b.journal
        try:
            self._desk_day(b, day)
        finally:
            self._tl.journal = None

    def _desk_day(self, b: ClientBook, day: _Day) -> None:
        t, prices, rf_daily, fc = day.t, day.prices, day.rf_daily, day.forecast
        flows_frac, changed_clients, ref_changed, regime_flip = (
            day.flows_frac, day.changed_clients, day.ref_changed, day.regime_flip)
        acct = b.account
        if acct.cash > 0:
            acct.cash *= 1 + rf_daily
        if b.bench_cash > 0:
            b.bench_cash *= 1 + rf_daily
        if b.rb_cash > 0:
            b.rb_cash *= 1 + rf_daily
        nav_now = nav(acct.units, acct.cash, prices)
        prev = b.nav_end[-1] if b.nav_end else b.spec.initial_capital
        risk_flip = self.risk.update_client(b.spec.client_id, nav_now / prev - 1 if prev > 0 else 0.0,
                                            b.mandate)
        frac = flows_frac.get(b.spec.client_id, 0.0)
        if b.spec.monthly_withdrawal and (t + b.stagger) % 21 == 0 and t > 0:
            frac -= b.spec.monthly_withdrawal
        flow = max(frac * nav_now, -MAX_WITHDRAWAL_FRACTION * nav_now)

        exceptions = check_state(acct.units, acct.cash, prices, b.mandate, self.ref)
        reasons = []
        if t == 0:
            reasons.append("initial_funding")
        if (t + b.stagger) % self.cfg.rebalance_interval == 0:
            reasons.append("scheduled")
        if flow:
            reasons.append("cash_flow")
        if exceptions:
            reasons.append("passive_exception")
        if b.spec.client_id in changed_clients:
            reasons.append("mandate_change")
        if ref_changed:
            reasons.append("reference_change")
        if (risk_flip or regime_flip) and self.cfg.use_risk_agent:
            reasons.append("risk_state")
        if b.target is not None and nav_now > 0:
            w, _, _ = portfolio_weights(acct.units, acct.cash, prices)
            if np.abs(w - b.target).max() > self.cfg.drift_threshold:
                reasons.append("drift")
        if reasons:
            t1 = time.perf_counter()
            self._rebalance(t, b, prices, flow, exceptions, reasons, fc)
            b.latency.append(time.perf_counter() - t1)
        eod = check_state(acct.units, acct.cash, prices, b.mandate, self.ref)
        if eod:
            b.breach_days += 1
            if b.escalated_day != t:
                b.silent_breach_days += 1
            self._log(t, "EOD_BREACH", b.spec.client_id, violations=[str(v) for v in eod])
        b.nav_end.append(nav(acct.units, acct.cash, prices))
        # Risk-model calibration: predicted next-day vol of what is held tonight.
        w_eod, _, nav_eod = portfolio_weights(acct.units, acct.cash, prices)
        fc_today = fc
        cov = fc_today.cov
        b.pred_q.append(day.var_q)
        b.pred_mu.append(float((w_eod @ fc_today.mu + (1 - w_eod.sum()) * self.cfg.risk_free_rate)
                               / TRADING_DAYS) if nav_eod > 0 else 0.0)
        b.pred_sigma.append(float(np.sqrt(max(w_eod @ cov @ w_eod, 0.0) / TRADING_DAYS))
                            if nav_eod > 0 else 0.0)
        b.flows.append(flow)
        self._benchmark_step(t, b, prices, flow)
        self._rules_benchmark_step(t, b, prices, frac,
                                   b.spec.client_id in changed_clients or ref_changed)

    def _log(self, day: int, kind: str, client: str | None = None, **data) -> None:
        """Ledger write. Inside a desk it goes to that desk's journal (committed in order later)."""
        journal = getattr(self._tl, "journal", None)
        if journal is None:
            self.ledger.append(day, kind, client, **data)
        else:
            journal.append((day, kind, client, data))

    # -------------------------------------------------------------- rebalance
    def _rebalance(self, t, b: ClientBook, prices, flow, exceptions, reasons, fc) -> None:
        acct, m = b.account, b.mandate
        cid = b.spec.client_id
        w_now, c_now, nav_now = portfolio_weights(acct.units, acct.cash, prices)
        if exceptions and t > 0:
            b.cures += 1
            self._log(t, "PASSIVE_EXCEPTION", cid, violations=[str(v) for v in exceptions])
        vol_cap = self.risk.vol_budget(cid, m) if self.cfg.use_vol_target else None
        min_trade = max(50.0, 5e-4 * max(nav_now, 0.0))
        for cand in self.pm.candidates(m, fc, w_now, c_now if nav_now > 0 else 1.0, vol_cap):
            for mt in (min_trade, 0.0):
                orders = self.pm.orders_for(cand.weights, cand.cash, acct.units, acct.cash, prices, flow, mt)
                review = self.compliance.review(cid, t, m, acct.units, acct.cash, prices, orders, flow)
                if review.approved is None:
                    self._log(t, "REJECTED", cid, method=cand.method,
                                       violations=[str(v) for v in review.violations])
                    continue
                self._book(t, b, review.approved, prices, cand.method, reasons)
                b.target = cand.weights
                b.consecutive_escalations = 0
                return
        # No candidate passed. Holding is acceptable only if the account is compliant as-is.
        if not exceptions:
            review = self.compliance.review(cid, t, m, acct.units, acct.cash, prices, [], flow)
            if review.approved is not None:
                self._book(t, b, review.approved, prices, "hold", reasons)
                b.consecutive_escalations = 0
                return
        # No compliant portfolio exists today (e.g. the universe left too few eligible
        # instruments). Escalate to a human, and meanwhile move toward compliance:
        # sell what is unsuitable, never buy anything ineligible.
        b.escalations += 1
        b.escalated_day = t
        b.consecutive_escalations += 1
        if b.consecutive_escalations >= self.cfg.escalation_sla_days:
            self._review_desk(t, b)  # takes effect from the next trading day
        self._log(t, "ESCALATION", cid, reasons=reasons,
                           detail="no compliant portfolio exists for this mandate today; "
                                  "routed to human review, remediating toward compliance")
        x = solve_least_violation(m, self.ref)
        if x is not None:
            for f in ((flow, 0.0) if flow else (0.0,)):
                orders = self.pm.orders_for(x[:-1], float(x[-1]), acct.units, acct.cash, prices, f, 0.0)
                review = self.compliance.review(cid, t, m, acct.units, acct.cash, prices, orders, f,
                                                remediation=True)
                if review.approved is None:
                    self._log(t, "REJECTED", cid, method="remediation",
                                       violations=[str(v) for v in review.violations])
                else:
                    self._book(t, b, review.approved, prices, "remediation", reasons)
                    b.target = x[:-1]
                    if flow and not f:
                        b.deferred_flows += 1
                    return
        if flow:
            b.deferred_flows += 1

    def _book(self, t, b: ClientBook, batch, prices, method, reasons) -> None:
        res = self.execution.execute(batch, b.account)
        # Independent post-trade audit (does not reuse compliance's code path).
        elig = self.ref.eligible(b.mandate)
        for o in batch.orders:
            if o.side is Side.BUY and not elig[o.instrument]:
                b.unsuitable_trades += 1
        if np.any(b.account.units < 0) or b.account.cash < 0:
            b.unapproved_bookings += 1
        b.rebalances += 1 if batch.orders else 0
        b.methods[method] = b.methods.get(method, 0) + 1
        b.turnover += res.traded_notional / max(nav(b.account.units, b.account.cash, prices), 1e-9)
        b.costs += res.costs
        b.notional += res.traded_notional
        self._log(t, "EXECUTED", b.spec.client_id, method=method, reasons=reasons,
                           digest=batch.digest, cash_flow=round(batch.cash_flow, 6),
                           orders=[[self.ref.tickers[o.instrument], o.side.value, round(o.units, 8)]
                                   for o in batch.orders],
                           costs=round(res.costs, 6))

    # -------------------------------------------------------------- benchmark
    def _benchmark_step(self, t, b: ClientBook, prices, flow) -> None:
        rebalance = t % 63 == 0 or (b.bench_cash + flow < 0)
        if rebalance:
            orders = self.pm.orders_for(b.bench_policy, b.bench_policy_cash, b.bench_units, b.bench_cash,
                                        prices, flow, 0.0)
            res = apply_batch(b.bench_units, b.bench_cash, prices, orders, flow, self.ref.cost)
            b.bench_units, b.bench_cash = res.units, res.cash
        else:
            b.bench_cash += flow
        if check_state(b.bench_units, b.bench_cash, prices, b.mandate, self.ref):
            b.bench_breach_days += 1
        b.bench_nav.append(nav(b.bench_units, b.bench_cash, prices))

    def _rules_benchmark_step(self, t, b: ClientBook, prices, frac: float, changed: bool) -> None:
        """Rules-based model portfolio: same rules and gate as the agents, no intelligence."""
        m = b.mandate
        nav_now = nav(b.rb_units, b.rb_cash, prices)
        flow = max(frac * nav_now, -MAX_WITHDRAWAL_FRACTION * nav_now)
        exceptions = check_state(b.rb_units, b.rb_cash, prices, m, self.ref)
        applied = 0.0
        if t % 63 == 0 or flow or exceptions or changed:
            policy, policy_cash = self._model_portfolio(m)  # current eligibility
            p = np.append(policy, policy_cash)
            booked = False
            for buf, cbuf in ((self.cfg.compliance_buffer, self.cfg.cash_buffer),
                              (self.cfg.compliance_buffer / 4, self.cfg.cash_buffer / 2),
                              (min(0.002, self.cfg.compliance_buffer / 10), 0.001)):
                x = solve_closest(build_constraints(m, self.ref, buf, cbuf), p)
                if x is None:
                    continue
                orders = self.pm.orders_for(x[:-1], float(x[-1]), b.rb_units, b.rb_cash, prices, flow, 0.0)
                r = self.rb_compliance.review(b.spec.client_id, t, m, b.rb_units, b.rb_cash, prices,
                                              orders, flow)
                if r.approved is not None:
                    b.rb_units, b.rb_cash = r.approved.expected.units, r.approved.expected.cash
                    b.rb_rebalances += 1
                    applied = flow
                    booked = True
                    break
            if not booked and exceptions:
                b.rb_escalation_days += 1
                x = solve_least_violation(m, self.ref)
                if x is not None:
                    orders = self.pm.orders_for(x[:-1], float(x[-1]), b.rb_units, b.rb_cash, prices, 0.0, 0.0)
                    r = self.rb_compliance.review(b.spec.client_id, t, m, b.rb_units, b.rb_cash, prices,
                                                  orders, 0.0, remediation=True)
                    if r.approved is not None:
                        b.rb_units, b.rb_cash = r.approved.expected.units, r.approved.expected.cash
        if check_state(b.rb_units, b.rb_cash, prices, m, self.ref):
            b.rb_breach_days += 1
        b.rb_nav.append(nav(b.rb_units, b.rb_cash, prices))
        b.rb_flows.append(applied)

    # ------------------------------------------------------------------ stats
    def _stats(self, elapsed: float) -> dict:
        books = self.books
        latency = [x for b in books for x in b.latency]
        return {
            "clients": len(books),
            "clients_rejected_at_onboarding": len(self.rejected),
            "trading_days": self.feed.n_days,
            "eod_breach_days": sum(b.breach_days for b in books),
            "silent_breach_days": sum(b.silent_breach_days for b in books),
            "clients_with_infeasible_mandate_days": sum(1 for b in books if b.escalations),
            "unsuitable_trades": sum(b.unsuitable_trades for b in books),
            "unapproved_or_negative_bookings": sum(b.unapproved_bookings for b in books),
            "escalations": sum(b.escalations for b in books),
            "mandate_amendments": sum(b.amendments for b in books),
            "deferred_cash_flows": sum(b.deferred_flows for b in books),
            "passive_exceptions_cured": sum(b.cures for b in books),
            "batches_executed": self.execution.batches,
            "orders_executed": self.execution.fills,
            "compliance_reviews": self.compliance.reviews,
            "compliance_rejections": self.compliance.rejections,
            "duplicate_deliveries_suppressed": self.execution.duplicates_suppressed,
            "traded_notional": float(sum(b.notional for b in books)),
            "transaction_costs": float(sum(b.costs for b in books)),
            "benchmark_eod_breach_days": sum(b.bench_breach_days for b in books),
            "rules_benchmark_eod_breach_days": sum(b.rb_breach_days for b in books),
            "rules_benchmark_escalation_days": sum(b.rb_escalation_days for b in books),
            "runtime_seconds": elapsed,
            "decision_latency_ms_p50": _pct_ms(latency, 50),
            "decision_latency_ms_p99": _pct_ms(latency, 99),
            "decisions": len(latency),
            "desk_threads": self.cfg.desk_threads,
            "ledger_entries": len(self.ledger.entries) + 1,
        }
