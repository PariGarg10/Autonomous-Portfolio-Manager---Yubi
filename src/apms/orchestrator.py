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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .agents.compliance import ComplianceAgent, check_state, portfolio_weights
from .agents.execution import Account, ExecutionAgent, VerifierRejection
from .agents.portfolio_manager import PortfolioManagerAgent
from .agents.research import Forecast, ResearchAgent
from .agents.risk import RiskAgent
from .benchmarks import BenchmarkBooks
from .clients import ClientSpec
from .config import MAX_WITHDRAWAL_FRACTION, SimConfig
from .domain import Mandate, Side
from .explain import holdings_snapshot, order_reasons
from .ledger import AuditLedger
from .mandate_desk import MandateDesk
from .market import TRADING_DAYS, MarketFeed, MarketPath
from .optim import build_constraints, solve_closest, solve_least_violation
from .scenarios import CashFlow, ProfileChange, RatingChange, Restriction, Scenario
from .transition import nav, settle_due, settled_cash
from .universe import ReferenceData
from .verifier import IndependentVerifier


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
    impact: np.ndarray | None  # market-impact coefficients today (None = frictionless execution)
    halted: str | None = None  # why no trading is allowed today (stale prices, no forecast), else None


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
    capacity: np.ndarray | None = None  # USD this account may trade per instrument per day
    impact_costs: float = 0.0
    participation_breaches: int = 0  # independent audit: an order above the allowance (must be 0)
    liquidity_escalations: int = 0  # breach days where a compliant portfolio exists but is out of reach today
    unpaid_flow: float = 0.0  # client cash flow not yet paid (instalments), carried to the next day
    instalment_days: int = 0  # days a withdrawal was paid only in part
    journal: list[tuple] = field(default_factory=list)  # this desk's ledger entries for today
    breach_days: int = 0
    silent_breach_days: int = 0  # breach without a same-day escalation (must be 0)
    escalated_day: int = -1
    consecutive_escalations: int = 0
    max_mandate_streak: int = 0  # longest run of consecutive mandate-escalation days (must be <= SLA)
    agent_failures: int = 0  # days this desk's decision chain raised (fail closed: nothing booked)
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
    rb_pending: dict[int, float] = field(default_factory=dict)
    rb_unpaid: float = 0.0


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


class Orchestrator(MandateDesk, BenchmarkBooks):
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
        # Post-trade suitability audit with the verifier's own rules (not ref.eligible, which Compliance uses).
        self.auditor = IndependentVerifier(ref)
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
        self._last_fc: Forecast | None = None  # last valid forecast (used if Research fails)
        self._prev_prices: np.ndarray | None = None
        self.system_failures: dict[str, int] = {}  # firm-level agent failures, by agent
        self._onboard(clients)

    # ------------------------------------------------------------------ setup
    def _var_q(self, fc) -> tuple[float, float]:
        key = round(fc.tail_dof, 6)
        if key not in self._q_cache:
            self._q_cache[key] = (fc.var_multiplier(0.95), fc.var_multiplier(0.99))
        return self._q_cache[key]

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
            applied_events: set = set()
            for ev in self.scenario.events.get(t, []):
                if ev in applied_events:  # the same event delivered twice: apply it once
                    self._log(t, "DUPLICATE_EVENT_IGNORED", getattr(ev, "client_id", None),
                              event=type(ev).__name__, detail=repr(ev))
                    continue
                applied_events.add(ev)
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
            halted = None
            # A price row identical to yesterday's for every instrument is a stuck feed, not a
            # market: no trading on prices that cannot be trusted (fail closed) until it refreshes.
            if self._prev_prices is not None and np.array_equal(prices, self._prev_prices):
                halted = "stale_prices"
                self._log(t, "PRICE_FEED_STALE", None)
            self._prev_prices = prices.copy()
            try:
                regime_flip = self.risk.update_market(self.feed.history())
            except Exception as e:  # keep yesterday's market risk state
                regime_flip = False
                self._agent_failed(t, "risk", e)
            if regime_flip:
                self._log(t, "REGIME", None, stressed=self.risk.market_stressed)
            try:
                fc = self.research.forecast(self.feed.history())
                self._last_fc = fc
            except Exception as e:  # trade on the last valid forecast; none yet -> no trading today
                self._agent_failed(t, "research", e)
                if self._last_fc is None:
                    halted = halted or "no_forecast"
                    fc = self._fallback_forecast()
                else:
                    fc = self._last_fc
            day = _Day(t, prices, rf_daily, flows_frac, frozenset(changed_clients), ref_changed,
                       regime_flip, fc, self._var_q(fc), self._impact_today(), halted)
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


    def _agent_failed(self, t: int, agent: str, err: Exception, client: str | None = None) -> None:
        """Record an agent failure. Only the exception type goes in the ledger (deterministic)."""
        if client is None:
            self.system_failures[agent] = self.system_failures.get(agent, 0) + 1
        self._log(t, "AGENT_FAILURE", client, agent=agent, error=type(err).__name__)

    def _fallback_forecast(self) -> Forecast:
        """Placeholder forecast for a day with no valid forecast at all; never traded on."""
        n = self.ref.n
        return Forecast(np.zeros(n), np.eye(n) * 1e-4, 30.0)

    def _impact_today(self) -> np.ndarray | None:
        """Square-root impact coefficient Y * sigma_daily / sqrt(ADV), from the last 21 closes."""
        if not self.cfg.realistic_execution:
            return None
        h = self.feed.history()[-22:]
        sigma = np.std(h[1:] / h[:-1] - 1, axis=0, ddof=1)
        return self.cfg.impact_y * sigma / np.sqrt(self.ref.adv)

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
        real = self.cfg.realistic_execution
        if real:  # yesterday's trades settle this morning; only settled cash earns interest
            acct.pending = settle_due(acct.pending, t)
            b.rb_pending = settle_due(b.rb_pending, t)
        s_cash = settled_cash(acct.cash, acct.pending) if real else acct.cash
        if s_cash > 0:
            acct.cash += s_cash * rf_daily
        if b.bench_cash > 0:
            b.bench_cash *= 1 + rf_daily
        s_rb = settled_cash(b.rb_cash, b.rb_pending) if real else b.rb_cash
        if s_rb > 0:
            b.rb_cash += s_rb * rf_daily
        nav_now = nav(acct.units, acct.cash, prices)
        prev = b.nav_end[-1] if b.nav_end else b.spec.initial_capital
        risk_flip = self.risk.update_client(b.spec.client_id, nav_now / prev - 1 if prev > 0 else 0.0,
                                            b.mandate)
        frac = flows_frac.get(b.spec.client_id, 0.0)
        if b.spec.monthly_withdrawal and (t + b.stagger) % 21 == 0 and t > 0:
            frac -= b.spec.monthly_withdrawal
        bench_flow = max(frac * nav_now, -MAX_WITHDRAWAL_FRACTION * nav_now)
        requested = frac * nav_now + b.unpaid_flow  # today's flow plus any unpaid instalment
        flow = max(requested, -MAX_WITHDRAWAL_FRACTION * nav_now)
        pending = acct.pending if real else None
        deposit = 0.0
        if real and flow > 0:
            # A deposit is credited when it arrives; it is never refused or delayed. If it
            # pushes cash above the mandate's band, that is a passive exception (caused by
            # the client), cured below as fast as liquidity allows, like a price move.
            self.execution.credit(acct, flow)
            self._log(t, "DEPOSIT", b.spec.client_id, amount=round(flow, 2))
            deposit, requested, flow = flow, 0.0, 0.0

        exceptions = check_state(acct.units, acct.cash, prices, b.mandate, self.ref, pending)
        reasons = []
        if t == 0:
            reasons.append("initial_funding")
        if (t + b.stagger) % self.cfg.rebalance_interval == 0:
            reasons.append("scheduled")
        if flow or deposit:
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
        applied = 0.0
        if reasons and day.halted:
            # Trading halted firm-wide today (e.g. a stuck price feed): nothing is traded, a
            # withdrawal is carried to the next day, and an account already in breach is
            # escalated to a human instead of being traded on untrustworthy inputs.
            if exceptions:
                self._escalate_without_trading(t, b, day.halted, reasons)
        elif reasons:
            t1 = time.perf_counter()
            try:
                applied = self._rebalance(t, b, prices, flow, exceptions, reasons, fc, day.impact)
            except Exception as e:
                # Any agent in this desk's chain failed (PM, optimiser, Compliance, Execution).
                # Fail closed: nothing more is booked for this client today; if the account is
                # in breach a human is told the same day. Other clients are unaffected.
                b.agent_failures += 1
                self._agent_failed(t, "desk", e, b.spec.client_id)
                if check_state(acct.units, acct.cash, prices, b.mandate, self.ref,
                               acct.pending if real else None):
                    self._escalate_without_trading(t, b, "system_failure", reasons)
            b.latency.append(time.perf_counter() - t1)
        b.unpaid_flow = requested - applied
        if abs(b.unpaid_flow) < 0.01:
            b.unpaid_flow = 0.0
        elif applied != requested:
            b.deferred_flows += 1
            if requested < 0 and applied < 0:
                b.instalment_days += 1
            self._log(t, "CASH_FLOW_DEFERRED", b.spec.client_id, requested=round(requested, 2),
                      paid=round(applied, 2), carried=round(b.unpaid_flow, 2))
        eod = check_state(acct.units, acct.cash, prices, b.mandate, self.ref, pending and acct.pending)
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
        b.flows.append(applied + deposit)
        self._benchmark_step(t, b, prices, bench_flow, day.impact)
        self._rules_benchmark_step(t, b, prices, frac,
                                   b.spec.client_id in changed_clients or ref_changed, day.impact)

    def _log(self, day: int, kind: str, client: str | None = None, **data) -> None:
        """Ledger write. Inside a desk it goes to that desk's journal (committed in order later)."""
        journal = getattr(self._tl, "journal", None)
        if journal is None:
            self.ledger.append(day, kind, client, **data)
        else:
            journal.append((day, kind, client, data))

    # -------------------------------------------------------------- rebalance
    def _escalate_without_trading(self, t: int, b: ClientBook, cause: str, reasons: list[str]) -> None:
        """A breach that cannot be worked on today for an operational reason (not the mandate)."""
        b.escalations += 1
        b.escalated_day = t
        self._log(t, "ESCALATION", b.spec.client_id, cause=cause, reasons=reasons,
                  detail="no trading today for an operational reason; routed to a human")

    def _flow_attempts(self, flow: float) -> tuple[float, ...]:
        """A withdrawal that cannot be funded today is paid in instalments (realistic mode):
        the largest of 1, 1/2, 1/4 ... 1/64 of it that can be funded within today's
        participation limits while the rest of the account stays compliant."""
        if flow < 0 and self.cfg.realistic_execution:
            return tuple(flow / 2 ** k for k in range(7))
        return (flow,)

    def _box(self, units, prices, nav_after: float, cap: np.ndarray | None):
        """Weights each instrument can reach today within its participation allowance."""
        if cap is None or nav_after <= 0:
            return None
        value = units * prices
        room = 0.98 * cap  # a little inside the allowance, so rounding never crosses it
        return np.maximum(value - room, 0.0) / nav_after, (value + room) / nav_after

    def _rebalance(self, t, b: ClientBook, prices, flow, exceptions, reasons, fc, impact) -> float:
        """Rebalance one account. Returns the client cash flow actually paid today."""
        acct, m = b.account, b.mandate
        cid = b.spec.client_id
        real = self.cfg.realistic_execution
        cap = b.capacity if real else None
        w_now, c_now, nav_now = portfolio_weights(acct.units, acct.cash, prices)
        if exceptions and t > 0:
            b.cures += 1
            self._log(t, "PASSIVE_EXCEPTION", cid, violations=[str(v) for v in exceptions])
        vol_cap = self.risk.vol_budget(cid, m) if self.cfg.use_vol_target else None
        min_trade = max(50.0, 5e-4 * max(nav_now, 0.0))

        def review(orders, f, remediation=False):
            return self.compliance.review(cid, t, m, acct.units, acct.cash, prices, orders, f, remediation,
                                          impact=impact, capacity=cap, pending=acct.pending if real else None)

        for f in self._flow_attempts(flow):
            box = self._box(acct.units, prices, nav_now + f, cap)
            for cand in self.pm.candidates(m, fc, w_now, c_now if nav_now > 0 else 1.0, vol_cap, box):
                for mt in (min_trade, 0.0):
                    orders = self.pm.orders_for(cand.weights, cand.cash, acct.units, acct.cash, prices, f, mt,
                                                cap, impact)
                    r = review(orders, f)
                    if r.approved is None:
                        self._log(t, "REJECTED", cid, method=cand.method,
                                  violations=[str(v) for v in r.violations])
                        continue
                    if not self._book(t, b, r.approved, prices, cand.method, reasons, cap):
                        return 0.0
                    b.target = cand.weights
                    b.consecutive_escalations = 0
                    return f
        # No candidate passed. Holding is acceptable only if the account is compliant as-is
        # (paying what of the flow it can; the rest is carried to tomorrow).
        if not exceptions:
            for f in self._flow_attempts(flow) + ((0.0,) if flow else ()):
                r = review([], f)
                if r.approved is not None:
                    if not self._book(t, b, r.approved, prices, "hold", reasons, cap):
                        return 0.0
                    b.consecutive_escalations = 0
                    return f
        # The account is in breach and no compliant target can be booked today. Two causes:
        # * mandate: no compliant portfolio exists at all (e.g. too few eligible instruments)
        #   -> human review; after the SLA the review desk amends the mandate;
        # * liquidity: a compliant portfolio exists but cannot be reached within today's
        #   participation allowance -> keep selling down at the allowed pace (a cure period);
        #   the mandate is fine, so this does not count towards the amendment SLA.
        cause = "liquidity" if real and self._feasible(m) else "mandate"
        b.escalations += 1
        b.escalated_day = t
        if cause == "mandate":
            b.consecutive_escalations += 1
            b.max_mandate_streak = max(b.max_mandate_streak, b.consecutive_escalations)
            if b.consecutive_escalations >= self.cfg.escalation_sla_days:
                self._review_desk(t, b)  # takes effect from the next trading day
            detail = ("no compliant portfolio exists for this mandate today; "
                      "routed to human review, remediating toward compliance")
            conflicts = self._diagnose(m).to_json()
            x = solve_least_violation(m, self.ref)
        else:
            conflicts = []
            b.liquidity_escalations += 1
            detail = ("a compliant portfolio exists but is beyond today's participation limit; "
                      "remediating at the maximum allowed pace")
            x = solve_closest(build_constraints(m, self.ref, 0.002, 0.001), np.append(w_now, c_now))
        self._log(t, "ESCALATION", cid, cause=cause, reasons=reasons, detail=detail,
                  **({"conflicts": conflicts} if cause == "mandate" else {}))
        if x is not None:
            for f in self._flow_attempts(flow) + ((0.0,) if flow else ()):
                orders = self.pm.orders_for(x[:-1], float(x[-1]), acct.units, acct.cash, prices, f, 0.0,
                                            cap, impact)
                r = review(orders, f, remediation=True)
                if r.approved is None:
                    self._log(t, "REJECTED", cid, method="remediation",
                              violations=[str(v) for v in r.violations])
                else:
                    why = reasons + (["liquidity_cure"] if cause == "liquidity" else [])
                    if not self._book(t, b, r.approved, prices, "remediation", why, cap):
                        return 0.0
                    b.target = x[:-1]
                    return f
        return 0.0

    def _book(self, t, b: ClientBook, batch, prices, method, reasons, cap=None) -> bool:
        """Book an approved batch. Returns False (nothing booked) if Execution's independent
        verifier refuses it: the system fails closed and the refusal fails the run's gate."""
        pre_units, pre_cash = b.account.units.copy(), b.account.cash
        pre_violations = check_state(pre_units, pre_cash, prices, b.mandate, self.ref)
        try:
            res = self.execution.execute(batch, b.account, b.mandate, cap)
        except VerifierRejection as e:
            self._log(t, "VERIFIER_REJECT", b.spec.client_id, method=method, digest=batch.digest,
                      disagreement=e.result.disagreement, findings=[str(f) for f in e.result.hard])
            return False
        # Independent post-trade audit: suitability by the verifier's rules, not Compliance's code path.
        for o in batch.orders:
            if o.side is Side.BUY and self.auditor.may_hold(o.instrument, b.mandate) is not None:
                b.unsuitable_trades += 1
            if cap is not None and o.units * prices[o.instrument] > cap[o.instrument] * (1 + 1e-9) + 1e-6:
                b.participation_breaches += 1
        if np.any(b.account.units < 0) or b.account.cash < 0:
            b.unapproved_bookings += 1
        b.rebalances += 1 if batch.orders else 0
        b.methods[method] = b.methods.get(method, 0) + 1
        b.turnover += res.traded_notional / max(nav(b.account.units, b.account.cash, prices), 1e-9)
        b.costs += res.costs
        b.impact_costs += res.impact_costs
        b.notional += res.traded_notional
        self._log(t, "EXECUTED", b.spec.client_id, method=method, reasons=reasons,
                  digest=batch.digest, cash_flow=round(batch.cash_flow, 6),
                  orders=[[self.ref.tickers[o.instrument], o.side.value, round(o.units, 8)]
                          for o in batch.orders],
                  costs=round(res.costs, 6), impact_costs=round(res.impact_costs, 6),
                  order_reasons=order_reasons(batch.orders, pre_units, pre_cash, res.units, res.cash, prices,
                                              b.mandate, self.ref, reasons, pre_violations, batch.cash_flow),
                  holdings_after=holdings_snapshot(res.units, res.cash, prices, self.ref))
        return True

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
            "max_escalation_streak": max((b.max_mandate_streak for b in books), default=0),
            "escalation_sla_days": self.cfg.escalation_sla_days,
            "mandate_amendments": sum(b.amendments for b in books),
            "deferred_cash_flows": sum(b.deferred_flows for b in books),
            "passive_exceptions_cured": sum(b.cures for b in books),
            "batches_executed": self.execution.batches,
            "orders_executed": self.execution.fills,
            "compliance_reviews": self.compliance.reviews,
            "compliance_rejections": self.compliance.rejections,
            "duplicate_deliveries_suppressed": self.execution.duplicates_suppressed,
            "verifier_checks": self.execution.batches + self.execution.verifier_rejections,
            "verifier_rejections": self.execution.verifier_rejections,
            "verifier_disagreements": self.execution.verifier_disagreements,
            "agent_failures": sum(b.agent_failures for b in books) + sum(self.system_failures.values()),
            "participation_breaches": sum(b.participation_breaches for b in books),
            "liquidity_escalation_days": sum(b.liquidity_escalations for b in books),
            "withdrawal_instalment_days": sum(b.instalment_days for b in books),
            "unpaid_client_flows_at_end": float(sum(b.unpaid_flow for b in books)),
            "impact_costs": float(sum(b.impact_costs for b in books)),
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
