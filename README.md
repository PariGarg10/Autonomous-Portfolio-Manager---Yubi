# Autonomous Portfolio Management System (Yubi Challenge, Problem 5)

A multi-agent system that manages **50 client accounts** continuously over a **two-year simulated
horizon (504 trading days)**. Its hard guarantee: **no unsuitable trade is ever booked, and no
mandate breach goes unreported**. Every end-of-day breach must be explained by a same-day
escalation for a mandate that, at that moment, had no compliant portfolio at all.

## Run it (one command)

```bash
make run
```

This builds a pinned image (base image pinned by digest, every wheel pinned by hash), runs the 57-test suite,
then runs all four scenarios on the sample book in `data/clients.json`. Results land in `out/`:

| file | contents |
|---|---|
| `out/report.html` | the report: invariant tiles, growth chart against the benchmark, per-client table |
| `out/summary.json` | machine-readable results for every scenario; `all_invariants_hold` |
| `out/<scenario>/audit_ledger.jsonl` | hash-chained log of every decision, approval, rejection and fill |
| `out/<scenario>/client_metrics.csv` | per-client return, volatility, Sharpe, drawdown, turnover, breaches |

Total time is about 2 minutes on 4 cores (about 20s build, 80s tests, 13s for the simulations). The exit code is non-zero if any invariant fails.

Without Docker (Python 3.12 or 3.13):

```bash
make local-install
```

```bash
make local-run
```

Other entry points:

```bash
docker run --rm apms:latest python -m apms run --scenario random --seed 7          # out-of-sample events
```

```bash
docker run --rm -v "$PWD/my:/my" apms:latest python -m apms run --clients /my/clients.json --universe /my/universe.json --prices /my/prices.csv
```

```bash
make bench                                                                        # 10 unseen seeds x 4 scenarios
```

```bash
docker run --rm -v "$PWD/out:/app/out" apms:latest python -m apms verify-ledger out/adversarial/audit_ledger.jsonl
```

`--clients`, `--universe` and `--prices` accept your own data. The formats are those of `data/clients.json`
(a mandate may be shorthand: `{"risk_profile": 3, "excluded_sectors": ["tobacco"]}`), `data/universe.json`, and
a price CSV with one column per ticker (the leading rows are history visible to the agents).

## Architecture and execution flow

```
             ┌──────────────┐   prices (no lookahead)  ┌───────────────┐
             │ MarketFeed   ├─────────────────────────►│ ResearchAgent │ mu, Sigma (Ledoit-Wolf + EWMA)
             └──────┬───────┘                          └──────┬────────┘
                    │ regime                                  │
             ┌──────▼───────┐ vol budget per client   ┌──────▼──────────────┐
             │  RiskAgent   ├────────────────────────►│ PortfolioManager    │ candidate targets
             └──────────────┘                         │ (SLSQP / LP)        │ + order generation
                                                      └──────┬──────────────┘
 events: downgrades, sanctions,                              │ proposed batch
 profile changes, cash flows                          ┌──────▼──────────────┐
                    │                                 │ ComplianceAgent     │ simulates the post-trade
                    └────────────────────────────────►│ (sole authority)    │ state with the same pure function,
                                                      └──────┬──────────────┘ signs it (HMAC) or rejects it
                                                             │ ApprovedBatch
                                                      ┌──────▼──────────────┐
                                                      │ ExecutionAgent      │ verifies signature, digest and
                                                      └──────┬──────────────┘ state; books at the close
                                                             │
                                              end-of-day independent re-audit -> AuditLedger (hash chain)
```

The daily cycle is in `src/apms/orchestrator.py`:

1. **Market:** today's closes are revealed. `MarketFeed` raises `LookaheadError` on any request for future data.
2. **Events:** rating changes, sanctions-list changes and client profile changes are applied. A profile change is checked for feasibility like an onboarding, and a personal override that makes it infeasible is relaxed, with an audit entry.
3. **Risk:** RiskAgent flags a stressed regime (21-day realised vol more than 1.6× its 1-year level) and per-client drawdowns beyond tolerance. Each flag cuts the client's vol budget.
4. **Triggers:** a client is rebalanced if any of these applies: scheduled review (every 21 days, staggered across clients), cash flow, a passive exception (price drift or an event broke a limit), drift above 5% from target, a risk-state flip, or a mandate or reference-data change.
5. **Rebalance:** the PM yields candidates best first: mean-variance, then min-variance, then a feasible LP point, each repeated with thinner safety buffers. The first candidate whose simulated post-trade state Compliance approves is executed. Trades book at the close, so the approved state is exactly the end-of-day state.
6. **No compliant portfolio exists:** the case is **escalated** and the account is *remediated*. Compliance approves a batch only if it has no unsuitable buys and strictly reduces the breach, measured suitability first, then limits. After 5 escalated days a simulated review desk applies the smallest documented mandate amendment. It never relaxes suitability.
7. **End of day:** an independent compliance re-audit of every account. An unexplained violation counts as a *silent breach* and fails the run.

### Mandate rules (`agents/compliance.py`)

Holdings: no instrument rated above the client's maximum; nothing on the restricted list; no excluded sector
(ESG); single-instrument cap; per-class bands (cash, fixed income, equity, alternatives); minimum liquidity reserve;
NAV-weighted risk-score ceiling; no shorts; no negative cash. Trades: no buys of ineligible instruments; no
oversells; no wash or duplicate orders; quantities must be finite and positive.

### Scenarios (`scenarios.py`)

| scenario | what it does |
|---|---|
| `baseline` | regime-switching fat-tailed factor market, routine deposits and withdrawals |
| `crash` | plus a forced 3-month stress regime and a second shock |
| `adversarial` | plus fallen-angel downgrades, sanctions on EM debt and equity, forced profile downgrades for 10 clients, a 40% withdrawal run for 15 clients, a 150% deposit flood for 10, and single-name jumps (−35%, +45%, +30%) |
| `random` | every event type drawn at random from the seed, for out-of-sample generalisation |

## Layout

```
src/apms/
  domain.py          instruments, Mandate (IPS), orders, violations
  universe.py        20-instrument default universe and mutable reference data (ratings, sanctions)
  market.py          regime-switching simulator, CSV loader, no-lookahead feed
  clients.py         profile templates, client generation and IO, rebase and amendment
  transition.py      the single pure state-transition function (shared by Compliance and Execution)
  optim.py           mandate -> linear constraints; SLSQP / HiGHS solvers; least-violation LP
  agents/            research, risk, portfolio_manager, compliance, execution
  orchestrator.py    daily loop, escalation and review desk, static benchmark
  ledger.py          hash-chained audit ledger
  metrics.py, runner.py, report.py, cli.py, bench.py
tests/               unit, property-based (Hypothesis), edge-case and end-to-end invariant tests
data/                sample evaluation book (50 clients), universe, prices
```
