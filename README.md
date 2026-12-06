# Autonomous Portfolio Management System (Yubi Challenge, Problem 5)

A multi-agent system that manages **50 client accounts** continuously over a **two-year simulated
horizon (504 trading days)**. Its hard guarantee: **no unsuitable trade is ever booked, and no
mandate breach goes unreported**. Every end-of-day breach must be explained by a same-day
escalation for a mandate that, at that moment, had no compliant portfolio at all.

[![ci](https://github.com/PariGarg10/Autonomous-Portfolio-Manager---Yubi/actions/workflows/ci.yml/badge.svg)](https://github.com/PariGarg10/Autonomous-Portfolio-Manager---Yubi/actions/workflows/ci.yml)

Headline numbers, with the command that reproduces each, are in **[RESULTS.md](RESULTS.md)**.

## Run it (one command)

Linux / macOS:

```bash
./run.sh
```

Windows (PowerShell):

```powershell
.\run.ps1
```

With `make` installed, `make run` does the same thing. Each script builds the image and runs it; if Docker is missing or its daemon is not running, it creates a hash-pinned `.venv` and runs there instead.

This builds a pinned image (base image pinned by digest, every wheel pinned by hash), then runs all four scenarios on the sample book in `data/clients.json`. Results land in `out/`:

| file | contents |
|---|---|
| `out/report.html` | the report: invariant tiles, growth chart against both benchmarks, risk-model calibration chart and table, per-client table |
| `out/summary.json` | machine-readable results for every scenario; `all_invariants_hold` |
| `out/<scenario>/audit_ledger.jsonl` | hash-chained log of every decision, approval, rejection and fill |
| `out/<scenario>/client_metrics.csv` | per-client return, volatility, Sharpe, drawdown, turnover, breaches |

Total time is under a minute on 4 cores (about 20s build, about 25s for the simulations). The exit code is non-zero if any invariant fails.

Run the 152-test suite (unit, property-based, edge-case, concurrency, fault-injection, verifier, execution-realism, analytics and end-to-end invariant tests; about 6 minutes; 96% line coverage) with:

```bash
make test
```

CI (`.github/workflows/ci.yml`) runs `ruff`, the tests with a coverage floor of 90%, the one-command run, and the Docker build and run under a 180-second timeout on every push.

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
make real                                                                         # real ETF prices, 2020-21 and 2022-23
```

```bash
make ablation                                                                     # switch off one agent at a time
```

```bash
make scale                                                                        # 50 vs 500 clients, 1 vs 4 processes
```

```bash
docker run --rm -v "$PWD/out:/app/out" apms:latest python -m apms verify-ledger out/adversarial/audit_ledger.jsonl
```

To run on your own clients, instruments or prices, see **[Run on your own data](#run-on-your-own-data)** below.

## Run on your own data

Nothing is tied to the sample files. Three flags replace them; anything you leave out uses the default.

| flag | what | format | example |
|---|---|---|---|
| `--clients` | client accounts and mandates | JSON list | `data/clients.json` (full), `data/examples/clients_minimal.json` (short form) |
| `--universe` | the investable instruments | JSON list | `data/universe.json` |
| `--prices` | daily closing prices | CSV | `data/prices.csv` (simulated), `data/real/prices.csv` (real ETFs) |
| `--seed` | a different simulated market and event schedule (no files needed) | integer | `--seed 7` |
| `--days` | length of the simulated window | integer | `--days 300` |

### 1. Put your files in a folder

**Clients.** A full mandate (every limit spelled out, as in `data/clients.json`) or the short form: a risk profile from 1 (conservative) to 5 (aggressive), with optional sector exclusions. The rest of the mandate comes from the profile.

```json
[
  {"client_id": "A1", "initial_capital": 1000000, "mandate": {"risk_profile": 2}},
  {"client_id": "A2", "initial_capital": 250000, "monthly_withdrawal": 0.005,
   "mandate": {"risk_profile": 4, "excluded_sectors": ["tobacco", "defense"]}}
]
```

**Instruments.** One object per instrument, with any tickers:
- `asset_class` is `fixed_income`, `equity` or `alternative`;
- `risk_rating` is from 1 to 5;
- `factor_betas` and `idio_vol` drive the simulated market only;
- `cost_bps`, `adv_usd` (average daily traded value) and `settle_days` drive costs, liquidity limits and settlement.

```json
{"ticker": "GOVT_S", "name": "Short Govt Bond Fund", "asset_class": "fixed_income", "sector": "government",
 "risk_rating": 1, "factor_betas": [0.0, 0.3, 0.0, 0.0], "idio_vol": 0.005, "cost_bps": 2,
 "adv_usd": 300000000.0, "settle_days": 1}
```

**Prices.** CSV with a header of `date` (or `day`), then one column per ticker, plus an optional `RF` column (cash rate, annual %).
- The last `--days` rows are traded.
- The rows before them are history the agents may look at; at least 60 are needed. So the file needs at least `--days` + 60 rows.
- Prices must be positive; extra columns are ignored.
- Without `--prices`, prices are simulated for your instruments from `--seed`.

### 2. Run

Docker (Linux / macOS); the folder `my/` holds your files:

```bash
docker build -t apms:latest .
```

```bash
docker run --rm -v "$PWD/my:/my" -v "$PWD/out:/app/out" apms:latest python -m apms run-all --clients /my/clients.json --universe /my/universe.json --prices /my/prices.csv --days 300 --out out
```

Docker (Windows PowerShell):

```powershell
docker run --rm -v "${PWD}\my:/my" -v "${PWD}\out:/app/out" apms:latest python -m apms run-all --clients /my/clients.json --universe /my/universe.json --prices /my/prices.csv --days 300 --out out
```

Without Docker (after `.\run.ps1` or `make local-install` has created `.venv`), Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"; $env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"
```

```powershell
.\.venv\Scripts\python -m apms run-all --clients my\clients.json --universe my\universe.json --prices my\prices.csv --days 300 --out out_my
```

Linux / macOS:

```bash
PYTHONPATH=src .venv/bin/python -m apms run-all --clients my/clients.json --universe my/universe.json --prices my/prices.csv --days 300 --out out_my
```

Use `run --scenario adversarial` instead of `run-all` for one scenario.

### 3. Read the result

- **The console:** one `PASS` or `FAIL` line per scenario, and the exit code is non-zero on any failure.
- **The report:** `report.html` in the output folder.
- **To check the audit trail:**
  ```bash
  python -m apms verify-ledger out_my/adversarial/audit_ledger.jsonl
  ```
- **To explain one client-day:**
  ```bash
  python -m apms explain --ledger out_my/adversarial/audit_ledger.jsonl --client A1 --day 120
  ```

### No data at hand? Make some

```bash
python -m apms generate-data --out my --seed 991 --days 300
```

This writes a fresh `my/clients.json`, `my/universe.json` and `my/prices.csv` (300 traded days plus 252 history rows) that the system has never seen. Edit them freely: drop clients, change profiles, rename tickers (rename the price column too), remove instruments.

### What happens with unusual data

- **Any tickers, any number of instruments.** The `adversarial` scenario aims each stress event at a role, not a name:
  - the riskiest investment-grade bond is downgraded;
  - the riskiest bond overall is downgraded to junk;
  - emerging-market instruments are sanctioned;
  - an equity crashes, and a commodity-linked asset jumps.

  Each role is filled from asset class, sector and rating. An event no instrument can play is skipped.
- **A mandate nothing can satisfy** (for example, an equity floor while every equity sector is excluded) is rejected at onboarding, with the conflicting limits named in the ledger (`ONBOARDING_REJECTED`). The other clients run normally.
- **A bad file** (missing, invalid JSON, a risk profile outside 1–5, a ticker with no price column, non-positive prices, too little history) stops the run before anything is booked, with one line and exit code 2. For example:
  `input error: client A1: risk_profile must be one of [1, 2, 3, 4, 5], got 9`
- **Tests:** `tests/test_own_data.py` covers a renamed universe, an equity-only universe and malformed files. Results on our own unseen datasets are in [RESULTS.md §11](RESULTS.md).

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
                                                      │  + Independent      │ state; the separately written
                                                      │    Verifier         │ verifier re-derives the trade and
                                                      └──────┬──────────────┘ refuses it on any HARD finding;
                                                             │                books at the close
                                              end-of-day independent re-audit -> AuditLedger (hash chain)
```

No single agent can both decide and execute: the PM proposes but cannot approve, Compliance approves
but cannot book, Execution books only what Compliance signed *and* its own verifier re-derives.

The daily cycle is in `src/apms/orchestrator.py`:

1. **Market:** today's closes are revealed. `MarketFeed` raises `LookaheadError` on any request for future data.
2. **Events:** rating changes, sanctions-list changes and client profile changes are applied. A profile change is checked for feasibility like an onboarding, and a personal override that makes it infeasible is relaxed, with an audit entry.
3. **Risk:** RiskAgent flags a stressed regime (21-day realised vol more than 1.6× its 1-year level) and per-client drawdowns beyond tolerance. Each flag cuts the client's vol budget.
4. **Triggers:** a client is rebalanced if any of these applies: scheduled review (every 21 days, staggered across clients), cash flow, a passive exception (price drift or an event broke a limit), drift above 5% from target, a risk-state flip, or a mandate or reference-data change.
5. **Rebalance:** the PM yields candidates best first: mean-variance, then min-variance, then a feasible LP point, each repeated with thinner safety buffers. The first candidate whose simulated post-trade state Compliance approves is executed. Trades book at the close, so the approved state is exactly the end-of-day state.
6. **No compliant portfolio exists:** the case is **escalated** with the conflicting limits named (`feasibility.py`, e.g. *fixed-income floor 50% vs only 3 eligible bond funds at a 25% cap → raise the cap 3pp*) and the account is *remediated*. Compliance approves a batch only if it has no unsuitable buys and strictly reduces the breach, measured suitability first, then limits. After 5 escalated days a simulated review desk applies exactly that minimal relaxation. It never relaxes suitability.
7. **End of day:** an independent compliance re-audit of every account. An unexplained violation counts as a *silent breach* and fails the run.

If any agent fails (an exception, NaN output, a stuck price feed), the system **fails closed**: nothing unapproved is booked, an account in breach is escalated the same day, and the failure is in the ledger. See *Fault tolerance* below.

### Mandate rules (`agents/compliance.py`)

Holdings: no instrument rated above the client's maximum; nothing on the restricted list; no excluded sector
(ESG); single-instrument cap; per-class bands (cash, fixed income, equity, alternatives); minimum liquidity reserve;
NAV-weighted risk-score ceiling; no shorts; no negative cash. Trades: no buys of ineligible instruments; no
oversells; no wash or duplicate orders; quantities must be finite and positive.

### Benchmarks

Both run on the same prices, events and cash flows as the agent system:

| benchmark | what it is | what the comparison shows |
|---|---|---|
| **Rules-based model portfolio** (the fair one) | A fixed mix (each asset class at the middle of its band, split equally across eligible instruments), moved to the closest portfolio that obeys every rule, rebalanced quarterly and whenever a rule breaks, every batch through the same compliance gate. | The value added by the Research, Risk and Portfolio Manager agents, since both follow the same rules. |
| **Static portfolio (ignores rules)** | The same mix chosen once at inception, rebalanced quarterly, never checked. | What happens without a compliance layer: 11,000–20,000 breach-days per run. |

Across 10 unseen seeds per scenario (`make bench`), the agents have significantly lower drawdown and volatility than the rules-based portfolio (lower drawdown and volatility in 40 of 40 runs; Wilcoxon p=0.002 in every scenario, with market impact and liquidity limits on), better returns in crash and adversarial scenarios (p<0.05), and a Sharpe ratio that is not significantly different.

Lower risk is partly just holding less risk, so the report also scales the rules-based portfolio with cash to the agents' realised volatility (**risk-matched**). At equal risk, in the crash scenario, the agents still have a lower drawdown (8.4% vs 9.4%) and higher CAGR (13.7% vs 10.7%); 44 of 50 clients have a lower drawdown.

### Quantitative checks

- **Risk-model calibration:** every day the system records each client's ex-ante volatility and a Student-t VaR, then scores them against the next day's return. The std of the standardised return is 0.96–1.04 (1 is perfect), and VaR99 passes the Kupiec test for 50 of 50 clients in every scenario.
- **Ablation** (`make ablation`): the RiskAgent and the vol target each reduce crash drawdown significantly. The momentum signal adds nothing; this is reported, not tuned away.
- **Scale** (`make scale`): 500 clients × 504 days run in 53 s on 4 processes (4.1× faster than one), with results bit-identical to a single process.

### Independent verifier (`verifier.py`)

Compliance and Execution share one transition function, so a bug in it would be a *common-mode* failure that both
agree on. Before every booking, Execution runs a second, separately written implementation (it imports neither
`transition.py` nor `compliance.py`). It re-derives units, cash, fees, impact and settlement, and checks value
conservation and trade validity.
- **HARD findings refuse the booking** and are logged as `VERIFIER_REJECT`. They cover ineligible buys, overselling, negative cash, settlement overdrafts, the participation limit, conservation, and any disagreement with the state Compliance approved, beyond 1 part in 10⁹.
- **SOFT findings** are mandate limits, reported only. A remediation trade may legitimately leave one in place.
- **Proof that it works:** a mutation test injects a bug into the shared transition (fees dropped on buys). Compliance and Execution still agree with each other; only the verifier notices, every booking is refused, and the run fails its gate.
- **Property test:** over 300 random cases, the verifier agrees with every batch Compliance approves, and Execution refuses every unreviewed batch the verifier flags.

### Fault tolerance: fail closed (`tests/fault_injection/`)

| injected fault | behaviour |
|---|---|
| optimiser returns NaN/inf | rejected by a sanity check; the PM falls back to the LP point |
| ResearchAgent raises | the last valid forecast is used; with none yet, no trading that day |
| RiskAgent raises | yesterday's risk state is kept |
| Compliance or Execution raises | nothing more is booked for that client that day; escalated if in breach; other clients unaffected |
| crash between approval and booking | the retry books once; a repeat delivery is a no-op |
| tampered signature | refused, nothing booked |
| the same event delivered twice | applied once (`DUPLICATE_EVENT_IGNORED`) |
| price row identical to yesterday's (stuck feed) | trading halted until it refreshes; withdrawals carried over |
| a random agent killed at random moments (Hypothesis) | 0 unsuitable trades, 0 unapproved bookings, 0 silent breaches, valid ledger |

### Explain any decision (live demo)

Every order in the ledger carries a reason code taken from the decision data, for example `DOWNGRADE_UNSUITABLE`,
`SANCTIONED`, `CASH_FLOW_OUT`, `BAND_CURE` or `RISK_BUDGET`. The full list is in `src/apms/explain.py`. Each order
also records its weight before and after, and the holdings after the trade.

```bash
python -m apms explain --ledger out/adversarial/audit_ledger.jsonl --client C004 --day 151
```

This prints the client's mandate history, opening holdings, market events, every proposal Compliance rejected, any
escalation with its named conflicts, and each executed order with its reason and ledger hash. Example: on day 151
CORP_HY is downgraded to rating 5, and C004 (profile 4, ceiling 4) sells it the same day with `DOWNGRADE_UNSUITABLE`.

### Concurrency: parallel desks, no double trading

- **Desks:** each client's day (risk, triggers, rebalance, compliance, booking, audit) is a desk task, and desks run concurrently on a thread pool (`desk_threads`).
- **Determinism:** each desk writes to its own journal; journals are committed in a fixed order, so the ledger is bit-identical for 1 or 8 threads.
- **Execution safety:**
  - Compliance signs a hash of the exact account state it approved, and a booking onto any other state is refused.
  - Check-and-book runs under a per-account lock.
  - Re-delivering a batch is a no-op.
  - An account books at most once per day.
- **Tests:** `tests/test_concurrency.py` races 32 threads on one batch, races two desks on one account 50 times, delivers every booking twice, and compares thread counts. Details and timings are in [RESULTS.md](RESULTS.md) §8.

### Realistic trading: impact, liquidity, T+1 settlement

On by default (`realistic_execution`; set it to false for the frictionless model).

- **Market impact:** on top of fees, an order of size Q in a fund that trades V a day costs `0.5 · σ · sqrt(Q/V)` of Q (the square-root law), so a trade 4× larger pays 2× the rate. Every fund has a daily traded value in `data/universe.json` (`adv_usd`).
- **Participation limit:** the firm trades at most 10% of a fund's daily volume, shared among clients pro rata to capital. Compliance refuses any order above it (`PARTICIPATION_LIMIT`), even a remediation order.
- **Forced sales:** when a forced sale is too big for one day, the account is escalated the same day with cause `liquidity` and sold down at the maximum pace. That escalation never triggers a mandate amendment.
- **Cash flows:**
  - Withdrawals that can't be funded today are paid in instalments.
  - Deposits are credited on arrival.
  - At the default size every flow is paid by the end of the run.
- **T+1 settlement:** cash moves the next business day. Interest is paid on settled cash only, and Compliance refuses any batch that would overdraw settled cash on a future date (`SETTLEMENT_OVERDRAFT`).
- **Capacity study:** `python -m apms.capacity` (or `make capacity`) reruns the same strategy with the firm 1×, 10×, 100× and 1000× bigger, against a frictionless reference. See [RESULTS.md](RESULTS.md) §9.

### Real market prices

`make real` (or `python -m apms run-real`) replays the same 50 clients on real fund prices.

- **Data:** `data/real/prices.csv` holds dividend-adjusted daily closes for one real fund per model instrument (SPY, TLT, HYG, GLD, BTC and others), plus the 13-week T-bill rate.
- **Windows:** two two-year windows. 2020-21 covers the COVID crash and rebound; 2022-23 covers the rate shock, when stocks and bonds fell together.
- **No lookahead:** the cash rate is revealed one day at a time, and nothing after a window is loaded.
- **Reproducible:** `python -m apms.fetch_real` re-downloads the file. Runs use the committed copy and never need the network.

Results:

- No unsuitable trade and no silent breach on real data.
- Every client stays within its volatility target, against 1 of 50 for the rules-based portfolio in 2020-21.
- At equal risk the agents lose in 2020-21: they cut risk in the crash and re-risked only after a 25% rebound.
- The risk model under-predicts real tails: VaR99 is breached on about 2% of days instead of 1%.

Nothing was tuned on real data. See [RESULTS.md](RESULTS.md) §7.

Full tables are in [RESULTS.md](RESULTS.md).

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
  transition.py      the single pure state-transition function (shared by Compliance and Execution):
                     fees, square-root impact, T+1 settlement
  optim.py           mandate -> linear constraints; SLSQP / HiGHS solvers; least-violation LP
  agents/            research, risk, portfolio_manager, compliance, execution
  orchestrator.py    daily loop, desks, escalation, booking and the post-trade audit
  mandate_desk.py    onboarding, profile changes, the review desk (minimal amendment, client sign-off)
  benchmarks.py      the rules-based and static benchmark books
  ledger.py          hash-chained audit ledger
  metrics.py         returns, Sharpe CI, Kupiec test, risk calibration, risk-matched benchmark
  runner.py          single-process and sharded runs, per-client and aggregate metrics
  report.py, cli.py  HTML report and command line
  bench.py           multi-seed benchmark with paired Wilcoxon tests
  ablation.py        one-agent-off study
  scale.py           measured throughput and sharding check
  capacity.py        the same strategy at 1x-1000x firm size: impact, liquidity escalations
  verifier.py        independent re-derivation of every batch before booking (HARD/SOFT findings)
  feasibility.py     elastic-slack LP: named conflicts and the minimal mandate relaxation
  explain.py         per-order reason codes and the `explain` command
  fetch_real.py      downloads data/real/prices.csv (ETF proxies + T-bill rate) from Yahoo Finance
tests/               unit, property-based (Hypothesis), edge-case, fault-injection and end-to-end invariant tests
data/                sample evaluation book (50 clients), universe, simulated prices
data/real/           real ETF prices 2018-12 .. 2024-03 and SOURCE.json (proxy mapping, provenance)
run.sh, run.ps1      one-command entry points (Linux/macOS, Windows)
```
