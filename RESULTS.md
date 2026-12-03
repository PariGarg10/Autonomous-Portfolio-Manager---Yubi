# Results

All numbers below come from the commands next to them, on 4 cores with Python 3.12 / numpy 2.3.5,
50 clients and 504 trading days unless stated otherwise. Re-running a command with the same seeds
reproduces them exactly (except wall-clock times).

## 1. Hard invariants (every run)

| source | runs | silent breaches | unsuitable trades | ledger chain |
|---|---|---|---|---|
| `make run` (seed 42, 4 scenarios) | 4 | 0 | 0 | valid |
| `make bench` (seeds 1000–1009 × 4 scenarios) | 40 | 0 | 0 | not checked |
| `make ablation` (seeds 2000–2009 × 2 scenarios × 4 variants) | 80 | 0 | 0 | not checked |
| `make scale` (50 and 500 clients, single and sharded) | 4 | 0 | 0 | not checked |

In the `random` scenario some events leave a mandate with no compliant portfolio at all. Those days
are escalated the same day (135 escalated client-days on seed 42), remediated, and after the 5-day SLA
the review desk amends the mandate (27 amendments). The rules-based benchmark hits the same wall
(108 escalated client-days), which shows the infeasibility comes from the events, not from the agents.

## 2. Seed 42 (`make run`, `out/report.html`)

Composite of all 50 accounts. "Rules-based" is a fixed model portfolio that obeys the same mandates
through the same compliance gate. "Risk-matched" is that portfolio scaled with cash to the agents'
realised volatility, so the comparison is at equal risk.

| scenario | agents CAGR / max DD / vol / Sharpe | rules-based | rules-based, risk-matched | clients with lower DD than risk-matched |
|---|---|---|---|---|
| baseline | 16.7% / 5.9% / 8.1% / 1.52 | 16.1% / 6.9% / 8.5% / 1.39 | 15.3% / 6.4% / 7.9% / 1.40 | 20 / 50 |
| crash | 13.7% / 8.4% / 8.8% / 1.11 | 13.4% / 13.3% / 12.5% / 0.79 | 10.7% / 9.4% / 8.8% / 0.80 | 44 / 50 |
| adversarial | 15.1% / 8.3% / 8.6% / 1.28 | 12.8% / 12.7% / 11.8% / 0.78 | 10.5% / 9.3% / 8.6% / 0.80 | 40 / 50 |
| random | 16.5% / 5.7% / 8.4% / 1.44 | 21.4% / 6.9% / 9.5% / 1.73 | 19.4% / 6.1% / 8.4% / 1.74 | 29 / 50 |

Clients within 110% of their volatility target: agents 50 / 50 / 50 / 48; rules-based 50 / 30 / 33 / 47.

The `random` row is a loss for the agents and is reported as is: random events favoured the
rules-based mix on this seed.

## 3. Risk-model calibration (seed 42)

Each day, for each client, the ex-ante daily volatility and a Student-t VaR (tail degrees of freedom
estimated from EWMA-standardised returns) are recorded before the next day's return is seen.

| scenario | std of z = r / σ̂ (ideal 1) | VaR95 breach rate (5%) | VaR99 breach rate (1%) | VaR99 if normal | Kupiec pass VaR95 / VaR99 |
|---|---|---|---|---|---|
| baseline | 0.989 | 4.2% | 0.94% | 1.16% | 50 / 50 |
| crash | 1.028 | 3.9% | 1.21% | 1.46% | 33 / 50 |
| adversarial | 1.041 | 3.8% | 1.23% | 1.51% | 28 / 50 |
| random | 0.962 | 4.3% | 0.66% | 1.09% | 49 / 50 |

The fat-tailed VaR fixes the normal model's excess 99% breaches. VaR95 is conservative in stress
scenarios: breaches fall below 5%, so Kupiec rejects some clients on the safe side.

## 4. Out-of-sample seeds (`make bench`, seeds 1000–1009)

Agents vs rules-based, medians over 10 seeds, paired Wilcoxon signed-rank p-values.

| scenario | max DD | volatility | CAGR | Sharpe |
|---|---|---|---|---|
| baseline | 11.3% vs 13.1% (p=.004) | 8.0% vs 11.8% (p=.002) | 0.8% vs 0.6% (p=.92) | p=.49 |
| crash | 13.8% vs 22.3% (p=.002) | 8.4% vs 13.7% (p=.002) | −1.5% vs −5.2% (p=.04) | p=.77 |
| adversarial | 13.3% vs 20.9% (p=.002) | 8.3% vs 12.6% (p=.002) | −1.6% vs −4.5% (p=.02) | p=.28 |
| random | 12.9% vs 20.1% (p=.002) | 8.7% vs 13.5% (p=.002) | 1.5% vs −2.0% (p=.11) | p=.85 |

Drawdown is lower in 39 of 40 runs and volatility in 40 of 40. Several of these seeds draw long bear
regimes, so absolute returns are low for both. Decision latency: p50 3.3 ms, worst p99 70 ms.

## 5. Ablation (`make ablation`, seeds 2000–2009)

One capability off at a time, same seeds; p-values are paired Wilcoxon against the full system.

| variant | baseline Sharpe / max DD | crash Sharpe / max DD | crash vol |
|---|---|---|---|
| full system | 0.38 / 10.3% | −0.17 / 12.1% | 9.0% |
| no momentum signal | 0.44 / 9.0% (DD p=.04) | −0.15 / 11.8% (n.s.) | 8.8% |
| no RiskAgent | 0.29 / 10.8% | −0.22 / 13.0% (p=.004) | 10.2% (p=.002) |
| no vol target | 0.25 (p=.05) / 11.3% (p=.01) | −0.26 (p=.01) / 13.0% (p=.002) | 10.4% (p=.002) |
| rules-based | 0.45 (p=.01) / 11.7% | −0.37 / 17.4% (p=.002) | 13.2% (p=.002) |

Conclusions:

- The RiskAgent and the vol target do the work: removing either raises crash drawdown and volatility significantly.
- The momentum signal adds nothing (slightly worse drawdown in calm markets). It is documented rather than re-tuned on these seeds, which would be overfitting.
- In calm markets the rules-based mix earns a higher Sharpe: the agents pay for crash protection.

## 6. Scale (`make scale`, adversarial scenario, 504 days)

| clients | single process | 4 shards | speed-up | client-days / s | decision latency p50 / p99 | sharded = single |
|---|---|---|---|---|---|---|
| 50 | 18.2 s | 7.5 s | 2.4× | 3,352 | 3.2 / 48 ms | yes |
| 500 | 173.7 s | 45.5 s | 3.8× | 5,536 | 3.5 / 49 ms | yes |

Clients are independent given the shared daily forecast, so sharding is exact: every client's final NAV
is bit-identical to the single-process run.

## 7. Real market prices (`make real`, `out/real/report.html`)

**Data:**
- `data/real/prices.csv`: dividend-adjusted daily closes from Yahoo Finance for one real fund per model instrument. The mapping is in `data/real/SOURCE.json` and `src/apms/fetch_real.py`; for example `EQ_US`→SPY, `GOVT_L`→TLT, `CORP_HY`→HYG, `CRYPTO`→BTC-USD.
- The 13-week T-bill yield is used as the cash rate. Agents see it **one day at a time**; a test proves that changing future rates leaves every earlier decision unchanged.

**Windows:** two 504-day windows, each with the preceding 252 days as look-back:
- 2020-01-02 → 2021-12-30: COVID crash, then a V-shaped recovery. Cash rate 0.2%.
- 2022-01-03 → 2024-01-04: rate shock; stocks and bonds fell together. Cash rate 3.5%.

**Events:** each window runs with the `baseline` events (cash flows only) and with the `adversarial` events (downgrades, sanctions, profile changes, withdrawal run, single-name jumps). Same 50 clients as `make run`.

Nothing was tuned on this data: the agents use exactly the parameters chosen on simulated markets.

| window / events | agents CAGR / max DD / vol / Sharpe | rules-based | rules-based, risk-matched | lower DD than rules-based | within vol target: agents / rules |
|---|---|---|---|---|---|
| 2020-21 / baseline | 6.8% / 17.8% / 10.6% / 0.65 | 11.3% / 21.3% / 14.0% / 0.82 | 8.9% / 16.6% / 10.7% / 0.83 | 50 / 50 | 50 / 1 |
| 2020-21 / adversarial | 6.8% / 17.8% / 10.5% / 0.66 | 11.6% / 21.3% / 13.9% / 0.85 | 9.1% / 16.6% / 10.6% / 0.86 | 50 / 50 | 50 / 2 |
| 2022-23 / baseline | 0.4% / 12.8% / 7.7% / −0.37 | −0.2% / 16.0% / 10.2% / −0.31 | 1.1% / 11.5% / 7.8% / −0.27 | 49 / 50 | 50 / 40 |
| 2022-23 / adversarial | 2.4% / 12.9% / 8.0% / −0.10 | −0.2% / 15.8% / 10.0% / −0.32 | 0.9% / 12.3% / 8.2% / −0.28 | 49 / 50 | 50 / 40 |

All four runs: 0 silent breaches, 0 unsuitable trades, ledger valid.

| window | std of z (1 = ideal) | VaR95 breaches (5%) | VaR99 breaches (1%) | VaR99 if normal | Kupiec pass VaR95 / VaR99 |
|---|---|---|---|---|---|
| 2020-21 | 1.10–1.11 | 4.7–4.9% | 2.1% | 2.4% | 50 / 10–11 |
| 2022-23 | 1.06–1.12 | 6.8% | 1.7% | 2.0–2.1% | 34–36 / 39 |

**What real data shows (not all of it flattering):**

1. **Safety holds.** No unsuitable trade and no silent breach through the COVID crash and the 2022 bond crash.
2. **Risk control holds.**
   - Every client stays within its volatility target.
   - Under the rules-based portfolio, 49 of 50 clients exceed it in 2020-21.
   - Drawdown is lower than rules-based for 49–50 of 50 clients.
3. **At equal risk, 2020-21 is a loss.**
   - What happened: the RiskAgent flagged stress on 2020-02-27 (S&P −12%) and cut risk, then switched the flag off on 2020-04-23, after the S&P had already rebounded about 25% from its low. The ledger's `REGIME` entries show both dates.
   - This is the known weakness of volatility targeting: it protects in a crash and lags a fast V-shaped recovery.
   - The risk-matched portfolio holds the same risk level throughout, so it captured the rebound.
4. **2022-23 is mixed.**
   - With adversarial events the agents have higher CAGR than risk-matched (2.4% vs 0.9%), because the fixed mix held long bonds through the rate shock.
   - With baseline events, risk-matched is slightly ahead.
5. **The risk model is less well calibrated than in simulation.**
   - VaR99 is breached on 1.7–2.1% of days instead of 1%, and predicted risk runs about 10% low.
   - Real volatility jumps faster than a 21-day EWMA adapts, and the simulated market had no jumps of March-2020 size.
   - The Student-t VaR still beats a normal VaR in every window.
   - Untried fixes, deliberately not tuned on this data: a shorter half-life, or a GARCH model with a jump term.

Per-client counts above are not independent tests: all 50 clients share one market path. So no p-values are claimed for real data. The seed studies in sections 4–5 carry the statistics.

## 8. Concurrency: parallel desks, no double trading (`tests/test_concurrency.py`)

**How it works:**
- Each trading day, every client's work (risk check, triggers, rebalance, compliance review, booking, end-of-day audit) runs as a **desk** task.
- Desks run concurrently on a thread pool (`desk_threads`, default 4). Separately, clients can be sharded across processes (`run_sharded`).
- Everything desks share (prices, events, the day's forecast) is fixed before they start and read-only.
- Each desk writes ledger entries to its own journal. Journals are committed in a fixed client order once all desks finish.

**What prevents double trading** (`agents/execution.py`):

| mechanism | what it stops |
|---|---|
| Compliance signs `base_state`, a hash of the exact holdings and cash it checked | Booking an approval onto an account that changed after approval (compare-and-swap) |
| Per-account lock around check-and-book | Two threads interleaving on one account |
| Idempotent re-delivery: the batch just booked returns its original result | A retry or duplicate message trading twice |
| At most one booking per account per day; approvals dated before the last booking refused | A second, different batch the same day; replaying an old approval |
| Duplicate client IDs rejected at onboarding; shards checked to be disjoint | Two books, or two processes, owning one account |

**Proof (tests):**

| test | result |
|---|---|
| Same signed batch fired by 32 threads released at one instant | booked once, 31 duplicates suppressed |
| Two different batches for one account, 16 threads, 50 trials | exactly one books in every trial; the rest get `DoubleTradeError` or `StaleApprovalError` |
| 40 accounts, each batch delivered 1–5 times, shuffled, 16 threads | 40 bookings; every account in exactly its approved state |
| Approval judged on an old state | `StaleApprovalError` |
| Forged `base_state` | signature check fails |
| Full run with 1 thread vs 8 threads | identical ledger head and identical NAVs, bit for bit |
| Full run with every booking delivered twice (at-least-once bus) | duplicates suppressed = batches executed; results identical |
| Spy on thread IDs during a run | desks ran on more than one thread |
| Mutation test: per-account lock removed | the 32-thread race double-books, so the tests can detect the bug (without the lock, 6 of 6 runs failed; with it, 10 of 10 passed) |
| Every system test | at most one `EXECUTED` entry per (client, day) in the ledger |

**Speed, honestly** (50 clients, 504 days, one process):

| threads | 1 | 4 | 8 |
|---|---|---|---|
| runtime | 19.1 s | 20.3 s | 23.1 s |
| ledger head | `a850c1b7…` | `a850c1b7…` | `a850c1b7…` |

CPython's global interpreter lock (GIL) lets only one thread run Python code at a time, so threads interleave rather than run simultaneously, and add a little overhead.

- **Threads** are here to prove correctness: desks really do interleave at arbitrary points, and nothing breaks or changes.
- **Processes** give real CPU parallelism: 3.8× at 500 clients (§6).
- On free-threaded Python (3.13t and later) the same desk code would run in true parallel. Its own safety does not rely on the GIL (explicit locks, private journals), though NumPy and SciPy would also need to be free-threading safe.
