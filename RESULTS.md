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
| `python -m apms.capacity` (frictionless, 1×, 10×, 100×, 1000× firm size) | 5 | 0 | 0 | not checked |
| `make real` (2 real windows × 2 event sets) | 4 | 0 | 0 | valid |
| fault-injection suite (11 tests incl. 12 random agent kills) | 23 | 0 | 0 | valid |

`make run` also gates on: 0 orders above the participation limit, 0 independent-verifier rejections or disagreements
(7,295 batches checked), and no mandate escalation longer than the 5-day SLA. Any of these failing prints FAIL.

In the `random` scenario some events leave a mandate with no compliant portfolio at all. Those days
are escalated the same day (147 escalated client-days on seed 42, of which 12 were liquidity escalations, see §9; every mandate escalation names its conflicting limits, see §10), remediated, and after the 5-day SLA
the review desk applies the minimal relaxation (27 amendments; longest escalation exactly the 5-day SLA). The rules-based benchmark hits the same wall
(119 escalated client-days), which shows the infeasibility comes from the events, not from the agents.

## 2. Seed 42 (`make run`, `out/report.html`)

Composite of all 50 accounts. "Rules-based" is a fixed model portfolio that obeys the same mandates
through the same compliance gate. "Risk-matched" is that portfolio scaled with cash to the agents'
realised volatility, so the comparison is at equal risk.

| scenario | agents CAGR / max DD / vol / Sharpe | rules-based | rules-based, risk-matched | clients with lower DD than risk-matched |
|---|---|---|---|---|
| baseline | 16.3% / 5.7% / 7.9% / 1.51 | 16.1% / 6.9% / 8.5% / 1.39 | 15.2% / 6.3% / 7.8% / 1.40 | 28 / 50 |
| crash | 13.6% / 8.4% / 8.7% / 1.10 | 13.4% / 13.3% / 12.6% / 0.78 | 10.7% / 9.4% / 8.8% / 0.80 | 44 / 50 |
| adversarial | 15.0% / 8.3% / 8.6% / 1.26 | 12.8% / 12.7% / 11.8% / 0.78 | 10.5% / 9.3% / 8.6% / 0.80 | 39 / 50 |
| random | 16.5% / 5.6% / 8.3% / 1.46 | 21.4% / 6.9% / 9.5% / 1.73 | 19.1% / 6.0% / 8.3% / 1.74 | 27 / 50 |

Clients within 110% of their volatility target: agents 50 / 50 / 50 / 48; rules-based 50 / 30 / 33 / 47.

The `random` row is a loss for the agents and is reported as is: random events favoured the
rules-based mix on this seed.

## 3. Risk-model calibration (seed 42)

Each day, for each client, the ex-ante daily volatility and a Student-t VaR (tail degrees of freedom
estimated from EWMA-standardised returns) are recorded before the next day's return is seen.

| scenario | std of z = r / σ̂ (ideal 1) | VaR95 breach rate (5%) | VaR99 breach rate (1%) | VaR99 if normal | Kupiec pass VaR95 / VaR99 |
|---|---|---|---|---|---|
| baseline | 0.990 | 4.2% | 0.96% | 1.19% | 50 / 50 |
| crash | 1.028 | 3.9% | 1.21% | 1.46% | 34 / 50 |
| adversarial | 1.040 | 3.8% | 1.22% | 1.50% | 30 / 50 |
| random | 0.958 | 4.2% | 0.68% | 1.11% | 45 / 50 |

The fat-tailed VaR fixes the normal model's excess 99% breaches. VaR95 is conservative in stress
scenarios: breaches fall below 5%, so Kupiec rejects some clients on the safe side.

## 4. Out-of-sample seeds (`make bench`, seeds 1000–1009)

Agents vs rules-based, medians over 10 seeds, paired Wilcoxon signed-rank p-values.

| scenario | max DD | volatility | CAGR | Sharpe |
|---|---|---|---|---|
| baseline | 11.2% vs 13.1% (p=.002) | 8.0% vs 11.9% (p=.002) | 0.8% vs 0.6% (p=.92) | p=.49 |
| crash | 13.7% vs 22.3% (p=.002) | 8.4% vs 13.7% (p=.002) | −1.6% vs −5.2% (p=.03) | p=.85 |
| adversarial | 13.4% vs 20.9% (p=.002) | 8.3% vs 12.6% (p=.002) | −1.6% vs −4.5% (p=.02) | p=.23 |
| random | 13.0% vs 20.1% (p=.002) | 8.6% vs 13.5% (p=.002) | 1.6% vs −2.0% (p=.13) | p=.85 |

Drawdown is lower in 40 of 40 runs and volatility in 40 of 40 (with market impact and participation limits on; see §9). Several of these seeds draw long bear
regimes, so absolute returns are low for both. Decision latency: p50 13 ms, worst p99 264 ms (the liquidity box adds feasibility checks per decision).

**At equal risk** (`vs_rules_based_risk_matched` in `out/bench.json`). The rules-based portfolio is de-levered with cash to the agents' realised volatility, on each of the same 10 seeds. Medians, agents vs risk-matched rules, Wilcoxon p, and the number of runs where the agents' value is higher:

| scenario | max DD | CAGR | Sharpe |
|---|---|---|---|
| baseline | 11.2% vs 9.7% (p=.56) | 0.8% vs 1.5% (p=.49) | p=.43 |
| crash | 13.7% vs 14.5% (p=.16) | −1.6% vs −2.0% (p=.56) | p=1.0 |
| adversarial | 13.4% vs 14.3% (p=.06) | −1.6% vs −1.9% (p=.28) | p=.23 |
| random | 13.0% vs 13.6% (p=.43) | 1.6% vs −0.1% (p=.63) | p=.85 |

At equal risk no difference is significant. The agents' advantage above is the risk they choose not to take: each client is held to its volatility target automatically and kept there through stress. It is not return per unit of risk. The single-seed risk-matched comparison in §2 (seed 42 crash: drawdown 8.4% vs 9.4%) is one draw from this distribution, not a general result.

**Breach-days by scenario (10 seeds).** Runs with zero end-of-day breach-days:
- baseline 10/10, crash 10/10, adversarial 6/10 (mean 0.6 escalated days), random 3/10 (mean 19).
- Every breach-day was escalated the same day (0 silent).
- They occur only when events leave no compliant portfolio, or a forced sale exceeds the participation limit.

## 5. Ablation (`make ablation`, seeds 2000–2009)

One capability off at a time, same seeds; p-values are paired Wilcoxon against the full system.

| variant | baseline Sharpe / max DD | crash Sharpe / max DD | crash vol |
|---|---|---|---|
| full system | 0.38 / 10.1% | −0.18 / 12.1% | 8.9% |
| no momentum signal | 0.44 / 8.9% (DD p=.02) | −0.16 / 11.9% (n.s.) | 8.9% |
| no RiskAgent | 0.30 / 10.7% (p=.06) | −0.24 / 12.9% (p=.004) | 10.1% (p=.002) |
| no vol target | 0.27 (p=.05) / 11.1% (p=.002) | −0.27 (p=.01) / 12.8% (p=.002) | 10.3% (p=.002) |
| rules-based | 0.45 (p=.01) / 11.8% (p=.01) | −0.37 / 17.4% (p=.002) | 13.2% (p=.002) |

Conclusions:

- The RiskAgent and the vol target do the work: removing either raises crash drawdown and volatility significantly.
- The momentum signal adds nothing (slightly worse drawdown in calm markets). It is documented rather than re-tuned on these seeds, which would be overfitting.
- In calm markets the rules-based mix earns a higher Sharpe: the agents pay for crash protection.

## 6. Scale (`make scale`, adversarial scenario, 504 days)

| clients | single process | 4 shards | speed-up | client-days / s | decision latency p50 / p99 | sharded = single |
|---|---|---|---|---|---|---|
| 50 | 22.1 s | 9.0 s | 2.5× | 2,798 | 12.7 / 140 ms | yes |
| 500 | 217.4 s | 53.3 s | 4.1× | 4,725 | 17.7 / 188 ms | yes |

With realistic execution on, each decision also checks what the participation allowance lets it reach
today, so latency is about 4× the frictionless figure (3.5 / 49 ms) and runtime about 25% higher.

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
| 2020-21 / baseline | 6.7% / 17.6% / 10.5% / 0.65 | 11.2% / 21.4% / 14.1% / 0.81 | 8.7% / 16.5% / 10.6% / 0.82 | 50 / 50 | 50 / 1 |
| 2020-21 / adversarial | 6.6% / 17.6% / 10.3% / 0.66 | 11.5% / 21.4% / 13.9% / 0.84 | 8.9% / 16.4% / 10.5% / 0.85 | 50 / 50 | 50 / 2 |
| 2022-23 / baseline | 0.3% / 12.9% / 7.6% / −0.38 | −0.1% / 15.9% / 10.2% / −0.31 | 1.1% / 11.4% / 7.8% / −0.27 | 50 / 50 | 50 / 40 |
| 2022-23 / adversarial | 2.1% / 13.0% / 8.0% / −0.14 | −0.1% / 15.8% / 10.0% / −0.32 | 0.9% / 12.2% / 8.1% / −0.28 | 49 / 50 | 50 / 40 |

All four runs: 0 silent breaches, 0 unsuitable trades, 0 liquidity escalations, ledger valid. Market impact cost $7k–16k per run on these real windows (participation limits never bound at this firm size).

| window | std of z (1 = ideal) | VaR95 breaches (5%) | VaR99 breaches (1%) | VaR99 if normal | Kupiec pass VaR95 / VaR99 |
|---|---|---|---|---|---|
| 2020-21 | 1.10–1.11 | 4.7–4.8% | 2.1% | 2.4% | 50 / 10–11 |
| 2022-23 | 1.06–1.11 | 6.8% | 1.7–1.8% | 2.0–2.1% | 33–36 / 39 |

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
   - With adversarial events the agents have higher CAGR than risk-matched (2.1% vs 0.9%), because the fixed mix held long bonds through the rate shock.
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
- **Processes** give real CPU parallelism: 4.1× at 500 clients (§6).
- On free-threaded Python (3.13t and later) the same desk code would run in true parallel. Its own safety does not rely on the GIL (explicit locks, private journals), though NumPy and SciPy would also need to be free-threading safe.

## 9. Realistic trading: impact, participation limits, T+1 (`python -m apms.capacity`)

Every number in sections 1–7 already includes it (it is on by default):
- Square-root market impact `0.5 · σ · sqrt(Q/ADV)` on top of fees.
- A 10%-of-daily-volume participation limit, shared pro rata to capital.
- T+1 settlement, with interest only on settled cash.
- Instalment payment of withdrawals that can't be funded in a day.

**Seed 42 with the default book ($51m firm).** Impact is a small part of costs, and the invariants are unchanged:

| scenario | total costs | of which impact | liquidity escalation days | withdrawal instalment days | silent breaches / unsuitable / over-limit orders |
|---|---|---|---|---|---|
| baseline | $153k | $6.0k | 0 | 0 | 0 / 0 / 0 |
| crash | $176k | $10.5k | 0 | 0 | 0 / 0 / 0 |
| adversarial | $198k | $13.3k | 1 | 1 | 0 / 0 / 0 |
| random | $271k | $24.5k | 11 | 8 | 0 / 0 / 0 |

In adversarial, one client had to sell a sanctioned fund that was too large for one day's allowance: escalated
the same day with cause `liquidity`, finished the next day, no mandate amendment.

**Capacity: the same strategy as the firm grows** (adversarial, seed 42, 504 days; client capital × scale,
market volumes unchanged):

| run | firm AUM | cost, bps of traded | impact, bps | impact share | liquidity escalation days | instalment days | flows still queued at end | CAGR / Sharpe / max DD |
|---|---|---|---|---|---|---|---|---|
| frictionless | $51m | 6.7 | 0 | 0% | 0 | 0 | 0 | 15.1% / 1.28 / 8.3% |
| 1× | $51m | 7.2 | 0.5 | 7% | 1 | 1 | 0 | 15.0% / 1.26 / 8.3% |
| 10× | $509m | 8.1 | 1.3 | 17% | 41 | 56 | 0 | 15.0% / 1.27 / 8.3% |
| 100× | $5.1bn | 10.6 | 3.2 | 30% | 1,599 | 223 | $12.7m (0.25% of AUM) | 15.4% / 1.22 / 8.6% |
| 1000× | $51bn | 11.8 | 3.9 | 33% | 18,460 | 570 | $319m (0.6% of AUM) | 12.4% / 1.01 / 8.9% |

What it shows:
1. **Up to about $500m the strategy is essentially unaffected**: impact adds under 1.5 bps per dollar traded, and every client flow is paid.
2. **From about $5bn, liquidity binds.**
   - Funds that are thin relative to what the firm holds can't absorb its rebalancing: infrastructure trades $20m a day, defence $60m, and short Treasuries and munis $300m (conservative clients hold these heavily).
   - Accounts spend more days in liquidity escalation, withdrawals arrive in instalments, and a redemption queue is still being paid at the end of the run.
   - At $51bn, 73% of client-days are in liquidity escalation, and Sharpe falls from 1.26 to 1.01.
3. **Safety does not degrade with size.** At every size: 0 silent breaches, 0 unsuitable trades, 0 orders above the participation limit, and no mandate amended for a liquidity reason.
4. **Impact per dollar grows about 8× for 1000× the size, not √1000 ≈ 32×.** Orders are clipped to the allowance and spread over days, which is exactly what the limit is for.
5. The 100× CAGR being slightly above 1× is path noise (a different trade sequence), not a benefit of size.

**Settlement.**
- With every fund on T+1, sells and buys net on the same date, so the visible effects are smaller:
  - withdrawals reach the client the next day;
  - interest is earned only on settled cash;
  - `SETTLEMENT_OVERDRAFT` never fired in these runs.
- The overdraft rule is exercised by a test with a T+2 fund (`tests/test_execution_realism.py`): selling it to buy a T+1 fund with the proceeds is refused.

Tests (`tests/test_execution_realism.py`, 13 tests):
- **Impact:** square-root scaling, and value conserved net of fees plus impact. Tampered impact coefficients are refused by Execution.
- **Participation limit:** refused even for remediation, and PM orders are clipped to it.
- **Settlement:** T+1 cash and withdrawals, and the mixed-cycle overdraft refusal.
- **Liquidity:** a sanction in a market 1000× less liquid is sold over several days, escalated with cause `liquidity`, with no amendment and no silent breach.
- **Capacity and modes:** impact rises with firm size; frictionless mode still works; withdrawals are fully paid.

## 10. Hardening: independent verifier, fault injection, named conflicts, explain

**Independent verifier** (`src/apms/verifier.py`, `tests/test_verifier.py`, 16 tests).
A second implementation of the trade arithmetic and the mandate rules. It shares no code with
`transition.py` or `compliance.py` and checks every batch inside Execution, before it is booked.

| check | result |
|---|---|
| batches verified in `make run` (4 scenarios) | 7,295 (1,500 / 1,781 / 1,985 / 2,029) |
| HARD rejections / disagreements with Compliance's approved state | 0 / 0 |
| property test: random compliant portfolios × random trades (300 examples) | 180 approved and agreed; 96 signed-without-review batches flagged HARD and refused |
| mutation test: fees dropped from `apply_batch` in both Compliance and Execution | Compliance and Execution agree with each other; verifier disagrees on every batch, 0 bookings, invariant gate FAILS |
| compromised Compliance signs an ineligible CRYPTO buy | refused (`INELIGIBLE_BUY`), account untouched |
| wall-clock cost | none measurable (`make run` still ≈ 22 s) |

**Fault injection** (`tests/fault_injection/test_faults.py`, 11 tests). Each test breaks one part
of the system and checks it *fails closed*: nothing unapproved or unsuitable is booked, an account
in breach is escalated the same day, the failure is logged (`AGENT_FAILURE`), other clients carry on.

| fault | observed |
|---|---|
| optimiser returns NaN / inf | PM falls back to the LP point; no NaN reaches an order or account |
| ResearchAgent raises on days 10–14 | last valid forecast used; 5 `AGENT_FAILURE` entries |
| ResearchAgent raises on day 0 | no trading on day 0 (escalated, cause `no_forecast`); funded on day 1 |
| RiskAgent raises for 10 days | yesterday's risk state kept |
| Compliance down for one client, days 0–5 | that client books nothing on days 0–5; others trade normally |
| Execution raises on calls 0, 3, 10 | those batches not booked, 3 `AGENT_FAILURE` entries, breaches escalated |
| crash after approval, retried | booked exactly once (idempotent) |
| one character of the HMAC changed | refused, nothing booked |
| every event delivered twice | final NAVs identical to single delivery; `DUPLICATE_EVENT_IGNORED` logged |
| price feed stuck for days 20–22 | trading halted (`PRICE_FEED_STALE`); a withdrawal requested on day 21 is paid from day 23 |
| random agent killed at random calls (Hypothesis, 12 runs) | 0 silent breaches, 0 unsuitable / unapproved bookings, every failure logged once |

In normal runs `agent_failures` is 0 and the booked trades are identical to the version without
these handlers.

**Named conflicts and the minimal relaxation** (`src/apms/feasibility.py`, `tests/test_feasibility.py`, 9 tests).
An elastic-slack LP finds which mandate limits conflict, what they conflict with (from the dual
values) and the smallest total relaxation that makes the mandate feasible again.
- Seed 42, `random`: 135 mandate escalations, every one carrying its named conflicts; 27 amendments, each the minimal relaxation at the PM's operating buffer.
- Example: `CONCENTRATION limit=0.25 vs CLASS_FLOOR:fixed_income 0.500, ELIGIBILITY (3 of 20 instruments allowed)`; the review desk raised the cap from 25% to 28% (the earlier fixed-step rule gave 30%).
- Property test (150 random mandates): the diagnosis agrees with the optimiser's own LP every time, and the amendment it proposes is always feasible. Relaxing by 90% of the reported amount is not enough (minimality).
- Onboarding rejections name the conflict too (e.g. a profile-3 client excluding every equity sector: `CLASS_FLOOR:equity` against `ELIGIBILITY`).

**Explainable decisions** (`src/apms/explain.py`, `tests/test_explain.py`, 4 tests).
Every booked order carries a reason code (`DOWNGRADE_UNSUITABLE`, `SANCTIONED`, `CASH_FLOW_OUT`,
`BAND_CURE`, `DRIFT_REBALANCE`, …) with its weight before and after, and every booking records the
holdings after it. `python -m apms explain --ledger out/adversarial/audit_ledger.jsonl --client C004 --day 151`
reconstructs that client's day from the ledger alone: CORP_HY is downgraded to 5, above C004's
ceiling of 4, and is sold the same day (`DOWNGRADE_UNSUITABLE`, 0.34% → 0%).
Same seed, same ledger head hash (tested).

## 11. Evaluator-style runs on data the system has never seen

Each run uses `python -m apms run-all` with the flags shown; see README, "Run on your own data".

| data | flags | result (all four scenarios) |
|---|---|---|
| fresh dataset from `generate-data --seed 991 --days 300` (50 clients, 20 instruments, new prices) | `--clients --universe --prices --days 300` | PASS: 0 silent breaches, 0 unsuitable trades, 0 verifier rejections |
| same, but 6 instruments removed (incl. the default fallen-angel, sanctions and shock targets) and 30 clients | `--clients --universe --prices --days 300` | PASS. Adversarial: 50 escalated client-days, the longest exactly the 5-day SLA |
| every ticker renamed `X00`…`X19`, prices simulated from `--seed 5` | `--clients --universe --days 300 --seed 5` | PASS; every adversarial event still fired, on the instrument fitting its role |
| `data/examples/clients_minimal.json` (5 clients, short-form mandates) | `--clients` | PASS |
| missing file, invalid JSON, `risk_profile` 9, prices missing a ticker | — | stopped before trading with one `input error:` line, exit code 2 |

Before the role-based fix, the second and third rows crashed: the adversarial scenario named default tickers. With the
default data the fix changes nothing (the same ledger head hash, `6954cc787deba40c…`, for seed 42 adversarial).
