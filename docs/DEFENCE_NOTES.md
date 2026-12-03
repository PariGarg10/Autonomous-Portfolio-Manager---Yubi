# Live defence prep: Problem 5 (APMS)

Defence is 20% of the score. Practise saying each answer out loud in under 60 seconds.
File paths are given so you can open the code when asked to "show me".

## The 30-second pitch
"Fifty clients each have rules: what they may hold, how much of each thing, how risky the portfolio may be.
Five agents run their money for two simulated years. Research forecasts, Risk sets how much risk is allowed,
the Portfolio Manager proposes trades, Compliance is the only one that can approve, and Execution only books
signed batches. Across every run, zero unsuitable trades and zero silent breaches. Against a fair rules-based
benchmark under the same compliance gate, we cut drawdown and volatility significantly, and the gain holds at equal risk."

## Architecture questions

**Q: Why can't the PM just execute a trade itself?**
Execution checks an HMAC signature that only Compliance holds the key for (`agents/compliance.py: sign`),
plus a digest of the exact orders, prices and day. An altered, replayed or stale batch raises `UnauthorisedTradeError`
(`agents/execution.py`). Tests: `tests/test_execution.py`.

**Q: How do you know what Compliance approved is what actually got booked?**
Both call the same pure function `apply_batch` (`transition.py`). Compliance runs it to simulate, and Execution runs it to book
and then asserts the booked state equals the approved one. Same inputs, deterministic function, so it is bit-identical.

**Q: What is a "silent breach" and why isn't the target simply zero breaches?**
Some events make a mandate impossible. Example: a client's only allowed bonds get downgraded or sanctioned, so no portfolio
satisfies every rule. Claiming zero breaches there would be a lie. So the guarantee is: every end-of-day breach must come
with a same-day escalation. A breach without one is "silent" and fails the run. In the `random` scenario, 135 client-days were escalated.
The rules-based benchmark hit 108 on the same events, which proves the infeasibility comes from the events.

**Q: What happens during an escalation?**
Remediation trades are allowed only if they never buy anything unsuitable and strictly reduce the breach, unsuitable holdings
first, then limits (lexicographic, `improves()` in compliance.py). After 5 days (the SLA), a simulated review desk applies the
smallest mandate amendment that makes it feasible (`clients.py: amend_for_feasibility`). It never relaxes suitability.

**Q: Why lexicographic and not one combined number?**
That was a real bug. With one number, keeping an unsuitable bond could score better than selling it, because selling
moved some band slightly. Suitability must always win. There's a regression test.

**Q: No lookahead: how do you guarantee it?**
`MarketFeed` only exposes history up to today; asking for a future day raises `LookaheadError` (`market.py`). Tested.

**Q: Concurrency?** See the full section "Concurrency and double trading (item 9)" below.

## Quant questions

**Q: What is the optimisation problem?**
Maximise μᵀw − (γ/2)·wᵀΣw − κ‖x − x₀‖² (return, minus risk, minus a turnover penalty),
subject to weights summing to 1, eligibility (unsuitable = upper bound 0), class bands, single-name cap, cash floor,
risk-score cap (all linear), and the vol budget wᵀΣw ≤ σ² (convex). Solved with SLSQP. If that fails, min-variance, then an LP
feasible point (HiGHS), each with progressively thinner safety buffers (`optim.py`, `agents/portfolio_manager.py`).

**Q: Why buffers?**
Trading costs and rounding push a target sitting exactly on a limit just over it. Targets sit about 2pp inside limits.
A zero-buffer fallback caused 240 escalations; that was another bug found and fixed.

**Q: Covariance estimation?**
Ledoit-Wolf shrinkage toward the diagonal (stabilises a 20×20 estimate from noisy data), with EWMA volatilities (half-life
21 days) so the risk estimate reacts to regime changes (`agents/research.py`).

**Q: How do you know your risk model is any good?**
Calibration (`metrics.risk_calibration`). Every day, before seeing tomorrow's return, we record each client's predicted vol and VaR.
- The std of return/predicted-vol is 0.96–1.04; 1.0 is perfect.
- VaR99 breaches occur 0.7–1.2% of days against 1% expected, and the Kupiec test passes for 50/50 clients in every scenario.
- A normal-distribution VaR breached 1.5% of the time (fat tails), so we switched to a Student-t with the tail parameter estimated from data.

**Q: What is the Kupiec test?**
A likelihood-ratio test of whether the observed VaR breach count is consistent with the expected rate. It is chi-squared with 1 dof;
a small p-value means mis-calibrated.

**Q: Isn't lower risk trivial? Just hold more cash.**
Exactly why we have the **risk-matched** comparison: the rules-based portfolio is de-levered with cash to the agents' realised vol.
At equal risk, in a crash, the agents still have a lower drawdown (8.4% vs 9.4%) and higher CAGR (13.7% vs 10.7%), with 44/50 clients better.

**Q: Why Wilcoxon and not a t-test?**
Paired by seed (same market for both systems), only 10 pairs, and no reason to assume normal differences. Wilcoxon signed-rank
is the non-parametric paired test.

**Q: What does each agent actually add? (ablation)**
Switching one off at a time on 10 new seeds:
- Without the RiskAgent, crash drawdown goes from 12.1% to 13.0% (p=.004).
- Without the vol target, drawdown is worse in both regimes and crash Sharpe falls (p=.01).
- The momentum signal adds nothing. I reported that instead of re-tuning it on the test seeds, which would be overfitting.

**Q: Where does your system lose?**
In calm markets the rules-based mix has a higher Sharpe (0.45 vs 0.38, p=.01): we pay for crash protection with some upside.
On seed 42's random scenario, rules-based also wins on return. Sharpe vs rules-based is not significantly different overall.
Be upfront about this; it shows you understand the trade-off.

**Q: Why are some Sharpe ratios negative?**
The market is simulated with regime switching; several seeds draw long bear regimes. Both systems lose then; the agents lose less.

**Q: Is the market data real?**
No. It is a 4-factor, 3-regime Markov-switching model with Student-t(5) shocks (fat tails). The system also accepts real
prices via `--prices file.csv`, plus your own clients and universe JSON.

## Real market prices (item 11)

**What was built**
- `src/apms/fetch_real.py` downloads dividend-adjusted daily closes from Yahoo Finance for one real fund per model instrument, plus the 13-week T-bill yield. The result is committed as `data/real/prices.csv`, with provenance in `data/real/SOURCE.json`.
- `market.load_prices_csv(..., start=...)` selects a window: 252 trading days of look-back plus 504 days of trading. Rows after the window are never loaded.
- `python -m apms run-real` (`make real`) runs two windows × two event sets. The report is `out/real/report.html`.

**Decisions and why**

| decision | why | alternative rejected |
|---|---|---|
| ETF proxies (SPY, TLT, HYG, GLD …) | Liquid, long history, one fund per exposure, which matches how the model universe is defined (an asset class or sector, not single stocks) | Single stocks: idiosyncratic noise, survivorship bias |
| Altria (MO) for tobacco | There is no US-listed tobacco ETF; Altria is the largest US tobacco stock | Dropping the instrument would break the ESG-exclusion tests |
| BTC-USD for crypto, sampled on NYSE days | No spot bitcoin ETF existed before 2024. Use the last close on or before each trading day | Using 7-day data would misalign the calendar |
| **Adjusted** closes (dividends reinvested) | Total return. Otherwise bond and dividend funds look much worse than they are, and the comparison with cash (which earns interest) is unfair | Raw closes |
| 2020-21 and 2022-23 windows | The two hardest recent regimes: a fast crash with a V-shaped rebound, then stocks and bonds falling together (which breaks 60/40 diversification) | 2017-19: too calm to test anything |
| T-bill rate revealed **one day at a time** | Agents use the cash rate in forecasts. In 2022 it rose from 0% to 4%, so the window average would leak the future | One constant rate per window (simpler, but lookahead) |
| Commit the CSV; runs never touch the network | Reproducible, works offline and in CI, immune to Yahoo changes | Download on every run |
| **Nothing re-tuned on real data** | It is the out-of-sample test. Tuning on it would turn it into in-sample data, which is overfitting, and the brief bans overfitted logic | Tuning half-life or thresholds until real data looks good |

**Questions to expect**

**Q: Why did your system lose to the risk-matched benchmark in 2020-21?**
- The RiskAgent flagged stress on 27 Feb 2020 (S&P −12%) and cut risk. That is why every client's drawdown was lower than the rules-based portfolio's.
- It switched the flag off only on 23 Apr, after the market had rebounded about 25% from the 23 Mar low. Both dates are in the ledger as `REGIME` entries.
- Three mechanisms kept risk low through the rebound:
  1. The market flag stays on until 21-day vol falls back below 1.6× its 1-year level.
  2. Each client's drawdown brake keeps its vol target at 60% until the drawdown has halved (`agents/risk.py`).
  3. The EWMA covariance stays elevated for weeks, so the same vol budget buys less equity.
- This is the textbook weakness of volatility targeting: it protects in a crash and lags a V-shaped recovery.
- The risk-matched benchmark holds the same average risk all the time, so it caught the rebound.
- The trade-off is deliberate: the mandate says stay within your vol target. The agents did, for 50/50 clients; rules-based did for 1/50.

**Q: Why not fix that?**
Possible fixes are a faster re-risking rule (for example, release the drawdown brake on a trend signal rather than waiting for the drawdown to halve), or a shorter EWMA half-life. Tuning either on the one real crash in the data would be overfitting. The honest move is to report the loss and name the fix as future work, to be validated on other crises (2008, 2011, 2018).

**Q: The risk model was well calibrated in simulation but not on real data. Why?**
- VaR99 is breached on about 2% of days instead of 1%, and predicted vol runs about 10% low.
- Real volatility jumps much faster than a 21-day EWMA adapts. March 2020 went from calm to the highest volatility since 2008 in two weeks, and the simulator never produces jumps that size.
- It shows that simulation results must be checked on real data, which is why the real-data run exists.
- The Student-t VaR is still better than a normal VaR (2.1% vs 2.4% breaches).
- The fix would be GARCH, or EWMA plus a jump component, validated on several crises.

**Q: Why no p-values on real data?**
All 50 clients share one price path, so their results are not independent: one market, not 50 experiments. The seed-based studies (bench, ablation) carry the statistics. The real-data run is a reality check.

**Q: How do you prove the rate series isn't lookahead?**
`tests/test_real_data.py::test_future_rates_do_not_change_past_decisions` sets every T-bill rate after day 20 to 10%. Every ledger entry before day 20 is byte-identical, and the final ledger differs, so the later rates are used, but only once they happen.

**Q: Is it legal to use Yahoo data?**
It is for personal or educational research. The repository credits the source and ships a script to re-download it rather than claiming the data as its own.

## Concurrency and double trading (item 9)

**What was built**
- Each client's day is a **desk** task. Desks run concurrently on a thread pool (`desk_threads`, default 4). Code: `orchestrator._desk`, `_desk_day`.
- **Shared read-only inputs:** prices, events, the regime flag and the day's forecast are computed *before* desks start, packed into a frozen `_Day` object, and never written by a desk.
- **Private journals:** a desk's ledger writes go to its own list (`_log` uses a thread-local). After every desk finishes, journals are committed in client order, so the hash-chained ledger is identical whatever order threads finish in.
- **Execution safety** (`agents/execution.py`):
  1. **Base-state hash:** compliance signs a SHA-256 of the exact units and cash it checked (`transition.state_hash`). Execution recomputes it under the account lock; if it differs, `StaleApprovalError`. This is *optimistic concurrency* (compare-and-swap), like a version number on a database row.
  2. **Per-account lock:** check-and-book is atomic per account. Different accounts never wait for each other.
  3. **Idempotency:** if the batch just booked arrives again (a retry), Execution returns the original result and changes nothing, like a payment API's idempotency key.
  4. **One booking per account per day:** a different batch on the same day, or an approval dated before the last booking, gets `DoubleTradeError`.
  5. Duplicate client IDs are rejected at onboarding, and shards are asserted to be disjoint, so two books or two processes can never own one account.

**Decisions and why**

| decision | why | alternative rejected |
|---|---|---|
| Threads for desks, processes for speed | Threads share memory, so they are where races can happen; that is what needed proving. Processes give real CPU speed (3.8× at 500 clients) | Threads only (no speed, because of the GIL); processes only (proves nothing about shared-memory safety) |
| Compare-and-swap on a state hash | Catches *any* change to the account, whoever made it, and costs one hash. The hash is inside the signed digest, so it cannot be forged | A global lock around the whole day: safe but serial, and hides bugs instead of catching them |
| Idempotent retry instead of an error | In real systems messages get delivered twice (timeouts, retries). The right behaviour is "booked once, the retry is harmless", not crashing | Raising on every duplicate: a network hiccup would halt trading |
| Private journals committed in order | The ledger is a hash chain, so the order of entries changes every hash. A fixed commit order makes the audit trail reproducible | Locking the ledger: safe, but the order would depend on thread timing, so the hash would differ run to run |
| Forecast computed once before desks | One shared input, no lazy-init race, same number for every client | Lazy cache shared by threads: a classic check-then-act race |

**How it is proven** (`tests/test_concurrency.py`)
- 32 threads, released together by a barrier, book the same signed batch. Result: 1 booking, 31 duplicates suppressed, and the account is exactly in the approved state.
- Two different batches for one account race on 16 threads, 50 times. In every trial exactly one books; the others get `DoubleTradeError` or `StaleApprovalError`.
- 40 accounts, each batch delivered 1–5 times in random order on 16 threads: exactly 40 bookings.
- A full 24-client run with 1 thread vs 8 threads gives the same ledger head (a hash of every decision) and the same NAVs.
- A full run where every booking is delivered twice gives identical results, with duplicates suppressed equal to batches executed.
- A spy records thread IDs during a run, proving desks really ran on more than one thread.
- Every system test asserts at most one `EXECUTED` ledger entry per client per day.

**Questions to expect**

**Q: Python has a GIL. Is this really parallel?**
Honest answer:
- Desk threads are *concurrent*: they interleave at arbitrary points, which is exactly when races happen, and the tests show nothing breaks.
- They are not *parallel* on CPython: 8 threads took 23 s vs 19 s for 1 thread, because of the GIL plus thread overhead. That measurement is in RESULTS §8.
- Real parallel speed comes from processes: 4 shards run 500 clients 3.8× faster.
- On free-threaded Python 3.13t the same code would run truly in parallel, since its correctness comes from explicit locks and private journals, not from the GIL.

**Q: If the GIL serialises everything, are the race tests meaningful?**
Yes. The GIL switches threads periodically, so check-then-act sequences *can* interleave. The race tests set the switch interval to 1 µs to make this happen constantly.

Measured:
- With the per-account lock removed, the race tests failed in 6 of 6 runs.
- With the lock, they passed in 10 of 10.
- This is now a permanent **mutation test** (`test_race_tests_catch_a_missing_lock`): it disables the lock and asserts the race really double-books. That proves the test can catch the bug it guards against.
- To show it live, comment out `with self._lock_for(...)` in `execution.py` and run `pytest tests/test_concurrency.py`.

**Q: Why not just one big lock?**
That would make it correct by making it serial. Per-account locks let unrelated accounts proceed, which is how a real broker scales: contention exists only where there is a real conflict (one account).

**Q: How is "no account traded twice" proven and not just claimed?**
- **Statically:** every system test scans the ledger for two `EXECUTED` entries for one client and day.
- **Dynamically:** the race tests and the doubled-delivery run.
- **Structurally:** an approval carries the exact state it was judged on, so even a bug that sent two batches could not book the second.

**Q: Why isn't it faster with threads?**
The work per desk is mostly Python-level optimisation (SLSQP callbacks), which holds the GIL. The design choice was correctness first, with speed from processes. Switching to a GIL-free QP solver (OSQP) or free-threaded Python would let the threads scale.

## Engineering questions

**Q: Reproducibility?**
- The Docker base image is pinned by digest, and every wheel is pinned by hash (`requirements.lock`).
- The same seed always gives the same ledger hash; wall-clock time was removed from the ledger for this reason.
- BLAS threads are set to 1, which is also 8× faster for small matrices.

**Q: How is it tested?**
- 89 tests at 95% coverage: unit tests, Hypothesis property tests (random forecasts against every profile), edge cases
  (300% deposit, 99% withdrawal, −95% crash, universe collapse) and end-to-end invariant tests.
- CI runs ruff, the tests with a 90% coverage floor, and the Docker run under a 180 s timeout.

**Q: Audit trail?**
Hash-chained ledger: each entry includes the hash of the previous one, so editing, deleting or reordering anything breaks the chain.
`python -m apms verify-ledger out/adversarial/audit_ledger.jsonl`. Tamper test in `tests/test_cli.py`.

**Q: Scale to 10× clients?**
Measured, not estimated: 500 clients take 174 s in one process and 46 s on 4 (3.8×), with identical results.
The bottleneck is SLSQP (about 80% of runtime); next steps are a warm-started QP (OSQP) and caching constraints per mandate template.
For a 10× universe, covariance is O(n²) and solves O(n³), so a factor covariance model is the fix.

**Q: What did the AI get wrong?** (be ready to give two in detail)
1. A zero buffer let costs push weights over limits.
2. A scalar breach metric kept unsuitable bonds.
3. A bearish calibration gave negative returns.
4. Wall-clock time in the hash chain broke determinism.
5. Normal VaR under-predicted the tails.
6. Fork-based multiprocessing risked deadlocks.

For each: what the symptom was, how you found it, and the fix.

## Live demo (have this ready)
1. `.\run.ps1` (or `./run.sh`), then open `out\report.html`. Show the green invariant tiles, the three-line chart and the calibration chart.
2. Open `out\adversarial\audit_ledger.jsonl` and find a `REJECTED` entry: Compliance saying no.
3. `python -m apms verify-ledger out\adversarial\audit_ledger.jsonl` prints valid. Edit one character and run it again: invalid.
