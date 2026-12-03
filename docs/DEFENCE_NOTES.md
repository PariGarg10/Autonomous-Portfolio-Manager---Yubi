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
with a same-day escalation. A breach without one is "silent" and fails the run. In the `random` scenario, 146 client-days were escalated (11 of them for liquidity, see item 10).
The rules-based benchmark hit 119 on the same events, which proves the infeasibility comes from the events.

**Q: What happens during an escalation?**
Remediation trades are allowed only if they never buy anything unsuitable and strictly reduce the breach, unsuitable holdings
first, then limits (lexicographic, `improves()` in compliance.py). After 5 days (the SLA), a simulated review desk applies the
smallest mandate amendment that makes it feasible (`clients.py: amend_for_feasibility`). It never relaxes suitability.
An escalation has a cause. "mandate" means no compliant portfolio exists, and goes through the SLA and amendment path above. "liquidity" means a compliant portfolio exists but needs more than today's participation allowance; it is sold down at the maximum pace and never amended (item 10 below).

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
- Without the RiskAgent, crash drawdown goes from 12.1% to 12.9% (p=.004).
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
| Threads for desks, processes for speed | Threads share memory, so they are where races can happen; that is what needed proving. Processes give real CPU speed (4.1× at 500 clients) | Threads only (no speed, because of the GIL); processes only (proves nothing about shared-memory safety) |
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
- Real parallel speed comes from processes: 4 shards run 500 clients 4.1× faster.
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

## Realistic trading: market impact, liquidity, settlement (item 10)

**What was built** (on by default; `realistic_execution=False` gives the old frictionless model)
1. **Big trades cost more (market impact).**
   - On top of the fee, an order of size Q in a fund that trades V dollars a day costs a fraction `Y · σ · sqrt(Q / V)` of Q.
   - σ is the fund's daily volatility (last 21 closes) and Y = 0.5. This is the standard **square-root law**: 4× the size costs 2× the rate.
   - Code: `transition.trade_cost`; coefficients in `orchestrator._impact_today`.
   - Every fund has an average daily traded value (`adv_usd` in `universe.py`), e.g. SPY-like US equity $30bn a day, the infrastructure fund $20m a day.
2. **Big trades can't always happen at once (participation limit).**
   - The firm may trade at most **10% of a fund's daily volume** per day, a common real desk rule.
   - That allowance is shared among clients **in proportion to their capital** (`book.capacity`).
   - The PM clips orders to it, and the optimiser is told how far each weight can move today (`optim.with_trade_box`).
   - Compliance has a new hard rule, `PARTICIPATION_LIMIT`, so an order above the allowance is refused, even a remediation order.
   - If a compliant portfolio exists but needs more than today's allowance (e.g. a sanctioned fund held in size), the account is escalated with **cause = "liquidity"** and sold down at the maximum pace over several days.
   - A liquidity escalation does **not** count toward the 5-day mandate-amendment SLA: the mandate is fine; only the market is slow.
3. **Withdrawals are paid in instalments** when they can't be funded in one day: the largest of 1, ½, ¼ … 1/64 that keeps the account compliant. The rest is carried to the next day (`CASH_FLOW_DEFERRED` in the ledger), and at the default size every flow is paid by the end of the run (at 100× the firm size, a small queue remains; see the capacity question).
4. **Deposits are credited the day they arrive.** They are never refused. If one pushes cash above the mandate's band, that is a passive exception, cured at the allowed pace.
5. **Settlement takes a day (T+1).**
   - Holdings change on the trade date, but the cash moves on T+1 (`pending` in the account; `transition.apply_batch`). A withdrawal is paid out T+1.
   - Interest is earned only on **settled** cash.
   - Compliance has a new hard rule, `SETTLEMENT_OVERDRAFT`: settled cash must stay ≥ 0 on every future settlement date. Example: selling a T+2 fund to buy a T+1 fund with the proceeds would overdraw on T+1, so it is refused.
6. **Integrity extends to the new data.**
   - The signed digest includes the impact coefficients, so Execution can't book at cheaper costs than Compliance approved.
   - The state hash includes pending settlements.
   - The static benchmark ignores participation limits (as before, it ignores the rules). The rules-based benchmark obeys the same limits, impact, settlement and instalments, so the fair comparison stays fair.

**Decisions and why**

| decision | why | alternative rejected |
|---|---|---|
| Square-root impact | The most robust empirical result in market microstructure (Almgren et al. 2005, Tóth et al. 2011): impact grows with the square root of size, not linearly | Linear impact: overstates big-trade costs; fixed bps: ignores size entirely |
| Y = 0.5 | Middle of the published range (≈0.3–1). Fixed before any results, and not tuned | Fitting Y to make results look good would be overfitting |
| 10% participation cap | A standard desk limit; above ~10–20% of volume, you *are* the market | No cap (unrealistic at size); 25% (aggressive) |
| Allowance split pro rata to capital, over the whole firm | Fair between clients, and it does not depend on which process a client runs in, so sharded runs stay bit-identical | First-come-first-served: depends on thread timing, so results would be non-deterministic and unfair |
| Liquidity vs mandate escalation | Different problems need different fixes: a slow market needs time, an impossible mandate needs a human. Mixing them would amend mandates that are fine | Amending the mandate after 5 days whatever the cause: changes a client's rules because the *firm* is too big |
| Never refuse a deposit | Refusing a client's money is not something a manager can do; holding cash for a few days is | Deferring deposits (tried first: a client's $3.1m was refused for weeks, which is absurd) |
| Instalments with a halving ladder | Pays as much as possible today while staying compliant; simple, cheap, deterministic | Paying everything now (would breach) or nothing until fully fundable (client waits needlessly) |
| T+1 with trade-date accounting | The US moved to T+1 in May 2024; trade-date accounting is how portfolio systems value positions | Settlement-date accounting (NAV jumps around); ignoring settlement (allows spending money you don't have yet) |
| Interest on settled cash only | A broker pays interest only on settled money | Paying interest on unsettled cash would quietly reward churning |

**Limits I admit**
- Impact is **temporary only**: the price we trade at is worse, but the market price itself does not move. Permanent impact (our selling pushing the price down for others) is ignored; the next step would be an Almgren–Chriss model.
- Volumes are fixed per fund, not varying day by day; in a crash, real volume rises (helps) and spreads widen (hurts).
- All clients trade at the same daily close; there is no intraday schedule (VWAP/TWAP).

**Questions to expect**

**Q: Why the square root?**
Big orders are filled against deeper and deeper layers of the order book, and other traders react to the flow. Many studies across markets find cost per dollar ∝ sqrt(size/volume). It is the standard model in industry pre-trade cost estimators.

**Q: How do you know impact is actually applied?**
- `tests/test_execution_realism.py` checks 4× size → 2× rate, and that value is conserved (NAV falls by exactly fees + impact).
- Execution refuses a batch whose impact coefficients differ from the ones Compliance signed.
- The capacity study shows impact per dollar traded rising with firm size.

**Q: What happens when a client must sell something that is too big to sell in a day?**
- The account is in breach (it holds something it shouldn't), so it is escalated the same day with cause "liquidity". There is no silent breach.
- Each day it sells the maximum the participation allowance permits, until clean.
- No mandate amendment, because the mandate is achievable.
- Test: `test_forced_sale_beyond_one_day_is_cured_over_days_and_never_silent` sanctions the most widely held fund in a market 1000× less liquid. It is fully sold over several days, with no buys of it and no amendment.

**Q: Isn't a breach that lasts days a failure of "zero breaches"?**
No. Real regulation treats it the same way: a forced sale must be done "as soon as reasonably practicable", not at any price. Dumping it all in one day would cost the client a lot in impact. The invariant is unchanged: never an unsuitable *trade*, never a *silent* breach.

**Q: Why share capacity by capital and not first come, first served?**
- First-come-first-served depends on which thread runs first, so results would change run to run.
- Pro rata is fair (a client with twice the money may trade twice as much).
- It uses the whole firm's capital, so splitting clients over processes gives identical results.

**Q: What does the capacity study show?** (`python -m apms.capacity`)
Same adversarial run, client capital multiplied, market volumes unchanged (RESULTS §9):
- **1× and 10× ($51m and $509m):**
  - impact is 0.5–1.3 bps per dollar traded;
  - CAGR is 15.0% in both;
  - every withdrawal is paid.
- **100× ($5bn):**
  - impact is 3.2 bps, and about 30% of all costs;
  - there are 1,599 liquidity-escalation days;
  - a $12.7m redemption queue (0.25% of AUM) is still being paid at the end.
- **1000× ($51bn):**
  - 73% of client-days are in liquidity escalation;
  - Sharpe falls from 1.26 to 1.01;
  - a $319m queue remains.
- At **every** size: 0 silent breaches, 0 unsuitable trades, 0 orders over the limit.
- **How to say it:** "the strategy has a capacity of roughly half a billion dollars in these funds; beyond that, liquidity, not the agents, is the constraint, and the system degrades safely: slower, never non-compliant."

**Q: Why T+1, and what does it change?**
- Since May 2024 US equities and ETFs settle T+1.
- It makes two things visible: you can't spend sale proceeds before they arrive, and a withdrawal reaches the client the next day.
- With every fund on the same T+1 cycle, buys and sells net on one date, so the main effect is on interest and timing. The overdraft rule matters when cycles differ (tested with a T+2 fund).

**Q: Did realism change your benchmark results?**
Very little at the default $51m firm. On seed 42:
- Baseline CAGR went from 16.7% to 16.3%.
- Crash and adversarial results are within 0.1pp.
- Over 10 seeds, every significant result stayed significant: drawdown and volatility p=.002 in all four scenarios, CAGR in crash p=.03 and adversarial p=.02.
- The rules-based benchmark carries the same frictions, so the comparison is still fair.
- Decision latency rose from about 3 ms to about 13 ms p50, because each decision now also checks the liquidity box.

## Engineering questions

**Q: Reproducibility?**
- The Docker base image is pinned by digest, and every wheel is pinned by hash (`requirements.lock`).
- The same seed always gives the same ledger hash; wall-clock time was removed from the ledger for this reason.
- BLAS threads are set to 1, which is also 8× faster for small matrices.

**Q: How is it tested?**
- 102 tests at 95% coverage: unit tests, Hypothesis property tests (random forecasts against every profile), edge cases
  (300% deposit, 99% withdrawal, −95% crash, universe collapse) and end-to-end invariant tests.
- CI runs ruff, the tests with a 90% coverage floor, and the Docker run under a 180 s timeout.

**Q: Audit trail?**
Hash-chained ledger: each entry includes the hash of the previous one, so editing, deleting or reordering anything breaks the chain.
`python -m apms verify-ledger out/adversarial/audit_ledger.jsonl`. Tamper test in `tests/test_cli.py`.

**Q: Scale to 10× clients?**
Measured, not estimated: 500 clients take 217 s in one process and 53 s on 4 (4.1×), with identical results.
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
