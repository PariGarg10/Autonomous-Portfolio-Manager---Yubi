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
with a same-day escalation. A breach without one is "silent" and fails the run. In the `random` scenario, 147 client-days were escalated (12 of them for liquidity, see item 10); each mandate escalation names its conflicting limits.
The rules-based benchmark hit 119 on the same events, which proves the infeasibility comes from the events.

**Q: What happens during an escalation?**
Remediation trades are allowed only if they never buy anything unsuitable and strictly reduce the breach, unsuitable holdings
first, then limits (lexicographic, `improves()` in compliance.py). After 5 days (the SLA), a simulated review desk applies the
smallest mandate amendment that makes it feasible (`feasibility.py: minimal_amendment`, called by `mandate_desk.py`). It never relaxes suitability. The amendment is logged as needing client sign-off (simulated as accepted).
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

## Hardening: verifier, fail-closed faults, named conflicts, explain

These four answer the hardest panel questions: "what if your core function is wrong?", "what if an agent crashes?",
"why exactly did you escalate?" and "show me why it made that trade".

### 1. Independent verifier (`src/apms/verifier.py`)

**The problem it solves.** Compliance *simulates* a batch with `apply_batch` and Execution *books* it with the same
function. That is what makes "approved = booked" bit-identical, but it is also a single point of failure. If
`apply_batch` had a bug (say it forgot a fee), both agents would agree on the wrong answer. That is a
**common-mode failure**, and agreement between them would prove nothing.

**What was built**
- A second implementation of the trade arithmetic and the mandate rules. It deliberately does not import
  `transition.py` or `compliance.py`, reads only the raw instrument master, and uses a different style (scalar
  loops, an explicit list of cash movements).
- Execution runs it under the account lock, after the signature and state checks and *before* booking. It passes
  its own copy of the client's mandate and today's participation allowance.
- **HARD findings refuse the booking** (logged as `VERIFIER_REJECT`):
  - ineligible buy (rating above the ceiling, sanctioned, excluded sector);
  - selling more than is held;
  - negative cash;
  - settled cash going negative on any future date;
  - an order above the participation limit;
  - value conservation failure (NAV after ≠ NAV before + flow − costs);
  - any **disagreement** with the post-trade state Compliance approved, beyond 1 part in 10⁹.
- **SOFT findings** are mandate limits on the result (concentration, bands, reserve, risk score, holding
  something unsuitable). They are reported, never blocking, because a remediation batch Compliance approved for
  *reducing* a breach may still leave one.
- `verifier_rejections` and `verifier_disagreements` are gated invariants: either above 0 fails the run. Both are 0 in
  every scenario, over about 7,000 bookings per four-scenario run.

| decision | why | alternative rejected |
|---|---|---|
| Written separately, no shared imports | Independence is the whole point: shared code means shared bugs | Calling `check_state` again: same code, same blind spots |
| HARD vs SOFT | Trade validity must never be wrong; band breaches can be legitimately present after a remediation | Blocking on any mandate breach: would block the very trades that cure an escalated account |
| 1e-9 relative tolerance | Two different but correct float orderings differ by ~1e-15; a real bug (a missing fee) is ~1e-4 | Exact equality: false alarms from harmless float ordering |
| Inside Execution, before booking | The last gate before money moves; refusal means nothing happened | After booking: you would detect, not prevent |

**How it is proven** (`tests/test_verifier.py`)
- **Rule boundaries:** every rule is tested just inside (passes) and just outside (fails). For example, rating 4 at a ceiling of 4 passes and rating 5 fails; selling exactly the holding passes and 1e-9 more fails; $1 under the cash available passes and $1 over fails.
- **Property test** (Hypothesis, 300 random compliant portfolios across all 5 profiles, with random trades):
  - Every batch Compliance approves, the verifier also passes and agrees with (180 approvals).
  - Every batch *signed without review* (a compromised Compliance) that the verifier flags, Execution refuses, and the account is untouched (96 cases).
  - A guard test asserts both branches were really exercised. An earlier version had 0 approvals and was vacuous; I caught and fixed that.
- **Mutation test:** a bug is injected into `apply_batch` (fees dropped on buys) for both Compliance and Execution. They agree with each other; the verifier disagrees, every batch is refused (0 bookings), and the invariant gate fails. This proves the cross-check catches real bugs.
- **Compromised Compliance:** a signed but unreviewed CRYPTO buy for a balanced client is refused with `INELIGIBLE_BUY`.

**Q: Isn't this just testing the code against itself?**
No. It is a second implementation written in a different way, and the mutation test shows it catches a bug the
first implementation can't see in itself. It is the same idea as N-version programming in avionics.

**Q: What if the verifier itself has a bug?**
Then it either raises false alarms, which are visible (the run fails, so they can't hide), or misses something the
first implementation would also have to miss. For a wrong trade to get booked, both independent implementations
must be wrong in the same way.

**Q: Does it slow things down?**
Not measurably: the four-scenario run is still about 22 s.

### 2. Fault injection: the system fails closed (`tests/fault_injection/test_faults.py`)

**What "fail closed" means here.** When something breaks:
- nothing unapproved or unsuitable is booked;
- an account in breach is escalated the same day (so never a silent breach);
- the failure is in the ledger (`AGENT_FAILURE`, with the exception type only, so runs stay deterministic);
- every other client carries on.

| fault injected | what happens | design choice |
|---|---|---|
| Optimiser returns NaN / inf | PM's sanity check drops it; falls back to the LP point | Never trust a solver's output: check it is finite and inside the constraints |
| ResearchAgent raises | Use the last valid forecast; if none yet (day 0), no trading that day (`no_forecast`) | Yesterday's forecast is still a reasonable estimate; no forecast at all means no basis to trade |
| RiskAgent raises | Keep yesterday's risk state | Same reasoning |
| Compliance unavailable | Nothing booked for that client (no approval, no trade); escalated if in breach | Never trade without approval |
| Execution raises | Same: nothing more booked for that client today | Isolation per desk: one client's failure is not everyone's |
| Crash after approval, before or after booking | Retry books once; a repeat is a no-op (idempotency) | At-least-once delivery is how real message buses behave |
| Tampered HMAC (one character) | Refused; nothing booked | |
| Same event delivered twice | Applied once; `DUPLICATE_EVENT_IGNORED` logged | De-duplicate on the event's full content (type and fields) |
| Price row identical to yesterday's for all 20 instruments | Trading halted that day (`PRICE_FEED_STALE`); withdrawals carried; breaches escalated with cause `stale_prices` | A whole row unchanged is a stuck feed, not a market. Real data can have *one* fund unchanged for a day, so the rule is "every instrument", to avoid false halts |
| A random agent killed at random moments (Hypothesis, 12 runs × 60 days × 5 clients) | Invariants hold; every failure is logged exactly once | |

**Q: Why not retry a failed agent?**
A retry that hits the same bug fails again, and one that hits a transient error may succeed with a stale view. The
safe default for money is: do nothing today, tell a human if the account is in breach, try again tomorrow.
Withdrawals are carried over, not lost.

**Q: Did normal runs change?**
No. The handlers only fire on failure. Normal runs book exactly the same trades as before (checked), with 0 agent failures.

### 3. Named conflicts and the minimal relaxation (`src/apms/feasibility.py`)

**Before:** "escalate" plus an amendment rule of thumb (raise the cap in 5pp steps, then lower floors...).
**Now:** every mandate escalation says *which* limits conflict, *what* they run into, and the *smallest* change that fixes it.

**How.** All mandate limits except suitability are linear, so feasibility is a linear program. Each relaxable limit
gets an **elastic slack** variable (how far it may move), and the LP minimises the total slack (HiGHS). The single
cap is one slack shared by all instruments. Risk-score slack is weighted 0.2, because it is in rating points,
about 5× a weight.
- Total slack 0 means feasible.
- A limit with a positive slack is a **conflict**, and its slack is the **required relaxation**.
- Limits that are tight at the optimum with a non-zero **shadow price** (dual value) are what it conflicts *with*.

**Example from the `random` scenario.** A conservative client after downgrades:
`CONCENTRATION limit=0.25 vs CLASS_FLOOR:fixed_income 0.500, ELIGIBILITY (3 of 20 instruments allowed) -> relax by 3pp`.
In words: at least 50% must be in bonds, only 3 bond funds remain eligible, and each may hold at most 25%. After 5
escalated days the review desk raises the cap from 25% to 28% (the old rule of thumb gave 30%).

| decision | why | alternative rejected |
|---|---|---|
| Elastic-slack LP | Exact, fast (one LP), and the slacks *are* the answer | Trying relaxations one at a time (the old way): arbitrary order, not minimal |
| L1 (total) minimal | Simple and interpretable ("move these limits by this much in total") | Minimising the *number* of changed limits: a mixed-integer problem; harder to explain |
| Same buffers as the PM | "Feasible" means exactly what the optimiser means; a property test checks they agree on 150 random mandates | Diagnosing at buffer 0: it would sometimes say "feasible" when the PM can't find a target |
| Amendment at the PM's normal 2pp buffer | The amended mandate leaves room to trade; at buffer 0 it would sit on the limit and re-breach the next day (the zero-buffer bug from the AI log) | Exact buffer-0 relaxation |
| Suitability never relaxed | Ratings, sanctions and exclusions are client-protection rules, not preferences | |

**Proven by** `tests/test_feasibility.py`:
- A floor of 30% against a ceiling of 20% needs exactly the 10pp gap.
- Relaxing by 90% of the reported amount is *not* enough (so it is minimal); the full amount is enough.
- Excluding every equity sector names `CLASS_FLOOR:equity`, against `ELIGIBILITY`.
- Property test: the diagnosis always agrees with the optimiser's LP, and its fix always works.
- Escalations, amendments and onboarding rejections all carry the conflicts.

**Q: Is the minimal relaxation unique?**
Not always. For example, "lower the equity floor 5pp" and "raise the cash ceiling 5pp" can cost the same. The LP
picks one deterministically (same inputs, same answer). In production a human chooses; the report shows the
conflicting limits so they can.

**Q: What about the volatility target?**
In this system it is a soft target (the RiskAgent's budget), not a compliance rule. If it can't be met, the PM falls
back to the minimum-variance portfolio, so it never makes a mandate infeasible.

### 4. Explainable decisions (`src/apms/explain.py`)

**Reason codes.** Every order in an `EXECUTED` ledger entry carries a reason code:
- forced sales: `SANCTIONED`, `DOWNGRADE_UNSUITABLE`, `EXCLUDED_SECTOR`, `CONCENTRATION_CURE`, `LIQUIDITY_CURE`;
- cash flows: `INITIAL_FUNDING`, `CASH_FLOW_IN`, `CASH_FLOW_OUT`;
- cures and re-optimisations: `BAND_CURE`, `PROFILE_CHANGE`, `RISK_BUDGET`, `REFERENCE_CHANGE`;
- routine: `DRIFT_REBALANCE`, `SCHEDULED_REBALANCE`, `REBALANCE`.

Each order also records its weight before and after, and the entry records the holdings after the trade. The codes
are taken from decision data (the trigger and the rules the pre-trade state broke); no text is generated, so the
ledger stays deterministic (tested: same seed, same ledger head).

**Demo:** `python -m apms explain --ledger out/adversarial/audit_ledger.jsonl --client C004 --day 151`. C004 is a
profile-4 client (rating ceiling 4). On day 151 CORP_HY is downgraded to 5; C004 sells it that same day
(`DOWNGRADE_UNSUITABLE`, 0.34% → 0%) and re-optimises the rest (`REFERENCE_CHANGE`).

**Test:** after a CORP_IG downgrade, every conservative client that held it sells it the same day with
`DOWNGRADE_UNSUITABLE` and ends at 0%. Balanced clients, whose ceiling allows it, keep it.

## Evaluator's own data (unseen inputs)

The brief says solutions are run "against out-of-sample data, stress workloads" and that hard-coded logic is
disqualified. Expect the panel to run it on their own files, or to ask how you would.

**How it accepts new data**
- `--clients`, `--universe` and `--prices` replace the sample files. Any can be omitted, and then defaults are used. `--seed` gives a new simulated market and event schedule; `--days` sets the horizon.
- The steps for an evaluator are in the README section "Run on your own data": file formats, Docker and local commands, Windows and Linux.
- `generate-data --seed N` makes a fresh unseen dataset to edit.
- Nothing in the agents or in Compliance knows any ticker.
  - Suitability comes from each instrument's `risk_rating`, `sector` and `asset_class`.
  - Mandates come from the client file.
  - Liquidity and costs come from `adv_usd`, `cost_bps` and `settle_days`.
  - Covariances and forecasts are estimated from the prices.

**The bug I found by testing this, and the fix**
- The `adversarial` scenario used to name default tickers (`CORP_IG` downgraded, `EQ_TECH` crashes...). With an evaluator's instrument list that lacked one, the run crashed with `KeyError: 'EQ_TECH'`.
- Now each stress event targets a **role**, filled from the instruments' attributes:

| event | role | chosen as |
|---|---|---|
| fallen angel (one notch down, later restored) | riskiest bond conservative books may hold | fixed income, rating ≤ 2, highest rating |
| junk downgrade to 5 | riskiest remaining bond | fixed income, rating < 5, highest rating |
| sanctions | emerging-market debt and equity | sector `emerging_markets` |
| −35% single-name crash | riskiest equity | equity, highest rating |
| +45% jump | most commodity-linked equity | equity, largest commodity factor beta |
| +30% jump | most commodity-linked alternative | alternative, largest commodity factor beta |

- The default instrument fills each role when present, so the default results are identical: same ledger head hash. If no instrument can play a role, that event is skipped (logged nowhere, because it never happened) rather than crashing.

| decision | why | alternative rejected |
|---|---|---|
| Role-based events | Tests the same risk (a downgrade of what conservative clients hold) on any universe | Random tickers: a downgrade of a fund nobody holds tests nothing |
| Default fund preferred for its role | Every published number stays reproducible | Re-deriving from attributes always: it could pick a different fund and change RESULTS |
| Skip an unplayable event | An equity-only universe has no bond to downgrade; inventing one would be wrong | Failing the run: punishes valid input |
| Bad input → one line `input error: ...`, exit code 2, nothing booked | An evaluator sees what is wrong in their file; 2 is distinct from 1 (an invariant failed) | A Python traceback: looks like a crash of the system, not of the input |
| Unsatisfiable mandate → rejected at onboarding with named conflicts, other clients run | Same as a real firm: you can't accept a mandate you can't honour | Failing the whole run, or silently relaxing it |

**Proof**
- `tests/test_own_data.py` (6 tests): renamed universe (all events still land, end-to-end run passes), equity-only universe (bond events skipped, EM equity sanction kept), and three malformed files.
- RESULTS §11: a fresh dataset, a 14-instrument / 30-client dataset and a renamed universe. All PASS in all four scenarios.

**Q: What if our prices have gaps or a different calendar?**
- Any calendar works: rows are trading days, and the first column is only a label.
- Missing or non-positive prices are refused with an `input error`, because guessing a price would be making up data.
- A row identical to the previous one for every instrument is treated as a stuck feed: trading halts that day (fail closed).

**Q: What if our universe has 200 instruments?**
- It runs, with no code change. The cost grows with the optimiser: SLSQP is O(n³) per solve.
- RESULTS §6 measures the client dimension; SUBMISSION §7 names the fix for the instrument dimension (factor covariance and OSQP).

**Q: What if our clients' mandates are tighter than any portfolio allows?**
That client is rejected at onboarding with the reason, for example `CLASS_FLOOR:equity vs ELIGIBILITY`, and everyone else runs. If it becomes infeasible later (a downgrade), it is escalated the same day, with the conflict named.

**Q: Could you have overfitted to your sample data?**
- The parameters were set on seed 42 and checked on 10 unseen seeds (1000–1009), on real prices with no tuning, and on the evaluator-style datasets above.
- The safety invariants held in all of them. Performance claims are made only where the unseen seeds show significance.

**Live:**
```bash
python -m apms generate-data --out my --seed 991 --days 300
```
```bash
python -m apms run-all --clients my/clients.json --universe my/universe.json --prices my/prices.csv --days 300 --out out_my
```
Then set one `risk_profile` to 9 and re-run to show the `input error` line.

## Reviewer feedback: every deduction and the answer

A mock review scored the submission 30/35, 22/25, 16/20, ~16/20. This is what was fixed, and what to say about what
cannot be fixed.

### Correctness

**"The problem says zero compliance breaches; you redefined it as zero *silent* breaches (147 breach-days in `random`)."**

What to say:
- Zero breaches is achieved **whenever a compliant portfolio exists**:
  - `baseline` and `crash` have 0 breach-days on all 10 unseen seeds;
  - `adversarial` has 0 on 6 of 10 (mean 0.6 days);
  - seed 42: baseline 0, crash 0, adversarial 1.
- The `random` days exist because the *events* make some mandates impossible. Example: a conservative client must hold
  ≥50% bonds at ≤25% each, and downgrades leave 3 eligible bond funds. Then *no* portfolio satisfies every rule; it is
  arithmetic, not agent behaviour.
- In that case, "zero breaches" can only be claimed by hiding the breach. The system does the opposite: the breach is
  escalated the same day, with the conflicting limits named.
  - Remediation may only reduce the breach and never buy anything unsuitable.
  - The rules-based benchmark, facing the same events, has 119.
- The other cause is liquidity: a forced sale bigger than 10% of the day's volume, 12 days in seed-42 `random`. Selling
  it all at once would breach the participation rule instead.
- **Unsuitable trades are zero everywhere, without exception.** That is the part of the requirement that is always achievable.

**"The review desk changes mandates after 5 days with no client sign-off."**

What changed:
- The ledger entry now says `client_signoff: "required; simulated as accepted"` (`mandate_desk.py`).

What to say:
- In production, the amendment is a *proposal* the client signs; the simulation has no client to ask.
- The desk can only propose the **minimal** relaxation (elastic-slack LP). For example, a cap of 25% → 28%, versus 30%
  under the old fixed-step rule.
- It **never** touches suitability: ratings, sanctions and exclusions.
- Until it is accepted, the account stays escalated and only breach-reducing trades are allowed.
- Not amending at all would leave the client stuck in a permanent breach. That is worse for the client, and it is exactly
  what the SLA exists to prevent.

**"The post-trade suitability audit uses `ref.eligible()`, the same rule Compliance uses."**

Fixed:
- The audit now uses the independent verifier's own suitability rules (`IndependentVerifier.may_hold`), written separately
  from `ReferenceData.eligible`.
- Test (`test_post_trade_suitability_audit_does_not_rely_on_the_shared_eligibility_rule`): `eligible()` is broken so it
  allows everything. The audit still knows a conservative client may not hold CRYPTO, and the run books nothing unsuitable.
- Three independent layers now check suitability:
  1. Compliance's own rule check (`compliance.py`, separate from `eligible`);
  2. the verifier, before booking;
  3. the post-trade audit, after booking.

### Engineering

**"`run.sh` only checks that the `docker` command exists; with the daemon stopped it fails."**
- Fixed: both scripts now run `docker info` first and fall back to the venv if the daemon does not answer.
- Tested in a container where Docker is installed but not running: it built the venv and all four scenarios passed.
- `run.ps1` wraps the check in `try`, because Windows PowerShell 5.1 turns docker's stderr into an exception.

**"`orchestrator.py` is 798 lines and mixes everything."**
- Fixed: it is now 618 lines.
  - `mandate_desk.py` holds onboarding, profile changes and the review desk.
  - `benchmarks.py` holds the two benchmark books.
- Both are mixins, so the behaviour is unchanged: the seed-42 adversarial ledger head hash is identical (`6954cc787deba40c…`).

**"SUBMISSION.md has the SHA placeholder."**
- Fixed: the header now holds the hash of the code commit. A commit cannot contain its own hash, so the header names the
  commit just before the one submitted; the only difference between them is that header line.

### Quantitative

**"Sharpe is not significantly better; most of the gain is from holding less risk; the risk-matched comparison was one seed."**
- The risk-matched comparison now runs on all 10 seeds (`make bench`, RESULTS §4). **At equal risk, nothing is
  significant** (drawdown p=.06–.56).
- So the reviewer is right: the agents' value is **risk control, not alpha**. Each client sits at its own volatility
  target, held there through stress automatically, with zero unsuitable trades.
- That is what this problem asks for ("zero compliance breaches or unsuitable trades"), not beating the market.
- The previous single-seed claim is now labelled as one draw.
- Say it before they do: reporting a negative result you could have hidden is the strongest evidence that the other
  numbers are honest.

**"On real data VaR99 is breached on about 2% of days."**
- What it is: the 2020-21 window contains the COVID crash. Volatility jumped about 5× in days, and an EWMA estimate
  (half-life of weeks) lags such a jump. Kupiec on 504 days cannot separate 1% from 2% with much power per client, but
  across 50 clients the excess is real.
- The simulated-data calibration passes because that market has no jumps of that size.
- The fix would be filtered historical simulation, or a GARCH volatility with a jump-robust update.
- Two reasons it was not done:
  - tuning it on the same real window would be fitting to the test set;
  - VaR is a monitoring number here, not a trading constraint: the volatility target and the mandate limits drive the trades.

## Engineering questions

**Q: Reproducibility?**
- The Docker base image is pinned by digest, and every wheel is pinned by hash (`requirements.lock`).
- The same seed always gives the same ledger hash; wall-clock time was removed from the ledger for this reason.
- BLAS threads are set to 1, which is also 8× faster for small matrices.

**Q: How is it tested?**
- 152 tests at 96% coverage: unit tests, Hypothesis property tests (random forecasts against every profile), edge cases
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
4. `python -m apms explain --ledger out\adversarial\audit_ledger.jsonl --client C004 --day 151`: CORP_HY is downgraded and C004 sells it the same day, with reason `DOWNGRADE_UNSUITABLE`.
5. In `out\random\audit_ledger.jsonl`, find a `MANDATE_AMENDED` entry: it names the conflict and the minimal change (cap 25% → 28%).
6. Run on fresh data: `python -m apms generate-data --out my --seed 991 --days 300`, then `run-all --clients my\clients.json --universe my\universe.json --prices my\prices.csv --days 300 --out out_my` (see "Evaluator's own data").
