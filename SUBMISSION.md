**Submission Header:** Problem 5: Autonomous Portfolio Management System
**Candidate Name:** Pari Garg
**Institution & Roll Identifier:** VIT | 23BCB0117
**GitHub Repository Link:** https://github.com/PariGarg10/yubi
**Target Commit Hash:** _[SHA of the final commit]_

## 1. Problem Definition
Fifty clients each hold an Investment Policy Statement (suitability, exclusions, concentration, bands, liquidity, risk score). Agents manage them for 504 days through crashes, downgrades, sanctions, profile changes and cash flows. Some events leave a mandate with no compliant portfolio at all, so the invariant is: **never an unsuitable trade, never a silent breach**.

## 2. Solution Approach with Use Case
1. Onboarding rejects unsatisfiable mandates.
2. Daily: mark to market, apply events, pick rebalances.
3. The PM proposes; only Compliance approves; Execution books only signed batches.
4. Example: CORP_IG is downgraded; Conservative books sell it **the same day**.
5. Infeasible mandate: escalate, remediate; after 5 days a review desk amends it.

**Trade-off:** risk control over alpha. Targets sit 2pp inside limits.

## 3. User Interface
`./run.sh` or `.\run.ps1` produces `out/report.html`: invariant tiles, growth against two benchmarks, calibration, per-client table. Every decision goes to a hash-chained ledger.

## 4. System Architecture & Technical Approach
- **Formulation:** max μᵀw − γ/2·wᵀΣw − κ‖x−x₀‖², subject to linear mandate constraints (eligibility, bands, liquidity, risk score) and the vol budget wᵀΣw ≤ σ².
- **Solvers:** SLSQP, then min-variance, then a HiGHS LP point, with thinning buffers.
- **Estimation:** Ledoit-Wolf shrinkage with EWMA vol. VaR uses a Student-t whose tail dof is estimated from standardised returns.
- **Market:** 4-factor, 3-regime Markov model with t(5) shocks, or real prices.
- **Single source of truth:** one pure `apply_batch()` simulates (Compliance) and books (Execution): approved state equals booked state bit for bit. HMAC plus digest rejects forged or stale batches.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:**
- no ineligible buy, short or overdraft;
- every end-of-day breach coincides with a same-day escalation, and escalations last at most the 5-day SLA;
- the ledger chain is intact and replay is deterministic.

**Concurrency:** client desks run on threads (and processes); results are bit-identical for any count. Compliance signs the account-state hash; Execution books under a per-account lock, rejects stale approvals, ignores re-deliveries. Tested with 32 racing threads and doubled deliveries: no account trades twice.

**Tested** (89 tests, 95% coverage, Hypothesis, CI with ruff): rule boundaries, forged batches, 300% deposits, 99% withdrawals, −95% crash, sanctions, fallen angels, universe collapse, lookahead, ledger tampering.

## 6. Empirical Benchmarks
50 clients, 504 days, costs 2–50 bps. **Fair benchmark:** rules-based model portfolio, same compliance gate and events, no research/risk/optimiser agents. Medians over 10 unseen seeds, agents vs benchmark, paired Wilcoxon p (`make bench`):

| scenario | max DD | volatility | CAGR |
|---|---|---|---|
| baseline | 11.3% vs 13.1% (p=.004) | 8.0% vs 11.8% (p=.002) | n.s. |
| crash | 13.8% vs 22.3% (p=.002) | 8.4% vs 13.7% (p=.002) | −1.5% vs −5.2% (p=.04) |
| adversarial | 13.3% vs 20.9% (p=.002) | 8.3% vs 12.6% (p=.002) | −1.6% vs −4.5% (p=.02) |
| random | 12.9% vs 20.1% (p=.002) | 8.7% vs 13.5% (p=.002) | n.s. |

Sharpe: n.s. All 40 runs: 0 silent breaches, 0 unsuitable trades.

- **Risk-matched** (benchmark de-levered to the agents' volatility, seed-42 crash): drawdown 8.4% vs 9.4%, CAGR 13.7% vs 10.7%; 44/50 clients lower drawdown; 50/50 within vol target vs 30/50.
- **Calibration:** standardised-return std 0.96–1.04; VaR99 passes Kupiec for 50/50 clients in every scenario.
- **Ablation:** without the RiskAgent crash drawdown rises 12.1%→13.0% (p=.004); without the vol target Sharpe falls (p=.01). The momentum signal adds nothing (reported, not tuned).
- **Honest loss:** in calm markets the rules-based mix earns a higher Sharpe (0.45 vs 0.38).
- **Real prices** (`make real`; ETF proxies, 2020-21 and 2022-23; nothing tuned): 0 breaches; 50/50 clients within vol target vs 1/50. Loss: at equal risk 2020-21 lags; the RiskAgent re-risked only after a 25% rebound. VaR99 breaches ~2%.

## 7. Trade-Off Analysis & Scalability
**Measured (`make scale`):** 50 clients take 18 s on one process, 7.5 s on four; 500 clients (10×) take 174 s and 46 s (3.8×). Decision latency: p50 3.5 ms, p99 49 ms.

**Bottlenecks:**
- SLSQP is ~80% of runtime; next: warm-started QP (OSQP).
- 10× universe: covariance O(n²), solves O(n³); fix: factor covariance.
- A daily loop is simple to verify but cannot trade intraday.

## 8. AI Assistance Audit Log
Built with Claude Code. Flaws it introduced, which I diagnosed and fixed:
1. **Zero-buffer fallback:** costs pushed weights over limits (240 escalations). Fixed: non-zero buffer.
2. **Scalar breach metric:** keeping an unsuitable bond scored "better". Fixed: lexicographic comparison, suitability first.
3. **Mis-calibration:** equity premium too low. Recalibrated drifts.
4. **Non-determinism:** wall-clock time in the hash chain. Removed.
5. **Normal VaR** under-predicted tails. Replaced with Student-t, plus Kupiec tests.
6. **Fork multiprocessing** risked deadlocks; switched to spawn.
