**Submission Header:** Problem 5: Autonomous Portfolio Management System
**Candidate Name:** Pari Garg
**Institution & Roll Identifier:** VIT | 23BCB0117
**GitHub Repository Link:** https://github.com/PariGarg10/yubi
**Target Commit Hash:** _[SHA of the final commit]_

## 1. Problem Definition
Fifty clients each hold an Investment Policy Statement covering suitability, exclusions, concentration, class bands, liquidity and risk score. Agents manage them for 504 days through crashes, downgrades, sanctions, profile changes and cash flows. Some events leave a mandate with no compliant portfolio at all, so the invariant is: **never an unsuitable trade, never a silent breach**.

## 2. Solution Approach with Use Case
1. Onboarding rejects mandates no portfolio can satisfy.
2. Daily: mark to market, apply events, pick rebalances.
3. The PM proposes; only Compliance approves; Execution books only signed batches.
4. Example: when CORP_IG is downgraded, Conservative books sell it **the same day**.
5. When a mandate is infeasible, the system escalates and remediates, and after 5 days a review desk amends it.

**Trade-off:** risk control over alpha. Targets sit 2pp inside limits.

## 3. User Interface
`./run.sh` or `.\run.ps1` produces `out/report.html`, which shows invariant tiles, growth against two benchmarks, a calibration chart and a per-client table. Every decision is written to a hash-chained ledger.

## 4. System Architecture & Technical Approach
- **Formulation:** max μᵀw − γ/2·wᵀΣw − κ‖x−x₀‖², subject to linear mandate constraints (eligibility, bands, liquidity, risk score) and the vol budget wᵀΣw ≤ σ².
- **Solvers:** SLSQP, then min-variance, then a HiGHS LP point, with thinning buffers.
- **Estimation:** Ledoit-Wolf shrinkage with EWMA vol. VaR uses a Student-t whose tail dof is estimated from standardised returns.
- **Market:** 4-factor, 3-regime Markov model with t(5) shocks.
- **Single source of truth:** one pure `apply_batch()` simulates (Compliance) and books (Execution): approved state equals booked state bit for bit. HMAC plus digest rejects forged or stale batches.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:**
- no ineligible buy, short or overdraft;
- every end-of-day breach coincides with a same-day escalation, and escalations last at most the 5-day SLA;
- the ledger chain is intact and replay is deterministic.

**Concurrency:** clients are sharded across processes; the results are bit-identical to a single process (tested).

**Tested** (70 tests, 96% coverage, Hypothesis, CI with ruff): rule boundaries, forged batches, 300% deposits, 99% withdrawals, −95% crash, sanctions, fallen angels, universe collapse, lookahead, ledger tampering.

## 6. Empirical Benchmarks
50 clients, 504 days, 4 cores, costs 2–50 bps. **Fair benchmark:** a rules-based model portfolio, same compliance gate and events, no research, risk or optimiser agents. Agents vs benchmark, medians over 10 unseen seeds, paired Wilcoxon p (`make bench`):

| scenario | max DD | volatility | CAGR |
|---|---|---|---|
| baseline | 11.3% vs 13.1% (p=.004) | 8.0% vs 11.8% (p=.002) | n.s. |
| crash | 13.8% vs 22.3% (p=.002) | 8.4% vs 13.7% (p=.002) | −1.5% vs −5.2% (p=.04) |
| adversarial | 13.3% vs 20.9% (p=.002) | 8.3% vs 12.6% (p=.002) | −1.6% vs −4.5% (p=.02) |
| random | 12.9% vs 20.1% (p=.002) | 8.7% vs 13.5% (p=.002) | n.s. |

Sharpe: n.s. All 40 runs: 0 silent breaches, 0 unsuitable trades.

- **Risk-matched** (benchmark de-levered to the agents' volatility, seed-42 crash): drawdown 8.4% vs 9.4%, CAGR 13.7% vs 10.7%; 44/50 clients lower drawdown; 50/50 within vol target vs 30/50.
- **Calibration:** standardised-return std 0.96–1.04; VaR99 passes Kupiec for 50/50 clients in every scenario.
- **Ablation:** removing the RiskAgent raises crash drawdown from 12.1% to 13.0% (p=.004); removing the vol target lowers Sharpe (p=.01). The momentum signal adds nothing; this is reported, not tuned.
- **Honest loss:** in calm markets the rules-based mix earns a higher Sharpe (0.45 vs 0.38).

## 7. Trade-Off Analysis & Scalability
**Measured (`make scale`):** 50 clients take 18 s on one process, 7.5 s on four; 500 clients (10×) take 174 s and 46 s (3.8×). Decision latency: p50 3.5 ms, p99 49 ms.

**Bottlenecks:**
- SLSQP takes about 80% of runtime. A warm-started QP (OSQP) is next.
- At 10× the universe, covariance cost grows O(n²) and solves O(n³). The fix is a factor covariance model.
- A daily loop is simple to verify but cannot trade intraday.

## 8. AI Assistance Audit Log
Built with Claude Code. Flaws it introduced, which I diagnosed and fixed:
1. **Zero-buffer fallback:** costs pushed weights over limits (240 escalations). Fixed: minimal non-zero buffer.
2. **Scalar breach metric:** keeping an unsuitable bond scored as "better". Fixed with a lexicographic comparison (suitability first) plus a regression test.
3. **Mis-calibration:** the equity premium was too low, giving negative returns. Fixed by recalibrating drifts.
4. **Non-determinism:** wall-clock time was written into the hash chain. Removed.
5. **Normal VaR** under-predicted the tails (99% breaches 1.5%). Replaced with a Student-t, now 1.2%, with the Kupiec test added.
6. **Fork-based multiprocessing** risked deadlocks. Switched to spawn.
