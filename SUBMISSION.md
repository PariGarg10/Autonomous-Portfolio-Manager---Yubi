**Submission Header:** Problem 5: Autonomous Portfolio Management System
**Candidate Name:** _[Full Name]_
**Institution & Roll Identifier:** _[College Name | Roll Number]_
**GitHub Repository Link:** https://github.com/PariGarg10/yubi
**Target Commit Hash:** _[SHA of the final commit]_

## 1. Problem Definition
Fifty clients each hold an Investment Policy Statement (suitability ceiling, sector exclusions, concentration cap, class bands, liquidity reserve, risk-score ceiling). Agents manage them for 504 trading days through crashes, downgrades, sanctions, profile changes and cash flows. Some events leave a mandate with no compliant portfolio at all, so the defensible invariant is: **never an unsuitable trade, and never a silent breach**.

## 2. Solution Approach with Use Case
1. Onboarding rejects any mandate that no portfolio can satisfy.
2. Daily: mark to market, apply events, decide who needs a rebalance.
3. The PM proposes; only Compliance approves; Execution books only signed batches.
4. Example: CORP_IG is downgraded and Conservative books sell it **the same day**.
5. Infeasible mandate: escalate, remediate, and a human desk amends it after 5 days.

**Trade-offs:** risk control over alpha (forecasts lean 80% on a prior); targets sit 2pp inside every limit, giving up some return to tolerate drift.

## 3. User Interface
`out/report.html`: invariant tiles, growth against both benchmarks, per-client table. Decisions go to a hash-chained ledger.

## 4. System Architecture & Technical Approach
- **Formulation:** x=[w, cash], max μᵀw − γ/2·wᵀΣw − κ‖x−x₀‖² subject to sum(x)=1, eligibility bounds, class bands, liquidity, risk score Σrᵢwᵢ ≤ cap (all linear), and the vol budget wᵀΣw ≤ σ² (convex).
- **Solvers:** SLSQP, then min-variance, then a HiGHS LP point, each with thinner buffers.
- **Estimation:** Ledoit-Wolf shrinkage plus EWMA vol (half-life 21 days).
- **Market:** 4-factor, 3-regime Markov model, Student-t(5) innovations.
- **Single source of truth:** one pure `apply_batch()` simulates for Compliance and books for Execution, so approved state equals booked state, bit for bit. An HMAC plus a digest reject forged, altered, replayed or stale batches.
- **Data:** numpy per account. BLAS threading is off: 20×20 algebra gains nothing from it (8× faster).

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:** no ineligible buy; no shorts or overdraft; approved state equals booked state; every end-of-day breach coincides with a same-day escalation; escalation streaks ≤ the 5-day SLA; the hash chain is intact; replay is deterministic (same seed, same ledger head).
**Tested (58 tests, including Hypothesis):** each rule at its boundary; forged, replayed or stale batches; value conservation; random forecasts against every profile; 300% deposits; 99% withdrawals; −95% flash crash; sanctions; fallen angels; universe collapse; infeasible overrides; lookahead; ledger tampering; random seeds end to end.

## 6. Empirical Benchmarks
4 cores, Python 3.12, 50 clients, 504 days, rf 3.5%, costs 2–50 bps; 10 unseen seeds per scenario (`make bench`). **Fair benchmark:** a rules-based model portfolio (fixed mix, same compliance gate and events, quarterly rebalance, no research, risk or optimiser agents). Agents vs that benchmark, medians, paired Wilcoxon p:

| scenario | max DD | volatility | CAGR | Sharpe |
|---|---|---|---|---|
| baseline | 11.2% vs 13.1% (p=.004) | 8.0% vs 11.8% (p=.002) | 0.8% vs 0.6% (n.s.) | n.s. |
| crash | 13.8% vs 22.3% (p=.002) | 8.4% vs 13.7% (p=.002) | −1.5% vs −5.2% (p=.04) | n.s. |
| adversarial | 13.3% vs 20.9% (p=.002) | 8.3% vs 12.6% (p=.002) | −1.6% vs −4.5% (p=.02) | n.s. |
| random | 12.9% vs 20.1% (p=.002) | 8.8% vs 13.5% (p=.002) | 1.5% vs −2.0% (n.s.) | n.s. |

All 40 runs: 0 silent breaches, 0 unsuitable trades; the rules-based benchmark also never breaches (a rule-ignoring twin: 11k–20k). Latency: p50 3 ms, p99 ≤ 59 ms. The agents' value: **significantly lower risk** and better crash returns; Sharpe not significantly different. Both Sharpes are negative: several seeds draw long bear regimes.

## 7. Trade-Off Analysis & Scalability
- A general NLP solver (SLSQP) gives flexibility at a cost: about 80% of runtime (profiled).
- A day loop is simple to verify but cannot trade intra-day.
- **At 10× clients:** runtime scales linearly (an estimated 2 min); the bottleneck is per-client SLSQP. Remedy: shard clients across processes (independent given shared forecasts), use a warm-started QP (OSQP), and cache constraints per mandate template.
- **At a 10× universe:** O(n²) covariance and O(n³) solves. Remedy: a factor covariance model.

## 8. AI Assistance Audit Log
Built with Claude Code (Anthropic). Flaws it introduced, which I diagnosed and fixed:
1. **Zero-buffer fallback:** targets sat exactly at limits and trading costs pushed them over (240 escalations). Fix: a minimal non-zero buffer.
2. **Scalar breach metric:** an unsuitable holding weighed the same as band slack, so keeping an unsuitable bond "looked better" than selling it. Fix: lexicographic comparison, suitability first (with a regression test).
3. **Calibration:** the stationary-weighted equity premium was about 1%, and vol drag made returns negative. Fix: recalibrated drifts.
4. **Non-determinism:** wall-clock time was written into the hash chain.
