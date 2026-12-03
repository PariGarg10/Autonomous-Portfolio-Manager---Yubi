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
`out/report.html`: invariant tiles, growth against the benchmark with stress regimes shaded, per-client table. Every decision is in a hash-chained JSONL ledger.

## 4. System Architecture & Technical Approach
- **Formulation:** x=[w, cash], max μᵀw − γ/2·wᵀΣw − κ‖x−x₀‖² subject to sum(x)=1, eligibility bounds, class bands, liquidity, risk score Σrᵢwᵢ ≤ cap (all linear), and the vol budget wᵀΣw ≤ σ² (convex).
- **Solvers:** SLSQP, then min-variance, then a HiGHS LP point, each with thinner buffers.
- **Estimation:** Ledoit-Wolf shrinkage plus EWMA vol (half-life 21 days).
- **Market:** 4-factor, 3-regime Markov model, Student-t(5) innovations.
- **Single source of truth:** one pure `apply_batch()` simulates for Compliance and books for Execution, so approved state equals booked state, bit for bit. An HMAC plus a digest reject forged, altered, replayed or stale batches.
- **Data:** numpy per account. BLAS threading is off: 20×20 algebra gains nothing from it (8× faster).

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:** no ineligible buy; no shorts or overdraft; approved state equals booked state; every end-of-day breach coincides with a same-day escalation; escalation streaks ≤ the 5-day SLA; the hash chain is intact; replay is deterministic (same seed, same ledger head).
**Tested (57 tests, including Hypothesis):** each rule at its boundary; forged, replayed or stale batches; value conservation; random forecasts against every profile; 300% deposits; 99% withdrawals; −95% flash crash; sanctions; fallen angels; universe collapse; infeasible overrides; lookahead; ledger tampering; random seeds end to end.

## 6. Empirical Benchmarks
4 cores, Python 3.12, 50 clients, 504 days, rf 3.5%, costs 2–50 bps; 10 unseen seeds per scenario (`make bench`).

| scenario | silent breaches | unsuitable trades | bench breach-days | DD < bench | Sharpe sys/bench | max DD sys/bench |
|---|---|---|---|---|---|---|
| baseline | 0 | 0 | 11,025 | 9/10 | −0.28 / −0.22 | 11.2% / 13.0% |
| crash | 0 | 0 | 11,074 | 10/10 | −0.57 / −0.60 | 13.8% / 22.0% |
| adversarial | 0 | 0 | 17,724 | 10/10 | −0.58 / −0.57 | 13.3% / 22.0% |
| random | 0 | 0 | 19,771 | 10/10 | −0.17 / −0.37 | 12.9% / 20.2% |

Latency: p50 about 3 ms, worst p99 59 ms per client-decision; 9–15 s per run. In `random`, 2 of 10 seeds made mandates infeasible (9.5 escalated days on average, all bounded and audited). Both strategies show negative Sharpe because several seeds draw long bear regimes (up to 247 stress days). The edge is risk control, not alpha, against a static model portfolio that ignores events.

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
