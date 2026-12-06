**Submission Header:** Problem 5: Autonomous Portfolio Management System
**Candidate Name:** Pari Garg
**Institution & Roll Identifier:** VIT | 23BCB0117
**GitHub Repository Link:** https://github.com/PariGarg10/Autonomous-Portfolio-Manager---Yubi
**Target Commit Hash:** 7a7ca09c31ce34846068e5faa0cbbd1e4e9e1d37

## 1. Problem Definition
Fifty clients each hold an Investment Policy Statement (suitability, concentration, bands, liquidity, risk score). Agents manage them for 504 days through crashes, downgrades, sanctions. **Never an unsuitable trade; zero breaches whenever a compliant portfolio exists** (baseline, crash: 0 breach-days, 10/10 unseen seeds). If events make a mandate unsatisfiable, it is escalated same-day, never silent.

## 2. Solution Approach with Use Case
1. Onboarding rejects unsatisfiable mandates.
2. Daily: mark to market, apply events, rebalance.
3. The PM proposes; only Compliance approves; Execution books only signed batches.
4. Example: CORP_IG is downgraded; Conservative books sell it **the same day**.
5. Infeasible mandate: escalate naming the conflicting limits; after 5 days a review desk proposes the minimal relaxation (elastic-slack LP; client sign-off, simulated).

**Trade-off:** risk control over alpha; targets sit 2pp inside limits.

## 3. User Interface
`./run.sh` or `.\run.ps1` produces `out/report.html`: invariant tiles, benchmarks, calibration, per-client table. Every decision goes to a hash-chained ledger; `python -m apms explain` reconstructs any client-day with reason codes.

**Your own data:** `--clients`, `--universe`, `--prices` (formats and steps: README, "Run on your own data"). Stress events target roles, not tickers.

## 4. System Architecture & Technical Approach
- **Formulation:** max μᵀw − γ/2·wᵀΣw − κ‖x−x₀‖², s.t. linear mandate constraints and vol budget wᵀΣw ≤ σ².
- **Solvers:** SLSQP, then min-variance, then a HiGHS LP point, with thinning buffers.
- **Estimation:** Ledoit-Wolf, EWMA vol, Student-t VaR.
- **Market:** 4-factor, 3-regime model with t(5) shocks, or real prices.
- **Execution:** square-root impact, 10%-of-volume cap (a Compliance rule), T+1 settlement. Oversized forced sales escalate as *liquidity*.
- **Single source of truth:** one pure `apply_batch()` simulates (Compliance) and books (Execution): approved equals booked, bit for bit. HMAC rejects forged or stale batches.
- **Independent verifier:** a second implementation, sharing no code, re-checks every batch before booking. A mutation test (fees dropped from `apply_batch`) proves it catches common-mode bugs.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:**
- no ineligible buy, short, settled-cash overdraft or order above the volume cap;
- every end-of-day breach has a same-day escalation; mandate escalations last at most the 5-day SLA;
- the ledger chain is intact and replay is deterministic.

**Concurrency:** threads or processes, bit-identical for any count. Compliance signs the account-state hash; Execution books under per-account locks, rejects stale approvals, ignores re-deliveries.

**Fails closed** (fault injection): crashed agents, NaN solvers, stale feeds, duplicate events: nothing unapproved booked, breaches still escalated.

**Tested** (152 tests, 96% coverage, Hypothesis, CI): forged batches, 300% deposits, −95% crash, ledger tampering, unseen data.

## 6. Empirical Benchmarks
50 clients, 504 days, fees 2–50 bps plus impact. **Fair benchmark:** rules-based model portfolio, same compliance gate, events and frictions. Medians over 10 unseen seeds, agents vs benchmark, paired Wilcoxon p (`make bench`):

| scenario | max DD | volatility | CAGR |
|---|---|---|---|
| baseline | 11.2% vs 13.1% (p=.002) | 8.0% vs 11.9% (p=.002) | n.s. |
| crash | 13.7% vs 22.3% (p=.002) | 8.4% vs 13.7% (p=.002) | −1.6% vs −5.2% (p=.03) |
| adversarial | 13.4% vs 20.9% (p=.002) | 8.3% vs 12.6% (p=.002) | −1.6% vs −4.5% (p=.02) |
| random | 13.0% vs 20.1% (p=.002) | 8.6% vs 13.5% (p=.002) | n.s. |

Sharpe n.s. All 40 runs: 0 silent breaches, 0 unsuitable trades.

- **Risk-matched** (benchmark de-levered to agents' vol, 10 seeds): no significant difference. The gain is risk control per client, not alpha.
- **Calibration:** VaR99 passes Kupiec for 50/50 clients in every scenario.
- **Ablation:** without the RiskAgent, crash drawdown rises (p=.004); without the vol target, Sharpe falls (p=.01).
- **Capacity** (firm 1×–1000×): impact under 1.5 bps up to $0.5bn; at $51bn Sharpe 1.26→1.01. Zero breaches at every size.
- **Real prices** (ETF proxies, 2020-21, 2022-23; untuned): 0 breaches; 50/50 within vol target vs 1/50. Loss: 2020-21 lags at equal risk; VaR99 breaches ~2%.

## 7. Trade-Off Analysis & Scalability
**Measured (`make scale`):** 50 clients: 22 s on one process, 9 s on four; 500 clients: 217 s and 53 s (4.1×). Latency p50 13–18 ms.

**Bottlenecks:**
- SLSQP is ~80% of runtime; next: OSQP.
- 10× universe: O(n³) solves; fix: factor covariance.
- No intraday execution (VWAP).

## 8. AI Assistance Audit Log
Built with Claude Code. Flaws it introduced, which I fixed:
1. **Zero-buffer fallback:** costs pushed weights over limits. Fixed: non-zero buffer.
2. **Scalar breach metric:** keeping an unsuitable bond scored "better". Fixed: lexicographic comparison, suitability first.
3. **Non-determinism:** wall-clock time in the hash chain. Removed.
4. **Normal VaR** under-predicted tails; now Student-t with Kupiec tests.
5. **Vacuous property test:** random portfolios were never compliant, so 0 approvals were checked. Fixed: compliant starts plus a guard test.
