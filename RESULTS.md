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
