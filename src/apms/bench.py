"""Benchmark: many out-of-sample seeds per scenario, invariants and distribution of results.

  python -m apms.bench --seeds 20 --workers 4
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from .config import SimConfig


def _one(args: tuple[str, int, int]) -> dict:
    from . import runner

    scenario, seed, days = args
    res = runner.run(replace(SimConfig(), scenario=scenario, seed=seed, n_days=days))
    rows = runner.client_metrics(res)
    agg = runner.aggregate(res, rows)
    s = res.stats
    return {
        "scenario": scenario, "seed": seed,
        "silent_breach_days": s["silent_breach_days"], "eod_breach_days": s["eod_breach_days"],
        "unsuitable_trades": s["unsuitable_trades"], "escalations": s["escalations"],
        "amendments": s["mandate_amendments"], "cured": s["passive_exceptions_cured"],
        "bench_breach_days": s["benchmark_eod_breach_days"],
        "sharpe": agg["composite"]["sharpe"], "bench_sharpe": agg["benchmark"]["sharpe"],
        "mdd": agg["composite"]["max_drawdown"], "bench_mdd": agg["benchmark"]["max_drawdown"],
        "rules_sharpe": agg["rules_benchmark"]["sharpe"], "rules_mdd": agg["rules_benchmark"]["max_drawdown"],
        "rules_vol": agg["rules_benchmark"]["volatility"], "vol": agg["composite"]["volatility"],
        "rules_cagr": agg["rules_benchmark"]["cagr"],
        # The rules-based portfolio de-levered with cash to the agents' realised volatility (equal risk).
        "rm_mdd": agg["rules_benchmark_risk_matched"]["max_drawdown"],
        "rm_cagr": agg["rules_benchmark_risk_matched"]["cagr"],
        "rm_sharpe": agg["rules_benchmark_risk_matched"]["sharpe"],
        "rules_breach_days": s["rules_benchmark_eod_breach_days"],
        "cagr": agg["composite"]["cagr"], "vol_ok": agg["clients_within_110pct_vol_target"],
        "runtime_s": s["runtime_seconds"], "p50_ms": s["decision_latency_ms_p50"],
        "p99_ms": s["decision_latency_ms_p99"], "decisions": s["decisions"],
        "cost_bps_of_aum": s["transaction_costs"] / sum(b.spec.initial_capital for b in res.books) * 1e4,
    }


def _paired(col, *names) -> dict:
    """Agents vs rules-based benchmark on the same seeds: medians, win count, Wilcoxon p-value."""
    from scipy.stats import wilcoxon

    out = {}
    for a, b in zip(names[::2], names[1::2], strict=True):
        x, y = col(a), col(b)
        d = x - y
        p = float(wilcoxon(x, y).pvalue) if np.any(d != 0) and len(d) >= 6 else 1.0
        out[a] = {"agents_median": float(np.median(x)), "rules_median": float(np.median(y)),
                  "median_difference": float(np.median(d)),
                  "agents_higher_runs": int((d > 0).sum()), "runs": len(d), "wilcoxon_p": p}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--days", type=int, default=504)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--scenarios", default="baseline,crash,adversarial,random")
    p.add_argument("--out", default="out/bench.json")
    a = p.parse_args(argv)
    jobs = [(sc, 1000 + k, a.days) for sc in a.scenarios.split(",") for k in range(a.seeds)]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(_one, jobs))
    table = {}
    for sc in a.scenarios.split(","):
        r = [x for x in rows if x["scenario"] == sc]

        def col(k: str, r: list[dict] = r) -> np.ndarray:
            return np.array([x[k] for x in r], dtype=float)

        table[sc] = {
            "runs": len(r),
            "silent_breach_days_total": int(col("silent_breach_days").sum()),
            "unsuitable_trades_total": int(col("unsuitable_trades").sum()),
            "runs_with_zero_breach_days": int((col("eod_breach_days") == 0).sum()),
            "escalated_days_mean": float(col("escalations").mean()),
            "bench_breach_days_mean": float(col("bench_breach_days").mean()),
            "sharpe_median": float(np.median(col("sharpe"))),
            "bench_sharpe_median": float(np.median(col("bench_sharpe"))),
            "sharpe_beats_bench_runs": int((col("sharpe") > col("bench_sharpe")).sum()),
            "mdd_median": float(np.median(col("mdd"))),
            "bench_mdd_median": float(np.median(col("bench_mdd"))),
            "mdd_below_bench_runs": int((col("mdd") < col("bench_mdd")).sum()),
            "cagr_median": float(np.median(col("cagr"))),
            "vs_rules_based": _paired(col, "sharpe", "rules_sharpe", "mdd", "rules_mdd", "vol", "rules_vol",
                                      "cagr", "rules_cagr"),
            "vs_rules_based_risk_matched": _paired(col, "mdd", "rm_mdd", "cagr", "rm_cagr", "sharpe", "rm_sharpe"),
            "rules_breach_days_mean": float(col("rules_breach_days").mean()),
            "clients_within_vol_target_median": float(np.median(col("vol_ok"))),
            "decision_latency_ms_p50_median": float(np.median(col("p50_ms"))),
            "decision_latency_ms_p99_max": float(col("p99_ms").max()),
            "runtime_s_median": float(np.median(col("runtime_s"))),
            "costs_bps_of_initial_aum_median": float(np.median(col("cost_bps_of_aum"))),
        }
    print(json.dumps(table, indent=2))
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": table, "runs": rows}, indent=2), encoding="utf-8")
    ok = all(v["silent_breach_days_total"] == 0 and v["unsuitable_trades_total"] == 0 for v in table.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
