"""Ablation study: switch off one agent capability at a time, same seeds, paired comparison.

  python -m apms.ablation --seeds 10 --scenarios baseline,crash --workers 4

Variants
  full            the complete system
  no_signal       ResearchAgent momentum signal off (expected returns = prior only)
  no_risk_agent   RiskAgent off (no regime / drawdown de-risking; fixed vol target)
  no_vol_target   no volatility constraint in the optimiser (risk set only by gamma)
  rules_based     no Research, Risk or optimiser at all (the rules-based benchmark,
                  read from the full runs)
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .config import SimConfig

VARIANTS = {
    "full": {},
    "no_signal": {"use_signal": False},
    "no_risk_agent": {"use_risk_agent": False},
    "no_vol_target": {"use_vol_target": False},
}
METRICS = ("sharpe", "cagr", "max_drawdown", "volatility", "vol_target_ok", "silent_breaches")


def _one(job: tuple[str, str, int, int]) -> dict:
    from . import runner

    variant, scenario, seed, days = job
    cfg = replace(SimConfig(), scenario=scenario, seed=seed, n_days=days, **VARIANTS[variant])
    res = runner.run(cfg)
    rows = runner.client_metrics(res)
    agg = runner.aggregate(res, rows)
    out = [{
        "variant": variant, "scenario": scenario, "seed": seed,
        "sharpe": agg["composite"]["sharpe"], "cagr": agg["composite"]["cagr"],
        "max_drawdown": agg["composite"]["max_drawdown"], "volatility": agg["composite"]["volatility"],
        "vol_target_ok": agg["clients_within_110pct_vol_target"],
        "silent_breaches": res.stats["silent_breach_days"] + res.stats["unsuitable_trades"],
    }]
    if variant == "full":
        out.append({
            "variant": "rules_based", "scenario": scenario, "seed": seed,
            "sharpe": agg["rules_benchmark"]["sharpe"], "cagr": agg["rules_benchmark"]["cagr"],
            "max_drawdown": agg["rules_benchmark"]["max_drawdown"],
            "volatility": agg["rules_benchmark"]["volatility"],
            "vol_target_ok": agg["rules_clients_within_110pct_vol_target"],
            "silent_breaches": 0,
        })
    return out


def summarise(rows: list[dict], scenarios: list[str]) -> dict:
    from scipy.stats import wilcoxon

    table: dict = {}
    for sc in scenarios:
        full = {r["seed"]: r for r in rows if r["scenario"] == sc and r["variant"] == "full"}
        table[sc] = {}
        for v in ("full", *[x for x in VARIANTS if x != "full"], "rules_based"):
            rs = {r["seed"]: r for r in rows if r["scenario"] == sc and r["variant"] == v}
            seeds = sorted(set(rs) & set(full))
            entry = {}
            for m in METRICS:
                x = np.array([rs[s][m] for s in seeds], dtype=float)
                entry[m] = float(np.median(x))
                if v != "full" and m in ("sharpe", "cagr", "max_drawdown", "volatility"):
                    f = np.array([full[s][m] for s in seeds], dtype=float)
                    d = f - x
                    p = float(wilcoxon(f, x).pvalue) if np.any(d != 0) and len(d) >= 6 else 1.0
                    entry[f"{m}_full_minus_variant"] = float(np.median(d))
                    entry[f"{m}_wilcoxon_p"] = p
            entry["runs"] = len(seeds)
            table[sc][v] = entry
    return table


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--days", type=int, default=504)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--scenarios", default="baseline,crash")
    p.add_argument("--out", default="out/ablation.json")
    a = p.parse_args(argv)
    scenarios = a.scenarios.split(",")
    jobs = [(v, sc, 2000 + k, a.days) for v in VARIANTS for sc in scenarios for k in range(a.seeds)]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        rows = [r for batch in pool.map(_one, jobs) for r in batch]
    table = summarise(rows, scenarios)
    print(json.dumps(table, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": table, "runs": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
