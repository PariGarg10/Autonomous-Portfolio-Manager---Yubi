"""Capacity study: what happens to the same strategy as the firm grows (execution realism).

  python -m apms.capacity --scales 1,10,100,1000 --out out/capacity.json

Every client's capital is multiplied by ``aum_scale``; the market (prices, volumes) is not.
Market impact grows with the square root of trade size, and the 10%-of-volume participation
limit binds more often, so forced sales take several days and withdrawals are paid in
instalments. A frictionless run (no impact, no caps, no settlement lag) is the reference.
The invariant must hold at every size: 0 silent breaches, 0 unsuitable trades, 0 orders
above the participation limit.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

from .config import SimConfig


def one(job: tuple[str, float, bool, str, int, int]) -> dict:
    from . import runner

    label, scale, realistic, scenario, seed, days = job
    cfg = replace(SimConfig(), scenario=scenario, seed=seed, n_days=days, aum_scale=scale,
                  realistic_execution=realistic)
    res = runner.run(cfg)
    s = res.stats
    agg = runner.aggregate(res, runner.client_metrics(res))
    traded = max(s["traded_notional"], 1e-9)
    return {
        "run": label, "aum_scale": scale, "realistic_execution": realistic,
        "firm_aum_usd_m": round(sum(b.spec.initial_capital for b in res.books) / 1e6, 1),
        "traded_notional_usd_m": round(traded / 1e6, 1),
        "total_cost_bps_of_traded": round(s["transaction_costs"] / traded * 1e4, 2),
        "impact_bps_of_traded": round(s["impact_costs"] / traded * 1e4, 2),
        "impact_share_of_costs": round(s["impact_costs"] / max(s["transaction_costs"], 1e-9), 3),
        "liquidity_escalation_days": s["liquidity_escalation_days"],
        "withdrawal_instalment_days": s["withdrawal_instalment_days"],
        "unpaid_client_flows_at_end": round(s["unpaid_client_flows_at_end"], 2),
        "composite_cagr": round(agg["composite"]["cagr"], 4),
        "composite_sharpe": round(agg["composite"]["sharpe"], 3),
        "composite_max_drawdown": round(agg["composite"]["max_drawdown"], 4),
        "silent_breach_days": s["silent_breach_days"],
        "unsuitable_trades": s["unsuitable_trades"],
        "participation_breaches": s["participation_breaches"],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--scales", default="1,10,100,1000")
    p.add_argument("--scenario", default="adversarial")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--days", type=int, default=504)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="out/capacity.json")
    a = p.parse_args(argv)
    jobs = [("frictionless", 1.0, False, a.scenario, a.seed, a.days)]
    jobs += [(f"x{x}", float(x), True, a.scenario, a.seed, a.days) for x in a.scales.split(",")]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(one, jobs))
    for r in rows:
        print(json.dumps(r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    ok = all(r["silent_breach_days"] == 0 and r["unsuitable_trades"] == 0
             and r["participation_breaches"] == 0 for r in rows)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
