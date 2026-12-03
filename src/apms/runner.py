"""Wires data sources, scenario, market and orchestrator together for one run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .clients import ClientSpec, generate_clients, load_clients
from .config import SimConfig
from .domain import Instrument
from .market import MarketSimulator, load_prices_csv
from .metrics import sharpe_ci, summarise, twr_returns
from .orchestrator import Orchestrator, RunResult
from .scenarios import build_scenario
from .universe import DEFAULT_UNIVERSE, ReferenceData, load_universe


def run(cfg: SimConfig, clients_path: str | Path | None = None, universe_path: str | Path | None = None,
        prices_path: str | Path | None = None) -> RunResult:
    seeds = np.random.SeedSequence(cfg.seed).spawn(3)
    rng_clients, rng_scenario, rng_market = (np.random.default_rng(s) for s in seeds)
    instruments: tuple[Instrument, ...] = load_universe(universe_path) if universe_path else DEFAULT_UNIVERSE
    ref = ReferenceData(instruments)
    clients: list[ClientSpec] = (load_clients(clients_path) if clients_path
                                 else generate_clients(cfg.n_clients, rng_clients))
    if prices_path:
        market = load_prices_csv(prices_path, ref.tickers, None)
        cfg = replace(cfg, n_days=market.n_days)
    scenario = build_scenario(cfg.scenario, clients, ref, cfg.n_days, rng_scenario)
    if prices_path:
        # Loaded prices cannot be regime-forced; price shocks are applied on top.
        for day, shocks in scenario.price_shocks.items():
            for idx, s in shocks.items():
                market.prices[market.burn_in + day:, idx] *= 1 + s
        scenario.forced_regimes.clear()
    else:
        sim = MarketSimulator(instruments, cfg.risk_free_rate, forced_regimes=scenario.forced_regimes,
                              price_shocks=scenario.price_shocks)
        market = sim.generate(cfg.n_days, cfg.burn_in_days, rng_market)
    return Orchestrator(cfg, ref, clients, market, scenario).run()


def client_metrics(res: RunResult) -> list[dict]:
    rf = res.config.risk_free_rate
    rows = []
    for b in res.books:
        flows = np.array(b.flows)
        r = twr_returns(np.array(b.nav_end), flows, b.spec.initial_capital)
        rb = twr_returns(np.array(b.bench_nav), flows, b.spec.initial_capital)
        rr = twr_returns(np.array(b.rb_nav), np.array(b.rb_flows), b.spec.initial_capital)
        s, sb, sr = summarise(r, rf), summarise(rb, rf), summarise(rr, rf)
        rows.append({
            "client_id": b.spec.client_id,
            "initial_profile": b.spec.mandate.risk_profile,
            "final_profile": b.mandate.risk_profile,
            "excluded_sectors": ";".join(sorted(b.mandate.excluded_sectors)),
            "initial_capital": round(b.spec.initial_capital, 2),
            "final_nav": round(b.nav_end[-1], 2),
            "net_flows": round(float(flows.sum()), 2),
            "cagr": s["cagr"], "volatility": s["volatility"], "sharpe": s["sharpe"],
            "sortino": s["sortino"], "max_drawdown": s["max_drawdown"],
            "target_vol": b.spec.mandate.target_vol,
            "bench_cagr": sb["cagr"], "bench_volatility": sb["volatility"],
            "bench_sharpe": sb["sharpe"], "bench_max_drawdown": sb["max_drawdown"],
            "rules_cagr": sr["cagr"], "rules_volatility": sr["volatility"],
            "rules_sharpe": sr["sharpe"], "rules_max_drawdown": sr["max_drawdown"],
            "rules_breach_days": b.rb_breach_days,
            "rebalances": b.rebalances, "cures": b.cures, "escalations": b.escalations,
            "turnover": b.turnover, "costs": round(b.costs, 2),
            "breach_days": b.breach_days, "bench_breach_days": b.bench_breach_days,
            "_index": s["index"], "_bench_index": sb["index"], "_rules_index": sr["index"],
            "_r": r, "_rb": rb, "_rr": rr,
        })
    return rows


def aggregate(res: RunResult, rows: list[dict]) -> dict:
    rf = res.config.risk_free_rate
    r = np.mean([x["_r"] for x in rows], axis=0)  # equal-weight composite of client books
    rb = np.mean([x["_rb"] for x in rows], axis=0)
    rr = np.mean([x["_rr"] for x in rows], axis=0)
    s, sb, sr = summarise(r, rf), summarise(rb, rf), summarise(rr, rf)
    lo, hi = sharpe_ci(r, rf, seed=res.config.seed)
    vol_ok = sum(1 for x in rows if x["volatility"] <= x["target_vol"] * 1.10)
    return {
        "composite": {k: v for k, v in s.items() if k != "index"},
        "composite_sharpe_95ci": [lo, hi],
        "benchmark": {k: v for k, v in sb.items() if k != "index"},
        "rules_benchmark": {k: v for k, v in sr.items() if k != "index"},
        "median_rules_sharpe": float(np.median([x["rules_sharpe"] for x in rows])),
        "median_rules_mdd": float(np.median([x["rules_max_drawdown"] for x in rows])),
        "rules_clients_within_110pct_vol_target": sum(
            1 for x in rows if x["rules_volatility"] <= x["target_vol"] * 1.10),
        "clients_lower_mdd_than_rules": sum(1 for x in rows if x["max_drawdown"] < x["rules_max_drawdown"]),
        "clients_within_110pct_vol_target": vol_ok,
        "median_client_sharpe": float(np.median([x["sharpe"] for x in rows])),
        "median_bench_sharpe": float(np.median([x["bench_sharpe"] for x in rows])),
        "median_client_mdd": float(np.median([x["max_drawdown"] for x in rows])),
        "median_bench_mdd": float(np.median([x["bench_max_drawdown"] for x in rows])),
        "_index": s["index"], "_bench_index": sb["index"], "_rules_index": sr["index"],
    }
