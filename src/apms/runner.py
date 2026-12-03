"""Wires data sources, scenario, market and orchestrator together for one run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .clients import generate_clients, load_clients
from .config import SimConfig
from .market import MarketSimulator, load_prices_csv
from .metrics import risk_calibration, risk_matched, sharpe_ci, summarise, twr_returns
from .orchestrator import Orchestrator, RunResult
from .scenarios import build_scenario
from .universe import DEFAULT_UNIVERSE, ReferenceData, load_universe


def run(cfg: SimConfig, clients_path: str | Path | None = None, universe_path: str | Path | None = None,
        prices_path: str | Path | None = None, start: str | None = None) -> RunResult:
    cfg, instruments, clients, market, scenario = prepare(cfg, clients_path, universe_path, prices_path, start)
    return Orchestrator(cfg, ReferenceData(instruments), clients, market, scenario).run()


def prepare(cfg: SimConfig, clients_path=None, universe_path=None, prices_path=None, start=None):
    """Build every input of a run once: config, instruments, clients, market path, scenario."""
    seeds = np.random.SeedSequence(cfg.seed).spawn(3)
    rng_clients, rng_scenario, rng_market = (np.random.default_rng(s) for s in seeds)
    instruments = load_universe(universe_path) if universe_path else DEFAULT_UNIVERSE
    ref = ReferenceData(instruments)
    clients = load_clients(clients_path) if clients_path else generate_clients(cfg.n_clients, rng_clients)
    if cfg.aum_scale != 1.0:
        clients = [replace(c, initial_capital=c.initial_capital * cfg.aum_scale) for c in clients]
    # Liquidity is shared across the whole firm; a shard must know the firm's total, not its own.
    cfg = replace(cfg, firm_capital=float(sum(c.initial_capital for c in clients)))
    if prices_path:
        market = load_prices_csv(prices_path, ref.tickers, cfg.n_days if start else None, start=start)
        cfg = replace(cfg, n_days=market.n_days)
        if market.rf_series is not None:
            # Evaluation only (Sharpe): the realised average rate over the window.
            # The agents see the rate one day at a time through MarketFeed.rate().
            cfg = replace(cfg, risk_free_rate=float(market.rf_series[market.burn_in:].mean()))
    scenario = build_scenario(cfg.scenario, clients, ref, cfg.n_days, rng_scenario)
    if prices_path:
        for day, shocks in scenario.price_shocks.items():
            for idx, sh in shocks.items():
                market.prices[market.burn_in + day:, idx] *= 1 + sh
        scenario.forced_regimes.clear()
    else:
        market = MarketSimulator(instruments, cfg.risk_free_rate, forced_regimes=scenario.forced_regimes,
                                 price_shocks=scenario.price_shocks).generate(cfg.n_days, cfg.burn_in_days,
                                                                              rng_market)
    return cfg, instruments, clients, market, scenario


def _run_shard(job) -> RunResult:
    cfg, instruments, clients, market, scenario = job
    return Orchestrator(cfg, ReferenceData(instruments), clients, market, scenario).run()


def run_sharded(cfg: SimConfig, workers: int, clients_path=None) -> list[RunResult]:
    """Run the book split across processes. Accounts only share read-only inputs (prices,
    reference events, forecasts), so each shard is an independent orchestrator with its
    own compliance gate and ledger; results are identical to a single-process run."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    cfg, instruments, clients, market, scenario = prepare(cfg, clients_path)
    shards = [clients[k::workers] for k in range(workers)]
    ids = [c.client_id for sh in shards for c in sh]
    # Every account lives in exactly one shard, so no two processes can ever trade it.
    assert sorted(ids) == sorted(c.client_id for c in clients) and len(set(ids)) == len(ids)
    jobs = [(cfg, instruments, sh, market, scenario) for sh in shards if sh]
    with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
        return list(pool.map(_run_shard, jobs))


def client_metrics(res: RunResult) -> list[dict]:
    rf = res.config.risk_free_rate
    rows = []
    for b in res.books:
        flows = np.array(b.flows)
        r = twr_returns(np.array(b.nav_end), flows, b.spec.initial_capital)
        rb = twr_returns(np.array(b.bench_nav), flows, b.spec.initial_capital)
        rr = twr_returns(np.array(b.rb_nav), np.array(b.rb_flows), b.spec.initial_capital)
        s, sb, sr = summarise(r, rf), summarise(rb, rf), summarise(rr, rf)
        rm = risk_matched(rr, s["volatility"], rf)
        sm = summarise(rm, rf)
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
            "matched_cagr": sm["cagr"], "matched_max_drawdown": sm["max_drawdown"],
            "calmar": s["cagr"] / s["max_drawdown"] if s["max_drawdown"] > 0 else 0.0,
            "rules_calmar": sr["cagr"] / sr["max_drawdown"] if sr["max_drawdown"] > 0 else 0.0,
            "rebalances": b.rebalances, "cures": b.cures, "escalations": b.escalations,
            "turnover": b.turnover, "costs": round(b.costs, 2),
            "breach_days": b.breach_days, "bench_breach_days": b.bench_breach_days,
            "_index": s["index"], "_bench_index": sb["index"], "_rules_index": sr["index"],
            "_r": r, "_rb": rb, "_rr": rr, "_rm": rm, "_pred": np.array(b.pred_sigma),
            "_q": np.array(b.pred_q), "_mu": np.array(b.pred_mu),
        })
    return rows


def aggregate(res: RunResult, rows: list[dict]) -> dict:
    rf = res.config.risk_free_rate
    r = np.mean([x["_r"] for x in rows], axis=0)  # equal-weight composite of client books
    rb = np.mean([x["_rb"] for x in rows], axis=0)
    rr = np.mean([x["_rr"] for x in rows], axis=0)
    rm = np.mean([x["_rm"] for x in rows], axis=0)
    sm = summarise(rm, rf)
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
        "rules_benchmark_risk_matched": {k: v for k, v in sm.items() if k != "index"},
        "clients_lower_mdd_than_risk_matched_rules": sum(
            1 for x in rows if x["max_drawdown"] < x["matched_max_drawdown"]),
        "clients_higher_cagr_than_risk_matched_rules": sum(
            1 for x in rows if x["cagr"] > x["matched_cagr"]),
        "median_calmar": float(np.median([x["calmar"] for x in rows])),
        "median_rules_calmar": float(np.median([x["rules_calmar"] for x in rows])),
        "risk_calibration": risk_calibration([x["_pred"] for x in rows], [x["_r"] for x in rows],
                                             quantiles=[x["_q"] for x in rows],
                                             means=[x["_mu"] for x in rows]),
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
