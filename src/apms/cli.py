"""Command line interface.

  python -m apms run-all   [--out out] [--seed 42] [--days 504] [--clients F] [--universe F] [--prices F]
  python -m apms run       --scenario adversarial [...same options]
  python -m apms run-real  [--out out/real]   real ETF prices, 2020-21 and 2022-23, two event sets
  python -m apms generate-data --out data
  python -m apms verify-ledger out/adversarial/audit_ledger.jsonl
  python -m apms explain --ledger out/adversarial/audit_ledger.jsonl --client C017 --day 212

Exit code is 1 if any hard invariant fails (silent breach, unsuitable trade,
unapproved booking, order above the participation limit, mandate escalation
longer than the SLA, broken ledger), so CI and `make run` fail closed.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import ledger as ledger_mod
from .clients import clients_to_json, generate_clients
from .config import SimConfig
from .market import MarketSimulator, save_prices_csv
from .scenarios import SCENARIOS
from .universe import DEFAULT_UNIVERSE, universe_to_json


def _cfg(args, scenario: str) -> SimConfig:
    return replace(SimConfig(), seed=args.seed, n_days=args.days, scenario=scenario)


def _run_one(job: tuple) -> dict:
    from . import runner
    from .report import write_run

    cfg, out, clients, universe, prices, *rest = job
    start, label = rest if rest else (None, None)
    res = runner.run(cfg, clients, universe, prices, start)
    return write_run(res, Path(out) / (label or cfg.scenario).replace(" ", "_").replace("/", "_"), label)


def _passed(s: dict) -> bool:
    from .report import invariant_failures

    return not invariant_failures(s["invariants"])


def _print(s: dict) -> None:
    inv, ops, perf = s["invariants"], s["operations"], s["performance"]
    c, r = perf["composite"], perf["rules_benchmark"]
    print(f"[{s['scenario']:>11}] {'PASS' if _passed(s) else 'FAIL'}  "
          f"silent_breaches={inv['silent_breach_days']} unsuitable_trades={inv['unsuitable_trades']} "
          f"max_escalation_streak={inv['max_escalation_streak']}/{inv['escalation_sla_days']} "
          f"verifier_rejects={inv['verifier_rejections']} "
          f"escalated_days={ops['escalations']} cured={ops['passive_exceptions_cured']} | "
          f"agents vs rules-based: Sharpe {c['sharpe']:.2f}/{r['sharpe']:.2f} "
          f"MDD {c['max_drawdown']:.1%}/{r['max_drawdown']:.1%} vol {c['volatility']:.1%}/{r['volatility']:.1%} | "
          f"ignores-rules breaches={ops['benchmark_eod_breach_days']} | {ops['runtime_seconds']:.1f}s")


# Real-data windows: each has 252 trading days of look-back before it in data/real/prices.csv.
REAL_WINDOWS = {"2020-21": "2020-01-02", "2022-23": "2022-01-03"}
REAL_SCENARIOS = ("baseline", "adversarial")


def cmd_run(args, scenarios: list[str], jobs: list[tuple] | None = None) -> int:
    from .report import write_html

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if jobs is None:
        jobs = [(_cfg(args, sc), str(out), args.clients, args.universe, args.prices) for sc in scenarios]
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                                 mp_context=get_context("spawn")) as pool:
            summaries = list(pool.map(_run_one, jobs))
    else:
        summaries = [_run_one(j) for j in jobs]
    for s in summaries:
        _print(s)
    write_html(summaries, out / "report.html")
    combined = {s["scenario"]: {k: v for k, v in s.items() if not k.startswith("_")} for s in summaries}
    combined["all_invariants_hold"] = all(_passed(s) for s in summaries)
    (out / "summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"report: {out / 'report.html'}  summary: {out / 'summary.json'}")
    return 0 if combined["all_invariants_hold"] else 1


def cmd_generate(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(args.seed).spawn(3)
    clients = generate_clients(50, np.random.default_rng(seeds[0]))
    (out / "clients.json").write_text(json.dumps(clients_to_json(clients), indent=2), encoding="utf-8")
    (out / "universe.json").write_text(json.dumps(universe_to_json(DEFAULT_UNIVERSE), indent=2), encoding="utf-8")
    path = MarketSimulator(DEFAULT_UNIVERSE).generate(args.days, 252, np.random.default_rng(seeds[2]))
    save_prices_csv(out / "prices.csv", path, tuple(i.ticker for i in DEFAULT_UNIVERSE))
    print(f"wrote {out}/clients.json, universe.json, prices.csv")
    return 0


def cmd_verify(args) -> int:
    ok = ledger_mod.verify(ledger_mod.read(args.path))
    print("ledger chain valid" if ok else "LEDGER TAMPERED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="apms", description="Autonomous Portfolio Management System")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--out", default="out")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--days", type=int, default=504)
        sp.add_argument("--clients", help="clients JSON (default: 50 generated from --seed)")
        sp.add_argument("--universe", help="universe JSON (default: built-in 20 instruments)")
        sp.add_argument("--prices", help="price CSV (default: simulated from --seed)")
        sp.add_argument("--workers", type=int, default=4)

    ra = sub.add_parser("run-all", help="run every scenario and write the HTML report")
    common(ra)
    r1 = sub.add_parser("run", help="run one scenario")
    common(r1)
    r1.add_argument("--scenario", choices=SCENARIOS, default="adversarial")
    g = sub.add_parser("generate-data", help="write sample clients/universe/prices")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--days", type=int, default=504)
    rr = sub.add_parser("run-real", help="run on real ETF prices (data/real/prices.csv)")
    common(rr)
    rr.set_defaults(out="out/real", prices="data/real/prices.csv", clients="data/clients.json")
    v = sub.add_parser("verify-ledger", help="verify an audit ledger's hash chain")
    v.add_argument("path")
    ex = sub.add_parser("explain", help="one client's day from the audit ledger: events, decisions, reasons")
    ex.add_argument("--ledger", required=True)
    ex.add_argument("--client", required=True)
    ex.add_argument("--day", type=int, required=True)

    args = p.parse_args(argv)
    try:
        return _dispatch(args)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
        # Bad input files: say what is wrong instead of printing a traceback.
        print(f"input error: {e}", file=sys.stderr)
        return 2


def _dispatch(args) -> int:
    if args.cmd == "run-all":
        return cmd_run(args, list(SCENARIOS))
    if args.cmd == "run":
        return cmd_run(args, [args.scenario])
    if args.cmd == "run-real":
        jobs = [(_cfg(args, sc), args.out, args.clients, args.universe, args.prices, start, f"real {w} / {sc}")
                for w, start in REAL_WINDOWS.items() for sc in REAL_SCENARIOS]
        return cmd_run(args, [], jobs)
    if args.cmd == "generate-data":
        return cmd_generate(args)
    if args.cmd == "explain":
        from .explain import cmd_explain

        return cmd_explain(args.ledger, args.client, args.day)
    return cmd_verify(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
