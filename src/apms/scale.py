"""Measured scalability: 1x vs 10x clients, single process vs sharded across processes.

  python -m apms.scale --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from .config import SimConfig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--days", type=int, default=504)
    p.add_argument("--scenario", default="adversarial")
    p.add_argument("--sizes", default="50,500", help="comma-separated client counts")
    p.add_argument("--out", default="out/scale.json")
    a = p.parse_args(argv)
    from . import runner

    results = []
    for n in (int(x) for x in a.sizes.split(",")):
        cfg = replace(SimConfig(), n_clients=n, n_days=a.days, scenario=a.scenario)
        t0 = time.perf_counter()
        single = runner.run(cfg)
        t_single = time.perf_counter() - t0
        t0 = time.perf_counter()
        shards = runner.run_sharded(cfg, a.workers)
        t_sharded = time.perf_counter() - t0
        navs_single = {b.spec.client_id: b.nav_end for b in single.books}
        navs_sharded = {b.spec.client_id: b.nav_end for s in shards for b in s.books}
        identical = navs_single == navs_sharded
        breaches = sum(s.stats["silent_breach_days"] + s.stats["unsuitable_trades"] for s in shards)
        row = {
            "clients": n, "days": a.days, "client_days": n * a.days,
            "single_process_s": round(t_single, 1), "sharded_s": round(t_sharded, 1),
            "workers": a.workers, "speedup": round(t_single / t_sharded, 2),
            "client_days_per_s_sharded": round(n * a.days / t_sharded),
            "decisions": single.stats["decisions"],
            "decision_latency_ms_p50": round(single.stats["decision_latency_ms_p50"], 2),
            "decision_latency_ms_p99": round(single.stats["decision_latency_ms_p99"], 1),
            "sharded_results_identical": identical,
            "silent_breaches_or_unsuitable_trades": breaches,
        }
        results.append(row)
        print(json.dumps(row))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if all(r["sharded_results_identical"] and r["silent_breaches_or_unsuitable_trades"] == 0
                    for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
