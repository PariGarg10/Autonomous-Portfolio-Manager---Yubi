"""Smoke tests for the research entry points (bench, ablation, scale) on tiny inputs.

They check the plumbing and the gates (exit code, invariants, identical sharded results),
not the statistics, which need the full 504-day runs.
"""

import json

from apms import ablation, bench, scale


def test_bench_smoke(tmp_path):
    out = tmp_path / "bench.json"
    assert bench.main(["--seeds", "1", "--days", "40", "--workers", "1",
                       "--scenarios", "adversarial", "--out", str(out)]) == 0
    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]["adversarial"]
    assert summary["silent_breach_days_total"] == 0 and summary["unsuitable_trades_total"] == 0
    assert set(summary["vs_rules_based"]) == {"sharpe", "mdd", "vol", "cagr"}
    assert summary["vs_rules_based"]["sharpe"]["wilcoxon_p"] == 1.0  # too few runs for a test


def test_ablation_smoke(tmp_path):
    out = tmp_path / "ablation.json"
    assert ablation.main(["--seeds", "1", "--days", "40", "--workers", "2",
                          "--scenarios", "crash", "--out", str(out)]) == 0
    table = json.loads(out.read_text(encoding="utf-8"))["summary"]["crash"]
    assert set(table) == {"full", "no_signal", "no_risk_agent", "no_vol_target", "rules_based"}
    assert all(v["silent_breaches"] == 0 for v in table.values())
    assert "max_drawdown_wilcoxon_p" in table["no_risk_agent"]


def test_scale_smoke(tmp_path):
    out = tmp_path / "scale.json"
    assert scale.main(["--sizes", "6", "--days", "30", "--workers", "2", "--out", str(out)]) == 0
    (row,) = json.loads(out.read_text(encoding="utf-8"))
    assert row["sharded_results_identical"] and row["silent_breaches_or_unsuitable_trades"] == 0
