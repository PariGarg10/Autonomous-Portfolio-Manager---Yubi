"""Writes run artefacts: summary.json, client_metrics.csv, audit_ledger.jsonl, report.html."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import numpy as np

from .ledger import verify
from .orchestrator import RunResult
from .runner import aggregate, client_metrics


def _num(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def invariant_failures(inv: dict) -> list[str]:
    """Every hard invariant of a run; an empty list means PASS. Used by the CLI exit code and the report."""
    checks = {
        "silent breach-days": inv["silent_breach_days"] == 0,
        "unsuitable trades": inv["unsuitable_trades"] == 0,
        "unapproved or negative bookings": inv["unapproved_or_negative_bookings"] == 0,
        "orders above the participation limit": inv.get("participation_breaches", 0) == 0,
        "independent verifier rejections": inv.get("verifier_rejections", 0) == 0,
        "verifier disagreements with the approved state": inv.get("verifier_disagreements", 0) == 0,
        "mandate escalation streak beyond the SLA":
            inv.get("max_escalation_streak", 0) <= inv.get("escalation_sla_days", 5),
        "ledger chain": inv["ledger_chain_valid"],
    }
    return [name for name, ok in checks.items() if not ok]


def write_run(res: RunResult, out: Path, label: str | None = None) -> dict:
    """Persist one scenario run and return a JSON-safe summary (used by the HTML report)."""
    out.mkdir(parents=True, exist_ok=True)
    rows = client_metrics(res)
    agg = aggregate(res, rows)
    res.ledger.write(out / "audit_ledger.jsonl")
    public_rows = [{k: _num(v) for k, v in r.items() if not k.startswith("_")} for r in rows]
    with open(out / "client_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(public_rows[0].keys()))
        w.writeheader()
        w.writerows(public_rows)
    summary = {
        "scenario": label or res.scenario.name,
        "scenario_events": res.scenario.describe(),
        "config": res.config.to_dict(),
        "invariants": {
            "silent_breach_days": res.stats["silent_breach_days"],
            "eod_breach_days": res.stats["eod_breach_days"],
            "unsuitable_trades": res.stats["unsuitable_trades"],
            "unapproved_or_negative_bookings": res.stats["unapproved_or_negative_bookings"],
            "participation_breaches": res.stats["participation_breaches"],
            "verifier_checks": res.stats["verifier_checks"],
            "verifier_rejections": res.stats["verifier_rejections"],
            "verifier_disagreements": res.stats["verifier_disagreements"],
            "max_escalation_streak": res.stats["max_escalation_streak"],
            "escalation_sla_days": res.stats["escalation_sla_days"],
            "ledger_chain_valid": verify(res.ledger.entries),
            "ledger_head": res.ledger.head,
        },
        "operations": {k: _num(v) for k, v in res.stats.items()},
        "performance": {k: _num(v) if not isinstance(v, dict) else {a: _num(b) for a, b in v.items()}
                        for k, v in agg.items() if not k.startswith("_")},
        "rejected_clients": res.rejected_clients,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_num), encoding="utf-8")
    summary["_index"] = [float(x) for x in agg["_index"]]
    summary["_bench_index"] = [float(x) for x in agg["_bench_index"]]
    summary["_rules_index"] = [float(x) for x in agg["_rules_index"]]
    summary["_regimes"] = [int(x) for x in res.regimes]
    summary["_rows"] = public_rows
    return summary


# ------------------------------------------------------------------- HTML

def _line_chart(series: dict[str, list[float]], regimes: list[int], w: int = 760, h: int = 240) -> str:
    colors = {"Agent system": "#2563eb", "Rules-based model portfolio": "#16a34a",
              "Static portfolio (ignores rules)": "#9ca3af"}
    allv = np.concatenate([np.asarray(v) for v in series.values()])
    lo, hi = float(allv.min()), float(allv.max())
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    n = max(len(v) for v in series.values())
    ml, mb, mt = 48, 24, 10

    def xy(i, v):
        return ml + (w - ml - 10) * i / max(n - 1, 1), mt + (h - mt - mb) * (1 - (v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Composite growth of 1">']
    # stress shading
    i = 0
    while i < len(regimes):
        if regimes[i] == 1:
            j = i
            while j < len(regimes) and regimes[j] == 1:
                j += 1
            x0, _ = xy(i, lo)
            x1, _ = xy(j - 1, lo)
            parts.append(f'<rect x="{x0:.1f}" y="{mt}" width="{max(x1 - x0, 1):.1f}" '
                         f'height="{h - mt - mb}" fill="#fde2e2"><title>stress regime</title></rect>')
            i = j
        else:
            i += 1
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        _, y = xy(0, v)
        parts.append(f'<line x1="{ml}" x2="{w - 10}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eef0f3"/>'
                     f'<text x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{v:.2f}</text>')
    for name, vals in series.items():
        pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in (xy(i, v) for i, v in enumerate(vals)))
        parts.append(f'<polyline fill="none" stroke="{colors.get(name, "#111")}" stroke-width="2" points="{pts}"/>')
    parts.append(f'<text x="{ml}" y="{h - 6}" font-size="11" fill="#6b7280">day 0</text>'
                 f'<text x="{w - 10}" y="{h - 6}" font-size="11" fill="#6b7280" text-anchor="end">day {n}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _calibration_chart(curve: list[dict], size: int = 260) -> str:
    if not curve:
        return ""
    hi = max(max(c["predicted_vol"], c["realised_vol"]) for c in curve) * 1.1
    m = 36

    def xy(px, py):
        return m + (size - m - 8) * px / hi, size - m - (size - m - 8) * py / hi

    x0, y0 = xy(0, 0)
    x1, y1 = xy(hi, hi)
    parts = [f'<svg viewBox="0 0 {size} {size}" style="max-width:{size}px" role="img" '
             f'aria-label="Predicted versus realised volatility">',
             f'<line x1="{x0}" y1="{y0}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#d1d5db" stroke-dasharray="4 3"/>']
    for k in range(5):
        v = hi * k / 4
        x, _ = xy(v, 0)
        _, y = xy(0, v)
        parts.append(f'<text x="{x:.1f}" y="{size - m + 14}" font-size="10" text-anchor="middle" fill="#6b7280">{v:.0%}</text>'
                     f'<text x="{m - 4}" y="{y + 3:.1f}" font-size="10" text-anchor="end" fill="#6b7280">{v:.0%}</text>')
    pts = " ".join("{:.1f},{:.1f}".format(*xy(c["predicted_vol"], c["realised_vol"])) for c in curve)
    parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{pts}"/>')
    for c in curve:
        x, y = xy(c["predicted_vol"], c["realised_vol"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#2563eb"><title>predicted '
                     f'{c["predicted_vol"]:.1%}, realised {c["realised_vol"]:.1%} (n={c["n"]})</title></circle>')
    parts.append(f'<text x="{size / 2 + m / 2}" y="{size - 4}" font-size="11" text-anchor="middle" fill="#374151">predicted vol</text>'
                 f'<text x="10" y="{size / 2}" font-size="11" fill="#374151" transform="rotate(-90 10 {size / 2})" '
                 f'text-anchor="middle">realised vol</text></svg>')
    return "".join(parts)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def write_html(summaries: list[dict], path: Path) -> None:
    sections = []
    for s in summaries:
        inv, ops, perf = s["invariants"], s["operations"], s["performance"]
        comp, rules = perf["composite"], perf["rules_benchmark"]
        ok = not invariant_failures(inv)
        streak, sla = inv["max_escalation_streak"], inv["escalation_sla_days"]
        tiles = [
            ("Silent breach-days", inv["silent_breach_days"], inv["silent_breach_days"] == 0),
            ("Unsuitable trades", inv["unsuitable_trades"], inv["unsuitable_trades"] == 0),
            ("Independent verifier: rejections / disagreements",
             f'{inv["verifier_rejections"]} / {inv["verifier_disagreements"]} of {inv["verifier_checks"]:,} checks',
             inv["verifier_rejections"] == 0 and inv["verifier_disagreements"] == 0),
            ("Longest mandate escalation (days) / SLA", f"{streak} / {sla}", streak <= sla),
            ("Escalated days (mandate + liquidity)", ops["escalations"], None),
            ("Exceptions auto-cured", ops["passive_exceptions_cured"], None),
            ("Agent failures (handled fail-closed)", ops.get("agent_failures", 0), None),
            ("Breach-days: rules-based / ignores-rules",
             f'{ops["rules_benchmark_eod_breach_days"]} / {ops["benchmark_eod_breach_days"]}', None),
            ("Sharpe: agents / rules-based", f'{comp["sharpe"]:.2f} / {rules["sharpe"]:.2f}', None),
            ("Max drawdown: agents / rules-based",
             f'{_pct(comp["max_drawdown"])} / {_pct(rules["max_drawdown"])}', None),
            ("Volatility: agents / rules-based",
             f'{_pct(comp["volatility"])} / {_pct(rules["volatility"])}', None),
            ("Clients with lower drawdown than rules-based",
             f'{perf["clients_lower_mdd_than_rules"]} / {len(s["_rows"])}', None),
            ("Max drawdown vs rules-based at equal risk",
             f'{_pct(comp["max_drawdown"])} / {_pct(perf["rules_benchmark_risk_matched"]["max_drawdown"])}', None),
            ("Clients within risk target: agents / rules-based",
             f'{perf["clients_within_110pct_vol_target"]} / {perf["rules_clients_within_110pct_vol_target"]}', None),
            ("VaR 99% passes Kupiec (clients)", perf["risk_calibration"].get("var99_clients_passing_kupiec", "–"),
             None),
            ("Runtime", f'{ops["runtime_seconds"]:.1f}s', None),
        ]
        tile_html = "".join(
            f'<div class="tile {"good" if g is True else "bad" if g is False else ""}">'
            f'<div class="v">{html.escape(str(v))}</div><div class="l">{html.escape(lbl)}</div></div>'
            for lbl, v, g in tiles)
        chart = _line_chart({"Static portfolio (ignores rules)": s["_bench_index"],
                             "Rules-based model portfolio": s["_rules_index"],
                             "Agent system": s["_index"]}, s["_regimes"])
        rows = sorted(s["_rows"], key=lambda r: r["client_id"])
        trs = "".join(
            f'<tr><td>{r["client_id"]}</td><td>{r["initial_profile"]}→{r["final_profile"]}</td>'
            f'<td>{html.escape(r["excluded_sectors"] or "–")}</td><td>{r["final_nav"]:,.0f}</td>'
            f'<td>{_pct(r["cagr"])}</td><td>{_pct(r["volatility"])} / {_pct(r["target_vol"])}</td>'
            f'<td>{r["sharpe"]:.2f}</td><td>{_pct(r["max_drawdown"])}</td><td>{r["rules_sharpe"]:.2f}</td>'
            f'<td>{_pct(r["rules_max_drawdown"])}</td>'
            f'<td>{r["rebalances"]}</td><td>{r["cures"]}</td><td>{r["escalations"]}</td>'
            f'<td class="{"bad" if r["breach_days"] else ""}">{r["breach_days"]}</td>'
            f'<td>{r["bench_breach_days"]}</td></tr>'
            for r in rows)
        events = ", ".join(f"{k}: {v}" for k, v in s["scenario_events"].items())
        sections.append(f"""
<section>
  <h2>Scenario: {html.escape(s["scenario"])} <span class="badge {"ok" if ok else "fail"}">{"INVARIANTS HOLD" if ok else "INVARIANT FAILURE"}</span></h2>
  <p class="muted">Events: {html.escape(events)} · seed {s["config"]["seed"]} · {s["config"]["n_days"]} trading days ·
  ledger head <code>{inv["ledger_head"][:16]}…</code> (chain valid: {inv["ledger_chain_valid"]})</p>
  <div class="tiles">{tile_html}</div>
  <h3>Composite growth of 1 (equal-weight across clients, flows removed)</h3>
  <div class="legend"><span class="sw" style="background:#2563eb"></span>Agent system
  <span class="sw" style="background:#16a34a"></span>Rules-based model portfolio
  <span class="sw" style="background:#9ca3af"></span>Static portfolio (ignores rules)
  <span class="sw" style="background:#fde2e2"></span>Stress regime</div>
  {chart}
  <h3>Risk-model calibration (predicted vs realised next-day risk, {perf["risk_calibration"]["observations"]:,} client-days)</h3>
  <div class="calib">{_calibration_chart(perf["risk_calibration"]["curve"])}
  <table class="small"><tr><th></th><th>Breach rate</th><th>Expected</th><th>Clients passing Kupiec</th></tr>
  <tr><td>VaR 95% (Student-t, estimated tails)</td><td>{_pct(perf["risk_calibration"]["var95_exception_rate"])}</td><td>5.0%</td><td>{perf["risk_calibration"].get("var95_clients_passing_kupiec", "–")}</td></tr>
  <tr><td>VaR 99% (Student-t, estimated tails)</td><td>{_pct(perf["risk_calibration"]["var99_exception_rate"])}</td><td>1.0%</td><td>{perf["risk_calibration"].get("var99_clients_passing_kupiec", "–")}</td></tr>
  <tr><td>VaR 99% if tails were assumed normal</td><td>{_pct(perf["risk_calibration"]["var99_normal_exception_rate"])}</td><td>1.0%</td><td>–</td></tr>
  <tr><td>Spread of standardised returns</td><td colspan="3">{perf["risk_calibration"]["z_std"]:.3f} (1.000 = perfectly calibrated)</td></tr>
  </table></div>
  <details><summary>Per-client results ({len(rows)} clients)</summary>
  <table><thead><tr><th>Client</th><th>Profile</th><th>Exclusions</th><th>Final NAV</th><th>CAGR</th>
  <th>Vol / target</th><th>Sharpe</th><th>Max DD</th><th>Rules-based Sharpe</th><th>Rules-based max DD</th><th>Rebal.</th><th>Cures</th>
  <th>Escal.</th><th>Breach days</th><th>Ignores-rules breach days</th></tr></thead><tbody>{trs}</tbody></table>
  </details>
</section>""")
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Autonomous Portfolio Management: Run Report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:#111827;max-width:1100px;margin:24px auto;padding:0 16px}}
h1{{font-size:22px;margin-bottom:4px}} h2{{font-size:18px;margin-top:36px;border-top:1px solid #e5e7eb;padding-top:20px}}
h3{{font-size:14px;color:#374151}} .muted{{color:#6b7280}} code{{font-size:12px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px}}
.tile{{border:1px solid #e5e7eb;border-radius:8px;padding:10px 12px}} .tile .v{{font-size:20px;font-weight:600}}
.tile .l{{color:#6b7280;font-size:12px}} .tile.good{{border-color:#86efac;background:#f0fdf4}} .tile.bad{{border-color:#fca5a5;background:#fef2f2}}
.badge{{font-size:11px;padding:2px 8px;border-radius:99px;vertical-align:middle}} .badge.ok{{background:#dcfce7;color:#166534}} .badge.fail{{background:#fee2e2;color:#991b1b}}
.legend{{font-size:12px;color:#374151}} .sw{{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 4px 0 12px;vertical-align:-2px}}
svg{{width:100%;height:auto}} table{{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px}}
th,td{{border-bottom:1px solid #f1f5f9;padding:4px 6px;text-align:right}} th:first-child,td:first-child,td:nth-child(3){{text-align:left}}
td.bad{{color:#b91c1c;font-weight:600}} .calib{{display:flex;gap:24px;align-items:center;flex-wrap:wrap}}
table.small{{width:auto;font-size:12px}} table.small td,table.small th{{text-align:left;padding:4px 10px}} summary{{cursor:pointer;margin-top:12px}}
</style></head><body>
<h1>Autonomous Portfolio Management System: Run Report</h1>
<p class="muted">Multi-agent system (Research, Risk, Portfolio Manager, Compliance, Execution) managing 50 client
mandates over a two-year simulated horizon. "Silent breach-days" counts end-of-day mandate violations that were not
escalated as infeasible; it must be zero. Two benchmarks share the same prices, events and cash flows.
The <b>rules-based model portfolio</b> is the fair one: a fixed mix that obeys every rule through the same compliance
gate, reacts to every event and is rebalanced quarterly, but has no research, risk or optimiser agents. The gap
between it and the agent system is the value those agents add. The <b>static portfolio</b> picks the same mix once
and never checks the rules, showing what happens without a compliance layer.</p>
{"".join(sections)}
</body></html>"""
    path.write_text(doc, encoding="utf-8")
