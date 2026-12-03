"""Explainable decisions: why each order was placed, and a per-client, per-day account of events.

``order_reasons`` labels every order of a booked batch with one reason code, taken
from the decision data (the trigger that caused the rebalance, the rules the
pre-trade state broke, and the order's own effect). No free text is generated.

Reason codes, first match wins:

=====================  ==========================================================
SANCTIONED             sell of an instrument on the firm's restricted list
DOWNGRADE_UNSUITABLE   sell of an instrument rated above the client's ceiling
EXCLUDED_SECTOR        sell of an instrument in a sector the client excludes
CONCENTRATION_CURE     sell of a position above the single-name cap
INITIAL_FUNDING        first investment of a new account
LIQUIDITY_CURE         part of a forced sale spread over days (participation limit)
CASH_FLOW_OUT          sell funding a client withdrawal
CASH_FLOW_IN           buy investing a client deposit
BAND_CURE              trade towards an asset-class band / cash reserve / risk score
                       the account was breaching (e.g. after a price move)
PROFILE_CHANGE         rebalance onto a changed risk profile
RISK_BUDGET            rebalance after the RiskAgent changed the risk budget
REFERENCE_CHANGE       re-optimised after a rating or sanctions change (not itself forced)
DRIFT_REBALANCE        weights drifted away from target
SCHEDULED_REBALANCE    periodic review
REBALANCE              anything else
=====================  ==========================================================

``python -m apms explain --ledger out/adversarial/audit_ledger.jsonl --client C017 --day 212``
prints that client's day from the audit ledger alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .domain import Mandate, Order, Side, Violation
from .universe import ReferenceData

CURE_RULES = {"CLASS_BAND_LOW", "CLASS_BAND_HIGH", "LIQUIDITY_RESERVE", "RISK_SCORE"}


def _weights(units: np.ndarray, cash: float, prices: np.ndarray) -> np.ndarray:
    nav = float(cash + units @ prices)
    return units * prices / nav if nav > 0 else np.zeros_like(units)


def order_reasons(orders: tuple[Order, ...], units_before: np.ndarray, cash_before: float,
                  units_after: np.ndarray, cash_after: float, prices: np.ndarray, mandate: Mandate,
                  ref: ReferenceData, triggers: list[str], pre_violations: list[Violation],
                  cash_flow: float) -> list[dict]:
    w0 = _weights(units_before, cash_before, prices)
    w1 = _weights(units_after, cash_after, prices)
    broken = {v.rule for v in pre_violations}
    excluded = ref.sector_mask(mandate.excluded_sectors)
    out = []
    for o in orders:
        i = o.instrument
        sell = o.side is Side.SELL
        if sell and ref.restricted[i]:
            reason = "SANCTIONED"
        elif sell and ref.ratings[i] > mandate.max_instrument_risk:
            reason = "DOWNGRADE_UNSUITABLE"
        elif sell and excluded[i]:
            reason = "EXCLUDED_SECTOR"
        elif sell and w0[i] > mandate.max_single_weight + 1e-9:
            reason = "CONCENTRATION_CURE"
        elif "initial_funding" in triggers:
            reason = "INITIAL_FUNDING"
        elif "liquidity_cure" in triggers:
            reason = "LIQUIDITY_CURE"
        elif "cash_flow" in triggers and cash_flow < 0 and sell:
            reason = "CASH_FLOW_OUT"
        elif "cash_flow" in triggers and cash_flow >= 0 and not sell:
            reason = "CASH_FLOW_IN"  # deposits are credited on arrival, so the batch flow is 0
        elif broken & CURE_RULES:
            reason = "BAND_CURE"
        elif "mandate_change" in triggers:
            reason = "PROFILE_CHANGE"
        elif "risk_state" in triggers:
            reason = "RISK_BUDGET"
        elif "reference_change" in triggers:
            reason = "REFERENCE_CHANGE"
        elif "drift" in triggers:
            reason = "DRIFT_REBALANCE"
        elif "scheduled" in triggers:
            reason = "SCHEDULED_REBALANCE"
        else:
            reason = "REBALANCE"
        out.append({"asset": ref.tickers[i], "side": o.side.value, "units": round(float(o.units), 8),
                     "pre_weight": round(float(w0[i]), 6), "post_weight": round(float(w1[i]), 6),
                     "reason": reason})
    return out


def holdings_snapshot(units: np.ndarray, cash: float, prices: np.ndarray, ref: ReferenceData) -> dict:
    """Non-zero weights after a booking (for the audit trail; rounded to 0.01bp)."""
    w = _weights(units, cash, prices)
    nav = float(cash + units @ prices)
    snap = {ref.tickers[i]: round(float(w[i]), 6) for i in np.flatnonzero(units > 0)}
    snap["CASH"] = round(cash / nav, 6) if nav > 0 else 0.0
    return snap


# ------------------------------------------------------------------- CLI

CLIENT_KINDS_ORDER = ("ONBOARDED", "MANDATE_CHANGE", "MANDATE_AMENDED")
MARKET_KINDS = ("RATING_CHANGE", "RESTRICTION", "REGIME", "PRICE_FEED_STALE", "AGENT_FAILURE",
                "DUPLICATE_EVENT_IGNORED")


def explain_day(entries: list[dict], client: str, day: int) -> str:
    from .ledger import verify

    lines = [f"Client {client}, day {day}"]
    lines.append(f"ledger chain valid: {verify(entries)}")
    profile = [e for e in entries if e["client"] == client and e["kind"] in CLIENT_KINDS_ORDER
               and e["day"] <= day]
    if not profile:
        return "\n".join(lines + [f"no such client in this ledger: {client}"])
    lines.append("\nMandate history up to this day:")
    for e in profile:
        lines.append(f"  day {e['day']:>4}  {e['kind']:<16} {json.dumps(e['data'], sort_keys=True)}")
    prior = [e for e in entries if e["client"] == client and e["kind"] == "EXECUTED" and e["day"] < day]
    if prior and prior[-1]["data"].get("holdings_after"):
        lines.append(f"\nHoldings at the start of the day (after day {prior[-1]['day']}):")
        lines.append("  " + _fmt_holdings(prior[-1]["data"]["holdings_after"]))
    market = [e for e in entries if e["day"] == day and e["kind"] in MARKET_KINDS and e["client"] in (None, client)]
    if market:
        lines.append("\nMarket and reference-data events today:")
        for e in market:
            lines.append(f"  {e['kind']:<16} {json.dumps(e['data'], sort_keys=True)}")
    today = [e for e in entries if e["day"] == day and e["client"] == client and e["kind"] not in CLIENT_KINDS_ORDER]
    lines.append("\nWhat happened, in order:")
    if not today:
        lines.append("  nothing: no trigger fired, no trade, no breach")
    for e in today:
        d = e["data"]
        if e["kind"] == "EXECUTED":
            lines.append(f"  EXECUTED  method={d['method']} triggers={d['reasons']} cash_flow={d['cash_flow']:,.2f}"
                         f" costs={d['costs']:,.2f}  hash={e['hash'][:16]}")
            for o in d.get("order_reasons", []):
                lines.append(f"    {o['side']:<4} {o['asset']:<8} {o['pre_weight']:7.2%} -> {o['post_weight']:7.2%}"
                             f"  {o['reason']}")
            if d.get("holdings_after"):
                lines.append("    holdings after: " + _fmt_holdings(d["holdings_after"]))
        elif e["kind"] == "REJECTED":
            lines.append(f"  REJECTED by Compliance  proposal={d.get('method')}  hash={e['hash'][:16]}")
            for v in d.get("violations", []):
                lines.append(f"    {v}")
        elif e["kind"] == "ESCALATION":
            lines.append(f"  ESCALATION  cause={d.get('cause')}  {d.get('detail', '')}  hash={e['hash'][:16]}")
            for c in d.get("conflicts", []):
                vs = f" vs {', '.join(c['against'])}" if c.get("against") else ""
                lines.append(f"    conflict: {c['rule']} limit={c['limit']}{vs} -> relax by {c['relax_by']}")
        else:
            lines.append(f"  {e['kind']:<18} {json.dumps(d, sort_keys=True)}  hash={e['hash'][:16]}")
    return "\n".join(lines)


def _fmt_holdings(h: dict) -> str:
    return ", ".join(f"{k} {v:.1%}" for k, v in sorted(h.items(), key=lambda kv: -kv[1]))


def cmd_explain(ledger_path: str, client: str, day: int) -> int:
    from .ledger import read

    print(explain_day(read(Path(ledger_path)), client, day))
    return 0
