"""Every order carries a reason; `explain` reconstructs a client's day from the ledger."""

from apms import cli
from apms.clients import ClientSpec, mandate_for_profile
from apms.explain import explain_day
from apms.scenarios import RatingChange, Restriction, Scenario
from helpers import assert_hard_invariants, run_custom

CODES = {"SANCTIONED", "DOWNGRADE_UNSUITABLE", "EXCLUDED_SECTOR", "CONCENTRATION_CURE", "INITIAL_FUNDING",
         "LIQUIDITY_CURE", "CASH_FLOW_OUT", "CASH_FLOW_IN", "BAND_CURE", "PROFILE_CHANGE", "RISK_BUDGET",
         "REFERENCE_CHANGE", "DRIFT_REBALANCE", "SCHEDULED_REBALANCE", "REBALANCE"}


def _clients():
    return ([ClientSpec(f"K{i}", "c", 1e6, mandate_for_profile(f"K{i}", 1)) for i in range(3)]
            + [ClientSpec(f"B{i}", "b", 1e6, mandate_for_profile(f"B{i}", 3)) for i in range(2)])


def _run():
    sc = Scenario("downgrade")
    sc.add(30, RatingChange("CORP_IG", 3))  # investment grade -> above a conservative client's ceiling
    sc.add(40, Restriction("EQ_US", True))
    return run_custom(sc, _clients(), n_days=50)


def test_downgrade_sold_same_day_with_reason_for_every_conservative_holder():
    res = _run()
    assert_hard_invariants(res)
    held = {}
    for e in res.ledger.entries:
        if e["kind"] == "EXECUTED" and e["day"] < 30:
            held[e["client"]] = e["data"]["holdings_after"].get("CORP_IG", 0.0) > 0
    holders = [c for c, h in held.items() if h and c.startswith("K")]
    assert holders  # the test is not vacuous
    for c in holders:
        sells = [o for e in res.ledger.entries if e["kind"] == "EXECUTED" and e["client"] == c and e["day"] == 30
                 for o in e["data"]["order_reasons"] if o["asset"] == "CORP_IG"]
        assert sells and sells[0]["side"] == "SELL" and sells[0]["reason"] == "DOWNGRADE_UNSUITABLE"
        assert sells[0]["post_weight"] == 0.0
    # Balanced clients may still hold it (rating 3 is within their ceiling): no forced sale.
    for e in res.ledger.entries:
        if e["kind"] == "EXECUTED" and e["client"].startswith("B"):
            assert all(o["reason"] != "DOWNGRADE_UNSUITABLE" for o in e["data"]["order_reasons"]
                       if o["asset"] == "CORP_IG")


def test_every_order_has_a_known_reason_and_sanctions_are_labelled():
    res = _run()
    reasons = [o["reason"] for e in res.ledger.entries if e["kind"] == "EXECUTED"
               for o in e["data"]["order_reasons"]]
    assert reasons and set(reasons) <= CODES
    assert "INITIAL_FUNDING" in reasons and "SANCTIONED" in reasons
    for e in res.ledger.entries:
        if e["kind"] == "EXECUTED":
            assert len(e["data"]["order_reasons"]) == len(e["data"]["orders"])


def test_explain_reconstructs_the_day(tmp_path, capsys):
    res = _run()
    path = tmp_path / "ledger.jsonl"
    res.ledger.write(path)
    client = next(e["client"] for e in res.ledger.entries
                  if e["kind"] == "EXECUTED" and e["day"] == 30 and e["client"].startswith("K"))
    assert cli.main(["explain", "--ledger", str(path), "--client", client, "--day", "30"]) == 0
    out = capsys.readouterr().out
    for needle in ("ledger chain valid: True", "RATING_CHANGE", "CORP_IG", "DOWNGRADE_UNSUITABLE",
                   "Holdings at the start of the day", "EXECUTED"):
        assert needle in out
    assert "no such client" in explain_day(res.ledger.entries, "NOPE", 30)


def test_reasons_keep_the_run_deterministic():
    assert _run().ledger.head == _run().ledger.head
