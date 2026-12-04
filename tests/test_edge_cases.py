"""Targeted adversarial and edge conditions."""

import json
from dataclasses import replace

import pytest

from apms.clients import (
    ClientSpec,
    clients_to_json,
    load_clients,
    mandate_for_profile,
    rebase_mandate,
)
from apms.domain import AssetClass, MandateError
from apms.feasibility import minimal_amendment
from apms.scenarios import CashFlow, ProfileChange, RatingChange, Restriction, Scenario
from apms.universe import DEFAULT_UNIVERSE, ReferenceData
from helpers import assert_hard_invariants, run_custom


def spec(cid, profile, capital=1e6, excl=(), single=None, income=0.0):
    return ClientSpec(cid, cid, capital, mandate_for_profile(cid, profile, frozenset(excl), single), income)


def test_deposit_flood_and_near_total_withdrawal_cured_same_day():
    sc = Scenario("edge")
    sc.add(30, CashFlow("A", 3.0))  # cash weight -> ~75%, far above the band
    sc.add(60, CashFlow("A", -0.99))  # capped at 95%
    sc.add(61, CashFlow("A", -0.99))
    res = run_custom(sc, [spec("A", 3), spec("B", 1)], n_days=80)
    assert_hard_invariants(res)
    assert res.stats["eod_breach_days"] == 0
    a = res.books[0]
    assert a.flows[60] == pytest.approx(-0.95 * (a.nav_end[59] * (1 + 0.035 / 252)), rel=0.05)
    assert a.nav_end[-1] > 0


def test_fallen_angel_is_sold_same_day():
    sc = Scenario("edge")
    sc.add(40, RatingChange("CORP_IG", 3))  # investment grade -> below conservative suitability
    sc.add(40, RatingChange("EQ_US", 4))
    res = run_custom(sc, [spec("A", 1), spec("B", 2)], n_days=60)
    assert_hard_invariants(res)
    assert res.stats["eod_breach_days"] == 0
    a, b = res.books
    assert a.account.units[res.tickers.index("CORP_IG")] == 0.0
    assert b.account.units[res.tickers.index("EQ_US")] == 0.0  # profile 2 caps instrument risk at 3
    sold = [e for e in res.ledger.entries if e["kind"] == "EXECUTED" and e["day"] == 40 and e["client"] == "A"]
    assert any(o[0] == "CORP_IG" and o[1] == "SELL" for o in sold[0]["data"]["orders"])


def test_sanction_mid_run_and_flash_crash():
    sc = Scenario("edge")
    sc.add(20, Restriction("EQ_US", True))
    sc.add(20, Restriction("GOVT_S", True))
    sc.price_shocks[25] = {DEFAULT_UNIVERSE.index(next(i for i in DEFAULT_UNIVERSE if i.ticker == "EQ_TECH")): -0.95}
    res = run_custom(sc, [spec(f"C{k}", k % 5 + 1) for k in range(10)], n_days=50)
    assert_hard_invariants(res)
    assert res.stats["eod_breach_days"] == 0
    for b in res.books:
        assert b.account.units[res.tickers.index("EQ_US")] == 0.0


def test_universe_collapse_escalates_remediates_and_amends():
    """Conservative client left with two eligible bond funds: no compliant portfolio exists."""
    sc = Scenario("edge")
    sc.add(30, RatingChange("MUNI", 3))
    sc.add(30, RatingChange("GOVT_L", 4))
    res = run_custom(sc, [spec("A", 1, single=None), spec("B", 3)], n_days=60)
    assert_hard_invariants(res)  # never an unsuitable trade, never a silent breach
    a = res.books[0]
    kinds = [e["kind"] for e in res.ledger.entries if e["client"] == "A"]
    assert "ESCALATION" in kinds and "MANDATE_AMENDED" in kinds
    assert a.breach_days <= res.config.escalation_sla_days
    assert a.mandate.max_single_weight > 0.25  # documented relaxation
    assert a.mandate.max_instrument_risk == 2  # suitability never relaxed
    assert a.account.units[res.tickers.index("GOVT_L")] == 0.0


def test_review_desk_amends_on_the_sla_day_exactly():
    """Escalations on days 30..34 (5 = the SLA); the amendment is logged on the 5th, not before or after."""
    sc = Scenario("edge")
    sc.add(30, RatingChange("MUNI", 3))
    sc.add(30, RatingChange("GOVT_L", 4))
    res = run_custom(sc, [spec("A", 1, single=None)], n_days=60)
    sla = res.config.escalation_sla_days
    esc = [e["day"] for e in res.ledger.entries
           if e["client"] == "A" and e["kind"] == "ESCALATION" and e["data"]["cause"] == "mandate"]
    amended = [e["day"] for e in res.ledger.entries if e["client"] == "A" and e["kind"] == "MANDATE_AMENDED"]
    assert esc == list(range(30, 30 + sla))
    assert amended == [30 + sla - 1]
    assert res.stats["max_escalation_streak"] == sla


def test_profile_downgrade_with_infeasible_override_is_relaxed():
    sc = Scenario("edge")
    sc.add(10, Restriction("CORP_IG", True))
    sc.add(20, ProfileChange("A", 1))
    res = run_custom(sc, [spec("A", 5, single=0.10)], n_days=40)
    assert_hard_invariants(res)
    ch = [e for e in res.ledger.entries if e["kind"] == "MANDATE_CHANGE"][0]
    assert ch["data"]["override_relaxed"] is True
    assert res.stats["eod_breach_days"] == 0


def test_infeasible_mandate_rejected_at_onboarding():
    bad = mandate_for_profile("Z", 1)
    bad = replace(bad, class_bands={**bad.class_bands, AssetClass.EQUITY: (0.24, 0.25)},
                  excluded_sectors=frozenset({"broad_equity"}))  # needs equity, but none is eligible
    res = run_custom(Scenario("edge"), [ClientSpec("Z", "Z", 1e6, bad), spec("OK", 3)], n_days=20)
    assert res.rejected_clients == ["Z"]
    assert [b.spec.client_id for b in res.books] == ["OK"]


def test_mandate_validation():
    m = mandate_for_profile("V", 3)
    with pytest.raises(MandateError):
        replace(m, class_bands={**m.class_bands, AssetClass.EQUITY: (0.9, 0.95)}).validate()
    with pytest.raises(MandateError):
        replace(m, max_single_weight=0.0).validate()
    with pytest.raises(MandateError):
        replace(m, min_cash=0.5).validate()
    with pytest.raises(MandateError):
        replace(m, risk_profile=9).validate()


def test_rebase_keeps_exclusions_and_amendment_keeps_suitability():
    m = mandate_for_profile("R", 5, frozenset({"tobacco"}), 0.1)
    r = rebase_mandate(m, 1)
    assert r.excluded_sectors == {"tobacco"} and r.max_single_weight == 0.1
    ref = ReferenceData(DEFAULT_UNIVERSE)
    for t in ("MUNI", "GOVT_L", "CORP_IG"):
        ref.set_restricted(t, True)
    a, _ = minimal_amendment(r, ref, 0.02, 0.005)
    assert a.max_instrument_risk == r.max_instrument_risk
    assert a.excluded_sectors == r.excluded_sectors


def test_clients_json_roundtrip_and_validation(tmp_path):
    cs = [spec("A", 2, excl=("tobacco",)), spec("B", 5, single=0.15, income=0.0)]
    f = tmp_path / "c.json"
    f.write_text(json.dumps(clients_to_json(cs)), encoding="utf-8")
    back = load_clients(f)
    assert [c.mandate for c in back] == [c.mandate for c in cs]
    f.write_text(json.dumps(clients_to_json(cs + cs)), encoding="utf-8")
    with pytest.raises(ValueError):
        load_clients(f)
    # shorthand: just a profile
    shorthand = [{"client_id": "S", "initial_capital": 1000, "mandate": {"risk_profile": 4}}]
    f.write_text(json.dumps(shorthand), encoding="utf-8")
    assert load_clients(f)[0].mandate.risk_profile == 4


def test_income_withdrawals_paid_monthly():
    res = run_custom(Scenario("edge"), [spec("A", 2, income=0.004)], n_days=90)
    assert_hard_invariants(res)
    paid = [f for f in res.books[0].flows if f < 0]
    assert len(paid) >= 3


def test_execution_cannot_be_bypassed_in_orchestrator():
    """No code path books without a signed batch: count executions vs approvals."""
    res = run_custom(Scenario("edge"), [spec("A", 3), spec("B", 4)], n_days=40)
    executed = sum(1 for e in res.ledger.entries if e["kind"] == "EXECUTED")
    assert executed == res.stats["batches_executed"]
    assert res.stats["compliance_reviews"] >= executed
