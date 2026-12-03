"""Infeasibility diagnosis: named conflicts and the minimal relaxation that fixes them."""

from dataclasses import replace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apms.clients import ClientSpec, mandate_for_profile
from apms.domain import AssetClass
from apms.feasibility import apply_relaxation, diagnose, minimal_amendment
from apms.optim import build_constraints, solve_feasible
from apms.scenarios import RatingChange, Scenario
from apms.universe import DEFAULT_UNIVERSE, ReferenceData
from helpers import build_custom, run_custom

EQUITY_SECTORS = frozenset({"broad_equity", "technology", "healthcare", "financials", "fossil_fuels", "tobacco",
                            "defense", "emerging_markets"})


@pytest.fixture
def ref():
    return ReferenceData(DEFAULT_UNIVERSE)


def with_band(m, cls, band):
    bands = dict(m.class_bands)
    bands[cls] = band
    return replace(m, class_bands=bands)


def test_every_template_mandate_is_feasible(ref):
    for p in range(1, 6):
        r = diagnose(mandate_for_profile("X", p), ref)
        assert r.feasible and r.conflicts == ()


def test_floor_above_ceiling_needs_exactly_the_gap(ref):
    m = with_band(mandate_for_profile("X", 3), AssetClass.EQUITY, (0.30, 0.20))  # min 30% vs max 20%
    r = diagnose(m, ref)
    assert not r.feasible
    eq = {c.name: c.required_relaxation for c in r.conflicts if c.name.endswith(":equity")}
    assert sum(eq.values()) == pytest.approx(0.10, abs=2e-4)
    assert "MANDATE INFEASIBLE" in r.text("X") and "relax by" in r.text("X")


def test_relaxing_less_than_reported_is_not_enough(ref):
    m = with_band(mandate_for_profile("X", 3), AssetClass.EQUITY, (0.30, 0.20))
    r = diagnose(m, ref)
    shy = replace(r, conflicts=tuple(replace(c, required_relaxation=c.required_relaxation * 0.9)
                                     for c in r.conflicts))
    assert not diagnose(apply_relaxation(m, shy), ref).feasible  # minimal: 90% of it fails
    assert diagnose(apply_relaxation(m, r), ref).feasible  # the full relaxation works


def test_exclusions_that_empty_a_class_are_named(ref):
    m = replace(mandate_for_profile("X", 3), excluded_sectors=EQUITY_SECTORS)  # equity floor 30%, no equity
    r = diagnose(m, ref)
    names = {c.name for c in r.conflicts}
    assert "CLASS_FLOOR:equity" in names
    floor = next(c for c in r.conflicts if c.name == "CLASS_FLOOR:equity")
    assert floor.required_relaxation == pytest.approx(0.30, abs=2e-4)
    assert any(a.startswith("ELIGIBILITY") for a in floor.against)


def test_concentration_conflict_against_too_few_instruments(ref):
    """Conservative: fixed income >= 50%, cap 25%, and only two bond funds left."""
    for t in ("GOVT_L", "CORP_IG"):
        ref.set_restricted(t, True)
    m = replace(mandate_for_profile("X", 1), max_single_weight=0.2)
    r = diagnose(m, ref)
    assert not r.feasible
    assert {c.name for c in r.conflicts} & {"CONCENTRATION", "CLASS_FLOOR:fixed_income"}


def test_amendment_never_relaxes_suitability(ref):
    m = replace(mandate_for_profile("X", 3), excluded_sectors=EQUITY_SECTORS)
    new, report = minimal_amendment(m, ref, 0.02, 0.005)
    assert not report.feasible and diagnose(new, ref, 0.02, 0.005).feasible
    assert new.max_instrument_risk == m.max_instrument_risk and new.excluded_sectors == m.excluded_sectors


# ------------------------------------------------------------------ property test
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(profile=st.integers(1, 5),
       excluded=st.sets(st.sampled_from(sorted({i.sector for i in DEFAULT_UNIVERSE})), max_size=8),
       restricted=st.sets(st.sampled_from([i.ticker for i in DEFAULT_UNIVERSE]), max_size=8),
       cap=st.floats(0.05, 0.4), buffer=st.sampled_from([0.0, 0.002, 0.02]))
def test_diagnosis_matches_the_optimiser_and_its_fix_works(profile, excluded, restricted, cap, buffer):
    ref = ReferenceData(DEFAULT_UNIVERSE)
    for t in restricted:
        ref.set_restricted(t, True)
    m = replace(mandate_for_profile("X", profile, frozenset(excluded)), max_single_weight=cap)
    cash_buffer = buffer / 2
    r = diagnose(m, ref, buffer, cash_buffer)
    lp = solve_feasible(build_constraints(m, ref, buffer, cash_buffer), ref.ratings)
    assert r.feasible == (lp is not None)  # the same question, answered the same way
    if not r.feasible:
        fixed = minimal_amendment(m, ref, buffer, cash_buffer)
        if fixed is not None:  # None only if the relaxed mandate is invalid (e.g. nothing eligible)
            new, _ = fixed
            assert solve_feasible(build_constraints(new, ref, buffer, cash_buffer), ref.ratings) is not None
            assert new.max_instrument_risk == m.max_instrument_risk


# ------------------------------------------------------------------ wired into the system
def test_escalations_and_amendments_carry_named_conflicts():
    sc = Scenario("collapse")
    sc.add(30, RatingChange("MUNI", 3))
    sc.add(30, RatingChange("GOVT_L", 4))
    spec = ClientSpec("A", "A", 1_000_000.0, mandate_for_profile("A", 1))
    res = run_custom(sc, [spec], n_days=60)
    esc = [e for e in res.ledger.entries if e["kind"] == "ESCALATION" and e["data"]["cause"] == "mandate"]
    assert esc and all(e["data"]["conflicts"] for e in esc)
    amended = [e for e in res.ledger.entries if e["kind"] == "MANDATE_AMENDED"]
    assert len(amended) == 1 and amended[0]["data"]["conflicts"] and amended[0]["data"]["changes"]
    assert res.books[0].mandate.max_instrument_risk == spec.mandate.max_instrument_risk  # suitability untouched


def test_onboarding_rejection_says_why():
    bad = replace(mandate_for_profile("Z", 3), excluded_sectors=EQUITY_SECTORS)
    orch = build_custom(Scenario("onb"), [ClientSpec("Z", "Z", 1e6, bad)], n_days=5)
    rej = [e for e in orch.ledger.entries if e["kind"] == "ONBOARDING_REJECTED"]
    assert orch.rejected == ["Z"] and rej[0]["data"]["conflicts"][0]["rule"] == "CLASS_FLOOR:equity"
