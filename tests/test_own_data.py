"""An evaluator's own data: other instruments, other clients, other prices, bad files."""

import json
from dataclasses import replace

import numpy as np
import pytest

from apms.cli import main
from apms.clients import generate_clients
from apms.scenarios import build_scenario
from apms.universe import DEFAULT_UNIVERSE, ReferenceData, universe_to_json


def renamed_universe():
    return tuple(replace(i, ticker=f"X{k:02d}") for k, i in enumerate(DEFAULT_UNIVERSE))


def test_adversarial_events_find_their_targets_in_any_universe():
    """No default ticker exists: every stress event still lands, on an instrument fit for its role."""
    ref = ReferenceData(renamed_universe())
    clients = generate_clients(10, np.random.default_rng(1))
    sc = build_scenario("adversarial", clients, ref, 100, np.random.default_rng(2))
    kinds = [type(e).__name__ for evs in sc.events.values() for e in evs]
    assert kinds.count("RatingChange") == 3 and kinds.count("Restriction") == 3
    assert len([s for d in sc.price_shocks.values() for s in d]) == 3


def test_adversarial_events_skip_roles_nobody_can_play():
    """A universe of equities only: the bond downgrades and bond sanctions are skipped, not crashed on."""
    eq_only = tuple(i for i in DEFAULT_UNIVERSE if i.asset_class.value == "equity")
    ref = ReferenceData(eq_only)
    sc = build_scenario("adversarial", generate_clients(5, np.random.default_rng(1)), ref, 60,
                        np.random.default_rng(2))
    kinds = [type(e).__name__ for evs in sc.events.values() for e in evs]
    assert kinds.count("RatingChange") == 0 and kinds.count("Restriction") == 1  # EM equity sanction only


def test_run_with_renamed_universe_passes(tmp_path):
    u = tmp_path / "universe.json"
    u.write_text(json.dumps(universe_to_json(renamed_universe())), encoding="utf-8")
    code = main(["run", "--scenario", "adversarial", "--universe", str(u), "--days", "80", "--seed", "3",
                 "--out", str(tmp_path / "out"), "--workers", "1"])
    assert code == 0


@pytest.mark.parametrize("content, message", [
    (None, "No such file"),
    ('[{"client_id": "A", "initial_capital": 1000, "mandate": {"risk_profile": 9}}]', "risk_profile must be one of"),
    ("{not json", "input error"),
])
def test_bad_input_files_give_a_clear_error(tmp_path, capsys, content, message):
    f = tmp_path / "clients.json"
    if content is not None:
        f.write_text(content, encoding="utf-8")
    code = main(["run", "--scenario", "baseline", "--clients", str(f), "--days", "20", "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("input error:") and message in err
