"""Concurrency: client desks run in parallel threads, and no account is ever traded twice.

The guarantees, each tested below:
1. Retry-safe: delivering the same signed batch N times books it once (idempotency).
2. Atomic per account: N threads racing to book onto one account produce exactly one booking.
3. Compare-and-swap: an approval checked against an old account state cannot be booked.
4. One booking per account per day: a second, different batch that day is refused.
5. Deterministic: 1 thread or 8 threads give the same ledger, bit for bit.
6. At-least-once delivery (every booking sent twice) leaves results unchanged.
"""

import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from apms import runner
from apms.agents.compliance import ComplianceAgent
from apms.agents.execution import (
    Account,
    DoubleTradeError,
    ExecutionAgent,
    StaleApprovalError,
    UnauthorisedTradeError,
)
from apms.config import SimConfig
from apms.domain import Order, Side
from conftest import PRICES, holdings
from helpers import assert_hard_invariants

KEY = b"k" * 32


def _account(ref, cid="C1"):
    u, c = holdings(ref, {"GOVT_S": 0.15, "CORP_IG": 0.15, "GOVT_L": 0.10, "EQ_US": 0.18,
                          "EQ_HLTH": 0.12, "EQ_DIV": 0.15, "GOLD": 0.10})
    return Account(cid, u.copy(), c)


def _approve(comp, acct, mandate, day, ticker_idx, units=5.0, side=Side.BUY):
    m = replace(mandate, client_id=acct.client_id)
    review = comp.review(acct.client_id, day, m, acct.units, acct.cash, PRICES,
                         [Order(ticker_idx, side, units)], 0.0)
    assert review.approved is not None, review.violations
    return review.approved


def _race(fn, n):
    """Run fn(i) for i in 0..n-1 on n threads released at the same instant; return results or exceptions."""
    barrier = threading.Barrier(n)

    def go(i):
        barrier.wait()
        try:
            return fn(i)
        except Exception as e:  # noqa: BLE001 - we want to see every outcome
            return e

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # force the interpreter to switch threads as often as possible
    try:
        with ThreadPoolExecutor(n) as pool:
            return list(pool.map(go, range(n)))
    finally:
        sys.setswitchinterval(old)


def test_same_batch_from_32_threads_books_once(ref, balanced):
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    acct = _account(ref)
    batch = _approve(comp, acct, balanced, 1, ref.index["EQ_US"])
    outcomes = _race(lambda _: exe.execute(batch, acct), 32)
    assert not any(isinstance(o, Exception) for o in outcomes)
    assert exe.batches == 1 and exe.duplicates_suppressed == 31
    assert np.array_equal(acct.units, batch.expected.units) and acct.cash == batch.expected.cash


def test_two_desks_racing_on_one_account_only_one_wins(ref, balanced):
    """Two different batches, both approved on the same state, the same day, booked at once."""
    comp = ComplianceAgent(ref, KEY)
    acct = _account(ref)
    a = _approve(comp, acct, balanced, 1, ref.index["EQ_US"])
    b = _approve(comp, acct, balanced, 1, ref.index["EQ_HLTH"])
    winners = Counter()
    for _ in range(50):  # many trials so different interleavings occur
        winners[_race_pair(ref, a, b)] += 1
    assert sum(winners.values()) == 50


def _race_pair(ref, a, b) -> str:
    acct, exe = _account(ref), ExecutionAgent(ref, KEY)
    batches = [a, b] * 8
    outcomes = _race(lambda i: exe.execute(batches[i], acct), 16)
    assert exe.batches == 1
    errors = [o for o in outcomes if isinstance(o, Exception)]
    assert all(isinstance(o, DoubleTradeError | StaleApprovalError) for o in errors), errors
    won = a if np.array_equal(acct.units, a.expected.units) else b
    assert np.array_equal(acct.units, won.expected.units) and acct.cash == won.expected.cash
    return "a" if won is a else "b"


def test_approval_on_an_old_state_is_stale(ref, balanced):
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    acct = _account(ref)
    first = _approve(comp, acct, balanced, 1, ref.index["EQ_US"])
    late = _approve(comp, acct, balanced, 2, ref.index["EQ_HLTH"])  # judged on the pre-day-1 state
    exe.execute(first, acct)
    with pytest.raises(StaleApprovalError):
        exe.execute(late, acct)


def test_second_batch_same_day_and_old_approval_refused(ref, balanced):
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    acct = _account(ref)
    d1 = _approve(comp, acct, balanced, 1, ref.index["EQ_US"])
    exe.execute(d1, acct)
    again = _approve(comp, acct, balanced, 1, ref.index["EQ_HLTH"])  # fresh state, same day
    with pytest.raises(DoubleTradeError):
        exe.execute(again, acct)
    d2 = _approve(comp, acct, balanced, 2, ref.index["EQ_HLTH"])
    exe.execute(d2, acct)
    with pytest.raises(DoubleTradeError):
        exe.execute(d1, acct)  # an old approval, replayed after a newer booking


def test_base_state_cannot_be_forged(ref, balanced):
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    acct = _account(ref)
    batch = _approve(comp, acct, balanced, 1, ref.index["EQ_US"])
    with pytest.raises(UnauthorisedTradeError):
        exe.execute(replace(batch, base_state="0" * 64), acct)


def test_many_accounts_many_threads_random_duplicates(ref, balanced):
    """40 accounts, each batch delivered 1-5 times in random order across 16 threads."""
    comp, exe = ComplianceAgent(ref, KEY), ExecutionAgent(ref, KEY)
    rng = np.random.default_rng(7)
    accts = {f"C{k}": _account(ref, f"C{k}") for k in range(40)}
    batches = {cid: _approve(comp, a, balanced, 3, ref.index["EQ_US"], units=float(rng.uniform(1, 9)))
               for cid, a in accts.items()}
    deliveries = [cid for cid in accts for _ in range(int(rng.integers(1, 6)))]
    rng.shuffle(deliveries)
    outcomes = _race(lambda i: exe.execute(batches[deliveries[i]], accts[deliveries[i]]), len(deliveries))
    assert not any(isinstance(o, Exception) for o in outcomes)
    assert exe.batches == len(accts)
    assert exe.duplicates_suppressed == len(deliveries) - len(accts)
    for cid, a in accts.items():
        assert np.array_equal(a.units, batches[cid].expected.units) and a.cash == batches[cid].expected.cash


def _run(threads, **kw):
    cfg = replace(SimConfig(), n_clients=24, n_days=70, scenario="adversarial", desk_threads=threads, **kw)
    return runner.run(cfg)


def test_desks_really_run_on_several_threads(monkeypatch):
    from apms import orchestrator

    seen = Counter()
    original = orchestrator.Orchestrator._desk

    def spy(self, b, day):
        seen[threading.get_ident()] += 1
        return original(self, b, day)

    monkeypatch.setattr(orchestrator.Orchestrator, "_desk", spy)
    res = _run(8)
    assert len(seen) > 1, "desks never ran on more than one thread"
    assert_hard_invariants(res)


def test_thread_count_does_not_change_results():
    one, eight = _run(1), _run(8)
    assert one.ledger.head == eight.ledger.head  # every decision identical, bit for bit
    assert [b.nav_end for b in one.books] == [b.nav_end for b in eight.books]
    assert_hard_invariants(eight)


def test_at_least_once_delivery_changes_nothing(monkeypatch):
    """A message bus that delivers every booking twice: duplicates are suppressed, results equal."""
    normal = _run(4)
    original = ExecutionAgent.execute

    def deliver_twice(self, batch, account, *args):
        first = original(self, batch, account, *args)
        assert original(self, batch, account, *args) is first
        return first

    monkeypatch.setattr(ExecutionAgent, "execute", deliver_twice)
    doubled = _run(4)
    assert doubled.stats["duplicate_deliveries_suppressed"] == doubled.stats["batches_executed"] > 0
    assert [b.nav_end for b in normal.books] == [b.nav_end for b in doubled.books]
    assert_hard_invariants(doubled)


def test_duplicate_client_id_is_rejected_at_onboarding():
    from apms.clients import generate_clients
    from apms.market import MarketSimulator
    from apms.orchestrator import Orchestrator
    from apms.scenarios import build_scenario
    from apms.universe import DEFAULT_UNIVERSE, ReferenceData

    cfg = replace(SimConfig(), n_days=5, scenario="baseline")
    rng = np.random.default_rng(1)
    clients = generate_clients(3, rng)
    clients.append(clients[0])  # same account twice in the input file
    ref = ReferenceData(DEFAULT_UNIVERSE)
    market = MarketSimulator(DEFAULT_UNIVERSE).generate(5, 252, rng)
    orch = Orchestrator(cfg, ref, clients, market, build_scenario("baseline", clients, ref, 5, rng))
    assert [b.spec.client_id for b in orch.books] == [c.client_id for c in clients[:3]]
    assert orch.rejected == [clients[0].client_id]


def test_race_tests_catch_a_missing_lock(ref, balanced, monkeypatch):
    """Mutation test: with the per-account lock removed, the race really does double-book.

    This shows the race tests above are strong enough to detect the bug they guard against.
    """
    import contextlib

    monkeypatch.setattr(ExecutionAgent, "_lock_for", lambda self, cid: contextlib.nullcontext())
    comp = ComplianceAgent(ref, KEY)
    batch = _approve(comp, _account(ref), balanced, 1, ref.index["EQ_US"])
    for _ in range(20):
        acct, exe = _account(ref), ExecutionAgent(ref, KEY)
        _race(lambda _, e=exe, a=acct: e.execute(batch, a), 32)
        if exe.batches > 1:
            return  # double booking observed: the unlocked code is caught
    pytest.fail("20 races without the lock never double-booked; the race test would be too weak")
