"""ExecutionAgent: books approved batches at the closing price. Nothing else.

Safe under concurrency. Many client desks may call ``execute`` at the same time
(threads), and a batch may be delivered more than once (a retry after a timeout).

* **Per-account lock.** The checks and the booking for one account happen as one
  atomic step; different accounts never block each other.
* **Compare-and-swap.** Compliance signs the exact account state it checked
  (``base_state``). If anything changed the account since then (another desk's
  booking), the approval is stale and is refused: it was judged on a state that no
  longer exists.
* **Idempotency.** Re-delivering the batch that was just booked is a no-op that
  returns the original result, so a retry can never trade an account twice.
* **One booking per account per day.** A second, different batch for the same
  account and day is refused, as is an approval dated before the last booking.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
from dataclasses import dataclass

import numpy as np

from ..transition import TransitionResult, apply_batch, batch_digest, state_hash
from ..universe import ReferenceData
from .compliance import ApprovedBatch


class UnauthorisedTradeError(RuntimeError):
    """A batch without a valid compliance signature reached execution."""


class StaleApprovalError(UnauthorisedTradeError):
    """The account changed after compliance approved the batch."""


class DoubleTradeError(UnauthorisedTradeError):
    """A second, different batch for an account that has already traded that day."""


@dataclass
class Account:
    client_id: str
    units: np.ndarray
    cash: float


@dataclass
class _Last:
    digest: str
    day: int
    result: TransitionResult


class ExecutionAgent:
    def __init__(self, ref: ReferenceData, verify_key: bytes):
        self.ref = ref
        self._key = verify_key
        self.batches = 0
        self.fills = 0
        self.duplicates_suppressed = 0
        self._guard = threading.Lock()  # protects the lock table and the counters
        self._locks: dict[str, threading.Lock] = {}
        self._last: dict[str, _Last] = {}

    def _lock_for(self, client_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(client_id, threading.Lock())

    def execute(self, batch: ApprovedBatch, account: Account) -> TransitionResult:
        # Stateless checks first: who, what, and whether compliance really signed it.
        if batch.client_id != account.client_id:
            raise UnauthorisedTradeError("batch approved for a different account")
        digest = batch_digest(batch.client_id, batch.day, batch.orders, batch.cash_flow, batch.prices,
                              batch.base_state)
        if digest != batch.digest:
            raise UnauthorisedTradeError("batch contents changed after approval")
        expected_sig = hmac.new(self._key, digest.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_sig, batch.signature):
            raise UnauthorisedTradeError("missing or invalid compliance signature")

        with self._lock_for(account.client_id):  # check-and-book is atomic per account
            last = self._last.get(account.client_id)
            if last is not None and last.digest == digest:
                with self._guard:
                    self.duplicates_suppressed += 1
                return last.result  # retry of the batch just booked: no-op
            if last is not None and batch.day <= last.day:
                raise DoubleTradeError(f"{account.client_id} already traded on day {last.day}")
            if state_hash(account.units, account.cash) != batch.base_state:
                raise StaleApprovalError("account changed after the batch was approved")
            result = apply_batch(account.units, account.cash, batch.prices, batch.orders,
                                 batch.cash_flow, self.ref.cost)
            if not (np.array_equal(result.units, batch.expected.units) and result.cash == batch.expected.cash):
                raise UnauthorisedTradeError("booked state differs from approved state")
            account.units = result.units
            account.cash = result.cash
            self._last[account.client_id] = _Last(digest, batch.day, result)
        with self._guard:
            self.batches += 1
            self.fills += len(batch.orders)
        return result
