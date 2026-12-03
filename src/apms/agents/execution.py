"""ExecutionAgent: books approved batches at the closing price. Nothing else."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

import numpy as np

from ..transition import TransitionResult, apply_batch, batch_digest
from ..universe import ReferenceData
from .compliance import ApprovedBatch


class UnauthorisedTradeError(RuntimeError):
    """A batch without a valid compliance signature reached execution."""


@dataclass
class Account:
    client_id: str
    units: np.ndarray
    cash: float


class ExecutionAgent:
    def __init__(self, ref: ReferenceData, verify_key: bytes):
        self.ref = ref
        self._key = verify_key
        self.batches = 0
        self.fills = 0
        self.notional = 0.0
        self.costs = 0.0

    def execute(self, batch: ApprovedBatch, account: Account) -> TransitionResult:
        if batch.client_id != account.client_id:
            raise UnauthorisedTradeError("batch approved for a different account")
        digest = batch_digest(batch.client_id, batch.day, batch.orders, batch.cash_flow, batch.prices)
        if digest != batch.digest:
            raise UnauthorisedTradeError("batch contents changed after approval")
        expected_sig = hmac.new(self._key, digest.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_sig, batch.signature):
            raise UnauthorisedTradeError("missing or invalid compliance signature")
        result = apply_batch(account.units, account.cash, batch.prices, batch.orders,
                             batch.cash_flow, self.ref.cost)
        if not (np.array_equal(result.units, batch.expected.units) and result.cash == batch.expected.cash):
            raise UnauthorisedTradeError("booked state differs from approved state")
        account.units = result.units
        account.cash = result.cash
        self.batches += 1
        self.fills += len(batch.orders)
        self.notional += result.traded_notional
        self.costs += result.costs
        return result
