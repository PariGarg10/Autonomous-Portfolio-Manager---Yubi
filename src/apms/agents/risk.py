"""RiskAgent: turns market and account state into a volatility budget for the PM.

* Market regime: if the 21-day realised vol of an equal-weight basket of the
  universe exceeds 1.6x its 1-year vol, the market is flagged as stressed and
  every client's vol target is cut to 75%.
* Client drawdown: if a client's time-weighted index falls more than their
  tolerance below its high-water mark, that client's vol target is cut to 60%
  until the drawdown recovers to half the tolerance (hysteresis avoids flapping).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..domain import Mandate


@dataclass
class ClientRiskState:
    peak: float = 1.0
    index: float = 1.0
    derisked: bool = False


@dataclass
class RiskAgent:
    enabled: bool = True
    stress_ratio: float = 1.6
    stress_multiplier: float = 0.75
    derisk_multiplier: float = 0.6
    market_stressed: bool = False
    clients: dict[str, ClientRiskState] = field(default_factory=dict)

    def update_market(self, history: np.ndarray) -> bool:
        """Returns True if the regime flag flipped today."""
        r = history[-253:]
        rets = (r[1:] / r[:-1] - 1).mean(axis=1)
        short = rets[-21:].std()
        long = rets.std()
        stressed = bool(long > 0 and short > self.stress_ratio * long)
        flipped = stressed != self.market_stressed
        self.market_stressed = stressed
        return flipped

    def update_client(self, client_id: str, daily_return: float, mandate: Mandate) -> bool:
        """Feed the client's time-weighted daily return. Returns True if the de-risk flag flipped."""
        s = self.clients.setdefault(client_id, ClientRiskState())
        s.index *= 1 + daily_return
        s.peak = max(s.peak, s.index)
        dd = 1 - s.index / s.peak
        was = s.derisked
        if not s.derisked and dd > mandate.max_drawdown_tolerance:
            s.derisked = True
        elif s.derisked and dd < 0.5 * mandate.max_drawdown_tolerance:
            s.derisked = False
        return was != s.derisked

    def vol_budget(self, client_id: str, mandate: Mandate) -> float:
        cap = mandate.target_vol
        if not self.enabled:
            return cap
        if self.market_stressed:
            cap *= self.stress_multiplier
        if self.clients.get(client_id, ClientRiskState()).derisked:
            cap *= self.derisk_multiplier
        return cap
