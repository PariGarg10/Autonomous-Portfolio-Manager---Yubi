"""ResearchAgent: expected returns and covariance from *observed* prices only.

* Covariance: Ledoit-Wolf shrinkage of the 1y sample covariance toward its
  diagonal (shrinks noisy correlations), with per-asset vols blended toward a
  fast EWMA (half-life 21d) so risk reacts to regime changes within days.
* Expected returns: a constant-Sharpe prior (rf + 0.3 * vol) blended 20/80
  with a clipped 6-month momentum signal. The prior dominates on purpose:
  mean estimates are the noisiest input to mean-variance optimisation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..market import TRADING_DAYS


@dataclass(frozen=True)
class Forecast:
    mu: np.ndarray  # annual expected return
    cov: np.ndarray  # annual covariance
    tail_dof: float = 30.0  # Student-t degrees of freedom of standardised returns (fat-tail estimate)

    def var_multiplier(self, level: float) -> float:
        """VaR quantile, in units of sigma, of a unit-variance Student-t with the estimated tails."""
        from scipy.stats import t

        nu = self.tail_dof
        return float(t.ppf(level, nu) * np.sqrt((nu - 2) / nu))


def estimate_tail_dof(r: np.ndarray, halflife: int = 21) -> float:
    """Method-of-moments Student-t dof from pooled EWMA-standardised returns.

    Excess kurtosis k of a t(nu) is 6 / (nu - 4), so nu = 4 + 6 / k. Clamped to
    [4.5, 30] (finite kurtosis; ~normal at 30). Learned from observed prices only.
    """
    lam = 0.5 ** (1.0 / halflife)
    var = r[:20].var(axis=0) + 1e-12
    z = []
    for x in r[20:]:
        z.append(x / np.sqrt(var))
        var = lam * var + (1 - lam) * x**2
    z = np.concatenate(z) if z else np.zeros(1)
    k = float(((z - z.mean()) ** 4).mean() / z.var() ** 2 - 3.0) if z.var() > 0 else 0.0
    if k <= 0.2:
        return 30.0
    return float(np.clip(4.0 + 6.0 / k, 4.5, 30.0))


def ledoit_wolf_diag(x: np.ndarray) -> tuple[np.ndarray, float]:
    """LW shrinkage toward the diagonal of the sample covariance. Returns (cov, intensity)."""
    t, n = x.shape
    x = x - x.mean(axis=0)
    s = x.T @ x / t
    target = np.diag(np.diag(s))
    off = s - target
    d2 = float((off**2).sum())
    if d2 <= 0:
        return s, 1.0
    # b2: variance of the sample covariance's off-diagonal entries.
    xx = x[:, :, None] * x[:, None, :]  # [t, n, n]
    dev = xx - s
    mask = ~np.eye(n, dtype=bool)
    b2 = float((dev[:, mask] ** 2).sum()) / t**2
    delta = min(b2, d2) / d2
    return delta * target + (1 - delta) * s, delta


class ResearchAgent:
    def __init__(self, risk_free_rate: float, lookback: int = 252, ewma_halflife: int = 21,
                 prior_sharpe: float = 0.3, signal_weight: float = 0.2):
        self.rf = risk_free_rate
        self.lookback = lookback
        self.halflife = ewma_halflife
        self.prior_sharpe = prior_sharpe
        self.signal_weight = signal_weight

    def forecast(self, history: np.ndarray) -> Forecast:
        if history.shape[0] < 61:
            raise ValueError("research needs at least 60 returns")
        px = history[-(self.lookback + 1):]
        r = px[1:] / px[:-1] - 1.0
        cov, _ = ledoit_wolf_diag(r)
        # EWMA variance for responsiveness.
        lam = 0.5 ** (1.0 / self.halflife)
        w = lam ** np.arange(r.shape[0])[::-1]
        w /= w.sum()
        ewma_var = (w[:, None] * (r - r.mean(axis=0)) ** 2).sum(axis=0)
        sd_lw = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        sd = np.sqrt(0.5 * sd_lw**2 + 0.5 * ewma_var)
        corr = cov / np.outer(sd_lw, sd_lw)
        cov_d = corr * np.outer(sd, sd)
        cov_a = cov_d * TRADING_DAYS
        cov_a = 0.5 * (cov_a + cov_a.T) + 1e-10 * np.eye(cov_a.shape[0])

        vol = np.sqrt(np.diag(cov_a))
        prior = self.rf + self.prior_sharpe * vol
        window = min(126, r.shape[0] - 5)
        mom = (px[-6] / px[-6 - window] - 1.0) * (TRADING_DAYS / window)
        mom = np.clip(mom, -0.5, 0.5)
        mu = (1 - self.signal_weight) * prior + self.signal_weight * mom
        mu = np.clip(mu, self.rf - 0.10, self.rf + 0.25)
        return Forecast(mu=mu, cov=cov_a, tail_dof=estimate_tail_dof(r))
