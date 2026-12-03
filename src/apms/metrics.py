"""Performance metrics from NAV series with external flows removed (time-weighted)."""

from __future__ import annotations

import numpy as np

from .market import TRADING_DAYS


def twr_returns(nav_end: np.ndarray, flows: np.ndarray, start_nav: float) -> np.ndarray:
    """Daily time-weighted returns. Flows are booked at the close, so r_t = (NAV_t - F_t) / NAV_{t-1} - 1."""
    prev = np.concatenate([[start_nav], nav_end[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev > 0, (nav_end - flows) / prev - 1.0, 0.0)
    return r


def summarise(r: np.ndarray, rf: float) -> dict:
    idx = np.cumprod(1 + r)
    years = len(r) / TRADING_DAYS
    total = float(idx[-1] - 1) if len(r) else 0.0
    cagr = float(idx[-1] ** (1 / years) - 1) if len(r) and idx[-1] > 0 else -1.0
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else 0.0
    excess = r - rf / TRADING_DAYS
    sharpe = float(excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 and excess.std() > 0 else 0.0
    downside = excess[excess < 0]
    sortino = (float(excess.mean() / downside.std(ddof=1) * np.sqrt(TRADING_DAYS))
               if len(downside) > 1 and downside.std() > 0 else 0.0)
    peak = np.maximum.accumulate(np.concatenate([[1.0], idx]))
    mdd = float((1 - np.concatenate([[1.0], idx]) / peak).max())
    return {"total_return": total, "cagr": cagr, "volatility": vol, "sharpe": sharpe,
            "sortino": sortino, "max_drawdown": mdd, "index": idx}


def sharpe_ci(r: np.ndarray, rf: float, n_boot: int = 1000, seed: int = 0, block: int = 21) -> tuple[float, float]:
    """95% stationary-block-bootstrap interval for the annualised Sharpe ratio."""
    rng = np.random.default_rng(seed)
    n = len(r)
    ex = r - rf / TRADING_DAYS
    out = np.empty(n_boot)
    nb = int(np.ceil(n / block))
    for k in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=nb)
        s = np.concatenate([ex[i:i + block] for i in starts])[:n]
        sd = s.std(ddof=1)
        out[k] = s.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
