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
    sharpe = (float(excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS))
              if len(r) > 1 and excess.std() > 0 else 0.0)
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


def kupiec_pof(exceptions: int, n: int, p: float) -> float:
    """Kupiec proportion-of-failures test p-value (H0: true exception rate == p)."""
    from scipy.stats import chi2

    if n == 0:
        return 1.0
    x = exceptions
    phat = x / n
    def ll(q):  # binomial log-likelihood, safe at the edges
        return (n - x) * np.log(1 - q) + (x * np.log(q) if x > 0 else 0.0)
    # At phat in {0, 1} the unrestricted log-likelihood is exactly 0.
    lr = -2 * ll(p) if phat in (0.0, 1.0) else -2 * (ll(p) - ll(phat))
    return float(1 - chi2.cdf(lr, 1))


def risk_calibration(pred: list[np.ndarray], realised: list[np.ndarray], n_bins: int = 8,
                     quantiles: list[np.ndarray] | None = None,
                     means: list[np.ndarray] | None = None) -> dict:
    """Ex-ante daily vol (made at the close of day t) against the realised return of day t+1.

    Returns the standardised-return spread (1.0 = perfectly calibrated), VaR
    exception rates at 95% / 99% with Kupiec p-values, and a calibration curve
    of predicted vs realised annualised vol by bucket of predicted vol.
    """
    s = np.concatenate([p[:-1] for p in pred])
    r = np.concatenate([x[1:] for x in realised])
    qs = (np.concatenate([q[:-1] for q in quantiles]) if quantiles is not None
          else np.tile([1.6448536, 2.3263479], (len(s), 1)))
    mu = np.concatenate([m[:-1] for m in means]) if means is not None else np.zeros(len(s))
    ok = s > 1e-8
    s, r, qs, mu = s[ok], r[ok], qs[ok], mu[ok]
    z = r / s
    out = {"observations": int(len(z)), "z_std": float(z.std(ddof=1)) if len(z) > 1 else 0.0}
    for col, level in enumerate((0.95, 0.99)):
        exc = int((r < mu - qs[:, col] * s).sum())  # VaR = -(expected return - q * sigma)
        out[f"var{int(level * 100)}_exception_rate"] = exc / len(z) if len(z) else 0.0
        out[f"var{int(level * 100)}_expected_rate"] = 1 - level
        out[f"var{int(level * 100)}_kupiec_p"] = kupiec_pof(exc, len(z), 1 - level)
        normal_q = 1.6448536 if level == 0.95 else 2.3263479
        n_exc = int((r < -normal_q * s).sum())
        out[f"var{int(level * 100)}_normal_exception_rate"] = n_exc / len(z) if len(z) else 0.0
        out[f"var{int(level * 100)}_normal_kupiec_p"] = kupiec_pof(n_exc, len(z), 1 - level)
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1)) if len(s) else np.array([])
    curve = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (s >= lo) & (s <= hi)
        if m.sum() > 30:
            curve.append({"predicted_vol": float(s[m].mean() * np.sqrt(TRADING_DAYS)),
                          "realised_vol": float(r[m].std(ddof=1) * np.sqrt(TRADING_DAYS)),
                          "n": int(m.sum())})
    out["curve"] = curve
    # Pooled observations share one market (not independent), so also test each client's
    # own series: the share of clients whose VaR passes Kupiec at the 5% level.
    if quantiles is not None:
        for col, level in enumerate((0.95, 0.99)):
            passed = total = 0
            for k in range(len(pred)):
                sk, rk = pred[k][:-1], realised[k][1:]
                qk = quantiles[k][:-1, col]
                mk = means[k][:-1] if means is not None else 0.0
                okk = sk > 1e-8
                if okk.sum() < 100:
                    continue
                exc = int((rk[okk] < (mk[okk] if means is not None else 0.0) - qk[okk] * sk[okk]).sum())
                total += 1
                passed += kupiec_pof(exc, int(okk.sum()), 1 - level) >= 0.05
            out[f"var{int(level * 100)}_clients_passing_kupiec"] = f"{passed}/{total}"
    return out


def risk_matched(r_bench: np.ndarray, target_vol: float, rf: float) -> np.ndarray:
    """Benchmark returns de-levered with cash to a given realised vol (ex-post, for comparison only)."""
    v = r_bench.std(ddof=1) * np.sqrt(TRADING_DAYS) if len(r_bench) > 1 else 0.0
    k = min(1.0, target_vol / v) if v > 0 else 1.0
    return k * r_bench + (1 - k) * rf / TRADING_DAYS
