"""Market simulator (regime-switching factor model, fat tails) and a no-lookahead feed.

The simulator is only used to *produce* prices. Agents never see its parameters:
they observe prices through ``MarketFeed``, which refuses to reveal the future.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .domain import Instrument

TRADING_DAYS = 252

CALM, STRESS, RECOVERY = 0, 1, 2
REGIME_NAMES = ("calm", "stress", "recovery")

# Per regime: factor annual vols, factor annual excess drift, factor correlation.
_FACTOR_VOL = np.array(
    [
        [0.14, 0.06, 0.05, 0.15],  # calm
        [0.35, 0.09, 0.12, 0.27],  # stress
        [0.20, 0.07, 0.07, 0.18],  # recovery
    ]
)
# Calibrated so that, under the chain's stationary mix (calm 73%, stress 12%,
# recovery 15%), the long-run annual excess drift is roughly equity +5.5%,
# rates +1.5%, credit +1.8%, commodity +1%: a realistic premium, while each
# stress spell still costs equity roughly 5-10% in a few weeks.
_FACTOR_DRIFT = np.array(
    [
        [0.09, 0.01, 0.03, 0.02],
        [-0.45, 0.06, -0.15, -0.10],
        [0.30, 0.00, 0.10, 0.05],
    ]
)


def _corr(eq_rates: float, eq_credit: float, eq_comm: float, rates_credit: float) -> np.ndarray:
    c = np.eye(4)
    c[0, 1] = c[1, 0] = eq_rates
    c[0, 2] = c[2, 0] = eq_credit
    c[0, 3] = c[3, 0] = eq_comm
    c[1, 2] = c[2, 1] = rates_credit
    c[1, 3] = c[3, 1] = 0.0
    c[2, 3] = c[3, 2] = 0.2
    return c


_FACTOR_CORR = (
    _corr(-0.20, 0.50, 0.30, 0.10),
    _corr(-0.40, 0.80, 0.50, -0.20),
    _corr(-0.25, 0.60, 0.35, 0.05),
)

# Daily Markov transition matrix between regimes.
_TRANSITION = np.array(
    [
        [0.996, 0.004, 0.000],
        [0.000, 0.970, 0.030],
        [0.020, 0.005, 0.975],
    ]
)


@dataclass
class MarketPath:
    prices: np.ndarray  # [burn_in + n_days, n]  closing prices
    regimes: np.ndarray  # [burn_in + n_days]  (-1 when unknown, e.g. loaded data)
    burn_in: int
    dates: tuple[str, ...] | None = None  # calendar dates (real data only)
    rf_series: np.ndarray | None = None  # annual cash rate per row (real data only)

    @property
    def n_days(self) -> int:
        return self.prices.shape[0] - self.burn_in


@dataclass
class MarketSimulator:
    instruments: tuple[Instrument, ...]
    risk_free_rate: float = 0.035
    t_dof: float = 5.0
    forced_regimes: dict[int, int] = field(default_factory=dict)  # sim day -> regime
    price_shocks: dict[int, dict[int, float]] = field(default_factory=dict)  # day -> {idx: ret}

    def generate(self, n_days: int, burn_in: int, rng: np.random.Generator) -> MarketPath:
        n = len(self.instruments)
        total = burn_in + n_days
        betas = np.array([i.factor_betas for i in self.instruments])  # [n, 4]
        idio = np.array([i.idio_vol for i in self.instruments]) / np.sqrt(TRADING_DAYS)
        alpha = np.array([i.alpha for i in self.instruments]) / TRADING_DAYS
        rf = self.risk_free_rate / TRADING_DAYS
        chols = [
            np.linalg.cholesky(np.outer(v, v) * c / TRADING_DAYS)
            for v, c in zip(_FACTOR_VOL, _FACTOR_CORR, strict=True)
        ]
        # Student-t innovations rescaled to unit variance -> fat tails.
        t_scale = np.sqrt((self.t_dof - 2) / self.t_dof)

        prices = np.empty((total, n))
        regimes = np.empty(total, dtype=int)
        p = np.full(n, 100.0)
        regime = CALM
        for t in range(total):
            sim_day = t - burn_in
            if t > 0:
                regime = int(rng.choice(3, p=_TRANSITION[regime]))
            if sim_day in self.forced_regimes:
                regime = self.forced_regimes[sim_day]
            regimes[t] = regime
            z_f = rng.standard_t(self.t_dof, size=4) * t_scale
            z_e = rng.standard_t(self.t_dof, size=n) * t_scale
            f = _FACTOR_DRIFT[regime] / TRADING_DAYS + chols[regime] @ z_f
            r = rf + alpha + betas @ f + idio * z_e
            for idx, shock in self.price_shocks.get(sim_day, {}).items():
                r[idx] = (1 + r[idx]) * (1 + shock) - 1
            r = np.maximum(r, -0.95)  # limited liability
            p = p * (1 + r)
            prices[t] = p
        return MarketPath(prices=prices, regimes=regimes, burn_in=burn_in)


class LookaheadError(RuntimeError):
    """Raised if any agent asks for data from the future."""


class MarketFeed:
    """Reveals prices one day at a time; history only up to the current day."""

    def __init__(self, path: MarketPath):
        if path.burn_in < 60:
            raise ValueError("need at least 60 days of history before the simulation")
        self._path = path
        self._t = -1  # simulation day; -1 = before first trading day

    @property
    def day(self) -> int:
        return self._t

    @property
    def n_days(self) -> int:
        return self._path.n_days

    def advance(self) -> np.ndarray:
        if self._t + 1 >= self._path.n_days:
            raise StopIteration("end of market data")
        self._t += 1
        return self.prices(self._t)

    def prices(self, day: int) -> np.ndarray:
        if day > self._t:
            raise LookaheadError(f"day {day} requested on day {self._t}")
        return self._path.prices[self._path.burn_in + day].copy()

    def rate(self) -> float | None:
        """Today's annual cash rate, if the data has one (no future values are visible)."""
        rf = self._path.rf_series
        return None if rf is None else float(rf[self._path.burn_in + self._t])

    def history(self) -> np.ndarray:
        """All closes up to and including today (read-only view)."""
        view = self._path.prices[: self._path.burn_in + self._t + 1]
        view = view.view()
        view.flags.writeable = False
        return view


def load_prices_csv(path: str | Path, tickers: tuple[str, ...], n_days: int | None,
                    start: str | None = None, history: int = TRADING_DAYS) -> MarketPath:
    """CSV with a header ``date,<ticker>,...[,RF]``.

    Without ``start``: the last ``n_days`` rows are simulated and the rest is history.
    With ``start`` (a date in the first column): ``history`` rows before it are the
    agents' look-back, and ``n_days`` rows from it are the simulated window; rows after
    the window are dropped, so they cannot leak. An optional ``RF`` column (annual
    percent, e.g. the T-bill yield) becomes the cash rate, revealed one day at a time.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [t for t in tickers if t not in fields]
        if missing:
            raise ValueError(f"price file missing tickers: {missing}")
        raw = list(reader)
    prices = np.array([[float(row[t]) for t in tickers] for row in raw], dtype=float)
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("prices must be finite and positive")
    dates = tuple(row[fields[0]] for row in raw)
    rf_col = np.array([float(row["RF"]) / 100 for row in raw]) if "RF" in fields else None
    total = prices.shape[0]
    if start is not None:
        if start not in dates:
            raise ValueError(f"start date {start} is not a row of {path}")
        s = dates.index(start)
        n_days = n_days or TRADING_DAYS * 2
        if s < history or s + n_days > total:
            raise ValueError(f"window {start} + {n_days} days needs {history} rows before it "
                             f"and fits rows {history}..{total}")
        lo, hi = s - history, s + n_days
    else:
        n_days = n_days or max(total - TRADING_DAYS, total // 2)
        lo, hi = 0, total
    burn_in = (hi - lo) - n_days
    if burn_in < 60:
        raise ValueError("need at least 60 history rows before the simulated window")
    return MarketPath(prices=prices[lo:hi], regimes=np.full(hi - lo, -1), burn_in=burn_in,
                      dates=dates[lo:hi], rf_series=None if rf_col is None else rf_col[lo:hi])


def save_prices_csv(path: str | Path, market: MarketPath, tickers: tuple[str, ...]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["day", *tickers])
        for t, row in enumerate(market.prices):
            w.writerow([t - market.burn_in, *(f"{x:.6f}" for x in row)])
