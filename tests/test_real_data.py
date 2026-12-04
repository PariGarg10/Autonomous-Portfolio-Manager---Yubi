"""Real ETF prices (data/real/prices.csv): window selection, no lookahead, invariants."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from apms import runner
from apms.config import SimConfig
from apms.market import MarketFeed, load_prices_csv
from apms.universe import DEFAULT_UNIVERSE
from helpers import assert_hard_invariants

REAL = "data/real/prices.csv"
TICKERS = tuple(i.ticker for i in DEFAULT_UNIVERSE)


def test_window_selects_history_and_drops_the_future():
    m = load_prices_csv(REAL, TICKERS, 504, start="2020-01-02")
    assert m.burn_in == 252 and m.n_days == 504
    assert m.dates[m.burn_in] == "2020-01-02"
    assert m.dates[-1] == "2021-12-30"  # nothing after the window is loaded
    assert m.prices.shape == (756, len(TICKERS))
    assert m.rf_series is not None and m.rf_series.shape == (756,)


def test_covid_crash_is_in_the_data():
    m = load_prices_csv(REAL, TICKERS, 504, start="2020-01-02")
    spy = m.prices[:, TICKERS.index("EQ_US")]
    d = list(m.dates)
    assert spy[d.index("2020-03-23")] / spy[d.index("2020-02-19")] < 0.70


def test_bad_window_is_rejected():
    with pytest.raises(ValueError):
        load_prices_csv(REAL, TICKERS, 504, start="2019-01-02")  # no 252-day look-back
    with pytest.raises(ValueError):
        load_prices_csv(REAL, TICKERS, 504, start="2023-06-01")  # runs past the data
    with pytest.raises(ValueError):
        load_prices_csv(REAL, TICKERS, 504, start="2020-01-01")  # holiday, not a row


def test_rate_feed_has_no_lookahead():
    feed = MarketFeed(load_prices_csv(REAL, TICKERS, 504, start="2022-01-03"))
    feed.advance()
    first = feed.rate()
    assert first < 0.01  # T-bill yield in January 2022 was near zero, not the window average
    for _ in range(400):
        feed.advance()
    assert feed.rate() > 0.03  # and it rose through 2022-23


def _ledger(prices_path, days=40):
    cfg = replace(SimConfig(), n_clients=8, n_days=days, scenario="adversarial")
    return runner.run(cfg, prices_path=prices_path, start="2022-01-03")


def test_future_rates_do_not_change_past_decisions(tmp_path):
    """Change every T-bill rate after day 20: every ledger entry before day 20 is identical."""
    with open(REAL, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    start = [r["date"] for r in rows].index("2022-01-03")
    for r in rows[start + 20:]:
        r["RF"] = "10.0"
    alt = tmp_path / "alt.csv"
    with open(alt, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    a, b = _ledger(REAL), _ledger(alt)
    before = lambda res: [e for e in res.ledger.entries if e["day"] < 20 and e["kind"] != "RUN_COMPLETE"]  # noqa: E731
    assert before(a) == before(b) and len(before(a)) > 50
    assert a.ledger.head != b.ledger.head  # and the later rates do matter


def test_invariants_hold_on_real_prices():
    res = runner.run(replace(SimConfig(), n_days=120, scenario="adversarial"),
                     prices_path=REAL, start="2020-01-02")  # through the COVID crash
    assert_hard_invariants(res)
    navs = np.array([b.nav_end[-1] for b in res.books])
    assert np.all(navs > 0)


def test_fetch_alignment_offline(monkeypatch, tmp_path):
    """The downloader aligns every series to NYSE days (last value on or before), offline."""
    from apms import fetch_real

    nyse = {"2024-01-02": 1.0, "2024-01-03": 1.0, "2024-01-05": 1.0}  # 01-04 missing on purpose
    def fake(symbol, start, end):
        if symbol == "BTC-USD":  # trades every day, including the weekend
            return {"2024-01-01": 40.0, "2024-01-02": 41.0, "2024-01-04": 44.0, "2024-01-06": 46.0}
        return {d: 100.0 + i for i, d in enumerate(nyse)}

    monkeypatch.setattr(fetch_real, "fetch", fake)
    calendar, cols = fetch_real.build("2024-01-01", "2024-01-07")
    assert calendar == sorted(nyse)
    assert cols["CRYPTO"] == [41.0, 41.0, 44.0]  # last close on or before each NYSE day
    assert set(cols) == set(fetch_real.PROXIES) | {"RF"}
    out = tmp_path / "p.csv"
    monkeypatch.setattr(fetch_real, "build", lambda a, b: (calendar, cols))
    assert fetch_real.main(["--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").splitlines()[0].startswith("date,GOVT_S")
    assert (tmp_path / "SOURCE.json").exists()


def test_fetch_rejects_late_starting_series(monkeypatch):
    from apms import fetch_real

    def fake(symbol, start, end):
        days = ["2024-01-02", "2024-01-03"]
        return {days[-1]: 1.0} if symbol == "GLD" else dict.fromkeys(days, 1.0)

    monkeypatch.setattr(fetch_real, "fetch", fake)
    with pytest.raises(ValueError, match="GOLD starts after"):
        fetch_real.build("2024-01-01", "2024-01-05")
