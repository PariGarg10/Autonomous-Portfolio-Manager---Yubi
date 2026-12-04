import numpy as np
import pytest

from apms.agents.research import ResearchAgent, ledoit_wolf_diag
from apms.market import LookaheadError, MarketFeed, MarketSimulator, load_prices_csv, save_prices_csv
from apms.universe import DEFAULT_UNIVERSE


def path(seed=0, days=100, **kw):
    return MarketSimulator(DEFAULT_UNIVERSE, **kw).generate(days, 120, np.random.default_rng(seed))


def test_deterministic_and_positive():
    a, b = path(3), path(3)
    assert np.array_equal(a.prices, b.prices)
    assert np.all(a.prices > 0) and np.all(np.isfinite(a.prices))


def test_feed_has_no_lookahead():
    feed = MarketFeed(path())
    feed.advance()
    assert feed.history().shape[0] == 121
    with pytest.raises(LookaheadError):
        feed.prices(1)
    with pytest.raises(ValueError):
        feed.history()[0, 0] = 1.0  # read-only view


def test_feed_end():
    feed = MarketFeed(path(days=2))
    feed.advance(), feed.advance()
    with pytest.raises(StopIteration):
        feed.advance()


def test_price_shock_applied():
    base = path(5)
    shocked = MarketSimulator(DEFAULT_UNIVERSE, price_shocks={10: {0: -0.5}}).generate(
        100, 120, np.random.default_rng(5))
    t = 120 + 10
    ratio = (shocked.prices[t, 0] / shocked.prices[t - 1, 0]) / (base.prices[t, 0] / base.prices[t - 1, 0])
    assert ratio == pytest.approx(0.5)


def test_csv_roundtrip(tmp_path):
    p = path()
    tickers = tuple(i.ticker for i in DEFAULT_UNIVERSE)
    save_prices_csv(tmp_path / "p.csv", p, tickers)
    q = load_prices_csv(tmp_path / "p.csv", tickers, 100)
    assert q.burn_in == 120 and np.allclose(q.prices, p.prices, rtol=1e-6)


def test_csv_rejects_bad_data(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("day,A\n" + "\n".join(f"{i},{1.0 if i else -1.0}" for i in range(100)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_prices_csv(f, ("A",), 10)


def test_ledoit_wolf_is_psd_and_shrinks():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 20))  # more assets than comfortable for the sample size
    cov, delta = ledoit_wolf_diag(x)
    assert 0 <= delta <= 1
    assert np.linalg.eigvalsh(cov).min() > 0


def test_research_reacts_to_vol_spike():
    p = path(1, days=200)
    agent = ResearchAgent(0.035)
    calm = agent.forecast(p.prices[:200])
    hist = p.prices[:260].copy()
    rng = np.random.default_rng(0)
    for t in range(240, 260):  # 20 days of 5x vol
        hist[t] = hist[t - 1] * (1 + rng.normal(0, 0.05, hist.shape[1]))
    stressed = agent.forecast(hist)
    assert np.median(np.diag(stressed.cov) / np.diag(calm.cov)) > 1.5
    assert np.all(np.isfinite(stressed.mu))
