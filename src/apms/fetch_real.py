"""Download real daily prices for the 20 instruments (ETF proxies) and the T-bill rate.

  python -m apms.fetch_real --out data/real/prices.csv

Source: Yahoo Finance chart API (dividend- and split-adjusted closes, i.e. total return).
The repository ships the resulting CSV, so a run never needs the network; this script
only documents and reproduces how the file was made.

Each model instrument is mapped to a liquid US-listed fund with the same exposure.
Bitcoin trades every day; it is sampled on NYSE trading days (last close on or before).
The 13-week T-bill yield (^IRX, in percent) goes in column ``RF`` and sets the cash rate.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime
from pathlib import Path

# model ticker -> (Yahoo symbol, what it is)
PROXIES: dict[str, tuple[str, str]] = {
    "GOVT_S": ("SHY", "iShares 1-3 Year Treasury Bond ETF"),
    "MUNI": ("MUB", "iShares National Muni Bond ETF"),
    "GOVT_L": ("TLT", "iShares 20+ Year Treasury Bond ETF"),
    "CORP_IG": ("LQD", "iShares iBoxx $ Investment Grade Corporate Bond ETF"),
    "CORP_HY": ("HYG", "iShares iBoxx $ High Yield Corporate Bond ETF"),
    "EM_DEBT": ("EMB", "iShares J.P. Morgan USD Emerging Markets Bond ETF"),
    "EQ_US": ("SPY", "SPDR S&P 500 ETF"),
    "EQ_DIV": ("VIG", "Vanguard Dividend Appreciation ETF"),
    "EQ_TECH": ("XLK", "Technology Select Sector SPDR"),
    "EQ_HLTH": ("XLV", "Health Care Select Sector SPDR"),
    "EQ_FIN": ("XLF", "Financial Select Sector SPDR"),
    "EQ_ENGY": ("XLE", "Energy Select Sector SPDR"),
    "EQ_TOBC": ("MO", "Altria Group (no US tobacco ETF exists; largest US tobacco stock)"),
    "EQ_DEFN": ("ITA", "iShares U.S. Aerospace & Defense ETF"),
    "EQ_SMALL": ("IWM", "iShares Russell 2000 ETF"),
    "EQ_EM": ("EEM", "iShares MSCI Emerging Markets ETF"),
    "GOLD": ("GLD", "SPDR Gold Shares"),
    "REIT": ("VNQ", "Vanguard Real Estate ETF"),
    "INFRA": ("IGF", "iShares Global Infrastructure ETF"),
    "CRYPTO": ("BTC-USD", "Bitcoin in USD"),
}
RATE_SYMBOL = "^IRX"
CALENDAR_SYMBOL = "SPY"  # NYSE trading days
URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}"
       "&interval=1d&events=div%2Csplit&includeAdjustedClose=true")


def _epoch(d: str) -> int:
    return int(datetime.fromisoformat(d).replace(tzinfo=UTC).timestamp())


def fetch(symbol: str, start: str, end: str) -> dict[str, float]:
    """Return {YYYY-MM-DD: adjusted close} for one symbol."""
    url = URL.format(sym=urllib.parse.quote(symbol), p1=_epoch(start), p2=_epoch(end))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (apms research script)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.load(resp)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    res = payload["chart"]["result"][0]
    offset = res["meta"].get("gmtoffset", 0)
    ind = res["indicators"]
    closes = ind.get("adjclose", [{}])[0].get("adjclose") or ind["quote"][0]["close"]
    out = {}
    for ts, px in zip(res["timestamp"], closes, strict=True):
        if px is not None and px > 0:
            out[datetime.fromtimestamp(ts + offset, UTC).date().isoformat()] = float(px)
    return out


def build(start: str, end: str) -> tuple[list[str], dict[str, list[float]]]:
    calendar = sorted(fetch(CALENDAR_SYMBOL, start, end))
    series = {t: fetch(sym, start, end) for t, (sym, _) in PROXIES.items()}
    series["RF"] = fetch(RATE_SYMBOL, start, end)
    cols: dict[str, list[float]] = {}
    for t, s in series.items():
        keys = sorted(s)
        vals, k, last = [], 0, None
        for d in calendar:  # last observation on or before each trading day
            while k < len(keys) and keys[k] <= d:
                last = s[keys[k]]
                k += 1
            vals.append(last)
        first = next((i for i, v in enumerate(vals) if v is not None), None)
        if first is None:
            raise ValueError(f"no data for {t}")
        if first > 0:
            raise ValueError(f"{t} starts after {calendar[0]}; choose a later start")
        cols[t] = vals
    return calendar, cols


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2018-12-01")
    p.add_argument("--end", default="2024-04-01")
    p.add_argument("--out", default="data/real/prices.csv")
    a = p.parse_args(argv)
    calendar, cols = build(a.start, a.end)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", *cols])
        for i, d in enumerate(calendar):
            w.writerow([d, *(f"{cols[t][i]:.6f}" for t in cols)])
    meta = {
        "source": "Yahoo Finance chart API, adjusted close (dividends and splits reinvested)",
        "fetched": date.today().isoformat(), "start": calendar[0], "end": calendar[-1],
        "rows": len(calendar), "rf_column": f"{RATE_SYMBOL} 13-week T-bill yield, percent",
        "proxies": {t: {"symbol": s, "name": n} for t, (s, n) in PROXIES.items()},
    }
    (out.parent / "SOURCE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(calendar)} trading days, {calendar[0]} .. {calendar[-1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
