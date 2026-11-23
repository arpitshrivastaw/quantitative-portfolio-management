#!/usr/bin/env python3
"""Fetch NIFTY-50 constituent daily prices from Yahoo Finance into a single CSV."""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)

UNIVERSE = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "INFY.NS": "Infosys",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "ITC.NS": "ITC",
    "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "LT.NS": "Larsen & Toubro",
    "AXISBANK.NS": "Axis Bank",
    "ASIANPAINT.NS": "Asian Paints",
    "MARUTI.NS": "Maruti Suzuki",
    "TITAN.NS": "Titan Company",
    "SUNPHARMA.NS": "Sun Pharmaceutical",
    "TATAMOTORS.NS": "Tata Motors",
    "WIPRO.NS": "Wipro",
    "HCLTECH.NS": "HCL Technologies",
    "ADANIENT.NS": "Adani Enterprises",
    "ULTRACEMCO.NS": "UltraTech Cement",
    "TATASTEEL.NS": "Tata Steel",
    "NTPC.NS": "NTPC",
    "POWERGRID.NS": "Power Grid Corporation",
    "BAJFINANCE.NS": "Bajaj Finance",
}
INDEX = {"^NSEI": "NIFTY 50"}

RANGE = "10y"
INTERVAL = "1d"


def fetch(symbol: str) -> pd.DataFrame:
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?range={RANGE}&interval={INTERVAL}&events=div%2Csplit")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.loads(r.read())
    res = d["chart"]["result"][0]
    ts = res["timestamp"]
    quote = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": pd.to_datetime(ts, unit="s").normalize(),
        "open": quote["open"], "high": quote["high"], "low": quote["low"],
        "close": quote["close"], "volume": quote["volume"],
    }).dropna(subset=["close"])
    return df.set_index("date")


def main():
    frames = {}
    meta = {}
    for sym, name in {**UNIVERSE, **INDEX}.items():
        for attempt in range(3):
            try:
                df = fetch(sym)
                frames[sym] = df["close"]
                meta[sym] = name
                print(f"{sym:16s} {name:32s} {len(df):5d} rows  "
                      f"{df.index.min().date()} -> {df.index.max().date()}")
                break
            except Exception as e:
                print(f"{sym:16s} attempt {attempt+1} failed: {e}")
                time.sleep(2)
        time.sleep(0.6)

    prices = pd.DataFrame(frames)
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    prices = prices.dropna(how="all")
    # Keep the last 6 years to bound file size, and drop rows where many tickers missing
    prices = prices.last("6Y")
    coverage = prices.notna().mean()
    keep = coverage[coverage > 0.97].index.tolist()
    prices = prices[keep]
    prices.to_csv(OUT / "nifty_prices.csv", float_format="%.4f")

    meta_rows = [{"ticker": s, "name": meta[s], "coverage_pct": round(100 * coverage[s], 1)}
                 for s in prices.columns]
    pd.DataFrame(meta_rows).to_csv(OUT / "nifty_universe.csv", index=False)
    print(f"\nSaved {OUT/'nifty_prices.csv'}: {prices.shape[0]} days x {prices.shape[1]} tickers")


if __name__ == "__main__":
    main()
