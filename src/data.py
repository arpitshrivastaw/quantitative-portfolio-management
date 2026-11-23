"""Data loading: prices -> simple returns -> annualised moments.

Ch. 1.1-1.2 of Brugière (2020): rate of return of an asset over [t, t+dt] is
X = (P_{t+dt} - P_t) / P_t. We work with daily simple returns and annualise
mean and covariance by the NSE trading-year convention (252 days).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def load_prices() -> pd.DataFrame:
    """Daily close prices, dates x tickers (stocks first, index last)."""
    prices = pd.read_csv(config.PRICES_CSV, index_col=0, parse_dates=True)
    return prices


def load_universe() -> pd.DataFrame:
    return pd.read_csv(config.UNIVERSE_CSV)


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns X_t = (P_t - P_{t-1}) / P_{t-1} (Ch. 1.1.2)."""
    return prices.pct_change(fill_method=None).dropna(how="all")


def annualised_moments(returns: pd.DataFrame):
    """Annualised mean vector and covariance matrix (Ch. 3.3.2).

    mu = daily mean * 252, Sigma = daily cov * 252.
    Returns (mu: Series, Sigma: DataFrame) on the common non-NaN sample.
    """
    df = returns.dropna()
    mu = df.mean() * config.TRADING_DAYS
    Sigma = df.cov() * config.TRADING_DAYS
    return mu, Sigma


def split_universe(prices: pd.DataFrame):
    """Return (stock_prices, index_series). The index proxies the Market Portfolio."""
    idx = prices[config.INDEX_TICKER]
    stocks = prices.drop(columns=[config.INDEX_TICKER])
    return stocks, idx
