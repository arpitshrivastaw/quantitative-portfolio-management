"""Markowitz frontier without a risk-free asset — Ch. 3-4 of Brugière (2020).

Merton's (1972) closed-form parametrisation. With mu the vector of expected
returns and Sigma the invertible covariance matrix, define

    a = 1' S^-1 1,   b = 1' S^-1 mu,   c = mu' S^-1 mu,   d = a c - b^2

The set of efficient portfolios F(sigma, m) satisfies the hyperbola

    sigma^2(m) = (a m^2 - 2 b m + c) / d.

Two-fund theorem (Prop. 4.3.1): every efficient portfolio is an affine mix of
any two distinct efficient portfolios.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FrontierABC:
    """Merton's a, b, c, d scalars and the derived minimum-variance portfolio."""
    a: float
    b: float
    c: float
    d: float
    S_inv: np.ndarray
    mu: np.ndarray

    @property
    def m_gmv(self) -> float:
        """Expected return of the global minimum-variance portfolio: b/a."""
        return self.b / self.a

    @property
    def sigma_gmv(self) -> float:
        """Volatility of the GMV portfolio: 1/sqrt(a)."""
        return 1.0 / np.sqrt(self.a)

    def sigma(self, m: float | np.ndarray) -> float | np.ndarray:
        """Frontier volatility at target expected return m (hyperbola)."""
        return np.sqrt((self.a * np.square(m) - 2 * self.b * m + self.c) / self.d)

    def m_range(self, spread: float = 2.0):
        """Plot range around the GMV return."""
        half = spread * self.sigma_gmv
        return self.m_gmv - half, self.m_gmv + half


def abc_from_moments(mu: np.ndarray, Sigma: np.ndarray) -> FrontierABC:
    """Compute a, b, c, d and Sigma^-1 from annualised moments."""
    S_inv = np.linalg.inv(Sigma)
    one = np.ones(len(mu))
    a = float(one @ S_inv @ one)
    b = float(one @ S_inv @ mu)
    c = float(mu @ S_inv @ mu)
    d = a * c - b * b
    if d <= 0:
        raise ValueError("d = ac - b^2 must be positive for an invertible Sigma")
    return FrontierABC(a=a, b=b, c=c, d=d, S_inv=S_inv, mu=mu)


def gmv_portfolio(f: FrontierABC) -> np.ndarray:
    """Global minimum-variance portfolio: pi = Sigma^-1 1 / a (Prop. 4.2.1)."""
    return f.S_inv @ np.ones(len(f.mu)) / f.a


def efficient_portfolio(f: FrontierABC, m_target: float) -> np.ndarray:
    """Efficient portfolio with expected return exactly m_target (Ch. 4.1).

    pi*(m) = [ (c - b m) Sigma^-1 1 + (a m - b) Sigma^-1 mu ] / d
    """
    one = np.ones(len(f.mu))
    return ((f.c - f.b * m_target) * (f.S_inv @ one)
            + (f.a * m_target - f.b) * (f.S_inv @ f.mu)) / f.d


def portfolio_stats(pi: np.ndarray, mu: np.ndarray, Sigma: np.ndarray):
    """(expected return, volatility) of portfolio pi (weights summing to 1)."""
    m = float(pi @ mu)
    s = float(np.sqrt(pi @ Sigma @ pi))
    return m, s


def two_fund_check(f: FrontierABC, m1: float, m2: float, m3: float) -> float:
    """Verify the two-fund theorem: portfolio(m3) is a mix of m1 and m2.

    Returns the max absolute reconstruction error.
    """
    p1, p2, p3 = (efficient_portfolio(f, m) for m in (m1, m2, m3))
    # solve p3 = w p1 + (1-w) p2 in least squares
    A = np.column_stack([p1 - p2, np.ones(0)]) if False else None
    w = np.linalg.lstsq(np.column_stack([p1, p2]), p3, rcond=None)[0]
    # normalise weights to sum 1
    w = w / w.sum()
    recon = w[0] * p1 + w[1] * p2
    return float(np.max(np.abs(recon - p3)))
