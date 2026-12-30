"""Ch. 6 — Performance and diversification indicators.

Sharpe ratio (Sec. 6.1), Jensen index (Sec. 6.2), Treynor index (Sec. 6.3)
and the diversification ratio (Sec. 6.5), computed for any portfolio weights
against a reference (market/tangent) portfolio.
"""
from __future__ import annotations

import numpy as np


def _portfolio_variance(pi: np.ndarray, Sigma: np.ndarray) -> float:
    """pi' Sigma pi, rejecting a materially negative value.

    A covariance matrix is positive semidefinite, so a negative portfolio
    variance means Sigma is not a valid covariance matrix; returning NaN
    from sqrt() would hide that. Tiny negative values from floating-point
    rounding are clipped to zero.
    """
    var = float(pi @ Sigma @ pi)
    if var < -1e-14:
        raise ValueError(
            f"negative portfolio variance ({var:g}): Sigma is not "
            "positive semidefinite"
        )
    return max(var, 0.0)


def sharpe(pi: np.ndarray, mu: np.ndarray, Sigma: np.ndarray, r: float) -> float:
    """(m_p - r) / sigma_p."""
    m = float(pi @ mu)
    s = float(np.sqrt(_portfolio_variance(pi, Sigma)))
    if s == 0.0:
        raise ValueError("Sharpe ratio is undefined for a zero-volatility portfolio")
    return (m - r) / s


def beta(pi: np.ndarray, pi_ref: np.ndarray, Sigma: np.ndarray) -> float:
    """Portfolio beta w.r.t. the reference portfolio."""
    var_ref = _portfolio_variance(pi_ref, Sigma)
    if var_ref == 0.0:
        raise ValueError("beta is undefined when the reference portfolio has zero variance")
    return float(pi @ Sigma @ pi_ref) / var_ref


def jensen(pi: np.ndarray, pi_ref: np.ndarray, mu: np.ndarray, Sigma: np.ndarray,
           r: float) -> float:
    """Jensen alpha: m_p - [r + beta_p (m_ref - r)]."""
    m_p = float(pi @ mu)
    m_ref = float(pi_ref @ mu)
    b = beta(pi, pi_ref, Sigma)
    return m_p - (r + b * (m_ref - r))


def treynor(pi: np.ndarray, pi_ref: np.ndarray, mu: np.ndarray, Sigma: np.ndarray,
            r: float) -> float:
    """Treynor index: (m_p - r) / beta_p."""
    m_p = float(pi @ mu)
    b = beta(pi, pi_ref, Sigma)
    if b == 0.0:
        raise ValueError("Treynor index is undefined when beta is zero")
    return (m_p - r) / b


def diversification_ratio(pi: np.ndarray, Sigma: np.ndarray) -> float:
    """DR = (sum_i pi_i sigma_i) / sigma_p  (Sec. 6.5).

    >= 1 always, by Cauchy-Schwarz, with equality for a single-asset portfolio.
    """
    diag = np.diag(Sigma)
    if np.any(diag < -1e-14):
        raise ValueError("Sigma has a negative diagonal entry: not a covariance matrix")
    sigma_vec = np.sqrt(np.maximum(diag, 0.0))
    weighted_vol = float(np.abs(pi) @ sigma_vec)
    port_vol = float(np.sqrt(_portfolio_variance(pi, Sigma)))
    if port_vol == 0.0:
        raise ValueError(
            "diversification ratio is undefined for a zero-volatility portfolio"
        )
    return weighted_vol / port_vol


def performance_table(pis: dict, pi_ref: np.ndarray, mu: np.ndarray,
                      Sigma: np.ndarray, r: float) -> "list[dict]":
    """Indicator table for a dict of named portfolios."""
    out = []
    for name, pi in pis.items():
        m = float(pi @ mu)
        s = float(np.sqrt(_portfolio_variance(pi, Sigma)))
        out.append({
            "portfolio": name,
            "expected_return": m,
            "volatility": s,
            "sharpe": sharpe(pi, mu, Sigma, r),
            "beta": beta(pi, pi_ref, Sigma),
            "jensen_alpha": jensen(pi, pi_ref, mu, Sigma, r),
            "treynor": treynor(pi, pi_ref, mu, Sigma, r),
            "diversification_ratio": diversification_ratio(pi, Sigma),
        })
    return out
