"""Ch. 6 — Performance and diversification indicators.

Sharpe ratio (Sec. 6.1), Jensen index (Sec. 6.2), Treynor index (Sec. 6.3)
and the diversification ratio (Sec. 6.5), computed for any portfolio weights
against a reference (market/tangent) portfolio.
"""
from __future__ import annotations

import numpy as np


def sharpe(pi: np.ndarray, mu: np.ndarray, Sigma: np.ndarray, r: float) -> float:
    """(m_p - r) / sigma_p."""
    m, s = float(pi @ mu), float(np.sqrt(pi @ Sigma @ pi))
    return (m - r) / s


def beta(pi: np.ndarray, pi_ref: np.ndarray, Sigma: np.ndarray) -> float:
    """Portfolio beta w.r.t. the reference portfolio."""
    var_ref = float(pi_ref @ Sigma @ pi_ref)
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
    return (m_p - r) / b


def diversification_ratio(pi: np.ndarray, Sigma: np.ndarray) -> float:
    """DR = (sum_i pi_i sigma_i) / sigma_p  (Sec. 6.5).

    >= 1 always, by Cauchy-Schwarz, with equality for a single-asset portfolio.
    """
    sigma_vec = np.sqrt(np.diag(Sigma))
    weighted_vol = float(np.abs(pi) @ sigma_vec)
    port_vol = float(np.sqrt(pi @ Sigma @ pi))
    return weighted_vol / port_vol


def performance_table(pis: dict, pi_ref: np.ndarray, mu: np.ndarray,
                      Sigma: np.ndarray, r: float) -> "list[dict]":
    """Indicator table for a dict of named portfolios."""
    out = []
    for name, pi in pis.items():
        m, s = float(pi @ mu), float(np.sqrt(pi @ Sigma @ pi))
        out.append({
            "portfolio": name,
            "expected_return": m,
            "volatility": s,
            "sharpe": (m - r) / s,
            "beta": beta(pi, pi_ref, Sigma),
            "jensen_alpha": jensen(pi, pi_ref, mu, Sigma, r),
            "treynor": treynor(pi, pi_ref, mu, Sigma, r),
            "diversification_ratio": diversification_ratio(pi, Sigma),
        })
    return out
