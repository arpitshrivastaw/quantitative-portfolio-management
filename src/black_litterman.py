"""Ch. 5.6 — The Black-Litterman model.

Bayesian combination of the equilibrium prior with investor views. The prior
expected excess returns come from reverse optimisation (Sec. 5.2: the market
portfolio is assumed tangent),

    Pi = delta * Sigma * w_mkt,     delta = Sharpe-based risk aversion,

and the posterior combines the prior with linear views Q = P mu + eps,
eps ~ N(0, Omega):

    mu_BL = [(tau Sigma)^-1 + P' Omega^-1 P]^-1  [(tau Sigma)^-1 Pi + P' Omega^-1 Q]

The posterior covariance is
    Sigma_BL = Sigma + [(tau Sigma)^-1 + P' Omega^-1 P]^-1.
"""
from __future__ import annotations

import numpy as np


def equilibrium_prior(Sigma: np.ndarray, w_mkt: np.ndarray, delta: float):
    """Reverse-optimisation prior: Pi = delta * Sigma w_mkt (excess returns)."""
    return delta * Sigma @ w_mkt


def black_litterman(Sigma: np.ndarray, Pi: np.ndarray, P: np.ndarray, Q: np.ndarray,
                    tau: float = 0.05, omega: np.ndarray | None = None):
    """Posterior expected excess returns and covariance.

    P: (n_views x n_assets) pick-out matrix; Q: (n_views,) view returns.
    omega defaults to diag(P (tau Sigma) P') — the Idzorek/He-Litterman
    proportional uncertainty.
    """
    n = len(Pi)
    tS_inv = np.linalg.inv(tau * Sigma)
    if omega is None:
        omega = np.diag(np.diag(P @ (tau * Sigma) @ P.T))
    Po_inv = np.linalg.inv(omega)
    A = np.linalg.inv(tS_inv + P.T @ Po_inv @ P)
    mu_bl = A @ (tS_inv @ Pi + P.T @ Po_inv @ Q)
    Sigma_bl = Sigma + A
    return mu_bl, Sigma_bl


def implied_delta(Sigma: np.ndarray, w_mkt: np.ndarray, r: float,
                  m_mkt: float) -> float:
    """Risk aversion implied by the market Sharpe ratio:
    delta = (m_mkt - r) / (w' Sigma w)."""
    var_mkt = float(w_mkt @ Sigma @ w_mkt)
    return (m_mkt - r) / var_mkt
