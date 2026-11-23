"""Frontier with a risk-free asset — Ch. 5 of Brugière (2020).

The limit cone C(sigma, m) and the Capital Market Line; the Tangent Portfolio
(Sec. 5.2.2); the Security Market Line and simple 'arbitrage' detection
(Sec. 5.3); long-only constrained optimisation (Sec. 5.4.2).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .markowitz import FrontierABC, portfolio_stats


def tangent_portfolio(f: FrontierABC, r: float) -> np.ndarray:
    """Tangency portfolio: pi_tan = S^-1 (mu - r 1) / (b - a r)  (Prop. 5.2.2)."""
    one = np.ones(len(f.mu))
    excess = f.mu - r * one
    denom = f.b - f.a * r
    if denom <= 0:
        raise ValueError("b - a r must be positive (tangent portfolio above the "
                         "risk-free rate); check the risk-free rate.")
    return f.S_inv @ excess / denom


def cml_sharpe(f: FrontierABC, r: float) -> float:
    """Maximum Sharpe ratio = sqrt(c - 2 b r + a r^2); the CML slope."""
    return float(np.sqrt(f.c - 2 * f.b * r + f.a * r * r))


def cml(f: FrontierABC, r: float, sigma_grid: np.ndarray):
    """Capital Market Line: m(sigma) = r + Sharpe * sigma."""
    return r + cml_sharpe(f, r) * sigma_grid


def betas_against(pi_ref: np.ndarray, mu: np.ndarray, Sigma: np.ndarray):
    """beta_i = Cov(R_i, R_ref) / Var(R_ref) for every asset (Ch. 5.3)."""
    var_ref = float(pi_ref @ Sigma @ pi_ref)
    cov = Sigma @ pi_ref
    return cov / var_ref


def sml_alphas(pi_ref: np.ndarray, mu: np.ndarray, Sigma: np.ndarray, r: float):
    """Security Market Line mispricings: alpha_i = m_i - (r + beta_i (m_ref - r)).

    alpha > 0: asset above the SML ('underpriced' in the book's language);
    alpha < 0: 'overpriced'. (Sec. 5.3.1)
    """
    m_ref = float(pi_ref @ mu)
    beta = betas_against(pi_ref, mu, Sigma)
    fair = r + beta * (m_ref - r)
    alpha = mu - fair
    return beta, alpha


def min_variance_constrained(mu: np.ndarray, Sigma: np.ndarray, m_target: float,
                             short: bool = True, bounds: tuple | None = None):
    """Quadratic programme: minimise pi' Sigma pi s.t. pi' mu = m_target, pi' 1 = 1.

    Without short-selling add pi >= 0 (Sec. 5.4.2). SLSQP-based; the analytic
    solution is used as the starting point when shorting is allowed.
    """
    n = len(mu)
    if bounds is None:
        bounds = [(0.0, 1.0)] * n if not short else None
    cons = [
        {"type": "eq", "fun": lambda w: w @ mu - m_target},
        {"type": "eq", "fun": lambda w: w.sum() - 1.0},
    ]
    x0 = np.full(n, 1.0 / n)
    res = minimize(lambda w: w @ Sigma @ w, x0, method="SLSQP",
                   bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"QP failed for target {m_target}: {res.message}")
    return res.x


def max_sharpe_constrained(mu: np.ndarray, Sigma: np.ndarray, r: float,
                           short: bool = True):
    """Maximise (pi' mu - r) / sqrt(pi' Sigma pi) subject to sum(pi) = 1
    (and pi >= 0 when short = False)."""
    n = len(mu)

    def neg_sharpe(w):
        ret = w @ mu - r
        vol = np.sqrt(w @ Sigma @ w)
        return -ret / vol

    bounds = [(0.0, 1.0)] * n if not short else None
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    x0 = np.full(n, 1.0 / n)
    res = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"max-Sharpe QP failed: {res.message}")
    return res.x
