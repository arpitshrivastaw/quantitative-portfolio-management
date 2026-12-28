"""Ch. 7 — Risk measures and capital allocation.

Value at Risk and Expected Shortfall in the Gaussian framework (Sec. 7.2.2-
7.2.3), historical and Monte-Carlo VaR from observed prices (Sec. 7.4.5-7.4.6),
Euler's formula for capital allocation (Sec. 7.3) and RORAC (Sec. 7.4).

Conventions: all measures are expressed as a *loss quantile* on portfolio
value, i.e. VaR_95% = 0.02 means a 2% loss with 5% probability over the
horizon. Returns are per-horizon (we use weekly aggregation by default).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Gaussian (parametric) measures
# ---------------------------------------------------------------------------
def gaussian_var_es(m: float, sigma: float, alpha: float):
    """Parametric VaR and ES of N(m, sigma) P&L at level alpha.

    VaR_alpha = -q_{1-alpha} = z_alpha sigma - m  (loss positive),
    ES_alpha  = sigma phi(z_alpha)/(1-alpha) - m.
    """
    z = stats.norm.ppf(alpha)
    var = z * sigma - m
    es = sigma * stats.norm.pdf(z) / (1.0 - alpha) - m
    return float(var), float(es)


def portfolio_gaussian_var_es(pi: np.ndarray, mu_h: np.ndarray, Sigma_h: np.ndarray,
                              alpha: float):
    """Gaussian VaR/ES for portfolio pi over the horizon (mu_h, Sigma_h)."""
    m = float(pi @ mu_h)
    s = float(np.sqrt(pi @ Sigma_h @ pi))
    return gaussian_var_es(m, s, alpha)


# ---------------------------------------------------------------------------
# Historical simulation
# ---------------------------------------------------------------------------
def historical_var_es(port_returns: np.ndarray, alpha: float):
    """Empirical quantile / tail mean of realised portfolio returns."""
    q = np.quantile(port_returns, 1.0 - alpha)
    var = -q
    tail = port_returns[port_returns <= q]
    es = -float(tail.mean()) if len(tail) else var
    return float(var), float(es)


# ---------------------------------------------------------------------------
# Monte-Carlo (Gaussian i.i.d. simulation of the joint returns)
# ---------------------------------------------------------------------------
def monte_carlo_var_es(pi: np.ndarray, mu_h: np.ndarray, Sigma_h: np.ndarray,
                       alpha: float, sims: int = 50_000, seed: int = 42):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(Sigma_h)
    z = rng.standard_normal((sims, len(mu_h)))
    port = z @ L.T @ pi + float(pi @ mu_h)
    return historical_var_es(port, alpha)


# ---------------------------------------------------------------------------
# Euler allocation (Sec. 7.3) and RORAC (Sec. 7.4)
# ---------------------------------------------------------------------------
def euler_allocation(pi: np.ndarray, mu_h: np.ndarray, Sigma_h: np.ndarray,
                     alpha: float) -> "tuple[np.ndarray, np.ndarray]":
    """Component VaR by Euler's formula for the homogeneous Gaussian risk measure.

    For VaR_alpha(pi) = z_alpha sqrt(pi' Sigma pi) - pi' mu (degree-1 homogeneous
    in pi), the per-asset contribution is

        VaR_i = pi_i * dVaR/dpi_i = pi_i * ( z_alpha (Sigma pi)_i / sigma_p - mu_i )

    and sum_i VaR_i = VaR_total exactly. Returns (components, total).
    """
    z = stats.norm.ppf(alpha)
    sigma_p = float(np.sqrt(pi @ Sigma_h @ pi))
    grad = z * (Sigma_h @ pi) / sigma_p - mu_h
    comp = pi * grad
    total = float(z * sigma_p - pi @ mu_h)
    # Additivity is exact by Euler's theorem for homogeneous functions:
    # sum_i pi_i dVaR/dpi_i = z_alpha sigma_p - pi'mu = total. Do not
    # renormalise by total / comp.sum(): when total VaR is exactly zero
    # (expected return offsets the quantile term) that ratio is 0/0 and
    # would turn finite components into NaNs.
    return comp, total


def rorac(pi: np.ndarray, mu_h: np.ndarray, Sigma_h: np.ndarray, r: float,
          alpha: float):
    """Per-asset and portfolio RORAC: excess return contribution / component VaR.

    Note: Euler components can be negative (assets that hedge the portfolio);
    a negative component produces a negative RORAC, which is economically
    meaningful (the asset reduces required capital).
    """
    comp, total = euler_allocation(pi, mu_h, Sigma_h, alpha)
    excess_contrib = pi * (mu_h - r)
    with np.errstate(divide="ignore", invalid="ignore"):
        rorac_i = np.where(np.abs(comp) > 1e-12, excess_contrib / comp, np.nan)
    rorac_p = float(pi @ (mu_h - r)) / total
    return rorac_i, rorac_p


# ---------------------------------------------------------------------------
# Backtesting helpers (Kupiec POF + Christoffersen independence)
# ---------------------------------------------------------------------------
def kupiec_pof(breaches: int, n: int, alpha: float) -> float:
    """Kupiec proportion-of-failures likelihood-ratio p-value.

    LR = -2 log [ (1-p)^(n-k) p^k / (1-k/n)^(n-k) (k/n)^k ],  p = 1-alpha,
    asymptotically chi2(1) under correct coverage. The boundary cases
    k = 0 and k = n use the convention 0 * log 0 = 0 (the limit of
    x log x as x -> 0), so an all-breach backtest returns p ~ 0 rather
    than NaN from log(0).
    """
    if n == 0:
        return np.nan
    if not 0 <= breaches <= n:
        raise ValueError("breaches must satisfy 0 <= breaches <= n")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    p = 1.0 - alpha
    k = breaches

    def xlogy(x: float, y: float) -> float:
        return 0.0 if x == 0 else x * np.log(y)

    log_lik_null = xlogy(n - k, 1.0 - p) + xlogy(k, p)
    log_lik_alt = xlogy(n - k, 1.0 - k / n) + xlogy(k, k / n)
    llr = -2.0 * (log_lik_null - log_lik_alt)
    return float(1.0 - stats.chi2.cdf(llr, df=1))


def christoffersen_independence(hits: np.ndarray) -> float:
    """Christoffersen independence test on the 0/1 hit sequence."""
    h = np.asarray(hits, dtype=int)
    n00 = n01 = n10 = n11 = 0
    for prev, cur in zip(h[:-1], h[1:]):
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    def ll(p, n1, n0):
        return 0.0 if n1 + n0 == 0 else n1 * np.log(p if p > 0 else 1e-12) + \
               n0 * np.log(1 - p if p < 1 else 1e-12)
    ll_unres = ll(pi01, n01, n00) + ll(pi11, n11, n10)
    ll_res = ll(pi, n01 + n11, n00 + n10)
    lr = 2.0 * (ll_unres - ll_res)
    return float(1.0 - stats.chi2.cdf(lr, df=1))
