"""Validation tests: analytical Markowitz solutions vs numerical optimisation.

Run with:  python -m pytest tests/ -v   (or python tests/test_markowitz.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import markowitz, cml, risk_measures  # noqa: E402


def random_moments(n=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) * 0.12
    Sigma = A @ A.T / n + np.eye(n) * 0.01   # PD by construction
    mu = rng.uniform(0.02, 0.15, n)
    return mu, Sigma


def test_frontier_formula_matches_numerical_qp():
    """pi*(m) from Merton's formula must attain the same variance as the QP
    solution (weights compared on achieved variance, which is the invariant)."""
    mu, Sigma = random_moments()
    f = markowitz.abc_from_moments(mu, Sigma)
    for m_target in (0.04, 0.08, 0.12):
        pi_analytic = markowitz.efficient_portfolio(f, m_target)
        pi_numeric = cml.min_variance_constrained(mu, Sigma, m_target, short=True)
        v_a = float(pi_analytic @ Sigma @ pi_analytic)
        v_n = float(pi_numeric @ Sigma @ pi_numeric)
        assert abs(v_a - v_n) < 1e-8, f"variance mismatch at m={m_target}"
        assert abs(float(pi_analytic @ mu) - m_target) < 1e-10
        assert abs(pi_numeric.sum() - 1.0) < 1e-8


def test_two_fund_theorem():
    """Any efficient portfolio is an affine combination of two others."""
    mu, Sigma = random_moments(seed=1)
    f = markowitz.abc_from_moments(mu, Sigma)
    err = markowitz.two_fund_check(f, 0.05, 0.09, 0.13)
    assert err < 1e-10


def test_gmv_is_minimum_variance():
    """GMV volatility must be <= volatility of any other efficient portfolio."""
    mu, Sigma = random_moments(seed=2)
    f = markowitz.abc_from_moments(mu, Sigma)
    pi_gmv = markowitz.gmv_portfolio(f)
    v_gmv = float(np.sqrt(pi_gmv @ Sigma @ pi_gmv))
    for m in (0.10, 0.14):
        pi = markowitz.efficient_portfolio(f, m)
        v = float(np.sqrt(pi @ Sigma @ pi))
        assert v_gmv <= v + 1e-12


def test_tangent_portfolio_maximises_sharpe():
    """The analytic tangent must match the numerical max-Sharpe solution."""
    mu, Sigma = random_moments(seed=3)
    r = 0.02
    f = markowitz.abc_from_moments(mu, Sigma)
    if f.b - f.a * r <= 0:
        return  # tangent undefined for this draw
    pi_tan = cml.tangent_portfolio(f, r)
    pi_num = cml.max_sharpe_constrained(mu, Sigma, r, short=True)
    assert np.allclose(pi_tan, pi_num, atol=1e-5)
    # CML slope equals the tangent Sharpe
    m_t, s_t = markowitz.portfolio_stats(pi_tan, mu, Sigma)
    assert abs((m_t - r) / s_t - cml.cml_sharpe(f, r)) < 1e-10


def test_euler_allocation_additivity():
    """Component VaRs must sum to total VaR (Euler's formula, degree-1 homogeneity)."""
    mu, Sigma = random_moments(seed=4)
    n = len(mu)
    pi = np.full(n, 1.0 / n)
    comp, total = risk_measures.euler_allocation(pi, mu, Sigma, 0.95)
    assert abs(comp.sum() - total) < 1e-10


def test_gaussian_var_es_ordering():
    """ES >= VaR at the same level; both increase with alpha."""
    var95, es95 = risk_measures.gaussian_var_es(0.001, 0.02, 0.95)
    var99, es99 = risk_measures.gaussian_var_es(0.001, 0.02, 0.99)
    assert es95 >= var95
    assert var99 >= var95 and es99 >= es95


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items()
                            if k.startswith("test_")}.items()):
        fn()
        print(f"PASS {name}")
    print("All tests passed.")
