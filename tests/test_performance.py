"""Validation tests for performance indicators (Ch. 6).

Identities checked against first principles, not against the code itself:
- beta of the reference portfolio w.r.t. itself is 1, its Jensen alpha is 0
  and its Treynor index equals its excess return (beta = 1).
- Jensen alpha decomposition: m_p - r = alpha + beta * (m_ref - r).
- Diversification ratio >= 1 (Cauchy-Schwarz / triangle inequality),
  with equality for a single-asset portfolio.
- Sharpe ratio is invariant to scaling the weights (both numerator and
  denominator scale linearly) when r = 0, and a zero-volatility portfolio
  is not silently given a finite Sharpe by performance_table callers.

Run with:  python -m pytest tests/test_performance.py -v
       or: python tests/test_performance.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import performance  # noqa: E402


def random_moments(n=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) * 0.12
    Sigma = A @ A.T / n + np.eye(n) * 0.01   # PD by construction
    mu = rng.uniform(0.02, 0.15, n)
    return mu, Sigma


def random_weights(n=8, seed=1):
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.1, 1.0, n)
    return w / w.sum()


def test_reference_portfolio_identities():
    mu, Sigma = random_moments()
    pi_ref = random_weights()
    r = 0.03
    assert abs(performance.beta(pi_ref, pi_ref, Sigma) - 1.0) < 1e-12
    assert abs(performance.jensen(pi_ref, pi_ref, mu, Sigma, r)) < 1e-12
    excess_ref = float(pi_ref @ mu) - r
    assert abs(performance.treynor(pi_ref, pi_ref, mu, Sigma, r)
               - excess_ref) < 1e-12


def test_jensen_decomposition():
    """Excess return = alpha + beta * reference excess return, by defn."""
    mu, Sigma = random_moments(seed=2)
    pi, pi_ref = random_weights(seed=3), random_weights(seed=4)
    r = 0.025
    alpha = performance.jensen(pi, pi_ref, mu, Sigma, r)
    b = performance.beta(pi, pi_ref, Sigma)
    lhs = float(pi @ mu) - r
    rhs = alpha + b * (float(pi_ref @ mu) - r)
    assert abs(lhs - rhs) < 1e-12


def test_beta_matches_covariance_definition():
    """beta_p = Cov(R_p, R_ref) / Var(R_ref) with Cov from Sigma directly."""
    mu, Sigma = random_moments(seed=5)
    pi, pi_ref = random_weights(seed=6), random_weights(seed=7)
    cov = float(pi @ Sigma @ pi_ref)
    var_ref = float(pi_ref @ Sigma @ pi_ref)
    assert abs(performance.beta(pi, pi_ref, Sigma) - cov / var_ref) < 1e-12


def test_diversification_ratio_at_least_one():
    mu, Sigma = random_moments(seed=8)
    for seed in range(10, 20):
        pi = random_weights(seed=seed)
        assert performance.diversification_ratio(pi, Sigma) >= 1.0 - 1e-12
    # equality for a single-asset portfolio
    e0 = np.zeros(8)
    e0[0] = 1.0
    assert abs(performance.diversification_ratio(e0, Sigma) - 1.0) < 1e-12


def test_sharpe_scale_invariance_and_sign():
    mu, Sigma = random_moments(seed=9)
    pi = random_weights(seed=11)
    s1 = performance.sharpe(pi, mu, Sigma, r=0.0)
    s2 = performance.sharpe(3.7 * pi, mu, Sigma, r=0.0)
    assert abs(s1 - s2) < 1e-12
    # raising the risk-free rate above the expected return flips the sign
    m_p = float(pi @ mu)
    assert performance.sharpe(pi, mu, Sigma, r=m_p + 0.01) < 0
    assert performance.sharpe(pi, mu, Sigma, r=m_p - 0.01) > 0


def test_performance_table_consistent_with_components():
    mu, Sigma = random_moments(seed=12)
    pi, pi_ref = random_weights(seed=13), random_weights(seed=14)
    r = 0.03
    row = performance.performance_table({"p": pi}, pi_ref, mu, Sigma, r)[0]
    assert abs(row["expected_return"] - float(pi @ mu)) < 1e-12
    assert abs(row["volatility"]
               - float(np.sqrt(pi @ Sigma @ pi))) < 1e-12
    assert abs(row["sharpe"] - performance.sharpe(pi, mu, Sigma, r)) < 1e-12
    assert abs(row["beta"] - performance.beta(pi, pi_ref, Sigma)) < 1e-12
    assert abs(row["jensen_alpha"]
               - performance.jensen(pi, pi_ref, mu, Sigma, r)) < 1e-12
    assert abs(row["treynor"]
               - performance.treynor(pi, pi_ref, mu, Sigma, r)) < 1e-12


def _assert_raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_undefined_indicators_raise_instead_of_nan_or_zero_division():
    """Zero denominators are undefined, not inf/NaN.

    Sharpe and the diversification ratio divide by portfolio volatility,
    beta by reference variance, and Treynor by beta. A non-PSD Sigma
    (negative portfolio variance) is not a covariance matrix and must
    not silently produce NaN through sqrt().
    """
    mu = np.array([0.10, 0.05])
    Sigma = np.diag([0.04, 0.01])
    zero = np.zeros(2)
    e0 = np.array([1.0, 0.0])
    e1 = np.array([0.0, 1.0])  # uncorrelated with e0 under diagonal Sigma
    _assert_raises_value_error(lambda: performance.sharpe(zero, mu, Sigma, 0.03))
    _assert_raises_value_error(lambda: performance.beta(e0, zero, Sigma))
    _assert_raises_value_error(lambda: performance.treynor(e1, e0, mu, Sigma, 0.03))
    _assert_raises_value_error(
        lambda: performance.diversification_ratio(zero, Sigma))
    bad_Sigma = np.diag([-0.04, 0.01])  # negative variance: not PSD
    _assert_raises_value_error(lambda: performance.sharpe(e0, mu, bad_Sigma, 0.03))
    _assert_raises_value_error(
        lambda: performance.diversification_ratio(e0, bad_Sigma))
    _assert_raises_value_error(
        lambda: performance.performance_table({"z": zero}, e0, mu, Sigma, 0.03))


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all performance tests passed")
