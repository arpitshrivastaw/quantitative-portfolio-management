"""Tests for risk measures and VaR backtesting (Ch. 7).

Run with:  python -m pytest tests/ -v   (or python tests/test_risk_measures.py)
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import risk_measures  # noqa: E402


def test_kupiec_all_breaches_is_not_nan():
    """k = n must use 0 * log 0 = 0, not log(0).

    Regression test: the previous formula evaluated (n - k) * log(1 - k/n)
    at k = n, i.e. 0 * log(0), and returned NaN for the worst possible
    backtest instead of a p-value of (numerically) zero.
    """
    p = risk_measures.kupiec_pof(breaches=151, n=151, alpha=0.95)
    assert np.isfinite(p)
    assert p < 1e-50


def test_kupiec_no_breaches_and_known_value():
    # k = 0: LR = -2 n log(1 - p) with p = 0.05.
    lr = -2.0 * 151 * np.log(0.95)
    expected = 1.0 - stats.chi2.cdf(lr, df=1)
    assert abs(risk_measures.kupiec_pof(0, 151, 0.95) - expected) < 1e-12
    # The repo's headline backtest: 8 breaches in 151 weeks at 95% VaR
    # (expected 7.55) must not reject correct coverage.
    assert abs(risk_measures.kupiec_pof(8, 151, 0.95) - 0.8678) < 1e-3


def test_kupiec_rejects_invalid_inputs():
    for breaches, n, alpha in [(-1, 10, 0.95), (11, 10, 0.95), (1, 10, 1.0)]:
        try:
            risk_measures.kupiec_pof(breaches, n, alpha)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {(breaches, n, alpha)}")


def test_euler_allocation_is_exactly_additive():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((6, 6))
    sigma = a @ a.T / 100.0
    pi = rng.random(6)
    pi = pi / pi.sum()
    mu = rng.standard_normal(6) / 100.0
    comp, total = risk_measures.euler_allocation(pi, mu, sigma, 0.95)
    assert abs(comp.sum() - total) < 1e-12
    var, _ = risk_measures.portfolio_gaussian_var_es(pi, mu, sigma, 0.95)
    assert abs(total - var) < 1e-12


def test_euler_allocation_zero_total_var_stays_finite():
    """Total VaR = 0 must not turn components into NaN via 0/0 rescaling.

    Regression test: components were renormalised by total / comp.sum(),
    which is 0/0 exactly when the expected return offsets the quantile
    term, even though every component is finite and they sum to zero.
    """
    pi = np.array([0.5, 0.5])
    sigma = np.eye(2) * 0.01
    sigma_p = float(np.sqrt(pi @ sigma @ pi))
    offset = stats.norm.ppf(0.95) * sigma_p
    mu = np.array([offset, offset])  # pi'mu = z_alpha * sigma_p
    comp, total = risk_measures.euler_allocation(pi, mu, sigma, 0.95)
    assert abs(total) < 1e-15
    assert np.all(np.isfinite(comp))
    assert abs(comp.sum()) < 1e-15


def test_gaussian_es_exceeds_var():
    var, es = risk_measures.gaussian_var_es(m=0.0, sigma=0.02, alpha=0.95)
    z = stats.norm.ppf(0.95)
    assert abs(var - z * 0.02) < 1e-15
    assert es > var  # tail mean is worse than the quantile


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items()
                            if k.startswith("test_")}.items()):
        fn()
        print(f"PASS {name}")
    print("All tests passed.")
