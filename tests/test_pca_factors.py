"""Validation tests for PCA factor identification (Ch. 9).

Identities checked against first principles:
- PC scores are projections of centred returns, so each factor has zero
  mean even when asset means are far from zero, and Var(PC_k) equals the
  k-th eigenvalue of Sigma (ddof=1 on both sides).
- Distinct PCs are uncorrelated (V diagonalises Sigma).
- Correlation PCA standardises first: score variances equal the
  correlation eigenvalues and total inertia equals the number of assets.
- Explained variance sums to 1; zero total inertia is an error, not NaN.
- A zero-variance asset makes correlation PCA undefined (named error),
  while covariance PCA still works and gives it a zero eigenvalue.

Run with:  python -m pytest tests/test_pca_factors.py -v
       or: python tests/test_pca_factors.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pca_factors  # noqa: E402


def sample_returns(n=200, seed=0):
    rng = np.random.default_rng(seed)
    # Non-zero means on purpose: raw-return projection would leak them
    # into every PC score.
    data = rng.normal(0.05, 0.01, size=(n, 3))
    data[:, 1] += 0.5 * data[:, 0]
    return pd.DataFrame(data, columns=list("ABC"))


def test_scores_centred_and_variance_equals_eigenvalues():
    X = sample_returns()
    _, F, eigvals = pca_factors.pca_factors(X)
    assert np.allclose(F.mean().to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(F.var(ddof=1).to_numpy(), eigvals, rtol=1e-10)
    # Total inertia identity: sum of eigenvalues = trace(Sigma).
    assert np.isclose(eigvals.sum(), np.trace(X.cov().to_numpy()))


def test_pcs_uncorrelated_and_loadings_orthonormal():
    X = sample_returns()
    loadings, F, _ = pca_factors.pca_factors(X)
    cov = np.cov(F.to_numpy(), rowvar=False)
    assert np.allclose(cov, np.diag(np.diag(cov)), atol=1e-14)
    V = loadings.to_numpy()
    assert np.allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-12)


def test_correlation_pca_standardises():
    X = sample_returns()
    _, F, eigvals = pca_factors.pca_factors(X, on_correlation=True)
    assert np.allclose(F.mean().to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(F.var(ddof=1).to_numpy(), eigvals, rtol=1e-10)
    # Trace of a correlation matrix is the number of assets.
    assert np.isclose(eigvals.sum(), X.shape[1])


def test_explained_variance_sums_to_one_and_rejects_zero_inertia():
    _, _, eigvals = pca_factors.pca_factors(sample_returns())
    evr = pca_factors.explained_variance(eigvals)
    assert np.isclose(evr.sum(), 1.0)
    assert np.all((evr >= 0) & (evr <= 1))
    for bad in (np.array([0.0, 0.0]), np.array([]), np.array([1.0, -0.5])):
        try:
            pca_factors.explained_variance(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_zero_variance_asset():
    X = sample_returns()
    X["C"] = 0.01  # constant asset
    # Covariance PCA: defined, constant asset adds a zero eigenvalue.
    _, F, eigvals = pca_factors.pca_factors(X)
    assert np.isclose(eigvals[-1], 0.0, atol=1e-15)
    assert np.allclose(F.mean().to_numpy(), 0.0, atol=1e-12)
    # Correlation PCA: undefined, must name the asset, not crash in eigh.
    try:
        pca_factors.pca_factors(X, on_correlation=True)
    except ValueError as exc:
        assert "C" in str(exc)
    else:
        raise AssertionError("expected ValueError for zero-variance asset")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
