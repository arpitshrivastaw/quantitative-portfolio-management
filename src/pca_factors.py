"""Ch. 9 — Identification of endogenous factors by PCA.

Total inertia = trace of Sigma (Sec. 9.1), PCA of the variance-covariance
matrix and of the correlation matrix (Sec. 9.3), explained variance and the
first principal components as statistical factors (Sec. 9.4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def total_inertia(Sigma: pd.DataFrame) -> float:
    """trace(Sigma): total variance of the universe."""
    return float(np.trace(Sigma.to_numpy()))


def pca_factors(returns: pd.DataFrame, on_correlation: bool = False):
    """Eigendecomposition of Sigma (or the correlation matrix).

    Returns (loadings, factors, eigenvalues) where
      loadings  : DataFrame (asset x factor), columns ordered by decreasing eigenvalue
      factors   : DataFrame (date x factor) of projected returns F = X @ V
      eigenvalues : decreasing eigenvalues of the matrix analysed.
    """
    X = returns.dropna()
    if on_correlation:
        M = X.corr().to_numpy()
    else:
        M = X.cov().to_numpy()
    eigvals, eigvecs = np.linalg.eigh(M)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    V = eigvecs[:, order]

    n_factors = min(5, X.shape[1])
    loadings = pd.DataFrame(
        V[:, :n_factors],
        index=X.columns,
        columns=[f"PC{i+1}" for i in range(n_factors)],
    )
    F = pd.DataFrame(
        X.to_numpy() @ V[:, :n_factors],
        index=X.index,
        columns=[f"PC{i+1}" for i in range(n_factors)],
    )
    return loadings, F, eigvals


def explained_variance(eigvals: np.ndarray) -> np.ndarray:
    """Fraction of total inertia explained by each component."""
    return eigvals / eigvals.sum()


def compare_pc1_with_tangent(loadings: pd.DataFrame, factors: pd.DataFrame,
                             tangent_returns: pd.Series) -> float:
    """Correlation between PC1 and the tangent portfolio return (Sec. 9.3.1:
    the tangent portfolio is itself an endogenous factor)."""
    common = factors.index.intersection(tangent_returns.dropna().index)
    return float(np.corrcoef(factors.loc[common, "PC1"],
                             tangent_returns.loc[common])[0, 1])
