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
      factors   : DataFrame (date x factor) of PC scores
      eigenvalues : decreasing eigenvalues of the matrix analysed.

    Scores are projections of the *centred* returns, F = (X - mean) @ V
    (standardised first when ``on_correlation``), because the covariance /
    correlation matrix being diagonalised is itself a centred second
    moment. Projecting raw returns instead would leave the asset means in
    every score, so the factors would not have zero mean and their
    variances would not equal the eigenvalues.
    """
    X = returns.dropna()
    if X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError("PCA needs at least 2 observations and 1 asset.")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Returns contain non-finite values.")
    centred = values - values.mean(axis=0)
    if on_correlation:
        std = values.std(axis=0, ddof=1)
        # std of a constant float column is ~1e-18, not exactly 0.
        zero_var = [str(c) for c, sd in zip(X.columns, std) if sd <= 1e-15]
        if zero_var:
            raise ValueError(
                "Correlation PCA is undefined for zero-variance assets: "
                + ", ".join(zero_var))
        scores_input = centred / std
        M = np.atleast_2d(np.corrcoef(values, rowvar=False))
    else:
        scores_input = centred
        M = np.atleast_2d(np.cov(values, rowvar=False))
    eigvals, eigvecs = np.linalg.eigh(M)
    order = np.argsort(eigvals)[::-1]
    # Sigma/correlation are PSD; tiny negative eigenvalues are round-off.
    eigvals = np.maximum(eigvals[order], 0.0)
    V = eigvecs[:, order]

    n_factors = min(5, X.shape[1])
    loadings = pd.DataFrame(
        V[:, :n_factors],
        index=X.columns,
        columns=[f"PC{i+1}" for i in range(n_factors)],
    )
    F = pd.DataFrame(
        scores_input @ V[:, :n_factors],
        index=X.index,
        columns=[f"PC{i+1}" for i in range(n_factors)],
    )
    return loadings, F, eigvals


def explained_variance(eigvals: np.ndarray) -> np.ndarray:
    """Fraction of total inertia explained by each component."""
    eigvals = np.asarray(eigvals, dtype=float)
    if eigvals.size == 0 or not np.isfinite(eigvals).all():
        raise ValueError("Eigenvalues must be non-empty and finite.")
    scale = float(np.max(np.abs(eigvals)))
    if np.any(eigvals < -1e-12 * max(scale, 1.0)):
        raise ValueError("Eigenvalues of a covariance matrix cannot be negative.")
    clipped = np.maximum(eigvals, 0.0)
    total = float(clipped.sum())
    if total <= 0.0:
        raise ValueError("Total inertia is zero; explained variance is undefined.")
    return clipped / total


def compare_pc1_with_tangent(loadings: pd.DataFrame, factors: pd.DataFrame,
                             tangent_returns: pd.Series) -> float:
    """Correlation between PC1 and the tangent portfolio return (Sec. 9.3.1:
    the tangent portfolio is itself an endogenous factor)."""
    common = factors.index.intersection(tangent_returns.dropna().index)
    return float(np.corrcoef(factors.loc[common, "PC1"],
                             tangent_returns.loc[common])[0, 1])
