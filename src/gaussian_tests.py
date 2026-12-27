"""Ch. 1 — Returns and the Gaussian hypothesis.

Goodness-of-fit tests for normality of daily returns (Sec. 1.3): Jarque-Bera
(skewness^2 + kurtosis, chi2 with 2 dof), Shapiro-Wilk, and a Kolmogorov-
Smirnov test against the fitted Gaussian, plus the Lilliefors-corrected
critical value. Also density and QQ-plot data used by the figures module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def jarque_bera(x: np.ndarray):
    """JB statistic and p-value (asymptotic chi2(2))."""
    n = len(x)
    s = stats.skew(x)
    k = stats.kurtosis(x)  # excess kurtosis
    jb = n / 6.0 * (s * s + k * k / 4.0)
    p = 1.0 - stats.chi2.cdf(jb, df=2)
    return float(jb), float(p), float(s), float(k)


def normality_table(returns: pd.DataFrame) -> pd.DataFrame:
    """Per-asset normality diagnostics on daily returns."""
    rows = []
    for col in returns.columns:
        x = returns[col].dropna().to_numpy()
        jb, jb_p, skew, kurt = jarque_bera(x)
        sh_p = float(stats.shapiro(x[:5000]).pvalue) if len(x) > 3 else np.nan
                # KS statistic against the fitted N(mean, std): the largest gap
        # between the empirical CDF and Phi(z). (Parameters are estimated,
        # so this is the Lilliefors setting -- the statistic itself is the
        # usual KS distance, in [0, 1]; only its null distribution differs.)
        z = np.sort((x - x.mean()) / x.std(ddof=1))
        cdf = stats.norm.cdf(z)
        ranks = np.arange(1, len(z) + 1)
        ks_stat = float(max(np.max(ranks / len(z) - cdf),
                            np.max(cdf - (ranks - 1) / len(z))))
        rows.append({
            "asset": col,
            "n_obs": len(x),
            "daily_mean_bp": 1e4 * x.mean(),
            "daily_vol_bp": 1e4 * x.std(ddof=1),
            "skew": skew,
            "excess_kurtosis": kurt,
            "jarque_bera": jb,
            "jb_pvalue": jb_p,
            "shapiro_pvalue": sh_p,
            "ks_stat": ks_stat,
        })
    return pd.DataFrame(rows).set_index("asset")


def qq_data(x: np.ndarray):
    """Theoretical vs empirical quantiles for a QQ plot."""
    z = (x - x.mean()) / x.std(ddof=1)
    return stats.probplot(z, dist="norm")
