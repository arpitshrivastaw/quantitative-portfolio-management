"""Tests for factor regressions: pairwise missing-data handling and APT.

Run with:  python -m pytest tests/test_factor_models.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import factor_models  # noqa: E402


def _setup():
        dates = pd.bdate_range("2024-01-01", periods=6)
        F = pd.DataFrame({"mkt": [0.01, -0.02, 0.03, 0.0, 0.02, -0.01]},
                         index=dates)
        return dates, F


def test_missing_asset_does_not_drop_date_for_other_assets():
        """Pairwise means per asset: B missing on day 0 must not discard
        day 0 from A's regression (listwise deletion would)."""
        dates, F = _setup()
        A = 0.001 + 2.0 * F["mkt"].to_numpy()
        A[0] = 0.10  # outlier that only A's regression should see
        R = pd.DataFrame({"A": A,
                          "B": [np.nan, 0.01, 0.02, 0.03, 0.04, 0.05]},
                         index=dates)
        alphas, betas, _, resid = factor_models.factor_regression(R, F)
        # Manual OLS for A on all six dates.
        X = np.column_stack([np.ones(6), F["mkt"].to_numpy()])
        coef, *_ = np.linalg.lstsq(X, A, rcond=None)
        assert alphas["A"] == pytest.approx(coef[0])
        assert betas.loc["A", "mkt"] == pytest.approx(coef[1])
        # The outlier moves A away from the clean 0.001 / 2.0 fit.
        assert abs(betas.loc["A", "mkt"] - 2.0) > 0.1
        # Residuals keep the date index; NaN only where B was dropped.
        assert resid.index.equals(dates)
        assert np.isnan(resid.loc[dates[0], "B"])
        assert np.isfinite(resid.loc[dates[0], "A"])
        assert resid["B"].notna().sum() == 5
        assert resid["A"].notna().sum() == 6


def test_exact_linear_recovery_and_input_order():
        dates, F = _setup()
        R = pd.DataFrame({"Z": -0.002 + 0.5 * F["mkt"],
                          "A": 0.001 + 2.0 * F["mkt"]}, index=dates)
        alphas, betas, r2s, resid = factor_models.factor_regression(R, F)
        assert list(betas.index) == ["Z", "A"]  # input order, not sorted
        assert alphas["Z"] == pytest.approx(-0.002)
        assert betas.loc["A", "mkt"] == pytest.approx(2.0)
        assert r2s["A"] == pytest.approx(1.0)
        assert np.abs(resid.to_numpy()).max() < 1e-12


def test_inf_factor_drops_date_for_all_inf_asset_only_itself():
        dates, F = _setup()
        a_vals = (0.001 + 2.0 * F["mkt"]).to_numpy()
        F = F.copy()
        F.loc[dates[1], "mkt"] = np.inf
        R = pd.DataFrame({"A": a_vals,
                          "B": [0.01, 0.02, np.inf, 0.03, 0.04, 0.05]},
                         index=dates)
        _, _, _, resid = factor_models.factor_regression(R, F)
        assert resid.loc[dates[1]].isna().all()       # factor missing: all drop
        assert np.isnan(resid.loc[dates[2], "B"])     # B inf: only B drops
        assert np.isfinite(resid.loc[dates[2], "A"])


def test_unidentified_regression_raises():
        dates, F = _setup()
        R = pd.DataFrame({"A": [0.01, 0.02] + [np.nan] * 4}, index=dates)
        with pytest.raises(ValueError, match="not identified"):
                factor_models.factor_regression(R, F)


def test_apt_recovers_exact_risk_premia():
        betas = pd.DataFrame({"mkt": [0.5, 1.0, 1.5], "size": [0.2, -0.1, 0.3]},
                             index=["A", "B", "C"])
        lam_true = pd.Series({"mkt": 0.06, "size": 0.02})
        excess_mu = betas @ lam_true
        lam, resid = factor_models.apt_lambdas(betas, excess_mu)
        assert lam["mkt"] == pytest.approx(0.06)
        assert lam["size"] == pytest.approx(0.02)
        assert np.abs(resid.to_numpy()).max() < 1e-12
        out = factor_models.apt_restriction_test(betas, excess_mu, r=0.02)
        assert out["mean_abs_pricing_error"] < 1e-12
