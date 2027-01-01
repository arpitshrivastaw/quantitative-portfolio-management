"""Ch. 8 — Factor models and APT.

Standard-form factor model R = beta F + eps (Sec. 8.1.3), coefficient
identification by OLS regression on observed factors (Sec. 8.2.1), APT
pricing restrictions E[R_i] = r + sum_k beta_ik lambda_k (Sec. 8.4) and a
cross-sectional test of the restrictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def factor_regression(R: pd.DataFrame, F: pd.DataFrame):
        """Per-asset OLS R_i = alpha_i + F beta_i + eps_i.

        Returns (alphas, betas, R2, resid): alphas/R2 are Series over assets,
        betas is an (asset x factor) DataFrame, and resid is a (date x asset)
        DataFrame on the common dates of R and F. Asset/factor order follows
        the inputs. Missing data are handled pairwise per asset: a date is
        dropped for asset i only when R_i or a factor is NaN/inf on that date,
        so one asset's gap does not discard that date for every other asset
        (resid is NaN exactly where an observation was dropped). A date with
        a missing factor is dropped for all assets, since no regression can
        use it. Raises ValueError if an asset has no more usable observations
        than parameters (intercept + factors), where OLS is not identified.
        """
        dates = R.index.intersection(F.index)
        F_vals = F.loc[dates].to_numpy(dtype=float)
        factor_ok = np.isfinite(F_vals).all(axis=1)
        n_params = 1 + F.shape[1]
        alphas, beta_rows, r2s = {}, [], {}
        resid = pd.DataFrame(np.nan, index=dates, columns=R.columns, dtype=float)
        for col in R.columns:
                y_all = R.loc[dates, col].to_numpy(dtype=float)
                ok = factor_ok & np.isfinite(y_all)
                if ok.sum() <= n_params:
                        raise ValueError(
                                f"asset {col!r} has {int(ok.sum())} usable observations for "
                                f"{n_params} parameters; factor regression is not identified"
                        )
                X = np.column_stack([np.ones(int(ok.sum())), F_vals[ok]])
                y = y_all[ok]
                beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
                resid_ok = y - X @ beta_hat
                ss_res = float(resid_ok @ resid_ok)
                ss_tot = float(((y - y.mean()) ** 2).sum())
                alphas[col] = beta_hat[0]
                beta_rows.append(beta_hat[1:])
                r2s[col] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
                resid.loc[dates[ok], col] = resid_ok
        betas = pd.DataFrame(beta_rows, index=R.columns, columns=F.columns)
        return pd.Series(alphas), betas, pd.Series(r2s), resid


def apt_lambdas(betas: pd.DataFrame, excess_mu: pd.Series):
        """Cross-sectional Fama-MacBeth step: excess_mu ~ betas (no intercept).

        Returns the risk premia lambda (per factor) and pricing residuals.
        """
        X = betas.loc[excess_mu.index].to_numpy()
        y = excess_mu.to_numpy()
        lam, *_ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ lam
        resid = y - fitted
        return pd.Series(lam, index=betas.columns), pd.Series(resid, index=excess_mu.index)


def apt_restriction_test(betas: pd.DataFrame, excess_mu: pd.Series, r: float):
        """Descriptive test of the APT restriction (Sec. 8.4.2).

        The APT implies pricing errors (cross-sectional residuals) are zero. We
        report the mean absolute pricing error and the cross-sectional R-squared
        of the no-intercept regression, plus the same quantities for the
        intercept-allowed benchmark for comparison.
        """
        lam, resid = apt_lambdas(betas, excess_mu)
        n = len(resid)
        ssr = float(resid @ resid)
        tss = float(((excess_mu - excess_mu.mean()) ** 2).sum())
        # benchmark: regression with a free intercept (absorbs the mispricing)
        X = betas.loc[excess_mu.index].to_numpy()
        y = excess_mu.to_numpy()
        X_full = np.column_stack([np.ones(n), X])
        b_full, *_ = np.linalg.lstsq(X_full, y, rcond=None)
        resid_full = y - X_full @ b_full
        ssr_full = float(resid_full @ resid_full)
        return {
                "lambdas": lam,
                "pricing_residuals": resid,
                "mean_abs_pricing_error": float(resid.abs().mean()),
                "cross sectional R2": 1.0 - ssr / tss if tss > 0 else np.nan,
                "mean_abs_error_with_intercept": float(np.abs(resid_full).mean()),
        }
