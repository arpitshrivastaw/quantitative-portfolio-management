"""Tests for the Gaussian-hypothesis diagnostics (Ch. 1).

Run with:  python -m pytest tests/ -v   (or python tests/test_gaussian_tests.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import gaussian_tests  # noqa: E402


def test_ks_statistic_is_a_cdf_distance():
    """KS must lie in [0, 1] and match scipy's kstest on standardised data.

    Regression test: the statistic previously subtracted empirical-CDF
    probabilities from raw z-scores, giving values > 3 for normal data.
    """
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000) * 0.01
    ks = gaussian_tests.normality_table(pd.DataFrame({"x": x})).loc["x", "ks_stat"]
    z = (x - x.mean()) / x.std(ddof=1)
    assert 0.0 <= ks <= 1.0
    assert abs(ks - stats.kstest(z, "norm").statistic) < 1e-12
    assert ks < 0.03  # normal sample: small distance to fitted Gaussian


def test_ks_statistic_detects_heavy_tails():
    """A Student-t sample must sit farther from the fitted Gaussian."""
    rng = np.random.default_rng(1)
    normal = rng.standard_normal(4000)
    heavy = rng.standard_t(df=3, size=4000)
    table = gaussian_tests.normality_table(
        pd.DataFrame({"normal": normal, "heavy": heavy}))
    assert table.loc["heavy", "ks_stat"] > table.loc["normal", "ks_stat"]
    assert table.loc["heavy", "jb_pvalue"] < 0.01


def test_jarque_bera_matches_scipy():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(1000)
    jb, p, skew, kurt = gaussian_tests.jarque_bera(x)
    ref = stats.jarque_bera(x)
    assert abs(jb - ref.statistic) < 1e-9
    assert abs(p - ref.pvalue) < 1e-9
    assert abs(skew - stats.skew(x)) < 1e-12
    assert abs(kurt - stats.kurtosis(x)) < 1e-12


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items()
                            if k.startswith("test_")}.items()):
        fn()
        print(f"PASS {name}")
    print("All tests passed.")
