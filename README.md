# Quantitative Portfolio Management

**A complete Python implementation of Pierre Brugière's *Quantitative Portfolio Management with Applications in Python* (Springer, 2020) on Indian equity data** — from the Gaussian hypothesis to Markowitz efficient frontiers, the Capital Market Line, Black-Litterman, factor models, PCA and risk measures with proper backtesting.

> Ongoing research project under the **Portfolio Optimization & Risk Analysis** internship at IISER Bhopal. Every chapter of the book is implemented from the theory up: closed-form solutions are derived, then validated against numerical optimisation, then run on six years of NIFTY-50 data.

## What is implemented (book chapter → module)

| Brugière (2020) | Concept | Module |
|---|---|---|
| Ch. 1 | Returns, Gaussian hypothesis, goodness-of-fit tests (JB, Shapiro, KS) | `src/gaussian_tests.py` |
| Ch. 3-4 | Markowitz frontier without risk-free asset — Merton's a,b,c,d parametrisation, two-fund theorem | `src/markowitz.py` |
| Ch. 5 | Capital Market Line, tangent portfolio, Security Market Line, no-short constraints | `src/cml.py` |
| Ch. 5.6 | Black-Litterman (equilibrium prior + views → posterior) | `src/black_litterman.py` |
| Ch. 6 | Sharpe, Jensen, Treynor, diversification ratio | `src/performance.py` |
| Ch. 7 | VaR / Expected Shortfall (Gaussian, historical, Monte-Carlo), Euler capital allocation, RORAC, Kupiec & Christoffersen backtests | `src/risk_measures.py` |
| Ch. 8 | Factor models, cross-sectional risk premia, APT restrictions | `src/factor_models.py` |
| Ch. 9 | Endogenous factor identification by PCA, total inertia | `src/pca_factors.py` |

`run_analysis.py` chains every chapter on the bundled dataset; `tests/test_markowitz.py` validates the closed-form solutions against numerical quadratic programming.

## Data

24 NIFTY-50 large caps + the NIFTY 50 index (market-portfolio proxy), daily closes, **Jan 2021 - Nov 2026 (1,454 common trading days)**, fetched from Yahoo Finance and bundled in `data/nifty_prices.csv` so the repo runs offline. `scripts/fetch_data.py` refreshes the panel.

Risk-free rate: 6.5% p.a. (representative 91-day T-bill for the sample period; `src/config.py`).

## Headline results (reproduce with `python run_analysis.py`)

**Ch. 1 — The Gaussian hypothesis fails, as it should.** Jarque-Bera rejects normality at the 1% level for **100% of the 24 stocks**; median excess kurtosis is **3.9**. The Markowitz machinery below is used with full knowledge of this (the book's own DAX-30 example reaches the same conclusion).

**Ch. 3-4 — The frontier, in closed form.** With Merton's constants a=69.8, b=7.19, c=4.34, d=251.2, the global minimum-variance portfolio sits at **m=10.3%, σ=12.0%**. The two-fund theorem is verified numerically to **9.7e-17**, and the closed-form efficient portfolio matches the numerical QP solution to 1e-8 in variance (see tests).

**Ch. 5 — And here is the honest part.** The *unconstrained* tangent portfolio on historical moments posts m=146%, σ=72% (in-sample Sharpe 1.92) — a textbook case of **error maximisation**, precisely the instability Brugière treats in §5.5. The practically investable solutions are:

| Portfolio | Return | Volatility | Sharpe | Diversification ratio |
|---|---|---|---|---|
| NIFTY 50 (index) | 11.6% | 14.2% | 0.36 | — |
| Global minimum variance | 10.3% | 12.0% | 0.32 | 2.52 |
| Equal weight | 15.1% | 14.1% | 0.61 | 1.79 |
| Max-Sharpe, **long-only** | 26.3% | 15.8% | 1.26 | 1.57 |

**Ch. 5.6 — Black-Litterman.** With an equilibrium prior (δ=2.54 implied by the market Sharpe) and a single view ("IT basket beats equilibrium by 4%"), the posterior pulls the IT expected return from 2.96% to 6.71% and produces a tangent portfolio without the extreme short positions of the historical-moments solution — the Bayesian fix to the Ch. 5 instability.

**Ch. 7 — Risk measures that survive backtesting.** For the long-only portfolio at a 1-week horizon, 95% VaR is **3.08%** (Gaussian), **2.94%** (historical) and **3.09%** (Monte-Carlo, 50k paths); ES 95% is 3.99%. Euler allocation attributes VaR to positions with exact additivity (component VaRs sum to the total to 1e-10 — tested). A rolling 3-year-window Gaussian VaR backtest over 151 weeks produces **8 breaches vs 7.6 expected**, passing both the **Kupiec test (p=0.87)** and the **Christoffersen independence test (p=0.34)**.

**Ch. 8 — APT.** A one-factor (market) model explains a median R²=0.27 of individual stock returns; the cross-sectional risk premium is 9.8% and the APT no-intercept restriction leaves a mean absolute pricing error of 8.3% — the market factor prices returns imperfectly, which is exactly the book's motivation for statistical factors.

**Ch. 9 — PCA finds the market.** PC1 explains **32.6%** of total inertia and correlates **0.984** with the equal-weight portfolio — the first endogenous factor *is* the market. Five factors explain 61.7%.

## Repository layout

```
├── data/nifty_prices.csv        # 24 stocks + index, 2021-2026 daily closes
├── scripts/fetch_data.py        # refresh the price panel from Yahoo Finance
├── src/
│   ├── config.py                # universe, risk-free rate, settings
│   ├── data.py                  # loading, returns, annualised moments
│   ├── gaussian_tests.py        # Ch.1
│   ├── markowitz.py             # Ch.3-4 (Merton a,b,c,d; two-fund theorem)
│   ├── cml.py                   # Ch.5 (CML, tangent, SML, constraints)
│   ├── black_litterman.py       # Ch.5.6
│   ├── performance.py           # Ch.6
│   ├── risk_measures.py         # Ch.7 (VaR/ES, Euler, RORAC, backtests)
│   ├── factor_models.py         # Ch.8 (factor regression, APT)
│   └── pca_factors.py           # Ch.9
├── run_analysis.py              # end-to-end pipeline -> tables + figures
└── tests/test_markowitz.py      # closed-form vs numerical validation
```

## Running

```bash
pip install -r requirements.txt
python run_analysis.py           # full pipeline; tables to outputs/tables, figure to outputs/figures
python tests/test_markowitz.py   # validation suite (6 tests)
```

## Roadmap (ongoing)

- [ ] Ledoit-Wolf shrinkage of Sigma (§5.5 stabilisation by covariance adjustment)
- [ ] Resampled frontier bootstrap (Michaud)
- [ ] Conditional VaR under a t-copula for the fat tails documented in Ch. 1
- [ ] Multi-factor APT with PCA factors as regressors (Ch. 8 + Ch. 9 combined)

## Author

**Arpit Shrivastav** — B.S. Economics, IISER Bhopal · WorldQuant Research Consultant
[LinkedIn](https://www.linkedin.com/in/arpitshrivastaw) · [GitHub](https://github.com/arpitshrivastaw)

Reference: Pierre Brugière, *Quantitative Portfolio Management: With Applications in Python*, Springer Texts in Business and Economics, 2020.

## License

MIT — see [LICENSE](LICENSE).
