"""Quantitative Portfolio Management — implementation of Brugière (2020).

Package implementing the theory of Pierre Brugière's *Quantitative Portfolio
Management with Applications in Python* (Springer, 2020) on Indian equity data:

  ch1   gaussian_tests     Returns and the Gaussian hypothesis (JB, Shapiro, KS, QQ)
  ch3-4 markowitz          Markowitz frontier without a risk-free asset (Merton's
                           a,b,c,d parametrisation; two-fund theorem)
  ch5   cml                Frontier with a risk-free asset: Capital Market Line,
                           tangent portfolio, Security Market Line, no-short constraints
  ch5.6 black_litterman    Bayesian prior -> posterior expected returns
  ch6   performance        Sharpe, Jensen, Treynor, diversification ratio
  ch7   risk_measures      VaR (parametric / historical / Monte-Carlo), Expected
                           Shortfall, Euler capital allocation, RORAC
  ch8   factor_models      Factor regressions and APT pricing restrictions
  ch9   pca_factors        Endogenous factor identification by PCA
"""
