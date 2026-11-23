#!/usr/bin/env python3
"""End-to-end pipeline: every chapter of Brugière (2020) on NIFTY-50 data.

Run from the repo root:  python run_analysis.py
Produces tables in outputs/tables and figures in outputs/figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config, data, gaussian_tests, markowitz, cml, performance, \
    risk_measures, factor_models, pca_factors, black_litterman

C = config.COLORS
plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.color": C["grid"],
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.constrained_layout.use": True,
})


def main():
    print("=" * 76)
    print("QUANTITATIVE PORTFOLIO MANAGEMENT (Brugiere 2020) — NIFTY-50 IMPLEMENTATION")
    print("=" * 76)

    # ------------------------------------------------------------------ data
    prices = data.load_prices()
    stocks, index = data.split_universe(prices)
    rets = data.simple_returns(prices)
    stock_rets = rets.drop(columns=[config.INDEX_TICKER])
    mu, Sigma = data.annualised_moments(stock_rets)
    n_assets = len(mu)
    r = config.RISK_FREE_RATE
    print(f"\nUniverse: {n_assets} NIFTY-50 stocks + index proxy")
    print(f"Sample: {rets.index.min().date()} -> {rets.index.max().date()} "
          f"({len(stock_rets.dropna())} common days)")

    # ------------------------------------------------------- ch1: gaussianity
    norm_tbl = gaussian_tests.normality_table(stock_rets)
    norm_tbl.to_csv(config.TABLES_DIR / "ch1_normality.csv")
    jb_reject = (norm_tbl["jb_pvalue"] < 0.01).mean()
    print(f"\n[Ch1] Gaussian hypothesis: Jarque-Bera rejects normality at 1% for "
          f"{jb_reject:.0%} of assets; median excess kurtosis "
          f"{norm_tbl['excess_kurtosis'].median():.1f} (fat tails)")

    # ------------------------------------------- ch3-4: frontier without RF
    f = markowitz.abc_from_moments(mu.to_numpy(), Sigma.to_numpy())
    pi_gmv = markowitz.gmv_portfolio(f)
    m_gmv, s_gmv = markowitz.portfolio_stats(pi_gmv, mu.to_numpy(), Sigma.to_numpy())
    m_lo, m_hi = f.m_range(spread=1.6)
    m_grid = np.linspace(m_lo, m_hi, 200)
    sigma_grid = f.sigma(m_grid)
    print(f"\n[Ch3-4] Merton a={f.a:.2f} b={f.b:.2f} c={f.c:.2f} d={f.d:.2f}")
    print(f"        GMV portfolio: m={m_gmv:.2%}, sigma={s_gmv:.2%}")
    tf_err = markowitz.two_fund_check(f, m_gmv, m_gmv + 0.05, m_gmv + 0.12)
    print(f"        Two-fund theorem reconstruction error: {tf_err:.2e}")

    # ------------------------------------------------- ch5: CML and tangent
    pi_tan = cml.tangent_portfolio(f, r)
    m_tan, s_tan = markowitz.portfolio_stats(pi_tan, mu.to_numpy(), Sigma.to_numpy())
    sharpe_tan = cml.cml_sharpe(f, r)
    m_idx = rets[config.INDEX_TICKER].mean() * config.TRADING_DAYS
    s_idx = rets[config.INDEX_TICKER].std(ddof=1) * np.sqrt(config.TRADING_DAYS)
    print(f"\n[Ch5] Tangent portfolio: m={m_tan:.2%}, sigma={s_tan:.2%}, "
          f"Sharpe={sharpe_tan:.3f}")
    print(f"      NIFTY 50 (market proxy): m={m_idx:.2%}, sigma={s_idx:.2%}, "
          f"Sharpe={(m_idx-r)/s_idx:.3f}")

    # long-only constrained frontier
    m_targets = np.linspace(max(m_gmv, 0.05), 0.30, 14)
    lo_frontier = []
    for m_t in m_targets:
        try:
            pi = cml.min_variance_constrained(mu.to_numpy(), Sigma.to_numpy(),
                                              float(m_t), short=False)
            m_actual, s_actual = markowitz.portfolio_stats(pi, mu.to_numpy(),
                                                           Sigma.to_numpy())
            lo_frontier.append((m_actual, s_actual))
        except RuntimeError:
            continue
    lo_arr = np.array(lo_frontier)
    pi_tan_lo = cml.max_sharpe_constrained(mu.to_numpy(), Sigma.to_numpy(), r,
                                           short=False)
    m_tan_lo, s_tan_lo = markowitz.portfolio_stats(pi_tan_lo, mu.to_numpy(),
                                                   Sigma.to_numpy())
    print(f"      Long-only max-Sharpe: m={m_tan_lo:.2%}, sigma={s_tan_lo:.2%}, "
          f"Sharpe={(m_tan_lo-r)/s_tan_lo:.3f}")

    # SML and mispricing
    beta_tan, alpha_sml = cml.sml_alphas(pi_tan, mu.to_numpy(), Sigma.to_numpy(), r)
    sml_tbl = pd.DataFrame({"beta_vs_tangent": beta_tan, "sml_alpha": alpha_sml},
                           index=mu.index)
    sml_tbl.to_csv(config.TABLES_DIR / "ch5_sml.csv")
    n_under = int((alpha_sml > 0).sum())
    print(f"      SML: {n_under}/{n_assets} assets above the line "
          f"('underpriced' vs the tangent factor)")

    # ------------------------------------------------------ ch5.6: Black-Litterman
    w_mkt = np.full(n_assets, 1.0 / n_assets)  # cap-weight proxy: equal weight
    delta = black_litterman.implied_delta(Sigma.to_numpy(), w_mkt, r, m_idx)
    Pi = black_litterman.equilibrium_prior(Sigma.to_numpy(), w_mkt, delta)
    # One view: IT sector (INFY, TCS, WIPRO, HCLTECH) beats equilibrium by 4%
    it_idx = [i for i, t in enumerate(mu.index) if t.split(".")[0] in
              ("INFY", "TCS", "WIPRO", "HCLTECH")]
    P = np.zeros((1, n_assets)); P[0, it_idx] = 1.0 / len(it_idx)
    Q = np.array([Pi[it_idx].mean() + 0.04])
    mu_bl, Sigma_bl = black_litterman.black_litterman(
        Sigma.to_numpy(), Pi, P, Q, tau=0.05)
    # mu_bl is EXCESS expected returns; add back r for total-return optimisation
    mu_bl_total = mu_bl + r
    pi_tan_bl = cml.tangent_portfolio(
        markowitz.abc_from_moments(mu_bl_total, Sigma_bl), r)
    bl_tbl = pd.DataFrame({
        "equilibrium_prior": Pi,
        "historical_mu": mu.to_numpy(),
        "posterior_mu": mu_bl,
        "tangent_weight_hist": pi_tan,
        "tangent_weight_bl": pi_tan_bl,
    }, index=mu.index)
    bl_tbl.to_csv(config.TABLES_DIR / "ch5_black_litterman.csv")
    print(f"\n[Ch5.6] Black-Litterman: delta={delta:.2f}; IT view pulls posterior "
          f"IT mean from {mu.iloc[it_idx].mean():.2%} to "
          f"{mu_bl[it_idx].mean():.2%}")

    # --------------------------------------------------- ch6: performance
    pi_eq = np.full(n_assets, 1.0 / n_assets)
    pi_idx = np.zeros(n_assets + 1); pi_idx = None  # index handled separately
    perf = performance.performance_table(
        {"Equal weight": pi_eq, "GMV": pi_gmv, "Tangent (unconstrained)": pi_tan,
         "Tangent (long-only)": pi_tan_lo},
        pi_ref=pi_tan, mu=mu.to_numpy(), Sigma=Sigma.to_numpy(), r=r)
    perf.append({"portfolio": "NIFTY 50 (index)", "expected_return": m_idx,
                 "volatility": s_idx, "sharpe": (m_idx - r) / s_idx,
                 "beta": 1.0, "jensen_alpha": m_idx - m_tan,
                 "treynor": (m_idx - r) / 1.0,
                 "diversification_ratio": np.nan})
    perf_df = pd.DataFrame(perf)
    perf_df.to_csv(config.TABLES_DIR / "ch6_performance.csv", index=False)
    print("\n[Ch6] Performance indicators:")
    print(perf_df.to_string(index=False,
                           formatters={"expected_return": "{:.2%}".format,
                                       "volatility": "{:.2%}".format,
                                       "sharpe": "{:.3f}".format,
                                       "jensen_alpha": "{:.2%}".format,
                                       "treynor": "{:.3f}".format,
                                       "diversification_ratio": "{:.2f}".format}))

    # --------------------------------------------------- ch7: risk measures
    print("\n[Ch7] Risk of the long-only tangent portfolio (1-week horizon):")
    weekly_rets = (1 + stock_rets).resample("W").prod() - 1
    weekly = weekly_rets.dropna()
    mu_w = weekly.mean().to_numpy()
    Sig_w = weekly.cov().to_numpy()
    for alpha in config.VAR_ALPHAS:
        g_var, g_es = risk_measures.portfolio_gaussian_var_es(pi_tan_lo, mu_w,
                                                              Sig_w, alpha)
        hist = (weekly.to_numpy() @ pi_tan_lo)
        h_var, h_es = risk_measures.historical_var_es(hist, alpha)
        mc_var, mc_es = risk_measures.monte_carlo_var_es(pi_tan_lo, mu_w, Sig_w,
                                                         alpha,
                                                         sims=config.MC_SIMS,
                                                         seed=config.MC_SEED)
        print(f"      VaR {alpha:.0%}: gaussian {g_var:.2%} | historical "
              f"{h_var:.2%} | MC {mc_var:.2%}")
        print(f"      ES  {alpha:.0%}: gaussian {g_es:.2%} | historical "
              f"{h_es:.2%} | MC {mc_es:.2%}")
    comp, total = risk_measures.euler_allocation(pi_tan_lo, mu_w, Sig_w, 0.95)
    ror_i, ror_p = risk_measures.rorac(pi_tan_lo, mu_w, Sig_w,
                                       r / config.TRADING_DAYS * 5, 0.95)
    euler_tbl = pd.DataFrame({"component_VaR_95": comp, "RORAC": ror_i},
                             index=mu.index).sort_values("component_VaR_95",
                                                         ascending=False)
    euler_tbl.to_csv(config.TABLES_DIR / "ch7_euler_allocation.csv")
    print(f"      Euler allocation sums to total VaR: "
          f"{comp.sum():.6f} vs {total:.6f}; portfolio RORAC {ror_p:.4f}")

    # Kupiec backtest of rolling 95% gaussian VaR
    window = 156  # 3 years of weekly obs
    hist_port = pd.Series(weekly.to_numpy() @ pi_tan_lo, index=weekly.index)
    var_path, hits = [], []
    for t in range(window, len(weekly)):
        sub = weekly.iloc[t - window:t]
        v, _ = risk_measures.portfolio_gaussian_var_es(
            pi_tan_lo, sub.mean().to_numpy(), sub.cov().to_numpy(), 0.95)
        var_path.append(v)
        hits.append(1 if hist_port.iloc[t] < -v else 0)
    hits = np.array(hits)
    kup = risk_measures.kupiec_pof(int(hits.sum()), len(hits), 0.95)
    ci = risk_measures.christoffersen_independence(hits)
    print(f"      Rolling 95% VaR backtest: {int(hits.sum())} breaches / "
          f"{len(hits)} weeks (expected {0.05*len(hits):.1f}); "
          f"Kupiec p={kup:.3f}, Christoffersen p={ci:.3f}")

    # ---------------------------------------------- ch8: factor model + APT
    mkt_rets = rets[config.INDEX_TICKER].rename("MKT")
    alphas, betas, r2s, resid = factor_models.factor_regression(stock_rets,
                                                                mkt_rets.to_frame())
    print(f"\n[Ch8] Single-factor (market) model: median R2 = {r2s.median():.2f}; "
          f"beta range [{betas['MKT'].min():.2f}, {betas['MKT'].max():.2f}]")
    excess_mu = mu - r
    lam, resid_apt = factor_models.apt_lambdas(betas, excess_mu)
    print(f"      APT cross-sectional risk premium (market factor): "
          f"{lam.iloc[0]:.2%}")
    apt_test = factor_models.apt_restriction_test(betas, excess_mu, r)
    print(f"      APT pricing errors: mean |error| = "
          f"{apt_test['mean_abs_pricing_error']:.2%}, cross-sectional R2 = "
          f"{apt_test['cross sectional R2']:.2f}")
    betas.join(r2s.rename("R2")).to_csv(config.TABLES_DIR / "ch8_factor_betas.csv")

    # --------------------------------------------------- ch9: PCA factors
    loadings, Fpca, eigvals = pca_factors.pca_factors(stock_rets)
    evr = pca_factors.explained_variance(eigvals)
    tan_ret = pd.Series(stock_rets.dropna().to_numpy() @ pi_tan,
                        index=stock_rets.dropna().index)
    eq_ret = pd.Series(stock_rets.dropna().to_numpy() @ pi_eq,
                       index=stock_rets.dropna().index)
    pc1_corr = pca_factors.compare_pc1_with_tangent(loadings, Fpca, tan_ret)
    pc1_corr_eq = pca_factors.compare_pc1_with_tangent(loadings, Fpca, eq_ret)
    print(f"\n[Ch9] PCA: PC1 explains {evr[0]:.1%} of total inertia; "
          f"first 5 PCs explain {evr[:5].sum():.1%}")
    print(f"      corr(PC1, equal-weight portfolio) = {pc1_corr_eq:.3f}; "
          f"corr(PC1, unconstrained tangent) = {pc1_corr:.3f} "
          f"(the tangent portfolio is itself an endogenous factor, Ch. 8.1.1)")
    pd.DataFrame({"eigenvalue": eigvals, "explained": evr,
                  "cumulative": np.cumsum(evr)}).head(10).to_csv(
        config.TABLES_DIR / "ch9_pca_eigenvalues.csv")

    # ============================================================== figures
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8))

    # (a) frontier without RF
    ax = axes[0, 0]
    ax.plot(sigma_grid, m_grid, color=C["accent"], lw=1.8, label="Frontier F(σ,m)")
    ax.scatter(np.sqrt(np.diag(Sigma.to_numpy())), mu, s=14, color=C["gray"],
               zorder=3, label="assets")
    ax.scatter(s_gmv, m_gmv, s=55, color=C["accent4"], zorder=4, label="GMV")
    ax.set_xlabel("annualised volatility σ"); ax.set_ylabel("annualised return m")
    ax.set_title("(a) Markowitz frontier (Ch. 3-4)")
    ax.legend(frameon=False, fontsize=7)

    # (b) frontier + CML + tangent + index
    ax = axes[0, 1]
    ax.plot(sigma_grid, m_grid, color=C["accent"], lw=1.6, label="Frontier")
    sg = np.linspace(0, sigma_grid.max(), 50)
    ax.plot(sg, cml.cml(f, r, sg), color=C["accent2"], lw=1.6, ls="--",
            label="Capital Market Line")
    ax.scatter(s_tan, m_tan, s=55, color=C["accent4"], zorder=4, label="Tangent")
    ax.scatter(s_idx, m_idx, s=55, color=C["accent3"], marker="s", zorder=4,
               label="NIFTY 50")
    ax.scatter(np.sqrt(np.diag(Sigma.to_numpy())), mu, s=12, color=C["gray"],
               zorder=3)
    ax.set_xlabel("σ"); ax.set_ylabel("m"); ax.set_title("(b) CML & tangent (Ch. 5)")
    ax.legend(frameon=False, fontsize=7)

    # (c) long-only vs unconstrained
    ax = axes[0, 2]
    ax.plot(sigma_grid, m_grid, color=C["accent"], lw=1.6, label="unconstrained")
    ax.plot(lo_arr[:, 1], lo_arr[:, 0], "o-", ms=3, color=C["accent2"], lw=1.4,
            label="long-only")
    ax.scatter(s_tan_lo, m_tan_lo, s=50, color=C["accent4"], zorder=4,
               label="long-only max Sharpe")
    ax.set_xlabel("σ"); ax.set_ylabel("m")
    ax.set_title("(c) No-short constraint (Ch. 5.4.2)")
    ax.legend(frameon=False, fontsize=7)

    # (d) SML
    ax = axes[1, 0]
    ax.scatter(beta_tan, mu, s=16, color=C["accent"])
    for i, t in enumerate(mu.index):
        ax.annotate(t.split(".")[0], (beta_tan[i], mu.iloc[i]), fontsize=5.5,
                    alpha=0.75)
    beta_line = np.linspace(beta_tan.min(), beta_tan.max(), 20)
    ax.plot(beta_line, r + beta_line * (m_tan - r), color=C["accent4"], lw=1.4,
            label="SML")
    ax.set_xlabel("β vs tangent portfolio"); ax.set_ylabel("expected return")
    ax.set_title("(d) Security Market Line (Ch. 5.3)")
    ax.legend(frameon=False, fontsize=7)

    # (e) PCA scree
    ax = axes[1, 1]
    ax.bar(np.arange(1, 11), evr[:10] * 100, color=C["accent"], alpha=0.85)
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, 11), np.cumsum(evr[:10]) * 100, "o-", ms=3,
             color=C["accent2"], lw=1.3)
    ax2.set_ylabel("cumulative %"); ax2.grid(False)
    ax.set_xlabel("principal component"); ax.set_ylabel("% of total inertia")
    ax.set_title("(e) PCA eigenvalues (Ch. 9)")

    # (f) VaR backtest path
    ax = axes[1, 2]
    vp = pd.Series(var_path, index=hist_port.index[window:])
    hh = hist_port.iloc[window:]
    ax.plot(hh.index, hh, lw=0.7, color=C["gray"], label="weekly P&L")
    ax.plot(vp.index, -vp, lw=1.1, color=C["accent4"], label="VaR 95%")
    ax.scatter(hh.index[hh < -vp], hh[hh < -vp], s=16, color=C["accent4"],
               zorder=4, label="breach")
    ax.set_ylabel("weekly return"); ax.set_title("(f) Rolling VaR backtest (Ch. 7)")
    ax.legend(frameon=False, fontsize=7)

    fig.suptitle("Quantitative Portfolio Management (Brugière 2020) — NIFTY-50 "
                 "implementation", fontsize=11)
    fig.savefig(config.FIGURES_DIR / "overview.png", **config.FIG_KW)
    print(f"\nFigures -> {config.FIGURES_DIR/'overview.png'}")
    print(f"Tables  -> {config.TABLES_DIR}")
    print("DONE.")


if __name__ == "__main__":
    main()
