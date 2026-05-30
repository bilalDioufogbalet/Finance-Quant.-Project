"""
utils/factor_exposure.py — Factor / sector exposure analysis.

Methodology
-----------
1. Sector tilts:  tilt_i = r_sector_i − r_VT   (orthogonalize to market)
2. Main model:    r_port = α + β_mkt·r_VT + β_bond·r_BNDW + Σγ_i·tilt_i + ε
3. Active sector: r_port-r_VT = α + β_bond_act·(r_BNDW-r_VT) + Σγ_i·tilt_i + ε
4. Estimation:    OLS with Newey-West HAC standard errors.
5. Diagnostics:   VIF, Ljung-Box (autocorrelation), Breusch-Pagan (heterosced.)
6. Stability:     Rolling-window OLS (252d) on key exposures.
7. Robustness:    Sub-periods, alt benchmark (^GSPC vs VT), weekly freq,
                  Ridge/Lasso, Benjamini-Hochberg FDR on sector tilts.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import warnings

# ── Constants ────────────────────────────────────────────────────────────────

SECTOR_ETFS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
MARKET_ETF = "VT"
BOND_ETF = "BNDW"

DEP_COLS = ["gross_return", "return_pre_mgmt", "net_return"]


# ═════════════════════════════════════════════════════════════════════════════
# Data
# ═════════════════════════════════════════════════════════════════════════════

def fetch_factor_returns(
    start_date: str,
    end_date: str | pd.Timestamp,
    market: str = MARKET_ETF,
    bond: str = BOND_ETF,
    sectors: list[str] | None = None,
) -> pd.DataFrame:
    """Download daily returns for market, bond, and sector ETFs."""
    import yfinance as yf

    if sectors is None:
        sectors = list(SECTOR_ETFS)
    tickers = sorted(set([market, bond] + sectors))
    end = (pd.Timestamp(end_date) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    px = yf.download(tickers, start=start_date, end=end,
                     auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame()

    px = px.sort_index().ffill()
    ret = px.pct_change().iloc[1:]          # drop first NaN row
    ret.index = pd.DatetimeIndex(pd.to_datetime(ret.index)).tz_localize(None).normalize()
    # Restrict to requested window
    ret = ret.loc[ret.index <= pd.Timestamp(end_date)]
    return ret


def build_tilt_matrix(
    factor_ret: pd.DataFrame,
    market: str = MARKET_ETF,
    bond: str = BOND_ETF,
    sectors: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build regression design matrix:
      mkt   = r_market
      bond  = r_bond
      tilt_SECTOR = r_sector − r_market   (for each sector)
    """
    if sectors is None:
        sectors = list(SECTOR_ETFS)

    out = pd.DataFrame(index=factor_ret.index)
    out["mkt"] = factor_ret[market]
    out["bond"] = factor_ret[bond]
    for s in sectors:
        if s in factor_ret.columns:
            out[f"tilt_{s}"] = factor_ret[s] - factor_ret[market]
    return out.dropna()


def build_sector_active_matrix(
    factor_ret: pd.DataFrame,
    market: str = MARKET_ETF,
    bond: str = BOND_ETF,
    sectors: list[str] | None = None,
    include_bond_active: bool = True,
) -> pd.DataFrame:
    """
    Build design matrix for active sector-exposure regression:
      y_active      = r_port − r_market
      bond_active   = r_bond − r_market   (optional)
      tilt_SECTOR   = r_sector − r_market
    """
    if sectors is None:
        sectors = list(SECTOR_ETFS)

    out = pd.DataFrame(index=factor_ret.index)
    if include_bond_active:
        out["bond_active"] = factor_ret[bond] - factor_ret[market]
    for s in sectors:
        if s in factor_ret.columns:
            out[f"tilt_{s}"] = factor_ret[s] - factor_ret[market]
    return out.dropna()


def build_sector_active_inputs(
    y: pd.Series,
    factor_ret: pd.DataFrame,
    market: str = MARKET_ETF,
    bond: str = BOND_ETF,
    sectors: list[str] | None = None,
    include_bond_active: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Prepare aligned (y_active, X_active) for sector-exposure regression.
    """
    X_active = build_sector_active_matrix(
        factor_ret=factor_ret,
        market=market,
        bond=bond,
        sectors=sectors,
        include_bond_active=include_bond_active,
    )
    y_active = y.astype(float) - factor_ret[market].reindex(y.index).astype(float)
    common = y_active.dropna().index.intersection(X_active.dropna().index)
    return y_active.reindex(common), X_active.reindex(common)


# ═════════════════════════════════════════════════════════════════════════════
# OLS + HAC
# ═════════════════════════════════════════════════════════════════════════════

def nw_optimal_lags(T: int) -> int:
    """Newey-West (1994) plug-in rule: floor(4·(T/100)^(2/9))."""
    return max(1, int(4.0 * (T / 100.0) ** (2.0 / 9.0)))


def run_ols_hac(
    y: pd.Series,
    X: pd.DataFrame,
    nw_lags: int | None = None,
) -> dict[str, Any]:
    """OLS with Newey-West HAC standard errors."""
    import statsmodels.api as sm

    common = y.dropna().index.intersection(X.dropna().index)
    y_c = y.reindex(common).astype(float)
    X_c = sm.add_constant(X.reindex(common).astype(float))

    if nw_lags is None:
        nw_lags = nw_optimal_lags(len(y_c))

    res = sm.OLS(y_c, X_c).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    ci = res.conf_int(alpha=0.05)

    return {
        "result": res,
        "coefs": res.params,
        "tvals": res.tvalues,
        "pvals": res.pvalues,
        "ci_lo": ci[0],
        "ci_hi": ci[1],
        "rsq": res.rsquared,
        "rsq_adj": res.rsquared_adj,
        "nobs": int(res.nobs),
        "nw_lags": nw_lags,
        "alpha_ann": float(res.params.get("const", 0.0)) * 252,
        "alpha_tstat": float(res.tvalues.get("const", np.nan)),
        "alpha_pval": float(res.pvalues.get("const", np.nan)),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Diagnostics
# ═════════════════════════════════════════════════════════════════════════════

def compute_vif(X: pd.DataFrame) -> pd.Series:
    """Variance Inflation Factors (no constant in input)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.api as sm

    X_c = sm.add_constant(X.astype(float).dropna())
    vifs = {}
    for i, col in enumerate(X_c.columns):
        if col == "const":
            continue
        vifs[col] = variance_inflation_factor(X_c.values, i)
    return pd.Series(vifs).sort_values(ascending=False)


def run_diagnostics(ols_result) -> dict[str, Any]:
    """Ljung-Box (autocorrelation) and Breusch-Pagan (heteroscedasticity)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan

    resid = ols_result.resid
    lb = acorr_ljungbox(resid, lags=[5, 10, 20], return_df=True)

    bp_stat, bp_pval, _, _ = het_breuschpagan(resid, ols_result.model.exog)
    return {
        "ljung_box": lb,
        "bp_stat": float(bp_stat),
        "bp_pval": float(bp_pval),
    }


def bh_correction(pvals: pd.Series) -> pd.DataFrame:
    """Benjamini-Hochberg FDR correction on a set of p-values."""
    from statsmodels.stats.multitest import multipletests

    reject, p_corr, _, _ = multipletests(pvals.values, alpha=0.05, method="fdr_bh")
    return pd.DataFrame({
        "p_raw": pvals.values,
        "p_bh": p_corr,
        "reject_bh": reject,
    }, index=pvals.index)


# ═════════════════════════════════════════════════════════════════════════════
# Rolling regression
# ═════════════════════════════════════════════════════════════════════════════

def run_rolling_regression(
    y: pd.Series,
    X: pd.DataFrame,
    window: int = 252,
    cols: list[str] | None = None,
) -> pd.DataFrame:
    """Rolling OLS point estimates (no HAC — speed tradeoff)."""
    import statsmodels.api as sm

    common = y.dropna().index.intersection(X.dropna().index)
    y_c = y.reindex(common).astype(float)
    X_c = sm.add_constant(X.reindex(common).astype(float))

    if cols is None:
        cols = [c for c in X_c.columns if c != "const"]
    track = ["const"] + [c for c in cols if c in X_c.columns]

    records = []
    for end_idx in range(window, len(y_c)):
        y_w = y_c.iloc[end_idx - window : end_idx]
        X_w = X_c.iloc[end_idx - window : end_idx]
        try:
            r = sm.OLS(y_w, X_w).fit()
            row = {"date": y_c.index[end_idx - 1]}
            for c in track:
                row[c] = r.params.get(c, np.nan)
            row["rsq_adj"] = r.rsquared_adj
            records.append(row)
        except Exception:
            continue

    return pd.DataFrame(records).set_index("date") if records else pd.DataFrame()


# ═════════════════════════════════════════════════════════════════════════════
# Sub-period analysis
# ═════════════════════════════════════════════════════════════════════════════

def run_subperiod_analysis(
    y: pd.Series,
    X: pd.DataFrame,
    periods: dict[str, tuple[str, str]],
) -> dict[str, dict]:
    results = {}
    for name, (s, e) in periods.items():
        mask = (y.index >= pd.Timestamp(s)) & (y.index <= pd.Timestamp(e))
        y_sub = y.loc[mask]
        X_sub = X.reindex(y_sub.index).dropna()
        y_sub = y_sub.reindex(X_sub.index)
        if len(y_sub) < 60:
            results[name] = {"error": f"n={len(y_sub)} < 60"}
            continue
        results[name] = run_ols_hac(y_sub, X_sub)
    return results


# ═════════════════════════════════════════════════════════════════════════════
# Ridge / Lasso robustness
# ═════════════════════════════════════════════════════════════════════════════

def run_regularized(
    y: pd.Series,
    X: pd.DataFrame,
    method: str = "ridge",
    alphas: np.ndarray | None = None,
) -> dict[str, Any]:
    """Ridge or Lasso with 5-fold CV, coefficients rescaled to original units."""
    from sklearn.linear_model import RidgeCV, LassoCV
    from sklearn.preprocessing import StandardScaler

    common = y.dropna().index.intersection(X.dropna().index)
    y_c = y.reindex(common).values
    X_c = X.reindex(common).values

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_c)

    if alphas is None:
        alphas = np.logspace(-4, 2, 50)

    Model = RidgeCV if method == "ridge" else LassoCV
    kw = {"alphas": alphas, "cv": 5}
    if method == "lasso":
        kw["max_iter"] = 10_000
    model = Model(**kw)
    model.fit(X_sc, y_c)

    # Unscale
    coefs_orig = model.coef_ / scaler.scale_
    intercept = model.intercept_ - (model.coef_ / scaler.scale_ * scaler.mean_).sum()

    coef_s = pd.Series(coefs_orig, index=X.columns)
    coef_s["const"] = intercept

    return {
        "method": method,
        "alpha_best": float(model.alpha_),
        "coefs": coef_s,
        "r2_cv": float(model.score(X_sc, y_c)),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Formatting & display
# ═════════════════════════════════════════════════════════════════════════════

def _stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return ""


def format_regression_table(res: dict) -> pd.DataFrame:
    """Nicely formatted regression coefficient table."""
    df = pd.DataFrame({
        "Coef": res["coefs"],
        "t-stat": res["tvals"],
        "p-value": res["pvals"],
        "CI low": res["ci_lo"],
        "CI high": res["ci_hi"],
    })
    df[""] = df["p-value"].map(_stars)

    for c in ["Coef", "CI low", "CI high"]:
        df[c] = df[c].map(lambda x: f"{x:.6f}")
    df["t-stat"] = df["t-stat"].map(lambda x: f"{x:.3f}")
    df["p-value"] = df["p-value"].map(lambda x: f"{x:.4f}")
    return df


def plot_rolling_betas(
    rolling_df: pd.DataFrame,
    cols: list[str],
    window: int = 252,
    title: str = "Rolling Factor Exposures",
):
    """Plot rolling coefficients with 0-line."""
    import matplotlib.pyplot as plt

    plot_cols = [c for c in cols if c in rolling_df.columns]
    n = len(plot_cols)
    if n == 0:
        return None

    fig, axes = plt.subplots(n, 1, figsize=(14, 2.8 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, plot_cols):
        ax.plot(rolling_df.index, rolling_df[col], linewidth=1.4, color="#0B6E4F")
        ax.axhline(0, color="#6C757D", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.set_ylabel(col)
        ax.grid(alpha=0.2)

    axes[0].set_title(f"{title}  (window={window}d)")
    fig.tight_layout()
    return fig


def plot_correlation_matrix(X: pd.DataFrame, title: str = "Tilt Correlation Matrix"):
    """Heatmap of the factor correlation matrix."""
    import matplotlib.pyplot as plt

    corr = X.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Orchestrator
# ═════════════════════════════════════════════════════════════════════════════

def run_full_exposure_analysis(
    daily_df: pd.DataFrame,
    start_date: str,
    end_date: str | pd.Timestamp,
    market: str = MARKET_ETF,
    bond: str = BOND_ETF,
    sectors: list[str] | None = None,
    alt_market: str = "^GSPC",
    rolling_window: int = 252,
    subperiods: dict[str, tuple[str, str]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Full factor/sector exposure analysis.

    Parameters
    ----------
    daily_df :
        Backtest daily DataFrame with columns: gross_return, return_pre_mgmt,
        net_return.
    start_date, end_date :
        Analysis window (should match the backtest window).
    """
    if sectors is None:
        sectors = list(SECTOR_ETFS)

    # ── 1. Factor data ───────────────────────────────────────────────────────
    if verbose:
        print("Downloading factor data ...")
    factor_ret = fetch_factor_returns(start_date, end_date, market, bond, sectors)
    factor_ret_alt = fetch_factor_returns(start_date, end_date, alt_market, bond, sectors)

    X = build_tilt_matrix(factor_ret, market, bond, sectors)
    X_alt = build_tilt_matrix(factor_ret_alt, alt_market, bond, sectors)

    if verbose:
        print(f"  Tilt matrix: {X.shape[0]} obs x {X.shape[1]} factors "
              f"({X.index.min().date()} -> {X.index.max().date()})")

    # ── 2. Dependent variables ───────────────────────────────────────────────
    dep = {}
    for col in DEP_COLS:
        if col in daily_df.columns:
            dep[col] = daily_df[col].dropna()
    if not dep:
        raise ValueError("daily_df must contain at least one of: " + str(DEP_COLS))

    # ── 3. Collinearity ─────────────────────────────────────────────────────
    if verbose:
        print("Computing VIF ...")
    vif = compute_vif(X)

    # ── 4. Main regressions ──────────────────────────────────────────────────
    if verbose:
        print("Running main regressions (OLS-HAC) ...")
    main = {}
    diag = {}
    bh = {}
    for name, y in dep.items():
        main[name] = run_ols_hac(y, X)
        diag[name] = run_diagnostics(main[name]["result"])
        tilt_p = main[name]["pvals"][[c for c in main[name]["pvals"].index if c.startswith("tilt_")]]
        if not tilt_p.empty:
            bh[name] = bh_correction(tilt_p)

    # ── 4b. Active sector-exposure regressions (vs market) ──────────────────
    if verbose:
        print("Running active sector-exposure regressions (r_port - r_mkt) ...")
    sector_active = {}
    for name, y in dep.items():
        y_act, X_act = build_sector_active_inputs(
            y=y,
            factor_ret=factor_ret,
            market=market,
            bond=bond,
            sectors=sectors,
            include_bond_active=True,
        )
        sector_active[name] = run_ols_hac(y_act, X_act)

    # ── 5. Rolling regression (on net_return) ────────────────────────────────
    if verbose:
        print("Running rolling regressions ...")
    y_roll = dep.get("net_return", list(dep.values())[-1])
    # Pick top-3 most significant tilts
    ref_p = main.get("net_return", list(main.values())[-1])["pvals"]
    tilt_names = [c for c in ref_p.index if c.startswith("tilt_")]
    top_tilts = list(ref_p[tilt_names].nsmallest(3).index) if tilt_names else []
    roll_cols = ["mkt", "bond"] + top_tilts

    rolling_df = run_rolling_regression(y_roll, X, window=rolling_window, cols=roll_cols)

    # ── 6. Sub-periods ───────────────────────────────────────────────────────
    if verbose:
        print("Running sub-period analysis ...")
    if subperiods is None:
        subperiods = {
            "Pre-COVID": (start_date, "2020-02-19"),
            "COVID + recovery": ("2020-02-20", "2022-06-30"),
            "Post-2022": ("2022-07-01", str(end_date)),
        }
    sub = {}
    for name, y in dep.items():
        sub[name] = run_subperiod_analysis(y, X, subperiods)

    # ── 7. Robustness: alt benchmark ─────────────────────────────────────────
    if verbose:
        print("Robustness: alternative benchmark ...")
    rob_alt = {}
    for name, y in dep.items():
        rob_alt[name] = run_ols_hac(y, X_alt)

    # ── 8. Robustness: weekly frequency ──────────────────────────────────────
    if verbose:
        print("Robustness: weekly frequency ...")
    rob_weekly = {}
    factor_ret_w = factor_ret.resample("W-FRI").apply(lambda x: (1 + x).prod() - 1)
    X_w = build_tilt_matrix(factor_ret_w, market, bond, sectors)
    for name, y in dep.items():
        y_w = y.resample("W-FRI").apply(lambda x: (1 + x).prod() - 1)
        if len(y_w.dropna()) > 60:
            rob_weekly[name] = run_ols_hac(y_w, X_w)

    # ── 9. Robustness: Ridge & Lasso ─────────────────────────────────────────
    if verbose:
        print("Robustness: Ridge & Lasso ...")
    rob_ridge = {}
    rob_lasso = {}
    for name, y in dep.items():
        rob_ridge[name] = run_regularized(y, X, method="ridge")
        rob_lasso[name] = run_regularized(y, X, method="lasso")

    if verbose:
        print("Done.")

    return {
        "factor_returns": factor_ret,
        "tilt_matrix": X,
        "tilt_matrix_alt": X_alt,
        "vif": vif,
        "main": main,
        "sector_active": sector_active,
        "diagnostics": diag,
        "bh_correction": bh,
        "rolling": rolling_df,
        "rolling_cols": roll_cols,
        "rolling_window": rolling_window,
        "subperiods": sub,
        "subperiod_labels": subperiods,
        "rob_alt_benchmark": rob_alt,
        "rob_weekly": rob_weekly,
        "rob_ridge": rob_ridge,
        "rob_lasso": rob_lasso,
        "dep_vars": list(dep.keys()),
        "alt_market": alt_market,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Full report printer
# ═════════════════════════════════════════════════════════════════════════════

def print_full_report(analysis: dict[str, Any]) -> None:
    """Print a structured, publication-ready report from run_full_exposure_analysis output."""

    sep = "=" * 88

    # ── 1. Main regressions ──────────────────────────────────────────────────
    for dv in analysis["dep_vars"]:
        res = analysis["main"][dv]
        print(f"\n{sep}")
        print(f"  MAIN REGRESSION — {dv}")
        print(f"  OLS-HAC  |  n={res['nobs']}  |  NW lags={res['nw_lags']}  "
              f"|  R² adj={res['rsq_adj']:.4f}")
        print(sep)
        print(format_regression_table(res).to_string())
        print(f"\n  Alpha annualisé = {res['alpha_ann']:+.4%}  "
              f"(t={res['alpha_tstat']:.2f}, p={res['alpha_pval']:.4f})")
        alpha_monthly_bps = res["alpha_ann"] * 10_000 / 12
        print(f"  (~{alpha_monthly_bps:+.1f} bps/mois)")

    # ── 1b. Active sector exposures ──────────────────────────────────────────
    sector_active = analysis.get("sector_active", {})
    if sector_active:
        for dv in analysis["dep_vars"]:
            if dv not in sector_active:
                continue
            res = sector_active[dv]
            print(f"\n{sep}")
            print(f"  ACTIVE SECTOR REGRESSION — {dv}  [lhs = r_port - r_mkt]")
            print(f"  OLS-HAC  |  n={res['nobs']}  |  NW lags={res['nw_lags']}  "
                  f"|  R² adj={res['rsq_adj']:.4f}")
            print(sep)
            print(format_regression_table(res).to_string())

            tilt_rows = [k for k in res["pvals"].index if k.startswith("tilt_")]
            sig_tilts = [k for k in tilt_rows if res["pvals"].get(k, 1.0) < 0.05]
            if sig_tilts:
                print("\n  Tilts sectoriels significatifs (p<0.05):")
                for t in sig_tilts:
                    c = res["coefs"].get(t, np.nan)
                    print(f"    {t}: {c:+.6f}")
            else:
                print("\n  Aucun tilt sectoriel significatif au seuil 5%.")

    # ── 2. VIF ───────────────────────────────────────────────────────────────
    vif = analysis["vif"]
    print(f"\n{sep}")
    print("  VIF (Variance Inflation Factors)")
    print(sep)
    for name, val in vif.items():
        flag = "  << HIGH" if val > 10 else ("  < moderate" if val > 5 else "")
        print(f"  {name:20s}  {val:8.2f}{flag}")

    # ── 3. Diagnostics ───────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  DIAGNOSTICS")
    print(sep)
    for dv in analysis["dep_vars"]:
        d = analysis["diagnostics"][dv]
        print(f"\n  [{dv}]")
        print(f"    Breusch-Pagan: stat={d['bp_stat']:.2f}  p={d['bp_pval']:.4f}"
              f"{'  -> heteroscedasticity detected' if d['bp_pval'] < 0.05 else '  -> OK'}")
        lb = d["ljung_box"]
        for lag in lb.index:
            p = lb.loc[lag, "lb_pvalue"]
            print(f"    Ljung-Box lag={int(lag):2d}: p={p:.4f}"
                  f"{'  -> autocorrelation' if p < 0.05 else ''}")

    # ── 4. BH correction ────────────────────────────────────────────────────
    if analysis["bh_correction"]:
        print(f"\n{sep}")
        print("  BENJAMINI-HOCHBERG FDR — sector tilts")
        print(sep)
        for dv in analysis["dep_vars"]:
            if dv not in analysis["bh_correction"]:
                continue
            bh_df = analysis["bh_correction"][dv]
            print(f"\n  [{dv}]")
            for row in bh_df.itertuples():
                tag = "REJECT H0" if row.reject_bh else ""
                print(f"    {row.Index:20s}  p_raw={row.p_raw:.4f}  "
                      f"p_bh={row.p_bh:.4f}  {tag}")

    # ── 5. Sub-periods ───────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  SUB-PERIOD ANALYSIS")
    print(sep)
    for dv in analysis["dep_vars"]:
        print(f"\n  [{dv}]")
        header = f"  {'Period':25s} {'alpha_ann':>10s} {'t(α)':>8s} {'β_mkt':>8s} {'β_bond':>8s} {'R²adj':>8s} {'n':>6s}"
        print(header)
        print("  " + "-" * len(header))
        for period, r in analysis["subperiods"][dv].items():
            if "error" in r:
                print(f"  {period:25s}  {r['error']}")
                continue
            print(f"  {period:25s} {r['alpha_ann']:>+10.4%} {r['alpha_tstat']:>8.2f} "
                  f"{r['coefs'].get('mkt', np.nan):>8.3f} "
                  f"{r['coefs'].get('bond', np.nan):>8.3f} "
                  f"{r['rsq_adj']:>8.3f} {r['nobs']:>6d}")

    # ── 6. Robustness: alt benchmark ─────────────────────────────────────────
    alt = analysis["alt_market"]
    print(f"\n{sep}")
    print(f"  ROBUSTNESS — Alternative market benchmark ({alt} vs {MARKET_ETF})")
    print(sep)
    for dv in analysis["dep_vars"]:
        r_vt = analysis["main"][dv]
        r_alt = analysis["rob_alt_benchmark"][dv]
        print(f"\n  [{dv}]")
        print(f"    {'':15s} {'VT':>12s} {alt:>12s}")
        print(f"    {'β_mkt':15s} {r_vt['coefs'].get('mkt', np.nan):>12.4f} "
              f"{r_alt['coefs'].get('mkt', np.nan):>12.4f}")
        print(f"    {'β_bond':15s} {r_vt['coefs'].get('bond', np.nan):>12.4f} "
              f"{r_alt['coefs'].get('bond', np.nan):>12.4f}")
        print(f"    {'α ann.':15s} {r_vt['alpha_ann']:>+12.4%} {r_alt['alpha_ann']:>+12.4%}")
        print(f"    {'R² adj':15s} {r_vt['rsq_adj']:>12.4f} {r_alt['rsq_adj']:>12.4f}")

    # ── 7. Robustness: weekly ────────────────────────────────────────────────
    if analysis["rob_weekly"]:
        print(f"\n{sep}")
        print("  ROBUSTNESS — Weekly frequency")
        print(sep)
        for dv in analysis["dep_vars"]:
            if dv not in analysis["rob_weekly"]:
                continue
            r_d = analysis["main"][dv]
            r_w = analysis["rob_weekly"][dv]
            print(f"\n  [{dv}]")
            print(f"    {'':15s} {'daily':>12s} {'weekly':>12s}")
            print(f"    {'β_mkt':15s} {r_d['coefs'].get('mkt', np.nan):>12.4f} "
                  f"{r_w['coefs'].get('mkt', np.nan):>12.4f}")
            print(f"    {'β_bond':15s} {r_d['coefs'].get('bond', np.nan):>12.4f} "
                  f"{r_w['coefs'].get('bond', np.nan):>12.4f}")
            print(f"    {'α ann.':15s} {r_d['alpha_ann']:>+12.4%} {r_w['alpha_ann']:>+12.4%}")
            print(f"    {'R² adj':15s} {r_d['rsq_adj']:>12.4f} {r_w['rsq_adj']:>12.4f}")

    # ── 8. Robustness: Ridge / Lasso ─────────────────────────────────────────
    print(f"\n{sep}")
    print("  ROBUSTNESS — Ridge vs Lasso vs OLS  (coefs on key factors)")
    print(sep)
    for dv in analysis["dep_vars"]:
        r_ols = analysis["main"][dv]["coefs"]
        r_rdg = analysis["rob_ridge"][dv]["coefs"]
        r_las = analysis["rob_lasso"][dv]["coefs"]
        print(f"\n  [{dv}]  Ridge α={analysis['rob_ridge'][dv]['alpha_best']:.4f}"
              f"  |  Lasso α={analysis['rob_lasso'][dv]['alpha_best']:.4f}")
        key_cols = ["const", "mkt", "bond"] + [c for c in r_ols.index if c.startswith("tilt_")]
        print(f"    {'Factor':20s} {'OLS':>10s} {'Ridge':>10s} {'Lasso':>10s}")
        for c in key_cols:
            print(f"    {c:20s} {r_ols.get(c, 0):>10.6f} "
                  f"{r_rdg.get(c, 0):>10.6f} {r_las.get(c, 0):>10.6f}")

    # ── 9. Key interpretation ────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  INTERPRETATION SUMMARY")
    print(sep)
    net = analysis["main"].get("net_return", list(analysis["main"].values())[-1])
    gross = analysis["main"].get("gross_return", net)

    beta_mkt = net["coefs"].get("mkt", np.nan)
    beta_bond = net["coefs"].get("bond", np.nan)
    print(f"\n  Beta marché (VT)      = {beta_mkt:.3f}  "
          f"(t={net['tvals'].get('mkt', np.nan):.2f})")
    print(f"  Beta obligataire (BNDW) = {beta_bond:.3f}  "
          f"(t={net['tvals'].get('bond', np.nan):.2f})")
    print(f"  R² adj                 = {net['rsq_adj']:.4f}")
    print(f"  -> Le portefeuille est {'essentiellement un proxy marché' if net['rsq_adj'] > 0.85 else 'partiellement différencié du marché'}"
          f" (R²={net['rsq_adj']:.1%} de la variance expliquée).")
    print(f"\n  Alpha net annualisé    = {net['alpha_ann']:+.4%}  "
          f"(t={net['alpha_tstat']:.2f}, p={net['alpha_pval']:.4f})")
    print(f"  Alpha gross annualisé  = {gross['alpha_ann']:+.4%}  "
          f"(t={gross['alpha_tstat']:.2f}, p={gross['alpha_pval']:.4f})")
    print(f"  -> Alpha {'statistiquement significatif au seuil 5%' if net['alpha_pval'] < 0.05 else 'non significatif au seuil 5%'}.")

    # Tilts significatifs après BH
    if "net_return" in analysis["bh_correction"]:
        bh_net = analysis["bh_correction"]["net_return"]
        sig_tilts = bh_net[bh_net["reject_bh"]].index.tolist()
        if sig_tilts:
            print(f"\n  Tilts sectoriels significatifs (FDR 5%): {', '.join(sig_tilts)}")
            for t in sig_tilts:
                c = net["coefs"].get(t, 0)
                print(f"    {t}: {c:+.6f}  -> exposition {'positive' if c > 0 else 'négative'} "
                      f"relative au marché")
        else:
            print("\n  Aucun tilt sectoriel significatif après correction BH.")

    gross_alpha = gross["alpha_ann"]
    net_alpha = net["alpha_ann"]
    drag = gross_alpha - net_alpha
    print(f"\n  Fee impact sur alpha: gross={gross_alpha:+.4%} -> net={net_alpha:+.4%} "
          f"(drag={drag:+.4%} = {drag * 10_000:+.1f} bps/an)")

    print(f"\n  LIMITATIONS:")
    print(f"  - Facteurs sectoriels = ETFs US (Select Sector SPDR). Biais US/large-cap.")
    print(f"  - VT/BNDW = proxies globaux de iShares. Pas de couverture exacte.")
    print(f"  - Inception BNDW/ESGV ~sep 2018: fenêtre d'analyse limitée.")
    print(f"  - Pas de contrôle pour réallocations macro ou survivorship des ETFs.")
    print(f"  - Rolling OLS sans HAC (point estimates seulement).")
    print(f"  - La régression quotidienne est sensible au bruit micro-structure.")
