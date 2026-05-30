"""
utils/ff5_fmb.py — Modèle Fama-French 5 facteurs (Mkt-RF, SMB, MOM, RMW, CMA)
avec régression deux passes (Fama-MacBeth).

Facteurs retenus (customisation vs FF5 standard — HML remplacé par MOM) :
  Mkt-RF : prime de marché
  SMB    : taille (Small Minus Big)
  MOM    : momentum (Up Minus Down, Kenneth French)
  RMW    : rentabilité (Robust Minus Weak)
  CMA    : investissement (Conservative Minus Aggressive)

Deux passes (Fama-MacBeth) :
  Passe 1 (TS) : R_i,t − RF_t = α_i + β_i·F_t + ε_i,t  (OLS par actif)
  Passe 2 (CS) : R̄_i  = λ_0 + B_i·λ + α_i              (OLS coupe transversale)
  FMB          : λ_k = moyenne de λ_k,t (CS par période), SE Newey-West

Points d'entrée notebook :
  run_ff5_analysis(...)      → diagnostics complets + figures
  generate_ff5_journal(...)  → journal de rebalancement (même format que bonds/clustering)
  run_ff5_backtest(...)      → backtest historique mensuel du sleeve FF5
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# ── Bibliothèques optionnelles ────────────────────────────────────────────────
try:
    import pandas_datareader.data as pdr
    _HAS_PDR = True
except ImportError:
    _HAS_PDR = False
    pdr = None

try:
    import statsmodels.api as sm
    from statsmodels.regression.linear_model import OLS as _smOLS
    _HAS_SM = True
except ImportError:
    _HAS_SM = False
    sm = None
    _smOLS = None

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    _HAS_PLOT = True
except ImportError:
    _HAS_PLOT = False
    plt = None
    sns = None

# ── Constantes globales ───────────────────────────────────────────────────────
FACTOR_COLS = ['Mkt-RF', 'SMB', 'MOM', 'RMW', 'CMA']

FACTOR_LABELS = {
    'Mkt-RF': 'Market (Mkt-RF)',
    'SMB':    'Taille (SMB)',
    'MOM':    'Momentum (MOM)',
    'RMW':    'Rentabilité (RMW)',
    'CMA':    'Investissement (CMA)',
}


# =============================================================================
# 1. DONNÉES
# =============================================================================

def fetch_ff5_factors(
    start_date: str = '2010-01-01',
    end_date:   str | None = None,
) -> pd.DataFrame:
    """
    Télécharge les facteurs Fama-French depuis la librairie de Kenneth French.

    Facteurs retournés (en décimal, mensuel, fin de mois) :
        Mkt-RF, SMB, MOM, RMW, CMA, RF

    Note : HML (valeur) est remplacé par MOM (momentum) via le dataset
    'F-F_Momentum_Factor'.  RMW et CMA viennent de 'F-F_Research_Data_5_Factors_2x3'.

    Parameters
    ----------
    start_date : str  (YYYY-MM-DD)
    end_date   : str or None — si None, aujourd'hui

    Returns
    -------
    pd.DataFrame, index DatetimeIndex (fin de mois), colonnes [Mkt-RF, SMB, MOM, RMW, CMA, RF]
    """
    if not _HAS_PDR:
        raise ImportError("pandas_datareader requis : pip install pandas_datareader")

    if end_date is None:
        end_date = pd.Timestamp.today().strftime('%Y-%m-%d')

    start = pd.Timestamp(start_date)
    end   = pd.Timestamp(end_date)

    # ── FF5 (Mkt-RF, SMB, HML, RMW, CMA, RF) ────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ff5_raw = pdr.get_data_famafrench(
            'F-F_Research_Data_5_Factors_2x3', start=start, end=end
        )
    ff5_m = ff5_raw[0].copy() / 100.0   # % → décimal

    # ── Momentum (MOM) ───────────────────────────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mom_raw = pdr.get_data_famafrench(
            'F-F_Momentum_Factor', start=start, end=end
        )
    mom_m = mom_raw[0].copy() / 100.0
    mom_m = mom_m.rename(columns={'Mom': 'MOM'})

    # ── Conversion PeriodIndex → DatetimeIndex ────────────────────────────────
    for df in (ff5_m, mom_m):
        if isinstance(df.index, pd.PeriodIndex):
            df.index = df.index.to_timestamp('M')

    # ── Assemblage ────────────────────────────────────────────────────────────
    combined = (
        ff5_m[['Mkt-RF', 'SMB', 'RMW', 'CMA', 'RF']]
        .join(mom_m[['MOM']], how='inner')
    )
    combined = combined[FACTOR_COLS + ['RF']]
    return combined.sort_index()


def compute_monthly_excess_returns(
    tickers:    list[str],
    start_date: str,
    end_date:   str,
    rf_monthly: pd.Series,
) -> pd.DataFrame:
    """
    Rendements mensuels en excès R_i,t − RF_t pour chaque titre.

    Télécharge les prix via yfinance (auto-adjust), rééchantillonne en fin de
    mois, calcule les rendements et soustrait le taux sans risque mensuel.

    Returns
    -------
    pd.DataFrame, index DatetimeIndex, colonnes = tickers (NaN si données manquantes)
    """
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=7)

    raw = yf.download(
        tickers,
        start=start_date,
        end=end_ts.strftime('%Y-%m-%d'),
        auto_adjust=True,
        progress=False,
    )

    # Gestion des colonnes multi-index (plusieurs tickers)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw['Close']
    else:
        # Ticker unique → renomme colonne 'Close' avec le ticker
        prices = raw[['Close']].rename(columns={'Close': tickers[0]})

    # Rééchantillonnage mensuel (dernier jour de trading)
    monthly_prices = prices.resample('ME').last()

    # Rendements simples
    monthly_ret = monthly_prices.pct_change()

    # Alignement avec RF et calcul des excès
    rf_aligned = rf_monthly.reindex(monthly_ret.index).ffill()
    excess = monthly_ret.sub(rf_aligned, axis=0)

    # Nettoyage : supprimer les mois sans aucune donnée
    return excess.dropna(how='all')


def compute_monthly_returns(
    tickers:    list[str],
    start_date: str,
    end_date:   str,
) -> pd.DataFrame:
    """
    Rendements mensuels simples (non excédentaires) pour chaque titre.

    Returns
    -------
    pd.DataFrame, index DatetimeIndex de fin de mois, colonnes = tickers
    """
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=7)

    raw = yf.download(
        tickers,
        start=start_date,
        end=end_ts.strftime('%Y-%m-%d'),
        auto_adjust=True,
        progress=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw['Close']
    else:
        prices = raw[['Close']].rename(columns={'Close': tickers[0]})

    monthly_prices = prices.resample('ME').last()
    monthly_ret = monthly_prices.pct_change()
    return monthly_ret.dropna(how='all')


# =============================================================================
# 2. PASSE 1 — RÉGRESSIONS EN SÉRIE TEMPORELLE
# =============================================================================

def run_pass1(
    excess_returns: pd.DataFrame,
    ff5_factors:    pd.DataFrame,
    window_months:  int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Passe 1 : OLS par actif sur les derniers `window_months` mois.

        R_i,t − RF_t = α_i + β_i1·Mkt-RF_t + β_i2·SMB_t + β_i3·MOM_t
                            + β_i4·RMW_t  + β_i5·CMA_t  + ε_i,t

    Parameters
    ----------
    excess_returns : DataFrame (T × N)  rendements mensuels en excès
    ff5_factors    : DataFrame (T × 5+1) facteurs + RF
    window_months  : int                 longueur de la fenêtre d'estimation

    Returns
    -------
    betas_df      : DataFrame (N × 5)  betas [Mkt-RF, SMB, MOM, RMW, CMA]
    pass1_stats   : DataFrame (N × 6)  alpha + betas avec t-stats
    """
    if not _HAS_SM:
        raise ImportError("statsmodels requis : pip install statsmodels")

    common_dates = excess_returns.index.intersection(ff5_factors.index)
    if len(common_dates) < window_months:
        raise ValueError(
            f"Données insuffisantes : {len(common_dates)} mois communs, "
            f"besoin de {window_months}."
        )

    # Fenêtre d'estimation : window_months dernières observations
    dates_window = common_dates[-window_months:]
    F = ff5_factors.loc[dates_window, FACTOR_COLS]

    betas_rows  = {}
    stats_rows  = {}

    for ticker in excess_returns.columns:
        r_i = excess_returns[ticker].loc[dates_window].dropna()
        if len(r_i) < max(30, window_months // 2):
            continue

        # Aligner F sur les dates disponibles pour ce ticker
        r_idx = r_i.index.intersection(F.index)
        if len(r_idx) < 30:
            continue

        r_aligned = r_i.loc[r_idx]
        F_aligned = F.loc[r_idx]

        X = sm.add_constant(F_aligned)
        res = sm.OLS(r_aligned, X).fit()

        betas_rows[ticker] = dict(zip(FACTOR_COLS, res.params[1:]))
        stats_rows[ticker] = {
            'alpha':       res.params[0],
            'alpha_tstat': res.tvalues[0],
            'alpha_pval':  res.pvalues[0],
            'R2':          res.rsquared,
            'n_obs':       int(res.nobs),
            **{f'{f}_beta': res.params.get(f, np.nan)   for f in FACTOR_COLS},
            **{f'{f}_tstat': res.tvalues[1:].iloc[i] if hasattr(res.tvalues[1:], 'iloc')
               else res.tvalues[1 + i]
               for i, f in enumerate(FACTOR_COLS)},
        }

    betas_df    = pd.DataFrame(betas_rows).T.rename_axis('ticker')
    pass1_stats = pd.DataFrame(stats_rows).T.rename_axis('ticker')

    print(f"  Passe 1 : {len(betas_df)}/{len(excess_returns.columns)} titres valides "
          f"({window_months} mois de fenêtre)")

    return betas_df[FACTOR_COLS], pass1_stats


# =============================================================================
# 3. PASSE 2 — COUPE TRANSVERSALE UNIQUE (référence)
# =============================================================================

def run_pass2_single(
    betas_df:           pd.DataFrame,
    avg_excess_returns: pd.Series,
) -> pd.DataFrame:
    """
    Passe 2 (coupe unique) : régression OLS des rendements moyens sur les betas.

        R̄_i = λ_0 + β_i1·λ_1 + β_i2·λ_2 + β_i3·λ_3
                   + β_i4·λ_4 + β_i5·λ_5 + ε_i

    Returns
    -------
    pd.DataFrame, index = ['lambda_0'] + FACTOR_COLS
    colonnes = [lambda, se, tstat, pvalue, ci_lower, ci_upper]
    """
    if not _HAS_SM:
        raise ImportError("statsmodels requis")

    common = betas_df.index.intersection(avg_excess_returns.index)
    if len(common) < len(FACTOR_COLS) + 2:
        raise ValueError(f"Trop peu d'actifs communs : {len(common)}")

    R_bar = avg_excess_returns.loc[common].values
    B     = sm.add_constant(betas_df.loc[common, FACTOR_COLS].values)
    res   = sm.OLS(R_bar, B).fit()

    names = ['lambda_0'] + [f'lambda_{f}' for f in FACTOR_COLS]
    ci    = res.conf_int()

    return pd.DataFrame({
        'lambda':   res.params,
        'se':       res.bse,
        'tstat':    res.tvalues,
        'pvalue':   res.pvalues,
        'ci_lower': ci.iloc[:, 0].values,
        'ci_upper': ci.iloc[:, 1].values,
        'R2':       [res.rsquared] + [np.nan] * len(FACTOR_COLS),
    }, index=names)


# =============================================================================
# 4. FAMA-MACBETH — COUPE TRANSVERSALE PAR PÉRIODE + SE NEWEY-WEST
# =============================================================================

def run_fmb(
    monthly_excess_returns: pd.DataFrame,
    betas_df:               pd.DataFrame,
    n_lags:                 int = 4,
) -> pd.DataFrame:
    """
    Fama-MacBeth complet :
      - Régression CS par période t → λ_t (T × K+1)
      - Moyenne λ̄ = (1/T) Σ_t λ_t
      - SE Newey-West (n_lags = 4 recommandé pour données mensuelles)

    Returns
    -------
    pd.DataFrame, index = ['lambda_0'] + FACTOR_COLS
    colonnes = [lambda, se_nw, tstat, pvalue, ci_lower, ci_upper]
    """
    if not _HAS_SM:
        raise ImportError("statsmodels requis")

    # Dates présentes dans les deux sources
    common_dates = monthly_excess_returns.index.intersection(betas_df.index.get_level_values(0)
                   if monthly_excess_returns.index.nlevels > 1 else monthly_excess_returns.index)

    ticker_list  = betas_df.index.tolist()
    lambda_records = []

    for t in common_dates:
        if t not in monthly_excess_returns.index:
            continue
        r_t = monthly_excess_returns.loc[t, ticker_list].dropna()
        if len(r_t) < len(FACTOR_COLS) + 2:
            continue

        common_t = r_t.index
        B_t = sm.add_constant(betas_df.loc[common_t, FACTOR_COLS].values)

        try:
            cs_res = sm.OLS(r_t.values, B_t).fit()
        except Exception:
            continue

        rec = {'date': t}
        for k, name in enumerate(['lambda_0'] + [f'lambda_{f}' for f in FACTOR_COLS]):
            rec[name] = cs_res.params[k]
        lambda_records.append(rec)

    if len(lambda_records) < 10:
        raise ValueError(
            f"Trop peu de périodes valides ({len(lambda_records)}) pour Fama-MacBeth."
        )

    lam_df    = pd.DataFrame(lambda_records).set_index('date')
    lam_cols  = lam_df.columns.tolist()

    # ── Newey-West par facteur k ──────────────────────────────────────────────
    T       = len(lam_df)
    results = {}
    ones    = np.ones((T, 1))

    for col in lam_cols:
        lam_t = lam_df[col].values
        mod   = _smOLS(lam_t, ones).fit(
            cov_type='HAC',
            cov_kwds={'maxlags': n_lags, 'use_correction': False}
        )
        ci = mod.conf_int()
        # conf_int() returns ndarray or DataFrame depending on statsmodels version
        ci_arr = ci if isinstance(ci, np.ndarray) else ci.values
        results[col] = {
            'lambda':   float(mod.params[0]),
            'se_nw':    float(mod.bse[0]),
            'tstat':    float(mod.tvalues[0]),
            'pvalue':   float(mod.pvalues[0]),
            'ci_lower': float(ci_arr[0, 0]),
            'ci_upper': float(ci_arr[0, 1]),
        }

    # Noms lisibles pour l'index
    label_map = {
        'lambda_0':      'lambda_0 (intercept)',
        **{f'lambda_{f}': f'lambda_{f}' for f in FACTOR_COLS},
    }

    fmb_df = pd.DataFrame(results).T.rename(index=label_map)
    print(f"  Fama-MacBeth : {T} périodes mensuelles — SE Newey-West ({n_lags} lags)")
    return fmb_df


# =============================================================================
# 5. VISUALISATIONS
# =============================================================================

def plot_betas_heatmap(
    betas_df: pd.DataFrame,
    max_tickers: int = 30,
    figsize: tuple = (14, 8),
) -> 'plt.Figure':
    """
    Heatmap des betas (Passe 1) — tickers × facteurs.
    Affiche au maximum `max_tickers` titres triés par beta Mkt-RF décroissant.
    """
    if not _HAS_PLOT:
        warnings.warn("matplotlib/seaborn manquants — graphique non disponible")
        return None

    df = betas_df[FACTOR_COLS].copy()
    df = df.sort_values('Mkt-RF', ascending=False).head(max_tickers)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        df,
        annot=True, fmt='.2f',
        cmap='RdYlGn', center=0,
        linewidths=0.4, linecolor='#cccccc',
        xticklabels=[FACTOR_LABELS.get(c, c) for c in df.columns],
        ax=ax,
    )
    ax.set_title(
        f'Passe 1 — Betas Fama-French 5 facteurs ({len(df)} titres)',
        fontsize=13, fontweight='bold', pad=12
    )
    ax.set_xlabel('Facteur')
    ax.set_ylabel('Titre')
    ax.tick_params(axis='x', rotation=25, labelsize=9)
    ax.tick_params(axis='y', labelsize=8)
    fig.tight_layout()
    return fig


def plot_lambdas_bar(
    lambdas_fmb_df:    pd.DataFrame,
    lambdas_single_df: pd.DataFrame | None = None,
    figsize: tuple = (12, 5),
) -> 'plt.Figure':
    """
    Barres horizontales des primes de risque λ (Fama-MacBeth, avec IC 95 %).
    Superpose optionnellement la coupe unique (Pass 2).
    """
    if not _HAS_PLOT:
        warnings.warn("matplotlib/seaborn manquants — graphique non disponible")
        return None

    # Filtrer l'intercept pour le graphique principal
    fmb = lambdas_fmb_df.loc[[f'lambda_{f}' for f in FACTOR_COLS]].copy()
    fmb.index = [FACTOR_LABELS.get(f, f) for f in FACTOR_COLS]

    colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in fmb['lambda']]
    xerr_lo = fmb['lambda'] - fmb['ci_lower']
    xerr_hi = fmb['ci_upper'] - fmb['lambda']

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(
        fmb.index, fmb['lambda'],
        xerr=[xerr_lo.values, xerr_hi.values],
        color=colors, alpha=0.85, edgecolor='black', linewidth=0.5,
        error_kw={'capsize': 4, 'elinewidth': 1.2, 'ecolor': '#555'},
    )

    # Superposition Pass 2
    if lambdas_single_df is not None:
        single = lambdas_single_df.loc[[f'lambda_{f}' for f in FACTOR_COLS]].copy()
        single.index = fmb.index
        ax.scatter(single['lambda'], range(len(single)),
                   marker='D', color='#2980b9', zorder=5, s=60, label='Pass 2 (coupe unique)')
        ax.legend(fontsize=9)

    # Annotations t-stats
    for i, (_, row) in enumerate(fmb.iterrows()):
        star = '***' if row['pvalue'] < 0.01 else '**' if row['pvalue'] < 0.05 else \
               '*' if row['pvalue'] < 0.10 else ''
        label = f"t={row['tstat']:.2f}{star}"
        ax.annotate(label, xy=(row['lambda'], i),
                    xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8, color='#333')

    ax.axvline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.6)
    ax.set_title(
        'Primes de risque λ — Fama-MacBeth (IC 95 %, SE Newey-West)',
        fontsize=12, fontweight='bold', pad=10
    )
    ax.set_xlabel('Prime mensuelle (décimal)')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    return fig


# =============================================================================
# 6. CONSTRUCTION DU PORTEFEUILLE
# =============================================================================

def _compute_predicted_returns(
    betas_df:      pd.DataFrame,
    lambdas_fmb:   pd.DataFrame,
) -> pd.Series:
    """
    Rendements prédits : μ_i = Σ_k β_{ik} · λ_k  (sans intercept λ_0).

    Returns
    -------
    pd.Series, index = tickers
    """
    lam_vals = pd.Series(
        {f: lambdas_fmb.loc[f'lambda_{f}', 'lambda'] for f in FACTOR_COLS}
    )
    mu = betas_df[FACTOR_COLS] @ lam_vals
    return mu.rename('predicted_return')


def _mv_optimize(
    mu:      np.ndarray,
    cov:     np.ndarray,
    gamma:   float = 2.0,
    min_w:   float = 0.01,
    max_w:   float = 0.10,
) -> np.ndarray:
    """
    Optimisation moyenne-variance :
        max  μ'w  −  (γ/2) w'Σw
        s.t. Σwᵢ = 1,  min_w ≤ wᵢ ≤ max_w

    Returns
    -------
    np.ndarray : poids optimaux (même longueur que mu)
    """
    n = len(mu)

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * (w @ cov @ w))

    def grad(w):
        return -(mu - gamma * cov @ w)

    w0          = np.full(n, 1.0 / n)
    bounds      = [(min_w, max_w)] * n
    constraints = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]

    res = minimize(
        neg_utility, w0,
        method='SLSQP', jac=grad,
        bounds=bounds, constraints=constraints,
        options={'maxiter': 2000, 'ftol': 1e-10},
    )

    if not res.success:
        warnings.warn(f"Optimisation MV non convergée : {res.message} — fallback sur poids égaux")
        mu_pos = np.maximum(mu, 0.0)
        if mu_pos.sum() < 1e-10:
            return w0
        return np.clip(mu_pos / mu_pos.sum(), min_w, max_w)

    return res.x


def _select_feasible_asset_subset(
    predicted_returns: pd.Series,
    min_w: float,
    max_w: float,
) -> pd.Index:
    """
    Sélectionne un sous-ensemble faisable sous contraintes min/max.

    Si trop d'actifs sont disponibles par rapport à min_w, on garde les meilleurs
    rendements prédits pour rester dans l'ensemble faisable.
    """
    mu = predicted_returns.dropna().sort_values(ascending=False)
    if mu.empty:
        raise ValueError("Aucun rendement prédit disponible pour l'optimisation.")

    n_min = int(np.ceil(1.0 / max_w))
    n_max = int(np.floor(1.0 / min_w))

    if n_max < n_min:
        raise ValueError(
            f"Contraintes incohérentes: min_w={min_w:.2%}, max_w={max_w:.2%}."
        )

    if len(mu) < n_min:
        raise ValueError(
            f"Actifs insuffisants pour respecter max_w={max_w:.2%}: "
            f"{len(mu)} dispo, minimum requis {n_min}."
        )

    return mu.head(min(len(mu), n_max)).index


def _prepare_ff5_estimation_inputs(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prépare les facteurs mensuels FF5 et les rendements mensuels en excès.
    """
    ff5 = fetch_ff5_factors(start_date=start_date, end_date=end_date)
    rf = ff5['RF']
    excess = compute_monthly_excess_returns(tickers, start_date, end_date, rf)
    return ff5, excess


def _generate_ff5_weights_from_history(
    excess_returns_hist: pd.DataFrame,
    ff5_factors_hist: pd.DataFrame,
    window_months: int = 60,
    gamma: float = 2.0,
    min_w: float = 0.01,
    max_w: float = 0.10,
    n_lags_nw: int = 4,
) -> tuple[dict[str, float], dict]:
    """
    Génère des poids FF5 à partir d'un historique déjà tronqué à la date t.

    Cette fonction est le coeur du mode point-in-time utilisé à la fois par le
    journal ponctuel et le backtest historique.
    """
    valid_cols = [
        c for c in excess_returns_hist.columns
        if excess_returns_hist[c].dropna().shape[0] >= window_months
    ]
    if not valid_cols:
        raise ValueError("Aucun titre avec données suffisantes pour la Passe 1.")

    excess_hist = excess_returns_hist[valid_cols].copy()

    betas_df, pass1_stats = run_pass1(excess_hist, ff5_factors_hist, window_months=window_months)
    if betas_df.empty:
        raise ValueError("Passe 1 vide: aucun beta estimable.")

    lambdas_fmb = run_fmb(excess_hist[betas_df.index], betas_df, n_lags=n_lags_nw)
    mu = _compute_predicted_returns(betas_df, lambdas_fmb).dropna()

    selected_assets = _select_feasible_asset_subset(mu, min_w=min_w, max_w=max_w)
    betas_sel = betas_df.loc[selected_assets]
    pass1_stats_sel = pass1_stats.loc[selected_assets]
    mu_sel = mu.loc[selected_assets]

    cov_data = excess_hist[selected_assets].tail(window_months).dropna(axis=1, thresh=window_months // 2)
    selected_assets = cov_data.columns
    betas_sel = betas_df.loc[selected_assets]
    pass1_stats_sel = pass1_stats.loc[selected_assets]
    mu_sel = mu.loc[selected_assets]
    cov_matrix = cov_data.cov().values
    cov_matrix = np.nan_to_num(cov_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-5

    w_opt = _mv_optimize(
        mu_sel.values,
        cov_matrix,
        gamma=gamma,
        min_w=min_w,
        max_w=max_w,
    )

    weights_dict = {t: float(w) for t, w in zip(selected_assets, w_opt)}
    total_w = sum(weights_dict.values())
    if total_w <= 0:
        raise ValueError("Somme des poids optimale non positive.")
    weights_dict = {k: v / total_w for k, v in weights_dict.items()}

    diagnostics = {
        'betas_df': betas_sel,
        'pass1_stats': pass1_stats_sel,
        'lambdas_fmb': lambdas_fmb,
        'predicted_returns': mu_sel,
        'n_assets': len(weights_dict),
        'n_assets_before_selection': len(mu),
        'gamma': gamma,
        'window_months': window_months,
        'selected_assets': list(selected_assets),
    }

    return weights_dict, diagnostics


def generate_ff5_weights(
    tickers:       list[str],
    rebalance_date,
    start_date:    str  = '2010-01-01',
    window_months: int  = 60,
    gamma:         float = 2.0,
    min_w:         float = 0.01,
    max_w:         float = 0.10,
) -> tuple[dict[str, float], dict]:
    """
    Pipeline complet FF5 → poids de portefeuille optimisés.

    Étapes :
      1. Télécharge facteurs FF5 + MOM
      2. Calcule rendements mensuels en excès
      3. Passe 1 (betas par OLS TS)
      4. Fama-MacBeth (lambdas avec SE NW)
      5. Rendements prédits μ_i = β_i · λ
      6. Optimisation MV avec bornes [min_w, max_w]

    Returns
    -------
    weights_dict : {ticker: weight}
    diagnostics  : dict (betas, lambdas, predicted_returns, n_assets, ...)
    """
    rebal_ts = pd.Timestamp(rebalance_date)

    # Fenêtre de données : window_months + 12 mois de marge pour retards
    data_start = (rebal_ts - pd.DateOffset(months=window_months + 12)).strftime('%Y-%m-%d')
    data_end   = (rebal_ts - pd.Timedelta(days=1)).strftime('%Y-%m-%d')   # lag-safe

    print(f"  FF5 données : [{data_start}  →  {data_end}]")

    # ── 1. Données mensuelles ────────────────────────────────────────────────
    print(f"  Téléchargement des prix ({len(tickers)} titres)...")
    ff5, excess = _prepare_ff5_estimation_inputs(tickers, start_date, data_end)
    valid_cols = [c for c in excess.columns if excess[c].dropna().shape[0] >= window_months]
    print(f"  Titres valides : {len(valid_cols)}/{len(tickers)}")

    # ── 2. Poids point-in-time ───────────────────────────────────────────────
    print("  Passe 1 — régressions TS...")
    print("  Fama-MacBeth — primes de risque...")
    print(f"  Optimisation MV (γ={gamma}, bornes [{min_w:.0%}, {max_w:.0%}])...")
    weights_dict, diagnostics = _generate_ff5_weights_from_history(
        excess_returns_hist=excess,
        ff5_factors_hist=ff5,
        window_months=window_months,
        gamma=gamma,
        min_w=min_w,
        max_w=max_w,
        n_lags_nw=4,
    )
    diagnostics['rebalance_date'] = rebal_ts

    w_arr = np.array(list(weights_dict.values()))
    print(f"  ✓ Portefeuille FF5 : {len(weights_dict)} actifs | "
          f"w min={w_arr.min():.2%}, max={w_arr.max():.2%}, Σ={w_arr.sum():.4f}")

    return weights_dict, diagnostics


# =============================================================================
# 7. JOURNAL DE REBALANCEMENT
# =============================================================================

def generate_ff5_journal(
    tickers:             list[str],
    rebalance_date,
    portfolio_value_cad: float = 45_000_000,
    prev_weights:        dict  | None = None,
    start_date:          str   = '2010-01-01',
    window_months:       int   = 60,
    gamma:               float = 2.0,
    min_w:               float = 0.01,
    max_w:               float = 0.10,
    usd_cad_rate:        float = 1.35,
    output_path:         str   = 'journal_ff5.csv',
    min_weight_delta:    float | None = None,
) -> pd.DataFrame:
    """
    Génère un journal de rebalancement FF5 (format standard du projet).

    Appelle generate_ff5_weights puis create_journal_from_weights.

    Returns
    -------
    pd.DataFrame : journal avec colonnes TICKER, WEIGHTDELTA, INVESTCAD, INVEST,
                   WEIGHTRB, VALUERCAD, VALUERB, FEES
    """
    from utils.journal_generation import create_journal_from_weights

    print("=" * 60)
    print("SLEEVE FF5 — Fama-French 5 facteurs (Mkt-RF, SMB, MOM, RMW, CMA)")
    print("=" * 60)

    weights_dict, diag = generate_ff5_weights(
        tickers       = tickers,
        rebalance_date= rebalance_date,
        start_date    = start_date,
        window_months = window_months,
        gamma         = gamma,
        min_w         = min_w,
        max_w         = max_w,
    )

    journal = create_journal_from_weights(
        tickers             = list(weights_dict.keys()),
        new_weights_dict    = weights_dict,
        rebalance_date      = rebalance_date,
        portfolio_value_cad = portfolio_value_cad,
        prev_weights        = prev_weights,
        usd_cad_rate        = usd_cad_rate,
        output_path         = output_path,
        strategy_name       = 'FF5 Fama-MacBeth',
        asset_class         = 'equity',
        min_weight_delta    = (0.0 if prev_weights is None and min_weight_delta is None else
                               (0.015 if min_weight_delta is None else float(min_weight_delta))),
    )

    return journal


# =============================================================================
# 8. BACKTEST HISTORIQUE
# =============================================================================

def run_ff5_backtest(
    tickers: list[str],
    start_date: str = '2010-01-01',
    end_date: str | None = None,
    window_months: int = 60,
    gamma: float = 2.0,
    min_w: float = 0.01,
    max_w: float = 0.10,
    n_lags_nw: int = 4,
    initial_portfolio_value_cad: float = 45_000_000,
    min_weight_delta: float = 0.0,
    verbose: bool = True,
) -> dict:
    """
    Backtest historique mensuel du sleeve FF5 en mode walk-forward.

    Logique temporelle :
    - à la fin du mois t, on estime les betas sur une fenêtre glissante terminant en t
    - on estime les lambdas FF5 avec uniquement l'historique disponible jusqu'à t
    - on construit les poids cibles à t
    - on détient le portefeuille sur le mois t+1

    Returns
    -------
    dict avec clés :
      monthly_returns, nav, weights_history, rebalance_history, trade_log,
      lambdas_history, predicted_returns_history
    """
    from utils.journal_generation import compute_trade_fee_cad

    if end_date is None:
        end_date = pd.Timestamp.today().strftime('%Y-%m-%d')

    if verbose:
        print("=" * 70)
        print("BACKTEST HISTORIQUE FF5 — WALK-FORWARD MENSUEL")
        print("=" * 70)
        print(f"Univers: {len(tickers)} titres")
        print(f"Période: {start_date} → {end_date}")
        print(f"Fenêtre Passe 1: {window_months} mois")
        print(f"Bornes poids: [{min_w:.0%}, {max_w:.0%}]")

    ff5, excess = _prepare_ff5_estimation_inputs(tickers, start_date, end_date)
    raw_returns = compute_monthly_returns(tickers, start_date, end_date)

    common_months = raw_returns.index.intersection(ff5.index).intersection(excess.index)
    common_months = common_months.sort_values()
    if len(common_months) < window_months + 1:
        raise ValueError(
            f"Historique insuffisant pour le backtest: {len(common_months)} mois communs."
        )

    ff5 = ff5.loc[common_months]
    excess = excess.loc[common_months]
    raw_returns = raw_returns.loc[common_months]

    current_nav = float(initial_portfolio_value_cad)
    current_weights = pd.Series(dtype=float)

    nav_records = []
    return_records = []
    rebalance_records = []
    trade_records = []
    weight_records = []
    lambda_records = []
    predicted_records = []

    for i, as_of_date in enumerate(common_months[:-1]):
        next_date = common_months[i + 1]
        hist_excess = excess.loc[:as_of_date]
        hist_ff5 = ff5.loc[:as_of_date]

        try:
            weights_dict, diag = _generate_ff5_weights_from_history(
                excess_returns_hist=hist_excess,
                ff5_factors_hist=hist_ff5,
                window_months=window_months,
                gamma=gamma,
                min_w=min_w,
                max_w=max_w,
                n_lags_nw=n_lags_nw,
            )
        except Exception as exc:
            if verbose:
                print(f"  [{as_of_date.date()}] Skip: {exc}")
            # Pas encore investi → rien à faire
            if current_weights.empty:
                continue
            # Déjà investi → garder les poids actuels et appliquer les rendements
            next_ret = raw_returns.loc[next_date].reindex(current_weights.index).fillna(0.0)
            asset_end_values = current_nav * current_weights * (1.0 + next_ret)
            end_nav = float(asset_end_values.sum())
            net_port_ret = (end_nav / current_nav - 1.0) if current_nav > 0 else np.nan
            return_records.append({'date': next_date, 'return': net_port_ret, 'gross_return': net_port_ret})
            nav_records.append({'date': next_date, 'nav': end_nav})
            current_nav = end_nav
            current_weights = (asset_end_values / end_nav) if end_nav > 0 else current_weights * 0.0
            current_weights = current_weights[current_weights > 1e-12].sort_index()
            continue

        target_weights = pd.Series(weights_dict, dtype=float).sort_index()
        all_assets = current_weights.index.union(target_weights.index)
        prev_weights = current_weights.reindex(all_assets, fill_value=0.0)
        exec_weights = target_weights.reindex(all_assets, fill_value=0.0)

        if min_weight_delta > 0:
            small_moves = (exec_weights - prev_weights).abs() < float(min_weight_delta)
            exec_weights.loc[small_moves] = prev_weights.loc[small_moves]
            if exec_weights.sum() > 0:
                exec_weights = exec_weights / exec_weights.sum()

        weight_delta = exec_weights - prev_weights

        total_fees = 0.0
        for ticker, delta in weight_delta.items():
            if abs(delta) <= 1e-12:
                continue
            invest_cad = float(current_nav * delta)
            fee = float(compute_trade_fee_cad(invest_cad, asset_class='equity'))
            total_fees += fee
            trade_records.append({
                'rebalance_date': as_of_date,
                'ticker': ticker,
                'weight_prev': float(prev_weights.get(ticker, 0.0)),
                'weight_new': float(exec_weights.get(ticker, 0.0)),
                'weight_delta': float(delta),
                'invest_cad': invest_cad,
                'fee_cad': fee,
            })

        nav_after_fees = max(current_nav - total_fees, 0.0)
        next_ret = raw_returns.loc[next_date].reindex(exec_weights.index).fillna(0.0)
        asset_end_values = nav_after_fees * exec_weights * (1.0 + next_ret)
        end_nav = float(asset_end_values.sum())

        gross_port_ret = float((exec_weights * next_ret).sum())
        net_port_ret = (end_nav / current_nav - 1.0) if current_nav > 0 else np.nan
        end_weights = asset_end_values / end_nav if end_nav > 0 else exec_weights * 0.0

        rebalance_records.append({
            'rebalance_date': as_of_date,
            'holding_end_date': next_date,
            'nav_start': float(current_nav),
            'fees_cad': total_fees,
            'fees_pct_nav': (total_fees / current_nav) if current_nav > 0 else np.nan,
            'gross_return_next': gross_port_ret,
            'net_return_next': net_port_ret,
            'nav_end': end_nav,
            'n_assets': int((exec_weights > 0).sum()),
            'turnover': float(weight_delta.abs().sum()),
            'lambda_Mkt-RF': float(diag['lambdas_fmb'].loc['lambda_Mkt-RF', 'lambda']),
            'lambda_SMB': float(diag['lambdas_fmb'].loc['lambda_SMB', 'lambda']),
            'lambda_MOM': float(diag['lambdas_fmb'].loc['lambda_MOM', 'lambda']),
            'lambda_RMW': float(diag['lambdas_fmb'].loc['lambda_RMW', 'lambda']),
            'lambda_CMA': float(diag['lambdas_fmb'].loc['lambda_CMA', 'lambda']),
        })

        return_records.append({
            'date': next_date,
            'return': net_port_ret,
            'gross_return': gross_port_ret,
        })
        nav_records.append({'date': next_date, 'nav': end_nav})

        for ticker, weight in exec_weights[exec_weights > 0].items():
            weight_records.append({
                'rebalance_date': as_of_date,
                'holding_end_date': next_date,
                'ticker': ticker,
                'weight': float(weight),
            })

        lambda_row = {'rebalance_date': as_of_date}
        for factor in FACTOR_COLS:
            lambda_row[f'lambda_{factor}'] = float(diag['lambdas_fmb'].loc[f'lambda_{factor}', 'lambda'])
        lambda_records.append(lambda_row)

        for ticker, mu_i in diag['predicted_returns'].items():
            predicted_records.append({
                'rebalance_date': as_of_date,
                'ticker': ticker,
                'predicted_return': float(mu_i),
            })

        current_nav = end_nav
        current_weights = end_weights[end_weights > 1e-12].sort_index()

        if verbose and ((len(rebalance_records) == 1) or (len(rebalance_records) % 12 == 0)):
            print(
                f"  [{as_of_date.date()} → {next_date.date()}] "
                f"n={int((exec_weights > 0).sum())} | "
                f"ret net={net_port_ret:.2%} | nav={end_nav:,.0f} CAD"
            )

    if not return_records:
        raise ValueError("Aucune période backtestée. Vérifiez la fenêtre d'estimation et les données.")

    returns_df = pd.DataFrame(return_records).set_index('date').sort_index()
    nav_df = pd.DataFrame(nav_records).set_index('date').sort_index()
    rebalance_df = pd.DataFrame(rebalance_records).sort_values('rebalance_date').reset_index(drop=True)
    trades_df = pd.DataFrame(trade_records).sort_values(['rebalance_date', 'ticker']).reset_index(drop=True)
    weights_df = pd.DataFrame(weight_records).sort_values(['rebalance_date', 'ticker']).reset_index(drop=True)
    lambdas_df = pd.DataFrame(lambda_records).set_index('rebalance_date').sort_index()
    predicted_df = pd.DataFrame(predicted_records).sort_values(['rebalance_date', 'ticker']).reset_index(drop=True)

    cumulative_return = nav_df['nav'].iloc[-1] / float(initial_portfolio_value_cad) - 1.0
    avg_turnover = float(rebalance_df['turnover'].mean()) if not rebalance_df.empty else np.nan
    total_fees = float(rebalance_df['fees_cad'].sum()) if not rebalance_df.empty else 0.0

    if verbose:
        print()
        print("=" * 70)
        print("RÉSUMÉ BACKTEST FF5")
        print("=" * 70)
        print(f"Périodes backtestées : {len(returns_df)} mois")
        print(f"Rendement cumulé     : {cumulative_return:.2%}")
        print(f"Valeur finale        : {nav_df['nav'].iloc[-1]:,.0f} CAD")
        print(f"Frais totaux         : {total_fees:,.0f} CAD")
        print(f"Turnover moyen       : {avg_turnover:.2%}")

    return {
        'monthly_returns': returns_df,
        'nav': nav_df,
        'weights_history': weights_df,
        'rebalance_history': rebalance_df,
        'trade_log': trades_df,
        'lambdas_history': lambdas_df,
        'predicted_returns_history': predicted_df,
        'ff5_factors': ff5,
        'monthly_excess_returns': excess,
        'monthly_raw_returns': raw_returns,
    }


# =============================================================================
# 9. ANALYSE COMPLÈTE (point d'entrée notebook)
# =============================================================================

def run_ff5_analysis(
    tickers:       list[str],
    rebalance_date,
    start_date:    str  = '2010-01-01',
    window_months: int  = 60,
    gamma:         float = 2.0,
    min_w:         float = 0.01,
    max_w:         float = 0.10,
    n_lags_nw:     int  = 4,
    verbose:       bool = True,
    show_plots:    bool = True,
) -> dict:
    """
    Analyse FF5 complète : Passe 1, Passe 2 (coupe unique), Fama-MacBeth.

    Parameters
    ----------
    tickers       : univers d'actifs
    rebalance_date: date de rebalancement
    start_date    : début de l'historique
    window_months : fenêtre Passe 1 (en mois)
    gamma         : aversion au risque pour l'optimisation MV
    min_w / max_w : bornes individuelles des poids
    n_lags_nw     : lags Newey-West
    verbose       : affiche le détail
    show_plots    : affiche les figures inline (Jupyter)

    Returns
    -------
    dict avec clés :
        ff5_factors, excess_returns,
        betas_df, pass1_stats,
        lambdas_single_df, lambdas_fmb_df,
        predicted_returns,
        fig_heatmap, fig_lambdas
    """
    rebal_ts = pd.Timestamp(rebalance_date)
    data_end = (rebal_ts - pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    print("=" * 70)
    print("ANALYSE FAMA-FRENCH 5 FACTEURS — DEUX PASSES (FAMA-MACBETH)")
    print("=" * 70)

    # ── Données ───────────────────────────────────────────────────────────────
    if verbose:
        print(f"\n[1/5] Téléchargement des facteurs FF + MOM ({start_date} → {data_end})...")
    ff5 = fetch_ff5_factors(start_date=start_date, end_date=data_end)
    rf  = ff5['RF']

    if verbose:
        print(f"  {len(ff5)} mois de facteurs disponibles")
        print(f"\n[2/5] Rendements mensuels ({len(tickers)} titres)...")
    excess = compute_monthly_excess_returns(tickers, start_date, data_end, rf)

    valid_cols = [c for c in excess.columns
                  if excess[c].dropna().shape[0] >= window_months]
    excess = excess[valid_cols]
    if verbose:
        print(f"  {len(valid_cols)}/{len(tickers)} titres avec ≥ {window_months} mois de données")

    # ── Passe 1 ───────────────────────────────────────────────────────────────
    if verbose:
        print(f"\n[3/5] Passe 1 — régressions TS ({window_months} mois)...")
    betas_df, pass1_stats = run_pass1(excess, ff5, window_months=window_months)

    # ── Passe 2 coupe unique ──────────────────────────────────────────────────
    if verbose:
        print(f"\n[4/5] Passe 2 — coupe transversale unique...")
    avg_excess = excess[betas_df.index].tail(window_months).mean()
    try:
        lambdas_single = run_pass2_single(betas_df, avg_excess)
    except Exception as e:
        warnings.warn(f"Passe 2 coupe unique échouée : {e}")
        lambdas_single = None

    # ── Fama-MacBeth ──────────────────────────────────────────────────────────
    if verbose:
        print(f"\n[5/5] Fama-MacBeth (NW {n_lags_nw} lags)...")
    lambdas_fmb = run_fmb(excess, betas_df, n_lags=n_lags_nw)

    # ── Rendements prédits ────────────────────────────────────────────────────
    predicted_returns = _compute_predicted_returns(betas_df, lambdas_fmb)

    # ── Résumé console ────────────────────────────────────────────────────────
    if verbose:
        print("\n" + "─" * 70)
        print("PRIMES DE RISQUE — Fama-MacBeth (Newey-West)")
        print("─" * 70)
        for idx, row in lambdas_fmb.iterrows():
            if 'lambda_0' in idx:
                continue
            star = '***' if row['pvalue'] < 0.01 else '**' if row['pvalue'] < 0.05 \
                   else '*' if row['pvalue'] < 0.10 else '   '
            sig  = 'SIGNIFICATIF' if row['pvalue'] < 0.05 else ''
            print(f"  {idx:30s}: λ={row['lambda']:+.4f}  "
                  f"t={row['tstat']:+.2f}{star}  p={row['pvalue']:.3f}  {sig}")
        print("─" * 70)
        if lambdas_single is not None:
            print("\nPrimes de risque — Coupe unique (OLS)")
            for idx, row in lambdas_single.iterrows():
                if 'lambda_0' in idx:
                    continue
                print(f"  {idx:30s}: λ={row['lambda']:+.4f}  "
                      f"t={row['tstat']:+.2f}  p={row['pvalue']:.3f}")

    # ── Figures ───────────────────────────────────────────────────────────────
    fig_heatmap = plot_betas_heatmap(betas_df)
    fig_lambdas = plot_lambdas_bar(lambdas_fmb, lambdas_single_df=lambdas_single)

    if show_plots and _HAS_PLOT:
        plt.show()

    return {
        'ff5_factors':        ff5,
        'excess_returns':     excess,
        'betas_df':           betas_df,
        'pass1_stats':        pass1_stats,
        'lambdas_single_df':  lambdas_single,
        'lambdas_fmb_df':     lambdas_fmb,
        'predicted_returns':  predicted_returns,
        'fig_heatmap':        fig_heatmap,
        'fig_lambdas':        fig_lambdas,
    }
