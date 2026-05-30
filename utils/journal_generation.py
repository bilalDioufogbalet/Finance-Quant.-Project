"""
utils/journal_generation.py — Journal de rebalancement et calcul de frais.

Fonctions :
- compute_trade_fee_cad       : frais de transaction par type d'actif
- generate_factor_portfolio_journal : journal pour un portefeuille factoriel
- create_journal_from_weights : journal à partir d'un dict de poids externes
"""

import numpy as np
import pandas as pd

from utils import config
from utils.data import (
    get_lagged_adj_close,
    get_lagged_returns,
    compute_stock_characteristics,
    compute_excess_market_return,
)


# =============================================================================
# Frais de transaction par classe d'actif
# Actions (equity): 0.25% variable + 1000 CAD fixe par transaction
# Obligations (bond): 0.09% variable + 1000 CAD fixe par transaction
# =============================================================================
VARIABLE_RATES = {"equity": 0.0025, "bond": 0.0009}
FIXED_FEE_CAD = 1_000.0


def compute_trade_fee_cad(invest_cad, asset_class="equity", eps=1e-2):
    """
    Calcule les frais de transaction pour un trade donné.

    Parameters
    ----------
    invest_cad : float
        Montant transigé en CAD (valeur absolue utilisée).
    asset_class : str
        "equity" ou "bond".
    eps : float
        Seuil minimal pour considérer qu'il y a une transaction.

    Returns
    -------
    float
        Frais en CAD (0 si pas de transaction).
    """
    if abs(invest_cad) < eps:
        return 0.0
    rate = VARIABLE_RATES.get(asset_class, VARIABLE_RATES["equity"])
    return abs(invest_cad) * rate + FIXED_FEE_CAD


def generate_factor_portfolio_journal(tickers, target_factor='market', rebalance_date=None,
                                     portfolio_value_cad=20_000_000, prev_weights=None,
                                     market_ticker="^GSPC", window=252,
                                     output_path="factor_portfolio.csv", usd_cad_rate=1.35):
    """
    Génère un journal de rebalancement pour s'exposer à UN facteur et neutraliser tous les autres.
    Utilise une standardisation CROSS-SECTIONNELLE des caractéristiques.

    Paramètres
    ----------
    tickers : list of str
        Liste des titres du portefeuille
    target_factor : str
        Facteur cible : 'market', 'size', 'momentum', 'st_reversal', 'lt_reversal'
    rebalance_date : str or datetime, optional
        Date du rebalancement. Si None, utilise la date la plus récente disponible.
    portfolio_value_cad : float
        Valeur totale du portefeuille en CAD (default: 20M)
    prev_weights : dict or None
        Poids précédents {ticker: weight}. Si None, suppose égal-pondéré
    market_ticker : str
        Proxy du marché (default: "^GSPC")
    window : int
        Fenêtre pour la régression (default: 252)
    output_path : str
        Chemin du fichier CSV de sortie
    usd_cad_rate : float
        Taux de change USD/CAD (default: 1.35)

    Retour
    ------
    pd.DataFrame
        Journal de rebalancement avec colonnes :
        TICKER, WEIGHTDELTA, INVESTCAD, INVEST, WEIGHTRB, VALUERCAD, VALUERB, FEES
    """
    from sklearn.linear_model import LinearRegression
    from scipy.optimize import minimize

    # =============================================================================
    # SEUIL DE REBALANCEMENT
    # En dessous de 1.5% de variation de poids, la transaction est annulée.
    # Justification : le frais fixe de 1 000 CAD représente plus de 0.5% du
    # montant transigé pour tout delta inférieur à 1.5% (portefeuille 20M CAD).
    # Approche : threshold-based rebalancing (standard industrie)
    # =============================================================================
    MIN_WEIGHT_DELTA = 0.015

    factor_map = {
        'market': 0,
        'size': 1,
        'momentum': 2,
        'st_reversal': 3,
        'lt_reversal': 4
    }

    factor_names = ['market', 'size', 'momentum', 'st_reversal', 'lt_reversal']

    if target_factor not in factor_map:
        raise ValueError(f"target_factor doit être dans {list(factor_map.keys())}")

    target_idx = factor_map[target_factor]

    print(f"Génération du journal - EXPOSITION: {target_factor.upper()}")
    print("="*60)

    if rebalance_date is None:
        print("Recherche de la date la plus récente disponible...")
        temp_data = get_lagged_adj_close(tickers[0], start_date=(config.get_today() - pd.Timedelta(days=30)).strftime('%Y-%m-%d'))
        rebal_date = temp_data.index.get_level_values('date').max()
        print(f"Date la plus récente trouvée: {rebal_date.strftime('%Y-%m-%d')}")
    else:
        rebal_date = pd.Timestamp(rebalance_date)
        print(f"Date de rebalancement: {rebal_date.strftime('%Y-%m-%d')}")

    lookback_days = 1200
    start_date    = (rebal_date - pd.Timedelta(days=lookback_days)).strftime('%Y-%m-%d')

    if prev_weights is None:
        prev_weights = {ticker: 1.0/len(tickers) for ticker in tickers}

    print(f"Step 1/5: Récupération des données depuis {start_date}...")
    returns         = get_lagged_returns(tickers, start_date, rebal_date.strftime('%Y-%m-%d'))
    characteristics = compute_stock_characteristics(tickers, start_date, rebal_date.strftime('%Y-%m-%d'))
    market_excess   = compute_excess_market_return(market_ticker, start_date, rebal_date.strftime('%Y-%m-%d'))
    prices          = get_lagged_adj_close(tickers, start_date, rebal_date.strftime('%Y-%m-%d'))

    print("Step 2/5: Standardisation CROSS-SECTIONNELLE des caractéristiques...")
    for char_col in ['size_proxy', 'mom_signal', 'st_rev_signal', 'lt_rev_signal']:
        characteristics[char_col + '_zscore'] = characteristics.groupby(level='date')[char_col].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0.0
        )

    print("Step 3/5: Calcul des betas pour chaque titre...")
    factor_loadings = {}

    for ticker in tickers:
        try:
            ret   = returns.xs(ticker, level='ticker')['lagged_return']
            chars = characteristics.xs(ticker, level='ticker')

            aligned = pd.DataFrame({
                'stock_return':  ret,
                'market_excess': market_excess['excess_return'],
                'size':          chars['size_proxy_zscore'],
                'mom':           chars['mom_signal_zscore'],
                'st_rev':        chars['st_rev_signal_zscore'],
                'lt_rev':        chars['lt_rev_signal_zscore']
            }).dropna()

            if len(aligned) < window:
                print(f"  ⚠ {ticker} - seulement {len(aligned)} observations valides (besoin de {window})")
                continue

            train = aligned.iloc[-window:]
            X     = train[['market_excess', 'size', 'mom', 'st_rev', 'lt_rev']].values
            y     = train['stock_return'].values

            reg = LinearRegression()
            reg.fit(X, y)

            factor_loadings[ticker] = {
                'beta_market':  reg.coef_[0],
                'beta_size':    reg.coef_[1],
                'beta_mom':     reg.coef_[2],
                'beta_st_rev':  reg.coef_[3],
                'beta_lt_rev':  reg.coef_[4],
                'alpha':        reg.intercept_
            }
            print(f"  ✓ {ticker}: β_mkt={reg.coef_[0]:.3f}, β_size={reg.coef_[1]:.3f}, β_mom={reg.coef_[2]:.3f}")
        except Exception as e:
            print(f"  ⚠ {ticker} - Erreur: {str(e)}")
            continue

    print(f"Step 4/5: Optimisation des poids (exposition à {target_factor.upper()})...")
    valid_tickers = list(factor_loadings.keys())
    n_stocks      = len(valid_tickers)

    if n_stocks == 0:
        raise ValueError("Aucun titre avec données suffisantes")

    print(f"  Titres valides: {n_stocks}/{len(tickers)}")

    beta_matrix = np.array([
        [factor_loadings[t]['beta_market'],
         factor_loadings[t]['beta_size'],
         factor_loadings[t]['beta_mom'],
         factor_loadings[t]['beta_st_rev'],
         factor_loadings[t]['beta_lt_rev']]
        for t in valid_tickers
    ])

    target_col = beta_matrix[:, target_idx]
    print(f"  Beta {target_factor} range: [{target_col.min():.4f}, {target_col.max():.4f}]")

    if target_col.max() - target_col.min() < 0.01:
        print(f"  ⚠ ATTENTION: Très faible variation des betas {target_factor}")
        print(f"  ⚠ Ce facteur est peu significatif pour un rebalancement fréquent")
        print(f"  ⚠ Considérez un rebalancement mensuel pour momentum/size/reversals")

    # Objectif SLSQP : minimiser la somme des betas au carré de tous les facteurs NON cibles.
    # Cela neutralise les expositions parasites tout en gardant le beta cible = 1.
    def objective(w):
        port_betas  = w @ beta_matrix           # poids × matrice de betas → betas du portefeuille
        squared_sum = 0.0
        for i in range(5):
            if i != target_idx:                 # ignorer le facteur cible
                squared_sum += port_betas[i]**2
        return squared_sum

    # Contrainte 1 : poids somment à 1 (portefeuille long-only investi à 100%)
    def constraint_sum_to_one(w):
        return np.sum(w) - 1.0

    # Contrainte 2 : exposition unitaire au facteur cible (beta = 1.0)
    def constraint_target_factor(w):
        return w @ beta_matrix[:, target_idx] - 1.0

    w0          = np.ones(n_stocks) / n_stocks
    bounds      = [(0.0, 1.0) for _ in range(n_stocks)]
    constraints = [
        {'type': 'eq', 'fun': constraint_sum_to_one},
        {'type': 'eq', 'fun': constraint_target_factor}
    ]

    print(f"  Exécution de l'optimisation (cible: β_{target_factor} = 1.0)...")
    result = minimize(
        objective, w0, method='SLSQP',
        bounds=bounds, constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-9}
    )

    if not result.success:
        print(f"  ⚠ Optimisation n'a pas convergé: {result.message}")

    new_weights      = result.x
    new_weights_dict = {valid_tickers[i]: new_weights[i] for i in range(n_stocks)}
    final_betas      = new_weights @ beta_matrix

    print(f"  Portfolio betas (optimisés):")
    for i, fname in enumerate(factor_names):
        is_target  = (i == target_idx)
        marker     = "<- TARGET" if is_target else ""
        target_val = "1.0000" if is_target else "0.0000"
        status     = "OK" if (is_target and abs(final_betas[i] - 1.0) < 0.1) or \
                            (not is_target and abs(final_betas[i]) < 0.1) else "!!"
        print(f"    [{status}] β_{fname:12s} = {final_betas[i]:7.4f} (cible: {target_val}) {marker}")

    print("Step 5/5: Calcul des transactions nécessaires...")

    journal_rows = []
    n_skipped    = 0

    for ticker in valid_tickers:
        w_prev       = prev_weights.get(ticker, 0.0)
        w_new        = new_weights_dict.get(ticker, 0.0)
        weight_delta = w_new - w_prev

        try:
            price_t1 = prices.xs(ticker, level='ticker')['adj_close']
            price_t1 = price_t1[price_t1.index <= rebal_date].iloc[-1]
        except Exception:
            print(f"  ⚠ {ticker} - Prix non disponible")
            continue

        # =====================================================
        # SEUIL DE REBALANCEMENT — 1.5%
        # Si le delta est trop faible, on annule la transaction
        # et on conserve le poids précédent
        # =====================================================
        if abs(weight_delta) < MIN_WEIGHT_DELTA:
            w_new           = w_prev
            weight_delta    = 0.0
            invest_cad      = 0.0
            shares_to_trade = 0.0
            shares_after    = w_prev * portfolio_value_cad / usd_cad_rate / price_t1
            fees            = 0.0
            n_skipped      += 1
        else:
            value_prev_cad  = w_prev * portfolio_value_cad
            value_new_cad   = w_new  * portfolio_value_cad
            invest_cad      = value_new_cad - value_prev_cad
            invest_usd      = invest_cad / usd_cad_rate
            value_new_usd   = value_new_cad / usd_cad_rate
            shares_to_trade = invest_usd / price_t1
            shares_after    = value_new_usd / price_t1
            fees            = compute_trade_fee_cad(invest_cad, asset_class='equity')

        value_new_cad = w_new * portfolio_value_cad

        journal_rows.append({
            'TICKER':      ticker,
            'WEIGHTDELTA': weight_delta,
            'INVESTCAD':   invest_cad,
            'INVEST':      shares_to_trade,
            'WEIGHTRB':    w_new,
            'VALUERCAD':   value_new_cad,
            'VALUERB':     shares_after,
            'FEES':        fees
        })

    print(f"  Transactions exécutées : {len(journal_rows) - n_skipped}")
    print(f"  Transactions annulées  : {n_skipped} (delta < {MIN_WEIGHT_DELTA:.1%})")

    journal_df = pd.DataFrame(journal_rows)

    summary = pd.DataFrame([{
        'TICKER':      'TOTAL',
        'WEIGHTDELTA': journal_df['WEIGHTDELTA'].sum(),
        'INVESTCAD':   journal_df['INVESTCAD'].sum(),
        'INVEST':      journal_df['INVEST'].sum(),
        'WEIGHTRB':    journal_df['WEIGHTRB'].sum(),
        'VALUERCAD':   journal_df['VALUERCAD'].sum(),
        'VALUERB':     journal_df['VALUERB'].sum(),
        'FEES':        journal_df['FEES'].sum()
    }])

    journal_df = pd.concat([journal_df, summary], ignore_index=True)

    journal_df[[
        'TICKER', 'WEIGHTDELTA', 'INVESTCAD', 'INVEST',
        'WEIGHTRB', 'VALUERCAD', 'VALUERB', 'FEES'
    ]].to_csv(output_path, index=False)

    print("="*60)
    print(f"✓ {output_path} | {target_factor.upper()} | β={final_betas[target_idx]:.4f}")
    print(f"  Frais totaux : ${journal_df[journal_df['TICKER']=='TOTAL']['FEES'].values[0]:,.0f} CAD")

    if target_factor in ['momentum', 'size', 'st_reversal', 'lt_reversal']:
        print(f"  Note: le facteur {target_factor.upper()} fonctionne mieux en rebalancement MENSUEL")

    print("="*60)

    return journal_df


def create_journal_from_weights(tickers, new_weights_dict, rebalance_date=None,
                               portfolio_value_cad=40_000_000, prev_weights=None,
                               usd_cad_rate=1.35, output_path="journal_clustering.csv",
                               strategy_name="Hierarchical Clustering",
                               asset_class="equity",
                               min_weight_delta=0.015):
    """
    Crée un journal de rebalancement à partir d'un dictionnaire de poids.
    Utile pour intégrer des stratégies externes (clustering, ML, etc.)

    Parameters
    ----------
    tickers : list of str
        Liste des titres
    new_weights_dict : dict
        Poids cibles {ticker: weight}. Doit sommer à 1.0
    rebalance_date : str or datetime, optional
        Date du rebalancement (default: latest)
    portfolio_value_cad : float
        Valeur du portefeuille en CAD (default: 40M)
    prev_weights : dict or None
        Poids précédents {ticker: weight}
    usd_cad_rate : float
        Taux USD/CAD
    output_path : str
        Fichier CSV de sortie
    strategy_name : str
        Nom de la stratégie (pour affichage)
    asset_class : str
        "equity" ou "bond" - détermine les frais de transaction

    Returns
    -------
    pd.DataFrame
        Journal avec colonnes: TICKER, WEIGHTDELTA, INVESTCAD, INVEST, WEIGHTRB, VALUERCAD, VALUERB, FEES
    """
    # =============================================================================
    # SEUIL DE REBALANCEMENT
    # En dessous de 1.5% de variation de poids, la transaction est annulée.
    # Justification : le frais fixe de 1 000 CAD représente plus de 0.5% du
    # montant transigé pour tout delta inférieur à 1.5% (portefeuille 20-40M CAD).
    # Approche : threshold-based rebalancing (standard industrie)
    # =============================================================================
    MIN_WEIGHT_DELTA = float(min_weight_delta)

    print(f"Création du journal - {strategy_name.upper()}")
    print("="*60)

    if rebalance_date is None:
        temp_data  = get_lagged_adj_close(tickers[0], start_date=(config.get_today() - pd.Timedelta(days=30)).strftime('%Y-%m-%d'))
        rebal_date = temp_data.index.get_level_values('date').max()
    else:
        rebal_date = pd.Timestamp(rebalance_date)
    print(f"Date: {rebal_date.strftime('%Y-%m-%d')}")

    if prev_weights is None:
        prev_weights = {ticker: 0.0 for ticker in tickers}

    total_weight = sum(new_weights_dict.values())
    if abs(total_weight - 1.0) > 0.01:
        print(f"  ⚠ Poids somment à {total_weight:.4f}, normalisation...")
        new_weights_dict = {k: v/total_weight for k, v in new_weights_dict.items()}

    start_date = (rebal_date - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
    prices     = get_lagged_adj_close(tickers, start_date, rebal_date.strftime('%Y-%m-%d'))

    journal_rows = []
    n_skipped    = 0

    for ticker in tickers:
        w_prev       = prev_weights.get(ticker, 0.0)
        w_new        = new_weights_dict.get(ticker, 0.0)
        weight_delta = w_new - w_prev

        try:
            price_t1 = prices.xs(ticker, level='ticker')['adj_close']
            price_t1 = price_t1[price_t1.index <= rebal_date].iloc[-1]
        except Exception:
            print(f"  ⚠ {ticker} - Prix non disponible")
            continue

        # =====================================================
        # SEUIL DE REBALANCEMENT — 1.5%
        # Si le delta est trop faible, on annule la transaction
        # et on conserve le poids précédent
        # =====================================================
        if abs(weight_delta) < MIN_WEIGHT_DELTA:
            w_new           = w_prev
            weight_delta    = 0.0
            invest_cad      = 0.0
            shares_to_trade = 0.0
            shares_after    = w_prev * portfolio_value_cad / usd_cad_rate / price_t1
            fees            = 0.0
            n_skipped      += 1
        else:
            value_prev_cad  = w_prev * portfolio_value_cad
            value_new_cad   = w_new  * portfolio_value_cad
            invest_cad      = value_new_cad - value_prev_cad
            invest_usd      = invest_cad / usd_cad_rate
            value_new_usd   = value_new_cad / usd_cad_rate
            shares_to_trade = invest_usd / price_t1
            shares_after    = value_new_usd / price_t1
            fees            = compute_trade_fee_cad(invest_cad, asset_class=asset_class)

        value_new_cad = w_new * portfolio_value_cad

        journal_rows.append({
            'TICKER':      ticker,
            'WEIGHTDELTA': weight_delta,
            'INVESTCAD':   invest_cad,
            'INVEST':      shares_to_trade,
            'WEIGHTRB':    w_new,
            'VALUERCAD':   value_new_cad,
            'VALUERB':     shares_after,
            'FEES':        fees
        })

    print(f"  Transactions exécutées : {len(journal_rows) - n_skipped}")
    print(f"  Transactions annulées  : {n_skipped} (delta < {MIN_WEIGHT_DELTA:.1%})")

    journal_df = pd.DataFrame(journal_rows)

    summary = pd.DataFrame([{
        'TICKER':      'TOTAL',
        'WEIGHTDELTA': journal_df['WEIGHTDELTA'].sum(),
        'INVESTCAD':   journal_df['INVESTCAD'].sum(),
        'INVEST':      journal_df['INVEST'].sum(),
        'WEIGHTRB':    journal_df['WEIGHTRB'].sum(),
        'VALUERCAD':   journal_df['VALUERCAD'].sum(),
        'VALUERB':     journal_df['VALUERB'].sum(),
        'FEES':        journal_df['FEES'].sum()
    }])

    journal_df = pd.concat([journal_df, summary], ignore_index=True)

    journal_df[[
        'TICKER', 'WEIGHTDELTA', 'INVESTCAD', 'INVEST',
        'WEIGHTRB', 'VALUERCAD', 'VALUERB', 'FEES'
    ]].to_csv(output_path, index=False)

    total_fees = journal_df[journal_df['TICKER'] == 'TOTAL']['FEES'].values[0]
    print(f"✓ {output_path} | {asset_class} | frais: ${total_fees:,.0f} CAD")
    print("="*60)

    return journal_df
