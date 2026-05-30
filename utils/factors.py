"""
utils/factors.py — Construction et combinaison des portefeuilles multi-facteurs.

Expose deux points d'entrée principaux appelés par le notebook :
- generate_combined_factor_portfolios : construit un journal par facteur (market,
  momentum, size, reversals) et les combine en un seul journal CSV.
- generate_full_portfolio : assemble le portefeuille final en pondérant le sleeve
  factoriel, le sleeve obligataire et le sleeve LSTM clustering.
- enforce_total_weight_bounds : projection des poids bruts sur le simplexe borné
  (1% ≤ w_i ≤ 10%, somme = 1) via bissection.
"""

import pandas as pd
import numpy as np

from utils.journal_generation import generate_factor_portfolio_journal, create_journal_from_weights


def generate_combined_factor_portfolios(tickers, factors=['market', 'momentum', 'size'],
                                       rebalance_date=None, portfolio_value_cad=20_000_000,
                                       prev_weights=None, market_ticker="^GSPC", 
                                       window=252, usd_cad_rate=1.35,
                                       output_dir="."):
    """
    Génère des portefeuilles pour plusieurs facteurs et combine les rebalancements.
    
    Parameters
    ----------
    tickers : list of str
        Liste des titres
    factors : list of str
        Liste des facteurs: 'market', 'size', 'momentum', 'st_reversal', 'lt_reversal'
    rebalance_date : str or datetime, optional
        Date du rebalancement
    portfolio_value_cad : float
        Valeur du portefeuille en CAD pour CHAQUE facteur
    prev_weights : dict or None
        Poids précédents (même pour tous les facteurs)
    market_ticker : str
        Proxy du marché
    window : int
        Fenêtre de régression
    usd_cad_rate : float
        Taux USD/CAD
    output_dir : str
        Dossier pour sauvegarder les CSV
    
    Returns
    -------
    dict
        Dictionnaire avec:
        - 'individual': {factor: journal_df} pour chaque facteur
        - 'combined': journal_df combiné
    """
    import os
    
    print("="*80)
    print("GÉNÉRATION DES PORTEFEUILLES MULTI-FACTEURS")
    print("="*80)
    print(f"Facteurs: {factors}")
    print(f"Valeur par facteur: ${portfolio_value_cad:,.0f} CAD")
    print(f"Valeur totale: ${portfolio_value_cad * len(factors):,.0f} CAD")
    print("="*80)
    print()
    
    individual_journals = {}
    
    for factor in factors:
        print(f"\n{'='*80}")
        print(f"FACTEUR: {factor.upper()}")
        print(f"{'='*80}\n")
        
        output_path = os.path.join(output_dir, f"journal_{factor}.csv")
        
        journal = generate_factor_portfolio_journal(
            tickers=tickers,
            target_factor=factor,
            rebalance_date=rebalance_date,
            portfolio_value_cad=portfolio_value_cad,
            prev_weights=prev_weights,
            market_ticker=market_ticker,
            window=window,
            output_path=output_path,
            usd_cad_rate=usd_cad_rate
        )
        
        individual_journals[factor] = journal
        print()
    
    print("="*80)
    print("COMBINAISON DES PORTEFEUILLES")
    print("="*80)
    
    all_tickers = set()
    for journal in individual_journals.values():
        tickers_in_journal = journal[journal['TICKER'] != 'TOTAL']['TICKER'].values
        all_tickers.update(tickers_in_journal)
    
    all_tickers = sorted(list(all_tickers))
    
    combined_rows = []
    
    for ticker in all_tickers:
        combined_data = {
            'TICKER':      ticker,
            'WEIGHTDELTA': 0.0,
            'INVESTCAD':   0.0,
            'INVEST':      0.0,
            'WEIGHTRB':    0.0,
            'VALUERCAD':   0.0,
            'VALUERB':     0.0,
            'FEES':        0.0
        }
        
        for factor, journal in individual_journals.items():
            ticker_row = journal[journal['TICKER'] == ticker]
            if not ticker_row.empty:
                combined_data['WEIGHTDELTA'] += ticker_row['WEIGHTDELTA'].values[0]
                combined_data['INVESTCAD']   += ticker_row['INVESTCAD'].values[0]
                combined_data['INVEST']      += ticker_row['INVEST'].values[0]
                combined_data['WEIGHTRB']    += ticker_row['WEIGHTRB'].values[0]
                combined_data['VALUERCAD']   += ticker_row['VALUERCAD'].values[0]
                combined_data['VALUERB']     += ticker_row['VALUERB'].values[0]
                combined_data['FEES']        += ticker_row['FEES'].values[0]
        
        combined_rows.append(combined_data)
    
    combined_df = pd.DataFrame(combined_rows)
    
    total_row = pd.DataFrame([{
        'TICKER':      'TOTAL',
        'WEIGHTDELTA': combined_df['WEIGHTDELTA'].sum(),
        'INVESTCAD':   combined_df['INVESTCAD'].sum(),
        'INVEST':      combined_df['INVEST'].sum(),
        'WEIGHTRB':    combined_df['WEIGHTRB'].sum(),
        'VALUERCAD':   combined_df['VALUERCAD'].sum(),
        'VALUERB':     combined_df['VALUERB'].sum(),
        'FEES':        combined_df['FEES'].sum()
    }])
    
    combined_df = pd.concat([combined_df, total_row], ignore_index=True)
    

    combined_path = os.path.join(output_dir, "journal_combined.csv")
    combined_df[[
        'TICKER', 'WEIGHTDELTA', 'INVESTCAD', 'INVEST',
        'WEIGHTRB', 'VALUERCAD', 'VALUERB', 'FEES'
    ]].to_csv(combined_path, index=False)
    
    print(f"\n✓ Journal combiné sauvegardé: {combined_path}")
    print(f"✓ Nombre de titres: {len(all_tickers)}")
    print(f"✓ Investment total net: ${combined_df[combined_df['TICKER']=='TOTAL']['INVESTCAD'].values[0]:,.2f} CAD")
    print(f"✓ Valeur totale du portefeuille combiné: ${combined_df[combined_df['TICKER']=='TOTAL']['VALUERCAD'].values[0]:,.2f} CAD")
    
    print("\n" + "="*80)
    print("RÉSUMÉ PAR FACTEUR")
    print("="*80)
    for factor, journal in individual_journals.items():
        total_invest = journal[journal['TICKER']=='TOTAL']['INVESTCAD'].values[0]
        total_value  = journal[journal['TICKER']=='TOTAL']['VALUERCAD'].values[0]
        total_fees   = journal[journal['TICKER']=='TOTAL']['FEES'].values[0]
        print(f"{factor.upper():15s} - Investment: ${total_invest:>15,.2f} CAD | "
              f"Value: ${total_value:>15,.2f} CAD | Frais: ${total_fees:>10,.0f} CAD")
    
    print("="*80)
    
    return {
        'individual': individual_journals,
        'combined':   combined_df
    }



# =============================================================================
# Projection sur le simplexe borné (bissection)
# Algorithme : cherche le multiplicateur de Lagrange τ tel que
#   x_i = clip(v_i − τ, lower, upper)  et  sum(x) = target_sum
# Convergence garantie car sum(clip(v−τ, l, u)) est décroissante en τ.
# Complexité : O(n · max_iter), très rapide en pratique (< 50 itérations).
# =============================================================================
def _project_box_simplex(v, target_sum, lower, upper, max_iter=500, tol=1e-12):
    v = np.asarray(v, dtype=float)
    n = v.size

    if n == 0:
        if abs(float(target_sum)) <= tol:
            return np.array([], dtype=float)
        raise ValueError("Projection impossible: aucun actif pour une somme cible non nulle.")

    lower_vec  = np.full(n, float(lower), dtype=float)
    upper_vec  = np.full(n, float(upper), dtype=float)
    min_sum    = float(lower_vec.sum())
    max_sum    = float(upper_vec.sum())
    target_sum = float(target_sum)

    if target_sum < min_sum - tol or target_sum > max_sum + tol:
        raise ValueError(
            f"Projection impossible: target_sum={target_sum:.6f} hors intervalle [{min_sum:.6f}, {max_sum:.6f}]."
        )

    lo = float(np.min(v - upper_vec))
    hi = float(np.max(v - lower_vec))

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        x   = np.clip(v - mid, lower_vec, upper_vec)
        s   = float(x.sum())
        if abs(s - target_sum) <= tol:
            return x
        if s > target_sum:
            lo = mid
        else:
            hi = mid

    mid = 0.5 * (lo + hi)
    x   = np.clip(v - mid, lower_vec, upper_vec)
    return x


def _solve_side_with_bounds(raw_side, target_sum, min_abs, max_abs, side_name="long", eps=1e-12):
    raw_side   = pd.Series(raw_side, dtype=float).fillna(0.0)
    raw_side   = raw_side[raw_side > eps].sort_values(ascending=False)
    target_sum = float(target_sum)

    if target_sum <= eps:
        return pd.Series(dtype=float), {
            "side": side_name, "target_exposure": 0.0,
            "n_active": 0, "min_abs_active": 0.0, "max_abs_active": 0.0,
        }

    if raw_side.empty:
        raise ValueError(f"Impossible de contraindre le côté {side_name}: aucun actif disponible.")

    n_available = int(len(raw_side))
    n_min       = max(1, int(np.ceil(target_sum / max_abs)))
    n_max       = min(n_available, int(np.floor(target_sum / min_abs)))

    if n_min > n_max:
        raise ValueError(
            f"Contraintes impossibles côté {side_name}: target={target_sum:.4f}, "
            f"min_abs={min_abs:.4f}, max_abs={max_abs:.4f}, actifs_disponibles={n_available}."
        )

    best_weights, best_error, best_n = None, np.inf, None

    for n_active in range(n_min, n_max + 1):
        selected = raw_side.iloc[:n_active]
        v        = selected.to_numpy(dtype=float)
        v        = np.full(n_active, target_sum / n_active) if float(v.sum()) <= eps \
                   else v / float(v.sum()) * target_sum
        try:
            x = _project_box_simplex(v, target_sum=target_sum, lower=min_abs, upper=max_abs)
        except ValueError:
            continue

        candidate = pd.Series(0.0, index=raw_side.index, dtype=float)
        candidate.loc[selected.index] = x
        err = float(((candidate - raw_side) ** 2).sum())

        if err < best_error:
            best_error, best_weights, best_n = err, candidate, n_active

    if best_weights is None:
        raise ValueError(f"Aucune solution faisable trouvée côté {side_name}.")

    active = best_weights[best_weights > eps]
    diag   = {
        "side": side_name, "target_exposure": target_sum,
        "n_active": int(best_n),
        "min_abs_active": float(active.min()) if not active.empty else 0.0,
        "max_abs_active": float(active.max()) if not active.empty else 0.0,
    }
    return best_weights, diag


def enforce_total_weight_bounds(
    total_combined_df, min_abs=0.01, max_abs=0.10,
    weight_col="WEIGHT_TOTAL", total_label="TOTAL", eps=1e-12,
):
    if "TICKER"    not in total_combined_df.columns:
        raise ValueError("La colonne TICKER est requise.")
    if weight_col  not in total_combined_df.columns:
        raise ValueError(f"La colonne {weight_col} est requise.")

    out            = total_combined_df.copy()
    non_total_mask = out["TICKER"] != total_label
    w_raw          = out.loc[non_total_mask, weight_col].astype(float).fillna(0.0)

    long_raw   = w_raw[w_raw > eps]
    short_raw  = (-w_raw[w_raw < -eps])

    long_bounded,  long_diag  = _solve_side_with_bounds(long_raw,  float(long_raw.sum()),  min_abs, max_abs, "long",  eps)
    short_bounded, short_diag = _solve_side_with_bounds(short_raw, float(short_raw.sum()), min_abs, max_abs, "short", eps)

    w_bounded = pd.Series(0.0, index=w_raw.index, dtype=float)
    if not long_bounded.empty:
        w_bounded.loc[long_bounded.index]  =  long_bounded
    if not short_bounded.empty:
        w_bounded.loc[short_bounded.index] = -short_bounded

    out.loc[non_total_mask, weight_col] = w_bounded.values
    if "WEIGHTRB" in out.columns:
        out.loc[non_total_mask, "WEIGHTRB"] = w_bounded.values

    total_rows_mask = ~non_total_mask

    if total_rows_mask.any() and "VALUERCAD" in out.columns:
        total_value_cad = float(out.loc[total_rows_mask, "VALUERCAD"].iloc[0])
        out.loc[non_total_mask, "VALUERCAD"] = w_bounded.values * total_value_cad
        out.loc[total_rows_mask, "VALUERCAD"] = float(out.loc[non_total_mask, "VALUERCAD"].sum())

        if "VALUERB" in out.columns:
            total_value_rb = float(out.loc[total_rows_mask, "VALUERB"].iloc[0])
            if abs(total_value_rb) > eps:
                fx_ratio = total_value_cad / total_value_rb
                if np.isfinite(fx_ratio) and abs(fx_ratio) > eps:
                    out.loc[non_total_mask, "VALUERB"] = out.loc[non_total_mask, "VALUERCAD"] / fx_ratio
                    out.loc[total_rows_mask, "VALUERB"] = float(out.loc[non_total_mask, "VALUERB"].sum())

    total_weight = float(w_bounded.sum())
    if total_rows_mask.any():
        out.loc[total_rows_mask, weight_col] = total_weight
        if "WEIGHTRB" in out.columns:
            out.loc[total_rows_mask, "WEIGHTRB"] = total_weight

    active_abs   = w_bounded.abs()[w_bounded.abs() > eps]
    diagnostics  = {
        "min_abs_constraint": float(min_abs),
        "max_abs_constraint": float(max_abs),
        "n_active_total":     int((w_bounded.abs() > eps).sum()),
        "n_active_long":      int((w_bounded > eps).sum()),
        "n_active_short":     int((w_bounded < -eps).sum()),
        "sum_long":           float(w_bounded[w_bounded > eps].sum()),
        "sum_short_abs":      float((-w_bounded[w_bounded < -eps]).sum()),
        "min_abs_active":     float(active_abs.min()) if not active_abs.empty else 0.0,
        "max_abs_active":     float(active_abs.max()) if not active_abs.empty else 0.0,
        "long_side":          long_diag,
        "short_side":         short_diag,
    }
    return out, diagnostics


def generate_full_portfolio(factor_tickers, factor_params, clustering_weights=None,
                           clustering_tickers=None, clustering_value_cad=40_000_000,
                           rebalance_date=None, prev_weights_factors=None,
                           prev_weights_clustering=None, usd_cad_rate=1.35, output_dir=".",
                           bond_weights=None, bond_tickers=None, bond_value_cad=25_000_000,
                           prev_weights_bonds=None, bond_journal=None,
                           ff5_journal=None,
                           enforce_total_bounds=True,
                           total_min_abs_weight=0.01,
                           total_max_abs_weight=0.10):
    """
    Génère un portefeuille complet: facteurs + clustering + bonds + FF5 (optionnel).

    Parameters
    ----------
    ff5_journal : pd.DataFrame or None
        Journal pré-calculé du sleeve FF5 (même format que bond_journal).

    Returns
    -------
    dict avec clés: factors, clustering, bonds, ff5, total_combined, total_bounds_diagnostics
    """
    import os

    print("="*80)
    print("GÉNÉRATION DU PORTEFEUILLE COMPLET")
    print("="*80)
    print(f"Facteurs: {list(factor_params.keys())}")
    print(f"Clustering: {'OUI' if clustering_weights else 'NON'}")
    print(f"Bonds: {'OUI' if (bond_weights or bond_journal is not None) else 'NON'}")
    print("="*80)
    print()

    # 1) Facteurs
    factor_result = None
    factors_list  = []
    if factor_params:
        print("PARTIE 1: PORTEFEUILLES FACTORIELS")
        print("="*80)
        factors_list = list(factor_params.keys())
        factor_value = list(factor_params.values())[0]
        factor_result = generate_combined_factor_portfolios(
            tickers=factor_tickers, factors=factors_list,
            rebalance_date=rebalance_date, portfolio_value_cad=factor_value,
            prev_weights=prev_weights_factors, market_ticker="^GSPC",
            window=252, usd_cad_rate=usd_cad_rate, output_dir=output_dir,
        )
    has_factors = factor_result is not None

    # 2) Clustering
    clustering_journal = None
    if clustering_weights:
        print()
        print("="*80)
        print("PARTIE 2: PORTEFEUILLE CLUSTERING")
        print("="*80)
        if clustering_tickers is None:
            clustering_tickers = list(clustering_weights.keys())
        clustering_journal = create_journal_from_weights(
            tickers=clustering_tickers, new_weights_dict=clustering_weights,
            rebalance_date=rebalance_date, portfolio_value_cad=clustering_value_cad,
            prev_weights=prev_weights_clustering, usd_cad_rate=usd_cad_rate,
            output_path=os.path.join(output_dir, "journal_clustering.csv"),
            strategy_name="Hierarchical Clustering", asset_class="equity",
        )

    # 3) Bonds
    bonds_journal = None
    if bond_journal is not None:
        bonds_journal = bond_journal.copy()
        if 'TICKER' not in bonds_journal.columns:
            raise ValueError("bond_journal invalide: colonne TICKER manquante.")
        bond_path = os.path.join(output_dir, "journal_bonds.csv")


        bonds_journal[[
            'TICKER', 'WEIGHTDELTA', 'INVESTCAD', 'INVEST',
            'WEIGHTRB', 'VALUERCAD', 'VALUERB', 'FEES'
        ]].to_csv(bond_path, index=False)
        print()
        print(f"✓ Journal bonds fourni sauvegardé: {bond_path}")

    elif bond_weights:
        print()
        print("="*80)
        print("PARTIE 3: PORTEFEUILLE BONDS")
        print("="*80)
        if bond_tickers is None:
            bond_tickers = list(bond_weights.keys())
        bonds_journal = create_journal_from_weights(
            tickers=bond_tickers, new_weights_dict=bond_weights,
            rebalance_date=rebalance_date, portfolio_value_cad=bond_value_cad,
            prev_weights=prev_weights_bonds, usd_cad_rate=usd_cad_rate,
            output_path=os.path.join(output_dir, "journal_bonds.csv"),
            strategy_name="Bond Curve+Trend+Vol", asset_class="bond",
        )

    # 3b) FF5
    ff5_journal_out = None
    if ff5_journal is not None:
        ff5_journal_out = ff5_journal.copy()
        if 'TICKER' not in ff5_journal_out.columns:
            raise ValueError("ff5_journal invalide: colonne TICKER manquante.")
        ff5_path = os.path.join(output_dir, "journal_ff5.csv")
        ff5_journal_out[[
            'TICKER', 'WEIGHTDELTA', 'INVESTCAD', 'INVEST',
            'WEIGHTRB', 'VALUERCAD', 'VALUERB', 'FEES'
        ]].to_csv(ff5_path, index=False)
        print()
        print(f"✓ Journal FF5 fourni sauvegardé: {ff5_path}")

    # 4) Combinaison totale
    has_extras = (clustering_journal is not None) or (bonds_journal is not None) or (ff5_journal_out is not None)

    if has_extras:
        print()
        print("="*80)
        sleeves = [s for s in [
            "FACTEURS" if has_factors else None,
            "CLUSTERING" if clustering_journal is not None else None,
            "BONDS" if bonds_journal is not None else None,
            "FF5" if ff5_journal_out is not None else None,
        ] if s]
        combo_label = " + ".join(sleeves) if sleeves else "VIDE"
        print(f"COMBINAISON TOTALE: {combo_label}")
        print("="*80)

        factor_combined = factor_result['combined'] if has_factors else \
            pd.DataFrame(columns=['TICKER','WEIGHTDELTA','INVESTCAD','INVEST','WEIGHTRB','VALUERCAD','VALUERB','FEES'])

        all_tickers = set()
        if has_factors:
            all_tickers.update(factor_combined[factor_combined['TICKER'] != 'TOTAL']['TICKER'].values)
        if clustering_journal is not None:
            all_tickers.update(clustering_journal[clustering_journal['TICKER'] != 'TOTAL']['TICKER'].values)
        if bonds_journal is not None:
            all_tickers.update(bonds_journal[bonds_journal['TICKER'] != 'TOTAL']['TICKER'].values)
        if ff5_journal_out is not None:
            all_tickers.update(ff5_journal_out[ff5_journal_out['TICKER'] != 'TOTAL']['TICKER'].values)
        all_tickers = sorted(list(all_tickers))

        cols        = ['WEIGHTDELTA','INVESTCAD','INVEST','WEIGHTRB','VALUERCAD','VALUERB','FEES']
        total_rows  = []

        for ticker in all_tickers:
            combined_data = {'TICKER': ticker, **{c: 0.0 for c in cols}}
            for src_df in [
                factor_combined if has_factors else None,
                clustering_journal,
                bonds_journal,
                ff5_journal_out,
            ]:
                if src_df is None:
                    continue
                row = src_df[src_df['TICKER'] == ticker]
                if not row.empty:
                    for col in cols:
                        combined_data[col] += row[col].values[0]
            total_rows.append(combined_data)

        total_combined_df = pd.DataFrame(total_rows)
        total_row = pd.DataFrame([{
            'TICKER':      'TOTAL',
            'WEIGHTDELTA': total_combined_df['WEIGHTDELTA'].sum(),
            'INVESTCAD':   total_combined_df['INVESTCAD'].sum(),
            'INVEST':      total_combined_df['INVEST'].sum(),
            'WEIGHTRB':    total_combined_df['WEIGHTRB'].sum(),
            'VALUERCAD':   total_combined_df['VALUERCAD'].sum(),
            'VALUERB':     total_combined_df['VALUERCAD'].sum() / float(usd_cad_rate),
            'FEES':        total_combined_df['FEES'].sum(),
        }])
        total_combined_df = pd.concat([total_combined_df, total_row], ignore_index=True)

        # Poids bruts avant bornage
        total_value_pf = total_combined_df.loc[total_combined_df['TICKER']=='TOTAL','VALUERCAD'].iloc[0]
        total_combined_df['WEIGHT_TOTAL'] = total_combined_df['VALUERCAD'] / total_value_pf \
            if total_value_pf and total_value_pf != 0 else np.nan

        # Bornage global
        total_bounds_diag = None
        if enforce_total_bounds and total_value_pf and total_value_pf != 0:
            total_combined_df, total_bounds_diag = enforce_total_weight_bounds(
                total_combined_df=total_combined_df,
                min_abs=total_min_abs_weight, max_abs=total_max_abs_weight,
                weight_col='WEIGHT_TOTAL', total_label='TOTAL',
            )
            print()
            print("✓ Contraintes globales appliquées sur le portefeuille total")
            print(f"  |w| min/max: {total_bounds_diag['min_abs_active']:.2%} / {total_bounds_diag['max_abs_active']:.2%}")
            print(f"  Actifs actifs (L/S): {total_bounds_diag['n_active_long']} / {total_bounds_diag['n_active_short']}")

        

        total_path = os.path.join(output_dir, "journal_total_combined.csv")

        # Retirer les lignes sans position ET sans transaction
        mask_active = (
            (total_combined_df['WEIGHTRB'].abs()    > 1e-12) |
            (total_combined_df['WEIGHTDELTA'].abs() > 1e-12) |
            (total_combined_df['FEES'].abs()        > 1e-12) |
            (total_combined_df['TICKER']            == 'TOTAL')
        )
        total_combined_df = total_combined_df[mask_active].reset_index(drop=True)

        total_combined_df[[
            'TICKER', 'WEIGHTDELTA', 'INVESTCAD', 'INVEST',
            'WEIGHTRB', 'VALUERCAD', 'VALUERB', 'FEES'
        ]].to_csv(total_path, index=False)

        print()
        print(f"✓ Journal TOTAL combiné sauvegardé: {total_path}")
        print(f"✓ Nombre de titres uniques: {len(all_tickers)}")
        print(f"✓ Valeur totale du portefeuille: ${total_combined_df[total_combined_df['TICKER']=='TOTAL']['VALUERCAD'].values[0]:,.0f} CAD")

        print()
        print("="*80)
        print("RÉSUMÉ FINAL")
        print("="*80)
        if has_factors:
            for factor in factors_list:
                journal     = factor_result['individual'][factor]
                total_value = journal[journal['TICKER']=='TOTAL']['VALUERCAD'].values[0]
                print(f"{factor.upper():20s} - ${total_value:>15,.0f} CAD")
        if clustering_journal is not None:
            total_value = clustering_journal[clustering_journal['TICKER']=='TOTAL']['VALUERCAD'].values[0]
            print(f"{'CLUSTERING':20s} - ${total_value:>15,.0f} CAD")
        if bonds_journal is not None:
            total_value = bonds_journal[bonds_journal['TICKER']=='TOTAL']['VALUERCAD'].values[0]
            print(f"{'BONDS':20s} - ${total_value:>15,.0f} CAD")
        if ff5_journal_out is not None:
            total_value = ff5_journal_out[ff5_journal_out['TICKER']=='TOTAL']['VALUERCAD'].values[0]
            print(f"{'FF5 (Fama-French)':20s} - ${total_value:>15,.0f} CAD")
        total_value = total_combined_df[total_combined_df['TICKER']=='TOTAL']['VALUERCAD'].values[0]
        print(f"{'-'*40}")
        print(f"{'TOTAL':20s} - ${total_value:>15,.0f} CAD")
        print("="*80)

        return {
            'factors':                 factor_result,
            'clustering':              clustering_journal,
            'bonds':                   bonds_journal,
            'ff5':                     ff5_journal_out,
            'total_combined':          total_combined_df,
            'total_bounds_diagnostics': total_bounds_diag,
        }

    # Fallback: facteurs seulement
    total_combined = factor_result['combined'] if factor_result is not None else \
        pd.DataFrame(columns=['TICKER','WEIGHTDELTA','INVESTCAD','INVEST','WEIGHTRB','VALUERCAD','VALUERB','FEES'])

    return {
        'factors':                 factor_result,
        'clustering':              clustering_journal,
        'bonds':                   bonds_journal,
        'ff5':                     ff5_journal_out,
        'total_combined':          total_combined,
        'total_bounds_diagnostics': None,
    }