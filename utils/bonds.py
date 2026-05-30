"""
utils/bonds.py — Stratégie obligataire : courbe des taux + trend-following + vol-targeting.

Pipeline appelé par le notebook via generate_bond_strategy_journal() :
  1. get_bond_universe       : ETF obligataires par bucket (court/moyen/long/TIPS/IG/HY)
  2. fetch_fred_curve        : courbe FRED (DGS2, DGS10, DGS30) en décimal
  3. compute_curve_regime    : slope, level, curvature + signal risk_on_duration
  4. fetch_prices_yf         : prix ETF en panel MultiIndex (ticker, date)
  5. compute_bond_features   : momentum (z-score) + volatilité, tous lag-safe (t-1)
  6. build_bond_weights_for_date : sélection top-q + pondération inverse-vol sous
     contraintes min=1%/max=10% → projection sur simplexe borné
  7. generate_bond_strategy_journal : appelle create_journal_from_weights (journal_generation)

Principe lag-safe : les signaux (momentum, vol) à la date t n'utilisent que
les prix disponibles jusqu'à t-1 → aucun look-ahead bias.
"""

# =============================================================================
# Bond strategy (FRED + yfinance)
# =============================================================================

import math
import numpy as np
import pandas as pd
import yfinance as yf

from utils import config
from utils.data import fetch_fred_series
from utils.journal_generation import create_journal_from_weights


def get_bond_universe(include_credit=True, include_tips=True, include_hy=False):
    """
    Retourne l'univers ETF obligataire selon les flags.

    Buckets:
    - Short: SHY, VGSH, SCHO, BIL
    - Inter: IEI, IEF, VGIT, SCHR, GOVT
    - Long: TLH, TLT, SPTL, VGLT, EDV
    - TIPS: TIP, SCHP
    - IG: LQD, VCIT, VCSH
    - HY (optionnel): HYG, JNK
    """
    short_bucket = ["SHY", "VGSH", "SCHO", "BIL"]
    inter_bucket = ["IEI", "IEF", "VGIT", "SCHR", "GOVT"]
    long_bucket = ["TLH", "TLT", "SPTL", "VGLT", "EDV"]
    tips_bucket = ["TIP", "SCHP"]
    ig_bucket = ["LQD", "VCIT", "VCSH"]
    hy_bucket = ["HYG", "JNK"]

    universe = short_bucket + inter_bucket + long_bucket
    if include_tips:
        universe += tips_bucket
    if include_credit:
        universe += ig_bucket
    if include_hy:
        universe += hy_bucket

    # Dédoublonnage conservant l'ordre
    seen = set()
    ordered = []
    for t in universe:
        if t not in seen:
            ordered.append(t)
            seen.add(t)

    if len(ordered) < 12:
        raise ValueError(
            f"Univers obligataire trop petit ({len(ordered)}). Il faut au moins 12 tickers."
        )

    return ordered


def fetch_fred_curve(start_date, end_date=None):
    """
    Télécharge la courbe FRED (DGS2, DGS10, DGS30) et retourne y2/y10/y30 en décimal.
    """
    if end_date is None:
        end_date = config.get_today()

    curve = fetch_fred_series(["DGS2", "DGS10", "DGS30"], start_date=start_date, end_date=end_date)
    curve = curve.rename(columns={"DGS2": "y2", "DGS10": "y10", "DGS30": "y30"})
    curve = curve.sort_index()
    curve.index = pd.to_datetime(curve.index).tz_localize(None)

    # FRED publie ces séries en pourcentage. Conversion en décimal.
    curve = curve.astype(float) / 100.0
    curve = curve.ffill().dropna(how="all")

    return curve


def fetch_prices_yf(tickers, start_date, end_date=None):
    """
    Télécharge les prix via yfinance et retourne un panel MultiIndex (ticker, date):
      colonne 'price'
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    raw = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            px_wide = raw["Close"].copy()
        else:
            # fallback défensif
            px_wide = raw.xs(raw.columns.get_level_values(0)[0], axis=1, level=0)
    else:
        # Cas single ticker
        if "Close" in raw.columns:
            px_wide = raw[["Close"]].copy()
            px_wide.columns = [tickers[0]]
        else:
            raise ValueError("Structure yfinance inattendue: colonne 'Close' introuvable.")

    if isinstance(px_wide, pd.Series):
        px_wide = px_wide.to_frame(name=tickers[0])

    px_wide.index = pd.to_datetime(px_wide.index).tz_localize(None)
    px_wide = px_wide.sort_index()

    long_px = px_wide.stack(dropna=True).rename("price").to_frame()
    long_px.index.names = ["date", "ticker"]
    long_px = long_px.swaplevel().sort_index()
    long_px.index.names = ["ticker", "date"]

    return long_px


def compute_bond_features(price_panel, mom_fast=63, mom_slow=252, vol_window=20):
    """
    Construit des features obligataires sans look-ahead.

    Important:
    - Les signaux à t n'utilisent que l'info connue à t-1.
    - On utilise price_lag/ret_lag pour momentum et volatilité.

    Retourne un panel MultiIndex (ticker, date) avec colonnes:
      ret (non-laggé), score (lag-safe), vol (lag-safe)
    """
    if "price" not in price_panel.columns:
        raise ValueError("price_panel doit contenir une colonne 'price'.")

    panel = price_panel.copy().sort_index()
    price = panel["price"].astype(float)

    # Rendement brut (utile pour analyses/performance)
    ret = price.groupby(level="ticker").pct_change()

    # Variables laggées pour éviter tout look-ahead
    price_lag = price.groupby(level="ticker").shift(1)
    ret_lag = ret.groupby(level="ticker").shift(1)

    mom_fast_sig = price_lag / price_lag.groupby(level="ticker").shift(mom_fast) - 1.0
    mom_slow_sig = price_lag / price_lag.groupby(level="ticker").shift(mom_slow) - 1.0

    vol_sig = (
        ret_lag.groupby(level="ticker")
        .rolling(window=vol_window, min_periods=max(5, vol_window // 2))
        .std()
        .reset_index(level=0, drop=True)
    )

    def _cs_zscore(s):
        mu = s.mean()
        sigma = s.std(ddof=0)
        if pd.isna(sigma) or sigma <= 0:
            return pd.Series(0.0, index=s.index)
        return (s - mu) / sigma

    z_fast = mom_fast_sig.groupby(level="date").transform(_cs_zscore)
    z_slow = mom_slow_sig.groupby(level="date").transform(_cs_zscore)
    score = 0.5 * z_fast + 0.5 * z_slow

    out = pd.DataFrame(
        {
            "ret": ret,
            "score": score,
            "vol": vol_sig,
            "mom_fast": mom_fast_sig,
            "mom_slow": mom_slow_sig,
        },
        index=price.index,
    ).sort_index()

    return out


def compute_curve_regime(curve_df):
    """
    Construit des features de régime de courbe:
      slope = y10 - y2
      level = y10
      curvature = y30 - 2*y10 + y2
      risk_on_duration = (slope > 0)
    """
    curve = curve_df[["y2", "y10", "y30"]].copy().sort_index().ffill().dropna()

    regime = pd.DataFrame(index=curve.index)
    regime["slope"] = curve["y10"] - curve["y2"]
    regime["level"] = curve["y10"]
    regime["curvature"] = curve["y30"] - 2.0 * curve["y10"] + curve["y2"]
    regime["risk_on_duration"] = regime["slope"] > 0

    return regime


def _project_bounded_simplex(v, min_w=0.01, max_w=0.10, target_sum=1.0, max_iter=1000, tol=1e-12):
    """
    Projection de v sur {x | sum(x)=target_sum, min_w <= x_i <= max_w} par bissection.
    """
    v = np.asarray(v, dtype=float)
    l = np.full_like(v, float(min_w))
    u = np.full_like(v, float(max_w))

    if target_sum < l.sum() - 1e-12 or target_sum > u.sum() + 1e-12:
        raise ValueError("Contraintes min/max incompatibles avec la somme cible.")

    lo = (v - u).min()
    hi = (v - l).max()

    for _ in range(max_iter):
        tau = 0.5 * (lo + hi)
        x = np.clip(v - tau, l, u)
        s = x.sum()

        if abs(s - target_sum) <= tol:
            break

        # Si somme trop grande -> augmenter tau pour réduire x
        if s > target_sum:
            lo = tau
        else:
            hi = tau

    x = np.clip(v - 0.5 * (lo + hi), l, u)

    # Petite correction numérique
    s = x.sum()
    if abs(s - target_sum) > 1e-10:
        x *= (target_sum / s)
        x = np.clip(x, l, u)

    return x


def project_weights_minmax_longonly(raw_w, min_w=0.01, max_w=0.10):
    """
    Projette des poids bruts non négatifs vers des poids long-only:
      - somme = 1
      - min_w <= w_i <= max_w pour chaque actif non nul

    Retourne une Series indexée par actifs sélectionnés.
    """
    raw = pd.Series(raw_w, dtype=float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    raw = raw.clip(lower=0.0)

    if raw.empty:
        raise ValueError("raw_w est vide.")

    n_min = int(math.ceil(1.0 / max_w))
    n_max = int(math.floor(1.0 / min_w))
    if n_max < n_min:
        raise ValueError("Contraintes min/max incohérentes.")

    ordered = raw.sort_values(ascending=False)
    max_possible = min(n_max, len(ordered))

    if max_possible < n_min:
        raise ValueError(
            f"Nombre d'actifs insuffisant ({len(ordered)}) pour respecter max_w={max_w}."
        )

    # On essaye d'abord avec un n actif raisonnable, puis on fallback si besoin.
    n_target = min(max_possible, max(n_min, (n_min + max_possible) // 2))

    for n_active in range(n_target, n_min - 1, -1):
        active = ordered.index[:n_active]
        v = ordered.iloc[:n_active].to_numpy(dtype=float)

        if np.all(v <= 0):
            v = np.ones_like(v)

        v = v / v.sum()

        try:
            x = _project_bounded_simplex(v, min_w=min_w, max_w=max_w, target_sum=1.0)
        except ValueError:
            continue

        w = pd.Series(x, index=active)

        if (
            abs(w.sum() - 1.0) <= 1e-8
            and (w >= min_w - 1e-10).all()
            and (w <= max_w + 1e-10).all()
        ):
            return w.sort_values(ascending=False)

    raise RuntimeError("Projection min/max impossible avec les contraintes demandées.")


def build_bond_weights_for_date(
    features_panel,
    curve_regime,
    rebalance_date,
    long_only=True,
    q=0.3,
    min_w=0.01,
    max_w=0.10,
    use_inverse_vol=True,
    vol_floor=1e-6,
):
    """
    Construit des poids pour une date de rebalancement.

    - Utilise les features lag-safe (score/vol) à la dernière date dispo <= rebalance_date.
    - Utilise un régime de courbe laggé d'une période (pas de look-ahead).
    - En risk_off_duration: tentative de switch short-duration; fallback défensif si infeasible.
    """
    rebal_ts = pd.Timestamp(rebalance_date).normalize()

    all_dates = features_panel.index.get_level_values("date").unique().sort_values()
    signal_candidates = all_dates[all_dates <= rebal_ts]
    if len(signal_candidates) == 0:
        raise ValueError("Aucune date de feature <= rebalance_date.")
    signal_date = signal_candidates.max()

    g = features_panel.xs(signal_date, level="date")[["score", "vol"]].copy()
    g = g.replace([np.inf, -np.inf], np.nan).dropna()
    g = g[g["vol"] > 0]
    if g.empty:
        raise ValueError("Aucun actif valide (score/vol) pour la date de signal.")

    # Régime laggé pour éviter look-ahead sur la courbe
    reg_cols = ["slope", "level", "curvature", "risk_on_duration"]
    reg_lag = curve_regime[reg_cols].sort_index().shift(1)
    reg_row = reg_lag.loc[:signal_date].dropna().tail(1)
    if reg_row.empty:
        # fallback défensif si début d'échantillon
        reg_row = curve_regime[reg_cols].sort_index().loc[:signal_date].dropna().tail(1)
        if reg_row.empty:
            raise ValueError("Régime de courbe indisponible à la date de signal.")

    risk_on_duration = bool(reg_row["risk_on_duration"].iloc[0])
    slope_val = float(reg_row["slope"].iloc[0])
    level_val = float(reg_row["level"].iloc[0])
    curvature_val = float(reg_row["curvature"].iloc[0])
    regime_date = reg_row.index[0]

    short_bucket = {"SHY", "VGSH", "SCHO", "BIL"}

    if not risk_on_duration:
        g_short = g[g.index.isin(short_bucket)].copy()
        required_min_assets = int(math.ceil(1.0 / max_w))

        # Switch "strict" si feasible; sinon biais défensif sans casser les contraintes.
        if len(g_short) >= required_min_assets:
            g = g_short
        else:
            g = g.copy()
            g.loc[g.index.isin(short_bucket), "score"] = g.loc[g.index.isin(short_bucket), "score"] + 0.5

    if long_only:
        n_min_target = max(int(math.ceil(1.0 / max_w)), 12)
        n_max_target = min(int(math.floor(1.0 / min_w)), 30, len(g))

        if n_max_target < n_min_target:
            # On garde la faisabilité stricte min/max même si on ne peut pas atteindre 12.
            n_min_target = int(math.ceil(1.0 / max_w))
            n_max_target = min(int(math.floor(1.0 / min_w)), len(g))

        if n_max_target < n_min_target:
            raise ValueError(
                "Univers actif insuffisant pour satisfaire simultanément les bornes min/max."
            )

        n_by_q = max(1, int(math.ceil(len(g) * q)))
        n_select = min(max(n_by_q, n_min_target), n_max_target)

        selected = g.nlargest(n_select, "score")

        if use_inverse_vol:
            raw = 1.0 / selected["vol"].clip(lower=vol_floor)
        else:
            raw = pd.Series(1.0, index=selected.index)

        w = project_weights_minmax_longonly(raw, min_w=min_w, max_w=max_w)

        diagnostics = {
            "signal_date": pd.Timestamp(signal_date),
            "regime_date": pd.Timestamp(regime_date),
            "risk_on_duration": risk_on_duration,
            "slope": slope_val,
            "level": level_val,
            "curvature": curvature_val,
            "n_candidates": int(len(g)),
            "n_selected": int((w > 0).sum()),
            "mode": "long_only",
        }

        build_bond_weights_for_date.last_diagnostics = diagnostics
        return {k: float(v) for k, v in w.items()}

    # Optionnel: mode long/short simple (net = 1)
    n_each = max(1, int(math.ceil(len(g) * q)))
    longs = g.nlargest(n_each, "score")
    shorts = g.nsmallest(n_each, "score")
    shorts = shorts.loc[~shorts.index.isin(longs.index)]

    if len(shorts) == 0:
        # fallback vers long-only si univers trop petit
        return build_bond_weights_for_date(
            features_panel,
            curve_regime,
            rebalance_date,
            long_only=True,
            q=q,
            min_w=min_w,
            max_w=max_w,
            use_inverse_vol=use_inverse_vol,
            vol_floor=vol_floor,
        )

    long_raw = 1.0 / longs["vol"].clip(lower=vol_floor) if use_inverse_vol else pd.Series(1.0, index=longs.index)
    short_raw = 1.0 / shorts["vol"].clip(lower=vol_floor) if use_inverse_vol else pd.Series(1.0, index=shorts.index)

    short_budget = 0.30
    w_long = (1.0 + short_budget) * (long_raw / long_raw.sum())
    w_short = -short_budget * (short_raw / short_raw.sum())
    w_ls = pd.concat([w_long, w_short])

    diagnostics = {
        "signal_date": pd.Timestamp(signal_date),
        "regime_date": pd.Timestamp(regime_date),
        "risk_on_duration": risk_on_duration,
        "slope": slope_val,
        "level": level_val,
        "curvature": curvature_val,
        "n_candidates": int(len(g)),
        "n_selected": int((w_ls != 0).sum()),
        "mode": "long_short",
        "short_budget": float(short_budget),
    }

    build_bond_weights_for_date.last_diagnostics = diagnostics
    return {k: float(v) for k, v in w_ls.items()}


def generate_bond_strategy_journal(
    rebalance_date,
    start_date,
    portfolio_value_cad,
    prev_weights=None,
    usd_cad_rate=1.35,
    output_path="journal_bonds.csv",
    strategy_name="Bond Curve+Trend+Vol",
):
    """
    Pipeline top-level pour générer un journal de rebalancement obligataire.

    Étapes:
    1) Univers ETF bonds
    2) Courbe FRED + régime
    3) Prix ETF yfinance
    4) Features lag-safe (trend + vol)
    5) Construction des poids sous contraintes
    6) Génération du journal via create_journal_from_weights
    """
    tickers = get_bond_universe(include_credit=True, include_tips=True, include_hy=False)

    rebal_ts = pd.Timestamp(rebalance_date).normalize()

    curve = fetch_fred_curve(start_date=start_date, end_date=rebal_ts)
    curve_regime = compute_curve_regime(curve)

    prices = fetch_prices_yf(tickers=tickers, start_date=start_date, end_date=rebal_ts)
    feats = compute_bond_features(prices, mom_fast=63, mom_slow=252, vol_window=20)

    new_weights = build_bond_weights_for_date(
        feats,
        curve_regime,
        rebalance_date=rebal_ts,
        long_only=True,
        q=0.30,
        min_w=0.01,
        max_w=0.10,
        use_inverse_vol=True,
        vol_floor=1e-6,
    )

    w = pd.Series(new_weights, dtype=float).sort_values(ascending=False)

    # Vérifications strictes demandées (mode long-only)
    if abs(w.sum() - 1.0) > 1e-8:
        raise ValueError(f"Somme des poids invalide: {w.sum():.10f}")

    if (w < 0.01 - 1e-10).any() or (w > 0.10 + 1e-10).any():
        raise ValueError("Contraintes min/max violées (1%-10%).")

    n_pos = int((w > 0).sum())
    n_min = int(math.ceil(1.0 / 0.10))
    n_max = int(math.floor(1.0 / 0.01))
    if not (n_min <= n_pos <= n_max):
        raise ValueError(f"Nombre de positions hors bornes: {n_pos} (attendu [{n_min}, {n_max}]).")

    journal_df = create_journal_from_weights(
        tickers=tickers,
        new_weights_dict={k: float(v) for k, v in w.items()},
        rebalance_date=rebal_ts,
        portfolio_value_cad=portfolio_value_cad,
        prev_weights=prev_weights,
        usd_cad_rate=usd_cad_rate,
        output_path=output_path,
        strategy_name=strategy_name,
        asset_class="bond",
    )

    diagnostics = dict(getattr(build_bond_weights_for_date, "last_diagnostics", {}))
    diagnostics.update(
        {
            "rebalance_date": rebal_ts,
            "n_positions": n_pos,
            "min_weight": float(w.min()),
            "max_weight": float(w.max()),
            "top5": {k: float(v) for k, v in w.head(5).items()},
            "weights_sum": float(w.sum()),
        }
    )

    return {
        "journal": journal_df,
        "weights": {k: float(v) for k, v in w.items()},
        "diagnostics": diagnostics,
        "curve_regime": curve_regime,
    }


print("✓ Bond strategy module chargé")
