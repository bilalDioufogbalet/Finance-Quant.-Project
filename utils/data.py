"""
utils/data.py — Téléchargement de données et calcul de signaux.

Toutes les fonctions appliquent un lag d'1 période (t-1) sur les prix et
les rendements pour éliminer tout look-ahead bias dans les backtests.

Fonctions principales :
- fetch_fred_series          : séries macroéconomiques via l'API FRED
- compute_daily_rf           : taux sans risque quotidien laggé (T-bill 3M)
- get_lagged_adj_close_with_volume : prix ajustés + volumes laggés (multi-ticker)
- get_lagged_adj_close       : wrapper retournant uniquement les prix
- get_lagged_returns         : rendements quotidiens laggés
- compute_excess_market_return : rendement marché − taux sans risque (laggé)
- compute_stock_characteristics : size, momentum, reversals (cross-sectional)
"""



import time
import pandas as pd
import numpy as np
import requests
import yfinance as yf

from utils import config


# =============================================================================
# Principe LAG : toutes les fonctions de prix/rendements décalent les données
# d'une période (shift(1)) puis font un forward-fill des NaN.
# Conséquence : le signal utilisé à la date t vient des données de t-1.
# Cela évite tout look-ahead bias dans les backtests.
# =============================================================================


def fetch_fred_series(series_ids, start_date, end_date=None, timeout=60, max_retries=4, backoff=1.0):
    """Télécharge une ou plusieurs séries FRED via l'API officielle et retourne un DataFrame indexé par date."""
    if not config.FRED_API_KEY:
        raise RuntimeError(
            "FRED_API_KEY manquante. Définissez cfg.FRED_API_KEY avant d'appeler cette fonction."
        )

    if isinstance(series_ids, str):
        series_ids = [series_ids]

    start_str = pd.Timestamp(start_date).strftime("%Y-%m-%d")
    end_ts = config.get_today() if end_date is None else pd.Timestamp(end_date)
    end_str = end_ts.strftime("%Y-%m-%d")
    url = "https://api.stlouisfed.org/fred/series/observations"

    out = []
    for sid in series_ids:
        params = {
            "series_id": sid,
            "api_key": config.FRED_API_KEY,
            "file_type": "json",
            "observation_start": start_str,
            "observation_end": end_str,
        }

        last_err = None
        for attempt in range(max_retries + 1):
            try:
                resp = requests.get(url, params=params, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
                if "observations" not in payload:
                    raise ValueError(f"Réponse FRED invalide pour {sid}: {payload}")

                obs = payload["observations"]
                if len(obs) == 0:
                    ser = pd.Series(dtype=float, name=sid)
                else:
                    ser = pd.to_numeric(pd.Series([r["value"] for r in obs]), errors="coerce")
                    ser.index = pd.to_datetime([r["date"] for r in obs])
                    ser.name = sid
                out.append(ser)
                break
            except (requests.RequestException, ValueError) as err:
                last_err = err
                if attempt == max_retries:
                    raise RuntimeError(f"Échec FRED API pour {sid} après {max_retries + 1} tentatives") from last_err
                time.sleep(backoff * (2 ** attempt))

    return pd.concat(out, axis=1).sort_index()


def compute_daily_rf(start_date, end_date=None, lag=1):
    """
    Télécharge le taux sans risque quotidien, applique un décalage (lag) d'un certain nombre de périodes,
    puis propage la dernière valeur connue pour remplir les valeurs manquantes (forward-fill).

    Paramètres
    ----------
    start_date : str ou datetime
        Date de début du téléchargement des données
    end_date : str ou datetime, optionnel
        Date de fin (par défaut : aujourd'hui)
    lag : int, optionnel
        Nombre de périodes de décalage (par défaut : 1)

    Retour
    ------
    pd.DataFrame
        DataFrame indexé par date avec une colonne 'rf', décalée du nombre de périodes spécifié
"""

    # date de fin par défaut = aujourd'hui
    if end_date is None:
        end_date = config.get_today()

    # télécharger le T-bill 3 mois (% annualisé)
    rf_raw = fetch_fred_series("DTB3", start_date=start_date, end_date=end_date)

    rf_raw = rf_raw.rename(columns={"DTB3": "rf"}).sort_index()

    #convertir de % annualisé à daily
    rf_raw["rf"] = rf_raw["rf"] / 100 / 252

    # lag par défaut de 1 jour pour éviter les problèmes de look-ahead bias
    rf_raw["rf"] = rf_raw["rf"].shift(lag)

    # index quotidien complet de start_date à end_date
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    # réindexer pour avoir une ligne par jour, puis forward-fill des valeurs manquantes
    rf_daily = rf_raw.reindex(dates).ffill()

    return rf_daily


def get_lagged_adj_close_with_volume(tickers, start_date, end_date=None):
    """
    Télécharge les prix de clôture ajustés ET les volumes via yfinance, applique un décalage (lag) d'1 période,
    puis propage la dernière valeur connue pour remplir les dates manquantes (forward-fill).

    Paramètres
    ----------
    tickers : str ou list[str]
        Un seul ticker (ex: "^GSPC") ou une liste de tickers
    start_date : str ou datetime
        Date de début du téléchargement des données
    end_date : str ou datetime, optionnel
        Date de fin (par défaut : aujourd'hui)

    Retour
    ------
    pd.DataFrame
        DataFrame indexé en double (ticker, date) avec colonnes 'adj_close' et 'volume',
        décalées (lag) d'1 période
    """
    if end_date is None:
        end_date = config.get_today()

    if isinstance(tickers, str):
        single_ticker = tickers
        tickers = [tickers]
    else:
        single_ticker = None

    raw_data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    if single_ticker:
        raw_close = raw_data["Close"]
        raw_volume = raw_data["Volume"]
        if isinstance(raw_close, pd.Series):
            raw_close = raw_close.to_frame(single_ticker)
            raw_volume = raw_volume.to_frame(single_ticker)
    else:
        raw_close = raw_data["Close"]
        raw_volume = raw_data["Volume"]

    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    result_frames = []
    for ticker in tickers:
        if ticker in raw_close.columns:
            price_series = raw_close[ticker]
            volume_series = raw_volume[ticker]

            price_lagged = price_series.shift(1)
            volume_lagged = volume_series.shift(1)

            price_filled = price_lagged.reindex(dates).ffill()
            volume_filled = volume_lagged.reindex(dates).ffill()

            df = pd.DataFrame({
                'adj_close': price_filled,
                'volume': volume_filled
            })
            df["ticker"] = ticker
            df = df.reset_index().rename(columns={"index": "date"})
            df = df.set_index(["ticker", "date"])

            result_frames.append(df)

    if not result_frames:
        return pd.DataFrame(
            columns=["adj_close", "volume"],
            index=pd.MultiIndex.from_tuples([], names=["ticker", "date"])
        )

    result = pd.concat(result_frames).sort_index()
    return result


def get_lagged_adj_close(tickers, start_date, end_date=None):
    """
    Download adjusted close prices from yfinance, lag by 1 period, and forward-fill.
    (Wrapper around get_lagged_adj_close_with_volume for backward compatibility)
    """
    result = get_lagged_adj_close_with_volume(tickers, start_date, end_date)
    return result[['adj_close']]


def get_lagged_returns(tickers, start_date, end_date=None):
    """
    Calcule les rendements à partir de prix déjà décalés (laggés) :
    les rendements obtenus sont donc, par construction, décalés d'une période.

    Paramètres
    ----------
    tickers : str ou list[str]
        Un seul ticker (ex: "^GSPC") ou une liste de tickers
    start_date : str ou datetime
        Date de début du téléchargement des données
    end_date : str ou datetime, optionnel
        Date de fin (par défaut : aujourd'hui)

    Retour
    ------
    pd.DataFrame
        DataFrame indexé en double (ticker, date) avec une colonne 'lagged_return'
    """
    # obtenir les prix ajustés laggés
    lagged_prices = get_lagged_adj_close(tickers, start_date, end_date)

    # calculer les rendements pour chaque ticker
    returns = lagged_prices.groupby(level="ticker")["adj_close"].pct_change()

    # convertir en DataFrame avec un nom de colonne approprié
    result = returns.to_frame("lagged_return")

    return result


def compute_excess_market_return(market_ticker="^GSPC", start_date="2020-01-01", end_date=None):
    """
    Calcule le rendement excédentaire du marché (rendement marché - taux sans risque).
    Les rendements du marché et le taux sans risque (rf) sont tous deux décalés d'une période (lag = 1).

    Paramètres
    ----------
    market_ticker : str, optionnel
        Ticker du proxy de marché (par défaut : "^GSPC" pour le S&P 500)
    start_date : str ou datetime
        Date de début du téléchargement des données
    end_date : str ou datetime, optionnel
        Date de fin (par défaut : aujourd'hui)

    Retour
    ------
    pd.DataFrame
        DataFrame indexé par date avec les colonnes : 'market_return', 'rf', 'excess_return'
    """
    # obtenir les rendements du marché déjà laggés
    market_ret = get_lagged_returns(market_ticker, start_date, end_date)

    # Extraire la série correspondant au ticker de marché et renommer la colonne
    market_ret_series = market_ret.xs(market_ticker, level="ticker")["lagged_return"]
    market_ret_series.name = "market_return"

    # Récupérer le taux sans risque quotidien
    rf = compute_daily_rf(start_date, end_date, lag=1)

    # Fusionner (aligner) les deux séries sur l'index de dates
    result = pd.DataFrame({
        "market_return": market_ret_series,
        "rf": rf["rf"]
    })

    # Calculer le rendement excédentaire : rendement marché - taux sans risque
    result["excess_return"] = result["market_return"] - result["rf"]

    return result


def compute_stock_characteristics(tickers, start_date="2020-01-01", end_date=None,
                                 mom_window=252, mom_skip=21,
                                 st_rev_window=21, lt_rev_window=756):
    """
    Calcule des caractéristiques au niveau des actions en utilisant UNIQUEMENT l'information disponible à t-1.

    Paramètres
    ----------
    tickers : str ou list[str]
        Ticker(s) des actions
    start_date : str ou datetime
        Date de début
    end_date : str ou datetime, optionnel
        Date de fin (par défaut : aujourd'hui)
    mom_window : int
        Fenêtre de lookback pour le momentum (par défaut : 252 = 1 an)
    mom_skip : int
        Période à ignorer pour le momentum (par défaut : 21 = 1 mois)
    st_rev_window : int
        Fenêtre de reversal court-terme (par défaut : 21 = 1 mois)
    lt_rev_window : int
        Fenêtre de reversal long-terme (par défaut : 756 = 3 ans)

    Retour
    ------
    pd.DataFrame
        MultiIndex (ticker, date) avec les colonnes : size_proxy, mom_signal, st_rev_signal, lt_rev_signal
        Tous les signaux utilisent uniquement l'information à t-1 (données décalées / laggées)
    """
    print("Step 1/3: Getting lagged prices and volume...")
    # Récupérer les prix et volumes décalés d'une période (lag = 1) pour éviter le look-ahead
    prices_volume = get_lagged_adj_close_with_volume(tickers, start_date, end_date)

    print("Step 2/3: Computing size proxy (Price × Volume)...")
    # Proxy de taille : moyenne mobile sur 60 jours de (prix ajusté × volume)
    dollar_volume = prices_volume['adj_close'] * prices_volume['volume']
    size_proxy = dollar_volume.groupby(level='ticker').rolling(
        window=60, min_periods=20
    ).mean().reset_index(level=0, drop=True)

    print("Step 3/3: Computing momentum and reversal signals...")
    # Récupérer les rendements décalés (t-1), pour que les signaux soient basés uniquement sur l'information passée
    returns = get_lagged_returns(tickers, start_date, end_date)

    if isinstance(tickers, str):
        tickers = [tickers]

    result_frames = []
    # Boucle sur chaque action pour calculer ses caractéristiques
    for ticker in tickers:
        ret = returns.xs(ticker, level='ticker')['lagged_return']
        size = size_proxy.xs(ticker, level='ticker') if ticker in size_proxy.index.get_level_values('ticker') else pd.Series()

        # Momentum : rendement cumulé sur ~1 an, en ignorant les ~1 derniers mois
        mom = ret.rolling(window=mom_window).sum().shift(mom_skip)

        # Reversal short-term : rendement cumulé sur ~1 mois
        st_rev = ret.rolling(window=st_rev_window).sum()

        # Reversal long-term : rendement cumulé sur ~3 ans
        lt_rev = ret.rolling(window=lt_rev_window).sum()

        # Combiner
        df = pd.DataFrame({
            'size_proxy': size,
            'mom_signal': mom,
            'st_rev_signal': st_rev,
            'lt_rev_signal': lt_rev
        })
        df['ticker'] = ticker
        df = df.reset_index().rename(columns={'index': 'date'})
        df = df.set_index(['ticker', 'date'])

        result_frames.append(df)

    result = pd.concat(result_frames).sort_index()

    print(f"✓ Caractéristiques calculées pour {len(tickers)} stocks")
    print(f"✓ Tous les signaux utilisent l'information à t-1 (données décalées)")

    return result
