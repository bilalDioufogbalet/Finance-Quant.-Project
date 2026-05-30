"""
utils/screening.py — Construction de l'univers investissable après filtres ESG et liquidité.

Ce module s'exécute entièrement au moment de l'import ; il expose les variables
suivantes que le notebook importe directement :

  FULL_UNIVERSE        : liste brute de ~160 tickers (S&P 500 élargi)
  esg_scores_complete  : {ticker: esg_risk_score} avec imputation des manquants
  FULL_UNIVERSE_ESG    : univers après negative screening ESG (percentile 75)
  EXCLUDED_TICKERS     : tickers retirés par le filtre ESG
  ESG_THRESHOLD        : seuil de score ESG utilisé (75e percentile)
  stable_tickers_esg   : univers final après filtre de liquidité (95% de données)
  sector_map_csv       : {ticker: secteur} chargé depuis le CSV Sustainalytics

Pipeline :
  1. Chargement des scores ESG (Sustainalytics via CSV)
  2. Imputation des scores manquants par médiane sectorielle (yfinance.info)
  3. Negative screening ESG → FULL_UNIVERSE_ESG
  4. Filtre liquidité sur FULL_UNIVERSE_ESG → stable_tickers_esg
"""

# =============================================================================
# Universe de liquidité  avant critères de sélection ESG
# =============================================================================

import numpy as np
import pandas as pd
import yfinance as yf

from utils import config

FULL_UNIVERSE = [
    "AAPL","MSFT","GOOGL","META","ORCL","CRM","ADBE","INTU","NOW","IBM",
    "NVDA","AMD","INTC","AVGO","QCOM","TXN","MU","AMAT","LRCX","KLAC",
    "JPM","BAC","WFC","C","GS","MS","BK","PNC","AXP","COF",
    "AIG","TRV","ALL","PRU","MET","BLK","SCHW","TROW",
    "JNJ","PFE","MRK","ABBV","BMY","LLY","AMGN","GILD","UNH","CVS","CI","HUM",
    "ABT","MDT","SYK","BSX","ISRG","MRNA","VRTX","REGN",
    "AMZN","TSLA","HD","LOW","NKE","SBUX","MCD","CMG","BKNG","MAR","HLT",
    "GM","F","DIS","NFLX",
    "PG","KO","PEP","CL","KMB","MDLZ","GIS","K","WMT","COST","TGT","PM","MO","EL",
    "CAT","DE","MMM","GE","HON","RTX","LMT","NOC","UPS","FDX","CSX","UNP","NSC",
    "BA","ETN","EMR","ITW",
    "XOM","CVX","COP","EOG","SLB","HAL","PSX","VLO","MPC",
    "NEE","DUK","SO","EXC",
    "LIN","APD","ECL","DD","DOW","FCX","NEM","GOLD","AA","SHW","PPG",
    "PLD","AMT","CCI","EQIX","DLR","O","SPG","AVB","EQR","VTR","WELL",
    "TMUS","VZ","T","CHTR","CMCSA",
    "UBER","ABNB","PYPL","SHOP","ZM","IEF","TLT"
]


# =============================================================================
# CHARGEMENT DES SCORES ESG
# Source : Sustainalytics via Gigasheet (SP500 ESG Risk Ratings)
# Score de RISQUE : bas = bon ESG, élevé = mauvais ESG
# =============================================================================

ESG_CSV_PATH = "sp500_esg_risk_ratings.csv"


def load_esg_scores(filepath=ESG_CSV_PATH):
    """
    Charge les scores ESG Sustainalytics depuis le CSV.
    Retourne un dictionnaire {ticker: esg_risk_score}
    """
    df = pd.read_csv(filepath)[["Symbol", "Total ESG Risk score"]].dropna()
    df.columns = ["ticker", "esg_risk_score"]

    esg_dict = dict(zip(df["ticker"], df["esg_risk_score"]))

    print(f"✓ {len(esg_dict)} scores ESG chargés")
    print(f"  Score moyen : {np.mean(list(esg_dict.values())):.1f}")
    print(f"  Min (meilleur ESG) : {min(esg_dict.values()):.1f}")
    print(f"  Max (pire ESG)     : {max(esg_dict.values()):.1f}")

    return esg_dict


def load_sector_map_from_esg_csv(filepath=ESG_CSV_PATH):
    """
    Charge le mapping secteur depuis le même CSV ESG.
    Retourne {ticker: sector}. Les secteurs vides sont exclus.
    """
    df = pd.read_csv(filepath)[["Symbol", "Sector"]].dropna()
    df.columns = ["ticker", "sector"]

    # Nettoyage léger pour éviter les espaces/casses incohérentes
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["sector"] = df["sector"].astype(str).str.strip()

    sector_map = dict(zip(df["ticker"], df["sector"]))
    print(f"✓ {len(sector_map)} secteurs chargés depuis le CSV ESG")

    return sector_map


esg_scores_raw = load_esg_scores(ESG_CSV_PATH)
sector_map_csv = load_sector_map_from_esg_csv(ESG_CSV_PATH)


# =============================================================================
# IMPUTATION DES TICKERS MANQUANTS
# Pour les tickers sans score ESG dans le CSV :
# → Médiane du secteur via yfinance.info
# → Fallback : médiane globale si secteur introuvable
# =============================================================================

def impute_missing_esg(esg_dict, full_universe):
    """
    Complète les scores ESG manquants par médiane sectorielle.
    Retourne un dictionnaire complet couvrant tout full_universe.
    """
    missing = [t for t in full_universe if t not in esg_dict]
    
    if not missing:
        print("✓ Aucun ticker manquant — aucune imputation nécessaire")
        return esg_dict
    
    print(f"  {len(missing)} tickers sans score ESG : {missing}")
    print(f"  Récupération des secteurs via yfinance...\n")
    
    # Médiane globale comme fallback ultime
    global_median = np.median(list(esg_dict.values()))
    
    # Construire les médianes par secteur depuis les tickers déjà couverts
    # On utilise yfinance.info pour les tickers connus pour avoir leurs secteurs
    sector_scores = {}
    for ticker, score in esg_dict.items():
        if ticker in full_universe:
            try:
                sector = yf.Ticker(ticker).info.get("sector", None)
                if sector:
                    if sector not in sector_scores:
                        sector_scores[sector] = []
                    sector_scores[sector].append(score)
            except:
                continue
    
    sector_medians = {
        sector: np.median(scores) 
        for sector, scores in sector_scores.items()
    }
    
    # Imputer les manquants
    imputed = {}
    for ticker in missing:
        try:
            sector = yf.Ticker(ticker).info.get("sector", None)
            score  = sector_medians.get(sector, global_median)
            source = f"médiane secteur '{sector}'" if sector in sector_medians \
                     else "médiane globale"
        except:
            score  = global_median
            source = "médiane globale (erreur yfinance)"
        
        imputed[ticker] = score
        print(f"  {ticker:6s} → {score:.1f}  ({source})")
    
    esg_complete = {**esg_dict, **imputed}
    
    print(f"\n✓ Couverture finale : {len([t for t in full_universe if t in esg_complete])}"
          f"/{len(full_universe)} tickers")
    
    return esg_complete

esg_scores_complete = impute_missing_esg(esg_scores_raw, FULL_UNIVERSE)


# =============================================================================
#  NEGATIVE SCREENING ESG
# On retire les tickers avec un score de risque ESG trop élevé
# Seuil : percentile 75 → on garde les 75% meilleurs de l'univers
# =============================================================================

ESG_PERCENTILE_CUTOFF = 75

def build_esg_universe(full_universe, esg_scores_complete, percentile_cutoff=75):
    """
    Filtre l'univers investissable en retirant les pires scores ESG.
    
    Paramètres
    ----------
    full_universe       : list  — univers de départ
    esg_scores_complete : dict  — {ticker: esg_risk_score}
    percentile_cutoff   : int   — ex: 75 = on retire le 25% le plus risqué
    
    Retour
    ------
    FULL_UNIVERSE_ESG : list — univers filtré
    excluded          : list — tickers retirés
    threshold         : float — score max autorisé
    """
    # Scores de tous les tickers de l'univers
    scores_in_universe = {
        t: esg_scores_complete[t] 
        for t in full_universe 
        if t in esg_scores_complete
    }
    
    # Calcul du seuil de coupure
    threshold = np.percentile(list(scores_in_universe.values()), percentile_cutoff)
    
    # Filtrage
    universe_esg = [
        t for t in full_universe 
        if scores_in_universe.get(t, 0) <= threshold
    ]
    excluded = [
        t for t in full_universe 
        if scores_in_universe.get(t, 0) > threshold
    ]
    
    # Statistiques
    mean_before = np.mean(list(scores_in_universe.values()))
    mean_after  = np.mean([scores_in_universe[t] for t in universe_esg])
    
    print("=" * 55)
    print("NEGATIVE SCREENING ESG")
    print("=" * 55)
    print(f"  Percentile de coupure    : {percentile_cutoff}%")
    print(f"  Score max autorisé       : {threshold:.1f}")
    print(f"  Univers original         : {len(full_universe)} tickers")
    print(f"  Univers ESG              : {len(universe_esg)} tickers")
    print(f"  Tickers exclus           : {len(excluded)}")
    print(f"  Score ESG moyen avant    : {mean_before:.1f}")
    print(f"  Score ESG moyen après    : {mean_after:.1f}  ← amélioration")
    print(f"\n  Tickers exclus (ESG trop risqué):")
    for t in sorted(excluded):
        print(f"    {t:6s} → score {scores_in_universe[t]:.1f}")
    print("=" * 55)
    
    return universe_esg, excluded, threshold


FULL_UNIVERSE_ESG, EXCLUDED_TICKERS, ESG_THRESHOLD = build_esg_universe(
    full_universe=FULL_UNIVERSE,
    esg_scores_complete=esg_scores_complete,
    percentile_cutoff=ESG_PERCENTILE_CUTOFF
)

print(f"\n✓ FULL_UNIVERSE_ESG prêt : {len(FULL_UNIVERSE_ESG)} tickers")

# =============================================================================
# FILTRE DE LIQUIDITÉ SUR L'UNIVERS ESG
# Input  : FULL_UNIVERSE_ESG  
# Output : stable_tickers_esg 
# Remplace stable_tickers partout dans la suite du notebook
# =============================================================================

ESTIMATION_WINDOW_DAYS = 252

cal_days   = int(ESTIMATION_WINDOW_DAYS * 365 / 252) + 30
end_date   = config.get_today()
start_date = end_date - pd.Timedelta(days=cal_days)

print(f"Téléchargement des prix pour {len(FULL_UNIVERSE_ESG)} tickers (univers ESG filtré)...")
print(f"  Fenêtre : {start_date.date()} à {end_date.date()}")

prices_univ_esg = yf.download(
    FULL_UNIVERSE_ESG,
    start=start_date.strftime("%Y-%m-%d"),
    end=(end_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    auto_adjust=True,
    progress=False
)["Close"]

# Filtre de continuité 
threshold_liq  = 0.95
n_trading_days = len(prices_univ_esg)
valid_counts   = prices_univ_esg.notna().sum()
stable_esg     = valid_counts[valid_counts >= threshold_liq * n_trading_days].index.tolist()

# Filtre de tradabilité — dernier prix disponible
last_prices  = prices_univ_esg.iloc[-1]
tradable_esg = last_prices.dropna().index.tolist()

# Intersection : stable ET tradable ET ESG
stable_tickers_esg = sorted(set(stable_esg) & set(tradable_esg))

print(f"\nRésultats :")
print(f"  Tickers continus  ({threshold_liq:.0%}) : {len(stable_esg)}")
print(f"  Tickers tradables (dernier prix dispo) : {len(tradable_esg)}")
print(f"  stable_tickers_esg (continu + tradable + ESG) : {len(stable_tickers_esg)}")
