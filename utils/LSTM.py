"""
utils/LSTM.py — Modèle LSTM de clustering hiérarchique pour allocation de portefeuille.

Architecture :
  LSTMGatingAllocatorLongOnly
    ├── Encodeur LSTM (input_dim × hidden) — capture la dynamique temporelle
    ├── Tête gating (hidden → K softmax) — probabilités de K régimes de marché
    └── K têtes de portefeuille (hidden → n_assets softmax) — poids par régime
    → Allocation finale = somme pondérée des K portefeuilles par les prob. de régime

Objectif d'entraînement (walk-forward, minimisation) :
  L = −sharpe_approx + λ_var × variance_ex_ante
                     + λ_to × turnover_coût
                     + λ_beta × budget_risque_sectoriel
                     + λ_vol_def × exposition_vol_actifs_en_régime_défensif

  λ_vol_def : quand le gating détecte un régime défensif (baisse probable),
              penalise les poids concentrés sur des actifs à forte variance
              individuelle → le modèle apprend à se réfugier dans les actifs
              les moins volatils.

Hyperparamètres (modifiables dans ce fichier) :
  L=60 (seq), COV_LB=120 (cov window), K=3 (régimes), hidden=128
  train=1260j / val=252j / test=21j / step=21j  (walk-forward)

Fonctions exposées au notebook :
  download_clustering_state_features — VIX, YC, MktCap, Momentum, Liquidity
  walk_forward_splits                — découpe de l'index temporel
  train_one_split_clustering         — entraîne sur un split (train/val)
  fit_scaler_train_only              — StandardScaler sans fuite OOS
  _calibrate_b_vec_from_train_loader — calibration des variances de référence

Note : ce fichier ne télécharge AUCUNE donnée à l'import.
       Les données (state features, returns) sont chargées par les cellules notebook.
"""

# =============================================================================
# Imports
# =============================================================================

import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from utils import config
from utils.data import fetch_fred_series, compute_stock_characteristics
from utils.screening import FULL_UNIVERSE_ESG, sector_map_csv

print(f"PyTorch version: {torch.__version__}")
print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")


# =============================================================================
# Configuration du modèle de clustering (univers élargi: tous les stocks)
# =============================================================================

# Date de départ - reculée à 2013 pour capturer le crash pétrolier/China 2014-16
# et 2018 Q4 dans les premières fenêtres de training, sans sacrifier trop de
# tickers modernes. Avec un seuil de 95% de données disponibles sur la période
# (voir cellule de preprocessing), les tickers IPO'd après ~mi-2013 sont
# retirés : SHOP (2015), PYPL (2015), MRNA (2018), ZM/UBER (2019), ABNB (2020).
# META (2012) et TSLA (2010) sont conservés. Biais de survivance et filtre ESG
# anachroniques (scores actuels appliqués au passé) à documenter dans le rapport.
CLUSTERING_START = "2013-01-01"

# CLUSTERING_ASSETS sera déterminé dynamiquement dans la cellule de données
# en filtrant FULL_UNIVERSE_ESG pour les stocks avec données suffisantes

# Paramètres LSTM
L = 60            # longueur de séquence LSTM
COV_LB = 120      # lookback pour covariance
K = 3             # nombre de régimes (gating)
b_vec = [1e-4, 3e-4, 6e-4]   # fallback: variance journaliere (defensif/neutre/agressif)
hidden = 128      # augmenté pour supporter le plus grand nombre d'actifs
temperature = 1.0

# Entraînement
# Avec CLUSTERING_START=2008 et lt_rev_window=756 (~3 ans), df_clustering
# commence effectivement vers ~2011. Avec train=5y + val=1y, la première
# fenêtre OOS tombe autour de ~2017, ce qui laisse ~8 ans de backtest actif
# couvrant 2018 Q4, COVID, 2022, 2023-24.
train_days = 1260  # ~5 ans
val_days = 252     # ~1 an
test_days = 21     # ~1 mois OOS
step_days = 21     # refit mensuel
batch_size = 64    # réduit pour la plus grande dimensionnalité
epochs = 10
lr = 1e-3
lam_var = 1.0
lam_to = 0.05     # pénalité turnover (important avec beaucoup d'actifs)
lam_beta = 0.05   # pénalité budget de risque: légère pour garder de la liberté OOS
lam_vol_def = 0.5 # pénalité volatilité individuelle en régime défensif (baisse détectée)

# Index du régime défensif dans b_vec (0 = variance cible la plus basse)
DEFENSIVE_REGIME_IDX = 0
# Seuil de probabilité à partir duquel le tilt low-vol est appliqué en inférence
DEFENSIVE_TILT_THRESHOLD = 0.40

# Seed globale pour rendre les runs LSTM reproductibles
import random
SEED = 44
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Configuration chargée. Device: {device}")
print(f"  Univers: stocks de FULL_UNIVERSE_ESG avec données depuis {CLUSTERING_START}")
print(f"  Hidden: {hidden}, K: {K}, L: {L}, batch: {batch_size}")
print(f"  Tilt low-vol: λ_vol_def={lam_vol_def}, seuil inférence={DEFENSIVE_TILT_THRESHOLD}")


# =============================================================================
# Téléchargement des State Features
# =============================================================================

def download_clustering_state_features(start_date=CLUSTERING_START, end_date=None):
    """Télécharge VIX, YC, Market Cap, Momentum, Liquidity"""
    print("Téléchargement des state features pour clustering...")

    # VIX
    VIX = yf.download("^VIX", start=start_date, end=end_date, auto_adjust=True, progress=False)["Close"].squeeze()

    # S&P 500
    SPX = yf.download("^GSPC", start=start_date, end=end_date, auto_adjust=False, progress=False)["Adj Close"].squeeze()
    MktCap_sqrt = np.sqrt(SPX)
    Momentum = np.log(SPX).diff(252) - np.log(SPX).diff(21)

    # SPY volume
    SPY_VOL = yf.download("SPY", start=start_date, end=end_date, auto_adjust=True, progress=False)["Volume"].squeeze()
    Liquidity = np.log(SPY_VOL)

    # Yield Curve
    fred_rates = fetch_fred_series(["DGS10", "DTB3"], start_date=start_date, end_date=end_date)
    DGS10 = fred_rates["DGS10"].ffill()
    DTB3 = fred_rates["DTB3"].ffill()
    YC = DGS10.diff() - DTB3.diff()

    # Combiner
    xt = pd.concat([VIX, YC, MktCap_sqrt, Momentum, Liquidity], axis=1)
    xt.columns = ["VIX", "YC", "MktCap_sqrt", "Momentum", "Liquidity"]
    xt = xt.dropna()

    print(f"State features: {len(xt)} observations ({xt.index.min()} a {xt.index.max()})")
    return xt



# =============================================================================
# Dataset pour LSTM (Long-Only, avec shrinkage covariance)
# =============================================================================

class SeqPortfolioDataset(Dataset):
    def __init__(self, X: pd.DataFrame, R: pd.DataFrame, L: int = 60, cov_lookback: int = 120):
        assert X.index.equals(R.index), "X and R must share the same DatetimeIndex"
        self.dates = X.index
        self.X = X.values.astype(np.float32)
        self.R = R.values.astype(np.float32)
        self.L = L
        self.cov_LB = cov_lookback
        self.n_assets = self.R.shape[1]
        self.idxs = np.arange(max(L, cov_lookback) + 1, len(self.dates) - 1)

    def __len__(self):
        return len(self.idxs)

    def _mu_sigma(self, t: int):
        R_win = self.R[t - self.cov_LB + 1 : t + 1]
        mu = R_win.mean(axis=0).astype(np.float32)
        Sigma = np.cov(R_win, rowvar=False).astype(np.float32)
        if Sigma.ndim == 0:
            Sigma = Sigma.reshape(1, 1)
        p = Sigma.shape[0]
        n = R_win.shape[0]
        # Shrinkage vers identité mise à l'échelle quand n < p (matrice singulière)
        if n < p:
            trace_S = np.trace(Sigma)
            target = (trace_S / p) * np.eye(p, dtype=np.float32)
            shrinkage = min(1.0, max(0.1, (p - n) / (n * p)))
            Sigma = (1 - shrinkage) * Sigma + shrinkage * target
        # Ridge pour garantir la positivité
        Sigma += np.eye(p, dtype=np.float32) * 1e-6
        return mu, Sigma

    def __getitem__(self, i: int):
        t = int(self.idxs[i])
        X_seq_t   = self.X[t - self.L + 1 : t + 1]
        X_seq_tm1 = self.X[(t - 1) - self.L + 1 : (t - 1) + 1]
        r_next = self.R[t + 1]
        mu_t,   Sig_t   = self._mu_sigma(t)
        mu_tm1, Sig_tm1 = self._mu_sigma(t - 1)
        return (
            torch.from_numpy(X_seq_t),
            torch.from_numpy(X_seq_tm1),
            torch.from_numpy(r_next),
            torch.from_numpy(mu_t),
            torch.from_numpy(Sig_t),
            torch.from_numpy(mu_tm1),
            torch.from_numpy(Sig_tm1),
        )

print(f"Dataset class définie (avec shrinkage covariance pour univers élargi)")


# =============================================================================
# Modèle LSTM avec Gating (Long-Only)
# =============================================================================

def softmax_allocation(scores: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Allocation long-only via softmax. scores: (B, N) → poids: (B, N), sum=1."""
    return torch.softmax(scores / temperature, dim=-1)


class LSTMGatingAllocatorLongOnly(nn.Module):
    def __init__(self, d: int, hidden: int, K: int, n_assets: int, b_vec, temperature: float = 1.0):
        super().__init__()
        self.K = K
        self.n_assets = n_assets
        self.temperature = temperature
        # Cibles de variance journalière par régime (défensif / neutre / agressif)
        self.register_buffer("var_targets", torch.tensor(b_vec, dtype=torch.float32))

        # Encodeur séquentiel
        self.lstm = nn.LSTM(input_size=d, hidden_size=hidden, num_layers=2, batch_first=True)

        # Projection partagée avant les deux branches
        self.proj = nn.Linear(hidden, hidden)
        self.ln = nn.LayerNorm(hidden)

        # Branche gating: probabilités de régime → budget de risque
        self.gate = nn.Linear(hidden, K)

        # Branche allocation: une tête par régime, combinées par gamma
        self.alloc_heads = nn.ModuleList([nn.Linear(hidden, n_assets) for _ in range(K)])

    def forward(self, X_seq: torch.Tensor):
        # Temporal pooling: dernière sortie + moyenne séquentielle
        out, (h, _) = self.lstm(X_seq)        # out: (B, L, hidden)
        h_last = h[-1]                         # (B, hidden)
        h_mean = out.mean(dim=1)               # (B, hidden)
        h_summary = h_last + h_mean            # résumé plus stable

        # Projection partagée
        z = torch.relu(self.proj(h_summary))
        z = self.ln(z)

        # Gating: probabilités de régime
        gamma = torch.softmax(self.gate(z), dim=-1)          # (B, K)
        risk_budget = (gamma * self.var_targets).sum(dim=-1)  # (B,)

        # Allocation par régime: chaque tête produit des poids spécialisés
        w_per_regime = torch.stack([
            softmax_allocation(head(z), temperature=self.temperature)
            for head in self.alloc_heads
        ], dim=1)                                             # (B, K, N)

        # Combinaison pondérée par gamma → allocation finale
        w = (gamma.unsqueeze(-1) * w_per_regime).sum(dim=1)   # (B, N)

        return w, gamma, risk_budget


def portfolio_objective_longonly(
    w_t,
    w_tm1,
    r_next,
    Sigma_t,
    risk_budget,
    gamma=None,
    lam_var=1.0,
    lam_to=0.0,
    lam_beta=0.0,
    lam_vol_def=0.0,
    defensive_regime_idx=0,
):
    # Rendement espéré du portefeuille
    rp_next = (w_t * r_next).sum(dim=-1)
    loss_ret = -rp_next.mean()

    # Variance du portefeuille: w' Sigma w
    var = (w_t.unsqueeze(1) @ Sigma_t @ w_t.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    var = var.clamp(min=1e-8)   # stabilité numérique
    loss_var = var.mean()

    # Turnover L1 vs allocation précédente
    turnover = (w_t - w_tm1).abs().sum(dim=-1)
    loss_to = turnover.mean()

    # Pénalité budget de risque: on veut var ≈ risk_budget
    # Note: lam_var (=1.0) domine lam_beta (=0.05), donc la variance est d'abord
    # minimisée globalement, et le risk budget agit comme régulariseur secondaire
    # qui module le niveau cible selon le régime détecté.
    risk_budget_penalty = ((var - risk_budget) ** 2).mean()

    # Pénalité low-vol en régime défensif :
    # Quand gamma[:,defensive_regime_idx] est élevé (baisse de marché probable),
    # on pénalise les poids concentrés sur des actifs à forte variance individuelle.
    # Cela incite le modèle à se réfugier dans les actifs les moins volatils
    # en période de stress, sans contraindre les allocations en régime normal.
    loss_vol_def = torch.tensor(0.0, device=w_t.device)
    if gamma is not None and lam_vol_def > 0.0:
        # Variance individuelle de chaque actif (diagonale de Sigma)
        per_asset_var = torch.diagonal(Sigma_t, dim1=-2, dim2=-1)   # (B, N)
        # Probabilité du régime défensif pour chaque élément du batch
        gamma_def = gamma[:, defensive_regime_idx]                   # (B,)
        # Pénalité = prob_défensif × Σ_i (poids_i × variance_i)
        # Plus gamma_def est élevé, plus on pénalise les actifs volatils
        loss_vol_def = (gamma_def.unsqueeze(1) * w_t * per_asset_var).sum(dim=-1).mean()

    return (loss_ret
            + lam_var * loss_var
            + lam_to * loss_to
            + lam_beta * risk_budget_penalty
            + lam_vol_def * loss_vol_def)

print("✓ Modèle LSTM défini")


# =============================================================================
# Fonctions d'entraînement
# =============================================================================

def _subset_ids_for_range(dataset, lo, hi):
    return [i for i in range(len(dataset)) if lo <= dataset.idxs[i] < hi]

def _calibrate_b_vec_from_train_loader(train_loader, n_assets):
    # Calibration sur TRAIN uniquement avec un portefeuille équipondéré.
    # On mesure la variance réalisée w'Σw pour fixer des cibles réalistes.
    var_values = []
    w_eq = torch.ones(n_assets, device=device, dtype=torch.float32) / float(n_assets)

    with torch.no_grad():
        for _, _, _, _, Sig_t, _, _ in train_loader:
            Sig_t = Sig_t.to(device)
            w_batch = w_eq.unsqueeze(0).expand(Sig_t.size(0), -1)
            var_t = (w_batch.unsqueeze(1) @ Sig_t @ w_batch.unsqueeze(-1)).squeeze(-1).squeeze(-1)
            var_values.append(var_t.detach().cpu().numpy())

    if not var_values:
        return None

    var_values = np.concatenate(var_values)
    q50 = float(max(np.quantile(var_values, 0.50), 1e-8))

    # Multiplicateurs autour de la médiane: défensif / neutre / agressif
    b_low = 0.8 * q50    # régime défensif: 20% sous la médiane
    b_mid = 1.2 * q50    # régime neutre: 20% au-dessus
    b_high = 2.5 * q50   # régime agressif: 2.5x la médiane
    b_vec = [float(b_low), float(b_mid), float(b_high)]

    print("q50:", q50)
    print("Adjusted b_vec:", b_vec)
    return b_vec

def train_one_split_clustering(X_scaled_split, R_split, train_range, val_range):
    dataset = SeqPortfolioDataset(X_scaled_split, R_split, L=L, cov_lookback=COV_LB)
    train_ids = _subset_ids_for_range(dataset, train_range.start, train_range.stop)
    val_ids   = _subset_ids_for_range(dataset, val_range.start, val_range.stop)

    if len(train_ids) == 0 or len(val_ids) == 0:
        return None, None

    train_loader = DataLoader(Subset(dataset, train_ids), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader   = DataLoader(Subset(dataset, val_ids),   batch_size=batch_size, shuffle=False, drop_last=False)

    n_assets = R_split.shape[1]

    # Calibration empirique de b_vec sur TRAIN (centrée sur q50 de variance équipondérée)
    calibrated_b_vec = _calibrate_b_vec_from_train_loader(
        train_loader,
        n_assets=n_assets,
    )
    if calibrated_b_vec is None:
        calibrated_b_vec = list(b_vec)

    model = LSTMGatingAllocatorLongOnly(
        d=X_scaled_split.shape[1], hidden=hidden, K=K, n_assets=n_assets,
        b_vec=calibrated_b_vec, temperature=temperature
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = float("inf")
    best_state = None
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        train_var_means = []
        train_rb_means = []
        train_penalties = []

        for X_t, X_tm1, r_next, _, Sig_t, _, _ in train_loader:
            X_t, X_tm1 = X_t.to(device), X_tm1.to(device)
            r_next, Sig_t = r_next.to(device), Sig_t.to(device)
            w_t, gamma_t, risk_budget = model(X_t)
            w_tm1, _, _ = model(X_tm1)
            loss = portfolio_objective_longonly(
                w_t,
                w_tm1.detach(),
                r_next,
                Sig_t,
                risk_budget,
                gamma=gamma_t,                          # régimes détectés → tilt low-vol
                lam_var=lam_var,
                lam_to=lam_to,
                lam_beta=lam_beta,
                lam_vol_def=lam_vol_def,                # pénalité volatilité en régime défensif
                defensive_regime_idx=DEFENSIVE_REGIME_IDX,
            )
            # Logging pour contrôler l'échelle var vs risk_budget
            with torch.no_grad():
                var_batch = (w_t.unsqueeze(1) @ Sig_t @ w_t.unsqueeze(-1)).squeeze(-1).squeeze(-1)
                pen_batch = ((var_batch - risk_budget) ** 2).mean()
                train_var_means.append(var_batch.mean().item())
                train_rb_means.append(risk_budget.mean().item())
                train_penalties.append(pen_batch.item())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        model.eval()
        vlosses = []
        with torch.no_grad():
            for X_t, X_tm1, r_next, _, Sig_t, _, _ in val_loader:
                X_t, X_tm1 = X_t.to(device), X_tm1.to(device)
                r_next, Sig_t = r_next.to(device), Sig_t.to(device)
                w_t, gamma_t, risk_budget = model(X_t)
                w_tm1, _, _ = model(X_tm1)
                vloss = portfolio_objective_longonly(
                    w_t,
                    w_tm1,
                    r_next,
                    Sig_t,
                    risk_budget,
                    gamma=gamma_t,
                    lam_var=lam_var,
                    lam_to=lam_to,
                    lam_beta=lam_beta,
                    lam_vol_def=lam_vol_def,
                    defensive_regime_idx=DEFENSIVE_REGIME_IDX,
                )
                vlosses.append(vloss.item())

        val_loss = float(np.mean(vlosses)) if len(vlosses) else float("inf")

        if (ep == 1) or (ep % 2 == 0) or (ep == epochs):
            mean_var = float(np.mean(train_var_means)) if train_var_means else float('nan')
            mean_rb = float(np.mean(train_rb_means)) if train_rb_means else float('nan')
            mean_pen = float(np.mean(train_penalties)) if train_penalties else float('nan')
            print(f"  [ep {ep:02d}] var_mean={mean_var:.6e} | rb_mean={mean_rb:.6e} | rb_penalty={mean_pen:.6e} | val_loss={val_loss:.6e}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 3:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, dataset

print("✓ Fonctions d'entraînement définies")


# =============================================================================
# Entraînement walk-forward du modèle de clustering
# =============================================================================

def walk_forward_splits(dates, train_days=1260, val_days=252, test_days=21, step_days=21):
    splits = []
    n = len(dates)
    start = 0
    while True:
        tr_end = start + train_days
        va_end = tr_end + val_days
        te_end = va_end + test_days
        if te_end >= n:
            break
        splits.append((start, tr_end, va_end, te_end))
        start += step_days
    return splits

def fit_scaler_train_only(X_df, train_idx):
    scaler = StandardScaler()
    scaler.fit(X_df.iloc[train_idx])
    return scaler



# On corrige les portefeuilles irréalistes en imposant des contraintes : 1% <= poids <= 10% par actif sélectionné.
# Cela implique automatiquement un portefeuille entre 10 et 100 titres (max 100 avec 1%, min 10 avec 10%).
# D’abord, on sélectionne les K plus gros poids du modèle (ex: K=50) pour contrôler explicitement le nombre de titres.
# Ensuite, on projette ces K poids sur la “simplexe bornée” : x = clip(v - tau, w_min, w_max) afin de respecter les bornes.
# Le paramètre tau est trouvé par bissection pour que la somme des poids après bornage soit exactement 1 (100%).

# ============================================================
# 1) Projection sur la "simplexe bornée"
#    Objectif : trouver des poids x tels que :
#      - somme(x) = 1
#      - w_min <= x_i <= w_max
#    C’est la façon la plus propre d’imposer : 1% min et 10% max.
# ============================================================
def projection_simplexe_bornee(v, w_min=0.01, w_max=0.10, somme=1.0,
                               max_iter=200, tol=1e-12):
    """
    On prend un vecteur v (poids "bruts") et on le projette sur l'ensemble :
      { x | sum(x)=somme et w_min <= x_i <= w_max }.
    Méthode : dichotomie (bisection) sur un multiplicateur (tau).
    """

    v = np.asarray(v, dtype=float)

    # bornes inf/sup sous forme de vecteurs (même taille que v)
    l = np.full_like(v, w_min, dtype=float) 
    u = np.full_like(v, w_max, dtype=float)

    # bornes pour tau : on veut que sum(clip(v - tau)) encadre "somme"
    lo = v.min() - u.max()
    hi = v.max() - l.min()

    for _ in range(max_iter):
        tau = (lo + hi) / 2.0
        x = np.clip(v - tau, l, u)     # impose w_min <= x_i <= w_max
        sx = x.sum()

        # si on est assez proche de la somme voulue, on arrête
        if abs(sx - somme) <= tol:
            break

        # si la somme est trop grande, on augmente tau (donc on diminue x)
        if sx > somme:
            lo = tau
        else:
            hi = tau

    # solution finale
    x = np.clip(v - (lo + hi) / 2.0, l, u)

    # correction numérique : on renormalise très légèrement
    x = x * (somme / x.sum())
    return x


# ============================================================
# 2) Fonction principale : impose les contraintes "projet"
#    Contraintes demandées :
#      - 1% minimum par actif sélectionné  -> max 100 titres
#      - 10% maximum par actif            -> min 10 titres
#    En pratique, on choisit un nombre cible K (ex: 50)
#    pour avoir un portefeuille stable d'un jour à l'autre.
# ============================================================
def appliquer_contraintes_poids_long_only(
    poids: pd.Series,
    w_min=0.01, w_max=0.10,
    k_cible=50, k_min=10, k_max=100
) -> pd.Series:
    """
    Entrée : Series 'poids' (index = tickers, valeurs = poids bruts du modèle)
    Sortie : Series avec :
      - long-only (pas de poids négatifs)
      - exactement K titres actifs (K dans [k_min, k_max])
      - w_min <= poids <= w_max sur les titres actifs
      - somme des poids = 1
    """

    # 1) Nettoyage : NaN -> 0, et on coupe les poids négatifs (long-only)
    w = poids.copy().astype(float).fillna(0.0)
    w[w < 0] = 0.0

    # 2) Choix du nombre de titres K (on fixe une cible stable)
    K = int(np.clip(k_cible, k_min, k_max))

    # 3) Sécurité : si l'univers a moins de titres que K
    K = min(K, len(w))
    # si on peut, on garantit au moins k_min titres
    if len(w) >= k_min:
        K = max(K, k_min)

    # 4) On sélectionne les K plus gros poids (sinon tu peux avoir 600 titres)
    top = w.sort_values(ascending=False).head(K)

    # 5) Si tout est nul (cas rare), fallback égal-pondéré
    if top.sum() <= 0:
        top[:] = 1.0 / len(top)
        out = pd.Series(0.0, index=w.index)
        out.loc[top.index] = top
        return out

    # 6) Projection : impose simultanément w_min, w_max et somme=1
    x = projection_simplexe_bornee(top.values, w_min=w_min, w_max=w_max, somme=1.0)
    top_contraint = pd.Series(x, index=top.index)

    # 7) On remet dans un vecteur complet (les autres titres = 0)
    out = pd.Series(0.0, index=w.index)
    out.loc[top_contraint.index] = top_contraint

    return out


# =============================================================================
# Génération des poids du prochain jour + vendredi précédent (prev_weights)
# =============================================================================

# Contrôle sectoriel simple et robuste.
# On utilise les secteurs du CSV ESG pour éviter des appels API au moment du run.
SECTOR_CONTROL_ENABLED = True
SECTOR_MAX_WEIGHT = 0.25
SECTOR_UNKNOWN_LABEL = "Unknown"


def appliquer_cap_sectoriel_long_only(weights_dict, sector_map, max_sector_weight=0.25,
                                      unknown_label="Unknown", max_iter=20, tol=1e-10):
    """
    Applique un hard cap sectoriel sur des poids long-only déjà normalisés (ou quasi).

    Logique:
    1) cap des secteurs > max_sector_weight (sauf Unknown)
    2) redistribution du surplus vers les secteurs sous cap
    3) renormalisation finale
    """
    w = pd.Series(weights_dict, dtype=float).fillna(0.0).clip(lower=0.0)
    if w.sum() <= tol:
        return weights_dict, {"applied": False, "reason": "weights_sum_zero"}

    w = w / w.sum()
    sectors = w.index.to_series().map(lambda t: sector_map.get(t, unknown_label))

    sector_before = w.groupby(sectors).sum().sort_values(ascending=False)

    for _ in range(max_iter):
        sector_sum = w.groupby(sectors).sum()
        violating = [s for s, v in sector_sum.items() if (s != unknown_label and v > max_sector_weight + tol)]
        if not violating:
            break

        surplus = 0.0

        # 1) cap des secteurs en dépassement
        for sec in violating:
            idx = sectors[sectors == sec].index
            current = float(w.loc[idx].sum())
            target = float(max_sector_weight)
            if current <= target + tol:
                continue

            factor = target / current
            reduced = w.loc[idx] * factor
            surplus += float((w.loc[idx] - reduced).sum())
            w.loc[idx] = reduced

        # 2) redistribution du surplus vers secteurs sous cap (Unknown toujours éligible)
        sector_sum = w.groupby(sectors).sum()
        eligible_mask = sectors.map(lambda s: (s == unknown_label) or (sector_sum.get(s, 0.0) < max_sector_weight - tol))
        eligible = w[eligible_mask]

        if eligible.sum() <= tol:
            # Cas limite: personne sous cap -> on garde la normalisation
            break

        w.loc[eligible.index] += surplus * (eligible / eligible.sum())

    w = w.clip(lower=0.0)
    w = w / w.sum()

    sector_after = w.groupby(sectors).sum().sort_values(ascending=False)
    diagnostics = {
        "applied": True,
        "max_sector_weight": float(max_sector_weight),
        "n_sectors": int(sector_after.shape[0]),
        "max_sector_before": float(sector_before.max()) if len(sector_before) else 0.0,
        "max_sector_after": float(sector_after.max()) if len(sector_after) else 0.0,
        "top_sectors_after": {k: float(v) for k, v in sector_after.head(5).items()}
    }

    return {k: float(v) for k, v in w.items()}, diagnostics


def resume_exposition_sectorielle(weights_dict, sector_map, unknown_label="Unknown", top_n=5):
    """Retourne l'exposition agrégée par secteur pour diagnostics rapides."""
    w = pd.Series(weights_dict, dtype=float).fillna(0.0)
    if w.sum() <= 0:
        return pd.Series(dtype=float)
    w = w / w.sum()
    sectors = w.index.to_series().map(lambda t: sector_map.get(t, unknown_label))
    return w.groupby(sectors).sum().sort_values(ascending=False).head(top_n)


def infer_clustering_weights(last_model, last_scaler, xt_aligned, R_aligned, target_date=None):
    """
    Forward pass LSTM pour une date donnée (pas de re-training).

    Paramètres
    ----------
    last_model   : LSTMGatingAllocatorLongOnly — modèle entraîné (issu du walk-forward)
    last_scaler  : StandardScaler — scaler ajusté sur le dernier split train
    xt_aligned   : pd.DataFrame — state features alignées (index = dates)
    R_aligned    : pd.DataFrame — returns alignés (colonnes = r_TICKER)
    target_date  : date ou None — si None, utilise la dernière date disponible

    Retourne un dict {ticker: poids} ou None si le modèle est indisponible.
    """
    if last_model is None or last_scaler is None:
        return None

    last_model.eval()

    # Sélectionner la fenêtre de séquence de longueur L avant la date cible
    if target_date is None:
        X_raw = xt_aligned.iloc[-L:]
    else:
        ts = pd.Timestamp(target_date)
        mask = xt_aligned.index <= ts
        if mask.sum() < L:
            return None
        X_raw = xt_aligned.loc[mask].iloc[-L:]

    # Standardiser avec le scaler du dernier split (sans fuite OOS)
    X_scaled = pd.DataFrame(
        last_scaler.transform(X_raw),
        index=X_raw.index,
        columns=X_raw.columns
    )
    X_tensor = torch.tensor(X_scaled.values.astype(np.float32)).unsqueeze(0).to(device)

    with torch.no_grad():
        w_out, gamma_out, _ = last_model(X_tensor)

    # Probabilités de régime (K valeurs, somment à 1)
    gamma_np = gamma_out.cpu().numpy().squeeze(0)        # (K,)
    gamma_defensive = float(gamma_np[DEFENSIVE_REGIME_IDX])
    dominant_regime = int(np.argmax(gamma_np))
    print(f"  Régimes γ: défensif={gamma_np[0]:.3f} | neutre={gamma_np[1]:.3f} | agressif={gamma_np[2]:.3f} "
          f"→ dominant={'défensif' if dominant_regime==0 else ('neutre' if dominant_regime==1 else 'agressif')}")

    w_np = w_out.cpu().numpy().squeeze(0)
    # Appliquer les contraintes min=1%/max=10% sur les K meilleurs poids
    w_series = pd.Series(w_np, index=R_aligned.columns, name="weight")
    w_series = appliquer_contraintes_poids_long_only(
        w_series, w_min=0.01, w_max=0.10, k_cible=50, k_min=10, k_max=100
    )

    weights_dict = {col.replace('r_', ''): float(w) for col, w in w_series.items()}

    # -------------------------------------------------------------------------
    # Tilt low-vol en régime défensif (post-processing)
    # Si la probabilité du régime défensif dépasse le seuil, on tilte
    # les poids vers les actifs les moins volatils du portefeuille courant.
    # Formule: w_new = (1-α)*w_modèle + α*w_inverse-vol
    # avec α = min(gamma_défensif * 0.8, 0.50) — tilt max de 50%.
    # -------------------------------------------------------------------------
    if gamma_defensive > DEFENSIVE_TILT_THRESHOLD:
        # Volatilité réalisée par actif (fenêtre COV_LB jours)
        recent_rets = R_aligned.iloc[-COV_LB:]
        asset_vol = recent_rets.std()
        asset_vol.index = [c.replace('r_', '') for c in asset_vol.index]

        # Actifs actifs dans le portefeuille (poids > 0)
        active_tickers = [t for t, w in weights_dict.items() if w > 1e-6]
        if active_tickers:
            # Volatilités des actifs actifs
            vols = np.array([float(asset_vol.get(t, float(asset_vol.mean()))) for t in active_tickers])
            current_w = np.array([weights_dict[t] for t in active_tickers])

            # Poids inverse-volatilité (normalisés à 1 sur les actifs actifs)
            inv_vol = 1.0 / (vols + 1e-8)
            inv_vol_w = inv_vol / inv_vol.sum()

            # Intensité du tilt : proportionnelle à gamma_défensif, max 50%
            alpha = min(gamma_defensive * 0.8, 0.50)

            # Mélange convexe : les deux vecteurs somment à 1 → résultat aussi
            blended = (1.0 - alpha) * current_w + alpha * inv_vol_w

            for t, w_new in zip(active_tickers, blended):
                weights_dict[t] = float(w_new)

            print(f"  Tilt low-vol appliqué: α={alpha:.2f} (γ_défensif={gamma_defensive:.3f})")

    # Contrôle sectoriel optionnel : hard cap par secteur
    if SECTOR_CONTROL_ENABLED:
        weights_dict, sector_diag = appliquer_cap_sectoriel_long_only(
            weights_dict,
            sector_map=sector_map_csv,
            max_sector_weight=SECTOR_MAX_WEIGHT,
            unknown_label=SECTOR_UNKNOWN_LABEL,
        )

    return weights_dict


