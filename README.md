# Quantitative Multi-Sleeve Portfolio Project

## English

### Overview
This project is a quantitative portfolio research pipeline built around three sleeves:
- an equity sleeve based on **Fama-French / Fama-MacBeth**
- a **LSTM clustering** sleeve
- a **bond sleeve** driven by curve, trend, and volatility signals

It is designed as a research and backtesting environment rather than a production trading system.

### Goal
The objective is to combine several portfolio construction methods inside one modular framework while keeping the logic readable and reusable.

Main ideas:
- combine several sources of alpha
- control risk with constraints and diversification
- include transaction costs and turnover control
- reduce look-ahead bias with lagged data

### Architecture
The project follows a notebooks + modules structure:
1. `Main_Portfolio_Strat_2.ipynb` orchestrates the full workflow
2. `utils/` contains the reusable logic
3. each sleeve produces weights or rebalance instructions
4. portfolio utilities combine the sleeves
5. backtest tools evaluate performance and costs

Current target allocation shown in the notebook:
- **45%** FF5 / Fama-MacBeth sleeve
- **30%** LSTM clustering sleeve
- **25%** bond sleeve

### Project Logic
The code is built around a few key principles:
- **modularity**: notebooks drive experiments, modules hold the logic
- **lag-safe signals**: prices, returns, and signals are often shifted to limit look-ahead bias
- **diversification by model**: factor investing, machine learning, and bonds are combined
- **realistic trading assumptions**: fees, thresholds, turnover filters, and slippage support are included

### What the Three Sleeves Do
- **FF5 / Fama-MacBeth sleeve**: estimates stock factor exposures and factor premia, then builds an equity portfolio from expected returns derived from the two-pass regression framework.
- **LSTM clustering sleeve**: learns market regimes from macro and market state variables, then dynamically shifts portfolio weights depending on the regime detected by the model.
- **Bond sleeve**: allocates across bond ETFs using yield-curve regime information, trend signals, and realized volatility in order to provide a more defensive and diversifying allocation block.

### Main Modules
- `utils/config.py`: shared configuration such as `FRED_API_KEY` and target date
- `utils/data.py`: FRED data, risk-free rate, lagged prices, lagged returns, market excess return, stock characteristics
- `utils/screening.py`: investable universe construction with ESG screening and liquidity filtering
- `utils/ff5_fmb.py`: Fama-French 5-factor and two-pass Fama-MacBeth equity sleeve
- `utils/LSTM.py`: LSTM-based regime and portfolio allocation model
- `utils/bonds.py`: bond sleeve using yield-curve, trend, and volatility signals
- `utils/journal_generation.py`: rebalance journals and transaction fee calculations
- `utils/factors.py`: sleeve combination and portfolio constraints
- `utils/backtest_multi_v1.py`: modular multi-sleeve backtest engine
- `utils/factor_exposure.py`: factor and sector exposure analysis
- `utils/monte_carlo.py`: regime-switching Monte Carlo stress testing

### Technical Stack
- **Python**
- **Jupyter Notebook**
- **pandas**, **NumPy**
- **yfinance**
- **requests**
- **SciPy**
- **statsmodels**
- **scikit-learn**
- **PyTorch**
- **matplotlib**, **seaborn**

### Data Sources
- **Yahoo Finance** via `yfinance`
- **FRED** for macro and rates data
- **Kenneth French data library**
- **Sustainalytics ESG risk ratings** from `sp500_esg_risk_ratings.csv`

### Usage
Typical workflow:
1. open `Main_Portfolio_Strat_2.ipynb`
2. set the target date and `FRED_API_KEY`
3. run the notebook cells in order
4. generate sleeves, diagnostics, and backtests

Notes:
- the LSTM part relies on **PyTorch**
- some parts are written with **CUDA/GPU** usage in mind
- several modules download live data
- `utils/screening.py` executes part of its logic on import

### Repository Content
- `Main_Portfolio_Strat_2.ipynb`: main research notebook
- `clean_ahh_backtest.ipynb`: alternate backtest notebook
- `P_hacked.ipynb`: experimental notebook
- `utils/`: project modules
- `UPDATE_HEBDO_FF5.md`: FF5 progress note
- `sp500_esg_risk_ratings.csv`: ESG dataset

### Summary
This repository sits between an academic portfolio project, a quantitative research prototype, and a modular backtesting environment.

---

## Français

### Vue d’ensemble
Ce projet est un pipeline de recherche en allocation quantitative construit autour de trois sleeves :
- un sleeve actions **Fama-French / Fama-MacBeth**
- un sleeve de **clustering LSTM**
- un sleeve **obligataire** piloté par la courbe, la tendance et la volatilité

Il est pensé comme un environnement de recherche et de backtesting, et non comme un système de trading prêt pour la production.

### Objectif
Le but est de combiner plusieurs méthodes de construction de portefeuille dans un cadre unique, modulaire et lisible.

Idées principales :
- combiner plusieurs sources d’alpha
- contrôler le risque avec contraintes et diversification
- intégrer frais de transaction et contrôle du turnover
- limiter le look-ahead bias avec des données laggées

### Architecture
Le projet suit une structure notebooks + modules :
1. `Main_Portfolio_Strat_2.ipynb` orchestre le pipeline
2. `utils/` contient la logique réutilisable
3. chaque sleeve produit des poids ou des instructions de rebalancement
4. les utilitaires portefeuille combinent les sleeves
5. les outils de backtest évaluent performance et coûts

Répartition cible affichée dans le notebook :
- **45 %** sleeve FF5 / Fama-MacBeth
- **30 %** sleeve LSTM clustering
- **25 %** sleeve obligataire

### Logique du projet
Le code repose sur quelques principes simples :
- **modularité** : les notebooks pilotent, les modules implémentent
- **signaux lag-safe** : prix, rendements et signaux sont souvent décalés pour limiter le look-ahead bias
- **diversification par modèle** : investissement factoriel, machine learning et obligations sont combinés
- **hypothèses de trading réalistes** : frais, seuils, filtres de turnover et support du slippage

### Ce que font concrètement les 3 sleeves
- **Sleeve FF5 / Fama-MacBeth** : estime les expositions factorielles des actions et les primes de risque, puis construit un portefeuille actions à partir des rendements attendus issus de la régression en deux passes.
- **Sleeve LSTM clustering** : apprend des régimes de marché à partir de variables macro et de marché, puis ajuste dynamiquement les poids du portefeuille selon le régime détecté par le modèle.
- **Sleeve obligataire** : alloue entre plusieurs ETF obligataires à partir d’informations de courbe des taux, de signaux de tendance et de volatilité réalisée afin d’apporter une poche plus défensive et diversifiante.

### Modules principaux
- `utils/config.py` : configuration partagée comme `FRED_API_KEY` et date cible
- `utils/data.py` : données FRED, taux sans risque, prix laggés, rendements laggés, rendement excédentaire, caractéristiques actions
- `utils/screening.py` : construction de l’univers investissable avec screening ESG et filtre de liquidité
- `utils/ff5_fmb.py` : sleeve actions Fama-French 5 facteurs et Fama-MacBeth
- `utils/LSTM.py` : modèle d’allocation LSTM orienté régimes
- `utils/bonds.py` : sleeve obligataire basé sur courbe, tendance et volatilité
- `utils/journal_generation.py` : journaux de rebalancement et calcul des frais
- `utils/factors.py` : combinaison des sleeves et contraintes portefeuille
- `utils/backtest_multi_v1.py` : moteur de backtest multi-sleeves modulaire
- `utils/factor_exposure.py` : analyse des expositions factorielles et sectorielles
- `utils/monte_carlo.py` : stress testing via Monte Carlo à changement de régime

### Stack technique
- **Python**
- **Jupyter Notebook**
- **pandas**, **NumPy**
- **yfinance**
- **requests**
- **SciPy**
- **statsmodels**
- **scikit-learn**
- **PyTorch**
- **matplotlib**, **seaborn**

### Sources de données
- **Yahoo Finance** via `yfinance`
- **FRED** pour les données macro et de taux
- **Kenneth French data library**
- **Sustainalytics ESG risk ratings** via `sp500_esg_risk_ratings.csv`

### Utilisation
Workflow typique :
1. ouvrir `Main_Portfolio_Strat_2.ipynb`
2. définir la date cible et `FRED_API_KEY`
3. exécuter les cellules dans l’ordre
4. générer sleeves, diagnostics et backtests

À noter :
- la partie LSTM repose sur **PyTorch**
- certaines parties ont été pensées avec **CUDA/GPU**
- plusieurs modules téléchargent des données en direct
- `utils/screening.py` exécute une partie de sa logique dès l’import

### Contenu du dépôt
- `Main_Portfolio_Strat_2.ipynb` : notebook principal
- `clean_ahh_backtest.ipynb` : notebook de backtest alternatif
- `P_hacked.ipynb` : notebook expérimental
- `utils/` : modules du projet
- `UPDATE_HEBDO_FF5.md` : note d’avancement FF5
- `sp500_esg_risk_ratings.csv` : dataset ESG

### Résumé
Ce dépôt se situe entre projet académique de gestion quantitative, prototype de recherche et environnement modulaire de backtesting.
