# Update Hebdo — FF5 / 2-Pass Regression

## Remarque générale

Depuis la dernière remise, nous avons ajouté une vraie composante **modèle à facteurs** au projet, soit une stratégie de **2-pass regression de Fama-MacBeth** avec son backtest historique.

Nous sommes conscients que ce n'est pas exactement la même chose que ce qui avait été demandé initialement. Toutefois, cette étape était nécessaire, car nous n'avions pas encore de bloc factoriel suffisamment structuré dans le code. Avant de pouvoir produire un backtest propre, il fallait d'abord ajouter la logique du modèle, l'estimation des expositions et la construction du portefeuille associée. De cette manière, il nous semblait un peu irréaliste de tout refactoriser notre code.

## Changements effectués cette semaine

- ajout du module FF5 / Fama-MacBeth dans `utils/ff5_fmb.py` ;
- ajout d'un **backtest historique mensuel** pour ce sleeve ;
- ajout de la prise en compte des **frais de transaction** dans ce backtest ;
- ajout, à la toute fin du notebook principal, de nouvelles cellules pour :
  - lancer le backtest FF5 ;
  - afficher les mesures de performance ;
  - comparer la performance du FF5 au **S&P 500**.

## Méthodologie utilisée

La méthodologie repose sur une approche **Fama-MacBeth en deux passes**, en fréquence mensuelle :

- **Passe 1** : estimation des betas des actions sur une fenêtre glissante ;
- **Passe 2** : estimation des primes de risque des facteurs ;
- utilisation de ces estimations pour produire des rendements attendus et construire le portefeuille.

Dans notre implémentation, les estimations sont faites en **rolling** afin d'éviter le **look-ahead bias**.

## Construction du portefeuille

À partir des rendements attendus issus de la 2-pass regression, le portefeuille FF5 est construit avec :

- une optimisation moyenne-variance ;
- des contraintes de poids entre **1 %** et **10 %** ;
- un rebalancement **mensuel** ;
- des frais de transaction intégrés au backtest.

## Résumé

Cette semaine, l'ajout principal est donc l'intégration complète d'un sleeve **FF5 / Fama-MacBeth**, de sa logique de portefeuille, de son journal et de son backtest, ainsi que d'une comparaison de performance avec le **S&P 500** dans le notebook principal.
