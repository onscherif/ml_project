# Présentation Projet ML — WDBC

## Slide 1 — Titre
- Classification des tumeurs mammaires (Bénigne vs Maligne)
- Dataset: Breast Cancer Wisconsin Diagnostic (WDBC)
- Auteur: Ons Cherif

## Slide 2 — Problématique
- Objectif: prédire `diagnosis` (`M` ou `B`) à partir de 30 mesures.
- Enjeu métier: réduire les faux négatifs (cas malin prédit bénin).

## Slide 3 — Dataset
- 569 observations, 32 colonnes (id + target + 30 features).
- Source: Kaggle (miroir UCI/WDBC).

## Slide 4 — EDA
- Distribution de la cible: classes légèrement déséquilibrées.
- Corrélations élevées entre variables de taille/forme.
- Pas de manque massif de données.

## Slide 5 — Prétraitement
- Suppression de `id`.
- Split stratifié train/test.
- Standardisation numérique via pipeline scikit-learn.

## Slide 6 — Modèles testés
- Régression Logistique
- Random Forest
- SVC

## Slide 7 — Résultats
- Baseline RF: Accuracy 0.9737, F1-macro 0.9713, AUC 0.9929
- RF optimisé (GridSearchCV): Accuracy 0.9737, F1-macro 0.9713, AUC 0.9947

## Slide 8 — Interprétation et limites
- Modèle performant pour la séparation M/B.
- Priorité: limiter faux négatifs.
- Limites: dataset unique, validation externe non réalisée.

## Slide 9 — Conclusion
- Pipeline complet et reproductible.
- Perspectives: calibration, validation externe, interprétabilité SHAP.

