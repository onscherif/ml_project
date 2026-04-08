# Projet Machine Learning — de A à Z

**Auteur**: Ons Cherif

## Objectif
Mettre en pratique un cycle complet de projet ML (problème → EDA → preprocessing → feature engineering → modélisation → évaluation → optimisation → interprétation) avec un dépôt GitHub propre et reproductible.

## Dataset  
- **Nom**: Breast Cancer Wisconsin Diagnostic (WDBC) 
- **Source**: Kaggle (miroir du dataset WDBC/UCI)
- **Lien**: https://www.kaggle.com/code/eslamhani/breast-cancer-wisconsin-diagnostic
- **Taille**: 569 lignes, 32 colonnes (1 id, 1 cible, 30 features)
- **Problématique**: Classification binaire (`M` vs `B`)
- **Justification**: dataset standard et pertinent pour une classification médicale, avec suffisamment d'observations (>500) et de variables explicatives pour appliquer un pipeline ML complet.

## Structure du repository
```
projet ml/
├── data/
│   ├── raw/                # données brutes (non versionnées)
│   ├── processed/          # données préparées (non versionnées)
│   └── README.md
├── notebooks/
│   ├── 01_EDA.ipynb
│   └── 02_Modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   └── modeling.py
├── requirements.txt
└── .gitignore
```

## Installation (reproductibilité)
Dans PowerShell, depuis le dossier du projet:
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name projet-ml --display-name "Python (projet-ml)"
```

## Exécution
```bash
jupyter notebook
```
Ouvrir ensuite `notebooks/01_EDA.ipynb` puis `notebooks/02_Modeling.ipynb`.

## Résultats
- **Baseline (RandomForest par défaut)**: Accuracy = 0.9737, F1-macro = 0.9713, ROC-AUC = 0.9929
- **Meilleur modèle (après GridSearchCV)**: RandomForestClassifier avec `n_estimators=500`, `max_depth=None`, `min_samples_split=5`
- **Performance finale (test set)**: Accuracy = 0.9737, F1-macro = 0.9713, ROC-AUC = 0.9947
- **Interprétation**: performance élevée et robuste pour la détection `M/B`; la priorité métier reste de minimiser les faux négatifs.

