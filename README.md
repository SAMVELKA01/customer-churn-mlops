# Customer Churn Prediction — ML & MLOps

Prédire la probabilité qu'un client d'un opérateur télécom résilie son abonnement
(`Churn = Yes`), puis industrialiser le modèle : suivi d'expériences, API, dashboard,
tests, conteneurisation et CI/CD.

**Dataset** : [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
— variable cible : `Churn`.

## Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · XGBoost · MLflow ·
FastAPI · Streamlit · Pytest · Docker · GitHub Actions

## Structure du projet

```
customer-churn-mlops/
├── .github/workflows/   # CI/CD GitHub Actions
├── api/                 # API FastAPI (sert les prédictions)
├── app/                 # Dashboard Streamlit
├── config/              # Configuration (chemins, hyperparamètres)
├── data/
│   ├── raw/             # Dataset original — jamais modifié, non versionné
│   └── processed/       # Données nettoyées — non versionnées
├── models/              # Modèles sérialisés — non versionnés
├── notebooks/           # Exploration et EDA
├── reports/figures/     # Graphiques produits
├── src/churn/           # Package Python réutilisable (logique métier ML)
├── tests/               # Tests Pytest
├── pyproject.toml       # Rend `src/churn` installable + config pytest/ruff
├── requirements.txt     # Dépendances d'exécution (versions figées)
└── requirements-dev.txt # Dépendances de développement
```

## Installation (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

## Données

Placer `WA_Fn-UseC_-Telco-Customer-Churn.csv` dans `data/raw/` :

```powershell
kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip
```

## Avancement

- [x] 0. Initialisation du projet
- [ ] 1. Data Analysis
- [ ] 2. Data Cleaning
- [ ] 3. Exploratory Data Analysis
- [ ] 4. Feature Engineering
- [ ] 5. Model Training
- [ ] 6. Model Evaluation
- [ ] 7. Model Interpretation
- [ ] 8. MLflow Experiment Tracking
- [ ] 9. Model Serialization
- [ ] 10. FastAPI
- [ ] 11. Streamlit Dashboard
- [ ] 12. Pytest
- [ ] 13. Docker
- [ ] 14. GitHub Actions CI/CD
