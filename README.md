# Customer Churn Prediction — ML & MLOps

[![CI/CD](https://github.com/SAMVELKA01/customer-churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/SAMVELKA01/customer-churn-mlops/actions/workflows/ci.yml)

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

## Utilisation

```powershell
python -m churn.cleaning          # données brutes -> data/processed/
python -m churn.train             # entraîne et sauvegarde le modèle dans models/
python -m churn.tracking          # trace les entraînements dans MLflow
uvicorn api.main:app --reload     # API sur http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py  # dashboard sur http://localhost:8501 (API lancée)
pytest                            # lance les 64 tests automatiques
python -m churn.insights          # met à jour les chiffres clés du dashboard
docker compose up --build         # API + dashboard dans Docker (Docker Desktop lancé)
```

## Avancement

Voir la feuille de route détaillée : **[ROADMAP.md](ROADMAP.md)** (phases, composants de chaque étape, état d'avancement).
