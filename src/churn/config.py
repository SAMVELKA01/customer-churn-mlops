"""Constantes du projet : chemins et noms de colonnes clés.

Les chemins sont calculés à partir de l'emplacement de ce fichier,
donc ils fonctionnent quel que soit le dossier depuis lequel on lance
Python (notebook, API, tests...).
"""

from pathlib import Path

# src/churn/config.py -> parents[0]=churn, [1]=src, [2]=racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

MODEL_FILE = MODELS_DIR / "churn_model.joblib"
MODEL_METADATA_FILE = MODELS_DIR / "churn_model_metadata.json"

RAW_DATA_FILE = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "telco_churn_clean.parquet"

# Colonnes particulières
TARGET = "Churn"
ID_COLUMN = "customerID"

# Reproductibilité : même graine = même découpage train/test à chaque exécution
RANDOM_STATE = 42
TEST_SIZE = 0.2

# MLflow : historique des runs dans une base SQLite, fichiers (modèles,
# figures) dans mlartifacts/. Chemins absolus : le même stockage est utilisé
# qu'on lance le code depuis la racine, un notebook ou un test.
MLFLOW_DB_FILE = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_FILE.as_posix()}"
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"
MLFLOW_EXPERIMENT_NAME = "churn-prediction"
REGISTERED_MODEL_NAME = "churn-model"
