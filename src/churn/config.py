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

RAW_DATA_FILE = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "telco_churn_clean.parquet"

# Colonnes particulières
TARGET = "Churn"
ID_COLUMN = "customerID"

# Reproductibilité : même graine = même découpage train/test à chaque exécution
RANDOM_STATE = 42
TEST_SIZE = 0.2
