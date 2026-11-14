"""Chargement des données brutes.

Ce module ne transforme PAS les données (c'est le rôle de l'étape de
nettoyage) : il lit le CSV tel quel et vérifie qu'il a la forme attendue.
"""

from pathlib import Path

import pandas as pd

from churn.config import PROCESSED_DATA_FILE, RAW_DATA_FILE

# Schéma attendu du fichier Kaggle (21 colonnes)
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]


def load_raw_data(path: Path | str = RAW_DATA_FILE) -> pd.DataFrame:
    """Lit le CSV brut et vérifie la présence des colonnes attendues.

    Lève FileNotFoundError si le fichier est absent, et ValueError si
    des colonnes manquent (mauvais fichier ou version différente).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}\n"
            "Télécharge-le depuis Kaggle dans data/raw/ (voir README)."
        )

    df = pd.read_csv(path)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {path.name} : {sorted(missing)}")

    return df


def save_processed_data(df: pd.DataFrame, path: Path | str = PROCESSED_DATA_FILE) -> Path:
    """Sauvegarde les données nettoyées au format Parquet.

    Parquet conserve les types (float, int, texte) contrairement au CSV,
    où tout redevient du texte à relire et réinterpréter.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_processed_data(path: Path | str = PROCESSED_DATA_FILE) -> pd.DataFrame:
    """Lit les données nettoyées produites par `python -m churn.cleaning`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Données nettoyées introuvables : {path}\n"
            "Lance d'abord : python -m churn.cleaning"
        )
    return pd.read_parquet(path)
