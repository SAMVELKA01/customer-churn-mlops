"""Chargement des données brutes.

Ce module ne transforme PAS les données (c'est le rôle de l'étape de
nettoyage) : il lit le CSV tel quel et vérifie qu'il a la forme attendue.
"""

from pathlib import Path

import pandas as pd

from churn.config import RAW_DATA_FILE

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
