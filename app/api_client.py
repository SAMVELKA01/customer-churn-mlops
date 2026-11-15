"""Client HTTP : la seule partie du dashboard qui parle à l'API.

Le dashboard ne charge PAS le modèle lui-même : il envoie des requêtes à
l'API (comme un client de restaurant passe commande au serveur). Avantages :
- un seul endroit où vit le modèle (l'API) ;
- le dashboard et l'API peuvent tourner sur des machines différentes.

L'adresse de l'API se règle avec la variable d'environnement CHURN_API_URL
(par défaut : l'API lancée en local avec uvicorn).
"""

import os

import pandas as pd
import requests

API_URL = os.environ.get("CHURN_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 30  # secondes
BATCH_SIZE = 1000  # maximum accepté par /predict/batch


class ApiError(Exception):
    """Erreur renvoyée par l'API, avec un message lisible."""


def _request(method: str, path: str, **kwargs) -> dict:
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except requests.ConnectionError as error:
        raise ApiError(
            f"Impossible de joindre l'API ({API_URL}). Est-elle lancée ? "
            "Commande : uvicorn api.main:app --reload"
        ) from error
    if response.status_code != 200:
        raise ApiError(f"Erreur {response.status_code} : {response.json().get('detail')}")
    return response.json()


def is_api_alive() -> bool:
    try:
        return _request("GET", "/health")["status"] == "ok"
    except ApiError:
        return False


def get_model_info() -> dict:
    return _request("GET", "/model-info")


def predict_one(customer: dict) -> dict:
    """Risque d'un client + ses facteurs explicatifs."""
    return _request("POST", "/predict", json=customer)


def prepare_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Met un CSV au format Kaggle dans le format attendu par l'API.

    Dans le CSV d'origine, TotalCharges est du texte et vaut " " pour les
    nouveaux clients : l'API, elle, attend un nombre.
    """
    df = df.drop(columns=["Churn"], errors="ignore").copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Risque de tous les clients d'un DataFrame (découpé en paquets de 1000)."""
    customers = prepare_batch(df)
    # Conversion en types Python standard (JSON ne connaît pas les types numpy/pandas)
    records = [
        {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        for row in customers.astype(object).where(customers.notna(), None).to_dict("records")
    ]
    predictions = []
    for start in range(0, len(records), BATCH_SIZE):
        chunk = records[start:start + BATCH_SIZE]
        predictions += _request("POST", "/predict/batch", json={"customers": chunk})["predictions"]
    return pd.DataFrame(predictions, index=df.index)
