"""Sauvegarde, chargement et utilisation du modèle (étape 9).

Sérialiser = transformer un objet Python (notre pipeline entraîné, en
mémoire) en un fichier, pour le réutiliser plus tard ou ailleurs (API,
Docker) sans réentraîner.

On sauvegarde DEUX fichiers dans models/ :
- churn_model.joblib : le pipeline complet (features + encodage + XGBoost) ;
- churn_model_metadata.json : la « carte d'identité » du modèle, lisible
  par un humain (date, seuil, scores, colonnes attendues, versions).

`ChurnPredictor` est ce que l'API utilisera : on lui donne des clients au
format brut (comme dans le CSV d'origine), il renvoie le risque.
"""

import json
import platform
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost

from churn.cleaning import check_clean_data, clean_data
from churn.config import MODEL_FILE, MODEL_METADATA_FILE
from churn.features import CATEGORICAL_FEATURES

# Colonnes brutes nécessaires pour prédire (customerID et gender sont facultatifs :
# le modèle ne les utilise pas). num_protection_services est calculée par le modèle.
REQUIRED_COLUMNS = [
    "tenure", "MonthlyCharges", "TotalCharges", *CATEGORICAL_FEATURES,
]

# Au-delà de ce seuil, le risque est jugé « élevé » (en dessous du seuil de décision : « faible »)
HIGH_RISK_THRESHOLD = 0.6


def save_model(model, threshold: float, test_metrics: dict,
               model_path: Path = MODEL_FILE, metadata_path: Path = MODEL_METADATA_FILE):
    """Sauvegarde le pipeline (joblib) et sa carte d'identité (JSON)."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata = {
        "model_name": "churn-xgboost",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "decision_threshold": threshold,
        "high_risk_threshold": HIGH_RISK_THRESHOLD,
        "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
        "required_columns": REQUIRED_COLUMNS,
        # Versions : un modèle joblib doit être rechargé avec les MÊMES versions
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
        },
    }
    Path(metadata_path).write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    return model_path, Path(metadata_path)


def load_model(model_path: Path = MODEL_FILE, metadata_path: Path = MODEL_METADATA_FILE):
    """Recharge le pipeline et ses métadonnées.

    Avertit si les versions des librairies diffèrent de celles de l'entraînement.
    Sécurité : joblib (comme pickle) peut exécuter du code au chargement ;
    on ne charge donc QUE des fichiers de modèle produits par nous-mêmes.
    """
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}\nLance d'abord : python -m churn.train"
        )

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    current = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    for lib, version in current.items():
        trained_with = metadata["versions"].get(lib)
        if trained_with != version:
            warnings.warn(f"{lib} {version} installé, mais le modèle a été entraîné avec "
                          f"{trained_with} : les prédictions pourraient différer.", stacklevel=2)
    return model, metadata


class ChurnPredictor:
    """Prédit le risque de churn de clients au format brut.

    Exemple :
        predictor = ChurnPredictor.from_files()
        predictor.predict(pd.DataFrame([client_dict]))
    """

    def __init__(self, model, metadata: dict):
        self.model = model
        self.metadata = metadata
        self.threshold = metadata["decision_threshold"]
        self.high_risk_threshold = metadata["high_risk_threshold"]

    @classmethod
    def from_files(cls, model_path: Path = MODEL_FILE, metadata_path: Path = MODEL_METADATA_FILE):
        return cls(*load_model(model_path, metadata_path))

    def prepare(self, clients: pd.DataFrame) -> pd.DataFrame:
        """Vérifie les colonnes, puis applique le MÊME nettoyage qu'à l'entraînement."""
        missing = [c for c in REQUIRED_COLUMNS if c not in clients.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes : {missing}")
        clean = clean_data(clients)
        # Contrôle des seules colonnes utilisées par le modèle : un customerID ou
        # un gender absent (facultatifs) ne doit pas bloquer la prédiction.
        check_clean_data(clean[REQUIRED_COLUMNS])  # erreur claire si une valeur est invalide
        return clean

    def risk_level(self, probability: float) -> str:
        if probability >= self.high_risk_threshold:
            return "élevé"
        if probability >= self.threshold:
            return "moyen"
        return "faible"

    def predict(self, clients: pd.DataFrame) -> pd.DataFrame:
        """Renvoie, pour chaque client : probabilité, décision (0/1) et niveau de risque."""
        # XGBoost calcule en float32 : conversion en float64 pour un arrondi propre
        proba = self.model.predict_proba(self.prepare(clients))[:, 1].astype(float)
        return pd.DataFrame({
            "churn_probability": proba.round(4),
            "churn_prediction": (proba >= self.threshold).astype(int),
            "risk_level": [self.risk_level(p) for p in proba],
        }, index=clients.index)
