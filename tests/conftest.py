"""Fixtures partagées par tous les tests.

Une FIXTURE est une donnée ou un objet préparé pour les tests : pytest la
fournit automatiquement à chaque test qui la demande en argument.

Les tests n'utilisent PAS le dataset Kaggle (absent de Git, donc absent de
la future CI) : ils travaillent sur quelques clients écrits à la main, et
sur le modèle versionné dans models/.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.predict import ChurnPredictor

# Un client « type » au format BRUT, comme une ligne du CSV d'origine
BASE_CUSTOMER = {
    "customerID": "TEST-0001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 55.0,
    "TotalCharges": "660.0",
    "Churn": "No",
}

# Profils extrêmes : on connaît d'avance le sens de la réponse attendue
RISKY_CUSTOMER = {
    **BASE_CUSTOMER, "customerID": "TEST-RISKY", "SeniorCitizen": 1, "Partner": "No",
    "tenure": 1, "InternetService": "Fiber optic", "OnlineSecurity": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 99.0, "TotalCharges": "99.0", "Churn": "Yes",
}
LOYAL_CUSTOMER = {
    **BASE_CUSTOMER, "customerID": "TEST-LOYAL", "Dependents": "Yes", "tenure": 70,
    "OnlineBackup": "Yes", "DeviceProtection": "Yes", "Contract": "Two year",
    "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 65.0,
    "TotalCharges": "4550.0",
}
# Nouveau client : tenure 0 et TotalCharges vide, comme les 11 cas du dataset
NEW_CUSTOMER = {
    **BASE_CUSTOMER, "customerID": "TEST-NEW", "tenure": 0, "TotalCharges": " ",
}
# Client sans internet ni téléphone : modalités « No internet/phone service »
NO_SERVICE_CUSTOMER = {
    **BASE_CUSTOMER, "customerID": "TEST-NOSERV", "PhoneService": "No",
    "MultipleLines": "No phone service", "InternetService": "No",
    **{c: "No internet service" for c in [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"]},
    "MonthlyCharges": 20.0, "TotalCharges": "240.0",
}


@pytest.fixture
def raw_customers() -> pd.DataFrame:
    """5 clients au format brut (avec la colonne Churn)."""
    return pd.DataFrame([BASE_CUSTOMER, RISKY_CUSTOMER, LOYAL_CUSTOMER,
                         NEW_CUSTOMER, NO_SERVICE_CUSTOMER])


@pytest.fixture
def api_payload() -> dict:
    """Un client au format JSON attendu par l'API (TotalCharges en nombre, sans Churn)."""
    payload = {k: v for k, v in RISKY_CUSTOMER.items() if k != "Churn"}
    payload["TotalCharges"] = float(payload["TotalCharges"])
    return payload


@pytest.fixture(scope="session")
def predictor() -> ChurnPredictor:
    """Le modèle versionné, chargé une seule fois pour toute la session de tests."""
    return ChurnPredictor.from_files()


@pytest.fixture(scope="session")
def client():
    """Client de test FastAPI : appelle l'API sans lancer de vrai serveur."""
    from api.main import app

    with TestClient(app) as test_client:  # le "with" déclenche le chargement du modèle
        yield test_client
