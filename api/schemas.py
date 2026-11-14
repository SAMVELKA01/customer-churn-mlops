"""Schémas Pydantic : le « contrat » de l'API.

Chaque classe décrit la forme exacte des données échangées en JSON.
FastAPI s'en sert pour :
- VÉRIFIER automatiquement les données reçues (types, valeurs autorisées) :
  une requête invalide est refusée avec un message clair (erreur 422) ;
- DOCUMENTER l'API automatiquement (page /docs).

`Literal[...]` = seules ces valeurs sont acceptées (les modalités vues à l'entraînement).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetOption = Literal["Yes", "No", "No internet service"]

EXAMPLE_CUSTOMER = {
    "customerID": "NEW-0001",
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 190.0,
}


class CustomerInput(BaseModel):
    """Un client, avec les mêmes champs que le dataset Kaggle (sauf Churn)."""

    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE_CUSTOMER]})

    # Facultatifs : non utilisés par le modèle, mais pratiques pour s'y retrouver
    customerID: str | None = None
    gender: Literal["Male", "Female"] | None = None

    SeniorCitizen: Literal[0, 1] = Field(description="1 si le client a 65 ans ou plus")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Ancienneté en mois")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOption
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    TechSupport: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(gt=0, description="Montant mensuel ($)")
    TotalCharges: float = Field(ge=0, description="Montant total facturé ($), 0 si nouveau client")


class Factor(BaseModel):
    """Un facteur qui explique la prédiction (contribution SHAP)."""

    feature: str
    contribution: float
    effect: Literal["augmente le risque", "diminue le risque"]


class PredictionOutput(BaseModel):
    customerID: str | None = None
    churn_probability: float = Field(description="Risque de départ, entre 0 et 1")
    churn_prediction: Literal[0, 1] = Field(description="1 si le risque dépasse le seuil")
    risk_level: Literal["faible", "moyen", "élevé"]
    top_factors: list[Factor] | None = None


class BatchInput(BaseModel):
    customers: list[CustomerInput] = Field(min_length=1, max_length=1000)


class BatchOutput(BaseModel):
    n_customers: int
    n_predicted_churn: int
    predictions: list[PredictionOutput]


class HealthOutput(BaseModel):
    status: Literal["ok"]
    model_loaded: bool


class ModelInfoOutput(BaseModel):
    model_name: str
    created_at: str
    decision_threshold: float
    high_risk_threshold: float
    test_metrics: dict[str, float]
    versions: dict[str, str]
