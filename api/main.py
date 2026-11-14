"""API de prédiction du churn (étape 10).

Lancement (depuis la racine du projet, venv activé) :
    uvicorn api.main:app --reload
Puis ouvrir http://127.0.0.1:8000/docs pour tester l'API dans le navigateur.

Endpoints (« guichets » de l'API) :
    GET  /               -> message d'accueil
    GET  /health         -> l'API fonctionne-t-elle ?
    GET  /model-info     -> carte d'identité du modèle
    POST /predict        -> risque d'UN client (+ facteurs explicatifs)
    POST /predict/batch  -> risque de plusieurs clients
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    BatchInput,
    BatchOutput,
    CustomerInput,
    HealthOutput,
    ModelInfoOutput,
    PredictionOutput,
)
from churn.explain import make_explainer, top_factors
from churn.predict import ChurnPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Exécuté UNE fois au démarrage : on charge le modèle en mémoire.
    (Le recharger à chaque requête serait beaucoup trop lent.)"""
    predictor = ChurnPredictor.from_files()
    app.state.predictor = predictor
    app.state.explainer = make_explainer(predictor.model)
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Prédit la probabilité qu'un client d'un opérateur télécom résilie son abonnement.",
    version="1.0.0",
    lifespan=lifespan,
)


def customers_to_dataframe(customers: list[CustomerInput]) -> pd.DataFrame:
    """JSON validé par Pydantic -> DataFrame, le format attendu par le modèle."""
    return pd.DataFrame([c.model_dump() for c in customers])


def run_prediction(request: Request, customers: list[CustomerInput]) -> pd.DataFrame:
    try:
        return request.app.state.predictor.predict(customers_to_dataframe(customers))
    except ValueError as error:  # données refusées par le contrôle du nettoyage
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthOutput)
def health(request: Request):
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "predictor")}


@app.get("/model-info", response_model=ModelInfoOutput)
def model_info(request: Request):
    return request.app.state.predictor.metadata


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput, request: Request, explain: bool = True):
    """Risque de churn d'un client. `explain=true` ajoute les 5 facteurs principaux (SHAP)."""
    result = run_prediction(request, [customer]).iloc[0]

    factors = None
    if explain:
        predictor = request.app.state.predictor
        clean = predictor.prepare(customers_to_dataframe([customer]))
        table = top_factors(predictor.model, clean, n=5, explainer=request.app.state.explainer)
        factors = [
            {"feature": row.feature, "contribution": round(float(row.contribution), 4),
             "effect": row.effet}
            for row in table.itertuples()
        ]

    return {
        "customerID": customer.customerID,
        "churn_probability": float(result["churn_probability"]),
        "churn_prediction": int(result["churn_prediction"]),
        "risk_level": result["risk_level"],
        "top_factors": factors,
    }


@app.post("/predict/batch", response_model=BatchOutput)
def predict_batch(batch: BatchInput, request: Request):
    """Risque de churn de plusieurs clients (jusqu'à 1000), sans facteurs explicatifs."""
    results = run_prediction(request, batch.customers)
    predictions = [
        {"customerID": customer.customerID,
         "churn_probability": float(row.churn_probability),
         "churn_prediction": int(row.churn_prediction),
         "risk_level": row.risk_level}
        for customer, row in zip(batch.customers, results.itertuples(), strict=True)
    ]
    return {
        "n_customers": len(predictions),
        "n_predicted_churn": int(results["churn_prediction"].sum()),
        "predictions": predictions,
    }
