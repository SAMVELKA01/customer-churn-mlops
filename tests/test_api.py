"""Tests de l'API FastAPI (api/main.py), sans lancer de vrai serveur."""

import pytest


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert 0 < info["decision_threshold"] < 1
    assert "roc_auc" in info["test_metrics"]


def test_predict_returns_probability_and_factors(client, api_payload):
    response = client.post("/predict", json=api_payload)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] in (0, 1)
    assert body["risk_level"] in ("faible", "moyen", "élevé")
    assert len(body["top_factors"]) == 5
    assert body["customerID"] == api_payload["customerID"]


def test_predict_without_explanation(client, api_payload):
    body = client.post("/predict?explain=false", json=api_payload).json()
    assert body["top_factors"] is None


def test_api_matches_predictor(client, api_payload, predictor):
    """L'API doit donner exactement le même résultat que le prédicteur utilisé directement."""
    import pandas as pd

    from_api = client.post("/predict?explain=false", json=api_payload).json()
    direct = predictor.predict(pd.DataFrame([api_payload])).iloc[0]
    assert from_api["churn_probability"] == float(direct["churn_probability"])


def test_predict_batch(client, api_payload):
    anonymous = {k: v for k, v in api_payload.items() if k not in ("customerID", "gender")}
    response = client.post("/predict/batch", json={"customers": [api_payload, anonymous]})
    assert response.status_code == 200
    body = response.json()
    assert body["n_customers"] == 2
    assert [p["customerID"] for p in body["predictions"]] == [api_payload["customerID"], None]


@pytest.mark.parametrize("field, bad_value", [
    ("Contract", "Three years"),       # modalité inconnue
    ("tenure", -3),                    # valeur négative
    ("MonthlyCharges", "cher"),        # texte au lieu d'un nombre
    ("SeniorCitizen", 2),              # seulement 0 ou 1
])
def test_invalid_input_is_rejected_with_422(client, api_payload, field, bad_value):
    response = client.post("/predict", json={**api_payload, field: bad_value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == field


def test_missing_field_is_rejected(client, api_payload):
    payload = {k: v for k, v in api_payload.items() if k != "MonthlyCharges"}
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
