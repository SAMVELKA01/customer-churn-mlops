"""Tests du client HTTP (app/api_client.py) et du dashboard (app/streamlit_app.py).

Le dashboard est testé SANS API réelle : on remplace (« mock ») les fonctions
qui appellent l'API par de fausses fonctions qui renvoient une réponse connue.
On teste ainsi le dashboard seul, rapidement et sans serveur.
"""

from pathlib import Path

import api_client
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

FAKE_MODEL_INFO = {
    "model_name": "churn-xgboost", "created_at": "2026-11-14T00:00:00+00:00",
    "decision_threshold": 0.31, "high_risk_threshold": 0.6,
    "test_metrics": {"roc_auc": 0.848, "recall": 0.76, "precision": 0.53, "flagged_rate": 0.38},
    "versions": {"python": "3.13"},
}
FAKE_PREDICTION = {
    "customerID": None, "churn_probability": 0.81, "churn_prediction": 1, "risk_level": "élevé",
    "top_factors": [
        {"feature": "tenure", "contribution": 0.66, "effect": "augmente le risque"},
        {"feature": "Contract_Month-to-month", "contribution": 0.44,
         "effect": "augmente le risque"},
        {"feature": "OnlineSecurity_Yes", "contribution": -0.1, "effect": "diminue le risque"},
    ],
}


# ------------------------------------------------------------------ client HTTP
def test_prepare_batch_converts_blank_total_charges(raw_customers):
    prepared = api_client.prepare_batch(raw_customers)
    assert "Churn" not in prepared.columns
    assert prepared["TotalCharges"].dtype == float
    assert prepared.loc[3, "TotalCharges"] == 0.0  # le nouveau client (" ")


def test_unreachable_api_gives_clear_error(monkeypatch):
    monkeypatch.setattr(api_client, "API_URL", "http://127.0.0.1:9")  # port fermé
    assert api_client.is_api_alive() is False
    with pytest.raises(api_client.ApiError, match="Impossible de joindre l'API"):
        api_client.get_model_info()


def test_predict_batch_sends_chunks(monkeypatch, raw_customers):
    """2 500 clients doivent partir en 3 paquets (1000 + 1000 + 500)."""
    calls = []

    def fake_request(method, path, json=None, **kwargs):
        calls.append(len(json["customers"]))
        return {"predictions": [{"customerID": c["customerID"], "churn_probability": 0.1,
                                 "churn_prediction": 0, "risk_level": "faible"}
                                for c in json["customers"]]}

    monkeypatch.setattr(api_client, "_request", fake_request)
    big = pd.concat([raw_customers] * 500, ignore_index=True)
    result = api_client.predict_batch(big)
    assert calls == [1000, 1000, 500]
    assert len(result) == 2500


# ------------------------------------------------------------------ dashboard
def test_dashboard_shows_error_when_api_is_down(monkeypatch):
    monkeypatch.setattr(api_client, "is_api_alive", lambda: False)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert any("API injoignable" in e.value for e in at.error)


def test_dashboard_prediction_flow(monkeypatch):
    sent = {}

    def fake_predict_one(customer):
        sent.update(customer)
        return FAKE_PREDICTION

    monkeypatch.setattr(api_client, "is_api_alive", lambda: True)
    monkeypatch.setattr(api_client, "get_model_info", lambda: FAKE_MODEL_INFO)
    monkeypatch.setattr(api_client, "predict_one", fake_predict_one)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    at.button[0].click().run()  # bouton « Prédire le risque »
    assert not at.exception

    # Le dashboard a envoyé un client au bon format...
    assert sent["Contract"] == "Month-to-month"
    assert sent["SeniorCitizen"] in (0, 1)
    assert sent["TotalCharges"] > 0  # estimé automatiquement (ancienneté × mensualité)
    # ... et affiche la réponse
    probability = [m.value for m in at.metric if m.label == "Probabilité de départ"]
    assert probability == ["81%"]
    assert "Actions de rétention suggérées" in [h.value for h in at.subheader]
