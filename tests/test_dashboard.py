"""Tests du client HTTP (app/api_client.py) et du dashboard (app/).

Le dashboard est testé SANS API réelle : on remplace (« mock ») les fonctions
qui appellent l'API par de fausses fonctions qui renvoient une réponse connue.
On teste ainsi le dashboard seul, rapidement et sans serveur.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import api_client
from churn.insights import build_insights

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


@pytest.fixture
def fake_api(monkeypatch):
    """Simule une API joignable. Renvoie le dictionnaire du dernier client envoyé."""
    sent = {}

    def fake_predict_one(customer):
        sent.clear()
        sent.update(customer)
        return FAKE_PREDICTION

    monkeypatch.setattr(api_client, "is_api_alive", lambda: True)
    monkeypatch.setattr(api_client, "get_model_info", lambda: FAKE_MODEL_INFO)
    monkeypatch.setattr(api_client, "predict_one", fake_predict_one)
    return sent


def run_page(page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    if page:
        at.switch_page(page).run()
    return at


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


# ------------------------------------------------------------------ chiffres clés
def test_build_insights(raw_customers):
    from churn.cleaning import clean_data

    insights = build_insights(clean_data(raw_customers))
    assert insights["n_customers"] == 5
    assert insights["churn_rate"] == 0.2  # 1 partant sur 5
    assert [row["group"] for row in insights["by_tenure"]][0] == "0-6 mois"  # ordre chronologique
    assert insights["by_contract"][0]["group"] == "Month-to-month"  # le plus risqué en premier


def test_insights_file_is_shipped_with_dashboard():
    """Le JSON doit être versionné : le conteneur dashboard n'a pas les données."""
    assert (Path(APP_PATH).parent / "assets" / "insights.json").exists()


# ------------------------------------------------------------------ dashboard
def test_dashboard_shows_error_when_api_is_down(monkeypatch):
    monkeypatch.setattr(api_client, "is_api_alive", lambda: False)
    at = run_page()
    assert not at.exception
    assert any("API injoignable" in e.value for e in at.error)


@pytest.mark.parametrize("page", [None, "views/predict_batch.py", "views/model.py"])
def test_every_page_renders_without_error(fake_api, page):
    at = run_page(page)
    assert not at.exception


def test_prediction_flow(fake_api):
    at = run_page("views/predict_one.py")
    at.button(key="analyze").click().run()
    assert not at.exception

    # Le dashboard a envoyé un client au bon format...
    assert fake_api["Contract"] == "Month-to-month"
    assert fake_api["SeniorCitizen"] in (0, 1)
    assert fake_api["TotalCharges"] == 12 * 70.0  # calcul automatique (ancienneté × mensualité)
    # ... et affiche le résultat, la jauge, les facteurs et les actions
    assert len(at.get("plotly_chart")) == 2
    assert not at.success  # client à risque : pas de message « client stable »


def test_presets_fill_the_form(fake_api):
    at = run_page("views/predict_one.py")
    at.button(key="preset_loyal").click().run()
    at.button(key="analyze").click().run()
    assert fake_api["Contract"] == "Two year"
    assert fake_api["tenure"] == 60
    assert fake_api["OnlineSecurity"] == "Yes"


def test_batch_flow(fake_api, monkeypatch, raw_customers):
    """Parcours complet de la page « Plusieurs clients » avec un CSV simulé."""
    import io

    import streamlit as st

    csv = io.BytesIO(raw_customers.to_csv(index=False).encode())
    csv.name = "clients.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: csv)

    def fake_predict_batch(df):
        csv.seek(0)  # le fichier « importé » peut être relu au prochain rafraîchissement
        proba = [0.9, 0.05, 0.45, 0.2, 0.7][: len(df)]
        return pd.DataFrame({
            "customerID": df["customerID"], "churn_probability": proba,
            "churn_prediction": [int(p >= 0.31) for p in proba],
            "risk_level": ["élevé" if p >= 0.6 else "moyen" if p >= 0.31 else "faible"
                           for p in proba],
        }, index=df.index)

    monkeypatch.setattr(api_client, "predict_batch", fake_predict_batch)
    at = run_page("views/predict_batch.py")
    csv.seek(0)
    at.button(key="analyze_batch").click().run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 2       # donut + histogramme
    assert len(at.dataframe) == 1                 # tableau des clients triés
    assert at.dataframe[0].value["churn_probability"].iloc[0] == 0.9  # trié par risque
    assert any("vraie réponse" in i.value for i in at.info)  # le CSV contient Churn


def test_no_internet_disables_options(fake_api):
    at = run_page("views/predict_one.py")
    at.selectbox(key="internet").set_value("No").run()
    assert at.toggle(key="opt_TechSupport").disabled
    at.button(key="analyze").click().run()
    assert fake_api["TechSupport"] == "No internet service"
