"""Page « Plusieurs clients » : un CSV -> le risque de chaque client, priorisé."""

import pandas as pd
import streamlit as st

import api_client
import ui

# Fichier modèle téléchargeable (format du dataset Kaggle)
TEMPLATE = pd.DataFrame([
    {"customerID": "CLIENT-001", "gender": "Female", "SeniorCitizen": 1, "Partner": "No",
     "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
     "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
     "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
     "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
     "MonthlyCharges": 95.5, "TotalCharges": 191.0},
    {"customerID": "CLIENT-002", "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
     "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
     "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
     "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
     "Contract": "Two year", "PaperlessBilling": "No",
     "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 70.0, "TotalCharges": 4200.0},
    {"customerID": "CLIENT-003", "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
     "Dependents": "No", "tenure": 0, "PhoneService": "Yes", "MultipleLines": "No",
     "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
     "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
     "Contract": "One year", "PaperlessBilling": "Yes", "PaymentMethod": "Mailed check",
     "MonthlyCharges": 45.0, "TotalCharges": " "},
])

ui.hero("Analyse par lot", "Prioriser les clients", "à contacter",
        "Importe une liste de clients au format du dataset Kaggle : chacun reçoit un score de "
        "risque, et la liste est triée du plus urgent au moins urgent.")

with st.container(border=True):
    ui.step(1, "Importer le fichier", "Un CSV, une ligne par client. La colonne Churn est facultative.")
    uploaded = st.file_uploader("Fichier CSV", type="csv", label_visibility="collapsed")
    st.download_button("Télécharger un fichier exemple", TEMPLATE.to_csv(index=False),
                       file_name="exemple_clients.csv", mime="text/csv",
                       icon=":material/download:")

if uploaded is None:
    st.session_state.pop("batch", None)
    st.stop()

clients = pd.read_csv(uploaded)
st.html(f"<span class='badge info'>📄 {len(clients)} clients chargés · {uploaded.name}</span>")

if st.button("Analyser la liste", type="primary", width="stretch", key="analyze_batch",
             icon=":material/bolt:"):
    try:
        with st.spinner(f"Analyse de {len(clients)} clients..."):
            predictions = api_client.predict_batch(clients)
        st.session_state.batch = (uploaded.name, clients, predictions)
    except (api_client.ApiError, KeyError, ValueError) as error:
        st.error(f"Impossible d'analyser ce fichier : {error}")

if "batch" not in st.session_state or st.session_state.batch[0] != uploaded.name:
    st.stop()

_, clients, predictions = st.session_state.batch
info = ui.model_info()
at_risk = int(predictions["churn_prediction"].sum())

ui.section("Vue d'ensemble")
ui.kpi_cards([
    {"icon": "👥", "label": "Clients analysés", "count": len(predictions)},
    {"icon": "⚠️", "label": "Clients à risque", "count": at_risk,
     "hint": f"au-delà du seuil de {ui.fmt_pct(info['decision_threshold'])}"},
    {"icon": "📊", "label": "Part à risque", "value": ui.fmt_pct(at_risk / len(predictions))},
    {"icon": "🎲", "label": "Risque moyen", "value": ui.fmt_pct(predictions["churn_probability"].mean())},
])

if "Churn" in clients.columns:
    real = clients["Churn"].isin(["Yes", 1])
    detected = int(((predictions["churn_prediction"] == 1) & real).sum())
    st.info(f"🎯 Ce fichier contient la vraie réponse : **{detected} des {int(real.sum())}** "
            f"clients réellement partis ont été repérés ({detected / max(real.sum(), 1):.0%}).")

c1, c2 = st.columns(2, gap="medium")
with c1:
    st.plotly_chart(ui.donut_chart(predictions["risk_level"].value_counts().to_dict()),
                    config={"displayModeBar": False})
with c2:
    st.plotly_chart(ui.probability_histogram(predictions["churn_probability"],
                                             info["decision_threshold"]),
                    config={"displayModeBar": False})

ui.section("Clients triés par priorité")
results = pd.concat([clients.get("customerID"),
                     predictions.drop(columns="customerID", errors="ignore")], axis=1)
results = results.sort_values("churn_probability", ascending=False)

level = st.segmented_control("Filtrer", ["Tous", "élevé", "moyen", "faible"], default="Tous",
                             key="risk_filter", label_visibility="collapsed")
if level and level != "Tous":
    results = results[results["risk_level"] == level]

results = results.assign(risk_level=results["risk_level"].map(
    lambda r: f"{ui.RISK[r][2]} {r}"), churn_prediction=results["churn_prediction"].map(
    {1: "À contacter", 0: "—"}))
st.dataframe(
    results, hide_index=True, width="stretch", height=420,
    column_config={
        "customerID": st.column_config.TextColumn("Client"),
        "churn_probability": st.column_config.ProgressColumn(
            "Probabilité de départ", min_value=0, max_value=1, format="percent"),
        "churn_prediction": st.column_config.TextColumn("Action"),
        "risk_level": st.column_config.TextColumn("Niveau"),
    },
)
st.download_button("Télécharger les résultats", results.to_csv(index=False),
                   file_name="predictions_churn.csv", mime="text/csv", type="primary",
                   icon=":material/download:")
