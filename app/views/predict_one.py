"""Page « Un client » : formulaire guidé -> risque, jauge, facteurs et actions."""

import streamlit as st

import api_client
import ui

CONTRACTS = {"Month-to-month": "Mensuel (sans engagement)", "One year": "1 an", "Two year": "2 ans"}
PAYMENTS = {
    "Electronic check": "Chèque électronique", "Mailed check": "Chèque postal",
    "Bank transfer (automatic)": "Prélèvement bancaire",
    "Credit card (automatic)": "Carte bancaire (automatique)",
}
INTERNET = {"Fiber optic": "Fibre optique", "DSL": "DSL", "No": "Pas d'internet"}
OPTIONS = {
    "OnlineSecurity": "🛡️ Sécurité en ligne", "OnlineBackup": "💾 Sauvegarde en ligne",
    "DeviceProtection": "📱 Protection de l'appareil", "TechSupport": "🧑‍💻 Support technique",
    "StreamingTV": "📺 Streaming TV", "StreamingMovies": "🎬 Streaming films",
}

# Valeurs du formulaire (clés de st.session_state) et deux profils d'exemple
DEFAULTS = {
    "senior": False, "partner": False, "dependents": False,
    "tenure": 12, "contract": "Month-to-month", "payment": "Bank transfer (automatic)",
    "paperless": True, "monthly": 70.0, "auto_total": True, "total": 840.0,
    "phone": True, "multiple": False, "internet": "DSL",
    **{f"opt_{k}": k in ("OnlineSecurity", "TechSupport") for k in OPTIONS},
}
PRESETS = {
    "risky": {"senior": True, "partner": False, "dependents": False, "tenure": 2,
              "contract": "Month-to-month", "payment": "Electronic check", "paperless": True,
              "monthly": 95.0, "auto_total": True, "phone": True, "multiple": False,
              "internet": "Fiber optic",
              **{f"opt_{k}": k in ("StreamingTV", "StreamingMovies") for k in OPTIONS}},
    "loyal": {"senior": False, "partner": True, "dependents": True, "tenure": 60,
              "contract": "Two year", "payment": "Bank transfer (automatic)", "paperless": False,
              "monthly": 65.0, "auto_total": True, "phone": True, "multiple": True,
              "internet": "DSL", **{f"opt_{k}": True for k in OPTIONS}},
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def apply_preset(name: str) -> None:
    st.session_state.update(PRESETS[name])
    st.session_state.pop("result", None)


def build_customer() -> dict:
    s = st.session_state
    yes_no = {True: "Yes", False: "No"}
    total = round(s.tenure * s.monthly, 2) if s.auto_total else s.total
    return {
        "SeniorCitizen": int(s.senior),
        "Partner": yes_no[s.partner],
        "Dependents": yes_no[s.dependents],
        "tenure": s.tenure,
        "PhoneService": yes_no[s.phone],
        # Cohérence avec le dataset : sans téléphone / internet, la modalité est explicite
        "MultipleLines": yes_no[s.multiple] if s.phone else "No phone service",
        "InternetService": s.internet,
        **{k: ("No internet service" if s.internet == "No" else yes_no[s[f"opt_{k}"]])
           for k in OPTIONS},
        "Contract": s.contract,
        "PaperlessBilling": yes_no[s.paperless],
        "PaymentMethod": s.payment,
        "MonthlyCharges": float(s.monthly),
        "TotalCharges": float(total),
    }


# ------------------------------------------------------------------ en-tête
ui.hero("Analyse individuelle", "Évaluer le risque", "d'un client",
        "Décris le client en 3 étapes : le modèle estime sa probabilité de départ, "
        "explique son raisonnement et propose des actions.")

st.markdown("**Remplir avec un exemple :**")
p1, p2, _ = st.columns([1, 1, 3])
p1.button("🔥 Client à risque", on_click=apply_preset, args=("risky",),
          width="stretch", key="preset_risky")
p2.button("💎 Client fidèle", on_click=apply_preset, args=("loyal",),
          width="stretch", key="preset_loyal")

# ------------------------------------------------------------------ formulaire guidé
col1, col2, col3 = st.columns(3, gap="medium")

with col1, st.container(border=True):
    ui.step(1, "Profil", "Qui est le client ?")
    st.toggle("Client senior (65 ans et +)", key="senior")
    st.toggle("A un conjoint", key="partner")
    st.toggle("A des personnes à charge", key="dependents")
    st.slider("Ancienneté (mois)", 0, 72, key="tenure",
              help="Depuis combien de mois il est client. Facteur n°1 du modèle.")

with col2, st.container(border=True):
    ui.step(2, "Contrat et facturation", "Comment est-il engagé et comment paie-t-il ?")
    st.selectbox("Type de contrat", list(CONTRACTS), format_func=CONTRACTS.get, key="contract")
    st.selectbox("Moyen de paiement", list(PAYMENTS), format_func=PAYMENTS.get, key="payment")
    st.toggle("Facture dématérialisée", key="paperless")
    st.slider("Montant mensuel ($)", 18.0, 120.0, step=0.5, key="monthly")
    st.toggle("Calculer le montant total automatiquement", key="auto_total",
              help="Ancienneté × montant mensuel.")
    if st.session_state.auto_total:
        st.caption(f"Montant total estimé : **{st.session_state.tenure * st.session_state.monthly:,.2f} $**"
                   .replace(",", " "))
    else:
        st.number_input("Montant total facturé ($)", 0.0, 10000.0, step=50.0, key="total")

with col3, st.container(border=True):
    ui.step(3, "Services", "Qu'a-t-il souscrit ?")
    st.toggle("📞 Service téléphonique", key="phone")
    st.toggle("Lignes multiples", key="multiple", disabled=not st.session_state.phone)
    st.selectbox("Connexion internet", list(INTERNET), format_func=INTERNET.get, key="internet")
    no_internet = st.session_state.internet == "No"
    for name, label in OPTIONS.items():
        st.toggle(label, key=f"opt_{name}", disabled=no_internet)

if st.button("Analyser le risque", type="primary", width="stretch", key="analyze",
             icon=":material/bolt:"):
    try:
        with st.spinner("Le modèle analyse le profil..."):
            st.session_state.result = api_client.predict_one(build_customer())
    except api_client.ApiError as error:
        st.error(str(error))

# ------------------------------------------------------------------ résultat
result = st.session_state.get("result")
if result:
    info = ui.model_info()
    threshold, high = info["decision_threshold"], info["high_risk_threshold"]

    ui.section("Résultat de l'analyse")
    left, right = st.columns([1, 1.15], gap="medium")
    with left:
        ui.result_card(result, threshold)
    with right:
        st.plotly_chart(ui.risk_gauge(result["churn_probability"], threshold, high),
                        config={"displayModeBar": False})

    st.plotly_chart(ui.factors_chart(result["top_factors"]), config={"displayModeBar": False})

    if result["churn_prediction"] == 1:
        ui.section("Actions de rétention suggérées",
                   "Basées sur les facteurs qui augmentent le risque de ce client.")
        if ui.actions_list(result["top_factors"]) == 0:
            st.info("Aucune action spécifique : un contact personnalisé reste conseillé.")
    else:
        st.success("Client stable : aucune action de rétention prioritaire.")
