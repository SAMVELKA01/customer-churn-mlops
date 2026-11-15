"""Dashboard Streamlit (étape 11).

Lancement, dans DEUX terminaux (venv activé, racine du projet) :
    1) uvicorn api.main:app --reload          # l'API (la « cuisine »)
    2) streamlit run app/streamlit_app.py      # le dashboard (la « salle »)
Le dashboard s'ouvre dans le navigateur : http://localhost:8501

Streamlit réexécute ce script de haut en bas à chaque interaction
(clic, saisie) : c'est ce qui rend la page interactive sans écrire de HTML.
"""

import altair as alt
import pandas as pd
import streamlit as st
from api_client import API_URL, ApiError, get_model_info, is_api_alive, predict_batch, predict_one

st.set_page_config(page_title="Prédiction du churn", page_icon="📉", layout="wide")

# Libellés lisibles pour les features renvoyées par l'API
LABELS = {
    "tenure": "Ancienneté",
    "MonthlyCharges": "Montant mensuel",
    "TotalCharges": "Montant total facturé",
    "num_protection_services": "Nombre d'options de protection",
    "SeniorCitizen_Yes": "Client senior",
    "Partner_Yes": "A un conjoint",
    "Dependents_Yes": "A des personnes à charge",
    "PhoneService_Yes": "Service téléphonique",
    "MultipleLines_Yes": "Lignes multiples",
    "InternetService_DSL": "Internet DSL",
    "InternetService_Fiber optic": "Internet fibre optique",
    "InternetService_No": "Sans internet",
    "OnlineSecurity_Yes": "Sécurité en ligne",
    "OnlineBackup_Yes": "Sauvegarde en ligne",
    "DeviceProtection_Yes": "Protection de l'appareil",
    "TechSupport_Yes": "Support technique",
    "StreamingTV_Yes": "Streaming TV",
    "StreamingMovies_Yes": "Streaming films",
    "Contract_Month-to-month": "Contrat mensuel",
    "Contract_One year": "Contrat 1 an",
    "Contract_Two year": "Contrat 2 ans",
    "PaperlessBilling_Yes": "Facture dématérialisée",
    "PaymentMethod_Electronic check": "Paiement par chèque électronique",
    "PaymentMethod_Mailed check": "Paiement par chèque postal",
    "PaymentMethod_Bank transfer (automatic)": "Prélèvement bancaire",
    "PaymentMethod_Credit card (automatic)": "Carte bancaire automatique",
}

# Actions de rétention suggérées quand un facteur AUGMENTE le risque (issues de l'étape 7)
ACTIONS = {
    "tenure": "Client récent : programme d'accueil, appel de suivi à 1 et 3 mois.",
    "Contract_Month-to-month": "Proposer un engagement 1 ou 2 ans avec une remise.",
    "InternetService_Fiber optic": "Vérifier la satisfaction fibre (qualité, prix).",
    "PaymentMethod_Electronic check": "Proposer le prélèvement automatique.",
    "MonthlyCharges": "Revoir le forfait : un montant élevé augmente le risque.",
    "OnlineSecurity_Yes": "Offrir un essai de l'option sécurité en ligne.",
    "TechSupport_Yes": "Offrir un essai du support technique.",
    "num_protection_services": "Proposer un pack d'options de protection.",
}

RISK_STYLE = {"faible": ("🟢", "green"), "moyen": ("🟠", "orange"), "élevé": ("🔴", "red")}


@st.cache_data(ttl=60)
def cached_model_info() -> dict:
    return get_model_info()


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.title("📉 Churn Prediction")
    st.caption("Prédiction du risque de départ des clients d'un opérateur télécom.")
    api_ok = is_api_alive()
    if api_ok:
        st.success(f"API connectée\n\n{API_URL}")
        info = cached_model_info()
        st.metric("Seuil de décision", f"{info['decision_threshold']:.0%}")
        st.metric("ROC-AUC (test)", f"{info['test_metrics']['roc_auc']:.3f}")
    else:
        st.error(f"API injoignable\n\n{API_URL}")

if not api_ok:
    st.error("Le dashboard a besoin de l'API pour prédire.")
    st.code("uvicorn api.main:app --reload", language="powershell")
    st.info("Lance cette commande dans un autre terminal, puis recharge la page (touche R).")
    st.stop()

tab_one, tab_batch, tab_model = st.tabs(
    ["👤 Un client", "📋 Plusieurs clients (CSV)", "ℹ️ Le modèle"]
)

# ------------------------------------------------------------------ onglet 1
with tab_one:
    st.header("Évaluer le risque d'un client")

    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("Profil")
            senior = st.radio("Client senior (65 ans et +)", ["Non", "Oui"], horizontal=True)
            partner = st.radio("A un conjoint", ["Non", "Oui"], horizontal=True)
            dependents = st.radio("A des personnes à charge", ["Non", "Oui"], horizontal=True)
        with col2:
            st.subheader("Contrat et facturation")
            tenure = st.slider("Ancienneté (mois)", 0, 72, 2)
            contract = st.selectbox("Contrat", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Moyen de paiement", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)",
            ])
            paperless = st.radio("Facture dématérialisée", ["Oui", "Non"], horizontal=True)
            monthly = st.number_input("Montant mensuel ($)", 18.0, 120.0, 95.0, step=5.0)
            total = st.number_input(
                "Montant total facturé ($)", 0.0, 10000.0, 0.0, step=50.0,
                help="Laisser à 0 pour l'estimer automatiquement (ancienneté × mensualité).",
            )
        with col3:
            st.subheader("Services")
            phone = st.radio("Service téléphonique", ["Oui", "Non"], horizontal=True)
            multiple = st.radio("Lignes multiples", ["Non", "Oui"], horizontal=True)
            internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
            options = {
                "OnlineSecurity": st.checkbox("Sécurité en ligne"),
                "OnlineBackup": st.checkbox("Sauvegarde en ligne"),
                "DeviceProtection": st.checkbox("Protection de l'appareil"),
                "TechSupport": st.checkbox("Support technique"),
                "StreamingTV": st.checkbox("Streaming TV", value=True),
                "StreamingMovies": st.checkbox("Streaming films", value=True),
            }
        submitted = st.form_submit_button("Prédire le risque", type="primary",
                                          width="stretch")

    if submitted:
        yes_no = {"Oui": "Yes", "Non": "No"}
        if total == 0 and tenure > 0:
            total = round(tenure * monthly, 2)
            st.caption(f"Montant total estimé : {total:,.2f} $")

        customer = {
            "SeniorCitizen": 1 if senior == "Oui" else 0,
            "Partner": yes_no[partner],
            "Dependents": yes_no[dependents],
            "tenure": tenure,
            "PhoneService": yes_no[phone],
            # Cohérence avec le dataset : sans téléphone / internet, la modalité est explicite
            "MultipleLines": yes_no[multiple] if phone == "Oui" else "No phone service",
            "InternetService": internet,
            **{name: ("No internet service" if internet == "No" else ("Yes" if checked else "No"))
               for name, checked in options.items()},
            "Contract": contract,
            "PaperlessBilling": yes_no[paperless],
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        try:
            result = predict_one(customer)
        except ApiError as error:
            st.error(str(error))
            st.stop()

        icon, color = RISK_STYLE[result["risk_level"]]
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Probabilité de départ", f"{result['churn_probability']:.0%}")
        col_b.markdown(f"**Niveau de risque**\n\n### {icon} :{color}[{result['risk_level']}]")
        col_c.markdown("**Décision**\n\n### " + (
            "⚠️ Client à risque" if result["churn_prediction"] == 1 else "✅ Client stable"))
        st.progress(result["churn_probability"])

        st.subheader("Pourquoi ce résultat ?")
        factors = pd.DataFrame(result["top_factors"])
        factors["facteur"] = factors["feature"].map(LABELS).fillna(factors["feature"])
        chart = alt.Chart(factors).mark_bar().encode(
            x=alt.X("contribution:Q", title="Contribution au risque"),
            y=alt.Y("facteur:N", sort="-x", title=None),
            color=alt.Color("effect:N", title=None, scale=alt.Scale(
                domain=["augmente le risque", "diminue le risque"], range=["#d62728", "#1f77b4"])),
            tooltip=["facteur", "effect", alt.Tooltip("contribution:Q", format=".3f")],
        )
        st.altair_chart(chart, width="stretch")

        actions = [ACTIONS[f] for f, e in zip(factors["feature"], factors["effect"], strict=True)
                   if e == "augmente le risque" and f in ACTIONS]
        if result["churn_prediction"] == 1 and actions:
            st.subheader("Actions de rétention suggérées")
            for action in actions:
                st.markdown(f"- {action}")

# ------------------------------------------------------------------ onglet 2
with tab_batch:
    st.header("Évaluer une liste de clients")
    st.write("Importe un fichier CSV au format du dataset Kaggle (une ligne par client). "
             "La colonne `Churn` est facultative.")

    uploaded = st.file_uploader("Fichier CSV", type="csv")
    if uploaded is not None:
        clients = pd.read_csv(uploaded)
        st.write(f"**{len(clients)} clients** chargés.")

        if st.button("Lancer les prédictions", type="primary"):
            try:
                with st.spinner("Prédiction en cours..."):
                    predictions = predict_batch(clients)
            except (ApiError, KeyError) as error:
                st.error(f"Impossible de prédire : {error}")
                st.stop()

            results = pd.concat([clients.get("customerID"), predictions.drop(
                columns="customerID", errors="ignore")], axis=1)
            at_risk = int(predictions["churn_prediction"].sum())

            c1, c2, c3 = st.columns(3)
            c1.metric("Clients analysés", len(results))
            c2.metric("Clients à risque", at_risk)
            c3.metric("Part à risque", f"{at_risk / len(results):.0%}")

            counts = predictions["risk_level"].value_counts().reindex(["faible", "moyen", "élevé"])
            st.bar_chart(counts.fillna(0), color="#d62728")

            if "Churn" in clients.columns:
                real = clients["Churn"].isin(["Yes", 1])
                detected = (predictions["churn_prediction"] == 1) & real
                st.info(f"Ce fichier contient la vraie réponse : {detected.sum()} des "
                        f"{real.sum()} clients réellement partis ont été détectés "
                        f"({detected.sum() / max(real.sum(), 1):.0%}).")

            st.subheader("Clients triés par risque")
            st.dataframe(results.sort_values("churn_probability", ascending=False),
                         width="stretch", hide_index=True)
            st.download_button("Télécharger les résultats (CSV)",
                               results.to_csv(index=False).encode("utf-8"),
                               file_name="predictions_churn.csv", mime="text/csv")

# ------------------------------------------------------------------ onglet 3
with tab_model:
    st.header("Le modèle")
    info = cached_model_info()
    m = info["test_metrics"]

    st.markdown(f"""
**Modèle** : XGBoost, entraîné sur 5634 clients et évalué sur 1409 clients jamais vus.
Version du {info['created_at'][:10]}.

**Comment lire le niveau de risque**
- 🟢 **faible** : probabilité < {info['decision_threshold']:.0%} (seuil de décision)
- 🟠 **moyen** : entre {info['decision_threshold']:.0%} et {info['high_risk_threshold']:.0%}
- 🔴 **élevé** : ≥ {info['high_risk_threshold']:.0%}
""")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{m['roc_auc']:.3f}", help="Capacité à classer partants et restants")
    c2.metric("Partants détectés (recall)", f"{m['recall']:.0%}")
    c3.metric("Precision", f"{m['precision']:.0%}", help="Part des clients signalés qui partent")
    c4.metric("Clients signalés", f"{m['flagged_rate']:.0%}")

    st.markdown("""
**Ce qui fait partir les clients** (analyse des étapes 3 et 7)
1. **Faible ancienneté** : les premiers mois sont les plus risqués.
2. **Contrat mensuel** : 43 % de départs, contre 3 % pour un contrat de 2 ans.
3. **Fibre optique** : 42 % de départs, contre 19 % en DSL.
4. **Absence d'options** de sécurité ou de support technique.
5. **Paiement par chèque électronique.**

*Ce sont des associations observées dans les données, pas des causes prouvées.*
""")
    with st.expander("Versions des librairies"):
        st.json(info["versions"])
