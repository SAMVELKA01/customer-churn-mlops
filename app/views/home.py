"""Page d'accueil : les chiffres clés du churn et ce que le modèle a appris."""

import streamlit as st

import ui

data = ui.insights()
info = ui.model_info()
metrics = info["test_metrics"]

ui.hero(
    "Tableau de bord · Opérateur télécom",
    "Anticiper les départs clients,",
    "avant qu'ils n'arrivent.",
    "Un modèle de Machine Learning estime, pour chaque client, la probabilité qu'il résilie "
    "son abonnement, et explique pourquoi.",
)

ui.kpi_cards([
    {"icon": "👥", "label": "Clients analysés", "count": data["n_customers"],
     "hint": "Dataset Telco (Kaggle)"},
    {"icon": "📉", "label": "Taux de churn", "value": ui.fmt_pct(data["churn_rate"], 1),
     "hint": f"{data['n_churned']} clients partis"},
    {"icon": "🎯", "label": "Partants détectés", "count": round(metrics["recall"] * 100),
     "suffix": " %", "hint": "Recall sur des clients jamais vus"},
    {"icon": "⚡", "label": "Qualité du modèle", "value": f"{metrics['roc_auc']:.3f}",
     "hint": "ROC-AUC (1 = parfait, 0,5 = hasard)"},
])

ui.section("Qui part, et pourquoi ?", "Taux de départ selon le profil du client. "
           "Survole les graphiques pour le détail.")

col1, col2 = st.columns(2, gap="medium")
with col1:
    st.plotly_chart(ui.rate_bar_chart(data["by_contract"], "Le contrat mensuel est le plus risqué",
                                      global_rate=data["churn_rate"]),
                    config={"displayModeBar": False})
with col2:
    st.plotly_chart(ui.tenure_chart(data["by_tenure"]), config={"displayModeBar": False})

col3, col4 = st.columns(2, gap="medium")
with col3:
    st.plotly_chart(ui.rate_bar_chart(data["by_internet"], "La fibre optique part davantage",
                                      horizontal=True, global_rate=data["churn_rate"]),
                    config={"displayModeBar": False})
with col4:
    st.plotly_chart(ui.rate_bar_chart(data["by_payment"], "Le chèque électronique, signal d'alerte",
                                      horizontal=True, global_rate=data["churn_rate"]),
                    config={"displayModeBar": False})

ui.section("Les 3 enseignements clés")
stayed, churned = data["median_tenure"]["stayed"], data["median_tenure"]["churned"]
st.html(f"""
<div class="grid-3">
  <div class="card delay-1"><h4>⏳ Les premiers mois sont décisifs</h4>
    <p>Ancienneté médiane : <b>{churned:.0f} mois</b> chez les partants contre
    <b>{stayed:.0f} mois</b> chez les fidèles.</p></div>
  <div class="card delay-2"><h4>📝 L'engagement retient</h4>
    <p>Un contrat de 2 ans divise le risque de départ par plus de 10 par rapport au contrat mensuel.</p></div>
  <div class="card delay-3"><h4>💶 Le prix pèse</h4>
    <p>Les partants paient en médiane <b>{data['median_monthly_charges']['churned']:.0f} $</b>
    par mois, contre <b>{data['median_monthly_charges']['stayed']:.0f} $</b> pour les fidèles.</p></div>
</div>
""")

ui.section("Passer à l'action")
c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True):
    st.markdown("**👤 Évaluer un client**  \nRemplis son profil et obtiens son risque, "
                "ses facteurs et les actions conseillées.")
    st.page_link("views/predict_one.py", label="Ouvrir l'analyse individuelle",
                 icon=":material/arrow_forward:")
with c2, st.container(border=True):
    st.markdown("**📋 Analyser une liste**  \nImporte un fichier CSV et repère en quelques "
                "secondes les clients à contacter en priorité.")
    st.page_link("views/predict_batch.py", label="Ouvrir l'analyse par lot",
                 icon=":material/arrow_forward:")
