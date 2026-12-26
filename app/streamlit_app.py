"""ChurnSense — dashboard de prédiction du churn (point d'entrée).

Lancement, dans DEUX terminaux (venv activé, racine du projet) :
    1) uvicorn api.main:app --reload          # l'API (la « cuisine »)
    2) streamlit run app/streamlit_app.py      # le dashboard (la « salle »)
Ou avec Docker : docker compose up

Ce fichier configure la page, applique le design (style.css), affiche la
marque et l'état de l'API dans le menu latéral, puis délègue à la page choisie
(dossier views/).
"""

import streamlit as st

import api_client
import ui

st.set_page_config(
    page_title="ChurnSense — Prédiction du churn",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.load_css()

api_ok = api_client.is_api_alive()
ui.sidebar_brand(api_ok)

navigation = st.navigation([
    st.Page("views/home.py", title="Accueil", icon=":material/space_dashboard:", default=True),
    st.Page("views/predict_one.py", title="Un client", icon=":material/person_search:"),
    st.Page("views/predict_batch.py", title="Plusieurs clients", icon=":material/groups:"),
    st.Page("views/model.py", title="Le modèle", icon=":material/neurology:"),
])

if not api_ok:
    ui.hero("Connexion", "L'API est", "injoignable",
            "Le dashboard interroge l'API pour obtenir les prédictions et les informations du modèle.")
    st.error(f"API injoignable à l'adresse {api_client.API_URL}")
    st.markdown("Lance l'API dans un autre terminal, puis recharge la page (touche **R**) :")
    st.code("uvicorn api.main:app --reload", language="powershell")
    st.caption("Avec Docker : `docker compose up` démarre l'API et le dashboard ensemble.")
    st.stop()

navigation.run()
