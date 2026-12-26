"""Page « Le modèle » : performances, lecture du risque et coulisses du projet."""

import streamlit as st

import ui

info = ui.model_info()
m = info["test_metrics"]
threshold, high = info["decision_threshold"], info["high_risk_threshold"]

ui.hero("Transparence", "Comment fonctionne", "le modèle ?",
        f"Un modèle XGBoost entraîné sur 5 634 clients et évalué sur 1 409 clients qu'il n'avait "
        f"jamais vus. Version du {info['created_at'][:10]}.")

ui.kpi_cards([
    {"icon": "⚡", "label": "ROC-AUC", "value": f"{m['roc_auc']:.3f}",
     "hint": "Capacité à classer partants et fidèles"},
    {"icon": "🎯", "label": "Partants détectés", "count": round(m["recall"] * 100), "suffix": " %",
     "hint": "Recall : 3 partants sur 4 repérés"},
    {"icon": "✅", "label": "Precision", "count": round(m["precision"] * 100), "suffix": " %",
     "hint": "Clients signalés qui partent vraiment"},
    {"icon": "📣", "label": "Clients signalés", "count": round(m["flagged_rate"] * 100),
     "suffix": " %", "hint": "Part de la base à contacter"},
])

ui.section("Comment lire le niveau de risque",
           "Le modèle donne une probabilité ; deux seuils la traduisent en décision.")
st.html(f"""
<div class="grid-3">
  <div class="card delay-1">{ui.badge('faible')}
    <h4 style="margin-top:.8rem">Moins de {ui.fmt_pct(threshold)}</h4>
    <p>Client stable. Pas d'action prioritaire.</p></div>
  <div class="card delay-2">{ui.badge('moyen')}
    <h4 style="margin-top:.8rem">De {ui.fmt_pct(threshold)} à {ui.fmt_pct(high)}</h4>
    <p>Client à surveiller : une attention commerciale est conseillée.</p></div>
  <div class="card delay-3">{ui.badge('élevé')}
    <h4 style="margin-top:.8rem">{ui.fmt_pct(high)} et plus</h4>
    <p>Départ probable : action de rétention recommandée rapidement.</p></div>
</div>
""")
st.caption(f"Pourquoi un seuil de {ui.fmt_pct(threshold)} et pas 50 % ? Il maximise l'équilibre "
           "entre partants détectés et fausses alertes (score F1), mesuré sur les données "
           "d'entraînement.")

left, right = st.columns([1.1, 1], gap="large")
with left:
    ui.section("Les coulisses du projet")
    steps = [
        ("Analyse et nettoyage", "7 043 clients ; 11 montants vides corrigés."),
        ("Exploration (EDA)", "Contrat, ancienneté et fibre ressortent comme facteurs clés."),
        ("Feature engineering", "20 colonnes transformées en 26 variables numériques."),
        ("Entraînement", "4 modèles comparés par validation croisée : XGBoost retenu."),
        ("Évaluation", f"ROC-AUC {m['roc_auc']:.3f} sur des clients jamais vus, probabilités calibrées."),
        ("Interprétation", "SHAP explique chaque prédiction, client par client."),
        ("MLOps", "Suivi MLflow, API FastAPI, 56 tests automatiques, conteneurs Docker."),
    ]
    items = "".join(f"<div class='tl-item' style='animation-delay:{i * 0.06:.2f}s'>"
                    f"<b>{ui.esc(t)}</b><p>{ui.esc(d)}</p></div>" for i, (t, d) in enumerate(steps))
    st.html(f"<div class='timeline'>{items}</div>")

with right:
    ui.section("Les facteurs qui comptent le plus")
    factors = [
        ("⏳", "Ancienneté", "Risque maximal les premiers mois."),
        ("📝", "Type de contrat", "Le mensuel est 15 fois plus risqué que 2 ans."),
        ("📶", "Type d'internet", "La fibre optique part davantage."),
        ("🏷️", "Montant mensuel", "Le risque grimpe au-delà de ~95 $/mois."),
        ("💳", "Moyen de paiement", "Le chèque électronique est un signal d'alerte."),
    ]
    st.html(ui.action_cards(factors, numbered=True))
    st.caption("Ce sont des associations observées dans les données, pas des causes prouvées.")

with st.expander("Détails techniques"):
    st.json({"modèle": info["model_name"], "seuil_décision": threshold,
             "seuil_risque_élevé": high, "métriques_test": m, "versions": info["versions"]})
