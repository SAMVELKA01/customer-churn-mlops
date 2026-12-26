"""Composants visuels partagés par toutes les pages du dashboard.

Principe : le style vit dans style.css (classes « à la Tailwind »), et
ce module fournit de petites fonctions qui produisent le HTML de chaque
composant (carte KPI, en-tête, badge...) ainsi que les graphiques Plotly.
"""

import html
import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

import api_client

APP_DIR = Path(__file__).resolve().parent
INSIGHTS_FILE = APP_DIR / "assets" / "insights.json"

# Palette (identique à style.css)
BLUE, INDIGO, SLATE = "#2563eb", "#6366f1", "#64748b"
GREEN, AMBER, RED = "#10b981", "#f59e0b", "#ef4444"
GRID = "#eef2f7"

RISK = {  # niveau renvoyé par l'API -> classe CSS, libellé, emoji
    "faible": ("low", "Risque faible", "🟢"),
    "moyen": ("medium", "Risque moyen", "🟠"),
    "élevé": ("high", "Risque élevé", "🔴"),
}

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
    "PaymentMethod_Electronic check": "Chèque électronique",
    "PaymentMethod_Mailed check": "Chèque postal",
    "PaymentMethod_Bank transfer (automatic)": "Prélèvement bancaire",
    "PaymentMethod_Credit card (automatic)": "Carte bancaire automatique",
}

# Actions de rétention quand un facteur AUGMENTE le risque (recommandations de l'étape 7)
ACTIONS = {
    "tenure": ("🤝", "Accompagner les premiers mois",
               "Programme d'accueil et appels de suivi à 1 et 3 mois."),
    "Contract_Month-to-month": ("📝", "Proposer un engagement",
                                "Offre de remise contre un contrat d'un ou deux ans."),
    "InternetService_Fiber optic": ("📶", "Vérifier la satisfaction fibre",
                                    "Contrôler la qualité de service et le rapport qualité/prix."),
    "PaymentMethod_Electronic check": ("💳", "Passer au prélèvement automatique",
                                       "Moins de friction au paiement, moins de départs."),
    "MonthlyCharges": ("🏷️", "Revoir le forfait",
                       "Un montant mensuel élevé augmente le risque : proposer un forfait adapté."),
    "OnlineSecurity_Yes": ("🛡️", "Offrir la sécurité en ligne",
                           "Un essai gratuit de l'option sécurité renforce la fidélité."),
    "TechSupport_Yes": ("🧑‍💻", "Offrir le support technique",
                        "Les clients accompagnés techniquement partent moins."),
    "num_protection_services": ("📦", "Proposer un pack d'options",
                                "Plus d'options de protection = clients plus fidèles."),
    "PaperlessBilling_Yes": ("🧾", "Rendre la facture plus lisible",
                             "Envoyer un récapitulatif clair des services et du montant."),
}


# ----------------------------------------------------------------------- base
def load_css() -> None:
    # st.markdown (et non st.html) : dans Streamlit 1.67, st.html filtre la balise <style>
    css = (APP_DIR / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def esc(value) -> str:
    return html.escape(str(value))


def fmt_pct(value: float, digits: int = 0) -> str:
    return f"{value * 100:.{digits}f} %".replace(".", ",")


@st.cache_data(ttl=60, show_spinner=False)
def model_info() -> dict:
    return api_client.get_model_info()


@st.cache_data(show_spinner=False)
def insights() -> dict:
    return json.loads(INSIGHTS_FILE.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------- composants HTML
def sidebar_brand(api_ok: bool) -> None:
    status = ("<span class='dot'></span><span><b>API connectée</b><br>Modèle prêt</span>"
              if api_ok else
              "<span class='dot off'></span><span><b>API injoignable</b><br>Prédictions indisponibles</span>")
    st.sidebar.html(f"""
      <div class="brand">
        <div class="brand-logo">C</div>
        <div><div class="brand-name">ChurnSense</div>
             <div class="brand-sub">Prédiction du départ client</div></div>
      </div>
      <div class="status">{status}</div>
    """)


def hero(eyebrow: str, title: str, highlight: str, subtitle: str) -> None:
    st.html(f"""
      <div class="hero">
        <span class="eyebrow">{esc(eyebrow)}</span>
        <h1>{esc(title)} <span class="gradient-text">{esc(highlight)}</span></h1>
        <p>{esc(subtitle)}</p>
      </div>
    """)


def kpi_cards(items: list[dict]) -> None:
    """items : [{"icon", "label", "value", "hint", "count" (entier animé, facultatif)}]."""
    cards = []
    for item in items:
        if "count" in item:  # compteur animé 0 -> valeur
            value = (f"<span class='count' style='--target:{int(item['count'])}'></span>"
                     f"{esc(item.get('suffix', ''))}")
        else:
            value = esc(item["value"])
        cards.append(f"""
          <div class="kpi">
            <div class="kpi-icon">{item['icon']}</div>
            <div class="kpi-label">{esc(item['label'])}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-hint">{esc(item.get('hint', ''))}</div>
          </div>""")
    st.html(f"<div class='kpi-grid'>{''.join(cards)}</div>")


def section(title: str, subtitle: str = "") -> None:
    sub = f"<div class='section-sub'>{esc(subtitle)}</div>" if subtitle else ""
    st.html(f"<div class='section-title'>{esc(title)}</div>{sub}")


def step(number: int, title: str, hint: str) -> None:
    st.html(f"""<div class="step"><span class="step-num">{number}</span>{esc(title)}</div>
                <p class="step-hint">{esc(hint)}</p>""")


def badge(level: str) -> str:
    css, label, emoji = RISK[level]
    return f"<span class='badge {css}'>{emoji} {label}</span>"


def result_card(result: dict, threshold: float) -> None:
    css, label, _ = RISK[result["risk_level"]]
    pct = round(result["churn_probability"] * 100)
    if result["churn_prediction"] == 1:
        text = (f"Ce client dépasse le seuil de décision ({fmt_pct(threshold)}) : "
                "il est <b>à risque de départ</b>. Une action de rétention est recommandée.")
    else:
        text = (f"Ce client reste sous le seuil de décision ({fmt_pct(threshold)}) : "
                "<b>pas d'action urgente</b> nécessaire.")
    st.html(f"""
      <div class="result {css}">
        <div class="result-label">Probabilité de départ</div>
        <div class="result-value"><span class="count" style="--target:{pct}"></span> %</div>
        {badge(result['risk_level'])}
        <div class="bar"><span style="width:{max(pct, 2)}%"></span></div>
        <div class="result-text">{text}</div>
      </div>
    """)


def actions_list(factors: list[dict]) -> int:
    """Affiche les actions de rétention liées aux facteurs de risque. Renvoie leur nombre."""
    items = [ACTIONS[f["feature"]] for f in factors
             if f["effect"] == "augmente le risque" and f["feature"] in ACTIONS]
    if items:
        st.html(action_cards(items))
    return len(items)


def action_cards(items: list[tuple[str, str, str]], numbered: bool = False) -> str:
    """HTML d'une liste de cartes (icône, titre, texte), apparition en cascade."""
    return "".join(
        f"""<div class="action" style="animation-delay:{i * 0.07:.2f}s">
              <div class="action-icon">{icon}</div>
              <div><b>{f"{i + 1}. " if numbered else ""}{esc(title)}</b>
                   <span>{esc(text)}</span></div></div>"""
        for i, (icon, title, text) in enumerate(items))


# ----------------------------------------------------------------------- graphiques Plotly
def _layout(fig: go.Figure, height: int, title: str = "") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50 if title else 10, b=10),
        title=dict(text=title, font=dict(size=15, color="#0f172a"), x=0.02),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#334155", size=13),
        hoverlabel=dict(bgcolor="#0f172a", font_color="#fff", font_family="Inter"),
        showlegend=False, transition=dict(duration=600, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def risk_gauge(probability: float, threshold: float, high: float) -> go.Figure:
    color = RED if probability >= high else AMBER if probability >= threshold else GREEN
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number=dict(suffix=" %", font=dict(size=44, color="#0f172a"), valueformat=".0f"),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=0, tickcolor="#cbd5e1",
                      tickvals=[0, threshold * 100, high * 100, 100],
                      ticktext=["0", f"{threshold * 100:.0f}", f"{high * 100:.0f}", "100"]),
            bar=dict(color=color, thickness=0.28),
            bgcolor="#f1f5f9", borderwidth=0,
            steps=[dict(range=[0, threshold * 100], color="#ecfdf5"),
                   dict(range=[threshold * 100, high * 100], color="#fffbeb"),
                   dict(range=[high * 100, 100], color="#fef2f2")],
            threshold=dict(line=dict(color="#0f172a", width=3), thickness=0.8,
                           value=threshold * 100),
        ),
    ))
    fig = _layout(fig, 290, "Jauge de risque")
    fig.update_layout(margin=dict(l=35, r=35, t=60, b=15))  # graduations 0 et 100 visibles
    return fig


def factors_chart(factors: list[dict]) -> go.Figure:
    factors = sorted(factors, key=lambda f: f["contribution"])
    names = [LABELS.get(f["feature"], f["feature"]) for f in factors]
    values = [f["contribution"] for f in factors]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker=dict(color=[RED if v > 0 else BLUE for v in values], cornerradius=6),
        hovertemplate="<b>%{y}</b><br>Contribution : %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#cbd5e1", line_width=1)
    fig = _layout(fig, 300, "Pourquoi ce résultat ? (rouge : augmente le risque)")
    fig.update_xaxes(title_text="Contribution au score (SHAP)")
    return fig


FRENCH = {  # modalités du dataset -> libellés affichés
    "Month-to-month": "Mensuel", "One year": "1 an", "Two year": "2 ans",
    "Fiber optic": "Fibre optique", "DSL": "DSL", "No": "Sans internet",
    "Electronic check": "Chèque électronique", "Mailed check": "Chèque postal",
    "Bank transfer (automatic)": "Prélèvement", "Credit card (automatic)": "Carte bancaire",
}


def rate_bar_chart(rows: list[dict], title: str, horizontal: bool = False,
                   global_rate: float | None = None) -> go.Figure:
    groups = [FRENCH.get(r["group"], r["group"]) for r in rows]
    rates = [r["churn_rate"] * 100 for r in rows]
    customers = [r["customers"] for r in rows]
    colors = [RED if r >= 40 else AMBER if r >= 20 else GREEN for r in rates]
    bar = go.Bar(
        x=rates if horizontal else groups, y=groups if horizontal else rates,
        orientation="h" if horizontal else "v",
        marker=dict(color=colors, cornerradius=8),
        text=[f"{r:.0f} %" for r in rates], textposition="outside", cliponaxis=False,
        customdata=customers,
        hovertemplate="<b>%{" + ("y" if horizontal else "x") + "}</b><br>"
                      "Churn : %{" + ("x" if horizontal else "y") + ":.1f} %<br>"
                      "Clients : %{customdata}<extra></extra>",
    )
    fig = go.Figure(bar)
    if global_rate is not None:
        line = dict(line_dash="dot", line_color=SLATE, annotation_font_color=SLATE,
                    annotation_font_size=11,
                    annotation_text=f"moyenne {global_rate * 100:.0f} %")
        if horizontal:  # étiquette sous l'axe, pour ne pas chevaucher les barres
            fig.add_vline(x=global_rate * 100, annotation_position="bottom", **line)
        else:
            fig.add_hline(y=global_rate * 100, annotation_position="top right", **line)
    fig = _layout(fig, 330, title)
    if horizontal:
        fig.update_layout(margin=dict(b=34))
    if horizontal:
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(ticksuffix=" %", range=[0, max(rates) * 1.25])
    else:
        fig.update_yaxes(ticksuffix=" %", range=[0, max(rates) * 1.25])
    return fig


def tenure_chart(rows: list[dict]) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[r["group"] for r in rows], y=[r["churn_rate"] * 100 for r in rows],
        mode="lines+markers+text", line=dict(color=BLUE, width=3, shape="spline"),
        marker=dict(size=10, color="#fff", line=dict(color=BLUE, width=3)),
        fill="tozeroy", fillcolor="rgba(37, 99, 235, 0.10)",
        text=[f"{r['churn_rate'] * 100:.0f} %" for r in rows], textposition="top right",
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Churn : %{y:.1f} %<extra></extra>",
    ))
    fig = _layout(fig, 330, "Le risque chute avec l'ancienneté")
    fig.update_yaxes(ticksuffix=" %", range=[0, 65])
    fig.update_layout(margin=dict(l=20, r=30))
    return fig


def donut_chart(counts: dict) -> go.Figure:
    order = ["faible", "moyen", "élevé"]
    fig = go.Figure(go.Pie(
        labels=[RISK[k][1] for k in order], values=[counts.get(k, 0) for k in order],
        hole=0.68, sort=False, marker=dict(colors=[GREEN, AMBER, RED], line=dict(color="#fff", width=3)),
        textinfo="percent", hovertemplate="<b>%{label}</b><br>%{value} clients<extra></extra>",
    ))
    fig = _layout(fig, 320, "Répartition des niveaux de risque")
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
    fig.add_annotation(text=f"<b>{sum(counts.values())}</b><br>clients", showarrow=False,
                       font=dict(size=18, color="#0f172a"))
    return fig


def probability_histogram(probabilities, threshold: float) -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=[p * 100 for p in probabilities], nbinsx=25,
        marker=dict(color=BLUE, line=dict(color="#fff", width=1), cornerradius=4), opacity=0.9,
        hovertemplate="%{x} %<br>%{y} clients<extra></extra>",
    ))
    fig.add_vline(x=threshold * 100, line_dash="dot", line_color=RED,
                  annotation_text="seuil de décision", annotation_font_color=RED)
    fig = _layout(fig, 320, "Distribution des probabilités")
    fig.update_xaxes(ticksuffix=" %", title_text="Probabilité de départ")
    fig.update_yaxes(title_text="Clients")
    return fig
