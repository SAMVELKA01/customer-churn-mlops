"""Chiffres clés de l'analyse pour la page d'accueil du dashboard.

Le dashboard (conteneur Docker séparé) n'a pas accès aux données Kaggle.
On lui fournit donc un petit fichier JSON d'AGRÉGATS (taux de churn par
groupe, médianes...) : aucune donnée client individuelle n'y figure.

Régénérer le fichier après un changement de données :
    python -m churn.insights
"""

import json
from pathlib import Path

import pandas as pd

from churn.config import PROJECT_ROOT, TARGET

INSIGHTS_FILE = PROJECT_ROOT / "app" / "assets" / "insights.json"

TENURE_BINS = [0, 6, 12, 24, 48, 72]
TENURE_LABELS = ["0-6 mois", "7-12 mois", "13-24 mois", "25-48 mois", "49-72 mois"]


def churn_rate_by(df: pd.DataFrame, column: str | pd.Series) -> list[dict]:
    """Taux de churn et effectif par modalité, triés du plus risqué au moins risqué."""
    grouped = df.groupby(column, observed=True)[TARGET].agg(["mean", "size"])
    grouped = grouped.sort_values("mean", ascending=False)
    return [{"group": str(group), "churn_rate": round(float(row["mean"]), 4),
             "customers": int(row["size"])} for group, row in grouped.iterrows()]


def build_insights(df: pd.DataFrame) -> dict:
    """Agrégats calculés sur les données NETTOYÉES (Churn en 0/1)."""
    tenure_group = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS,
                          include_lowest=True)
    by_tenure = churn_rate_by(df, tenure_group)
    order = {label: i for i, label in enumerate(TENURE_LABELS)}
    by_tenure.sort(key=lambda row: order[row["group"]])  # ordre chronologique

    return {
        "n_customers": int(len(df)),
        "churn_rate": round(float(df[TARGET].mean()), 4),
        "n_churned": int(df[TARGET].sum()),
        "median_monthly_charges": {
            "stayed": round(float(df.loc[df[TARGET] == 0, "MonthlyCharges"].median()), 2),
            "churned": round(float(df.loc[df[TARGET] == 1, "MonthlyCharges"].median()), 2),
        },
        "median_tenure": {
            "stayed": float(df.loc[df[TARGET] == 0, "tenure"].median()),
            "churned": float(df.loc[df[TARGET] == 1, "tenure"].median()),
        },
        "by_contract": churn_rate_by(df, "Contract"),
        "by_tenure": by_tenure,
        "by_internet": churn_rate_by(df, "InternetService"),
        "by_payment": churn_rate_by(df, "PaymentMethod"),
    }


def save_insights(insights: dict, path: Path = INSIGHTS_FILE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(insights, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    from churn.data import load_processed_data

    output = save_insights(build_insights(load_processed_data()))
    print(f"Chiffres clés enregistrés : {output.relative_to(PROJECT_ROOT)}")
