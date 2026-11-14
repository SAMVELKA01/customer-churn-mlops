"""Explication des prédictions avec SHAP (étape 7).

SHAP répartit une prédiction entre les features : pour un client,
    score = valeur de base + somme des contributions de chaque feature
La valeur de base est le score moyen du modèle. Une contribution positive
POUSSE vers le churn, une négative RETIENT le client.

Les contributions sont exprimées en log-odds (l'échelle interne de XGBoost) :
elles s'additionnent exactement, puis le total est converti en probabilité.

Ce module sera réutilisé par l'API et le dashboard pour afficher
« pourquoi ce client est-il à risque ? ».
"""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def get_feature_names(pipeline: Pipeline) -> np.ndarray:
    """Noms des 26 features telles que le modèle les reçoit."""
    return pipeline.named_steps["preprocessor"].named_steps["encode"].get_feature_names_out()


def transform_for_model(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Applique le préprocesseur et renvoie un DataFrame avec les noms de features."""
    values = pipeline.named_steps["preprocessor"].transform(X)
    return pd.DataFrame(values, columns=get_feature_names(pipeline), index=X.index)


def make_explainer(pipeline: Pipeline) -> shap.TreeExplainer:
    """Explainer SHAP exact et rapide pour les modèles à base d'arbres."""
    return shap.TreeExplainer(pipeline.named_steps["model"])


def explain(pipeline: Pipeline, X: pd.DataFrame, explainer=None) -> shap.Explanation:
    """Contributions SHAP de chaque feature pour chaque client de X."""
    explainer = explainer or make_explainer(pipeline)
    return explainer(transform_for_model(pipeline, X))


def top_factors(
    pipeline: Pipeline, client: pd.DataFrame, n: int = 5, explainer=None
) -> pd.DataFrame:
    """Les n features qui pèsent le plus dans la prédiction d'UN client.

    `client` est un DataFrame d'une ligne (données nettoyées, comme à l'entraînement).
    """
    if len(client) != 1:
        raise ValueError("top_factors attend exactement un client (une ligne)")

    contributions = pd.Series(explain(pipeline, client, explainer).values[0],
                              index=get_feature_names(pipeline))
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(n)
    return pd.DataFrame({
        "feature": top.index,
        "contribution": top.values,
        "effet": np.where(top.values > 0, "augmente le risque", "diminue le risque"),
    })
