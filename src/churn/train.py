"""Entraînement et comparaison des modèles (étape 5).

Principe : chaque modèle est placé au bout du préprocesseur dans un
Pipeline unique. Ainsi, pendant la validation croisée, le préprocesseur
est réappris à l'intérieur de chaque pli : aucune fuite de données.

Le jeu de TEST n'est jamais utilisé ici : il est réservé à l'évaluation
finale (étape 6). Toutes les comparaisons se font sur le TRAIN, par
validation croisée.

Exécution en ligne de commande :
    python -m churn.train
"""

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn.config import RANDOM_STATE
from churn.features import build_preprocessor

# Métriques suivies pendant la validation croisée (détaillées à l'étape 6)
SCORING = ["roc_auc", "recall", "precision", "f1", "accuracy"]
# Métrique principale pour choisir un modèle : indépendante du seuil de décision
MAIN_METRIC = "roc_auc"

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_pipeline(model) -> Pipeline:
    """Préprocesseur + modèle = un seul objet à entraîner, évaluer et sauvegarder."""
    return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])


def get_models(y_train: pd.Series) -> dict:
    """Modèles candidats, du plus simple au plus complexe.

    Le déséquilibre (26,5 % de churn) est compensé en donnant plus de poids
    aux clients qui partent : class_weight="balanced" ou scale_pos_weight.
    """
    neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()  # ≈ 2,77

    return {
        # Référence minimale : prédit toujours la classe majoritaire ("reste").
        # Tout vrai modèle doit faire nettement mieux.
        "Baseline (Dummy)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            scale_pos_weight=neg_pos_ratio, eval_metric="logloss",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }


def compare_models(models: dict, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Validation croisée 5 plis de chaque modèle. Renvoie moyennes et écarts-types.

    `train_roc_auc` est le score sur les données d'apprentissage : un grand
    écart avec `roc_auc` (validation) signale du sur-apprentissage.
    """
    rows = []
    for name, model in models.items():
        scores = cross_validate(
            build_pipeline(model), X_train, y_train,
            cv=CV, scoring=SCORING, return_train_score=True, n_jobs=-1,
        )
        row = {"model": name}
        for metric in SCORING:
            row[metric] = scores[f"test_{metric}"].mean()
            row[f"{metric}_std"] = scores[f"test_{metric}"].std()
        row["train_roc_auc"] = scores["train_roc_auc"].mean()
        row["fit_time_s"] = scores["fit_time"].mean()
        rows.append(row)

    return pd.DataFrame(rows).set_index("model").sort_values(MAIN_METRIC, ascending=False)


# Espaces de recherche des hyperparamètres.
# Les noms sont préfixés par "model__" car le modèle est l'étape "model" du Pipeline.
PARAM_DISTRIBUTIONS = {
    "Logistic Regression": {
        "model__C": loguniform(1e-3, 1e2),  # force de régularisation (petit = plus simple)
    },
    "XGBoost": {
        "model__n_estimators": randint(100, 600),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 10),
        "model__subsample": uniform(0.6, 0.4),         # entre 0,6 et 1,0
        "model__colsample_bytree": uniform(0.6, 0.4),
    },
}


def tune_model(name: str, model, X_train, y_train, n_iter: int = 30) -> RandomizedSearchCV:
    """Recherche aléatoire d'hyperparamètres, évaluée par validation croisée."""
    search = RandomizedSearchCV(
        build_pipeline(model),
        param_distributions=PARAM_DISTRIBUTIONS[name],
        n_iter=n_iter, scoring=MAIN_METRIC, cv=CV,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    return search.fit(X_train, y_train)


def build_final_model() -> Pipeline:
    """Modèle retenu : XGBoost avec les hyperparamètres optimisés à l'étape 5.

    Valeurs trouvées par `tune_model("XGBoost", ...)` (30 essais, CV 5 plis) :
    ROC-AUC en validation croisée 0,849 contre 0,846 pour la régression
    logistique optimisée (meilleur sur 3 plis sur 5 + 1 égalité).

    Révision de l'étape 6 : SANS `scale_pos_weight`. Le poids donnait le même
    ROC-AUC (0,849) mais des probabilités surestimées (41 % de risque moyen
    prédit pour 26,5 % de churn réel). Sans poids, les probabilités sont
    fiables (26,6 %) et le déséquilibre est géré par le seuil de décision
    (voir churn.evaluate).
    """
    model = XGBClassifier(
        n_estimators=367, learning_rate=0.0344, max_depth=2, min_child_weight=4,
        subsample=0.7007, colsample_bytree=0.8812,
        eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
    )
    return build_pipeline(model)


def fit_final_model(X_train, y_train, X_test, y_test) -> dict:
    """Démarche complète des étapes 5-6 pour le modèle retenu :
    seuil choisi sur le train (hors pli), entraînement sur tout le train,
    évaluation unique sur le test.

    Renvoie le modèle entraîné, le seuil et les métriques.
    """
    # Import local : churn.evaluate importe lui-même ce module (CV)
    from churn.evaluate import compute_metrics, find_best_threshold, get_oof_probas

    oof = get_oof_probas(build_final_model(), X_train, y_train)
    threshold = find_best_threshold(y_train, oof, criterion="f1")

    model = build_final_model().fit(X_train, y_train)
    test_proba = model.predict_proba(X_test)[:, 1]

    return {
        "model": model,
        "threshold": threshold,
        "cv_metrics": compute_metrics(y_train, oof, threshold),
        "test_metrics": compute_metrics(y_test, test_proba, threshold),
    }


if __name__ == "__main__":
    import argparse
    import warnings

    from churn.data import load_processed_data
    from churn.features import split_features_target, split_train_test
    from churn.predict import save_model

    parser = argparse.ArgumentParser(description="Entraînement du modèle de churn")
    parser.add_argument("--compare", action="store_true",
                        help="comparer les modèles candidats au lieu d'entraîner le modèle final")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    X, y = split_features_target(load_processed_data())
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    if args.compare:
        results = compare_models(get_models(y_train), X_train, y_train)
        cols = ["roc_auc", "roc_auc_std", "recall", "precision", "f1", "accuracy", "train_roc_auc"]
        print(results[cols].round(3).to_string())
    else:
        result = fit_final_model(X_train, y_train, X_test, y_test)
        model_path, metadata_path = save_model(
            result["model"], result["threshold"], result["test_metrics"]
        )
        print(f"Modèle entraîné | seuil {result['threshold']} "
              f"| test ROC-AUC {result['test_metrics']['roc_auc']:.3f}")
        print(f"Sauvegardé : {model_path.name} + {metadata_path.name} (dossier models/)")
