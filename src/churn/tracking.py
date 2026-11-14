"""Suivi des expériences avec MLflow (étape 8).

Vocabulaire MLflow :
- une EXPÉRIENCE regroupe des essais sur un même problème ("churn-prediction") ;
- un RUN est un essai : on y enregistre des PARAMÈTRES (réglages), des
  MÉTRIQUES (scores), des ARTEFACTS (figures, modèle) et des TAGS (étiquettes) ;
- le REGISTRE DE MODÈLES conserve des versions numérotées d'un modèle, et un
  ALIAS ("champion") désigne la version à utiliser en production.

Exécution en ligne de commande :
    python -m churn.tracking
Puis interface web :
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import hashlib

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.models import infer_signature

from churn.config import (
    MLFLOW_ARTIFACTS_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    TEST_SIZE,
)
from churn.evaluate import (
    compute_metrics,
    find_best_threshold,
    get_oof_probas,
    plot_confusion_matrix,
    plot_roc_pr_calibration,
)
from churn.train import build_final_model, compare_models

# Types de code que MLflow (format skops) a le droit de recharger.
# Sécurité : un fichier de modèle ne doit pas pouvoir exécuter du code inconnu.
TRUSTED_TYPES = [
    "churn.features.add_features",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


def setup_mlflow(experiment_name: str = MLFLOW_EXPERIMENT_NAME) -> str:
    """Configure MLflow et crée l'expérience si besoin. Renvoie son identifiant."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            experiment_name, artifact_location=MLFLOW_ARTIFACTS_DIR.as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    return experiment_id


def data_fingerprint(path=PROCESSED_DATA_FILE) -> str:
    """Empreinte MD5 du fichier de données : prouve sur quelles données
    exactes un modèle a été entraîné (si les données changent, l'empreinte change)."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def common_tags() -> dict:
    return {
        "data_file": PROCESSED_DATA_FILE.name,
        "data_md5": data_fingerprint(),
        "test_size": str(TEST_SIZE),
        "random_state": str(RANDOM_STATE),
    }


def log_model_comparison(models: dict, X_train, y_train) -> pd.DataFrame:
    """Un run par modèle candidat, avec ses scores de validation croisée."""
    results = compare_models(models, X_train, y_train)
    for name, row in results.iterrows():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({**common_tags(), "stage": "comparison", "model_type": name})
            mlflow.log_params(models[name].get_params())
            mlflow.log_metrics({f"cv_{metric}": value for metric, value in row.items()})
    return results


def train_and_register(X_train, y_train, X_test, y_test) -> dict:
    """Entraîne le modèle final, le trace dans un run et l'enregistre au registre.

    Reprend exactement la démarche de l'étape 6 : seuil choisi sur les
    prédictions hors pli du train, puis une seule évaluation sur le test.
    """
    with mlflow.start_run(run_name="xgboost-final") as run:
        mlflow.set_tags({**common_tags(), "stage": "final", "model_type": "XGBoost"})

        # 1. Seuil choisi sur le train (hors pli) + métriques de validation croisée
        oof = get_oof_probas(build_final_model(), X_train, y_train)
        threshold = find_best_threshold(y_train, oof, criterion="f1")
        cv_metrics = compute_metrics(y_train, oof, threshold)

        # 2. Entraînement final sur tout le train, évaluation unique sur le test
        model = build_final_model().fit(X_train, y_train)
        test_proba = model.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, test_proba, threshold)

        # 3. Paramètres : hyperparamètres du modèle + seuil de décision
        xgb_params = model.named_steps["model"].get_params()
        mlflow.log_params({k: v for k, v in xgb_params.items() if v is not None})
        mlflow.log_params({"decision_threshold": threshold, "n_train": len(X_train),
                           "n_test": len(X_test)})

        # 4. Métriques
        mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items() if k != "threshold"})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if k != "threshold"})

        # 5. Figures (artefacts)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        plot_confusion_matrix(y_test, (test_proba >= threshold).astype(int), ax=ax)
        ax.set_title(f"Test — seuil {threshold}")
        mlflow.log_figure(fig, "figures/confusion_matrix_test.png")
        plt.close(fig)
        fig = plot_roc_pr_calibration(y_test, test_proba)
        mlflow.log_figure(fig, "figures/roc_pr_calibration_test.png")
        plt.close(fig)

        # 6. Modèle : signature (schéma des entrées/sorties), exemple, registre
        signature = infer_signature(X_train.head(), test_proba[:5])
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            pyfunc_predict_fn="predict_proba",  # renvoyer des probabilités, pas 0/1
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=TRUSTED_TYPES,
        )

    # 7. Registre : la nouvelle version devient le "champion"
    client = mlflow.MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", version)
    client.set_model_version_tag(REGISTERED_MODEL_NAME, version,
                                 "decision_threshold", str(threshold))
    client.set_model_version_tag(REGISTERED_MODEL_NAME, version,
                                 "test_roc_auc", f"{test_metrics['roc_auc']:.4f}")

    return {"run_id": run.info.run_id, "version": version, "threshold": threshold,
            "test_metrics": test_metrics}


def load_champion():
    """Charge la version "champion" du registre (pipeline scikit-learn complet)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@champion")


if __name__ == "__main__":
    import warnings

    from churn.data import load_processed_data
    from churn.features import split_features_target, split_train_test
    from churn.train import get_models

    warnings.filterwarnings("ignore")
    X, y = split_features_target(load_processed_data())
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    setup_mlflow()
    print("1/2 Comparaison des modèles (un run par modèle)...")
    comparison = log_model_comparison(get_models(y_train), X_train, y_train)
    print(comparison[["roc_auc", "recall", "precision"]].round(3).to_string())

    print("\n2/2 Modèle final : entraînement, traçage et enregistrement...")
    result = train_and_register(X_train, y_train, X_test, y_test)
    print(f"Run {result['run_id'][:8]} | {REGISTERED_MODEL_NAME} version {result['version']}"
          f" = champion | seuil {result['threshold']}"
          f" | test ROC-AUC {result['test_metrics']['roc_auc']:.3f}")
    print("\nInterface : mlflow ui --backend-store-uri sqlite:///mlflow.db")
