"""Évaluation du modèle et choix du seuil de décision (étape 6).

Deux règles :
- le SEUIL se choisit sur le train, à partir de prédictions « hors pli »
  (chaque client est prédit par un modèle qui ne l'a pas vu) ;
- le jeu de TEST n'est utilisé qu'une seule fois, à la fin, pour mesurer
  la performance finale avec le seuil déjà choisi.

Exécution en ligne de commande :
    python -m churn.evaluate
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict

from churn.train import CV

# Hypothèse métier pour l'analyse de coût : rater un client qui part
# (faux négatif) coûte 5 fois plus cher qu'une offre de rétention envoyée
# à un client qui serait resté (faux positif). À ajuster avec le métier.
COST_FN = 5
COST_FP = 1


def get_oof_probas(pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> np.ndarray:
    """Probabilités « hors pli » : chaque client du train est prédit par un
    modèle entraîné sur les 4 autres plis. Sert à choisir le seuil sans
    toucher au test et sans tricher sur le train."""
    return cross_val_predict(pipeline, X_train, y_train, cv=CV, method="predict_proba")[:, 1]


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """Toutes les métriques pour un seuil donné."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, y_proba),          # indépendant du seuil
        "pr_auc": average_precision_score(y_true, y_proba),  # indépendant du seuil
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "flagged_rate": y_pred.mean(),  # part des clients signalés « à risque »
    }


def business_cost(y_true, y_pred, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> float:
    """Coût total des erreurs selon l'hypothèse métier."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    false_negatives = ((y_pred == 0) & (y_true == 1)).sum()
    false_positives = ((y_pred == 1) & (y_true == 0)).sum()
    return cost_fn * false_negatives + cost_fp * false_positives


def threshold_analysis(y_true, y_proba, thresholds=None) -> pd.DataFrame:
    """Precision, recall, F1, part signalée et coût pour une série de seuils."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "flagged_rate": y_pred.mean(),
            "cost": business_cost(y_true, y_pred),
        })
    return pd.DataFrame(rows).set_index("threshold")


def find_best_threshold(y_true, y_proba, criterion: str = "f1") -> float:
    """Seuil qui maximise le F1 (criterion="f1") ou minimise le coût ("cost")."""
    table = threshold_analysis(y_true, y_proba)
    if criterion == "cost":
        return float(table["cost"].idxmin())
    return float(table["f1"].idxmax())


# ----------------------------------------------------------------- graphiques
def plot_confusion_matrix(y_true, y_pred, ax=None):
    ax = ax or plt.gca()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Reste (0)", "Part (1)"],
        cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Réalité")
    return ax


def plot_roc_pr_calibration(y_true, y_proba, name: str = "XGBoost"):
    """Courbe ROC, courbe Precision-Recall et courbe de calibration côte à côte."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    RocCurveDisplay.from_predictions(y_true, y_proba, name=name, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "k--", label="Hasard (AUC = 0,5)")
    axes[0].set_title("Courbe ROC")
    axes[0].legend(loc="lower right")

    PrecisionRecallDisplay.from_predictions(y_true, y_proba, name=name, ax=axes[1])
    axes[1].axhline(np.mean(y_true), color="k", linestyle="--", label="Hasard (= taux de churn)")
    axes[1].set_title("Courbe Precision-Recall")
    axes[1].legend(loc="upper right")

    CalibrationDisplay.from_predictions(y_true, y_proba, n_bins=10, name=name, ax=axes[2])
    axes[2].set_title("Calibration : probabilité prédite vs réelle")

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import warnings

    from churn.data import load_processed_data
    from churn.features import split_features_target, split_train_test
    from churn.train import build_final_model

    warnings.filterwarnings("ignore")
    X, y = split_features_target(load_processed_data())
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    # 1. Seuil choisi sur le train (prédictions hors pli)
    oof = get_oof_probas(build_final_model(), X_train, y_train)
    threshold = find_best_threshold(y_train, oof, criterion="f1")

    # 2. Entraînement final sur tout le train, puis UNE évaluation sur le test
    model = build_final_model().fit(X_train, y_train)
    test_proba = model.predict_proba(X_test)[:, 1]

    print(f"Seuil retenu (F1 max, train hors pli) : {threshold:.2f}")
    print(pd.Series(compute_metrics(y_test, test_proba, threshold)).round(3).to_string())
