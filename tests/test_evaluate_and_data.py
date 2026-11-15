"""Tests des métriques (src/churn/evaluate.py) et du chargement (src/churn/data.py)."""

import numpy as np
import pandas as pd
import pytest

from churn.data import EXPECTED_COLUMNS, load_processed_data, load_raw_data, save_processed_data
from churn.evaluate import business_cost, compute_metrics, find_best_threshold, threshold_analysis

# 4 clients : 2 partent (1), 2 restent (0). Le modèle les classe parfaitement.
Y_TRUE = np.array([0, 0, 1, 1])
Y_PROBA = np.array([0.1, 0.4, 0.35, 0.9])


# ------------------------------------------------------------------ métriques
def test_compute_metrics_by_hand():
    """Seuil 0,5 : seul le client à 0,9 est signalé -> 1 vrai positif, 1 partant raté."""
    m = compute_metrics(Y_TRUE, Y_PROBA, threshold=0.5)
    assert m["precision"] == 1.0    # 1 signalé, et il part vraiment
    assert m["recall"] == 0.5       # 1 partant détecté sur 2
    assert m["accuracy"] == 0.75    # 3 bonnes réponses sur 4
    assert m["flagged_rate"] == 0.25


def test_lower_threshold_increases_recall():
    high = compute_metrics(Y_TRUE, Y_PROBA, threshold=0.5)
    low = compute_metrics(Y_TRUE, Y_PROBA, threshold=0.3)
    assert low["recall"] > high["recall"]


def test_business_cost_counts_errors():
    y_pred = np.array([1, 0, 0, 1])  # 1 faux positif, 1 faux négatif
    assert business_cost(Y_TRUE, y_pred, cost_fn=5, cost_fp=1) == 6


def test_threshold_analysis_and_best_threshold():
    table = threshold_analysis(Y_TRUE, Y_PROBA)
    assert {"precision", "recall", "f1", "cost"} <= set(table.columns)
    best = find_best_threshold(Y_TRUE, Y_PROBA, criterion="f1")
    assert compute_metrics(Y_TRUE, Y_PROBA, best)["f1"] == table["f1"].max()


# ------------------------------------------------------------------ chargement
def test_missing_raw_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        load_raw_data(tmp_path / "absent.csv")


def test_wrong_csv_is_rejected(tmp_path):
    wrong = tmp_path / "wrong.csv"
    pd.DataFrame({"a": [1]}).to_csv(wrong, index=False)
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        load_raw_data(wrong)


def test_valid_raw_file_is_loaded(tmp_path, raw_customers):
    path = tmp_path / "raw.csv"
    raw_customers[EXPECTED_COLUMNS].to_csv(path, index=False)
    assert load_raw_data(path).shape == (len(raw_customers), 21)


def test_parquet_roundtrip_keeps_types(tmp_path):
    """Parquet doit conserver les types (contrairement au CSV)."""
    df = pd.DataFrame({"TotalCharges": [0.0, 99.5], "Churn": [0, 1]})
    path = save_processed_data(df, tmp_path / "sub" / "clean.parquet")
    pd.testing.assert_frame_equal(load_processed_data(path), df)
