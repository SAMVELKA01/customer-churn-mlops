"""Tests du feature engineering (src/churn/features.py)."""

import numpy as np
import pandas as pd

from churn.cleaning import clean_data
from churn.features import (
    add_features,
    build_preprocessor,
    split_features_target,
    split_train_test,
)

N_FEATURES = 26  # nombre de colonnes produites par le préprocesseur


def test_no_internet_service_is_replaced_by_no(raw_customers):
    enriched = add_features(clean_data(raw_customers))
    assert "No internet service" not in enriched["OnlineSecurity"].values
    assert "No phone service" not in enriched["MultipleLines"].values


def test_num_protection_services_counts_yes(raw_customers):
    enriched = add_features(clean_data(raw_customers)).set_index("customerID")
    assert enriched.loc["TEST-0001", "num_protection_services"] == 2  # Security + TechSupport
    assert enriched.loc["TEST-LOYAL", "num_protection_services"] == 4
    assert enriched.loc["TEST-NOSERV", "num_protection_services"] == 0


def test_split_features_target_separates_churn(raw_customers):
    X, y = split_features_target(clean_data(raw_customers))
    assert "Churn" not in X.columns
    assert y.name == "Churn"


def test_preprocessor_produces_numbers_without_nan(raw_customers):
    X, _ = split_features_target(clean_data(raw_customers))
    transformed = build_preprocessor().fit(X).transform(X)
    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


def test_trained_preprocessor_outputs_26_features(predictor, raw_customers):
    """Sur le vrai modèle (appris sur toutes les modalités), on attend 26 features.
    (Nos 5 clients de test ne contiennent pas toutes les modalités : un
    préprocesseur appris sur eux seuls produirait moins de colonnes.)"""
    preprocessor = predictor.model.named_steps["preprocessor"]
    X = predictor.prepare(raw_customers.drop(columns="Churn"))
    assert preprocessor.transform(X).shape == (len(X), N_FEATURES)


def test_unknown_category_does_not_crash(predictor, raw_customers):
    preprocessor = predictor.model.named_steps["preprocessor"]
    weird = predictor.prepare(raw_customers.drop(columns="Churn")).head(1)
    weird = weird.assign(PaymentMethod="Bitcoin")
    assert preprocessor.transform(weird).shape == (1, N_FEATURES)


def test_split_is_stratified():
    """Avec 25 % de churn, train et test doivent garder la même proportion."""
    y = pd.Series([1] * 25 + [0] * 75, name="Churn")
    X = pd.DataFrame({"a": range(100)})
    _, _, y_train, y_test = split_train_test(X, y)
    assert y_train.mean() == y_test.mean() == 0.25
