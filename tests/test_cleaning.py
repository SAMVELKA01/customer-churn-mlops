"""Tests du nettoyage (src/churn/cleaning.py)."""

import pandas as pd
import pytest

from churn.cleaning import check_clean_data, clean_data


def test_total_charges_becomes_numeric(raw_customers):
    clean = clean_data(raw_customers)
    assert pd.api.types.is_float_dtype(clean["TotalCharges"])


def test_blank_total_charges_of_new_customer_becomes_zero(raw_customers):
    clean = clean_data(raw_customers)
    new = clean[clean["customerID"] == "TEST-NEW"]
    assert new["TotalCharges"].iloc[0] == 0.0


def test_senior_citizen_is_mapped_to_yes_no(raw_customers):
    clean = clean_data(raw_customers)
    assert set(clean["SeniorCitizen"]) == {"No", "Yes"}


def test_churn_is_encoded_as_0_1(raw_customers):
    clean = clean_data(raw_customers)
    assert clean["Churn"].tolist() == [0, 1, 0, 0, 0]


def test_input_dataframe_is_not_modified(raw_customers):
    before = raw_customers.copy()
    clean_data(raw_customers)
    pd.testing.assert_frame_equal(raw_customers, before)


def test_cleaning_twice_gives_same_result(raw_customers):
    """Idempotence : réappliquer le nettoyage ne doit rien abîmer."""
    once = clean_data(raw_customers)
    twice = clean_data(once)
    pd.testing.assert_frame_equal(once, twice)


def test_works_without_target_column(raw_customers):
    """Cas de l'API : un nouveau client n'a pas de colonne Churn."""
    clean = clean_data(raw_customers.drop(columns="Churn"))
    assert "Churn" not in clean.columns
    check_clean_data(clean)


def test_mixed_text_and_numbers_in_total_charges(raw_customers):
    """Régression du bug corrigé à l'étape 9 : "99.5" et 4200.0 dans la même colonne."""
    raw_customers["TotalCharges"] = raw_customers["TotalCharges"].astype(object)
    raw_customers.loc[1, "TotalCharges"] = 4200.0
    clean = clean_data(raw_customers)
    assert clean.loc[1, "TotalCharges"] == 4200.0
    assert clean["TotalCharges"].isna().sum() == 0


def test_check_detects_invalid_total_charges(raw_customers):
    raw_customers.loc[0, "TotalCharges"] = "abc"  # tenure 12 : ce n'est pas un nouveau client
    with pytest.raises(ValueError, match="TotalCharges"):
        check_clean_data(clean_data(raw_customers))


def test_check_accepts_valid_data(raw_customers):
    check_clean_data(clean_data(raw_customers))  # ne doit lever aucune erreur
