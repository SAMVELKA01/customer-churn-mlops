"""Tests du modèle sauvegardé et du prédicteur (src/churn/predict.py)."""

import pytest
import sklearn
import xgboost

from churn.predict import REQUIRED_COLUMNS


def test_metadata_matches_installed_versions(predictor):
    """Le modèle doit être rechargé avec les versions utilisées à l'entraînement."""
    versions = predictor.metadata["versions"]
    assert versions["scikit-learn"] == sklearn.__version__
    assert versions["xgboost"] == xgboost.__version__


def test_model_quality_is_recorded(predictor):
    """Garde-fou : le modèle livré doit rester au niveau validé à l'étape 6."""
    assert predictor.metadata["test_metrics"]["roc_auc"] >= 0.80
    assert 0 < predictor.threshold < 1


def test_predict_output_format(predictor, raw_customers):
    result = predictor.predict(raw_customers.drop(columns="Churn"))
    assert list(result.columns) == ["churn_probability", "churn_prediction", "risk_level"]
    assert len(result) == len(raw_customers)
    assert result["churn_probability"].between(0, 1).all()
    assert set(result["churn_prediction"]) <= {0, 1}


def test_risky_customer_scores_higher_than_loyal(predictor, raw_customers):
    """Test de cohérence métier : le profil à risque doit avoir un risque plus élevé."""
    result = predictor.predict(raw_customers).set_index(raw_customers["customerID"])
    risky = result.loc["TEST-RISKY", "churn_probability"]
    loyal = result.loc["TEST-LOYAL", "churn_probability"]
    assert risky > 0.5 > loyal


def test_decision_and_risk_level_follow_thresholds(predictor, raw_customers):
    result = predictor.predict(raw_customers)
    for proba, decision, level in result.itertuples(index=False):
        assert decision == int(proba >= predictor.threshold)
        assert level == predictor.risk_level(proba)


@pytest.mark.parametrize("proba, expected", [(0.05, "faible"), (0.45, "moyen"), (0.9, "élevé")])
def test_risk_level(predictor, proba, expected):
    assert predictor.risk_level(proba) == expected


def test_optional_columns_can_be_missing(predictor, raw_customers):
    """customerID et gender ne servent pas au modèle : leur absence ne gêne pas."""
    result = predictor.predict(raw_customers.drop(columns=["customerID", "gender", "Churn"]))
    assert len(result) == len(raw_customers)


def test_missing_required_column_raises_clear_error(predictor, raw_customers):
    with pytest.raises(ValueError, match="Contract"):
        predictor.predict(raw_customers.drop(columns="Contract"))


def test_required_columns_list():
    assert len(REQUIRED_COLUMNS) == 18
    assert "customerID" not in REQUIRED_COLUMNS
