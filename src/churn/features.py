"""Feature engineering et préparation des données pour les modèles (étape 4).

Trois responsabilités :
1. `add_features` : créer/simplifier des variables à partir des constats de l'EDA ;
2. `build_preprocessor` : transformer les colonnes en nombres utilisables par
   un modèle (encodage des catégories, mise à l'échelle des nombres) ;
3. `split_train_test` : séparer les données d'entraînement et de test.

Le préprocesseur est un objet scikit-learn : il APPREND ses paramètres
(moyennes, catégories...) uniquement sur le jeu d'entraînement avec `.fit()`,
puis les APPLIQUE à n'importe quelles données avec `.transform()`.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn.config import RANDOM_STATE, TARGET, TEST_SIZE

# --- Colonnes de services qui contiennent une modalité "pas de service" ---
INTERNET_ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
PROTECTION_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]

# --- Colonnes utilisées par le modèle ---
# Non listées donc ignorées : customerID (identifiant) et gender (aucun effet
# observé à l'EDA, et éviter de décider d'une action commerciale selon le sexe).
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "num_protection_services"]
CATEGORICAL_FEATURES = [
    "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    *INTERNET_ADDONS,
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Simplifie les modalités redondantes et crée de nouvelles variables."""
    df = df.copy()

    # 1. "No internet service" répète l'information de InternetService == "No"
    #    (7,4 % de churn dans 7 colonnes à l'EDA). On la ramène à "No" :
    #    chaque option devient une simple question oui/non.
    df[INTERNET_ADDONS] = df[INTERNET_ADDONS].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

    # 2. Nombre d'options de protection souscrites (0 à 4).
    #    L'EDA montre ~40 % de churn sans protection : un compteur résume
    #    cette information en une seule variable.
    df["num_protection_services"] = (df[PROTECTION_SERVICES] == "Yes").sum(axis=1)

    return df


def build_preprocessor() -> Pipeline:
    """Construit la chaîne de transformation : features -> encodage/échelle."""
    encode = ColumnTransformer(
        transformers=[
            # Nombres : centrés-réduits (moyenne 0, écart-type 1)
            ("num", StandardScaler(), NUMERIC_FEATURES),
            # Catégories : une colonne 0/1 par modalité.
            # drop="if_binary" : pour Yes/No, une seule colonne suffit.
            # handle_unknown="ignore" : une modalité jamais vue -> que des 0, pas d'erreur.
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                  sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # toute autre colonne (customerID, gender...) est écartée
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("encode", encode),
    ])


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare les variables explicatives (X) de la cible (y)."""
    return df.drop(columns=TARGET), df[TARGET]


def split_train_test(X: pd.DataFrame, y: pd.Series):
    """Découpage 80/20 STRATIFIÉ : même proportion de churn dans train et test."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
