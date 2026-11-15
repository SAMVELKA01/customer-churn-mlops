"""Nettoyage des données brutes (étape 2).

Chaque correction répond à un constat de l'analyse (notebook 01).
`clean_data` est une fonction PURE : elle reçoit un DataFrame et en
renvoie un nouveau, sans modifier l'original ni lire/écrire de fichier.
Elle pourra donc être réutilisée telle quelle par l'API pour nettoyer
les données d'un nouveau client avant la prédiction.

Exécution en ligne de commande (lit data/raw, écrit data/processed) :
    python -m churn.cleaning
"""

import pandas as pd

from churn.config import TARGET


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les corrections identifiées à l'étape 1."""
    df = df.copy()  # ne jamais modifier le DataFrame reçu en argument

    # 1. Supprimer les espaces parasites autour des valeurs texte
    text_cols = df.select_dtypes(exclude="number").columns
    #    (uniquement sur les valeurs texte : une colonne peut mélanger texte et
    #    nombres, ex. TotalCharges = "99.5" pour un client et 4200.0 pour un autre)
    for col in text_cols:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    # 2. TotalCharges : texte -> nombre.
    #    errors="coerce" transforme les valeurs non convertibles ("") en NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    #    Ces NaN sont des clients de tenure 0 : pas encore facturés -> 0.
    new_customers = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[new_customers, "TotalCharges"] = 0.0

    # 3. SeniorCitizen : 0/1 -> No/Yes, comme les autres variables binaires.
    #    Seulement si la colonne est encore numérique : on peut ainsi réappliquer
    #    clean_data sur des données déjà nettoyées sans les abîmer.
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # 4. Cible : Yes/No -> 1/0.
    #    La condition permet de nettoyer aussi un client SANS cible
    #    (cas de l'API, où l'on cherche justement à la prédire).
    #    (Seulement si elle est encore en texte : idempotence, comme SeniorCitizen.)
    if TARGET in df.columns and not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

    return df


def check_clean_data(df: pd.DataFrame) -> None:
    """Vérifie que le nettoyage a produit des données exploitables.

    Lève une ValueError avec un message explicite au premier problème.
    (On évite `assert` dans du code applicatif : Python peut les désactiver.)
    """
    nan_counts = df.isna().sum()
    if nan_counts.sum() > 0:
        raise ValueError(f"Valeurs manquantes restantes :\n{nan_counts[nan_counts > 0]}")

    if not pd.api.types.is_float_dtype(df["TotalCharges"]):
        raise ValueError("TotalCharges n'est pas numérique")

    if not set(df["SeniorCitizen"].unique()) <= {"No", "Yes"}:
        raise ValueError("SeniorCitizen doit valoir 'No' ou 'Yes'")

    if TARGET in df.columns and not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} doit valoir 0 ou 1")


if __name__ == "__main__":
    from churn.data import load_raw_data, save_processed_data

    raw = load_raw_data()
    clean = clean_data(raw)
    check_clean_data(clean)
    path = save_processed_data(clean)
    print(f"{len(clean)} lignes nettoyées -> {path}")
