# Roadmap — Customer Churn Prediction (ML & MLOps)

Feuille de route de référence du projet, suivie jusqu'à la fin.
Elle est mise à jour à chaque étape validée.

**Légende** : ✅ terminé · 🟡 en cours / à valider · ⬜ à faire

---

## 📍 Où en est-on ?

| | |
|---|---|
| **Phase actuelle** | Phase 5 — Qualité & industrialisation |
| **Étape actuelle** | 14. GitHub Actions CI/CD 🟡 (réalisée, en attente de validation) |
| **Prochaine étape** | 15. Finalisation & présentation |
| **Avancement** | 14 étapes sur 14 réalisées (+ initialisation et refonte du dashboard) ; reste la finalisation |

```
Phase 0 ██ Initialisation             ✅
Phase 1 ████████ Données               ✅ ✅ ✅ ✅
Phase 2 ██████ Modélisation            ✅ ✅ ✅
Phase 3 ████ Suivi & packaging         ✅ ✅
Phase 4 ████ Mise à disposition        ✅ ✅ (+ refonte visuelle ✅)
Phase 5 ██████ Qualité & industrialis. ✅ ✅ 🟡     ◄── VOUS ÊTES ICI
Phase 6 ██ Clôture                     ⬜
```

---

## Vue d'ensemble

| Phase | Question à laquelle elle répond | Étapes |
|---|---|---|
| **0. Initialisation** | Comment organiser le projet ? | 0 |
| **1. Données** | Que contiennent les données, et comment les rendre exploitables ? | 1 → 4 |
| **2. Modélisation** | Quel modèle prédit le mieux le churn, et pourquoi ? | 5 → 7 |
| **3. Suivi & packaging** | Comment tracer les expériences et livrer un modèle réutilisable ? | 8 → 9 |
| **4. Mise à disposition** | Comment des utilisateurs obtiennent-ils une prédiction ? | 10 → 11 |
| **5. Qualité & industrialisation** | Comment garantir que tout fonctionne, partout, automatiquement ? | 12 → 14 |
| **6. Clôture** | Comment présenter le projet ? | 15 |

Fil conducteur : **CSV brut → données propres → features → modèle → modèle tracé et sérialisé → API → dashboard → tests → conteneurs → CI/CD**.

---

## Phase 0 — Initialisation ✅

### Étape 0 · Initialisation du projet ✅
- **Composants** : arborescence des dossiers, environnement virtuel `.venv`, `requirements.txt` / `requirements-dev.txt` (versions figées), `pyproject.toml` (package `churn` installable en mode éditable), `.gitignore`, `README.md`, dépôt Git, dataset Kaggle dans `data/raw/`
- **Concepts** : src layout, versions figées pour la sérialisation, données non versionnées
- **Livrable** : projet installable, premier commit

---

## Phase 1 — Comprendre et préparer les données

### Étape 1 · Data Analysis ✅
- **Composants** : `src/churn/config.py` (chemins, constantes), `src/churn/data.py` (`load_raw_data` + contrôle des colonnes), `notebooks/01_data_analysis.ipynb`
- **Concepts** : valeurs manquantes déguisées, types révélateurs, déséquilibre de classes
- **Résultats** : 7043 clients × 21 colonnes ; `TotalCharges` en texte avec 11 vides (`tenure = 0`) ; 26,5 % de churn

### Étape 2 · Data Cleaning ✅
- **Composants** : `src/churn/cleaning.py` (`clean_data`, `check_clean_data`, exécutable via `python -m churn.cleaning`), sauvegarde Parquet dans `data.py`, `notebooks/02_data_cleaning.ipynb`
- **Concepts** : fonction pure, réutilisation entraînement/production (*training-serving skew*), Parquet vs CSV
- **Livrable** : `data/processed/telco_churn_clean.parquet`

### Étape 3 · Exploratory Data Analysis ✅
- **Composants** : `notebooks/03_eda.ipynb`, 5 figures dans `reports/figures/`
- **Concepts** : moyenne d'une cible 0/1 = taux, comparaison de distributions, raisonnement « à variable égale », corrélation ≠ causalité
- **Résultats** : facteurs clés = ancienneté, contrat mensuel, fibre, absence d'options de protection, chèque électronique ; `gender` sans effet ; `TotalCharges` ≈ `tenure` × `MonthlyCharges`

### Étape 4 · Feature Engineering ✅
- **Composants** : `src/churn/features.py` (`add_features`, `build_preprocessor`, `split_features_target`, `split_train_test`), `notebooks/04_feature_engineering.ipynb`
- **Concepts** : X / y, split train/test stratifié, One-Hot Encoding, StandardScaler, **fuite de données**, Pipeline scikit-learn
- **Résultats** : 20 colonnes → 26 features ; nouvelle variable `num_protection_services` ; `customerID` et `gender` écartés ; split 5634 / 1409

---

## Phase 2 — Modélisation

### Étape 5 · Model Training ✅
- **Résultats** : ROC-AUC en CV — baseline 0,500 · Random Forest 0,826 (sur-apprend : 1,000 sur le train) · régression logistique 0,846 · **XGBoost optimisé 0,849 (retenu, recall 0,815)** ; régression logistique gardée comme référence interprétable
- **Composants** :
  - `src/churn/train.py` : construction des pipelines complets (préprocesseur + modèle)
  - Modèles comparés : **baseline** `DummyClassifier` (référence minimale) → `LogisticRegression` → `RandomForestClassifier` → `XGBClassifier`
  - Gestion du déséquilibre : `class_weight="balanced"` / `scale_pos_weight`
  - **Validation croisée** stratifiée (5 folds) sur le train uniquement
  - Optimisation des hyperparamètres (`RandomizedSearchCV`) sur le meilleur candidat
  - `notebooks/05_model_training.ipynb`
- **Concepts** : baseline, sur-apprentissage (*overfitting*), validation croisée, hyperparamètres
- **Livrable** : tableau comparatif des modèles et choix argumenté d'un modèle

### Étape 6 · Model Evaluation ✅
- **Résultats** : test ROC-AUC **0,848** (CV 0,849 → bonne généralisation) · seuil **0,31** (F1 max, hors pli) → recall 0,76, precision 0,53, 38 % de clients signalés · coût des erreurs −63 % vs ne rien faire · **décision révisée** : modèle final sans scale_pos_weight → probabilités calibrées (26,6 % prédit vs 26,5 % réel)
- **Composants** :
  - `src/churn/evaluate.py` : calcul des métriques et graphiques
  - Métriques : accuracy, **precision, recall, F1**, ROC-AUC, PR-AUC
  - Matrice de confusion, courbes ROC et Precision-Recall
  - **Choix du seuil de décision** (0,5 n'est pas toujours optimal) selon l'objectif métier
  - Évaluation **une seule fois** sur le jeu de test
  - `notebooks/06_model_evaluation.ipynb`, figures dans `reports/figures/`
- **Concepts** : pourquoi l'accuracy trompe sur des classes déséquilibrées, compromis precision/recall, coût d'un faux négatif (client perdu) vs faux positif (remise inutile)
- **Livrable** : performances finales sur le test et seuil retenu

### Étape 7 · Model Interpretation ✅
- **Résultats** : facteurs dominants = ancienneté, contrat mensuel, fibre optique (permutation + SHAP + EDA concordants) · src/churn/explain.py (	op_factors pour l'API/dashboard) · TotalCharges conservée (redondante mais neutre : 0,8497 vs 0,8499) · recommandations métier rédigées
- **Composants** :
  - Coefficients de la régression logistique
  - Importance des variables (native XGBoost + **permutation importance**)
  - **SHAP** (explication globale et par client) — shap==0.54.1 ajouté
  - Confrontation avec l'EDA ; décision finale sur `TotalCharges`
  - `notebooks/07_model_interpretation.ipynb`
- **Concepts** : importance globale vs explication locale, cohérence métier d'un modèle
- **Livrable** : « pourquoi ce client est-il à risque ? » expliqué ; recommandations métier

---

## Phase 3 — Suivi & packaging du modèle

### Étape 8 · MLflow Experiment Tracking ✅
- **Résultats** : src/churn/tracking.py (python -m churn.tracking) · expérience churn-prediction : 1 run par modèle candidat + run xgboost-final (paramètres, métriques CV/test, figures, empreinte MD5 des données) · modèle churn-model au registre, alias champion · sérialisation sécurisée skops (types de confiance déclarés) · chemin avec espaces : aucun problème
- **Composants** :
  - Intégration MLflow dans `train.py` : paramètres, métriques, figures, modèle
  - Stockage local : `sqlite:///mlflow.db` (évite les soucis d'espaces dans le chemin Windows)
  - Interface `mlflow ui` pour comparer les runs
  - **Model Registry** : enregistrement du meilleur modèle avec un alias (`champion`)
- **Concepts** : expérience, run, artefact, registre de modèles, reproductibilité
- **Livrable** : historique complet et comparable de tous les entraînements

### Étape 9 · Model Serialization ✅
- **Résultats** : `python -m churn.train` → `models/churn_model.joblib` (336 Ko) + `churn_model_metadata.json` · `ChurnPredictor` (données brutes → probabilité, décision, niveau de risque) · **décision : modèle versionné dans Git** (nécessaire pour l'API, Docker et la CI sans les données) · bug corrigé dans `clean_data` (colonne mêlant texte et nombres)
- **Composants** :
  - Sauvegarde du **pipeline complet** (préprocesseur + modèle) avec `joblib` dans `models/`
  - Fichier de métadonnées JSON : version, date, métriques, seuil, liste des features, versions des librairies
  - `src/churn/predict.py` : `load_model()`, `predict_proba()` sur des données brutes (nettoyage → features → modèle)
  - Script d'entraînement final reproductible (`python -m churn.train`)
  - Décision : comment le modèle arrive dans Docker/CI (fichier versionné ou réentraîné)
- **Concepts** : sérialisation, compatibilité des versions, séparation entraînement / inférence
- **Livrable** : `models/churn_model.joblib` + métadonnées, chargeable en une ligne

---

## Phase 4 — Mise à disposition

### Étape 10 · FastAPI ✅
- **Résultats** : `api/main.py` + `api/schemas.py` · 5 endpoints testés (cas valides, 5 cas d'erreur → 422) · `/predict` renvoie probabilité, décision, niveau de risque et 5 facteurs SHAP · résultat identique à `ChurnPredictor` · bug corrigé : `customerID`/`gender` absents bloquaient un lot
- **Composants** :
  - `api/main.py` : application FastAPI, chargement du modèle au démarrage
  - `api/schemas.py` : schémas **Pydantic** (validation des entrées : types, valeurs autorisées)
  - Endpoints : `GET /health`, `GET /model-info`, `POST /predict`, `POST /predict/batch`
  - Documentation interactive automatique (`/docs`)
  - Lancement : `uvicorn api.main:app --reload`
- **Concepts** : API REST, JSON, validation de schéma, codes HTTP
- **Livrable** : API locale qui renvoie probabilité + décision pour un client

### Étape 11 · Streamlit Dashboard ✅
- **Résultats** : `app/streamlit_app.py` (3 onglets : un client avec facteurs SHAP et actions de rétention, lot CSV avec export, infos modèle) + `app/api_client.py` (seule partie qui parle à l'API, adresse via `CHURN_API_URL`) · testé avec `AppTest` : formulaire, client fidèle, API éteinte · lot de 7043 clients en ~2 s
- **Composants** :
  - `app/streamlit_app.py` : formulaire client → appel de l'API → probabilité, niveau de risque, facteurs explicatifs
  - Prédiction par lot : import d'un CSV, téléchargement des résultats
  - Page de synthèse (chiffres clés de l'EDA et du modèle)
  - URL de l'API configurable (variable d'environnement)
- **Concepts** : séparation front (Streamlit) / back (API), communication HTTP
- **Livrable** : dashboard utilisable par un non-développeur

### Étape 11 bis · Refonte visuelle du dashboard ✅
- **Résultats** : « ChurnSense » — Streamlit ultra amélioré : design system CSS esprit Tailwind (`app/style.css`), police Inter, thème clair, menu latéral 4 pages (`app/views/`), compteurs et apparitions animés, jauge et graphiques Plotly, formulaire guidé en 3 étapes avec profils d'exemple, page d'accueil alimentée par `app/assets/insights.json` (`python -m churn.insights`) · 64 tests
- **Demande** : rendre le dashboard moderne et nettement plus beau avant de le déployer
- **Forme** : décidée le 2026-11-18 — Streamlit (plutôt que Next.js), clair et épuré, menu latéral, jauge, KPIs, formulaire guidé, graphiques interactifs
- **Contrainte** : garder `app/api_client.py` et les tests du dashboard (étape 12) à jour

---

## Phase 5 — Qualité & industrialisation

### Étape 12 · Pytest ✅
- **Résultats** : **54 tests** (6 fichiers) en ~20 s, sans le dataset Kaggle · couverture 68 % (100 % schémas/features, 95 % API) · dashboard testé sans API grâce aux *mocks* · **bug trouvé** : `clean_data` réappliqué abîmait `Churn` (corrigé)
- **Composants** :
  - `tests/conftest.py` : fixtures (petit jeu de données de test, sans dépendre du CSV Kaggle)
  - Tests unitaires : `cleaning`, `features`, `predict`
  - Tests de l'API avec `TestClient` (cas valides, entrées invalides → erreur 422)
  - Couverture de code (`pytest --cov`), lint avec `ruff`
- **Concepts** : test unitaire, fixture, test d'intégration, couverture
- **Livrable** : suite de tests verte, lançable en une commande

### Étape 13 · Docker ✅
- **Résultats** : `docker compose up` lance 2 conteneurs sains (healthcheck) : `churn-api` (1,28 Go) et `churn-dashboard` (880 Mo) · dépendances séparées (`requirements-api.txt`, `requirements-dashboard.txt`) vérifiées par test · prédiction identique au PC (0,8391) · dashboard ↔ API via le réseau Docker (`http://api:8000`) · `.gitattributes` (fins de ligne LF)
- **Prérequis** : installer **Docker Desktop + WSL2** (absent de la machine actuellement)
- **Composants** :
  - `Dockerfile` de l'API (image légère, dépendances de production uniquement)
  - `Dockerfile` du dashboard
  - `docker-compose.yml` : lance API + dashboard ensemble
  - `.dockerignore`, `.gitattributes` (fins de ligne LF)
- **Concepts** : image, conteneur, couche, réseau entre conteneurs
- **Livrable** : `docker compose up` démarre toute l'application

### Étape 14 · GitHub Actions CI/CD 🟡
- **Résultats** : dépôt public https://github.com/SAMVELKA01/customer-churn-mlops · `.github/workflows/ci.yml` : ruff + 64 tests sous Linux, construction des images, démarrage réel et prédiction de contrôle, publication sur GHCR (`latest` + identifiant du commit) · badge dans le README
- **Composants** :
  - Création du dépôt GitHub et premier `push`
  - `.github/workflows/ci.yml` : à chaque push / pull request → installation, `ruff`, `pytest` avec couverture
  - Construction des images Docker dans la CI
  - **CD** : publication des images sur GitHub Container Registry (GHCR)
  - Badge de statut dans le README
- **Concepts** : intégration continue, livraison continue, workflow, runner, secrets
- **Livrable** : chaque modification est testée et packagée automatiquement

---

## Phase 6 — Clôture

### Étape 15 · Finalisation & présentation ⬜
- **Composants** : README final (résultats, captures, architecture, instructions), schéma d'architecture, nettoyage du dépôt, bilan (limites, pistes d'amélioration : monitoring de dérive, réentraînement planifié, déploiement cloud)
- **Livrable** : projet présentable en portfolio / entretien

---

## Journal des validations

| Étape | Validée le | Commit |
|---|---|---|
| 0. Initialisation | 2026-11-11 | `8581b21` |
| 1. Data Analysis | 2026-11-11 | `dcf7dc2` |
| 2. Data Cleaning | 2026-11-14 | `381e957` |
| 3. EDA | 2026-11-14 | `2097f22` |
| 4. Feature Engineering | 2026-11-14 | `e6d8777` |
| 5. Model Training | 2026-11-14 | `bfb0ab3` |
| 6. Model Evaluation | 2026-11-14 | `182f75c` |
| 7. Model Interpretation | 2026-11-14 | `fabba2a` |
| 8. MLflow Tracking | 2026-11-14 | `29217e2` |
| 9. Model Serialization | 2026-11-14 | `d5134fd` |
| 10. FastAPI | 2026-11-14 | `0f98e82` |
| 11. Streamlit Dashboard | 2026-11-15 | `0628d72` |
| 12. Pytest | 2026-11-15 | `3a77c71` |
| 11 bis. Refonte du dashboard | 2026-12-26 | `e7a6ba9` |
| 13. Docker | 2026-12-26 | `e7a6ba9` |
