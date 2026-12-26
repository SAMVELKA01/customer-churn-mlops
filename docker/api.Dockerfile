# =====================================================================
# Recette du conteneur API (FastAPI + modèle)
# Construction : docker compose build   (ou voir docker-compose.yml)
# =====================================================================

# 1. Point de départ : un Linux minimal avec Python 3.13 déjà installé
FROM python:3.13-slim

# Rattache l'image publiée (GHCR) au dépôt GitHub
LABEL org.opencontainers.image.source=https://github.com/SAMVELKA01/customer-churn-mlops

# 2. Réglages Python : pas de fichiers .pyc, logs affichés immédiatement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Notre package "churn" est importable sans installation : il est dans /app/src
    PYTHONPATH=/app/src

WORKDIR /app

# 3. Librairie système nécessaire à XGBoost (calcul parallèle)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 4. Dépendances Python EN PREMIER : Docker garde cette étape en cache,
#    elle n'est refaite que si requirements-api.txt change (constructions rapides)
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# 5. Notre code et le modèle (ce qui change le plus souvent, donc en dernier)
COPY src/ src/
COPY api/ api/
COPY models/churn_model.joblib models/churn_model_metadata.json models/

# 6. Sécurité : ne pas faire tourner l'application en administrateur (root)
RUN useradd --create-home appuser
USER appuser

# 7. Port utilisé par l'API, et vérification de santé automatique
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# 8. Commande lancée au démarrage du conteneur
#    --host 0.0.0.0 : accepter les connexions venant de l'extérieur du conteneur
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
