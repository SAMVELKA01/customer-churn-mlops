# =====================================================================
# Recette du conteneur dashboard (Streamlit)
# Il ne contient PAS le modèle : il interroge le conteneur API.
# =====================================================================
FROM python:3.13-slim

# Rattache l'image publiée (GHCR) au dépôt GitHub
LABEL org.opencontainers.image.source=https://github.com/SAMVELKA01/customer-churn-mlops

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Adresse de l'API : "api" est le nom du service dans docker-compose.yml
    CHURN_API_URL=http://api:8000

WORKDIR /app

COPY requirements-dashboard.txt .
RUN pip install -r requirements-dashboard.txt

COPY .streamlit/ .streamlit/
COPY app/ app/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# --server.headless : pas de navigateur à ouvrir ni d'e-mail demandé (on est dans un conteneur)
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
