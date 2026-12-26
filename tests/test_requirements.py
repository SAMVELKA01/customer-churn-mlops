"""Garde-fou : les fichiers de dépendances des conteneurs Docker doivent
utiliser EXACTEMENT les mêmes versions que l'environnement d'entraînement.

Sinon, le modèle pourrait se charger différemment dans Docker que sur
le PC où il a été entraîné.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read_pins(filename: str) -> dict:
    """Lit un requirements*.txt -> {"pandas": "3.1.1", ...}."""
    pins = {}
    for line in (ROOT / filename).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pins[name.split("[")[0].lower()] = version.strip()
    return pins


@pytest.mark.parametrize("filename", ["requirements-api.txt", "requirements-dashboard.txt"])
def test_docker_requirements_match_training_versions(filename):
    training = read_pins("requirements.txt")
    for package, version in read_pins(filename).items():
        assert package in training, f"{package} absent de requirements.txt"
        assert version == training[package], (
            f"{filename} : {package}=={version} mais requirements.txt a {training[package]}"
        )
