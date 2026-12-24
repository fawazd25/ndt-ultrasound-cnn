"""Tests de l'API de diagnostic (étape 10, exercice 4).

Lancer depuis la racine du projet :   pytest -v
"""
import importlib.util
import json
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent


CLE = "cle-de-test"


@pytest.fixture
def client_sans_cle(monkeypatch):
    """Charge 08_api_flask.py et renvoie un client de test Flask (aucun vrai serveur n'est lancé)."""
    monkeypatch.setenv("API_KEY", CLE)
    monkeypatch.chdir(RACINE)          # l'API lit le modèle et le seuil en chemins relatifs
    monkeypatch.syspath_prepend(str(RACINE))
    # Le nom du fichier commence par un chiffre : on ne peut pas écrire « import 08_api_flask ».
    spec = importlib.util.spec_from_file_location("api_flask", RACINE / "08_api_flask.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api.app.test_client()


@pytest.fixture
def client(client_sans_cle):
    """Le même client, qui envoie la bonne clé d'API à chaque requête."""
    client_sans_cle.environ_base["HTTP_X_API_KEY"] = CLE
    return client_sans_cle


def test_signal_valide(client):
    """Un vrai signal de 512 nombres donne une réponse 200 complète et cohérente."""
    from simulateur import generer
    X, _ = generer(1, seed=7)
    reponse = client.post("/diagnostic", json={"signal": X[0].tolist()})

    assert reponse.status_code == 200
    corps = reponse.get_json()
    assert set(corps) == {"probabilite_defaut", "decision", "seuil"}
    assert 0.0 <= corps["probabilite_defaut"] <= 1.0
    assert corps["seuil"] == json.load(open(RACINE / "sorties" / "seuil.json"))["seuil"]
    attendue = "DEFAUT" if corps["probabilite_defaut"] >= corps["seuil"] else "saine"
    assert corps["decision"] == attendue


def test_signal_trop_court(client):
    """Une liste de 3 nombres est refusée avec un code 400 et un message d'erreur, sans décision."""
    reponse = client.post("/diagnostic", json={"signal": [1, 2, 3]})

    assert reponse.status_code == 400
    corps = reponse.get_json()
    assert "erreur" in corps
    assert "decision" not in corps


def test_sans_cle(client_sans_cle):
    """Sans clé, la requête est refusée avant toute analyse du signal."""
    reponse = client_sans_cle.post("/diagnostic", json={"signal": [0.0] * 512})

    assert reponse.status_code == 401
    assert "decision" not in reponse.get_json()


@pytest.mark.parametrize("mauvaise", ["", "cle-de-tes", "CLE-DE-TEST", "clé"])
def test_mauvaise_cle(client_sans_cle, mauvaise):
    """Une clé fausse, même presque bonne, est refusée."""
    reponse = client_sans_cle.post("/diagnostic", json={"signal": [0.0] * 512},
                                   headers={"X-API-Key": mauvaise})

    assert reponse.status_code == 401


def test_cle_non_configuree(client, monkeypatch):
    """Si le serveur n'a pas de clé, il refuse tout au lieu de s'ouvrir à tout le monde."""
    monkeypatch.delenv("API_KEY")

    assert client.post("/diagnostic", json={"signal": [0.0] * 512}).status_code == 401


def test_sante_sans_cle(client_sans_cle):
    """Le contrôle de santé reste ouvert, et le modèle chargé est bien la version INT8."""
    reponse = client_sans_cle.get("/sante")

    assert reponse.status_code == 200
    assert reponse.get_json()["modele"] == "sorties/cnn_int8.onnx"
