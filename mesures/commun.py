"""Outils partagés par les scripts de mesure : adresse, clé, connexion et requête chronométrée."""
import http.client
import json
import os
import ssl
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from simulateur import generer                                       # noqa: E402

GROUPE, APPLICATION, COFFRE = "rg-ndtfawaz", "ca-ndtfawaz", "kv-ndtfawaz"


def az(*arguments):
    """Lance une commande Azure CLI et renvoie sa réponse JSON."""
    r = subprocess.run(["az", *arguments, "-o", "json"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"Azure CLI : {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout or "null")


def cible():
    """Adresse et clé de l'API. La clé vient du Key Vault et n'est jamais affichée ni enregistrée."""
    if "API_URL" in os.environ:                 # pour essayer les scripts sur un serveur local
        return os.environ["API_URL"], os.environ["API_KEY"]
    fqdn = az("containerapp", "show", "-n", APPLICATION, "-g", GROUPE,
              "--query", "properties.configuration.ingress.fqdn")
    cle = az("keyvault", "secret", "show", "--vault-name", COFFRE, "-n", "api-key", "--query", "value")
    return f"https://{fqdn}", cle


def connexion(url):
    adresse = urlsplit(url)
    if adresse.scheme == "http":
        return http.client.HTTPConnection(adresse.netloc, timeout=180)
    contexte = ssl.create_default_context()
    if not contexte.get_ca_certs() and os.path.exists("/etc/ssl/cert.pem"):
        contexte.load_verify_locations("/etc/ssl/cert.pem")     # certains Python sur Mac
    return http.client.HTTPSConnection(adresse.netloc, timeout=180, context=contexte)


def corps_de_requetes(n, seed):
    X, _ = generer(n, seed=seed)
    return [json.dumps({"signal": x.tolist()}) for x in X]


def predire(c, cle, corps):
    """Envoie un signal, vérifie la réponse et renvoie la durée totale en millisecondes."""
    debut = time.perf_counter()
    c.request("POST", "/diagnostic", body=corps,
              headers={"X-API-Key": cle, "Content-Type": "application/json"})
    reponse = c.getresponse()
    contenu = reponse.read()
    duree = (time.perf_counter() - debut) * 1000
    if reponse.status != 200 or "decision" not in json.loads(contenu):
        raise RuntimeError(f"réponse inattendue : {reponse.status}")
    return duree


def enregistrer(nom, resultat):
    """Ajoute le résultat au fichier JSON, sans effacer les mesures précédentes."""
    fichier = RACINE / "mesures" / nom
    passages = json.loads(fichier.read_text(encoding="utf-8")) if fichier.exists() else []
    passages.append({"date": datetime.now().astimezone().isoformat(timespec="seconds"), **resultat})
    fichier.write_text(json.dumps(passages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Enregistré dans mesures/{nom}")
