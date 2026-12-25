"""
Petite API : on envoie un signal brut, elle répond défaut / saine.
Lancer :   API_KEY=ma-cle python 08_api_flask.py
Tester :   python 08_api_flask.py --test
Chaque requête (sauf GET /sante) doit porter la clé dans l'en-tête X-API-Key.
"""
import hashlib, hmac, json, logging, os, sys, time
import numpy as np
import onnxruntime as ort
from flask import Flask, g, jsonify, request
from simulateur import normaliser, generer, LONGUEUR

app = Flask(__name__)
# Taille maximale d'une requête (exercice 2) : un signal de 512 nombres en JSON pèse
# environ 10 Ko. Au-delà de 64 Ko, Flask refuse la requête AVANT de la lire en entier.
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
MODELE = "sorties/cnn_int8.onnx"       # version quantifiée : 56 Ko au lieu de 162
_options = ort.SessionOptions()
_options.intra_op_num_threads = 1      # le conteneur n'a qu'un quart de processeur
session = ort.InferenceSession(MODELE, _options, providers=["CPUExecutionProvider"])
SEUIL = json.load(open("sorties/seuil.json"))["seuil"]

# Journal des requêtes (exercice 3) : une ligne JSON par requête, avec la route, le code de réponse,
# la durée et la décision. Jamais le signal complet, seulement une empreinte (hash) qui permet de
# retrouver un signal sans le stocker. En JSON, KQL lit chaque champ avec parse_json().
# Il part sur la sortie standard : c'est là que la plateforme (Docker, Azure) récupère les journaux.
journal = logging.getLogger("diagnostics")
journal.setLevel(logging.INFO)
journal.addHandler(logging.StreamHandler(sys.stdout))
journal.propagate = False


def empreinte(signal):
    """16 premiers caractères du SHA-256 du signal : identifie le signal sans le révéler."""
    return hashlib.sha256(json.dumps(signal).encode()).hexdigest()[:16]


def refuser(motif, message, code):
    """Réponse d'erreur, avec un motif court pour le journal."""
    g.details = {"rejet": motif}
    return jsonify(erreur=message), code


@app.before_request
def demarrer_chrono():
    g.debut = time.perf_counter()


@app.after_request
def journaliser(reponse):
    """Une ligne par requête, y compris pour les erreurs 500. /sante n'apparaît que si elle échoue."""
    if request.endpoint == "sante" and reponse.status_code == 200:
        return reponse
    journal.info(json.dumps({
        "heure": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "methode": request.method,
        "route": request.path[:100],      # choisi par le client : on limite la longueur
        "code": reponse.status_code,
        "duree_ms": round((time.perf_counter() - g.debut) * 1000, 1),
        **g.get("details", {}),
    }, ensure_ascii=False))
    return reponse


@app.before_request
def verifier_cle():
    """Refuse toute requête sans la bonne clé. /sante reste ouverte pour les contrôles de santé."""
    if request.endpoint == "sante":
        return None
    attendue = os.environ.get("API_KEY", "")
    recue = request.headers.get("X-API-Key", "")
    # compare_digest prend le même temps que la clé soit presque bonne ou pas du tout :
    # on ne peut pas la deviner caractère par caractère en chronométrant les réponses.
    # Si API_KEY n'est pas configurée, on refuse tout plutôt que d'ouvrir l'API.
    if not attendue or not hmac.compare_digest(recue.encode(), attendue.encode()):
        return refuser("cle", "clé d'API absente ou invalide", 401)
    return None


@app.post("/diagnostic")
def diagnostic():
    donnees = request.get_json(silent=True)
    signal = donnees.get("signal") if isinstance(donnees, dict) else None
    # Ne JAMAIS faire confiance à l'entrée (réflexe cybersécurité) : on valide tout.
    if not isinstance(signal, list) or len(signal) != LONGUEUR:
        return refuser("format", f"'signal' doit être une liste de {LONGUEUR} nombres", 400)
    if any(type(v) not in (int, float) for v in signal):
        return refuser("non_numerique", "valeurs non numériques", 400)
    try:
        x = np.asarray(signal, dtype=np.float64)[None, :]
    except OverflowError:                 # entier trop grand pour un nombre à virgule
        return refuser("hors_plage", "valeurs hors plage", 400)
    if not np.isfinite(x).all() or np.abs(x).max() > 1e4:
        return refuser("hors_plage", "valeurs hors plage", 400)
    # Sans écho d'entrée (capteur débranché), la calibration divise par zéro : le modèle
    # répondrait quand même, avec une décision qui ne veut rien dire. On refuse donc le signal.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        xn = normaliser(x).reshape(1, 1, LONGUEUR)
    if not np.isfinite(xn).all():
        return refuser("sans_echo", "aucun écho d'entrée : vérifier le capteur", 400)
    logit = float(session.run(None, {"signal": xn})[0][0])
    proba = 1.0 / (1.0 + np.exp(-logit))
    decision = "DEFAUT" if proba >= SEUIL else "saine"
    g.details = {"decision": decision, "proba": round(float(proba), 4), "seuil": SEUIL,
                 "signal": empreinte(signal)}
    return jsonify(probabilite_defaut=round(float(proba), 4),
                   decision=decision, seuil=SEUIL)


@app.errorhandler(413)
def requete_trop_grosse(_):
    """Par défaut, Flask répond une page HTML : on garde une réponse JSON, comme le reste de l'API."""
    maximum = app.config["MAX_CONTENT_LENGTH"] // 1024
    return refuser("trop_volumineux", f"requête trop volumineuse (maximum {maximum} Ko)", 413)


@app.get("/sante")
def sante():
    """Contrôle de santé : le service répond ET le modèle sait encore calculer."""
    try:
        entree = session.get_inputs()[0]
        # Une prédiction sur un signal nul : très rapide, mais elle prouve que le modèle fonctionne.
        sortie = session.run(None, {entree.name: np.zeros((1, 1, LONGUEUR), dtype=np.float32)})[0]
        if not np.isfinite(sortie).all():
            raise ValueError("sortie du modèle non finie")
    except Exception as e:
        return jsonify(statut="erreur", detail=str(e)), 503
    return jsonify(statut="ok", modele=MODELE,
                   entree=[str(d) for d in entree.shape], seuil=SEUIL)


if __name__ == "__main__":
    if "--test" in sys.argv:
        os.environ["API_KEY"] = "cle-de-test"
        client = app.test_client()
        r = client.post("/diagnostic", json={"signal": [1, 2, 3]})
        print("sans clé        ->", r.status_code, r.get_json())
        client.environ_base["HTTP_X_API_KEY"] = "cle-de-test"     # ajoutée à toutes les suivantes
        X, y = generer(6, seed=102)
        for xi, yi in zip(X, y):
            r = client.post("/diagnostic", json={"signal": xi.tolist()})
            print("réel:", "défaut" if yi else "saine ", "->", r.get_json())
        print("entrée invalide ->", client.post("/diagnostic", json={"signal": [1, 2, 3]}).get_json())
        print("pas du JSON     ->", client.post("/diagnostic", data="bonjour").get_json())
        normal = json.dumps({"signal": X[0].tolist()})
        print(f"taille d'une requête normale : {len(normal) / 1024:.1f} Ko")
        enorme = json.dumps({"signal": [0.123456789] * 2_000_000})          # environ 24 Mo
        r = client.post("/diagnostic", data=enorme, content_type="application/json")
        print(f"énorme JSON ({len(enorme) / 1e6:.0f} Mo) ->", r.status_code, r.get_json())
        r = client.get("/sante")
        print("santé           ->", r.status_code, r.get_json())
    else:
        app.run(host="127.0.0.1", port=5000)
