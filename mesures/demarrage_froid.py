"""
Démarrage à froid : temps de la première requête quand l'application dort (zéro instance).
Lancer :   caffeinate -i .venv/bin/python mesures/demarrage_froid.py

Chaque essai attend qu'Azure confirme zéro instance (au moins 5 minutes sans requête).
Compter 30 à 45 minutes pour 5 essais. Ne pas appeler l'API pendant ce temps.
"""
import os
import sys
import time

import numpy as np
from commun import APPLICATION, GROUPE, az, cible, connexion, corps_de_requetes, enregistrer, predire

ESSAIS = 5
PAUSE = float(os.environ.get("PAUSE", 30))       # secondes entre deux vérifications
ATTENTE_MAX = 40 * 60


def attendre_zero_instance():
    """Attend deux lectures consécutives à zéro, pour ne pas mesurer une instance en train de s'arrêter."""
    debut, zeros = time.monotonic(), 0
    while zeros < 2:
        if time.monotonic() - debut > ATTENTE_MAX:
            sys.exit("L'application ne s'endort pas : quelqu'un l'appelle peut-être encore.")
        n = len(az("containerapp", "replica", "list", "-n", APPLICATION, "-g", GROUPE) or [])
        zeros = zeros + 1 if n == 0 else 0
        print(f"  {time.strftime('%H:%M:%S')}  instances : {n}", flush=True)
        if zeros < 2:
            time.sleep(PAUSE)


url, cle = cible()
corps = corps_de_requetes(2, seed=2026)
froids, chauds = [], []
for essai in range(1, ESSAIS + 1):
    print(f"Essai {essai}/{ESSAIS} : attente de zéro instance")
    attendre_zero_instance()
    c = connexion(url)
    froids.append(predire(c, cle, corps[0]))
    c.close()
    c = connexion(url)                           # même requête, application réveillée
    chauds.append(predire(c, cle, corps[1]))
    c.close()
    print(f"  à froid : {froids[-1] / 1000:.1f} s   à chaud : {chauds[-1]:.0f} ms", flush=True)

resultat = {
    "essais": ESSAIS,
    "froid_s": [round(x / 1000, 2) for x in froids],
    "froid_mediane_s": round(float(np.median(froids)) / 1000, 2),
    "froid_min_s": round(min(froids) / 1000, 2),
    "froid_max_s": round(max(froids) / 1000, 2),
    "chaud_mediane_ms": round(float(np.median(chauds)), 1),
}
print(resultat)
enregistrer("demarrage_froid.json", resultat)
