"""
Latence de l'API en production, vue du client : 200 prédictions à la suite.
Lancer :   .venv/bin/python mesures/latence.py

La connexion HTTPS est ouverte une fois, puis réutilisée, comme le ferait un vrai client.
Le coût d'une nouvelle connexion est mesuré à part.
"""
import numpy as np
from commun import cible, connexion, corps_de_requetes, enregistrer, predire

N, N_CONNEXIONS = 200, 20

url, cle = cible()
corps = corps_de_requetes(N, seed=2026)

c = connexion(url)
for i in range(5):                       # réveille l'application ; ces requêtes ne comptent pas
    predire(c, cle, corps[i])
durees = np.array([predire(c, cle, x) for x in corps])
c.close()

nouvelles = []
for i in range(N_CONNEXIONS):            # une connexion neuve à chaque requête
    c = connexion(url)
    nouvelles.append(predire(c, cle, corps[i]))
    c.close()

resultat = {
    "requetes": N,
    "mediane_ms": round(float(np.median(durees)), 1),
    "p95_ms": round(float(np.percentile(durees, 95)), 1),
    "min_ms": round(float(durees.min()), 1),
    "max_ms": round(float(durees.max()), 1),
    "mediane_nouvelle_connexion_ms": round(float(np.median(nouvelles)), 1),
}
for nom, valeur in resultat.items():
    print(f"{nom:32} {valeur}")
enregistrer("latence.json", resultat)
