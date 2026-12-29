# Mesures en production

J'ai pris ces mesures le 29 décembre 2026, depuis Cotonou (Bénin), sur l'API déployée dans la région
Azure Spain Central. L'application a 0,25 processeur, 0,5 Gio de mémoire, et tourne sur 0 ou 1
instance selon le trafic.

## Latence

`latence.py` envoie 200 prédictions à la suite sur une même connexion HTTPS. Je l'ai lancé deux fois.

| Vu du client | Passage 1 | Passage 2 |
|---|---|---|
| Médiane | 170,2 ms | 180,6 ms |
| 95e centile | 191,3 ms | 201,8 ms |
| Médiane avec une nouvelle connexion à chaque requête (20 requêtes) | 547,6 ms | 520,0 ms |

| Vu du serveur (450 requêtes, journaux KQL) | |
|---|---|
| Médiane | 2,3 ms |
| 95e centile | 16,8 ms |

Le serveur prend environ 1 % du temps vu du client, et le reste est surtout du réseau. Un modèle plus
rapide ne changerait donc presque rien pour l'utilisateur. Une région plus proche de lui aurait plus
d'effet, et un client qui réutilise sa connexion attend déjà trois fois moins.

Côté serveur, le 95e centile est sept fois plus élevé que la médiane. Je n'ai pas trouvé pourquoi.

## Démarrage à froid

`demarrage_froid.py` attend qu'Azure confirme zéro instance, puis chronomètre la première requête.

| Essai | 1 | 2 | 3 | 4 | 5 | Médiane |
|---|---|---|---|---|---|---|
| À froid | 20,8 s | 20,2 s | 21,1 s | 22,7 s | 23,1 s | 21,1 s |

Une fois l'application réveillée, la même requête prend 0,55 s (médiane, nouvelle connexion).

Les journaux des deux premiers essais donnent le détail, à une ou deux secondes près :

| Étape | Durée |
|---|---|
| Préparation par Azure, téléchargement de l'image compris (environ 3 s) | environ 16 s |
| Démarrage de gunicorn, chargement du modèle et première réponse | 2 à 3 s |

Je pensais que Python et `onnxruntime` étaient lents à démarrer sur un quart de processeur. En fait,
Azure passe environ 16 s à préparer le conteneur avant que mon code commence à tourner, et une image
plus légère ferait gagner 3 s au mieux.

Garder une instance allumée (`min_replicas = 1`) supprimerait ce délai, mais il faudrait la payer en
permanence. J'ai gardé zéro pour cette démonstration. Pour un service utilisé tous les jours, je
passerais à une instance.

## Coût

Cost Management affiche 1,34 $ entre le 23 et le 29 décembre, un chiffre encore provisoire. Tout vient
du registre d'images. Le Key Vault et le stockage affichent 0 $, et le calcul n'apparaît pas encore.
