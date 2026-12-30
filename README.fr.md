[English](README.md)

# Détection de défauts sur signaux ultrasonores avec un CNN 1D

Projet de ML engineering de bout en bout : simuler des signaux d'inspection ultrasonore (A-scan), entraîner un réseau de neurones convolutif 1D qui détecte les défauts, l'évaluer honnêtement, tester sa robustesse jusqu'aux attaques adverses, puis le compresser et le déployer (ONNX, quantification INT8, C++ sans bibliothèque, API Flask sur Azure avec Terraform et GitHub Actions).

**Les données sont simulées.** Le projet sert à apprendre et à montrer une méthode, pas à prétendre une expertise en contrôle non destructif. La section « Limites » détaille ce qu'il ne prouve pas.

## Résultats en bref

| | |
|---|---|
| Exactitude sur le test (seuil 0,5) | 0,893, intervalle de confiance à 95 % : 0,878 à 0,905 |
| AUC sur le test | 0,958 |
| Au seuil d'inspection (0,15) | 97 % des défauts détectés (30 ratés sur 1 008), 38 % de fausses alarmes |
| Méthode classique (porte fixe) | 0,65 d'exactitude |
| Modèle quantifié INT8 | 56 Ko au lieu de 162, 2 fois plus rapide, aucun défaut raté en plus |
| Inférence en C++ pur | identique à PyTorch à 2 × 10⁻⁶ près |
| [Déploiement sur Azure](#déploiement-sur-azure) | automatique et sans mot de passe, environ 12 min pour tout recréer à partir du code |
| Attaque via l'API seule | copie du modèle à 85 % en 30 secondes, 17 % des défauts masqués |

## Le problème

Une sonde envoie une impulsion ultrasonore dans une pièce et enregistre les échos. Sur un A-scan, le grand pic vers l'échantillon 50 est l'écho de la surface d'entrée ; un pic plus faible, plus loin, est l'écho du fond de la pièce, dont la position dépend de son épaisseur. Un défaut ajoute un petit écho entre les deux et affaiblit l'écho de fond. La tâche : classer chaque signal comme sain ou défectueux.

![Six signaux simulés, sains et défectueux](sorties/exemples_signaux.png)

La difficulté vient de la variabilité. D'une pièce à l'autre, l'écho de fond se déplace sur près de 200 échantillons, et une partie des défauts a un écho plus faible que le bruit. Avec plus de bruit (`difficulte=2.0`), on ne repère plus aucun défaut à l'œil.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Testé avec Python 3.14 sur un Mac Apple Silicon. Sur une connexion lente, `pip install --timeout 120 -r requirements.txt` évite les erreurs de délai dépassé.

## Exécution (dans l'ordre)

```bash
python simulateur.py           # images d'exemples de signaux
python 00_backprop_numpy.py    # rétropropagation à la main
python 01_premier_reseau.py    # premier réseau PyTorch
python 02_baseline.py          # méthodes sans réseau de neurones
python 03_train_cnn.py         # entraînement du CNN
python 04_evaluation.py        # métriques, seuil, intervalle de confiance
python 05_robustesse.py        # bruit, étalonnage, décalage, attaque adverse
python 06_export_onnx.py       # export au format ONNX
python 07_quantification.py    # élagage, quantification INT8, latence
python 08_api_flask.py --test  # API de diagnostic (ou sans --test pour la lancer)
python 09_extraction.py        # démonstration d'extraction de modèle par l'API
pytest -v                      # tests de l'API
cd cpp && python exporter_poids.py && g++ -O2 -std=c++17 -o infer infer.cpp && ./infer
```

`03_train_cnn.py` utilise automatiquement la puce graphique des Mac Apple Silicon (backend MPS de PyTorch) et revient sur le processeur ailleurs. Sur un MacBook Pro M5, 60 epochs prennent 23 secondes sur MPS ; le modèle de départ, plus petit, en demandait environ 240 sur le processeur. Avec la même graine sur la même machine, l'entraînement est reproductible à l'octet près.

## Le modèle retenu

Un CNN 1D à 5 blocs [convolution, ReLU, max-pooling] avec des noyaux de 15 échantillons, suivis d'une moyenne globale et d'une couche linéaire : 40 593 paramètres (`modele.py`). Le même filtre glisse sur tout le signal, ce qui permet de reconnaître un écho quelle que soit sa position.

Les réglages ont été choisis sur le jeu de **validation**, un à la fois. Le test n'a servi qu'à la mesure finale.

| Configuration | Paramètres | Meilleure perte val | Exactitude val |
|---|---|---|---|
| 4 blocs, noyau 9 (modèle de départ) | 15 169 | 0,332 | 0,864 |
| 4 blocs, noyau 15 | 25 201 | 0,294 | 0,877 |
| 5 blocs, noyau 15 (retenu) | 40 593 | 0,273 | 0,883 |

Le noyau de 15 couvre près de deux oscillations de l'impulsion ; avec 5 blocs, le champ réceptif (466 échantillons) couvre presque tout le signal utile.

L'entraînement utilise une augmentation de données : à chaque mini-lot, un gain aléatoire (0,7 à 1,3) et un bruit gaussien aléatoire (écart-type jusqu'à 0,1). Un entraînement adverse (FGSM, ε = 0,02) a aussi été essayé puis écarté : il améliore nettement la résistance à cette attaque, mais fait perdre 9 points de rappel sur les signaux normaux.

![Courbes d'entraînement](sorties/courbes_entrainement.png)

## Résultats sur le jeu de test simulé

| Méthode | Exactitude | AUC |
|---|---|---|
| Porte fixe avec seuil (méthode classique) | 0,65 | 0,70 |
| Régression logistique sur le signal brut | 0,51 | 0,50 |
| CNN 1D retenu, seuil 0,5 | 0,89 (IC 95 % : 0,88 à 0,91) | 0,96 |

L'intervalle de confiance vient d'un bootstrap (1 000 tirages avec remise des 2 000 signaux de test).

La porte fixe surveille une fenêtre de temps fixe : elle rate les défauts profonds et ne peut pas s'étendre sans attraper l'écho de fond, qui change de place. La régression logistique donne un poids fixe à chaque position du signal et ne sait pas reconnaître un écho « quelque part ».

En inspection, rater un défaut coûte bien plus cher qu'une fausse alarme. Le seuil de décision est donc choisi sur la validation pour détecter au moins 95 % des défauts : à 0,15, le modèle rate 30 défauts sur 1 008 (rappel 0,970), au prix de 38 % de fausses alarmes (précision 0,721). Exiger 99 % de rappel faisait monter les fausses alarmes à 68 % (mesuré avant l'ajout de l'augmentation de données).

Ces chiffres supposent une pièce défectueuse sur deux. Avec 1 % de pièces défectueuses, comme en production, seule une alarme sur 40 environ serait justifiée au seuil 0,15.

![Courbe ROC et matrice de confusion](sorties/evaluation.png)

## Robustesse

| Perturbation | Sans augmentation | Avec augmentation (retenu) |
|---|---|---|
| aucune | 0,892 | 0,893 |
| bruit +0,1 | 0,716 | 0,736 |
| amplitude ×0,7 (mauvais étalonnage) | 0,844 | 0,890 |
| décalage de 15 échantillons | 0,887 | 0,888 |
| attaque adverse FGSM, ε = 0,02 | 0,372 | 0,435 |

L'augmentation rend le modèle presque insensible à une erreur d'étalonnage de 30 %, sans rien coûter sur les signaux normaux. Le modèle reste très fragile face à une attaque adverse : une perturbation de 2 %, invisible à l'œil, le fait tomber sous le hasard, même quand elle respecte la zone que la normalisation efface.

![Robustesse au bruit et à l'attaque adverse](sorties/robustesse.png)

## Optimisation

| | Exactitude | Rappel au seuil 0,15 | Latence par signal | Taille |
|---|---|---|---|---|
| ONNX float32 | 0,893 | 0,970 | 0,05 ms | 162 Ko |
| ONNX INT8 (quantification statique) | 0,892 | 0,973 | 0,03 ms | 56 Ko |
| C++ sans bibliothèque, `-O2` | identique à PyTorch | | 1,9 ms | |

- L'export ONNX donne les mêmes sorties que PyTorch à 6 × 10⁻⁶ près.
- Au seuil de 0,15, la version INT8 rate 27 défauts au lieu de 30, mais ses fausses alarmes passent de 38,2 % à 41,3 %. C'est elle que l'API utilise.
- L'élagage sans réentraînement dégrade vite le modèle (0,82 avec 50 % des poids à zéro), mais 3 epochs de réentraînement suffisent à retrouver 0,89 même avec 70 % des poids supprimés.
- Traiter les signaux par lots divise par trois le temps par signal.
- Le C++ naïf, écrit pour comprendre chaque couche, est environ 40 fois plus lent qu'ONNX Runtime. Un bug d'indexation volontaire y fait déclarer saines toutes les pièces, sans aucune erreur : seule la comparaison à PyTorch le révèle.

## Sécurité de l'API

L'API (`08_api_flask.py`) exige une clé dans l'en-tête `X-API-Key`, valide chaque entrée (512 nombres finis et bornés, avec un écho d'entrée), limite la taille des requêtes à 64 Ko, journalise chaque décision sans conserver le signal (seulement une empreinte SHA-256) et expose une route `GET /sante` qui vérifie que le modèle calcule encore. Vingt tests `pytest` couvrent la clé, les entrées invalides et les journaux.

`09_extraction.py` montre ce que l'API laisse fuir. Un attaquant qui n'a que l'accès à l'API, avec 6 000 signaux sans étiquettes, entraîne en 30 secondes une copie à 85 % d'exactitude (78,6 % s'il ne reçoit que la décision). En attaquant cette copie, il fait passer 17 % des défauts détectés pour des pièces saines, contre 2 % avec un bruit au hasard. Les défenses : ne renvoyer que la décision aux clients qui n'ont pas besoin de la probabilité, ne pas exposer le seuil, authentifier et limiter les requêtes par client, surveiller le journal. J'ai ajouté la clé d'API depuis, mais pas la limite de requêtes. Un client qui a la clé peut donc encore mener cette attaque.

## Déploiement sur Azure

L'API tourne sur Azure Container Apps. Terraform décrit toute l'infrastructure (`infra/`), et GitHub Actions teste, scanne et déploie chaque nouvelle version, sans mot de passe Azure enregistré dans GitHub.

Démonstration en 51 secondes, de la fusion dans `main` à la réponse de l'API :

https://github.com/user-attachments/assets/3bb80a82-8eaa-45d5-9282-e9ccd1d0a6fc

```mermaid
flowchart LR
    moi([Moi]) -->|terraform apply| infra[Infrastructure<br/>21 ressources]
    moi -->|fusion dans main| actions[GitHub Actions<br/>tests et scans Trivy]
    actions -->|image, connexion OIDC| acr[Container Registry]
    actions -->|nouvelle version| app[Container Apps<br/>API Flask et ONNX]
    acr -->|identité managée| app
    kv[Key Vault<br/>clé d'API] -->|identité managée| app
    client([Client]) -->|HTTPS et clé d'API| app
    app -->|journaux JSON| logs[Log Analytics]
    app -->|erreurs 5xx| alerte[Alerte Azure Monitor<br/>par courriel]
```

| Pièce | Rôle |
|---|---|
| Container Apps | fait tourner l'API sur 0 ou 1 instance selon le trafic |
| Container Registry | garde les images, étiquetées par l'empreinte du commit |
| Key Vault | garde la clé d'API, générée par Terraform |
| Identités managées | une pour l'application, une pour GitHub |
| Log Analytics | reçoit une ligne JSON par requête, à interroger en KQL |
| Azure Monitor | envoie un courriel dès la première erreur 5xx |
| Stockage Azure | garde l'état Terraform, hors du dépôt Git |

### Choix de sécurité

GitHub n'a aucun mot de passe Azure. Il se connecte par OIDC : Azure accepte un jeton temporaire, à condition qu'il vienne de la branche `main` de ce dépôt.

Chaque identité a le minimum de droits. L'application lit le coffre et télécharge des images. GitHub peut modifier l'application, le registre et l'état Terraform, mais pas attribuer de rôles. Je lance donc `terraform apply` moi-même, et la chaîne ne lance que `terraform plan`.

Le reste tient en quelques règles :

- Sans clé d'API configurée, l'API refuse tous les diagnostics. Seul le contrôle de santé (`GET /sante`) reste ouvert.
- Trivy scanne le code Terraform et l'image. Une faille élevée ou critique arrête la chaîne avant le déploiement (pour l'image, seulement si un correctif existe).
- Les actions GitHub sont fixées par l'empreinte de leur commit, parce qu'une étiquette de version peut être déplacée vers du code malveillant.
- Le conteneur tourne sans root, avec un code en lecture seule et uniquement les fichiers dont l'API a besoin.
- Les requêtes HTTP sont redirigées vers HTTPS.

Pour tester le blocage, j'ai ouvert une pull request avec un stockage mal protégé. Trivy y a trouvé 4 problèmes, et la chaîne s'est arrêtée avant le déploiement :

![La chaîne arrêtée par Trivy](mesures/captures/chaine_bloquee.png)

Les journaux gardent le motif de chaque refus, sans le signal reçu :

![Requête KQL sur les journaux de l'API](mesures/captures/journaux_kql.png)

### Mesures

| | |
|---|---|
| Latence médiane vue du client (Bénin vers Espagne) | 170 et 181 ms sur deux passages |
| Temps médian dans le serveur | 2,3 ms |
| Démarrage à froid (médiane de 5 essais) | 21,1 s, dont environ 16 s de préparation par Azure |
| Déploiement automatique d'une version | environ 3 min |
| Recréation complète à partir du code | environ 12 min, sans compter un secret GitHub à mettre à jour à la main |
| Alerte après une vraie erreur 500 | 3 min 48 s |

Le détail et le coût sont dans [`mesures/RESULTATS.md`](mesures/RESULTATS.md).

### Ce qui manque pour une vraie production

- Il n'y a pas de réseau privé. Le Key Vault et le registre sont joignables depuis Internet, et seuls les identités et les rôles les protègent.
- Il n'y a ni pare-feu applicatif ni limite de débit.
- Tout repose sur une seule région et une seule instance. Si l'une des deux tombe, le service est interrompu.
- Tous les clients partagent la même clé d'API. Il faudrait une identité par client.
- L'état Terraform contient la clé d'API en clair. L'accès au stockage est limité, mais la chaîne doit pouvoir le lire.
- L'API n'a reçu que du trafic de test, et je n'ai pas fait de test de charge.

### Tout recréer

Il faut Terraform 1.17, Azure CLI, le rôle de propriétaire sur l'abonnement (pour attribuer les rôles) et un stockage Azure pour l'état. Pour un autre compte, changer le stockage dans `infra/versions.tf` et `infra/github.tf`, le préfixe dans `infra/variables.tf`, le dépôt autorisé dans `infra/github.tf`, et les noms des ressources dans `.github/workflows/deploy.yml`.

```bash
az login
export ARM_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
echo 'courriel_alerte = "adresse@exemple.com"' > infra/terraform.tfvars
terraform -chdir=infra init
terraform -chdir=infra apply
terraform -chdir=infra output github_client_id
```

Git ignore le fichier `terraform.tfvars`. Dans les secrets GitHub Actions, mettre cette dernière valeur dans `AZURE_CLIENT_ID` (elle change à chaque recréation), et définir `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` et `COURRIEL_ALERTE`. Un push sur `main` déploie ensuite l'API. Pour tester :

```bash
URL=$(terraform -chdir=infra output -raw url)
curl -i $URL/sante
curl -i -X POST $URL/diagnostic
```

La première commande doit renvoyer 200, et la deuxième 401, puisqu'il manque la clé.

`terraform -chdir=infra destroy` supprime tout sauf le stockage de l'état, en 24 minutes environ.

## Limites

En dépit des motivations qui ont donné naissance à ce projet :

- **Les données sont simulées.** Le simulateur reproduit la forme générale d'un A-scan, pas la physique réelle. Un modèle qui réussit ici peut échouer sur de vrais signaux, et c'est même le cas le plus probable sans adaptation.
- **Un seul type de défaut.** Dans le simulateur, un défaut est toujours une copie de l'impulsion d'entrée, d'amplitude et de position aléatoires, sans type, taille ni orientation. Son écho et l'ombre qu'il projette sur l'écho de fond sont même tirés indépendamment, ce qui n'a pas de sens physique. Le réseau a appris à reconnaître ce défaut-là.
- **Des classes équilibrées.** Le test contient un défaut sur deux ; en production, les défauts sont rares et la précision s'effondre.
- **Des étiquettes parfaites.** En vrai, obtenir des étiquettes fiables demande des experts et coûte souvent plus cher que tout le reste.
- **Des choix faits sur un seul entraînement.** Chaque configuration n'a été entraînée qu'une fois ; plusieurs écarts entre configurations sont plus petits que l'incertitude de mesure (±1,4 point).
- **Une augmentation réglée sur les perturbations testées.** Le gain et le bruit de l'augmentation couvrent ce que `05_robustesse.py` mesure ensuite ; sur le terrain, il faudrait les choisir d'après les conditions réelles.
- **Une robustesse adverse mesurée avec une seule attaque.** FGSM est une attaque simple ; une attaque plus forte comme PGD donnerait sans doute de moins bons résultats.
- **Un déploiement démonstratif.** L'API n'a pas de limite de débit et n'a reçu que du trafic de test. Les latences du modèle seul ont été mesurées sur un MacBook Pro M5, pas sur un appareil embarqué.
- **Je ne suis pas devenu spécialiste de ce domaine (contrôle non destructif).** J'ai appris une méthode : formuler le problème, battre une référence simple, entraîner, évaluer honnêtement, tester la robustesse, optimiser, déployer et penser à la sécurité.

## Structure du dépôt

```
simulateur.py            génération des signaux A-scan simulés
modele.py                le CNN 1D
00_ à 09_*.py            les étapes du projet, à lancer dans l'ordre
cpp/                     inférence en C++ sans bibliothèque
tests/test_api.py        tests de l'API
sorties/                 figures, seuil de décision (les modèles sont régénérés par les scripts, sauf cnn_int8.onnx, celui de l'API)
Dockerfile               image de l'API
infra/                   infrastructure Azure en Terraform
.github/workflows/       tests, scans et déploiement automatiques
mesures/                 latence, démarrage à froid, recréation et coût
journal.md               journal d'apprentissage
reponses_exercices.md    réponses détaillées aux exercices de chaque étape
```

## Documentation du travail

- [`journal.md`](journal.md) : ce que j'ai compris au fil du projet, les erreurs que j'ai faites et ce qu'elles m'ont appris.
- [`reponses_exercices.md`](reponses_exercices.md) : mes réponses aux exercices de chaque étape, avec les chiffres obtenus.
