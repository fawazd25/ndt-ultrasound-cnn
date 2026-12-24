FROM python:3.13-slim

# Correctifs de sécurité de Debian parus depuis la publication de l'image de base.
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*

# Journaux envoyés tout de suite sur la sortie standard, pas de fichiers .pyc.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Les dépendances d'abord : cette couche reste en cache tant que le fichier ne change pas.
COPY requirements-api.txt .
RUN pip install --no-cache-dir --timeout 120 -r requirements-api.txt

# pip ne sert plus une fois les dépendances installées, et il embarque ses propres copies
# de bibliothèques (urllib3, msgpack...) que Trivy signale comme vulnérables : on l'enlève.
RUN pip uninstall -y pip

# onnxruntime envoie par défaut des données d'utilisation à Microsoft : on le désactive.
ENV ORT_DISABLE_TELEMETRY=1

# Fichiers en lecture seule : l'application ne peut pas modifier son propre code.
# sorties/ est créé avant la copie : sinon --chmod=444 s'applique aussi au dossier,
# et l'utilisateur sans privilèges ne peut plus y entrer.
RUN mkdir sorties
COPY --chmod=444 08_api_flask.py simulateur.py ./
COPY --chmod=444 sorties/cnn_int8.onnx sorties/seuil.json ./sorties/

# Utilisateur sans privilèges, sans mot de passe ni shell.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin api
USER 10001

EXPOSE 8000

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "2", "--worker-tmp-dir", "/dev/shm", "--no-control-socket", "08_api_flask:app"]
