FROM python:3.13-slim

RUN useradd --uid 10001 --no-create-home app
WORKDIR /srv
# Versions et empreintes figees ; aucun script d'installation n'est execute.
COPY requirements.lock .
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.lock
COPY app ./app
# Le dossier model/ (model.onnx + metadata.json) est rempli par la CI depuis MLflow.
# Le modele est donc dans l'image : un retour arriere restaure le code ET le modele.
COPY model ./model
ARG RELEASE=local
ENV RELEASE=${RELEASE} MODEL_DIR=/srv/model PYTHONDONTWRITEBYTECODE=1
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
