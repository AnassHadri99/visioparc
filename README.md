<img src="app/static/logo.svg" width="88" alt="Logo VisioParc">

# VisioParc

**Votre caméra compte les places libres.** Une application de vision par ordinateur, livrée par une chaîne MLOps complète.

Démonstration : http://13.50.82.65 (en ligne pendant l'évaluation du projet).

![Analyse d'un parking](docs/apercu.png)

1. **Installation sans dessin** : l'application regarde quelques photos de la caméra et trouve les places seule, là où des voitures se garent souvent.
2. **Chaque jour** : un réseau de neurones classe chaque place, **libre** ou **occupée**, et signale celles où il hésite. Les photos trop sombres ou floues sont ignorées.
3. **Le conducteur** voit seulement le nombre de places restantes.

La démonstration rejoue la vraie journée d'une caméra. Aucune caméra réelle n'est encore reliée.

## Résultats mesurés

Mesures faites sur des **jours absents de l'entraînement** (jeu CNRPark-EXT, 9 caméras).

**Modèles entraînés et mis en ligne par la chaîne de livraison** (valeurs lues dans `/model-card`) :

| Version | Données | Configuration | F1 macro (test) | Pire caméra (exactitude) | Entraînement |
|---|---|---|---|---|---|
| v1 | D1 : 2 caméras, 4 340 places | C1 : 3 blocs | 0,9475 | 0,8705 | 19,4 s |
| v2 | D2 : 9 caméras, 19 740 places | C1 : 3 blocs | 0,9705 | 0,9295 | 53,6 s |
| **v3** | D2 | C2 : 4 blocs | **0,9854** | **0,9727** | 98,2 s |

De v1 à v3, les places mal classées passent de 5,25 % à 1,46 %.

**Essais faits en local** :

| Modèle | Données | Configuration | F1 macro (test) | Pire caméra (exactitude) |
|---|---|---|---|---|
| V-JEPA (prévu en v4) | D3 : 9 caméras, 198 photos complètes (7 040 places) | C4 : **V-JEPA 2.1** de Meta et tête légère | 0,996 | 0,982 |
| À refuser | D2 | C3 : 1 bloc, 1 époque | 0,907 | 0,852 |

- v1 à v3 sont mesurées sur 3 960 places (autant de libres que d'occupées), V-JEPA sur les 5 120 places de 144 photos. Sur ces mêmes 144 photos, v3 obtient 0,988.
- Sur 896 photos complètes (31 825 places), v3 a raison pour **98,7 %** des places, contre 94,4 % pour v1.

| En local, sur 2 cœurs, sans GPU | v3 | V-JEPA |
|---|---|---|
| Entraînement | 119 s | 510 s |
| Fichier du modèle | 0,4 Mo | 96 Mo |
| Temps par photo | 0,03 s | 1,4 s |
| Mémoire de l'API | 0,2 Go | 1,4 Go au maximum |

**Places trouvées automatiquement** (20 photos par caméra, 9 caméras) : 307 places retrouvées sur 320, soit 96 %. Sur ces places, v3 a raison dans 97,9 % des cas. L'application propose aussi 124 cadres en plus : des places non annotées dans le jeu de données et de fausses propositions, que le gérant retire d'un clic.

Le rôle de V-JEPA et la comparaison détaillée sont dans [docs/VJEPA.md](docs/VJEPA.md).

**Limite** : toutes les images viennent d'un seul site, en Italie. Un autre parking demande de nouvelles images et un réentraînement.

## Architecture

```mermaid
flowchart LR
  subgraph Requete
    N[Navigateur] --> T[Traefik] --> S[Service] --> P["Pod FastAPI<br/>modele ONNX dans l'image"]
  end
  subgraph Livraison
    G[Pull request] --> C["Tests + SonarQube"] --> M[main]
    M -->|donnees ou config| E[Entrainement] --> R{Regle de promotion}
    R -->|accepte| B[Image Docker]
    R -->|refuse| X[Version stable conservee]
    M -->|application| B --> H[GHCR] --> P
  end
  D[(S3 : DVC)] --> E
  E --> F[(MLflow)]
  P --> PR[Prometheus] --> GR[Grafana]
```

| Élément | Où il se trouve |
|---|---|
| Image | GitHub Container Registry, étiquetée avec le commit |
| Poids du modèle | MLflow (S3), puis copiés dans l'image |
| Données | S3, versionnées par DVC |
| Paramètres | `configs/train.yaml` et `configs/promotion.yaml` |
| Secrets | GitHub Secrets et Secrets Kubernetes, jamais dans Git |

**Choix principaux**
- **k3s sur une VM** plutôt qu'un cluster géré : moins cher et suffisant pour la démonstration.
- **Modèle dans l'image** : un retour arrière restaure le code et le modèle ensemble.
- **Aucune clé AWS dans GitHub** : identifiants temporaires par OIDC.
- **Aucun port d'administration public** : Kubernetes, MLflow et Grafana passent par un tunnel AWS SSM.

## Démarrer en local

Prérequis : Python 3.13 et Git.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
playwright install chromium
$env:MODEL_DIR = "tests/fixtures/model"
uvicorn app.main:app --port 8000
```

Ouvrez http://127.0.0.1:8000. Le modèle fourni pour les tests se nomme `v0-test`.

## Commandes

| Action | Commande |
|---|---|
| Tester | `pytest --cov` |
| Contrôler le code | `ruff format --check . ; ruff check .` |
| Construire | `docker build -t visioparc .` (après avoir placé un modèle dans `model/`) |
| Déployer | Fusionner une pull request sur `main` |
| Revenir en arrière | GitHub, *Actions*, *Retour arriere*, *Run workflow* |
| Vérifier un service | `python scripts/smoke_test.py` (adresse dans la variable `APP_URL`) |
| Supprimer les ressources | `terraform -chdir=infra/terraform destroy` |

La mise en place complète est dans [docs/GUIDE.md](docs/GUIDE.md).

## API

| Route | Rôle |
|---|---|
| `POST /predict` | Photo + `parking_id` ou `spaces` (plan JSON). Renvoie l'état de chaque place et `model_version`. |
| `POST /layout` | 5 à 24 photos d'une même caméra. Propose le plan des places. |
| `GET /health` | Santé, version du modèle et de l'image |
| `GET /model-card` | Fiche du modèle réellement chargé |
| `GET /parkings/{id}/status` | Dernier état, pour la vue conducteur |
| `GET /metrics` | Mesures Prometheus |

```powershell
curl.exe -F "photo=@app/demo/allee-centrale-2015-12-03-0948.jpg" -F "parking_id=allee-centrale" http://127.0.0.1:8000/predict
```

## Réentraînement

| Changement fusionné sur `main` | Effet |
|---|---|
| `data/dataset.dvc`, `configs/train.yaml`, `ml/model.py`, `ml/train.py`, `ml/vjepa.py` | Entraînement, règle de promotion, déploiement si accepté |
| `app/`, `k8s/`, `Dockerfile`, `requirements.txt`, `requirements.lock` | Nouvelle image avec le modèle en service |
| Autre fichier, par exemple ce README | Rien |

Règle fixée à l'avance, mesurée sur la validation : F1 ≥ 0,90, aucune caméra sous 0,80 d'exactitude, et F1 au moins égal au modèle en service.

**Reproduire une version** : revenir au `git_commit` de la fiche du modèle, puis `dvc pull` et `python -m ml.train`.

## Données et licence

Images : **CNRPark-EXT**, sous Open Database License 1.0. G. Amato, F. Carrara, F. Falchi, C. Gennaro, C. Meghini, C. Vairo, *Deep learning for decentralized parking lot occupancy detection*, Expert Systems with Applications, 72, 2017.

Compréhension de la scène : **V-JEPA 2.1**, Meta, licence MIT (certaines parties Apache 2.0).

Détection des véhicules : **YOLOX-tiny**, Megvii, licence Apache 2.0.

Projet réalisé par Anass Hadri, ENIAD Berkane.
