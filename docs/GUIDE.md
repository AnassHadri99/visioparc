# Guide de mise en place (Windows, PowerShell)

Faites les étapes dans l'ordre. Chaque étape finit par une vérification. Remplacez les mots en MAJUSCULES.
Ne collez jamais un mot de passe, un jeton ou une clé dans un fichier du dépôt.

## 1. Tester en local

Dans le dossier du projet :
```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
playwright install chromium
pytest --cov
```
**Vérification** : tous les tests passent et la couverture dépasse 80 %.

```powershell
$env:MODEL_DIR = "tests/fixtures/model"
uvicorn app.main:app --port 8000
```
**Vérification** : http://127.0.0.1:8000 affiche un parking analysé.

## 2. Créer le dépôt GitHub

1. Créez un dépôt **public** nommé `visioparc`, avec l'option *Add a README file*.
2. Clonez-le, puis copiez-y les fichiers du projet (sans `.venv`).
3. Récupérez les deux numéros nécessaires à AWS :
```powershell
(Invoke-RestMethod https://api.github.com/users/COMPTE).id
(Invoke-RestMethod https://api.github.com/repos/COMPTE/visioparc).id
```

## 3. Créer les ressources AWS

Avant : regardez vos crédits dans *Billing > Credits*, et le prix de `m7i-flex.large` à Stockholm sur https://calculator.aws. **Dès cette étape, la VM et l'adresse IP consomment vos crédits.**

```powershell
aws login --profile tp-aws
cd infra/terraform
Copy-Item terraform.tfvars.example terraform.tfvars
notepad terraform.tfvars
terraform init
terraform validate
terraform plan
terraform apply
terraform plan
terraform output
cd ../..
```
**Vérification** : le second `plan` répond `No changes`. Attendez ensuite environ 5 minutes que k3s s'installe, puis :
```powershell
aws ssm get-parameter --name /visioparc/kubeconfig --query Parameter.Version --profile tp-aws
```
La réponse doit être un nombre.

## 4. SonarQube Cloud

1. Sur https://sonarcloud.io, connectez-vous avec GitHub et importez `visioparc`.
2. Choisissez le plan gratuit **OSS** (dépôts publics). Il analyse aussi les pull requests vers `develop`.
3. *Administration > Analysis Method* : désactivez *Automatic Analysis*.
4. *My Account > Security* : créez un jeton.

## 5. Variables et secret GitHub

Dans *Settings > Secrets and variables > Actions* :

| Type | Nom | Valeur |
|---|---|---|
| Secret | `SONAR_TOKEN` | le jeton SonarQube |
| Variable | `SONAR_ORGANIZATION`, `SONAR_PROJECT_KEY` | affichés dans SonarQube, *Information* |
| Variable | `AWS_REGION` | `eu-north-1` |
| Variable | `AWS_ROLE_ARN`, `INSTANCE_ID`, `APP_URL` | sorties Terraform |
| Variable | `STORAGE_BUCKET` | sortie Terraform `bucket` |

## 6. Publier D1

```powershell
python scripts/download_raw.py
python scripts/build_dataset.py --raw raw --version D1 --cameras 1,2
dvc init
dvc config core.analytics false
dvc remote add -d storage s3://BUCKET/dvc
dvc add data/dataset
aws configure export-credentials --profile tp-aws --format powershell | Invoke-Expression
dvc push
```
**Vérification** : `dvc status -c` répond que tout est à jour.

## 7. Première livraison : v1

```powershell
git switch -c develop
git add .
git status
```
Contrôlez la liste : pas de `terraform.tfvars`, `.env` ni `data/dataset/`.
```powershell
git commit -m "Application, tests, infrastructure et donnees D1"
git push -u origin develop
```
1. Ouvrez une pull request de `develop` vers `main`.
2. Attendez que les 4 contrôles soient verts, puis fusionnez avec *Create a merge commit*.
3. Suivez *Actions > Livraison*.

**Vérification** : `APP_URL` s'ouvre depuis un téléphone en 4G, et `APP_URL/model-card` affiche `v1`, `D1`, `C1`.

Protégez ensuite `main` et `develop` : *Settings > Rules > Rulesets*. Exigez une pull request et ces contrôles : `Tests unitaires et integration`, `Test de bout en bout`, `Terraform, Kubernetes et alertes`, `SonarQube Cloud (Quality Gate)`.

## 8. Les échecs demandés par le professeur

Créez chaque branche depuis `develop`. **Ne fusionnez pas tant que c'est rouge.**

- **Test en échec** : dans `app/vision.py`, remplacez `MIN_WIDTH, MIN_HEIGHT = 320, 240` par `50, 50`. Poussez, capturez l'échec, corrigez, capturez le succès.
- **Quality Gate refusé** : ajoutez une fonction d'une quinzaine de lignes dans `app/vision.py`, sans test. La couverture du nouveau code tombe sous 80 %. Capturez, ajoutez les tests, capturez.
- **Preuve** : la liste des images dans *Packages* ne contient pas le commit refusé.

## 9. Scénario A : nouvelles données, v2

```powershell
git switch develop ; git pull ; git switch -c donnees-d2
python scripts/build_dataset.py --raw raw --version D2 --cameras 1,2,3,4,5,6,7,8,9
dvc add data/dataset
aws configure export-credentials --profile tp-aws --format powershell | Invoke-Expression
dvc push
git add data/dataset.dvc
git commit -m "Donnees D2 : ajout des cameras 3 a 9"
git push -u origin donnees-d2
```
Pull request vers `develop`, puis de `develop` vers `main`. Capturez `/model-card` et `/predict` avant et après.

## 10. Scénario B : nouvelle architecture, v3

Même démarche, en changeant seulement la configuration :
```powershell
Copy-Item configs/exemples/C2.yaml configs/train.yaml
```
Modifiez ensuite seulement le README et fusionnez : seul le job *Que faut-il livrer ?* tourne, et v3 reste en ligne.

## 11. Échec contrôlé

```powershell
Copy-Item configs/exemples/C3-refuse.yaml configs/train.yaml
```
Le workflow est vert, le candidat est marqué `refusee` dans MLflow, et v3 reste en ligne. Remettez ensuite C2 : ce retour relance un entraînement, normal puisque la configuration change.

## 12. V-JEPA 2.1 : v4

V-JEPA a besoin de photos complètes. Le script télécharge 1,1 Go au fil de l'eau mais ne garde qu'environ 115 Mo.
```powershell
python scripts/build_scenes.py --labels raw/LABELS --version D3
dvc add data/dataset
aws configure export-credentials --profile tp-aws --format powershell | Invoke-Expression
dvc push
Copy-Item configs/exemples/C4-vjepa.yaml configs/train.yaml
git add data/dataset.dvc configs/train.yaml
git commit -m "V-JEPA 2.1 et photos completes D3"
```
Pull request vers `develop`, puis vers `main`. GitHub télécharge V-JEPA, le compresse, entraîne la tête et compare avec v3 sur les mêmes photos.
**Vérification** : la page affiche *V-JEPA 2.1 · v4*.

## 13. Voir MLflow, Grafana et Kubernetes

Installez le module AWS une fois, puis rouvrez PowerShell :
```powershell
winget install Amazon.SessionManagerPlugin
```
Terminal 1, à laisser ouvert :
```powershell
.\scripts\tunnel.ps1 -Instance INSTANCE_ID
```
Terminal 2 :
```powershell
$env:KUBECONFIG = "$HOME\.kube\visioparc.yaml"
kubectl get pods -A
kubectl -n mlops port-forward service/mlflow 5000
```
Terminal 3 :
```powershell
$env:KUBECONFIG = "$HOME\.kube\visioparc.yaml"
kubectl -n monitoring port-forward service/grafana 3000
```
Mot de passe Grafana (utilisateur `admin`), à ne pas mettre dans une capture :
```powershell
$p = kubectl -n monitoring get secret grafana-admin -o jsonpath='{.data.password}'
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($p))
```

**Pod remplacé** :
```powershell
kubectl -n visioparc delete pod -l app=visioparc
kubectl -n visioparc get pods -w
```

**Alerte** : envoyez 5 entrées invalides, capturez Grafana, attendez plus d'une minute, capturez le retour à la normale.
```powershell
1..5 | ForEach-Object { curl.exe -s -F "photo=@requirements.txt" -F "parking_id=allee-centrale" APP_URL/predict }
```

## 14. Retour arrière

*Actions > Retour arriere > Run workflow*, puis vérifiez que `/model-card` et `/predict` donnent la même version.

## 15. Économiser et supprimer

Entre deux séances (le disque et l'adresse IP restent facturés) :
```powershell
aws ec2 stop-instances --instance-ids INSTANCE_ID --profile tp-aws
aws ec2 start-instances --instance-ids INSTANCE_ID --profile tp-aws
```
Après l'évaluation, **tout est supprimé, y compris MLflow et les données DVC**. Gardez vos captures avant.
```powershell
terraform -chdir=infra/terraform destroy
aws ssm delete-parameter --name /visioparc/kubeconfig --profile tp-aws
```
