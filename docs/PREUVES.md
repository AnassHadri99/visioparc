# Captures à faire pour le rapport

Pour chaque capture : l'action, le résultat attendu, le résultat observé, le lien vers le code ou l'exécution. Masquez mots de passe, jetons et numéro de compte AWS.

## Partie obligatoire
- [ ] Page web avec l'URL cloud visible et une prédiction
- [ ] Réponses de `/predict` (valide), `/predict` (415), puis `/predict` (valide)
- [ ] `/health` et `/model-card`
- [ ] Test en échec, puis corrigé, avec le lien de la pull request
- [ ] Quality Gate refusé, puis accepté, avec ses seuils et la couverture
- [ ] Liste des images GHCR : aucune image du commit refusé
- [ ] Résumé *Livraison reussie* : commit, image, empreinte du registre et du pod
- [ ] `terraform plan`, `apply`, puis second `plan` sans changement
- [ ] Pod supprimé puis remplacé
- [ ] Nouvelle version, retour arrière, prédiction vérifiée
- [ ] Suppression des ressources après l'évaluation
- [ ] Coût estimé, comparé au coût réel dans *Billing*
- [ ] Dépôt ouvert en navigation privée, URL testée depuis une autre machine

## Bonus réentraînement
- [ ] A : pull request D2, workflow, run MLflow, version v2, deux routes avant et après
- [ ] B : pull request C2, workflow, run MLflow, version v3, deux routes avant et après
- [ ] README seul : aucun réentraînement
- [ ] Candidat C3 refusé dans MLflow, v3 toujours en ligne

- [ ] V-JEPA : pull request, run MLflow, comparaison avec v3, version v4 en ligne

## Bonus monitoring
- [ ] Tableau de bord Grafana : volume, latence, erreurs
- [ ] Alerte active après 5 refus, puis retour à la normale
