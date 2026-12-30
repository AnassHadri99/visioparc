# V-JEPA 2.1 dans VisioParc

V-JEPA 2.1 est un modèle de Meta (mars 2026) pré-entraîné sur des vidéos, sans étiquettes. Il apprend à comprendre une scène en prédisant ce qui est caché.

## Comment il est utilisé
1. La photo entière est lue une fois par V-JEPA (version ViT-B, 80 millions de paramètres).
2. Pour chaque place, on garde ce que V-JEPA a compris en 4 points.
3. Une petite tête, une régression logistique, répond libre ou occupée.

Le modèle de Meta n'est pas modifié : **seule la tête est entraînée**. Le réentraînement reste donc possible sans GPU. Le modèle est compressé en 8 bits : 96 Mo au lieu de 350 Mo.

On utilise V-JEPA sur des **images fixes**, car les données disponibles sont des photos espacées de 30 minutes. La compréhension du mouvement (une voiture qui part) demanderait des vidéos.

## Essai comparatif

Mêmes places pour tous les modèles, jours absents de l'entraînement, V-JEPA non compressé.

| Situation | Réseau léger | V-JEPA 2.1 |
|---|---|---|
| 9 caméras connues (5 120 places) | v3 : 98,8 %, 62 erreurs | **99,6 %, 21 erreurs** |
| Nouveau client : appris sur 2 caméras, testé sur 7 autres (4 416 places) | v1 : 94,2 %, 256 erreurs | **98,4 %, 70 erreurs** |

## Résultat dans la chaîne automatique

Modèle compressé, simulation locale avec DVC et MLflow : V-JEPA est **promu v4**.

| Mesure | v3 en service | v4 V-JEPA |
|---|---|---|
| F1 de validation, sur les mêmes photos (règle de promotion) | 0,973 | **0,991** |
| F1 de test | 0,988 | **0,996** |
| Temps par photo, 2 cœurs sans GPU | 0,03 s | 1,4 s |

## Limites
- Toutes les caméras filment le même site en Italie. Un parking très différent reste à tester.
- V-JEPA est beaucoup plus lent que le réseau léger. Il convient à une photo toutes les quelques secondes, pas à une vidéo fluide.

Code et poids : https://github.com/facebookresearch/vjepa2 (licence MIT, certaines parties Apache 2.0).
