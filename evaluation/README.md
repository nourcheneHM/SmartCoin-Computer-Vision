# Protocole d'évaluation commun

Ce dossier garantit une **comparaison équitable** entre l'approche classique et l'approche IA :
les deux pipelines sont exécutés sur **les mêmes fichiers images** et évalués avec
**la même vérité terrain**.

## Fichiers

| Fichier | Rôle |
|---|---|
| `test_manifest.csv` | Liste figée des 30 images du jeu de test commun (10 par niveau 2, 3 et 4) |
| `test_counts.csv` | Nombre de pièces par classe dans chaque image de test et montant total en millimes (224 pièces) |
| `ground_truth.csv` | Vérité terrain : une ligne par pièce, boîte englobante et classe (224 lignes) |

Ces fichiers sont petits et **versionnés**. Toute modification du jeu de test fait l'objet d'un
commit explicite et impose de relancer la comparaison.

### `test_manifest.csv`

| Colonne | Description |
|---|---|
| `image_id` | Identifiant unique de l'image |
| `file_name` | Chemin relatif depuis `data/` |
| `difficulty_level` | 2 à 4 (voir `data/README.md`) |
| `source` | Origine des images (`photos_groupe`) |
| `notes` | Remarques éventuelles |

### `ground_truth.csv`

| Colonne | Description |
|---|---|
| `image_id` | Référence vers `test_manifest.csv` |
| `coin_id` | Numéro de la pièce dans l'image |
| `x_min, y_min, x_max, y_max` | Boîte englobante en pixels (image originale) |
| `class_name` | Valeur faciale (ex. `500_millimes`, `1_dinar`) |
| `occluded` | `0` = pièce entière visible, `1` = partiellement cachée |

La vérité terrain a été **annotée à la main dans Label Studio, sans pré-annotation** (une
pré-annotation par l'approche classique aurait biaisé les boîtes en sa faveur), puis contrôlée
image par image contre `test_counts.csv`.

## Règles

1. Le jeu de test n'est **jamais** utilisé pour entraîner le modèle IA, choisir un
   hyperparamètre ou le seuil de confiance, ni pour régler les seuils classiques.
2. Aucun prétraitement favorisant une seule méthode n'est appliqué aux images de test.
3. Les paramètres de l'approche classique (`configs/classical.yaml`) sont figés avant la
   première exécution sur le test.
4. Toute correction de la vérité terrain impose de relancer la comparaison en entier.

## Définitions des métriques (identiques pour les deux approches)

Implémentation : [`src/evaluation/matching.py`](../src/evaluation/matching.py), testée par
[`tests/test_matching.py`](../tests/test_matching.py).

- **Détection** : appariement **un-à-un** par IoU décroissant, seuil **0,5**, sans tenir compte
  de la classe. Prédiction non appariée = faux positif ; pièce non détectée = faux négatif.
- **Classification** : évaluée sur les paires appariées ; une prédiction `unknown` compte
  comme une erreur.
- **Comptage** : par image, somme sur les 9 classes de |nombre prédit − nombre réel|.
- **Montant** : |total prédit − total réel| en TND par image (`unknown` = 0).
- **Temps** : temps moyen d'inférence par image, mesuré sur la même machine pour les deux approches.

## Exécution

```bash
python -m src.evaluation.classical_runner --manifest evaluation/test_manifest.csv --data-root data --out results/classical/test
python -m src.ai.predict --manifest evaluation/test_manifest.csv --data-root data --out results/ai/test
python -m src.evaluation.compare --manifest evaluation/test_manifest.csv --ground-truth evaluation/ground_truth.csv \
    --classical-dir results/classical/test --ai-dir results/ai/test --out results/comparison
```

| Sortie (`results/comparison/`) | Contenu |
|---|---|
| `summary.md` / `summary.csv` | Tableau comparatif principal |
| `by_level.csv` | Métriques par niveau de difficulté (2, 3, 4) |
| `per_class_<approche>.csv` | Précision, rappel et F1 par valeur |
| `per_image_<approche>.csv` | Erreurs image par image (analyse d'erreurs) |
| `confusion_<approche>.png` | Matrices de confusion |

## Résultats sur le jeu de test

Valeurs à reporter depuis `results/comparison/summary.md`.

| Critère | Approche classique | Approche IA (YOLOv8n) |
|---|---:|---:|
| Précision de détection | | |
| Rappel de détection | | |
| F1 détection | | |
| F1 classification macro | | |
| Erreur moyenne de comptage | | |
| Erreur absolue moyenne sur le total (TND) | | |
| Temps moyen par image (ms) | | |
| Résultats niveau 2 (pièces séparées) | | |
| Résultats niveaux 3–4 (conditions variées, pièces collées) | | |
