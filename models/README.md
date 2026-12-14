# Modèles — SmartCoin

Ce dossier contient **localement** les poids des modèles entraînés. Les fichiers de poids
(`*.pt`, `*.pth`, `*.onnx`…) ne sont **pas versionnés** (taille ; dossier exclu par `.gitignore`).
Les poids sont partagés au sein du groupe et peuvent être transmis à l'enseignant sur demande.

L'approche classique n'a pas de poids : ses paramètres et seuils sont dans
[`../configs/classical.yaml`](../configs/classical.yaml) (versionné).

## Modèles

| Fichier | Description | Rôle |
|---|---|---|
| `yolov8n_aug_best.pt` | YOLOv8n, données augmentées hors-ligne | **Modèle retenu** (utilisé par défaut par `predict.py` et l'interface) |
| `yolov8s_baseline.pt` | YOLOv8s, sans augmentation hors-ligne | Référence (premier modèle entraîné) |

Le meilleur poids de chaque entraînement est choisi **sur la validation** (`best.pt`
d'Ultralytics), jamais d'après le jeu de test.

## Pourquoi YOLOv8n plutôt que YOLOv8s

- 3,2 M de paramètres contre 11,1 M (environ 3 fois moins de calculs) : moins de risque de
  surapprentissage avec 312 images d'entraînement / validation.
- Inférence nettement plus rapide sur CPU, ce qui compte pour l'interface et la comparaison
  des temps avec l'approche classique.

## Entraînement

| Élément | YOLOv8s (référence) | YOLOv8n (retenu) |
|---|---|---|
| Modèle de départ | `yolov8s.pt` (pré-entraîné COCO, Ultralytics) | `yolov8n.pt` (pré-entraîné COCO, Ultralytics) |
| Données | `data/yolo` (312 images, 9 classes) | `data/yolo_aug` (même split, entraînement augmenté) |
| Epochs | 100 | 150 (arrêt anticipé, patience 40) |
| Taille d'image | 1024 | 1024 |
| Batch | 8 | 16 |
| Graine | 42 | 42 (`deterministic: true`) |
| Matériel | Kaggle, GPU Tesla T4 | Kaggle, GPU Tesla T4 |

Hyperparamètres complets : [`../configs/yolo_train.yaml`](../configs/yolo_train.yaml).

### Augmentation

- **Hors-ligne** ([`src/data/augment_dataset.py`](../src/data/augment_dataset.py)), sur
  `images/train` uniquement (la validation est copiée telle quelle) : retournements, rotations
  (90/180/270° et ±30°), zoom ×0,8 à ×1,2, contraste, luminosité, gamma, balance des blancs
  (±8 %), saturation, dégradé d'éclairage, flou, bruit. Les photos multi-pièces sont davantage
  dupliquées que les photos à une pièce. Les boîtes sont recalculées exactement après
  rotation (une pièce est un disque). Paramètres de chaque copie : `augment_log.csv`.
- **En ligne** (Ultralytics) : retournements, `hsv_s`/`hsv_v` 0,5, translation 0,1, zoom 0,5,
  mosaïque (désactivée sur les 15 dernières epochs). Teinte quasi inchangée (`hsv_h` 0,01) et
  rotation Ultralytics désactivée (elle agrandirait les boîtes autour des disques).

### Commandes

```bash
# Local (GPU conseillé)
python -m src.ai.train --data configs/yolo_data.yaml --config configs/yolo_train.yaml --data-root data/yolo_aug

# Kaggle / Colab : jeu YOLO téléversé comme dataset, augmentation lancée sur place
python -m src.data.augment_dataset --src <dataset>/yolo --out /kaggle/working/yolo_aug --preview 0
python -m src.ai.train --data configs/yolo_data.yaml --config configs/yolo_train.yaml \
    --data-root /kaggle/working/yolo_aug --name yolov8n_aug --export /kaggle/working/yolov8n_aug_best.pt
```

Le meilleur modèle est copié dans `models/`. Les courbes, `results.csv` et la matrice de
confusion de validation sont dans `runs/smartcoin/<nom>/` (non versionné).

## Inférence

```bash
python -m src.ai.predict --manifest evaluation/test_manifest.csv --data-root data --out results/ai/test
python -m src.ai.predict --input data/yolo/images/val --out results/ai/val
```

La NMS est **indépendante de la classe** : une pièce ne peut pas être détectée deux fois avec
deux valeurs différentes (option `--class-aware-nms` pour revenir au comportement par défaut).
Le seuil de confiance (`--conf`, défaut 0,25) se choisit sur la validation.
