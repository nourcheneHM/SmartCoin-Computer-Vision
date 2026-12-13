# SmartCoin — Correction demandée par le professeur : YOLOv8n + augmentation de données

Ce zip **complète** la livraison précédente (`smartcoin_part2_part3.zip`) : on le décompresse à la
racine du dépôt, il remplace 4 fichiers et en ajoute 3. Les chemins du zip sont ceux du dépôt.

## 1. Ce qui change

| Demande / correction | Fichier | Nature |
|---|---|---|
| **YOLOv8n au lieu de YOLOv8s** | `configs/yolo_train.yaml` (`model: yolov8n.pt`, 150 epochs, batch 16, patience 40) | remplace |
| **Augmentation de données en Python** (luminosité, rotation, zoom, flou, bruit…) | `src/data/augment_dataset.py` | **nouveau** |
| Vérification que les boîtes restent justes après rotation | `tests/test_augment.py` | **nouveau** |
| Nouveaux noms de modèle (`yolov8n_aug_best.pt`) pour garder l'ancien comme référence | `src/ai/train.py`, `src/ai/predict.py`, `app/streamlit_app.py` | remplacent |
| NMS indépendante de la classe (voir §2) | `src/ai/predict.py` | remplace |

Si tu avais modifié à la main `train.py`, `predict.py` ou `streamlit_app.py`, reporte tes modifications
après avoir décompressé (les changements sont minimes : noms de poids par défaut, `agnostic_nms`).

## 2. Pourquoi ces choix (à reprendre dans le rapport)

- **YOLOv8n** (3,2 M de paramètres contre 11,1 M pour YOLOv8s, soit environ 3 fois moins de calculs) :
  moins de risque de surapprentissage avec 312 images, entraînement plus rapide et inférence nettement plus
  rapide sur CPU (dans Streamlit, l'IA mettait ~2,3 s contre ~0,6 s pour l'approche classique).
- **Augmentation concentrée sur les photos à plusieurs pièces** : le jeu d'entraînement contient surtout des
  photos d'**une** pièce (249 sur 312) alors que le test contient des photos de **plusieurs** pièces
  (niveaux 2 à 4). Chaque photo multi-pièces est copiée 6 fois (1 fois pour une photo d'une pièce), ce qui
  fait passer la part des images multi-pièces d'environ 20 % à environ 45 % de l'entraînement
  (le script affiche les nombres exacts).
- **Pas de fuite vers la validation ni le test** : le split train/val a été fait avant ; seules les images de
  `images/train` sont augmentées, `val` est copiée telle quelle, le test n'est jamais lu.
- **Rotation recalculée exactement** : une pièce est un disque, donc sa boîte ne grossit pas quand on la
  tourne (le script utilise l'ellipse inscrite dans la boîte). La rotation intégrée à Ultralytics (`degrees`)
  agrandit la boîte autour du disque ; elle reste donc à 0 dans `yolo_train.yaml`.
- **Teinte non modifiée** : la couleur (or / argent / bimétal) distingue les valeurs.
- **NMS indépendante de la classe** (`agnostic_nms`) : par défaut YOLO ne supprime les doublons qu'au sein
  d'une même classe, donc une pièce peut être comptée deux fois avec deux valeurs différentes. Sur ton test,
  l'IA produisait 242 détections pour 224 pièces annotées : c'est compatible avec ce problème (je n'ai pas
  vu tes prédictions, c'est une hypothèse). C'est un choix de principe (une pièce n'a qu'une valeur), pas un
  réglage sur le test ; l'option `--class-aware-nms` rétablit l'ancien comportement si besoin.

### Transformations appliquées par `augment_dataset.py`

| Transformation | Paramètres |
|---|---|
| Retournements horizontal et vertical | p = 0,5 chacun |
| Rotation de 90 / 180 / 270° | p = 0,5 |
| Rotation libre + zoom (ensemble) | p = 0,8 ; ±30° ; zoom ×0,8 à ×1,2 ; fond rempli avec la couleur médiane de l'image |
| Contraste / luminosité | ×0,75 à ×1,25 / ±30 |
| Gamma | 0,75 à 1,4 |
| Balance des blancs | ±8 % par canal |
| Saturation | ×0,7 à ×1,3 |
| Dégradé d'éclairage (lumière latérale, ombre douce) | p = 0,4 ; intensité 10 à 35 % |
| Flou gaussien | p = 0,25 ; noyau 3 ou 5 |
| Bruit gaussien | p = 0,3 ; σ = 2 à 8 |

Une copie dont une pièce serait coupée « à moitié » par le bord de l'image est rejetée et retentée
(étiquette ambiguë). Les paramètres de chaque copie sont enregistrés dans `augment_log.csv`.
En plus, Ultralytics applique pendant l'entraînement : retournements, `hsv_s/hsv_v` 0,5 (luminosité),
translation 0,1, zoom 0,5, mosaïque (désactivée sur les 15 dernières epochs).

---

## 3. Étapes

### C1. Installer la correction et pousser (Lasisa)

```bash
cd SmartCoin-Computer-Vision
git checkout la-app-comparaison
tar -xf smartcoin_correction_yolov8n_aug.zip
pytest tests -q
git add . && git commit -m "YOLOv8n + augmentation de données hors-ligne" && git push
```

`pytest` doit afficher **7 passed** (6 anciens + le test d'augmentation).

### C2. Garder les résultats de YOLOv8s comme référence

Ils serviront de ligne « avant correction » dans le rapport.

```powershell
Rename-Item models\yolov8_smartcoin_best.pt yolov8s_baseline.pt
Rename-Item results\ai\test test_yolov8s
```

### C3. Générer le jeu augmenté

**Sur Kaggle (sans re-téléverser le dataset)** : voir C5, l'augmentation y est lancée directement.
**En local (aussi possible, pas de GPU nécessaire)** :

```bash
python -m src.data.augment_dataset --src data/yolo --out data/yolo_aug --preview 12
```

Le jeu `data/yolo` reste intact ; le jeu augmenté est écrit dans `data/yolo_aug`.

### C4. Contrôler la planche (obligatoire)

Ouvrir `results/inspection/augment_preview.jpg` : **chaque boîte rouge doit entourer une pièce et porter la
bonne valeur**, y compris sur les images tournées ou retournées. Si une boîte est décalée, ne pas entraîner :
relancer le test `pytest tests/test_augment.py` et me dire ce qui s'affiche.

### C5. Entraîner YOLOv8n sur Kaggle

Dans un notebook avec GPU T4 (le dataset `smartcoin-yolo` déjà téléversé suffit) :

```python
!pip install ultralytics pyyaml
!rm -rf SmartCoin-Computer-Vision
!git clone -b la-app-comparaison https://github.com/nourcheneHM/SmartCoin-Computer-Vision.git
%cd SmartCoin-Computer-Vision
!python -m src.data.augment_dataset --src /kaggle/input/datasets/lasisa/smartcoin-yolo/yolo --out /kaggle/working/yolo_aug --preview 0
!python -m src.ai.train --data configs/yolo_data.yaml --config configs/yolo_train.yaml --data-root /kaggle/working/yolo_aug --name yolov8n_aug --export /kaggle/working/yolov8n_aug_best.pt
!zip -r -q /kaggle/working/run_yolov8n_aug.zip runs/smartcoin/yolov8n_aug -x "*/weights/*"
```

Récupérer `yolov8n_aug_best.pt` → le placer dans `models/`, et `run_yolov8n_aug.zip` (courbes, `results.csv`).
Si « CUDA out of memory » : `batch: 8` dans `configs/yolo_train.yaml`.

### C6. Lire les résultats sur la VALIDATION

Dans la sortie de fin d'entraînement et dans `results.csv` :

- **mAP50-95** (le mAP50 était déjà à 1,000 avec YOLOv8s : il ne permet plus de distinguer les modèles) ;
- `confusion_matrix.png` : quelles valeurs sont confondues ;
- `F1_curve.png` : le titre indique la confiance qui maximise le F1 (« all classes … at 0.xxx »). Tu peux
  utiliser cette valeur avec `--conf` à l'étape suivante. Elle est choisie sur la validation, pas sur le test.

### C7. (Optionnel) Isoler l'effet de l'augmentation

Pour le rapport, entraîner aussi YOLOv8n **sans** augmentation hors-ligne : même commande avec
`--data-root /kaggle/input/datasets/lasisa/smartcoin-yolo/yolo --name yolov8n_noaug --export /kaggle/working/yolov8n_noaug_best.pt`.
On obtient ainsi trois lignes comparables : YOLOv8s (référence), YOLOv8n, YOLOv8n + augmentation.
**Le modèle final se choisit sur la validation, jamais d'après les résultats du test.**

### C8. Prédire sur le test et refaire la comparaison (Lasisa puis Adem)

```bash
python -m src.ai.predict --manifest evaluation/test_manifest.csv --data-root data --out results/ai/test
python -m src.evaluation.compare --classical-dir results/classical/test --ai-dir results/ai/test --out results/comparison
python -m src.evaluation.compare --classical-dir results/classical/test --ai-dir results/ai/test_yolov8s --out results/comparison_yolov8s_baseline
```

(Poids par défaut : `models/yolov8n_aug_best.pt`. Ajouter `--conf 0.xx` si tu as retenu une autre valeur à
l'étape C6.) Adem doit **relancer la prédiction sur sa machine** si les temps d'exécution entrent dans la
comparaison. L'approche classique n'est pas à relancer : ses résultats ne changent pas.

### C9. Streamlit

`streamlit run app/streamlit_app.py` : le champ « Poids YOLOv8 » pointe maintenant sur
`models/yolov8n_aug_best.pt`. Refaire 2–3 captures d'écran pour le rapport (le temps IA doit baisser).

### C10. Vérifier la vérité terrain du test AVANT la comparaison finale

D'après tes notes, `evaluation/ground_truth.csv` contient **224 pièces** alors que le jeu de test en compte
**220** (`test_counts.csv`, README), avec 13 écarts de comptage restants. Une vérité terrain erronée fausse les
deux approches. Relancer :

```bash
python -m src.data.labelstudio_to_csv --export data/annotations/ls_export_test.json --data-root data --out data/annotations/annotations_test.csv --ground-truth evaluation/ground_truth.csv --manifest evaluation/test_manifest.csv --counts evaluation/test_counts.csv
```

Chaque ligne « écart … » indique image et classe. Ouvrir l'image et trancher **en regardant la photo**
(boîte en double ? pièce à moitié cachée ? erreur de notation au moment de la prise de vue ?), corriger dans
Label Studio, ré-exporter. **Ne jamais corriger en se basant sur ce que prédit un modèle.** Si 224 est le vrai
nombre de pièces, corriger `test_counts.csv` et le README (justifier en une phrase dans le rapport). Après toute
correction, seul `compare` est à relancer (les prédictions ne dépendent pas de la vérité terrain).

---

## 4. Pour le rapport

- Tableau de **modifications** (§1) et de **transformations** (§2), avec les justifications ci-dessus.
- Tableau **avant / après** : YOLOv8s (référence) · YOLOv8n · YOLOv8n + augmentation, avec mAP50-95 de
  validation puis F1 de détection, F1 de classification macro, erreur sur le montant et temps sur le test
  (`results/comparison*/summary.md`).
- Si l'IA reste en dessous de l'approche classique sur certains niveaux, **c'est un résultat à analyser**,
  pas à cacher : `by_level.csv` et `per_image_ia.csv` montrent où (pièces collées niveau 4 ? valeurs
  proches ?). Ne pas ajuster la confiance ou les paramètres d'après le test.

## 5. Limites de cette livraison

- L'augmentation (rotations, zoom, retournements, recalcul des boîtes, jeu val intact, relance sans doublons) et la
  transmission de `agnostic_nms` ont été testées ici sur des images synthétiques. **L'entraînement réel de
  YOLOv8n n'a pas pu être lancé** : je ne peux donc pas garantir que ce modèle fasse mieux que YOLOv8s ni
  que l'approche classique ; c'est ce que mesureront l'étape C6 puis le test.
- L'augmentation hors-ligne multiplie des scènes existantes : elle améliore la robustesse (éclairage,
  orientation, distance) mais n'apporte pas de nouveaux arrangements de pièces. Si le niveau 4 reste faible,
  quelques photos supplémentaires de pièces collées (hors du test) seraient plus efficaces.
