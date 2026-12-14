# SmartCoin — Tri et comptage des pièces de monnaie tunisiennes par Vision par Ordinateur

Projet universitaire — module Vision par Ordinateur (IRM2).

SmartCoin localise chaque pièce tunisienne d'une photo, identifie sa valeur, compte les pièces
par catégorie et calcule le montant total. Deux approches indépendantes sont développées et
comparées sur exactement les mêmes images de test :

- une **approche classique** (OpenCV + règles, sans apprentissage) ;
- une **approche par Deep Learning** (YOLOv8, PyTorch).

Une interface **Streamlit** permet d'utiliser les deux approches et de les comparer sur une photo.

---

## 1. Contexte et problématique

Compter manuellement un ensemble de pièces est une tâche répétitive et sujette aux erreurs
(caisses, distributeurs, tirelires, commerces). Les pièces tunisiennes posent des difficultés
spécifiques pour une solution automatique :

- plusieurs valeurs ont des **tailles et des couleurs proches** ;
- la **taille apparente** d'une pièce en pixels dépend de la distance et de l'angle de la caméra :
  le diamètre seul ne permet pas d'identifier une valeur ;
- les **reflets, ombres, usure, rotations** et les deux **faces différentes** d'une même pièce
  modifient son apparence ;
- les pièces peuvent être **proches, collées ou partiellement superposées**.

**Problématique :** à partir d'une photographie contenant une ou plusieurs pièces tunisiennes,
comment localiser chaque pièce, identifier sa valeur faciale, compter les pièces par catégorie
et calculer le montant total — et quelle approche (traitement d'image classique ou Deep Learning)
est la plus fiable selon les conditions de prise de vue ?

## 2. Objectifs

1. **Détecter et localiser** chaque pièce dans l'image.
2. **Identifier la valeur faciale** de chaque pièce détectée.
3. **Trier et compter** les pièces par catégorie.
4. **Calculer le montant total** en dinars tunisiens (TND).
5. **Afficher** une image annotée et un récapitulatif.
6. **Comparer expérimentalement** les deux approches sur les mêmes images de test et la même
   vérité terrain.

| Millimes                  | Dinars  |
| ------------------------- | ------- |
| 10, 20, 50, 100, 200, 500 | 1, 2, 5 |

Les 9 valeurs sont toutes présentes dans le dataset. Une pièce que l'approche classique ne peut
pas rattacher à une valeur est signalée **« inconnue »** et exclue du total.

```text
Image ──► Prétraitement ──► Détection des pièces ──► Identification de la valeur
      ──► Comptage par classe ──► Montant total (TND) ──► Image annotée + récapitulatif
```

## 3. Approche classique (sans IA)

Traitement d'image et règles de décision avec **Python, OpenCV et NumPy**
(code : [src/classical/](src/classical/), paramètres : [configs/classical.yaml](configs/classical.yaml)).

| Étape            | Méthode |
| ---------------- | ------- |
| Prétraitement    | Redimensionnement (1024 px), niveaux de gris, CLAHE, flou médian |
| Détection        | **Hybride** : `cv2.HoughCircles` (contours) + segmentation par soustraction de la couleur du fond (Lab, Otsu, morphologie, transformée de distance pour séparer les pièces collées) ; fusion et suppression des cercles imbriqués |
| Caractéristiques | Couleur **Lab** (jaune b\* du disque, du centre et de l'anneau), contraste bimétal, score de forme à **13 côtés** (bord suivi par programmation dynamique + harmonique de Fourier), rayon affiné |
| Classification   | Métal (5 dinars = bimétal ; doré/argenté jugé **relativement** aux autres pièces de la photo, le 5 dinars servant de référence de couleur), forme (200 millimes / 2 dinars), puis **taille relative** : recherche de l'échelle (pixels/mm) qui explique le mieux tous les rayons de la photo par les diamètres réels des pièces |
| Comptage         | Nombre par classe et montant total en millimes |

Tous les seuils ont été calibrés **uniquement sur les images de développement**, puis **figés**
avant toute exécution sur le jeu de test. Sur les 55 photos multi-pièces de développement
(364 pièces, évaluation par comptage) : 363 pièces détectées, 274 bien classées (75 %),
erreur moyenne sur le montant de 861 millimes. Ces chiffres sont optimistes, les seuils ayant
été réglés sur ces mêmes photos.

## 4. Approche par Deep Learning (YOLOv8)

**YOLOv8 (Ultralytics, PyTorch)** affiné (*fine-tuning*, transfer learning depuis les poids
COCO) avec **une classe par valeur faciale** : un seul modèle détecte et classe les pièces
(code : [src/ai/](src/ai/), hyperparamètres : [configs/yolo_train.yaml](configs/yolo_train.yaml)).

- **Données d'entraînement** : 312 images annotées (249 photos à une pièce + 63 photos
  multi-pièces), découpées en entraînement / validation (15 %, stratifié par dossier, graine 42).
  Le jeu de test n'est jamais utilisé à l'entraînement (contrôle automatique dans le script).
- **Modèle retenu : YOLOv8n** (3,2 M de paramètres) plutôt que YOLOv8s (11,1 M), entraîné en
  premier comme référence : moins de risque de surapprentissage sur un dataset de cette taille
  et inférence nettement plus rapide sur CPU.
- **Augmentation hors-ligne** ([src/data/augment_dataset.py](src/data/augment_dataset.py)) :
  les photos multi-pièces, minoritaires à l'entraînement mais majoritaires au test, sont
  davantage dupliquées ; rotations et zoom avec recalcul exact des boîtes, variations
  d'éclairage, flou, bruit. La teinte n'est pas modifiée car la couleur distingue les valeurs.
- **NMS indépendante de la classe** à l'inférence : une pièce ne peut pas être comptée deux fois
  avec deux valeurs différentes.
- Entraînement sur GPU (Kaggle, Tesla T4). Détails et reproductibilité : [models/README.md](models/README.md).

## 5. Dataset

- **Dataset original** : toutes les images ont été photographiées par les membres du groupe
  avec leurs smartphones, sur des pièces tunisiennes réelles. Aucun dataset externe n'est utilisé.
  - **342 images JPEG**, 9 classes, 4 fonds (tissu blanc, papier blanc, papier orange, tissu jaune).
  - 230 photos initiales (une pièce par photo) et 112 photos prises selon un protocole par
    niveau de difficulté (1 : pièce seule → 4 : pièces qui se touchent ou se chevauchent).
  - **Jeu de test commun figé** : 30 images (10 par niveau 2, 3 et 4), **224 pièces**.
- **Annotations par boîtes englobantes** (versionnées dans [data/annotations/](data/annotations/)) :
  - photos à une pièce : boîte issue de la détection classique, classe donnée par le dossier,
    contrôle visuel ;
  - photos multi-pièces d'entraînement : annotées dans **Label Studio** à partir d'une
    pré-annotation, corrigées à la main ;
  - **jeu de test : annoté à la main sans pré-annotation**, pour ne favoriser aucune approche,
    et contrôlé contre les comptages notés à la prise de vue.

Les images **ne sont pas versionnées** (taille, vie privée). Organisation locale et préparation :
[data/README.md](data/README.md).

## 6. Protocole de comparaison

1. **Jeu de test commun figé** ([evaluation/test_manifest.csv](evaluation/test_manifest.csv)),
   jamais utilisé pour entraîner le modèle, choisir un hyperparamètre ou régler un seuil classique.
2. **Vérité terrain unique** ([evaluation/ground_truth.csv](evaluation/ground_truth.csv)), utilisée
   par les deux approches.
3. Les deux approches écrivent leurs prédictions au **même format**
   (`image_id, x_min, y_min, x_max, y_max, class_name, score`).
4. Appariement prédiction / vérité terrain **un-à-un par IoU ≥ 0,5**.
5. Métriques : précision, rappel et F1 de détection ; F1 macro de classification ; matrice de
   confusion ; erreur de comptage ; erreur sur le montant total (TND) ; temps par image ;
   résultats par niveau de difficulté.

Définitions détaillées et tableau des résultats : [evaluation/README.md](evaluation/README.md).

## 7. Avancement

| Jalon                      | Contenu                                                                    | Statut  |
| -------------------------- | -------------------------------------------------------------------------- | ------- |
| 1 — Dépôt GitHub           | Dépôt, README, arborescence, dépendances, documentation                    | Terminé |
| 2 — Dataset                | Collecte, inspection, jeu de test figé, annotations, split de validation   | Terminé |
| 3 — Approche classique     | Détection et classification par OpenCV et des règles (paramètres figés)    | Terminé |
| 4 — Approche IA            | Annotation, entraînement YOLOv8, augmentation de données, inférence        | Terminé |
| 5 — Comparaison            | Les deux approches sur les mêmes images de test, métriques, tests unitaires | Terminé |
| 6 — Application et rapport | Interface Streamlit, rapport, présentation                                 | Application terminée |

## 8. Membres du groupe

| Nom     | Prénom    |
| ------- | --------- |
| Hammami | Nourchene |
| Gherab  | Lasisa    |
| Bahrini | Adem      |
| Maaoui  | Rayene    |

## 9. Technologies

- **Langage :** Python 3.12
- **Traitement d'image :** OpenCV, NumPy
- **Données et visualisation :** Pandas, Matplotlib
- **Métriques :** scikit-learn
- **Deep Learning :** PyTorch, Ultralytics YOLOv8
- **Annotation :** Label Studio
- **Interface :** Streamlit
- **Entraînement GPU :** Kaggle (Tesla T4)
- **Tests :** pytest

## 10. Installation

```bash
git clone https://github.com/nourcheneHM/SmartCoin-Computer-Vision.git
cd SmartCoin-Computer-Vision

py -3.12 -m venv .venv          # Windows
.venv\Scripts\activate
# python3.12 -m venv .venv && source .venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
```

Placer ensuite les images selon [data/README.md](data/README.md) et les poids du modèle dans
`models/` (voir [models/README.md](models/README.md)). Toutes les commandes se lancent depuis la
racine du dépôt.

## 11. Utilisation

**Interface :**

```bash
streamlit run app/streamlit_app.py
```

Trois modes (IA, classique, comparaison des deux) ; photo importée ou prise avec la caméra ;
image annotée, tableau par valeur, montant total, temps d'exécution, export CSV. Le mode
classique fonctionne même sans poids YOLO.

**Approche classique :**

```bash
python -m src.classical.pipeline --input data/raw/new/train/L2      # détection + classification + montant
python -m src.classical.debug_steps --input data/raw/new/train/L4   # visualisation des étapes de détection
python -m src.classical.calibrate                                   # mesures justifiant les seuils
```

**Chaîne complète (reproduction des résultats) :**

```bash
# 1. Annotations -> jeu YOLO (split train/val)
python -m src.data.prepare_yolo_dataset --annotations data/annotations/annotations_auto_single.csv \
    data/annotations/annotations_train_multi.csv --data-root data \
    --manifest evaluation/test_manifest.csv --out data/yolo --max-side 1280
python -m src.data.augment_dataset --src data/yolo --out data/yolo_aug

# 2. Entraînement (GPU conseillé)
python -m src.ai.train --data configs/yolo_data.yaml --config configs/yolo_train.yaml --data-root data/yolo_aug

# 3. Prédictions des deux approches sur le jeu de test commun
python -m src.evaluation.classical_runner --manifest evaluation/test_manifest.csv --data-root data --out results/classical/test
python -m src.ai.predict --manifest evaluation/test_manifest.csv --data-root data --out results/ai/test

# 4. Comparaison
python -m src.evaluation.compare --manifest evaluation/test_manifest.csv \
    --ground-truth evaluation/ground_truth.csv \
    --classical-dir results/classical/test --ai-dir results/ai/test --out results/comparison

# Tests unitaires
pytest tests -q
```

## 12. Organisation du dépôt

```text
smartcoin/
├── app/                # interface Streamlit
├── configs/            # paramètres classiques, hyperparamètres YOLO, configuration Label Studio
├── data/               # images locales (non versionnées), annotations CSV (versionnées)
├── docs/               # références, notes d'analyse pour le rapport
├── evaluation/         # jeu de test commun, vérité terrain, protocole
├── models/             # poids entraînés (non versionnés) + documentation
├── results/            # sorties générées (non versionnées)
├── src/
│   ├── classical/      # approche classique (OpenCV + règles)
│   ├── ai/             # entraînement et inférence YOLOv8
│   ├── data/           # inspection, annotation, préparation et augmentation des données
│   ├── evaluation/     # appariement IoU, métriques, comparaison des deux approches
│   └── common/         # classes de pièces, montant, affichage
└── tests/              # tests unitaires (pytest)
```

## 13. Références

Voir [docs/references.md](docs/references.md). Analyse détaillée des choix techniques, des
résultats intermédiaires et des limites : [docs/remarques_rapport.md](docs/remarques_rapport.md).
