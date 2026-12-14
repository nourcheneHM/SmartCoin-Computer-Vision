# Notes d'analyse pour le rapport

Ce document rassemble les constats, choix techniques et limites du projet.
**Tous les chiffres ont été mesurés** avec les scripts du dépôt (commande indiquée pour chacun).
Les chiffres des sections 1 à 3 proviennent des images de **développement** ; les résultats
sur le jeu de test sont reportés dans [`evaluation/README.md`](../evaluation/README.md).

---

## 1. Dataset

### 1.1 Constitution
- Dataset **original** : 342 photos JPEG prises par le groupe avec des smartphones,
  9 classes (10, 20, 50, 100, 200, 500 millimes ; 1, 2, 5 dinars), 4 fonds (tissu blanc,
  papier blanc, papier orange, tissu jaune).
- 230 photos initiales (une pièce par photo, classées par valeur) + 112 photos prises
  ensuite selon un protocole par niveau de difficulté (1 : pièce seule → 4 : pièces qui
  se touchent ou se chevauchent).
- Jeu de test commun figé : 30 images (10 par niveau 2, 3, 4), 224 pièces (220 notées à la
  prise de vue, corrigées après contrôle des annotations, voir §4.1).
- Inspection (`python -m src.data.inspect_dataset`) : 2 doublons exacts (hash MD5) supprimés ;
  aucune métadonnée EXIF (ni modèle, ni date, ni GPS).

### 1.2 Biais identifiés (à discuter dans le rapport)
- **Biais de prise de vue dans les photos initiales** : les conditions dépendent de la
  classe. 100, 20, 500 millimes et 5 dinars surtout photographiés de loin sur tissu blanc ;
  les autres classes surtout en gros plan sur papier blanc ou orange. Un modèle pourrait
  apprendre le fond ou la distance au lieu de la pièce (*shortcut learning*).
  → Correction : photos complémentaires par protocole, et ces photos initiales ne servent
  jamais au test.
- **Tissu jaune** : dans l'ensemble d'entraînement L3, il n'apparaît qu'avec des pièces
  argentées (biais de couleur possible).
- **Hauteur « fixe » non respectée en L1** : les photos L1 devaient être prises à la même
  hauteur, mais la mesure montre le contraire (ex. le 1 dinar mesure 120 px de rayon sur
  tissu et 94 px sur papier ; sur papier, le 2 dinars paraît plus grand que le 1 dinar,
  l'inverse sur tissu). Conséquence : la taille absolue en pixels est inutilisable, ces
  photos servent à calibrer la couleur et la forme seulement.
- **Leçon** : un protocole de prise de vue doit être vérifié par la mesure, pas supposé.

### 1.3 Données de référence ajoutées
- **Diamètres réels** mesurés par le groupe sur ses pièces :
  10 mill. 19 mm · 20 mill. 22 mm · 50 mill. 25 mm · 100 mill. 27 mm · 200 mill. 29,2 mm ·
  500 mill. 24 mm · 1 dinar 28 mm · 2 dinars 29,4 mm · 5 dinars 29 mm.
  Cohérents avec les deux seules valeurs trouvées sur Wikipédia (200 mill. 29 mm,
  2 dinars 29,4 mm). Les autres diamètres n'y figurent pas : on n'a pas inventé de valeurs.
- **Contenu des photos d'entraînement multi-pièces** (`data/raw/new/train/contenu_train.csv`) :
  55 photos (L2 : 29, L3 : 16, L4 : 10), 364 pièces. Permet d'évaluer et de régler
  l'approche classique sans toucher au test.

### 1.4 Remarques numismatiques utiles à l'approche classique
- Trois groupes de couleur : **dorés** (10, 20, 50, 100, 200 millimes), **argentés**
  (500 millimes, 1 et 2 dinars), **bimétallique** (5 dinars : centre argenté, anneau doré).
- Les pièces de **200 millimes et 2 dinars (série 2013) ont 13 côtés** (Wikipédia).
- Des pièces de même couleur ont des tailles très proches : 1 dinar et 2 dinars ne
  diffèrent que de 5 % (28 / 29,4 mm), 100 et 200 millimes de 8 %.

---

## 2. Approche classique — détection

### 2.1 Pipeline
Redimensionnement (plus grand côté 1024 px) → gris + CLAHE + flou médian 7 →
deux détecteurs complémentaires fusionnés :
1. **Hough** (`cv2.HOUGH_GRADIENT_ALT`) : cercles à partir des contours.
2. **Segmentation par soustraction du fond** : couleur du fond = médiane (Lab) d'une bande
   au bord de l'image ; distance colorimétrique (L pondéré 0,5 pour atténuer les ombres) ;
   seuil d'Otsu ; morphologie ; suppression des régions qui touchent le bord ;
   **transformée de distance** : un maximum local par pièce, ce qui sépare les pièces
   collées.
3. **Fusion** : on garde les cercles de Hough et on ajoute une détection de la
   segmentation seulement si son centre n'est dans aucun cercle de Hough ; suppression des
   cercles imbriqués (ex. cœur du 5 dinars détecté comme second cercle).

### 2.2 Pourquoi deux détecteurs (chaque problème rencontré → solution)
| Problème observé | Cause | Solution |
|---|---|---|
| Hough rate les 200 millimes | bord festonné, pas un cercle | ajout de la segmentation |
| Hough se trompe sur tissu jaune | texture et faible contraste de contour | segmentation couleur |
| La segmentation détecte des zones de fond | dégradés d'éclairage | suppression des régions touchant le bord |
| La segmentation ne capte qu'un fragment d'une pièce argentée sur fond blanc | couleur proche du fond | on garde Hough en priorité (fusion) |
| Pièces collées fusionnées en une tache | seuillage | transformée de distance (un pic par pièce) |

Figure conseillée : panneau des 8 étapes
(`python -m src.classical.debug_steps --input data/raw/new/train/L4`), photo L4 avec
200 millimes : Hough trouve 4 pièces, la segmentation ajoute le 200 millimes → 5.

### 2.3 Résultats de détection mesurés
Photos de développement à une seule pièce (part des images avec exactement 1 détection) :

| Méthode | L1 | Photos initiales | Temps / image |
|---|---|---|---|
| Hough seul | 100 % | 94 % | ~230 ms |
| Segmentation seule | 100 % | 96 % | ~110 ms |
| Hybride (retenu) | 100 % | 99 % (3 échecs, tous des 500 millimes) | ~310 ms |

Photos multi-pièces L2–L4 (55 images, 364 pièces) : **363 pièces détectées pour 364**,
erreur moyenne de 0,05 pièce par image (L2 et L4 : 0 ; L3 : 0,19).
Limite : ce sont des **comptes** ; l'évaluation par IoU est faite sur le jeu de test (§6).

---

## 3. Approche classique — classification par règles

### 3.1 Caractéristiques (`src/classical/features.py`)
- **Couleur Lab** (indépendante de la distance) : b* (axe jaune) du disque intérieur,
  du centre et de l'anneau ; reflets exclus ; médiane (robuste aux gravures).
- **Contraste bimétal** = b*(anneau) − b*(centre).
- **Score 13 côtés** : le bord est suivi en coordonnées polaires par **programmation
  dynamique** (chemin continu), puis on mesure l'énergie de la 13e harmonique de Fourier.
- **Rayon affiné** = rayon médian du bord suivi.

### 3.2 Calibration sur pièces seules (`python -m src.classical.calibrate`, 246 pièces)
- **5 dinars** : contraste bimétal ≥ 9 pour les 5 dinars, ≤ 7 pour toutes les autres
  pièces → séparation nette.
- **Doré / argenté** : un seuil fixe sur b* fait 41 erreurs / 227 pièces ; en corrigeant
  par la couleur du fond (b − 0,75 × b_fond) : 14 erreurs / 227. Les erreurs restantes
  viennent surtout du **papier orange** (le fond se reflète sur le métal et modifie la
  balance des blancs du téléphone) et de 20 millimes foncés.
- **13 côtés** (seuil 3,5) : détecte 71 % des 200 millimes et 36 % des 2 dinars, avec
  seulement 2 fausses alarmes sur 179 pièces rondes → indice utilisé **dans un seul sens**
  (« 13 côtés » est une preuve forte ; « pas 13 côtés » n'exclut rien).
- Première tentative du score de forme (maximum de gradient par angle) : **échec**, aucune
  séparation, car le contour « saute » sur les gravures et le centre détecté est décalé.
  Le suivi par programmation dynamique a corrigé cela (démarche itérative : mesurer,
  comprendre l'échec, corriger).
- **Rayon affiné** contre rayon de Hough : erreur de taille relative moyenne
  1,9 % contre 3,1 % (L2), 1,8 % contre 3,0 % (L4).

### 3.3 Règles de décision (`src/classical/classification.py`)
1. **Métal** : 5 dinars si contraste bimétal ≥ 7. Sinon doré/argenté, par priorité :
   a. si la photo contient un 5 dinars, il sert de **référence interne** (son centre est
      argenté, son anneau doré, sous le même éclairage) ;
   b. sinon, si les pièces forment deux groupes de couleur nettement séparés, on coupe
      entre les deux (**comparaison relative** dans l'image) ;
   c. sinon seuil fixe corrigé du fond.
2. **Forme** : 13 côtés → 200 millimes (doré) ou 2 dinars (argenté).
3. **Taille relative** : toutes les pièces d'une photo partagent la même échelle
   (pixels/mm). On cherche l'échelle qui explique au mieux tous les rayons par les
   diamètres réels des classes compatibles (minimisation d'un coût, erreur plafonnée pour
   rester robuste à une pièce mal détectée).
4. **Inconnue** : si le diamètre ne correspond à aucune classe compatible (écart > 7 %).
   Une confiance est affichée pour chaque pièce.

Idée clé à défendre : **la taille absolue ne veut rien dire, seuls les rapports de tailles
dans une même photo comptent** ; et la couleur doit elle aussi être jugée **relativement**
aux autres pièces de la photo.

### 3.4 Choix validés sur les photos multi-pièces (55 photos, 364 pièces)
Évaluation par comptage : `python -m src.evaluation.count_metrics`.

| Variante | Métal correct | Valeur correcte | Inconnues | Erreur montant moy. |
|---|---|---|---|---|
| Sans comparaison relative des couleurs | 246 | 158 | 160 | 2138 mill. |
| Première version (comparaison relative, rejet si confiance < 0,5) | 319 | 203 | 129 | 1970 mill. |
| + référence 5 dinars, seuil bimétal 7 | 334 | 221 | 116 | 1434 mill. |
| + plus de rejet par la confiance (**version retenue**) | 334 | **274** | 14 | **861 mill.** |

- La **comparaison relative** est la règle de couleur la plus importante (+73 pièces au bon métal).
- Le **rejet par la confiance** éliminait plus de bonnes réponses que d'erreurs : il a été
  désactivé (la confiance reste affichée).

### 3.5 Résultats de la version retenue (développement, L2–L4)

| Niveau | Images | Pièces | Détectées | Inconnues | Bien classées | Erreur montant moy. | Images exactes |
|---|---|---|---|---|---|---|---|
| L2 | 29 | 212 | 212 | 2 | 169 | 894 mill. | 3 |
| L3 | 16 | 95 | 94 | 9 | 63 | 974 mill. | 3 |
| L4 | 10 | 57 | 57 | 3 | 42 | 580 mill. | 1 |
| **Total** | 55 | 364 | 363 | 14 | **274 (75 %)** | **861 mill.** | 7 |

Par classe (F1) : 5 dinars 0,93 · 10 mill. 0,92 · 20 mill. 0,89 · 200 mill. 0,77 ·
500 mill. 0,77 · 100 mill. 0,71 · 50 mill. 0,66 · 2 dinars 0,65 · 1 dinar 0,61.
**F1 macro : 0,767.** Temps moyen : ~1,1 s par image (CPU).

Analyse :
- Les classes les mieux reconnues ont un indice **propre** : 5 dinars (bimétal),
  10 millimes (la plus petite), 20 millimes.
- Les plus faibles sont les paires de **même couleur et de taille proche** : 1 dinar /
  2 dinars (5 % d'écart, et la forme ne détecte que 36 % des 2 dinars), 50 / 100 millimes.
- Le 200 millimes est sur-prédit (49 prédits pour 34 réels) : une erreur de métal ou
  d'échelle décale toute l'interprétation des tailles de la photo.

---

## 4. Données annotées et préparation pour l'IA

### 4.1 Annotations par boîtes englobantes
| Ensemble | Images | Pièces | Méthode |
|---|---:|---:|---|
| Photos à une pièce | 249 | 249 | Boîte issue de la détection classique, classe donnée par le dossier, contrôle visuel |
| Photos multi-pièces d'entraînement | 63 | 417 | Pré-annotation puis correction manuelle dans Label Studio |
| Jeu de test | 30 | 224 | Annotation **manuelle sans pré-annotation** |

- Le test n'est **pas pré-annoté** : partir des prédictions de l'approche classique aurait
  biaisé les boîtes de référence en sa faveur.
- **Contrôle croisé** : pour chaque image, le nombre de pièces annotées par classe est comparé
  aux comptages notés à la prise de vue. Sur le test, ce contrôle a révélé des erreurs de
  prise de notes dans 6 images ; après vérification sur les photos, le test compte 224 pièces.
  Les corrections se font toujours en regardant la photo, jamais d'après un modèle.

### 4.2 Découpage et augmentation
- Split entraînement / validation **85 / 15 %, stratifié par dossier** (graine 42), fait
  **avant** l'augmentation : aucune copie d'une image de validation ne peut entrer dans
  l'entraînement. Le script refuse toute image du test.
- **Déséquilibre corrigé** : 249 des 312 images contiennent une seule pièce, alors que tout le
  test est multi-pièces. L'augmentation hors-ligne duplique 6 fois chaque photo multi-pièces
  (1 fois une photo à une pièce).
- **Choix justifiés par le domaine** :
  - rotation recalculée exactement (une pièce est un disque : sa boîte ne grossit pas) ; la
    rotation intégrée à Ultralytics, qui agrandit la boîte, est désactivée ;
  - **teinte non modifiée** : la couleur (or / argent / bimétal) distingue les valeurs ;
  - éclairage, balance des blancs, flou et bruit : imitent les conditions réelles de prise de vue.
- Test de non-régression : les boîtes restent alignées sur les pièces après augmentation
  (`tests/test_augment.py`).

## 5. Approche IA — YOLOv8

- **Une classe par valeur** : un seul modèle détecte et classe, donc une seule source d'erreur.
- **Transfer learning** depuis les poids COCO : indispensable avec 312 images.
- **YOLOv8s puis YOLOv8n** : YOLOv8s (11,1 M de paramètres) a servi de référence ; YOLOv8n
  (3,2 M) est retenu pour limiter le surapprentissage et accélérer l'inférence sur CPU.
- Sur la validation, le mAP50 de YOLOv8s atteint 1,000 : il ne permet plus de départager les
  modèles, c'est donc le **mAP50-95** qui sert à la comparaison des variantes.
- **NMS indépendante de la classe** : par défaut, YOLO ne supprime les doublons qu'au sein
  d'une même classe, et une pièce peut alors être comptée deux fois avec deux valeurs. Le
  problème est apparu lors d'une première exécution sur le test (242 détections pour 224
  pièces). Le choix est de principe (une pièce n'a qu'une valeur) et ne règle aucun seuil,
  mais il est signalé par transparence.
- Le seuil de confiance et le modèle final sont choisis **sur la validation uniquement**.

## 6. Protocole de comparaison

- Mêmes 30 images, même vérité terrain, même format de prédiction pour les deux approches ;
  l'approche classique est lancée **sans modifier** ses paramètres figés.
- Appariement **un-à-un par IoU ≥ 0,5** sans tenir compte de la classe ; la classification
  est évaluée sur les paires appariées (`unknown` = erreur) ; erreurs de comptage et de
  montant par image ; temps mesurés sur la même machine.
- Code des métriques couvert par des tests unitaires (`tests/test_matching.py`,
  `tests/test_labels.py`).

## 7. Limites à mentionner
1. **Taille du test** : 30 images, 224 pièces. Un écart de quelques points entre les
   approches n'est pas une preuve.
2. **Chiffres de développement de l'approche classique optimistes** : seuils choisis sur les
   55 photos qui ont servi à les mesurer.
3. **Évaluation par comptage** (développement) : une pièce de 50 prédite 20 et une de 20
   prédite 50 dans la même photo se compensent ; d'où l'appariement par IoU sur le test.
4. **Vérité terrain annotée par le groupe** : contrôlée par les comptages, mais pas par un
   annotateur indépendant.
5. **Pièce seule** : sans autre pièce de référence, la taille ne permet pas à l'approche
   classique de distinguer les pièces de même couleur.
6. **Fond orange** : la couleur du fond se reflète sur les pièces, ce qui rend la
   distinction doré/argenté difficile sans référence dans l'image.
7. **Pièce coupée par le bord** : non détectée par l'approche classique (protocole : pièces entières).
8. **Pièces superposées** : une pièce largement cachée a un rayon sous-estimé (approche classique).
9. **Augmentation** : elle varie l'éclairage, l'orientation et la distance, mais n'apporte pas
   de nouveaux arrangements de pièces ; de nouvelles photos de pièces collées seraient plus
   efficaces pour le niveau 4.
10. **Versions des pièces** : diamètres et formes sont ceux de nos pièces ; une ancienne série
    d'une même valeur pourrait différer.

## 8. Perspectives
- Distinguer 1 / 2 dinars par d'autres indices (gravures, texture) plutôt que la taille.
- Variante **YOLO + CNN** (détecteur à une classe « pièce » + classifieur sur les recadrages) :
  non implémentée ; elle écrirait le même format de prédiction et serait comparée sans
  changer le code d'évaluation.
- Compléter le dataset par des photos de pièces collées ou superposées (hors test).

## 9. Reproductibilité
```bash
python -m src.classical.calibrate                                   # §3.2
python -m src.classical.pipeline --input data/raw/new/train --out results/classical/dev
python -m src.evaluation.count_metrics --pred results/classical/dev/predictions.csv \
    --truth data/raw/new/train/contenu_train.csv                    # §2.3, §3.4, §3.5
python -m src.classical.debug_steps --input data/raw/new/train/L4   # figure §2.2
pytest tests -q                                                     # §4.2, §6
```
Comparaison sur le test et entraînement YOLO : voir le [README principal](../README.md).
Paramètres et justification de chaque seuil classique : `configs/classical.yaml`.
Le tableau §3.4 (variantes) a été obtenu en rejouant la classification sur les mêmes
détections avec une règle modifiée à la fois ; seule la version retenue est dans le code.
