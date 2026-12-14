# Références — SmartCoin

Toute ressource externe utilisée (dataset, code, modèle pré-entraîné, article) est listée ici.

## 1. Données

- **Dataset SmartCoin (original)** — photographies prises par les membres du groupe avec
  leurs smartphones. Aucun dataset externe n'est utilisé pour l'entraînement ou le test.
  342 images, 9 classes, 4 fonds ; détails dans [`data/README.md`](../data/README.md).

Ressources consultées uniquement comme documentation :

- **Wikimedia Commons — Category: Tunisian dinar coins.**
  https://commons.wikimedia.org/wiki/Category:Tunisian_dinar_coins
  (licence propre à chaque fichier)
- **Cnumis — Catalogue des pièces de Tunisie.** https://fr.cnumis.com/catalogue/region-images/tunisia-5

## 2. Bibliothèques et documentation

- OpenCV — documentation officielle : https://docs.opencv.org/4.x/
- NumPy : https://numpy.org/doc/
- Pandas : https://pandas.pydata.org/docs/
- Matplotlib : https://matplotlib.org/stable/
- scikit-learn : https://scikit-learn.org/stable/ —
  F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *JMLR*, 12, 2011.
- PyTorch : https://pytorch.org/docs/stable/
- Ultralytics YOLOv8 : https://docs.ultralytics.com/ — code : https://github.com/ultralytics/ultralytics
  (licence **AGPL-3.0** ; à respecter et à mentionner)
- Streamlit : https://docs.streamlit.io/
- Label Studio (annotation) : https://labelstud.io/ — code : https://github.com/HumanSignal/label-studio
- pytest : https://docs.pytest.org/

## 3. Méthodes classiques

- N. Otsu, « A Threshold Selection Method from Gray-Level Histograms »,
  *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 1979.
- J. Canny, « A Computational Approach to Edge Detection »,
  *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 8(6), 1986.
- R. O. Duda, P. E. Hart, « Use of the Hough Transformation to Detect Lines and Curves in Pictures »,
  *Communications of the ACM*, 15(1), 1972.
- K. Zuiderveld, « Contrast Limited Adaptive Histogram Equalization », *Graphics Gems IV*, 1994.

## 4. Deep Learning et détection d'objets

- J. Redmon, S. Divvala, R. Girshick, A. Farhadi, « You Only Look Once: Unified, Real-Time Object Detection », *CVPR*, 2016.
- G. Jocher, A. Chaurasia, J. Qiu, *Ultralytics YOLOv8*, logiciel, 2023. https://github.com/ultralytics/ultralytics
- K. He, X. Zhang, S. Ren, J. Sun, « Deep Residual Learning for Image Recognition », *CVPR*, 2016. *(variante YOLO + CNN)*
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen, « MobileNetV2: Inverted Residuals and Linear Bottlenecks », *CVPR*, 2018. *(variante YOLO + CNN)*

## 5. Évaluation

- M. Everingham et al., « The PASCAL Visual Object Classes (VOC) Challenge », *IJCV*, 88(2), 2010. (IoU, AP)
- T.-Y. Lin et al., « Microsoft COCO: Common Objects in Context », *ECCV*, 2014. (mAP@[.5:.95])

## 6. Cours

- Support du module Vision par Ordinateur (IRM2) — séances 1 à 7 (espaces couleur, filtrage,
  morphologie, HOG/SVM, CNN, transfer learning, YOLO).

## 7. Code externe et modèles pré-entraînés utilisés

| Ressource | Usage dans le projet | Licence |
|---|---|---|
| Poids pré-entraînés `yolov8n.pt` et `yolov8s.pt` (COCO, Ultralytics) | Point de départ du fine-tuning YOLOv8 | AGPL-3.0 |
| Bibliothèque Ultralytics | Entraînement et inférence YOLOv8 | AGPL-3.0 |
| Label Studio | Annotation des boîtes englobantes (outil, non redistribué) | Apache-2.0 |
