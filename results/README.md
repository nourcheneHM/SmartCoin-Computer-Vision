# Résultats — SmartCoin

Ce dossier contient les sorties générées par les scripts. Il est exclu de Git (`.gitignore`),
à l'exception de ce fichier : tous les résultats sont **régénérables** à partir du code, des
configurations, des annotations et des données (voir les commandes du [README principal](../README.md)).

```text
results/
├── inspection/     # inspection du dataset, planches de contrôle des annotations et de l'augmentation
├── classical/      # approche classique : images annotées, predictions.csv, étapes de détection
├── ai/             # approche IA : images annotées, predictions_std.csv, timings.csv
└── comparison/     # summary.md/csv, by_level.csv, per_class_*, per_image_*, confusion_*.png
```

Les tableaux finaux de comparaison sont reportés dans
[`evaluation/README.md`](../evaluation/README.md) et utilisés dans le rapport.
