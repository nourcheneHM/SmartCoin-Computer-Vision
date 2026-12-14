# Tests

Exécution depuis la racine du dépôt : `pytest tests -q` (7 tests).

| Fichier | Ce qui est vérifié |
|---|---|
| `test_labels.py` | Normalisation des noms de classes ; lecture stricte des noms de dossiers ; comptage et montant (les pièces inconnues sont exclues) |
| `test_matching.py` | Calcul de l'IoU ; appariement un-à-un prédiction / vérité terrain ; métriques et erreur sur le montant |
| `test_augment.py` | Après augmentation (rotations, retournements, zoom), chaque boîte reste alignée sur sa pièce |

Ces tests portent sur le code commun aux deux approches (métriques, montant) et sur la
préparation des données : une erreur à ces endroits fausserait toute la comparaison.
