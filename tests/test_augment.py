"""Augmentation géométrique : après rotation / zoom / retournement, chaque boîte doit rester
alignée sur sa pièce (disque sombre sur fond clair -> on compare aux composantes connexes)."""
import cv2
import numpy as np

from src.data.augment_dataset import augment_geometric
from src.evaluation.matching import iou


def test_boites_alignees_sur_les_pieces_apres_augmentation():
    img = np.full((400, 300, 3), 255, np.uint8)
    discs = [(90, 120, 40), (200, 140, 30), (150, 300, 45)]  # (x, y, rayon)
    for x, y, r in discs:
        cv2.circle(img, (x, y), r, (60, 60, 60), -1)
    boxes = np.array([[x, y, 2 * r, 2 * r] for x, y, r in discs], float)
    cls = np.array([0, 1, 2])

    n_ok = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        res = augment_geometric(img, cls, boxes, rng, rot_max=30.0, scale_range=(0.8, 1.2))
        if res is None:  # échantillon rejeté (pièce coupée) : comportement attendu
            continue
        n_ok += 1
        aimg, acls, abox, _ = res
        gray = cv2.cvtColor(aimg, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        comps = [[x, y, x + w, y + h] for x, y, w, h, area in stats[1:] if area > 50]
        for xc, yc, w, h in abox:
            pred = [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]
            assert max(iou(pred, c) for c in comps) > 0.8, f"seed {seed} : boîte désalignée"
        assert len(acls) == len(abox)
    assert n_ok >= 15  # l'augmentation produit bien des échantillons valides
