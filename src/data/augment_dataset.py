"""Augmentation de données hors-ligne du jeu d'ENTRAÎNEMENT YOLO (OpenCV + NumPy uniquement).

    python -m src.data.augment_dataset --src data/yolo --out data/yolo_aug --preview 12

- Seules les images de `images/train` sont augmentées. `images/val` est copiée telle quelle et
  le jeu de TEST n'est jamais touché (le split est fait AVANT l'augmentation : aucune copie
  d'une image de validation ne peut se retrouver dans l'entraînement).
- `--out` différent de `--src` : le jeu d'origine reste intact (recommandé, et seul choix possible
  sur Kaggle où `/kaggle/input` est en lecture seule). `--out` = `--src` : augmentation sur place.
- Les images à plusieurs pièces sont plus dupliquées (--copies-multi) que celles à une pièce
  (--copies-single) : le jeu d'origine contient surtout des photos d'une pièce alors que le test
  contient des photos de plusieurs pièces.

Transformations géométriques (les boîtes sont recalculées exactement) :
  retournements horizontal / vertical, rotation de 90/180/270°, rotation libre (±--rot-max°) et
  zoom (0,8 à 1,2). Une pièce étant un disque, sa boîte après rotation est calculée avec l'ellipse
  inscrite dans la boîte (pour un disque : taille inchangée), et non en agrandissant la boîte
  comme le fait la rotation intégrée à Ultralytics.
Transformations photométriques : luminosité, contraste, gamma, balance des blancs légère,
  saturation, dégradé d'éclairage (lumière latérale / ombre douce), flou, bruit.
  La teinte n'est PAS modifiée : la couleur (or / argent / bimétal) sert à distinguer les valeurs.
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common.labels import CLASS_NAMES, SHORT_LABEL

AUG_RE = re.compile(r"_aug\d+$")
IMG_EXT = {".jpg", ".jpeg", ".png"}


# ------------------------------------------------------------------ étiquettes YOLO
def read_labels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (classes, boîtes normalisées xc, yc, w, h)."""
    if not path.exists() or not path.read_text().strip():
        return np.zeros(0, int), np.zeros((0, 4))
    arr = np.loadtxt(path, ndmin=2)
    return arr[:, 0].astype(int), arr[:, 1:5]


def write_labels(path: Path, cls: np.ndarray, boxes_px: np.ndarray, w: int, h: int) -> None:
    lines = []
    for c, (xc, yc, bw, bh) in zip(cls, boxes_px):
        lines.append(f"{int(c)} {np.clip(xc / w, 0, 1):.6f} {np.clip(yc / h, 0, 1):.6f} "
                     f"{np.clip(bw / w, 0, 1):.6f} {np.clip(bh / h, 0, 1):.6f}")
    path.write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ géométrie
def augment_geometric(img, cls, boxes, rng, rot_max=30.0, scale_range=(0.8, 1.2),
                      p_flip=0.5, p_rot90=0.5, p_affine=0.8):
    """img BGR ; boxes (N, 4) en pixels (xc, yc, w, h).

    Retourne (img, classes, boîtes, paramètres) ou None si l'échantillon est incohérent
    (une pièce coupée de façon ambiguë par le bord de l'image) : l'appelant retente.
    """
    h, w = img.shape[:2]
    b = boxes.astype(float).copy()
    prm: dict = {}
    if rng.random() < p_flip:
        img = img[:, ::-1]
        b[:, 0] = w - b[:, 0]
        prm["flip_h"] = 1
    if rng.random() < p_flip:
        img = img[::-1]
        b[:, 1] = h - b[:, 1]
        prm["flip_v"] = 1
    k = int(rng.integers(1, 4)) if rng.random() < p_rot90 else 0
    for _ in range(k):  # rotation de 90° dans le sens antihoraire, comme np.rot90
        b = np.column_stack([b[:, 1], w - b[:, 0], b[:, 3], b[:, 2]])
        w, h = h, w
    img = np.ascontiguousarray(np.rot90(img, k))
    prm["rot90"] = k

    angle, scale = 0.0, 1.0
    if rng.random() < p_affine:
        angle = float(rng.uniform(-rot_max, rot_max))
        scale = float(rng.uniform(*scale_range))
    if angle != 0.0 or scale != 1.0:
        fill = tuple(int(v) for v in np.median(img.reshape(-1, 3), axis=0))  # ~ couleur du fond
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        centers = b[:, :2] @ M[:, :2].T + M[:, 2]
        th = math.radians(angle)
        a, bb = b[:, 2] / 2 * scale, b[:, 3] / 2 * scale  # demi-axes de l'ellipse inscrite
        hw = np.hypot(a * np.cos(th), bb * np.sin(th))
        hh = np.hypot(a * np.sin(th), bb * np.cos(th))
        b = np.column_stack([centers, 2 * hw, 2 * hh])
    prm["angle"], prm["scale"] = round(angle, 1), round(scale, 2)

    x0, x1 = b[:, 0] - b[:, 2] / 2, b[:, 0] + b[:, 2] / 2
    y0, y1 = b[:, 1] - b[:, 3] / 2, b[:, 1] + b[:, 3] / 2
    cx0, cx1, cy0, cy1 = np.clip(x0, 0, w), np.clip(x1, 0, w), np.clip(y0, 0, h), np.clip(y1, 0, h)
    vis = (cx1 - cx0) * (cy1 - cy0) / (b[:, 2] * b[:, 3])
    if ((vis > 0.1) & (vis < 0.7)).any():  # pièce à moitié coupée : étiquette ambiguë -> on rejette
        return None
    keep = vis >= 0.7
    if not keep.any():
        return None
    nb = np.column_stack([(cx0 + cx1) / 2, (cy0 + cy1) / 2, cx1 - cx0, cy1 - cy0])[keep]
    return img, cls[keep], nb, prm


# ------------------------------------------------------------------ photométrie
def augment_photometric(img, rng):
    h, w = img.shape[:2]
    prm: dict = {}
    out = img.astype(np.float32)
    alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-30, 30)  # contraste, luminosité
    out = out * alpha + beta
    out *= rng.uniform(0.92, 1.08, size=3).astype(np.float32)  # balance des blancs (B, G, R)
    prm["contrast"], prm["brightness"] = round(float(alpha), 2), round(float(beta), 1)
    if rng.random() < 0.4:  # lumière latérale / ombre douce
        ang = rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx - w / 2) * math.cos(ang) + (yy - h / 2) * math.sin(ang)
        proj /= np.abs(proj).max() + 1e-6
        strength = float(rng.uniform(0.1, 0.35))
        out *= (1 + strength * proj)[..., None]
        prm["gradient"] = round(strength, 2)
    out = np.clip(out, 0, 255)
    gamma = float(rng.uniform(0.75, 1.4))
    out = 255.0 * (out / 255.0) ** gamma
    prm["gamma"] = round(gamma, 2)
    out = out.astype(np.uint8)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.7, 1.3), 0, 255)  # saturation (teinte inchangée)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
        prm["blur"] = k
    if rng.random() < 0.3:
        sigma = float(rng.uniform(2, 8))
        noise = rng.normal(0, sigma, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        prm["noise"] = round(sigma, 1)
    return out, prm


# ------------------------------------------------------------------ utilitaires
def purge_aug(folder: Path) -> int:
    n = 0
    for p in folder.glob("*"):
        if AUG_RE.search(p.stem):
            p.unlink()
            n += 1
    return n


def make_preview(out_dir: Path, names: list[str], dest: Path, cols: int = 4, tile_h: int = 360) -> None:
    tiles = []
    for name in names:
        img = cv2.imread(str(out_dir / "images" / "train" / f"{name}.jpg"))
        cls, bx = read_labels(out_dir / "labels" / "train" / f"{name}.txt")
        h, w = img.shape[:2]
        t = max(2, w // 200)
        for c, (xc, yc, bw, bh) in zip(cls, bx):
            p1 = (int((xc - bw / 2) * w), int((yc - bh / 2) * h))
            p2 = (int((xc + bw / 2) * w), int((yc + bh / 2) * h))
            cv2.rectangle(img, p1, p2, (0, 0, 255), t)
            cv2.putText(img, SHORT_LABEL[CLASS_NAMES[c]], (p1[0], max(p1[1] - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 900), (0, 0, 255), t)
        s = tile_h / h
        tiles.append(cv2.resize(img, (int(w * s), tile_h)))
    if not tiles:
        return
    tw = max(t.shape[1] for t in tiles)
    padded = [cv2.copyMakeBorder(t, 0, 0, 0, tw - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
              for t in tiles]
    while len(padded) % cols:
        padded.append(np.full_like(padded[0], 255))
    grid = np.vstack([np.hstack(padded[i:i + cols]) for i in range(0, len(padded), cols)])
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--src", default="data/yolo")
    ap.add_argument("--out", default="data/yolo_aug")
    ap.add_argument("--copies-single", type=int, default=1, help="copies par image à une pièce")
    ap.add_argument("--copies-multi", type=int, default=6, help="copies par image à plusieurs pièces")
    ap.add_argument("--rot-max", type=float, default=30.0, help="rotation libre maximale (degrés)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preview", type=int, default=12, help="nb d'images dans la planche de contrôle (0 = aucune)")
    ap.add_argument("--preview-out", default="results/inspection/augment_preview.jpg")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if not (src / "images" / "train").is_dir():
        sys.exit(f"Jeu YOLO introuvable : {src}/images/train")

    if out.resolve() != src.resolve():
        for sub in ("images", "labels"):
            for split in ("train", "val"):
                shutil.copytree(src / sub / split, out / sub / split, dirs_exist_ok=True)
        if (src / "split.csv").exists():
            shutil.copy(src / "split.csv", out / "split.csv")
    img_dir, lab_dir = out / "images" / "train", out / "labels" / "train"
    removed = purge_aug(img_dir) + purge_aug(lab_dir)
    if removed:
        print(f"{removed} fichiers d'une augmentation précédente supprimés.")

    originals = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    log, written, failed = [], [], 0
    for p in originals:
        img = cv2.imread(str(p))
        cls, nb = read_labels(lab_dir / f"{p.stem}.txt")
        if img is None or len(cls) == 0:
            continue
        h, w = img.shape[:2]
        boxes = nb * np.array([w, h, w, h])
        copies = a.copies_multi if len(cls) >= 2 else a.copies_single
        for k in range(1, copies + 1):
            rng = np.random.default_rng([a.seed, zlib.crc32(p.stem.encode()), k])
            res = None
            for _ in range(10):  # on retente si une pièce est coupée de façon ambiguë
                res = augment_geometric(img, cls, boxes, rng, rot_max=a.rot_max)
                if res is not None:
                    break
            if res is None:
                failed += 1
                continue
            aimg, acls, abox, prm = res
            aimg, pprm = augment_photometric(aimg, rng)
            name = f"{p.stem}_aug{k}"
            cv2.imwrite(str(img_dir / f"{name}.jpg"), aimg, [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_labels(lab_dir / f"{name}.txt", acls, abox, aimg.shape[1], aimg.shape[0])
            written.append(name)
            log.append({"image": name, "source": p.stem, "n_coins": len(acls), **prm, **pprm})

    pd.DataFrame(log).to_csv(out / "augment_log.csv", index=False)
    multi = sum(1 for r in log if r["n_coins"] >= 2)
    print(f"[OK] {len(originals)} images d'origine + {len(written)} augmentées "
          f"({multi} à plusieurs pièces) -> {out}")
    if failed:
        print(f"[INFO] {failed} copies abandonnées (pièces coupées de façon ambiguë après 10 essais).")
    print(f"Paramètres de chaque copie : {out / 'augment_log.csv'}")
    if a.preview and written:
        rng = np.random.default_rng(a.seed)
        pick = list(rng.choice(written, size=min(a.preview, len(written)), replace=False))
        make_preview(out, pick, Path(a.preview_out))
        print(f"Planche de contrôle (À REGARDER : chaque boîte doit entourer une pièce) : {a.preview_out}")


if __name__ == "__main__":
    main()
