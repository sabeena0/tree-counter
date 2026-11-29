"""Stage 2a - Green cover estimation with classical image processing.

Vegetation reflects strongly in green. RGB-only vegetation indices turn each
pixel into one "greenness" number; a threshold separates vegetation from rest.

  ExG   = 2g - r - b                (Excess Green; g,r,b are chromatic coords)
  VARI  = (G - R) / (G + R - B)     (Visible Atmospherically Resistant Index)
  ExGR  = ExG - (1.4r - g)          (Excess Green minus Excess Red)

Threshold: Otsu (automatic, per image) or a fixed value you tune.
Usage:  python src/green_cover.py --image area.png --index exg --out outputs
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

EPS = 1e-6


def _chromatic(img_bgr):
    b, g, r = [c.astype(np.float32) for c in cv2.split(img_bgr)]
    s = r + g + b + EPS
    return r / s, g / s, b / s


def vegetation_index(img_bgr, index="exg"):
    r, g, b = _chromatic(img_bgr)
    if index == "exg":
        return 2 * g - r - b
    if index == "exgr":
        return (2 * g - r - b) - (1.4 * r - g)
    if index == "vari":
        return (g - r) / (g + r - b + EPS)
    raise ValueError(f"unknown index '{index}'")


def vegetation_mask(img_bgr, index="exg", threshold=None):
    """Return (binary mask uint8 0/1, threshold used, index image)."""
    idx = vegetation_index(img_bgr, index)
    norm = cv2.normalize(idx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if threshold is None:
        t, m = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        t, m = cv2.threshold(norm, threshold, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return (m > 0).astype(np.uint8), float(t), idx


def green_cover_percent(mask):
    return float(mask.mean() * 100.0)


def overlay(img_bgr, mask, alpha=0.45):
    colour = np.zeros_like(img_bgr)
    colour[mask > 0] = (0, 255, 0)
    return cv2.addWeighted(img_bgr, 1 - alpha, colour, alpha, 0)


def analyse(image_path, index="exg", threshold=None, out_dir=None):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    mask, t, _ = vegetation_mask(img, index, threshold)
    result = {"green_cover_percent": round(green_cover_percent(mask), 2),
              "index": index, "threshold": round(t, 1)}
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        cv2.imwrite(str(Path(out_dir) / f"{stem}_mask.png"), mask * 255)
        cv2.imwrite(str(Path(out_dir) / f"{stem}_overlay.png"), overlay(img, mask))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--index", default="exg", choices=["exg", "exgr", "vari"])
    ap.add_argument("--threshold", type=int, default=None)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    print(analyse(a.image, a.index, a.threshold, a.out))