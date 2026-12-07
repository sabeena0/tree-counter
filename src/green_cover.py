"""Stage 2a - Green cover estimation with classical image processing.

Vegetation reflects strongly in green. RGB-only vegetation indices turn each
pixel into one "greenness" number; a threshold separates vegetation from rest.

  ExG   = 2g - r - b                (Excess Green; g,r,b are chromatic coords)
  VARI  = (G - R) / (G + R - B)     (Visible Atmospherically Resistant Index)
  ExGR  = ExG - (1.4r - g)          (Excess Green minus Excess Red)

Threshold: Otsu (automatic, per image) or a fixed cut-off in raw index units.
Pure black pixels (0,0,0) are treated as no-data padding and ignored, so they
cannot distort the threshold or the cover percentage.

Usage:  python src/green_cover.py --image area.png --index exg --out outputs
        python src/green_cover.py --image area.png --index exg --raw-threshold 0.08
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


def valid_pixels(img_bgr):
    """Pure black (0,0,0) is no-data padding in many aerial mosaics."""
    return img_bgr.max(axis=2) > 0


def vegetation_mask(img_bgr, index="exg", threshold=None, valid=None, raw_threshold=None):
    """Return (binary mask uint8 0/1, threshold used, index image).

    valid         : bool mask of real pixels (default: not pure black)
    threshold     : fixed cut-off on the 0-255 min-max scaled index (skips Otsu)
    raw_threshold : fixed cut-off in raw index units (skips Otsu and scaling)
    """
    if valid is None:
        valid = valid_pixels(img_bgr)
    idx = vegetation_index(img_bgr, index)
    if not valid.any():
        return np.zeros(valid.shape, np.uint8), 0.0, idx
    if raw_threshold is not None:
        m = ((idx > raw_threshold) & valid).astype(np.uint8)
        t = float(raw_threshold)
    else:
        lo, hi = float(idx[valid].min()), float(idx[valid].max())
        norm = np.clip((idx - lo) / max(hi - lo, EPS), 0, 1)
        norm = (norm * 255).astype(np.uint8)
        if threshold is None:   # Otsu, computed on valid pixels only
            t, _ = cv2.threshold(norm[valid].reshape(-1, 1), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            t = float(threshold)
        m = ((norm > t) & valid).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return (m * valid.astype(np.uint8)), float(t), idx


def green_cover_percent(mask, valid=None):
    if valid is None:
        return float(mask.mean() * 100.0)
    return float(mask[valid].mean() * 100.0) if valid.any() else 0.0


def overlay(img_bgr, mask, alpha=0.45):
    colour = np.zeros_like(img_bgr)
    colour[mask > 0] = (0, 255, 0)
    return cv2.addWeighted(img_bgr, 1 - alpha, colour, alpha, 0)


def analyse(image_path, index="exg", threshold=None, out_dir=None, raw_threshold=None):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    valid = valid_pixels(img)
    mask, t, _ = vegetation_mask(img, index, threshold, valid, raw_threshold)
    result = {"green_cover_percent": round(green_cover_percent(mask, valid), 2),
              "index": index, "threshold": round(t, 3),
              "valid_pixels_percent": round(float(valid.mean() * 100), 1)}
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
    ap.add_argument("--raw-threshold", type=float, default=None)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    print(analyse(a.image, a.index, a.threshold, a.out, a.raw_threshold))