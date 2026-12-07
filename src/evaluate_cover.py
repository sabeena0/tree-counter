"""Score vegetation-index green cover against OAM-TCD tree-cover masks.

A mask pixel counts as tree cover if it is not black (individual trees and
closed-canopy regions are both foreground). Pixels where the image is pure
black are "no data" padding and are ignored.

Usage (Colab):
  python src/evaluate_cover.py --masks /content/tcd/m \
      --images /content/tcd/dataset/holdout/images --n 150
"""
import argparse
import csv
import glob
import os
import random
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from green_cover import vegetation_mask  # noqa: E402

INDEXES = ("exg", "exgr", "vari")


def load_pair(mask_path, img_dir, img_ext, scale):
    stem = os.path.splitext(os.path.basename(mask_path))[0]
    img = cv2.imread(os.path.join(img_dir, stem + img_ext))
    if img is None:
        return None
    m = (np.array(Image.open(mask_path).convert("RGB")).sum(axis=2) > 0).astype(np.uint8)
    if m.shape != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if scale > 1:
        size = (img.shape[1] // scale, img.shape[0] // scale)
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    valid = img.max(axis=2) > 0            # black = no-data padding
    return stem, img, m, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--img-ext", default=".tif")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--scale", type=int, default=1, help="downscale factor for speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default="cover_eval.csv")
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(a.masks, "**", "*"), recursive=True)
                   if f.lower().endswith((".png", ".tif", ".tiff")))
    random.Random(a.seed).shuffle(files)

    tot = {k: np.zeros(3, dtype=np.int64) for k in INDEXES}   # TP, FP, FN
    rows, used = [], 0
    for f in files:
        if used >= a.n:
            break
        pair = load_pair(f, a.images, a.img_ext, a.scale)
        if pair is None:
            continue
        stem, img, m, valid = pair
        if valid.mean() < 0.1:
            continue
        used += 1
        row = {"image": stem, "true_cover": float(m[valid].mean() * 100)}
        for k in INDEXES:
            pred, _, _ = vegetation_mask(img, k)
            p, t = pred[valid] > 0, m[valid] > 0
            tot[k] += [int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())]
            row[k + "_cover"] = float(p.mean() * 100)
        rows.append(row)

    print(f"Images scored: {used} (scale 1/{a.scale}, no-data pixels ignored)")
    print("Pooled over all valid pixels (a mask pixel = tree or canopy):")
    print(f"{'index':6} {'IoU':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}")
    for k in INDEXES:
        tp, fp, fn = tot[k]
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        print(f"{k:6} {tp / max(tp + fp + fn, 1):6.3f} {prec:6.3f} {rec:6.3f} "
              f"{2 * prec * rec / max(prec + rec, 1e-9):6.3f}")

    true = np.array([r["true_cover"] for r in rows])
    print(f"\nPer-image green-cover % vs mask cover % (true cover: median "
          f"{np.median(true):.1f}%, mean {true.mean():.1f}%)")
    print(f"{'index':6} {'MAE(pts)':>9} {'bias(pts)':>10} {'corr':>6}")
    for k in INDEXES:
        est = np.array([r[k + "_cover"] for r in rows])
        err = est - true
        corr = np.corrcoef(est, true)[0, 1] if true.std() > 0 and est.std() > 0 else float("nan")
        print(f"{k:6} {np.abs(err).mean():9.1f} {err.mean():10.1f} {corr:6.2f}")

    print("\nMAE (percentage points) by true cover:")
    for lo, hi, name in ((0, 5, "<5%"), (5, 30, "5-30%"), (30, 101, ">30%")):
        sel = (true >= lo) & (true < hi)
        if sel.sum():
            cells = []
            for k in INDEXES:
                est = np.array([r[k + "_cover"] for r in rows])
                cells.append(f"{k}={np.abs(est[sel] - true[sel]).mean():5.1f}")
            print(f"  true {name:6} images={int(sel.sum()):3d}  " + "  ".join(cells))

    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-image results saved to {a.csv}")


if __name__ == "__main__":
    main()