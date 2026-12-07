"""Learned tree-cover estimation with the pretrained OAM-TCD SegFormer.

Uses `restor/tcd-segformer-mit-b0`, released by the OAM-TCD authors (Restor /
ETH Zurich). It was trained on 10 cm/px aerial imagery; other resolutions give
unreliable results. License: SegFormer research license, trained on CC BY-NC
imagery (academic use).

Usage:  python src/tree_cover.py --image area.png --out outputs
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from green_cover import overlay, valid_pixels

MODEL_ID = "restor/tcd-segformer-mit-b0"
_cache = {}


def _load(model_id=MODEL_ID):
    if model_id not in _cache:
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = SegformerForSemanticSegmentation.from_pretrained(model_id).eval()
        tree_id = next((int(k) for k, v in model.config.id2label.items()
                        if "tree" in str(v).lower()), 1)
        _cache[model_id] = (proc, model, tree_id)
    return _cache[model_id]


def tree_mask(img_bgr, tile=1024, model_id=MODEL_ID):
    """Return a uint8 0/1 mask of tree cover, predicted tile by tile."""
    proc, model, tree_id = _load(model_id)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    out = np.zeros((H, W), np.uint8)
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            patch = rgb[y:y + tile, x:x + tile]
            inp = proc(images=patch, return_tensors="pt")
            with torch.no_grad():
                logits = model(**inp).logits
            up = F.interpolate(logits, size=patch.shape[:2], mode="bilinear",
                               align_corners=False)
            out[y:y + tile, x:x + tile] = (up.argmax(1)[0] == tree_id).numpy().astype(np.uint8)
    return out


def analyse(image_path, out_dir=None, tile=1024, model_id=MODEL_ID):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    valid = valid_pixels(img)
    mask = tree_mask(img, tile, model_id) * valid.astype(np.uint8)
    cover = float(mask[valid].mean() * 100) if valid.any() else 0.0
    result = {"tree_cover_percent": round(cover, 2),
              "valid_pixels_percent": round(float(valid.mean() * 100), 1),
              "model": model_id}
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        cv2.imwrite(str(Path(out_dir) / f"{stem}_treecover_mask.png"), mask * 255)
        cv2.imwrite(str(Path(out_dir) / f"{stem}_treecover_overlay.png"), overlay(img, mask))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tile", type=int, default=1024)
    a = ap.parse_args()
    print(analyse(a.image, a.out, a.tile))