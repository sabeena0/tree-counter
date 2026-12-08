"""One-call analysis of an aerial image: tree count, tree cover, area, density.

  python src/analyze.py --image area.png --gsd-cm 30 --weights models/best_tcd.pt

Combines
  - tree counting: YOLOv8 (trained on OAM-TCD) with tiled inference (SAHI)
  - tree cover   : pretrained OAM-TCD SegFormer-b0 (see tree_cover.py)
Both models were trained on 10 cm/px imagery. If you give a different ground
resolution (--gsd-cm), the image is resampled to 10 cm/px before analysis
(upsampling adds no detail, so accuracy drops for coarse imagery).
Pure-black pixels (0,0,0) are treated as no-data and excluded from area and cover.
"""
import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

TRAINED_GSD_CM = 10.0
MAX_PIXELS = 60_000_000          # safety limit after resampling


def analyze(image_path, gsd_cm=TRAINED_GSD_CM, weights="models/best_tcd.pt",
            conf=0.30, tile=640, overlap=0.1, iou=0.7, device="cpu",
            rescale=True, out_dir=None):
    from count_trees import count_trees            # SAHI + YOLOv8 counting
    from tree_cover import tree_mask               # SegFormer tree cover

    orig = cv2.imread(str(image_path))
    if orig is None:
        raise FileNotFoundError(image_path)
    H0, W0 = orig.shape[:2]
    valid0 = orig.max(axis=2) > 0
    valid_px = int(valid0.sum())
    if valid_px == 0:
        raise ValueError("image has no valid (non-black) pixels")
    area_ha = valid_px * (gsd_cm / 100.0) ** 2 / 10000.0

    warnings = []
    scale = gsd_cm / TRAINED_GSD_CM
    img = orig
    if rescale and abs(scale - 1.0) > 0.15:
        if H0 * scale * W0 * scale > MAX_PIXELS:
            raise ValueError("image would be too large after resampling to 10 cm/px; "
                             "crop it to a smaller area first")
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        img = cv2.resize(orig, (int(round(W0 * scale)), int(round(H0 * scale))),
                         interpolation=interp)
        warnings.append(f"image resampled from {gsd_cm} cm/px to 10 cm/px "
                        f"(x{scale:.2f}); accuracy is lower than for native 10 cm/px imagery")
    elif not 5.0 <= gsd_cm <= 20.0:
        warnings.append(f"resolution {gsd_cm} cm/px is far from the 10 cm/px the models "
                        "were trained on and rescaling is off; results are unreliable")
    H, W = img.shape[:2]
    valid = img.max(axis=2) > 0

    # --- tree count (boxes whose centre lies in no-data padding are dropped) ---
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = str(Path(tmp) / "analysis_input.png")
        cv2.imwrite(tmp_path, img)
        result = count_trees(tmp_path, weights, conf=conf, tile=tile,
                             overlap=overlap, iou=iou, device=device)
    boxes = []
    for p in result.object_prediction_list:
        x1, y1, x2, y2 = p.bbox.to_xyxy()
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        if 0 <= cx < W and 0 <= cy < H and valid[cy, cx]:
            boxes.append((x1, y1, x2, y2, float(p.score.value)))
    n_trees = len(boxes)

    # --- tree cover ---
    cover_mask = tree_mask(img) * valid.astype(np.uint8)
    cover_pct = float(cover_mask[valid].mean() * 100)

    if area_ha < 0.25:
        warnings.append("very small area; density figures are unstable")
    warnings.append("tree counts are typically underestimated in dense canopy "
                    "(see docs/results.md)")

    report = {
        "image": str(image_path),
        "gsd_cm_per_px": gsd_cm,
        "valid_area_ha": round(area_ha, 3),
        "valid_pixels_percent": round(valid_px / (H0 * W0) * 100, 1),
        "tree_count": n_trees,
        "trees_per_ha": round(n_trees / area_ha, 1),
        "tree_cover_percent": round(cover_pct, 2),
        "count_confidence_threshold": conf,
        "warnings": warnings,
    }

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        tint = np.zeros_like(img)
        tint[cover_mask > 0] = (0, 200, 0)
        vis = cv2.addWeighted(img, 0.7, tint, 0.3, 0)
        for x1, y1, x2, y2, _ in boxes:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
        cv2.imwrite(str(out / f"{stem}_analysis.png"), vis)
        (out / f"{stem}_analysis.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--gsd-cm", type=float, default=TRAINED_GSD_CM,
                    help="ground resolution in cm per pixel (default 10)")
    ap.add_argument("--weights", default="models/best_tcd.pt")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-rescale", action="store_true",
                    help="analyse at the given resolution without resampling to 10 cm/px")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    rep = analyze(a.image, a.gsd_cm, a.weights, a.conf, device=a.device,
                  rescale=not a.no_rescale, out_dir=a.out)
    print(json.dumps(rep, indent=2))