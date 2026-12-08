# Results log

## Baseline: YOLOv8s on Roboflow "Tree Counting" (tree-counting-gz3xz v1)

Dataset: 91 source images (73 train / 9 valid / 9 test), expanded to 273 by
the dataset authors' augmentation (3 copies each). No source image is shared
between splits. 640x640, one class (tree), CC BY 4.0.

Training: yolov8s.pt, 62 of 100 epochs (early stopping, patience 20, best at
epoch 42), batch 16, max_det 1000, flips only. Colab T4, about 5.5 minutes.

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation | 0.892 | 0.862 | 0.880 | 0.416 |
| Test | 0.897 | 0.817 | 0.876 | 0.395 |

Counting on test (conf 0.25, iou 0.7): 2349 true vs 2502 predicted (+6.5%);
mean absolute error 7.4 trees per image (9.2%).

Caveats: the test set has only 9 distinct source images, so these figures
are noisy. Box tightness (mAP50-95) is limited by overlapping crowns and
imprecise hand-drawn boxes.
## Caveat found after the baseline run

The dataset images appear to contain small red dots (and possibly faint grey
boxes) on or around the labelled trees. If these marks are part of the images,
the model may partly rely on them and the scores above would be optimistic.
This dependence was not measured. The main model is therefore trained on
OAM-TCD (clean images) instead, and the Roboflow baseline is kept only as a
documented comparison.

## Main model: YOLOv8s on OAM-TCD

Dataset: OAM-TCD (Zenodo record 11617167, "OAM-TCD: A globally diverse dataset
of high-resolution tree cover maps"), 2048x2048 px images at 10 cm/px with COCO
annotations. Only the main archives (images, train, test) were used, and only
the `tree` category (individual trees); `canopy` (groups of crowns) was dropped.
800 images were sampled at random (fixed seed) from the 4,169 training images
and cut into overlapping 640x640 tiles (64 px overlap). Validation is a 10%
share of the surveys, split by survey id to avoid leakage. The test split is
the dataset's 439 held-out images (4,105 tiles).

| Split | Tiles | Trees |
|---|---|---|
| train | 7,040 | 65,581 |
| valid | 1,026 | 11,377 |
| test | 4,105 | 39,182 |

Training: yolov8s.pt, stopped by early stopping after 39 epochs (max 40, best
at epoch 29), batch 16, max_det 1000, flips only. Colab T4, 1.33 hours.

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation (best epoch) | 0.581 | 0.605 | 0.601 | 0.332 |
| Test | 0.566 | 0.555 | 0.568 | 0.319 |

Counting: the confidence threshold was chosen on validation tiles only
(iou 0.7). At 0.30 the validation bias was -4.8% (mean error 5.09 trees/tile),
the best of 0.20 to 0.50.

Test counting at conf 0.30: 39,182 true vs 29,002 predicted (bias -26.0%),
mean absolute error 4.67 trees per tile.

| True trees per tile | Tiles | True | Predicted | Bias | MAE |
|---|---|---|---|---|---|
| 0-5 | 2,050 | 4,293 | 4,543 | +5.8% | 1.53 |
| 6-15 | 1,249 | 12,123 | 10,207 | -15.8% | 4.72 |
| 16+ | 806 | 22,766 | 14,252 | -37.4% | 12.56 |

Findings and caveats:
- The model undercounts dense stands (-37% in tiles with 16+ trees), which hold
  58% of the test trees, so the overall bias is negative.
- The threshold tuned on validation (-4.8%) did not transfer to the test split
  (-26.0%); counting calibration is dataset dependent.
- Labels were made by non-expert annotators, and groups of crowns (`canopy`)
  were excluded, so some real trees count as false positives or misses.
- Image licenses in the metadata: CC-BY 4.0 for most images (3,979 of 4,169 in
  train, 423 of 439 in test); the rest are listed as unknown or have no license
  name. Neither the data nor the trained weights are redistributed here.

  ## Full-image check (OAM-TCD test split, tiled inference)

20 random test images (2048x2048 px, licence marked CC-BY 4.0), counted with SAHI
tiled inference (640 px tiles, 10% overlap, NMS iou 0.7) at conf 0.30, a threshold
fixed beforehand on validation tiles. True counts are the `tree` annotations per image.

| Measure | Value |
|---|---|
| True trees (20 images) | 1,415 |
| Predicted at conf 0.30 | 1,175 (bias -17.0%) |
| Mean absolute error per image | 30.0 trees (average image: 70.8 trees) |
| Images with at least 20 true trees (14) | mean abs. error about 39%, median about 44% |
| For information: conf 0.25 | 1,416 predicted (bias +0.1%), 27.6 trees/image |

Observations:
- Totals are close, but per-image counts are only roughly right: overcounts
  and undercounts cancel in the sum.
- Dense images are undercounted (e.g. 354 true vs 212 predicted, 252 vs 199).
- A few images are overcounted (6 true vs 69 predicted, 143 vs 226); possible
  causes are unlabelled trees or non-tree vegetation.
- Percentage errors on images with very few true trees are unstable and are
  not reported. The 0.25 row is shown only to illustrate threshold sensitivity;
  it was not used for the reported result.
- Only 20 images: an estimate, not a precise accuracy.

## Green cover: classical vegetation-index baseline vs OAM-TCD tree-cover masks

150 random OAM-TCD images (no training involved, so no leakage), scored at half
resolution. A mask pixel counts as tree cover if it is not black (individual
trees and closed canopy). Pure-black no-data padding is ignored.

| Variant | IoU | F1 | Cover MAE (pts) | Bias (pts) | Corr |
|---|---|---|---|---|---|
| ExG, Otsu, padding included | 0.342 | 0.510 | 27.4 | +14.6 | 0.17 |
| ExG, Otsu, padding ignored | 0.332 | 0.499 | 28.4 | +15.0 | 0.12 |
| ExGR, Otsu, padding ignored | 0.308 | 0.471 | 27.8 | +9.6 | 0.00 |
| ExG, fixed threshold 0.06 | 0.407 | 0.579 | 27.5 | +19.6 | 0.45 |
| ExG, fixed threshold 0.08 | 0.408 | 0.580 | 24.9 | +14.4 | 0.44 |
| ExG, fixed threshold 0.10 | 0.404 | 0.576 | 22.7 | +9.5 | 0.45 |

(True cover: median 17.3%, mean 27.0%.)

Findings:
- Per-image Otsu thresholding always splits an image into two groups, so its
  cover estimate hardly tracks true cover (correlation 0.0 to 0.17). A fixed
  ExG threshold is clearly better (correlation about 0.45).
- Ignoring the black no-data padding did not change the aggregate results.
- Even the best setting (ExG > 0.10) is weak: about 23 points of error per
  image. Green vegetation is not the same as trees (grass, crops, shrubs are
  green), and dormant or damaged trees are not green.
- The fixed threshold was chosen among four values on the same 150 images, so
  these figures are slightly optimistic.
  ## Tree cover: pretrained SegFormer-b0 vs classical ExG (OAM-TCD test split)

Model: `restor/tcd-segformer-mit-b0`, a pretrained model released by the OAM-TCD
authors (trained on the OAM-TCD training images; not trained by us). Evaluated
on 40 random images (2048x2048) from the held-out test split, scored against the
dataset's tree-cover masks (non-black = tree or canopy), no-data padding ignored.
Inference in 1024 px tiles on a Colab CPU: about 15 s per image for the whole
evaluation loop (the larger b5 variant took about 105 s per image).

| Method | IoU | Prec | Rec | F1 | Cover MAE (pts) | Bias (pts) | Corr |
|---|---|---|---|---|---|---|---|
| SegFormer-b0 (pretrained) | 0.840 | 0.904 | 0.923 | 0.913 | 2.3 | +0.8 | 0.99 |
| ExG, fixed threshold 0.10 | 0.481 | 0.606 | 0.700 | 0.650 | 20.5 | +4.6 | 0.50 |

(True cover in these images: median 29.9%, mean 34.9%.)

Caveats:
- Agreement with the annotators' masks is not independent ground truth; the
  masks were made by non-experts and the model was trained on the same labelling.
- The model is trained for 10 cm/px imagery; other resolutions are unreliable.
- Only 40 test images; figures are estimates.
- SegFormer is under NVIDIA's research license and the model was trained on
  CC BY-NC imagery; used here for academic purposes only. Citation: Veitch-
  Michaelis et al., "OAM-TCD: A globally diverse dataset of high-resolution tree
  cover maps", NeurIPS 2024 Datasets and Benchmarks.
- The ExG baseline scored higher here (IoU 0.48) than on the 150 random
  images (0.40) because the samples differ (this test sample has more tree
  cover); the two ExG results are not directly comparable.

  ## Single-image cross-dataset observation (anecdotal)

On one Roboflow test image (48 labelled trees, assumed 10 cm/px): the OAM-TCD
model found 7 trees at conf 0.30 and 27 at conf 0.10; the Roboflow-trained
model found 47 at conf 0.30. Resampling the image to a different assumed
resolution (20 and 30 cm/px) did not help (4 and 5 trees). Interpretation:
the OAM-TCD model's confidence scores do not transfer to this image source,
and it still misses about half of the trees. One image only; see the
cross-dataset table for the systematic comparison.

## Cross-dataset generalisation (YOLOv8s, test splits)

Each model was evaluated on its own test split and on the other dataset's test
split (Ultralytics val, max_det 1000).

| Trained on | Tested on | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Roboflow | Roboflow test | 0.897 | 0.817 | 0.872 | 0.395 |
| Roboflow | OAM-TCD test | 0.218 | 0.160 | 0.097 | 0.030 |
| OAM-TCD | Roboflow test | 0.303 | 0.134 | 0.125 | 0.038 |
| OAM-TCD | OAM-TCD test | 0.566 | 0.555 | 0.567 | 0.320 |

(The matching pairs differ slightly from the earlier runs, 0.872 vs 0.876 and
0.567 vs 0.568, because a newer Ultralytics version was installed.)

Findings:
- Neither model transfers: mAP50 falls by about 89% (Roboflow model) and 78%
  (OAM-TCD model) on the other dataset.
- Within-dataset scores therefore do not predict performance on imagery from
  another source. Claims are limited to OAM-TCD-style imagery (10 cm/px RGB).

Caveats:
- The datasets differ in imagery (source, resolution, season) and labelling
  conventions (box tightness, handling of touching trees); mAP at IoU 0.5 is
  sensitive to the latter. Counting can degrade less than mAP (on one Roboflow
  image the OAM-TCD model found 27 of 48 labelled trees at conf 0.10).
- The Roboflow images carry red marks on the labelled trees, which may help the
  Roboflow model on its own data and not transfer; this was not tested directly.
- The Roboflow test split contains only 9 distinct photos.
- Proposed remedy (not done): train on more varied data (full OAM-TCD plus other
  sources).