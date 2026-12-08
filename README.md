# Tree Counter 🌳

A deep-learning-based system for **tree detection, tree counting, and green-cover estimation** using aerial and satellite imagery. This project is being developed as part of our final-year capstone project.

## Project Overview

Tree Counter aims to analyse aerial images and extract useful information about trees and vegetation. The project currently focuses on two major computer-vision tasks:

1. **Individual Tree Detection:** Detecting and counting individual trees using YOLOv8.
2. **Green Cover Estimation:** Identifying tree-covered regions using semantic segmentation.

## Current Project Status

**Completed and evaluated**

- Dataset preparation and validation for individual tree detection.
- YOLOv8s model training and evaluation.
- Full-image tree detection using SAHI.
- Classical vegetation-index-based green-cover estimation.
- SegFormer-based tree-cover segmentation evaluation.

The project is being developed in stages. The current work focuses on the machine-learning and image-analysis components.

---

## 1. Tree Detection and Counting

### Dataset Preparation

We initially explored a Roboflow tree-detection dataset and later moved to the **OpenAerialMap Tree Crown Dataset (OAM-TCD)** for further experiments.

For the OAM-TCD dataset:

- Selected 800 training images from the available training data.
- Used individual `tree` annotations and excluded grouped `canopy` annotations.
- Divided large images into overlapping 640 × 640 tiles.
- Separated survey IDs between training and validation splits to reduce data leakage.
- Validated annotation files, bounding boxes, class IDs, and image dimensions.

### Prepared Dataset

| Split | Image Tiles | Annotations |
|---|---:|---:|
| Training | 7,040 | 65,581 |
| Validation | 1,026 | 11,377 |
| Testing | 4,105 | 39,182 |
| **Total** | **12,171** | **116,140** |

### Model Training

We trained a **YOLOv8s** object-detection model using Google Colab with a Tesla T4 GPU.

| Parameter | Value |
|---|---|
| Model | YOLOv8s |
| Initial weights | Pretrained YOLOv8s |
| Image size | 640 |
| Batch size | 16 |
| Maximum epochs | 40 |
| Maximum detections | 1,000 |
| Early stopping | Enabled |

### Detection Results

| Metric | Validation | Test |
|---|---:|---:|
| Precision | 0.581 | 0.566 |
| Recall | 0.605 | 0.555 |
| mAP50 | 0.601 | 0.568 |
| mAP50-95 | 0.332 | 0.319 |

### Full-Image Detection Using SAHI

We also evaluated the detector on 20 randomly selected full-sized test images (2048 × 2048).

Configuration:

- Tile size: 640 × 640
- Overlap: 10%
- NMS IoU: 0.7
- Confidence threshold: 0.30

| Evaluation | Result |
|---|---:|
| Total actual trees | 1,415 |
| Total predicted trees | 1,175 |
| Overall count difference | Approximately -17% |
| Mean absolute error per image | 30 trees |

The experiment showed that the detector tends to undercount trees, particularly in dense vegetation regions.

---

## 2. Green Cover Estimation

The second component focuses on estimating the percentage of an aerial image covered by tree canopy.

### Classical Image Processing Approach

We implemented a baseline using Python, OpenCV, and NumPy.

The vegetation indices explored were:

- **ExG (Excess Green)**
- **ExGR (Excess Green minus Red)**
- **VARI (Visible Atmospherically Resistant Index)**

The implementation also includes:

- Otsu thresholding and fixed thresholds.
- Morphological opening and closing.
- Binary mask generation.
- Green-cover overlays.
- Handling of black no-data padding.

The classical methods were evaluated on 150 randomly selected images against the available OAM-TCD tree-cover masks.

The fixed ExG threshold of 0.10 produced the lowest cover-estimation MAE among the tested classical methods, but the results showed limitations in distinguishing tree canopy from other vegetation.

### SegFormer-Based Tree-Cover Segmentation

To evaluate a more advanced approach, we used the pretrained **`restor/tcd-segformer-mit-b0`** model associated with the OAM-TCD work.

This model was evaluated on 40 randomly selected held-out test images.

Configuration:

- Model: SegFormer (MiT-B0)
- Inference tile size: 1024 pixels
- Reference: OAM-TCD tree-cover masks
- No-data padding excluded from evaluation.

### Segmentation Results

| Metric | SegFormer | ExG Fixed 0.10 |
|---|---:|---:|
| IoU | 0.840 | 0.481 |
| Precision | 0.904 | 0.606 |
| Recall | 0.923 | 0.700 |
| F1-score | 0.913 | 0.650 |
| Cover MAE | 2.3 | 20.5 |
| Bias | +0.8 | +4.6 |
| Correlation | 0.99 | 0.50 |

*The comparison above uses the same 40-image sample.*

The SegFormer model showed substantially better agreement with the reference tree-cover masks than the classical ExG approach in this evaluation.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 | Individual tree detection |
| SAHI | Sliced inference on large aerial images |
| SegFormer | Tree-cover segmentation |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Google Colab | Model training and experimentation |
| OAM-TCD | Aerial imagery and annotations |

## 4. Current Limitations

- The YOLOv8 detector can undercount trees in dense vegetation.
- Overlapping tree crowns make individual tree detection difficult.
- Classical vegetation indices may classify grass, shrubs, and crops as tree cover.
- SegFormer evaluation has so far been conducted on a limited sample of 40 images.
- Reference masks are dataset annotations and are not independent expert ground truth.
- Segmentation performance may vary with image resolution and image conditions.

## 5. Project Repository

Repository: [Tree Counter](https://github.com/sabeena0/tree-counter)

The repository contains the project implementation and supporting work. Model weights and experimental resources are maintained separately where applicable.

## 6. Acknowledgements

We acknowledge the authors and contributors of:

- OpenAerialMap Tree Crown Dataset (OAM-TCD).
- Ultralytics YOLOv8.
- SAHI (Slicing Aided Hyper Inference).
- The pretrained OAM-TCD SegFormer tree-cover segmentation model.

The pretrained segmentation model and associated datasets are subject to their respective licensing conditions. Please refer to their original sources before redistribution or commercial use.

---

**Project:** Tree Counter  
**Type:** Final-Year Capstone Project  
**Focus:** Deep Learning | Computer Vision | Tree Detection | Green Cover Estimation

## Planned components
- Tree detection and counting (YOLOv8)
- Green cover estimation
- Web application
