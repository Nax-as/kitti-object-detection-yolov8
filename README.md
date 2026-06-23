# Tesla Autopilot Clone: Object Detection

## Project Overview

This project implements a road object detection system trained on the KITTI dataset, simulating the perception layer of an autonomous driving system like Tesla Autopilot. The model detects and classifies vehicles, pedestrians, cyclists, and other road objects from dashcam-style images, enhancing the kind of real-time scene understanding required for safe autonomous driving.

**Approach:** A YOLOv8n (You Only Look Once, nano variant) object detection model was trained from pretrained weights on the KITTI 2D object detection dataset. YOLOv8 was selected for its strong accuracy-to-speed tradeoff, making it suitable for real-time inference scenarios relevant to autonomous driving.

## Dataset Details

- **Source:** KITTI Object Detection Benchmark (`klemenko/kitti-dataset` on Kaggle)
- **Size:** 7,481 labeled training images
- **Classes (8):** Car, Pedestrian, Van, Cyclist, Truck, Misc, Tram, Person_sitting
- **Train/Validation split:** 90% / 10% (6,732 train / 749 validation images)

### Preprocessing Steps

1. KITTI's native label format (`type truncated occluded alpha left top right bottom h w l x y z rotation_y`) was converted to YOLO format (`class_id x_center y_center width height`, normalized 0–1).
2. `DontCare` annotations were excluded.
3. Images and labels were split into `train/` and `valid/` directories with a 90/10 split.
4. A `kitti.yaml` config file was generated to define class names and dataset paths for YOLO training.

## Model Implementation

- **Model:** YOLOv8n (nano), initialized from pretrained COCO weights (`yolov8n.pt`)
- **Framework:** Ultralytics YOLO
- **Training configuration:**
  - Epochs: 30
  - Image size: 640x640
  - Patience (early stopping): 5
  - Mixup augmentation: 0.1
  - Hardware: Tesla T4 GPU

## Results and Insights

### Overall Performance (Validation Set)

| Metric | Score |
|---|---|
| mAP50 | 0.833 |
| mAP50-95 | 0.589 |
| Precision | 0.817 |
| Recall | 0.776 |

### Per-Class Performance

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Car | 678 | 3040 | 0.870 | 0.911 | 0.953 | 0.744 |
| Pedestrian | 179 | 441 | 0.813 | 0.687 | 0.770 | 0.434 |
| Van | 223 | 296 | 0.871 | 0.855 | 0.920 | 0.697 |
| Cyclist | 124 | 174 | 0.819 | 0.776 | 0.825 | 0.524 |
| Truck | 102 | 104 | 0.947 | 0.923 | 0.960 | 0.767 |
| Misc | 75 | 91 | 0.855 | 0.758 | 0.827 | 0.551 |
| Tram | 29 | 56 | 0.831 | 0.857 | 0.908 | 0.659 |
| Person_sitting | 12 | 25 | 0.530 | 0.440 | 0.506 | 0.334 |

### Sample Detections

The model was tested on random validation images, producing accurate bounding boxes with confidence scores across varied scenes (highways, urban streets, parking areas). See `outputs/sample_predictions/` for annotated examples.

### Training Curves & Confusion Matrix

See `outputs/results.png` for training/validation loss and metric curves over 30 epochs, and `outputs/confusion_matrix.png` for the full classification breakdown.

## Challenges Faced

- **Class imbalance:** Rare classes such as `Person_sitting` (only 25 validation instances) and `Misc` significantly underperform compared to high-frequency classes like `Car` and `Truck`, due to limited training examples.
- **Small/occluded objects:** Distant or partially occluded vehicles and pedestrians are harder to detect reliably, a common challenge in dense urban driving scenes.
- **Domain limitations:** KITTI is captured primarily in daytime, clear-weather conditions in Germany — performance on night, rain, or fog conditions is untested and likely weaker.

## Potential Improvements

- Increase training epochs and/or use a larger model variant (YOLOv8s/m) for higher accuracy at the cost of inference speed.
- Apply targeted oversampling or class-weighted loss to improve rare-class performance.
- Incorporate object tracking (e.g., ByteTrack/BoT-SORT) across video frames to simulate persistent object identity, closer to real Autopilot perception.
- Test on out-of-distribution dashcam footage (night, rain) to evaluate real-world generalization.
- Explore multi-sensor fusion (camera + LiDAR) for more robust 3D understanding, beyond 2D bounding boxes.

## Installation & How to Run

### Requirements

```
ultralytics
torch
numpy
pandas
matplotlib
pillow
scikit-learn
tqdm
```

Install with:
```bash
pip install -r requirements.txt
```

### Running Inference with the Trained Model

```python
from ultralytics import YOLO

# Load the trained model
model = YOLO('weights/best.pt')

# Run inference on an image
results = model.predict('path/to/your/image.png', save=True, conf=0.4)

# Run inference on a folder of images
results = model.predict('path/to/image/folder/', save=True, conf=0.4)
```

### Re-training from Scratch

See `notebook.ipynb` for the full pipeline: dataset loading, KITTI-to-YOLO label conversion, train/validation split, YAML config generation, training, validation, and prediction visualization.

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(
    data='kitti.yaml',
    epochs=30,
    patience=5,
    mixup=0.1,
    imgsz=640,
    device=0
)
```

## Project Structure

```
kitti-object-detection/
├── README.md
├── notebook.ipynb
├── requirements.txt
├── kitti.yaml
├── classes.json
├── weights/
│   └── best.pt
└── outputs/
    ├── results.png
    ├── confusion_matrix.png
    └── sample_predictions/
        ├── prediction_1.jpg
        ├── prediction_2.jpg
        └── ...
```
