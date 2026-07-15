# Face Recognition for Multi-Class Identity Classification

A CNN-based face recognition pipeline that classifies facial images across
24 identity classes from a custom-collected dataset, covering image
preprocessing, model training, and prediction visualization.

## Overview

- **Dataset:** Custom-collected face image dataset (one folder per person,
  `.jpg` images), organized as:
  ```
  Dataset/
  └── <Person Name>/
      ├── img_001.jpg
      ├── img_002.jpg
      └── ...
  ```
- **Classes:** 24 individuals
- **Task:** Multi-class facial identity classification
- **Image size:** resized to 224×224 RGB

## Pipeline

1. `load_and_preprocess_data()` walks the dataset directory, one
   subdirectory per identity:
   - Reads each `.jpg`, converts BGR → RGB, resizes to 224×224, normalizes
     to `[0, 1]`
   - Builds a `labels_dict` mapping person name → integer class index
2. One-hot encodes labels to 24 classes
3. Splits data into train/test (80/20, stratified by class)
4. Visualizes a few sample images with their labels
5. Builds and compiles the CNN described above
6. Trains for 5 epochs with a 20% internal validation split
7. Evaluates on the held-out test set (loss + accuracy)
8. Generates predictions and visualizes true vs. predicted labels for 30
   test samples

## Setup

```bash
pip install tensorflow keras opencv-python numpy scikit-learn matplotlib
```
