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

## Architecture

```
Input (224x224x3)
   -> Conv2D(32, 3x3, relu) -> MaxPool(2x2)
   -> Conv2D(64, 3x3, relu) -> MaxPool(2x2)
   -> Flatten
   -> Dense(128, activation='relu')
   -> Dropout(0.5)
   -> Dense(24, activation='softmax')
```

- **Loss:** Categorical cross-entropy
- **Optimizer:** Adam
- **Metric:** Accuracy
- **Epochs:** 5, batch size 32, with an internal `validation_split=0.2`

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

## Usage

1. Organize your face dataset as described above (one folder per person).
2. Update `data_path` in the notebook to point to your dataset location:
   ```python
   data_path = "path/to/your/Dataset"
   ```
3. Run the notebook top to bottom:
   ```bash
   jupyter notebook face_recognition.ipynb
   ```

## Results

Reports test loss/accuracy after 5 epochs, plus a qualitative visualization
comparing true vs. predicted identity labels on 30 test samples.

## Known limitations

- Dataset path is hardcoded to a local machine path (`/Users/Downloads/...`)
  — needs to be parameterized for portability
- Only 5 training epochs — likely underfit given a from-scratch CNN on a
  small, 24-class dataset
- No data augmentation, despite a small dataset size where it would help
  generalization significantly
- `y_adjusted = np.argmax(y, axis=1) - 1` before re-encoding is a slightly
  unusual relabeling step — worth double-checking label alignment if
  reusing this code with a different dataset
- No face detection/alignment step — assumes each image is already a
  cropped, front-facing face

## Tech stack

Python, TensorFlow, Keras, OpenCV, Scikit-learn, NumPy, Matplotlib
