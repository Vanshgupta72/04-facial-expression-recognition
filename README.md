# Facial Expression Recognition

[![CI](https://github.com/Vanshgupta72/04-facial-expression-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/Vanshgupta72/04-facial-expression-recognition/actions/workflows/ci.yml)

A TensorFlow/Keras CNN project for classifying facial-expression image datasets.

> **Dataset note:** The uploaded ZIP did not include any image dataset. This project is prepared with a configurable pipeline, but actual model training and accuracy evaluation require your dataset.

## Features

- Train/validation/test directory support.
- Consistent class-to-index mapping across all three splits.
- JPEG, PNG, BMP and GIF decoding through TensorFlow.
- CNN with convolution, batch normalization, dropout and lightweight augmentation.
- Early stopping, learning-rate reduction and best-checkpoint saving.
- Held-out test evaluation with accuracy, classification report and confusion matrix.
- Single-image prediction CLI.

## Training and inference workflow

```mermaid
flowchart TD
    A[Train / validation / test image folders] --> B[Class folder and image validation]
    B --> C[Image decoding and preprocessing]
    C --> D[CNN training with augmentation]
    D --> E[Early stopping and learning-rate reduction]
    E --> F[Best checkpoint]
    F --> G[Held-out test evaluation]
    F --> H[Single-image prediction CLI]
```

The workflow requires a real dataset arranged by class folders. No dataset was included in the supplied project archive, so no trained accuracy or real-world performance is claimed.

## Requirements

- Python 3.10–3.12 recommended.
- TensorFlow 2.15–2.18 (CPU or a compatible GPU environment).
- Install the dependencies in `requirements.txt`.

## Dataset structure

Place the dataset under `data/`:

```text
data/
├── train/
│   ├── angry/
│   ├── happy/
│   ├── sad/
│   └── ...
├── val/
│   ├── angry/
│   ├── happy/
│   ├── sad/
│   └── ...
└── test/
    ├── angry/
    ├── happy/
    ├── sad/
    └── ...
```

Every split must contain exactly the same class subdirectories. Each class folder must contain supported image files. Class names are discovered from the training split in sorted order and reused for validation and test, preventing label-index mismatches.

## Setup

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train

From the project root:

```bash
python train.py --epochs 30 --batch-size 32
```

Or provide a different dataset directory:

```bash
python train.py --data-dir "D:/datasets/facial_expression" --epochs 30
```

The best model is saved to `models/facial_expression_model.keras`; class names are saved to `models/class_names.json`; test metrics and confusion matrix are saved under `reports/`.

## Predict one image

After training:

```bash
python predict.py --image "path/to/face.jpg"
```

## Run tests

The dataset-structure tests do not require TensorFlow to be installed:

```bash
python -m unittest discover -s tests -v
```

## Important limitations and responsible use

- No dataset was included in the upload, so model training, accuracy, and real-image inference have not been verified.
- A CNN trained from scratch may need substantial data and compute. Consider transfer learning (e.g. MobileNetV2/EfficientNet) for a stronger baseline.
- Facial-expression labels are subjective and culturally/contextually dependent. Model predictions must not be treated as proof of a person's actual emotional state, intent, personality, honesty or mental health.
- Do not use this project for consequential decisions, surveillance, hiring, discipline or other high-impact judgments.
- Use datasets with appropriate consent, provenance and redistribution permissions. Avoid identifying individuals or retaining face images unnecessarily.
