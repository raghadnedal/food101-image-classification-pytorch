# Advanced Food-101 Image Classification with PyTorch

> **Work in Progress**

An end-to-end computer vision project for classifying food images into 101 categories using PyTorch.

The goal is not only to achieve high accuracy, but also to understand the complete image classification workflow, from data exploration and CNN fundamentals to evaluation, deployment, testing, and monitoring.

---

## Project Overview

This project uses the Food-101 dataset, which contains:

- 101 food classes
- Approximately 101,000 real-world images
- Different lighting conditions, backgrounds, angles, and image quality
- Some noisy or ambiguous samples

The final system will return:

- Predicted food class
- Top-3 or Top-5 predictions
- Confidence scores
- Low-confidence warning
- Inference time
- Model version

---

## Main Learning Objectives

- Understand image tensors in PyTorch
- Build a custom CNN from scratch
- Write training and validation loops
- Apply data augmentation
- Use transfer learning
- Perform progressive fine-tuning
- Use mixed-precision training
- Evaluate multi-class models
- Analyze model errors
- Apply Grad-CAM
- Study confidence and calibration
- Test out-of-distribution images
- Build a production-ready inference pipeline
- Deploy using Streamlit and FastAPI
- Add testing, logging, Docker, and monitoring

---

## Dataset Split

- Training set: 60,600 images
- Validation set: 15,150 images
- Test set: 25,250 images

The test set remains untouched during model development and tuning.

---

## Current Results

| Experiment | Validation Loss | Validation Top-1 Accuracy |
|---|---:|---:|
| Custom CNN Baseline | 3.0595 | 28.15% |
| EfficientNet-B0 Feature Extraction | 1.89 | 53.47% |
| EfficientNet-B0 Fine-Tuning | 1.6623 | 58.88% |
| EfficientNet-B0 Deeper Fine-Tuning | 0.9996 | **73.39%** |

---

## Best Model So Far

- Architecture: EfficientNet-B0
- Pretraining: ImageNet
- Training strategy: Progressive fine-tuning
- Trainable layers:
  - Final two feature blocks
  - Classification head
- Optimizer: AdamW
- Mixed precision: Enabled
- Best checkpoint epoch: 8
- Validation Top-1 Accuracy: 73.39%
- Validation Loss: 0.9996

The test set has not been evaluated yet.

---

## Training Strategy

The training workflow included:

1. Building a custom CNN baseline
2. Loading a pretrained EfficientNet-B0
3. Training the classifier only
4. Fine-tuning the final feature block
5. Fine-tuning the final two feature blocks
6. Using different learning rates for different parameter groups
7. Evaluating on the validation set after every epoch
8. Saving best and latest checkpoints

---

## Image Preprocessing

Training transformations include:

- Random resized crop
- Random horizontal flip
- Conversion to tensor
- ImageNet normalization

Validation preprocessing is deterministic and does not use random augmentation.

---

## Detailed Evaluation Plan

The next evaluation stage will include:

- Top-1 Accuracy
- Top-3 Accuracy
- Top-5 Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Classification report
- Confusion matrix
- Per-class performance
- Most confused classes
- Confidence analysis
- Inference time
- Model size
- Number of parameters

---

## Error Analysis

The project will analyze:

- Incorrect predictions
- High-confidence mistakes
- Low-confidence predictions
- Similar food classes
- Poor-quality images
- Multiple dishes in one image
- Ambiguous labels
- Background bias

Each analyzed example will display:

- True class
- Predicted class
- Confidence
- Top-3 predictions

---

## Explainability and Calibration

Planned analysis includes:

- Grad-CAM
- Reliability diagram
- Expected Calibration Error
- Temperature scaling
- Confidence thresholds
- Entropy-based rejection
- Low-confidence warnings

---

## Planned Improvements

Possible future experiments:

- EfficientNet-B2
- Label smoothing
- Learning-rate scheduling
- Stronger realistic augmentation
- Deeper progressive fine-tuning
- ConvNeXt-Tiny comparison

Only one major experimental factor will be changed at a time whenever possible.

---

## Planned Deployment

### Streamlit

The application will support:

- Image upload
- Image preview
- Top prediction
- Confidence score
- Top-3 predictions
- Low-confidence warning
- Inference time
- Model version
- Optional Grad-CAM

### FastAPI

Planned endpoints:


GET /health
GET /model-info
POST /predict


## Production Roadmap

Planned production features:

- Inference pipeline
- Streamlit application
- FastAPI
- SQL prediction logging
- Docker
- Pytest
- Structured logging
- Error handling
- Model versioning
- Monitoring basics
- Drift detection
- Model card

---

## Current Repository Structure

```text
food101-image-classification-pytorch/
│
├── food101_classification_pytorch_new.ipynb
├── .gitignore
└── README.md
```


## Author
Developed as an advanced learning and portfolio project focused on computer vision, deep learning, and production-oriented machine learning engineering.

```bash