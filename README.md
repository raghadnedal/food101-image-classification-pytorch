# Food-101 Classification with PyTorch

An end-to-end computer vision project that classifies food images across 101 categories. The work covers the full path from controlled transfer-learning experiments to detailed test-set evaluation and a containerized inference API. Training was developed iteratively: classifier-head training, progressive unfreezing, discriminative learning rates, mixed precision, augmentation, checkpointing, and scheduler experiments were evaluated rather than treating a pretrained network as a black box.

## Dataset and experiments

Food-101 contains 101,000 real-world images from 101 food classes. The repository uses 60,600 training, 15,150 validation, and 25,250 test images, with the test split reserved for final evaluation.

The notebooks compare three ImageNet-pretrained architectures:

| Model | Best validation Top-1 |
|---|---:|
| EfficientNet-B0 | 73.37% |
| EfficientNet-B2 | 72.12% |
| ConvNeXt-Tiny | **74.15%** |

ConvNeXt-Tiny was selected for the final system. Its training notebook progresses from head-only training to deeper fine-tuning and learning-rate scheduling; the deployment code then reconstructs the 101-class architecture and loads a standalone state dictionary.

## Final model and evaluation

On the held-out 25,250-image test set, ConvNeXt-Tiny achieved:

- **84.47% Top-1 accuracy** and **96.81% Top-5 accuracy**
- **84.43% macro F1-score**
- **0.5593 test loss**
- **2.97% Expected Calibration Error (ECE)**

Evaluation goes beyond aggregate accuracy. The project produces macro and weighted precision, recall, and F1; per-class metrics; a full confusion matrix; test-level predictions; the most common class confusions; high-confidence errors; and a reliability diagram for calibration analysis. These artifacts are generated in the final ConvNeXt notebook and summarized in `results/reports/final_evaluation_report.md`.

## Engineering and deployment

- **FastAPI:** `/health`, `/ready`, `/model-info`, and `/predict` endpoints with typed response schemas, startup model caching, Top-5 output, structured logging, and JPEG/PNG/WebP upload validation.
- **Testing:** Pytest coverage for preprocessing, model loading, prediction output, API metadata, readiness, and valid/invalid uploads.
- **Docker:** CPU-oriented Python 3.12 image that serves the API with Uvicorn.
- **Git LFS:** the deployment checkpoint is versioned through LFS rather than regular Git storage.
- **GitHub Actions:** CI is configured to run tests on pushes, pull requests, and manual dispatches after checking out LFS assets and installing the pinned environment.


## Live Demo

- **Web App:** https://food101-image-classification-pytorch-eqq9ztvuodbbpqnhil6qkh.streamlit.app
- **API Documentation:** https://food101-image-classification-pytorch.onrender.com/docs
- **API Health Check:** https://food101-image-classification-pytorch.onrender.com/health

## Deployment

The project is deployed using:

- **FastAPI** for the inference API
- **Docker** for containerization
- **Render** for hosting the backend
- **Streamlit Community Cloud** for hosting the frontend


## Project structure

```text
.
├── notebooks/          # EfficientNet and ConvNeXt experiments/evaluation
├── src/                # Model, inference, validation, schemas, and FastAPI app
├── tests/              # API and inference tests
├── models/deployment/  # ConvNeXt state dict and Food-101 class names
├── results/            # Evaluation metrics, predictions, figures, and report
├── .github/workflows/  # Continuous integration
└── Dockerfile
```

## Run locally

Python 3.12 is used by the project and CI. After cloning, retrieve the model checkpoint and install the dependencies:

```bash
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Interactive API documentation is available at `http://localhost:8000/docs`. To classify an image:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@path/to/food-image.jpg"
```

Run the test suite from the repository root:

```bash
python -m pytest -v
```

Or run the API in Docker:

```bash
docker build -t food101-api .
docker run --rm -p 8000:8000 food101-api
```

## Roadmap

- Add model explainability such as Grad-CAM.
- Add prediction monitoring and drift detection.
- Extend model versioning and publish a model card.
