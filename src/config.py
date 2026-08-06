from pathlib import Path
import torch
from dotenv import load_dotenv
import os
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "deployment"
    / "convnext_tiny_state_dict.pth"
)

CLASS_NAMES_PATH = (
    PROJECT_ROOT
    / "models"
    / "deployment"
    / "class_names.json"
)
NUM_CLASSES = 101
IMAGE_RESIZE_SIZE = 256
IMAGE_CROP_SIZE = 224
TOP_K = 5


NORMALIZATION_MEAN = [0.485, 0.456, 0.406]
NORMALIZATION_STD = [0.229, 0.224, 0.225]

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

MAX_FILE_SIZE_MB = int(
    os.getenv("MAX_FILE_SIZE_MB", "10")
)
MAX_FILE_SIZE_BYTES = (
    MAX_FILE_SIZE_MB
    * 1024
    * 1024
)
