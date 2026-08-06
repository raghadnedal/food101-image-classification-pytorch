import json
import torch
import torch.nn as nn
from src.config import CLASS_NAMES_PATH, DEVICE, TOP_K
from src.model import load_model
from functools import lru_cache
import logging
from src.preprocessing import preprocess_image
from PIL import Image
from time import perf_counter

logger = logging.getLogger(__name__)


def load_class_names() -> list[str]:
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        class_names = json.load(file)
    return class_names


@lru_cache(maxsize=1)
def load_inference_assets() -> tuple[nn.Module, list[str]]:
    model = load_model()
    class_names = load_class_names()
    return model, class_names


def predict(image: Image.Image) -> dict:
    logger.info(
        "Starting image prediction"
    )
    start_time = perf_counter()

    model, class_names = load_inference_assets()

    batch_tensor = preprocess_image(image)
    batch_tensor = batch_tensor.to(DEVICE)

    with torch.inference_mode():
        logits = model(batch_tensor)
        probabilities = torch.softmax(logits, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=TOP_K,
            dim=1,
        )
    top_probabilities = top_probabilities[0].cpu().tolist()
    top_indices = top_indices[0].cpu().tolist()
    top_predictions = [
        {
            "class_name": class_names[index],
            "confidence": probability,
        }
        for probability, index in zip(
            top_probabilities,
            top_indices
        )
    ]
    inference_time = perf_counter() - start_time
    logger.info("prediction completed. Class: %s | Confidence: %.4f | Time: %.3f seconds",
                top_predictions[0]["class_name"],
                top_predictions[0]["confidence"],
                inference_time, )

    return {
        "predicted_class": top_predictions[0]["class_name"],
        "confidence": top_predictions[0]["confidence"],
        "top_k": top_predictions,
    }
