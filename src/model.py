import torch
import torch.nn as nn
from torchvision.models import convnext_tiny

from src.config import DEVICE, MODEL_PATH, NUM_CLASSES
import logging

logger = logging.getLogger(__name__)


def build_model() -> nn.Module:
    """Build ConvNeXt-Tiny for Food-101 classification."""

    model = convnext_tiny(weights=None)

    model.classifier[2] = nn.Linear(
        in_features=model.classifier[2].in_features,
        out_features=NUM_CLASSES,
    )

    return model


def load_model() -> nn.Module:
    logger.info(
        "Loading ConvNeXt_Tiny model from %s",
        MODEL_PATH
    )

    model = build_model()

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    logger.info(
        "Model loaded successfully on device: %s",
        DEVICE,
    )

    return model
