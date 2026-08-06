from torchvision import transforms
import torch
from PIL import Image
from src.config import (
    IMAGE_RESIZE_SIZE,
    IMAGE_CROP_SIZE,
    TOP_K,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,)


def build_inference_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(IMAGE_RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_CROP_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=NORMALIZATION_MEAN,
            std=NORMALIZATION_STD,
        ),
    ])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB")
    transform = build_inference_transform()
    image_tensor = transform(image)
    batch_tensor = image_tensor.unsqueeze(0)

    return batch_tensor
