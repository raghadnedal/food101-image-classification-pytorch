from PIL import Image
import torch
from src.preprocessing import preprocess_image
from src.inference import predict
from src.config import DEVICE
from src.model import load_model


def test_preprocess_image_output() -> None:
    image = Image.new(
        mode="RGB",
        size=(500, 300),
        color="red"
    )
    batch_tensor = preprocess_image(image)

    assert isinstance(batch_tensor, torch.Tensor)
    assert batch_tensor.shape == (1, 3, 224, 224)
    assert batch_tensor.dtype == torch.float32
    assert batch_tensor.device.type == "cpu"


def test_predict_output() -> None:
    image = Image.open("p.png")
    result = predict(image)
    assert isinstance(result, dict)

    assert "predicted_class" in result
    assert "confidence" in result
    assert "top_k" in result

    assert isinstance(result["predicted_class"], str)
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["top_k"]) == 5


def test_model_loading() -> None:
    model = load_model()

    assert model.classifier[2].out_features == 101
    assert model.training is False
    assert next(model.parameters()).device.type == DEVICE.type
