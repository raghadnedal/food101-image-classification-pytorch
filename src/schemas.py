from pydantic import BaseModel


class HealthResponse(BaseModel):

    status: str


class ModelInfoResponse(BaseModel):
    model_name: str
    num_classes: int
    input_size: int
    top_k: int
    device: str


class PredictionItem(BaseModel):
    class_name: str
    confidence: float


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    top_k: list[PredictionItem]


class ReadinessResponse(BaseModel):
    status: str
    model_loaded: bool
