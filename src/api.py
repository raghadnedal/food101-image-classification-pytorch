from fastapi import FastAPI, File, HTTPException, UploadFile

from src.config import (DEVICE,
                        NUM_CLASSES,
                        IMAGE_CROP_SIZE,
                        TOP_K)

from src.schemas import (HealthResponse, ModelInfoResponse,
                         PredictionResponse, ReadinessResponse)

from src.inference import predict, load_inference_assets
from src.validation import validate_and_open_image
from src.logging_config import configure_logging
import logging
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)
configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting application and loading model.")

    load_inference_assets()

    logger.info("Application startup completed.")

    yield

    logger.info("Application shutdown completed.")


app = FastAPI(
    title="Food-101 Classification API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
)
def model_info() -> ModelInfoResponse:

    return ModelInfoResponse(
        model_name="ConvNeXt-Tiny",
        num_classes=NUM_CLASSES,
        input_size=IMAGE_CROP_SIZE,
        top_k=TOP_K,
        device=str(DEVICE),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {
            "description": "Invalid image upload",
        },
        500: {
            "description": "Internal prediction error",
        },
    },
)
async def predict_image(
    file: UploadFile = File(...),
) -> PredictionResponse:

    try:
        file_bytes = await file.read()
        image = validate_and_open_image(file_bytes)
        result = predict(image)

        return PredictionResponse(**result)

    except ValueError as error:
        logger.warning(
            "Invalid prediction request: %s ",
            error,
        )
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error
    except Exception as error:
        logger.exception(
            "Unexpected error during prediction."
        )
        raise HTTPException(
            status_code=500,
            detail="An Internal error occurred during prediction.",
        )


@app.get(
    "/ready",
    response_model=ReadinessResponse,
)
def readiness_check() -> ReadinessResponse:
    load_inference_assets()
    return ReadinessResponse(
        status="ready",
        model_loaded=True,
    )
