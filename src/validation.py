from io import BytesIO

from PIL import Image, UnidentifiedImageError

from src.config import MAX_FILE_SIZE_MB, MAX_FILE_SIZE_BYTES


ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


def validate_and_open_image(file_bytes: bytes) -> Image.Image:

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        image = Image.open(BytesIO(file_bytes))
        image.load()
    except UnidentifiedImageError as error:
        raise ValueError("The uploaded file is not a valid image.") from error

    if image.format not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image format: {image.format}"
        )
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            "The uploaded file size exceeds the maximum allowed size.")

    return image.convert("RGB")
