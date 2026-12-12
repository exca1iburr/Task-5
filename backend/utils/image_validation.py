"""Validate and decode uploaded images into OpenCV BGR arrays."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import AppConfig


class ImageValidationError(Exception):
    """Base error for invalid or unsupported image uploads."""

    status_code: int = 400


class InvalidImageError(ImageValidationError):
    """Raised when the upload is missing, empty, corrupt, or oversized in pixels."""

    status_code: int = 400


class FileTooLargeError(ImageValidationError):
    """Raised when the uploaded byte payload exceeds the configured limit."""

    status_code: int = 413


class UnsupportedMediaTypeError(ImageValidationError):
    """Raised when the upload extension, MIME type, or format is not JPG/JPEG/PNG."""

    status_code: int = 415


@dataclass(frozen=True)
class DecodedImage:
    """Validated image decoded into BGR format alongside its canonical format."""

    image_bgr: np.ndarray
    image_format: str
    width: int
    height: int


def validate_upload_metadata(
    filename: str | None,
    content_type: str | None,
    config: AppConfig,
) -> None:
    """Check filename extension and HTTP Content-Type before reading/decoding."""
    if not filename or not filename.strip():
        raise InvalidImageError("No image file was provided.")

    ext = Path(filename).suffix.lower()
    if ext not in config.allowed_extensions:
        raise UnsupportedMediaTypeError(
            "Unsupported file type. Please upload a JPG, JPEG, or PNG image."
        )

    if content_type:
        normalized_mime = content_type.split(";")[0].strip().lower()
        if (
            normalized_mime
            and normalized_mime != "application/octet-stream"
            and normalized_mime not in config.allowed_mime_types
        ):
            raise UnsupportedMediaTypeError(
                "Unsupported media type. Only JPG, JPEG, and PNG images are accepted."
            )


def decode_and_validate_image(
    raw_bytes: bytes,
    config: AppConfig,
    filename: str | None = None,
    content_type: str | None = None,
) -> DecodedImage:
    """Validate file size, format, dimensions, EXIF orientation, and decode to BGR."""
    if filename is not None or content_type is not None:
        validate_upload_metadata(filename, content_type, config)

    if not raw_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    if len(raw_bytes) > config.max_file_size_bytes:
        max_mb = config.max_file_size_bytes // (1024 * 1024)
        raise FileTooLargeError(
            f"Image exceeds the maximum allowed size of {max_mb} MB."
        )

    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = config.max_image_pixels
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            image_format = (img.format or "").upper()
            if image_format not in config.allowed_pil_formats:
                raise UnsupportedMediaTypeError(
                    "Unsupported image format. Only JPG, JPEG, and PNG images are accepted."
                )

            width, height = img.size
            if width <= 0 or height <= 0:
                raise InvalidImageError("Image has invalid dimensions.")

            if width > config.max_image_dimension or height > config.max_image_dimension:
                raise InvalidImageError(
                    f"Image dimensions ({width}x{height}) exceed the maximum allowed "
                    f"{config.max_image_dimension}px per side."
                )

            if width * height > config.max_image_pixels:
                raise InvalidImageError(
                    "Image resolution exceeds the maximum allowed pixel count."
                )

            transposed = ImageOps.exif_transpose(img)
            rgb_image = transposed.convert("RGB")
            rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise InvalidImageError(
            "Image resolution exceeds the maximum allowed pixel limit."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "Unable to decode image. The file may be corrupted or not a valid image."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels

    bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    decoded_height, decoded_width = bgr_image.shape[:2]
    return DecodedImage(
        image_bgr=bgr_image,
        image_format=image_format,
        width=decoded_width,
        height=decoded_height,
    )
