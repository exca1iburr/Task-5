"""Unit tests for image validation, size limits, EXIF orientation, and decoding."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from backend.config import AppConfig, load_config
from backend.utils.image_validation import (
    FileTooLargeError,
    InvalidImageError,
    UnsupportedMediaTypeError,
    decode_and_validate_image,
)


def _encode_pil_bytes(image: Image.Image, fmt: str, exif_bytes: bytes | None = None) -> bytes:
    buf = BytesIO()
    save_kwargs: dict = {}
    if exif_bytes is not None:
        save_kwargs["exif"] = exif_bytes
    image.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_decode_valid_jpeg_and_png() -> None:
    config = load_config()
    pil_img = Image.new("RGB", (320, 240), color=(40, 120, 200))

    jpg_bytes = _encode_pil_bytes(pil_img, "JPEG")
    decoded_jpg = decode_and_validate_image(
        jpg_bytes, config, filename="photo.jpg", content_type="image/jpeg"
    )
    assert decoded_jpg.image_format == "JPEG"
    assert decoded_jpg.width == 320
    assert decoded_jpg.height == 240
    assert decoded_jpg.image_bgr.shape == (240, 320, 3)

    png_bytes = _encode_pil_bytes(pil_img, "PNG")
    decoded_png = decode_and_validate_image(
        png_bytes, config, filename="photo.png", content_type="image/png"
    )
    assert decoded_png.image_format == "PNG"
    assert decoded_png.width == 320
    assert decoded_png.height == 240
    assert decoded_png.image_bgr.shape == (240, 320, 3)


def test_exif_orientation_transposes_image() -> None:
    config = load_config()
    # Create 400x200 image with EXIF Orientation=6 (90 deg CW -> 200x400 display)
    pil_img = Image.new("RGB", (400, 200), color=(180, 90, 45))
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag
    raw = _encode_pil_bytes(pil_img, "JPEG", exif_bytes=exif.tobytes())

    decoded = decode_and_validate_image(
        raw, config, filename="rotated.jpg", content_type="image/jpeg"
    )
    assert decoded.width == 200
    assert decoded.height == 400
    assert decoded.image_bgr.shape == (400, 200, 3)


def test_rejects_empty_and_corrupt_bytes() -> None:
    config = load_config()
    with pytest.raises(InvalidImageError):
        decode_and_validate_image(b"", config, filename="empty.jpg", content_type="image/jpeg")

    with pytest.raises(InvalidImageError):
        decode_and_validate_image(
            b"not-actually-an-image", config, filename="corrupt.jpg", content_type="image/jpeg"
        )


def test_rejects_unsupported_extension_mime_and_format() -> None:
    config = load_config()
    pil_img = Image.new("RGB", (100, 100), color=(10, 10, 10))
    gif_bytes = _encode_pil_bytes(pil_img, "GIF")

    with pytest.raises(UnsupportedMediaTypeError):
        decode_and_validate_image(
            gif_bytes, config, filename="anim.gif", content_type="image/gif"
        )

    # Disguised GIF with .jpg extension should still be rejected on actual format
    with pytest.raises(UnsupportedMediaTypeError):
        decode_and_validate_image(
            gif_bytes, config, filename="disguised.jpg", content_type="image/jpeg"
        )


def test_rejects_oversized_payload() -> None:
    base = load_config()
    small_limit_config = AppConfig(
        project_root=base.project_root,
        model_path=base.model_path,
        score_threshold=base.score_threshold,
        nms_threshold=base.nms_threshold,
        top_k=base.top_k,
        max_file_size_bytes=512,
        max_image_dimension=base.max_image_dimension,
        max_image_pixels=base.max_image_pixels,
        cors_origins=base.cors_origins,
    )
    pil_img = Image.new("RGB", (200, 200), color=(50, 150, 250))
    png_bytes = _encode_pil_bytes(pil_img, "PNG")
    assert len(png_bytes) > 512

    with pytest.raises(FileTooLargeError):
        decode_and_validate_image(
            png_bytes, small_limit_config, filename="large.png", content_type="image/png"
        )


def test_rejects_excessive_image_dimensions() -> None:
    base = load_config()
    dim_limit_config = AppConfig(
        project_root=base.project_root,
        model_path=base.model_path,
        score_threshold=base.score_threshold,
        nms_threshold=base.nms_threshold,
        top_k=base.top_k,
        max_file_size_bytes=base.max_file_size_bytes,
        max_image_dimension=100,
        max_image_pixels=10_000,
        cors_origins=base.cors_origins,
    )
    pil_img = Image.new("RGB", (150, 150), color=(0, 0, 0))
    png_bytes = _encode_pil_bytes(pil_img, "PNG")

    with pytest.raises(InvalidImageError):
        decode_and_validate_image(
            png_bytes, dim_limit_config, filename="wide.png", content_type="image/png"
        )
