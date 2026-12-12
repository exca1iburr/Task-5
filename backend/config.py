"""Application configuration loaded from environment variables with safe defaults."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _parse_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return ["http://localhost:5173", "http://127.0.0.1:5173"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration settings for the Flask app and detection services."""

    project_root: Path
    model_path: Path
    score_threshold: float
    nms_threshold: float
    top_k: int
    max_file_size_bytes: int
    max_image_dimension: int
    max_image_pixels: int
    cors_origins: list[str]
    allowed_extensions: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
    allowed_mime_types: frozenset[str] = frozenset(
        {"image/jpeg", "image/jpg", "image/png"}
    )
    allowed_pil_formats: frozenset[str] = frozenset({"JPEG", "PNG"})


def load_config() -> AppConfig:
    """Build AppConfig from environment variables."""
    model_env = os.getenv("YUNET_MODEL_PATH", "models/face_detection_yunet_2023mar.onnx")
    model_path = Path(model_env)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    max_mb = max(1, _parse_int("MAX_CONTENT_LENGTH_MB", 10))
    return AppConfig(
        project_root=PROJECT_ROOT,
        model_path=model_path,
        score_threshold=_parse_float("DETECTION_SCORE_THRESHOLD", 0.6),
        nms_threshold=_parse_float("DETECTION_NMS_THRESHOLD", 0.3),
        top_k=_parse_int("DETECTION_TOP_K", 5000),
        max_file_size_bytes=max_mb * 1024 * 1024,
        max_image_dimension=_parse_int("MAX_IMAGE_DIMENSION", 6000),
        max_image_pixels=_parse_int("MAX_IMAGE_PIXELS", 25_000_000),
        cors_origins=_parse_origins(os.getenv("CORS_ORIGINS")),
    )
