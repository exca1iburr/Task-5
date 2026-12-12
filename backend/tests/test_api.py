"""API integration tests for the Flask face detection endpoints."""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
from PIL import Image

from backend.app import create_app
from backend.config import AppConfig, load_config
from backend.services.face_detector import BaseFaceDetector, DetectionResult, DetectorError


class _FailingDetector(BaseFaceDetector):
    model_name = "FailingMock"

    def detect(self, image_bgr: np.ndarray, score_threshold: float | None = None) -> DetectionResult:
        raise DetectorError("simulated internal path C:\\secret\\model.onnx")


def _png_bytes(width: int = 200, height: int = 200) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(25, 45, 70)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint() -> None:
    app = create_app()
    client = app.test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_detect_missing_image_returns_400() -> None:
    app = create_app()
    client = app.test_client()
    response = client.post("/api/detect", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_detect_unsupported_media_type_returns_415() -> None:
    app = create_app()
    client = app.test_client()

    response = client.post(
        "/api/detect",
        data={"image": (BytesIO(b"hello"), "notes.txt", "text/plain")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 415
    assert "error" in response.get_json()


def test_detect_corrupt_image_returns_400() -> None:
    app = create_app()
    client = app.test_client()

    response = client.post(
        "/api/detect",
        data={"image": (BytesIO(b"corrupt-jpeg-payload"), "bad.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_detect_oversized_file_returns_413() -> None:
    base = load_config()
    tiny_config = AppConfig(
        project_root=base.project_root,
        model_path=base.model_path,
        score_threshold=base.score_threshold,
        nms_threshold=base.nms_threshold,
        top_k=base.top_k,
        max_file_size_bytes=256,
        max_image_dimension=base.max_image_dimension,
        max_image_pixels=base.max_image_pixels,
        cors_origins=base.cors_origins,
    )
    app = create_app(config=tiny_config)
    client = app.test_client()

    response = client.post(
        "/api/detect",
        data={"image": (BytesIO(_png_bytes(300, 300)), "big.png", "image/png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    assert "error" in response.get_json()


def test_detect_blank_image_returns_zero_faces() -> None:
    app = create_app()
    client = app.test_client()

    response = client.post(
        "/api/detect",
        data={"image": (BytesIO(_png_bytes(320, 240)), "blank.png", "image/png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["face_count"] == 0
    assert body["detections"] == []
    assert body["image_width"] == 320
    assert body["image_height"] == 240
    assert body["image_mime_type"] == "image/png"
    assert isinstance(body["annotated_image"], str)
    assert len(base64.b64decode(body["annotated_image"])) > 100


def test_detect_sample_group_image_returns_four_faces() -> None:
    config = load_config()
    sample_path = config.project_root / "samples" / "sample_group.jpg"
    app = create_app(config=config)
    client = app.test_client()

    with sample_path.open("rb") as fh:
        response = client.post(
            "/api/detect",
            data={"image": (fh, "sample_group.jpg", "image/jpeg")},
            content_type="multipart/form-data",
        )

    assert response.status_code == 200
    body = response.get_json()
    assert body["face_count"] == 4
    assert len(body["detections"]) == 4
    assert body["image_width"] == 1280
    assert body["image_height"] == 1024
    assert body["image_mime_type"] == "image/jpeg"
    assert body["processing_time_ms"] >= 1
    assert len(base64.b64decode(body["annotated_image"])) > 1000


def test_detect_without_annotation_omits_annotated_image() -> None:
    config = load_config()
    sample_path = config.project_root / "samples" / "sample_group.jpg"
    app = create_app(config=config)
    client = app.test_client()

    with sample_path.open("rb") as fh:
        response = client.post(
            "/api/detect",
            data={"image": (fh, "sample_group.jpg", "image/jpeg"), "annotate": "false"},
            content_type="multipart/form-data",
        )

    assert response.status_code == 200
    body = response.get_json()
    assert body["face_count"] == 4
    assert "annotated_image" not in body


def test_internal_detector_error_does_not_leak_paths_or_tracebacks() -> None:
    app = create_app(detector=_FailingDetector())
    client = app.test_client()

    response = client.post(
        "/api/detect",
        data={"image": (BytesIO(_png_bytes()), "test.png", "image/png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 500
    body = response.get_json()
    assert "error" in body
    assert "C:\\" not in body["error"]
    assert "Traceback" not in body["error"]
