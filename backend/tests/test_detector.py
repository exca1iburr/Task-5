"""Unit tests for the YuNet face detection and image annotation services."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.config import load_config
from backend.services.face_detector import (
    DetectorError,
    ModelLoadError,
    YuNetFaceDetector,
    clamp_bounding_box,
)
from backend.services.image_annotation import annotate_faces, encode_annotated_image


def test_missing_model_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        YuNetFaceDetector(model_path=tmp_path / "does_not_exist.onnx")


def test_clamp_bounding_box_stays_within_bounds() -> None:
    x, y, w, h = clamp_bounding_box(-15.4, -10.2, 100.0, 90.0, 80, 60)
    assert x == 0
    assert y == 0
    assert w == 80
    assert h == 60

    x2, y2, w2, h2 = clamp_bounding_box(50.2, 40.4, 100.0, 100.0, 80, 60)
    assert x2 == 50
    assert y2 == 40
    assert x2 + w2 <= 80
    assert y2 + h2 <= 60


def test_detector_handles_blank_image_with_zero_faces() -> None:
    config = load_config()
    detector = YuNetFaceDetector(model_path=config.model_path)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    result = detector.detect(blank)
    assert result.face_count == 0
    assert result.detections == []
    assert result.image_width == 640
    assert result.image_height == 480
    assert result.processing_time_ms >= 1


def test_detector_rejects_invalid_array_shape() -> None:
    config = load_config()
    detector = YuNetFaceDetector(model_path=config.model_path)
    grayscale = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(DetectorError):
        detector.detect(grayscale)


def test_detector_detects_faces_in_sample_group_image() -> None:
    config = load_config()
    sample_path = config.project_root / "samples" / "sample_group.jpg"
    assert sample_path.is_file()

    image_bgr = cv2.imread(str(sample_path))
    assert image_bgr is not None

    detector = YuNetFaceDetector(
        model_path=config.model_path,
        score_threshold=config.score_threshold,
        nms_threshold=config.nms_threshold,
        top_k=config.top_k,
    )
    result = detector.detect(image_bgr)

    assert result.face_count == 4
    assert result.face_count == len(result.detections)
    assert result.image_width == 1280
    assert result.image_height == 1024

    for det in result.detections:
        assert 0 <= det.x < result.image_width
        assert 0 <= det.y < result.image_height
        assert det.width > 0 and det.height > 0
        assert det.x + det.width <= result.image_width
        assert det.y + det.height <= result.image_height
        assert det.confidence is not None
        assert 0.6 <= det.confidence <= 1.0

    annotated = annotate_faces(image_bgr, result.detections)
    assert annotated.shape == image_bgr.shape
    encoded, mime_type = encode_annotated_image(annotated, "JPEG")
    assert mime_type == "image/jpeg"
    decoded_bytes = base64.b64decode(encoded)
    assert len(decoded_bytes) > 1000


def test_detector_handles_single_face_and_no_face_samples() -> None:
    config = load_config()
    detector = YuNetFaceDetector(
        model_path=config.model_path,
        score_threshold=config.score_threshold,
        nms_threshold=config.nms_threshold,
        top_k=config.top_k,
    )

    single_img = cv2.imread(str(config.project_root / "samples" / "sample_single.jpg"))
    assert single_img is not None
    single_res = detector.detect(single_img)
    assert single_res.face_count == 1
    assert single_res.detections[0].confidence is not None
    assert single_res.detections[0].confidence >= 0.9

    no_face_img = cv2.imread(str(config.project_root / "samples" / "sample_no_face.jpg"))
    assert no_face_img is not None
    no_face_res = detector.detect(no_face_img)
    assert no_face_res.face_count == 0
    assert no_face_res.detections == []

