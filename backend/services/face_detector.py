"""Face detection service interface and OpenCV YuNet implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import threading
import time

import cv2
import numpy as np


class DetectorError(Exception):
    """Raised when the face detector cannot be initialized or fails to run."""


class ModelLoadError(DetectorError):
    """Raised when the detector model file is missing or cannot be loaded."""


@dataclass(frozen=True)
class FaceDetection:
    """Single detected face bounding box in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    confidence: float | None = None

    def to_dict(self) -> dict:
        payload: dict[str, int | float] = {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }
        if self.confidence is not None:
            payload["confidence"] = self.confidence
        return payload


@dataclass(frozen=True)
class DetectionResult:
    """Structured result returned by a face detector."""

    face_count: int
    image_width: int
    image_height: int
    detections: list[FaceDetection]
    processing_time_ms: int
    model_name: str


class BaseFaceDetector(ABC):
    """Abstract interface so face detection backends can be swapped cleanly."""

    model_name: str

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        score_threshold: float | None = None,
    ) -> DetectionResult:
        """Detect faces in a BGR NumPy image array."""


def clamp_bounding_box(
    x: float,
    y: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Clamp bounding box coordinates strictly within image dimensions."""
    if image_width <= 0 or image_height <= 0:
        return 0, 0, 0, 0

    x1 = max(0, min(int(round(x)), image_width - 1))
    y1 = max(0, min(int(round(y)), image_height - 1))
    x2 = max(x1, min(int(round(x + width)), image_width))
    y2 = max(y1, min(int(round(y + height)), image_height))
    return x1, y1, x2 - x1, y2 - y1


class YuNetFaceDetector(BaseFaceDetector):
    """OpenCV FaceDetectorYN (YuNet ONNX) local face detector."""

    model_name = "OpenCV YuNet (2023mar)"

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        self.model_path = Path(model_path)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._lock = threading.Lock()
        self._detector = self._create_detector()

    def _create_detector(self) -> cv2.FaceDetectorYN:
        if not self.model_path.is_file():
            raise ModelLoadError(
                f"Face detection model file not found at '{self.model_path.name}'. "
                "Follow models/README.md to download the YuNet ONNX model."
            )

        try:
            return cv2.FaceDetectorYN.create(
                model=str(self.model_path),
                config="",
                input_size=(320, 320),
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
            )
        except cv2.error as exc:
            raise ModelLoadError("Failed to initialize the YuNet face detector.") from exc

    def detect(
        self,
        image_bgr: np.ndarray,
        score_threshold: float | None = None,
    ) -> DetectionResult:
        """Detect visible human faces in a BGR image."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise DetectorError("Input image must be a non-empty 3-channel BGR array.")

        image_height, image_width = image_bgr.shape[:2]
        if image_width <= 0 or image_height <= 0:
            raise DetectorError("Input image must have positive width and height.")

        threshold = (
            self.score_threshold if score_threshold is None else float(score_threshold)
        )
        threshold = max(0.0, min(1.0, threshold))

        start_ns = time.perf_counter_ns()
        with self._lock:
            try:
                self._detector.setScoreThreshold(threshold)
                self._detector.setInputSize((image_width, image_height))
                _, raw_faces = self._detector.detect(image_bgr)
            except cv2.error as exc:
                raise DetectorError("Face detection failed during inference.") from exc

        elapsed_ms = max(1, round((time.perf_counter_ns() - start_ns) / 1_000_000))

        detections: list[FaceDetection] = []
        if raw_faces is not None:
            for row in raw_faces:
                confidence = round(float(row[14]), 4)
                if confidence < threshold:
                    continue
                bx, by, bw, bh = clamp_bounding_box(
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    image_width,
                    image_height,
                )
                if bw <= 0 or bh <= 0:
                    continue
                detections.append(
                    FaceDetection(
                        x=bx,
                        y=by,
                        width=bw,
                        height=bh,
                        confidence=confidence,
                    )
                )

        detections.sort(key=lambda d: (d.x, d.y))
        return DetectionResult(
            face_count=len(detections),
            image_width=image_width,
            image_height=image_height,
            detections=detections,
            processing_time_ms=elapsed_ms,
            model_name=self.model_name,
        )
