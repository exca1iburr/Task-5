"""Draw face bounding boxes and encode annotated images."""

from __future__ import annotations

import base64

import cv2
import numpy as np

from backend.services.face_detector import FaceDetection


BOX_COLOR_BGR = (118, 224, 34)  # High-contrast emerald green
LABEL_BG_BGR = (20, 32, 24)
LABEL_TEXT_BGR = (240, 253, 244)


def annotate_faces(
    image_bgr: np.ndarray,
    detections: list[FaceDetection],
) -> np.ndarray:
    """Return a copy of the BGR image with bounding boxes and labels drawn."""
    annotated = image_bgr.copy()
    image_height, image_width = annotated.shape[:2]
    min_dim = max(1, min(image_width, image_height))

    thickness = max(2, int(round(min_dim / 320)))
    font_scale = max(0.45, min(1.0, min_dim / 1100))
    text_thickness = max(1, thickness - 1)

    for index, det in enumerate(detections, start=1):
        x1 = det.x
        y1 = det.y
        x2 = min(image_width - 1, det.x + det.width)
        y2 = min(image_height - 1, det.y + det.height)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR_BGR, thickness)

        label = (
            f"Face {index} ({det.confidence * 100:.0f}%)"
            if det.confidence is not None
            else f"Face {index}"
        )
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
        )

        pad_x = 6
        pad_y = 5
        box_h = text_h + baseline + pad_y * 2
        box_w = text_w + pad_x * 2

        label_x1 = max(0, min(x1, image_width - box_w))
        label_y1 = y1 - box_h - 2
        if label_y1 < 0:
            label_y1 = min(image_height - box_h, y1 + 2)
        label_x2 = min(image_width - 1, label_x1 + box_w)
        label_y2 = min(image_height - 1, label_y1 + box_h)

        cv2.rectangle(annotated, (label_x1, label_y1), (label_x2, label_y2), LABEL_BG_BGR, -1)
        cv2.putText(
            annotated,
            label,
            (label_x1 + pad_x, label_y2 - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            LABEL_TEXT_BGR,
            text_thickness,
            cv2.LINE_AA,
        )

    return annotated


def encode_annotated_image(
    image_bgr: np.ndarray,
    image_format: str = "JPEG",
) -> tuple[str, str]:
    """Encode a BGR image into base64 and return (base64_payload, mime_type)."""
    fmt = image_format.upper()
    if fmt == "PNG":
        ext = ".png"
        mime_type = "image/png"
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    else:
        ext = ".jpg"
        mime_type = "image/jpeg"
        params = [cv2.IMWRITE_JPEG_QUALITY, 92]

    ok, buffer = cv2.imencode(ext, image_bgr, params)
    if not ok:
        raise ValueError("Failed to encode annotated image.")

    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return encoded, mime_type
