"""HTTP endpoints for health checking and face detection."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from backend.services.face_detector import DetectorError
from backend.services.image_annotation import annotate_faces, encode_annotated_image
from backend.utils.image_validation import (
    ImageValidationError,
    InvalidImageError,
    decode_and_validate_image,
)


detection_bp = Blueprint("detection", __name__, url_prefix="/api")


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _parse_optional_threshold(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise InvalidImageError("score_threshold must be a numeric value.") from exc
    if not 0.1 <= parsed <= 0.99:
        raise InvalidImageError("score_threshold must be between 0.1 and 0.99.")
    return parsed


@detection_bp.get("/health")
def health_check():
    """Return service readiness status."""
    return jsonify({"status": "ok"}), 200


@detection_bp.post("/detect")
def detect_faces_endpoint():
    """Validate an uploaded image, detect faces, and return boxes + annotated image."""
    if "image" not in request.files:
        return jsonify({"error": "No image field provided in multipart request."}), 400

    uploaded = request.files["image"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "No image file selected."}), 400

    config = current_app.config["APP_CONFIG"]
    detector = current_app.config["FACE_DETECTOR"]

    try:
        threshold = _parse_optional_threshold(request.form.get("score_threshold"))
        include_annotated = _parse_bool(
            request.form.get("annotate", request.args.get("annotate")), default=True
        )

        raw_bytes = uploaded.read()
        decoded = decode_and_validate_image(
            raw_bytes=raw_bytes,
            config=config,
            filename=uploaded.filename,
            content_type=uploaded.mimetype,
        )

        result = detector.detect(decoded.image_bgr, score_threshold=threshold)

        response_payload: dict = {
            "face_count": result.face_count,
            "image_width": result.image_width,
            "image_height": result.image_height,
            "detections": [det.to_dict() for det in result.detections],
            "processing_time_ms": result.processing_time_ms,
            "model": result.model_name,
        }

        if include_annotated:
            annotated = annotate_faces(decoded.image_bgr, result.detections)
            encoded_b64, mime_type = encode_annotated_image(
                annotated, image_format=decoded.image_format
            )
            response_payload["annotated_image"] = encoded_b64
            response_payload["image_mime_type"] = mime_type

        return jsonify(response_payload), 200
    except ImageValidationError as exc:
        return jsonify({"error": str(exc)}), exc.status_code
    except DetectorError:
        current_app.logger.exception("Detector failure during /api/detect")
        return jsonify({"error": "Face detection failed while processing the image."}), 500
    except Exception:
        current_app.logger.exception("Unexpected error during /api/detect")
        return jsonify({"error": "An unexpected error occurred while processing the image."}), 500
