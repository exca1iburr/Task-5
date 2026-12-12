"""Flask application factory and local development entrypoint."""

from __future__ import annotations

import os

from flask import Flask, jsonify
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from backend.config import AppConfig, load_config
from backend.routes.detection import detection_bp
from backend.services.face_detector import BaseFaceDetector, YuNetFaceDetector


def create_app(
    config: AppConfig | None = None,
    detector: BaseFaceDetector | None = None,
) -> Flask:
    """Create and configure the Flask application instance."""
    resolved_config = config or load_config()
    resolved_detector = detector or YuNetFaceDetector(
        model_path=resolved_config.model_path,
        score_threshold=resolved_config.score_threshold,
        nms_threshold=resolved_config.nms_threshold,
        top_k=resolved_config.top_k,
    )

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = resolved_config.max_file_size_bytes
    app.config["APP_CONFIG"] = resolved_config
    app.config["FACE_DETECTOR"] = resolved_detector

    CORS(app, resources={r"/api/*": {"origins": resolved_config.cors_origins}})
    app.register_blueprint(detection_bp)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge):
        max_mb = resolved_config.max_file_size_bytes // (1024 * 1024)
        return (
            jsonify(
                {"error": f"Uploaded file exceeds the maximum allowed size of {max_mb} MB."}
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_exc):
        return jsonify({"error": "Requested endpoint was not found."}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_exc):
        return jsonify({"error": "HTTP method is not allowed for this endpoint."}), 405

    @app.errorhandler(500)
    def handle_internal_error(_exc):
        return jsonify({"error": "An unexpected internal server error occurred."}), 500

    return app


if __name__ == "__main__":
    application = create_app()
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_ENV", "development").lower() == "development"
    application.run(host=host, port=port, debug=debug)
