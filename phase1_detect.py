"""Phase 1 prototype script: load a local image and detect faces using OpenCV YuNet."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2


DEFAULT_MODEL_PATH = Path("models/face_detection_yunet_2023mar.onnx")
DEFAULT_IMAGE_PATH = Path("samples/sample_group.jpg")


def clamp_box(
    x: float,
    y: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Clamp floating-point detector coordinates to integer image boundaries."""
    x1 = max(0, min(int(round(x)), image_width - 1))
    y1 = max(0, min(int(round(y)), image_height - 1))
    x2 = max(x1, min(int(round(x + width)), image_width))
    y2 = max(y1, min(int(round(y + height)), image_height))
    return x1, y1, x2 - x1, y2 - y1


def detect_faces(
    image_path: Path,
    model_path: Path,
    score_threshold: float = 0.6,
    nms_threshold: float = 0.3,
    top_k: int = 5000,
    output_path: Path | None = None,
) -> dict:
    """Load an image and run OpenCV YuNet face detection."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YuNet model file not found at '{model_path}'. See models/README.md for setup."
        )
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found at '{image_path}'.")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to decode image '{image_path}'.")

    image_height, image_width = image.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        model=str(model_path),
        config="",
        input_size=(image_width, image_height),
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        top_k=top_k,
    )
    detector.setInputSize((image_width, image_height))

    start = time.perf_counter()
    _, raw_faces = detector.detect(image)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    detections: list[dict] = []
    if raw_faces is not None:
        for face in raw_faces:
            bx, by, bw, bh = clamp_box(
                float(face[0]),
                float(face[1]),
                float(face[2]),
                float(face[3]),
                image_width,
                image_height,
            )
            if bw <= 0 or bh <= 0:
                continue
            detections.append(
                {
                    "x": bx,
                    "y": by,
                    "width": bw,
                    "height": bh,
                    "confidence": round(float(face[14]), 4),
                }
            )

    if output_path is not None:
        annotated = image.copy()
        for idx, det in enumerate(detections, start=1):
            x, y, w, h = det["x"], det["y"], det["width"], det["height"]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 210, 120), 2)
            label = f"Face {idx}: {det['confidence']:.2f}"
            cv2.putText(
                annotated,
                label,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 210, 120),
                2,
                cv2.LINE_AA,
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)

    return {
        "image_path": str(image_path),
        "image_width": image_width,
        "image_height": image_height,
        "face_count": len(detections),
        "detections": detections,
        "processing_time_ms": elapsed_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 YuNet face detection check")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--score-threshold", type=float, default=0.6)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = detect_faces(
        image_path=args.image,
        model_path=args.model,
        score_threshold=args.score_threshold,
        output_path=args.output,
    )

    print(f"Image: {result['image_path']} ({result['image_width']}x{result['image_height']})")
    print(f"Faces detected: {result['face_count']}")
    print(f"Processing time: {result['processing_time_ms']} ms")
    for idx, det in enumerate(result["detections"], start=1):
        print(
            f"  [{idx}] x={det['x']}, y={det['y']}, "
            f"w={det['width']}, h={det['height']}, confidence={det['confidence']}"
        )
    if args.output is not None:
        print(f"Annotated image written to: {args.output}")


if __name__ == "__main__":
    main()
