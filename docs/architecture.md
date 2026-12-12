# Architecture Overview

## System Diagram

```text
React + Vite Frontend (frontend/)
  ├── ImageUploader.jsx     -> Client format/size check + multipart upload
  ├── DetectionResults.jsx  -> Original vs. annotated view, metrics, download
  └── WebcamPanel.jsx       -> Browser MediaDevices preview + throttled frames
        │
        │  HTTP (GET /api/health, POST /api/detect)
        ▼
Flask Backend (backend/app.py, backend/routes/detection.py)
  ├── image_validation.py   -> Extension/MIME check, byte limit, PIL header
  │                            dimension guard, EXIF transpose, RGB -> BGR
  ├── face_detector.py      -> BaseFaceDetector interface + YuNetFaceDetector
  │                            (thread-locked setInputSize + detect + clamping)
  └── image_annotation.py   -> Bounding box + confidence label rendering,
                               JPEG/PNG base64 encoding
```

## Design Choices

1. **Decoupled Detection Core:** `YuNetFaceDetector`, `decode_and_validate_image`, and `annotate_faces` have zero Flask imports so they can be unit-tested directly and reused in CLI scripts or alternative web frameworks.
2. **Thread-Safe YuNet Inference:** OpenCV's `FaceDetectorYN` requires calling `setInputSize((width, height))` and `setScoreThreshold(...)` before `detect(...)`. Those calls are serialized with a `threading.Lock` inside `YuNetFaceDetector.detect` so concurrent HTTP requests cannot overwrite each other's input dimensions.
3. **Validation & Decompression-Bomb Protection:** Before decoding full pixel buffers, `decode_and_validate_image` checks byte length (`<= 10 MB`), actual Pillow format (`JPEG` or `PNG`), and header dimensions (`<= 6000px` per side and `<= 25,000,000` total pixels). `ImageOps.exif_transpose` corrects smartphone EXIF rotation before detection.
4. **No Persistent Storage:** Uploaded images and webcam frames are processed strictly in memory and discarded after the HTTP response is returned.
5. **Webcam Throttling & Overlay Scaling:** `WebcamPanel.jsx` waits for each in-flight frame request to finish before scheduling the next capture (`280 ms` interval) with `annotate=false`, reducing payload overhead while drawing scaled bounding boxes onto an aligned `<canvas>` overlay.

## Error Handling Contract

| Status | Condition |
| :--- | :--- |
| `400` | Missing `image` field, empty file, invalid `score_threshold`, corrupt image, or excessive pixel dimensions |
| `413` | Upload exceeds `MAX_CONTENT_LENGTH_MB` (default `10 MB`) |
| `415` | Unsupported file extension, MIME type, or actual image format (anything other than JPG/JPEG/PNG) |
| `500` | Unexpected detector or server error (returns generic message without stack traces or server paths) |
