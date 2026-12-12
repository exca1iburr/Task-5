# Face Detection System

A local computer-vision web application that detects and locates visible human faces in uploaded images and optional live webcam streams. Built with **Python**, **OpenCV (YuNet)**, **Flask**, **NumPy**, **Pillow**, and **React + Vite**.

> **Scope distinction — Face Detection vs. Face Recognition:**  
> This application performs **face detection** only: it locates rectangular face bounding boxes and reports confidence scores and face counts. It does **not** identify individuals, match faces against a database, generate face embeddings/templates, or infer age, gender, emotion, or other personal attributes.

---

## Features

- **Image Upload Workflow:** Drag-and-drop or browse for JPG, JPEG, or PNG images (up to 10 MB) with client- and server-side validation.
- **Side-by-Side Results:** Displays original vs. annotated images, total face count, per-face bounding boxes and confidence scores, processing latency (`ms`), and one-click download of the annotated image.
- **Adjustable Confidence Threshold:** Tune the YuNet score threshold (`0.30` – `0.95`, default `0.60`) from the UI.
- **Optional Live Webcam Mode:** Requests camera permission only when started, captures frames at a controlled interval (`280 ms` between completed requests), overlays scaled bounding boxes in real time, and stops cleanly without recording or storing footage.
- **Privacy & Safety by Default:** Runs 100% locally with no external APIs and does not store uploaded images or webcam video on disk. EXIF orientation tags are respected, and decompression bombs / oversized payloads are rejected cleanly.

---

## Project Structure

```text
TASK_2/
├── README.md
├── requirements.txt
├── phase1_detect.py              # Standalone CLI detection script
├── .env.example
├── .gitignore
├── backend/
│   ├── app.py                    # Flask app factory and dev server entrypoint
│   ├── config.py                 # Environment-backed configuration
│   ├── routes/
│   │   └── detection.py          # GET /api/health, POST /api/detect
│   ├── services/
│   │   ├── face_detector.py      # BaseFaceDetector + YuNetFaceDetector
│   │   └── image_annotation.py   # Bounding box drawing & base64 encoding
│   ├── utils/
│   │   └── image_validation.py   # Size, MIME/format, dimension & EXIF checks
│   └── tests/
│       ├── test_api.py
│       ├── test_detector.py
│       └── test_validation.py
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── components/
│       │   ├── ImageUploader.jsx
│       │   ├── DetectionResults.jsx
│       │   └── WebcamPanel.jsx
│       ├── pages/Home.jsx
│       ├── services/detectionApi.js
│       └── styles/main.css
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── README.md
├── samples/
│   ├── sample_no_face.jpg
│   ├── sample_single.jpg
│   ├── sample_group.jpg
│   └── README.md
└── docs/
    ├── architecture.md
    └── screenshots/
```

---

## Model Information & License

- **Detector:** OpenCV YuNet (`cv2.FaceDetectorYN` with `face_detection_yunet_2023mar.onnx`, ~227 KB).
- **Source:** [OpenCV Zoo — `face_detection_yunet`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- **License:** MIT License for the model weights and OpenCV Zoo code (see [models/README.md](models/README.md)).

---

## Local Setup & Execution

### 1. Backend Setup (Python)

```powershell
# Create and activate a virtual environment (Python 3.11+ / verified on 3.14.3)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements.txt
```

Verify the YuNet model is present at `models/face_detection_yunet_2023mar.onnx` (see [models/README.md](models/README.md) if you need to re-download it).

Run the Flask backend:

```powershell
python -m backend.app
```

The backend listens on `http://127.0.0.1:5000` by default (configurable via `.env`; see `.env.example`).

### 2. Frontend Setup (React + Vite)

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests directly to `http://127.0.0.1:5000`.

### 3. Standalone CLI Check

```powershell
python phase1_detect.py --image samples/sample_group.jpg --output docs/screenshots/sample_group_annotated.jpg
```

---

## API Reference

### `GET /api/health`

```json
{
  "status": "ok"
}
```

### `POST /api/detect`

Accepts `multipart/form-data` with:
- `image` (required): JPG, JPEG, or PNG file (`<= 10 MB`).
- `score_threshold` (optional): float between `0.1` and `0.99` (default `0.6`).
- `annotate` (optional): `"true"` (default) or `"false"`.

Returns `200 OK`:

```json
{
  "face_count": 4,
  "image_width": 1280,
  "image_height": 1024,
  "detections": [
    {
      "x": 173,
      "y": 131,
      "width": 94,
      "height": 120,
      "confidence": 0.9423
    }
  ],
  "processing_time_ms": 162,
  "model": "OpenCV YuNet (2023mar)",
  "image_mime_type": "image/jpeg",
  "annotated_image": "<base64-encoded-image>"
}
```

Error status codes: `400` (missing/corrupt/invalid dimensions), `413` (file too large), `415` (unsupported media type), `500` (unexpected server error).

---

## Testing & Sample Results

Run the automated backend unit and API tests:

```powershell
pytest backend/tests -v
```

Build the frontend production bundle:

```powershell
cd frontend
npm run build
```

### Observed Baseline Sample Checks (Public-Domain NASA Imagery)

| Sample | Dimensions | Expected Faces | Detected Faces | Processing Time | Confidence Range |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [samples/sample_no_face.jpg](samples/sample_no_face.jpg) | `640×360` | `0` | `0` | `~80 ms` | — |
| [samples/sample_single.jpg](samples/sample_single.jpg) | `1023×1280` | `1` | `1` | `~216–243 ms` | `0.9474` |
| [samples/sample_group.jpg](samples/sample_group.jpg) | `1280×1024` | `4` | `4` | `~96–172 ms` | `0.9376` – `0.9423` |

Annotated sample outputs are saved in [docs/screenshots/sample_single_annotated.jpg](docs/screenshots/sample_single_annotated.jpg) and [docs/screenshots/sample_group_annotated.jpg](docs/screenshots/sample_group_annotated.jpg).

---

## Known Limitations

- **Pose & Occlusion:** Extreme side profiles, heavy occlusion (masks, hands, sunglasses), or severe motion blur can cause missed detections.
- **Scale & Lighting:** Very small or distant faces in large images, as well as heavy backlighting or low-light noise, reduce recall.
- **False Positives:** Lowering the confidence threshold below `0.5` increases recall on difficult faces but can introduce false positives on textured backgrounds.
- **CPU Inference Latency:** High-resolution images take longer on CPU; webcam mode relies on periodic frame sampling rather than high-FPS video tracking.
