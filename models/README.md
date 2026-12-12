# Face Detection Models

## YuNet (`face_detection_yunet_2023mar.onnx`)

- **Model:** OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`)
- **Size:** 232,589 bytes (~227 KB)
- **SHA-256:** `8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4`
- **Source:** [OpenCV Zoo — face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- **Direct Download URL:** `https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx`
- **License:** MIT License (model weights and code in OpenCV Zoo; note that the original WIDER FACE training dataset is subject to non-commercial research terms).
- **OpenCV Requirement:** OpenCV >= 4.5.4 with `cv2.FaceDetectorYN` (verified on `opencv-python==4.14.0.94`).

### Re-downloading the model

If the model file is missing, download it from the official OpenCV Zoo repository:

```powershell
Invoke-WebRequest -Uri "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile "models\face_detection_yunet_2023mar.onnx"
```
