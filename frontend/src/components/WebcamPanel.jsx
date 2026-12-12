import React, { useCallback, useEffect, useRef, useState } from "react";
import { detectWebcamFrame } from "../services/detectionApi";

const CAPTURE_INTERVAL_MS = 280;

export default function WebcamPanel({ scoreThreshold, onScoreThresholdChange }) {
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const inFlightRef = useRef(false);
  const abortRef = useRef(null);
  const activeRef = useRef(false);

  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState("");
  const [stats, setStats] = useState({
    faceCount: 0,
    processingTimeMs: null,
    detections: [],
  });

  const clearOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const stopCamera = useCallback(() => {
    activeRef.current = false;
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    inFlightRef.current = false;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    clearOverlay();
    setIsRunning(false);
  }, [clearOverlay]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const drawDetectionsOnOverlay = useCallback((detections, sourceWidth, sourceHeight) => {
    const video = videoRef.current;
    const overlay = overlayCanvasRef.current;
    if (!video || !overlay) return;

    const displayW = video.clientWidth || sourceWidth;
    const displayH = video.clientHeight || sourceHeight;
    if (overlay.width !== displayW || overlay.height !== displayH) {
      overlay.width = displayW;
      overlay.height = displayH;
    }

    const ctx = overlay.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, displayW, displayH);

    const scaleX = displayW / sourceWidth;
    const scaleY = displayH / sourceHeight;

    ctx.lineWidth = 2.5;
    ctx.font = "600 13px ui-monospace, SFMono-Regular, Menlo, monospace";

    detections.forEach((det, idx) => {
      const x = det.x * scaleX;
      const y = det.y * scaleY;
      const w = det.width * scaleX;
      const h = det.height * scaleY;

      ctx.strokeStyle = "#22c55e";
      ctx.strokeRect(x, y, w, h);

      const label =
        typeof det.confidence === "number"
          ? `Face ${idx + 1} (${Math.round(det.confidence * 100)}%)`
          : `Face ${idx + 1}`;
      const textWidth = ctx.measureText(label).width;
      const labelY = y > 24 ? y - 22 : y + 2;

      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(x, labelY, textWidth + 12, 20);
      ctx.fillStyle = "#dcfce7";
      ctx.fillText(label, x + 6, labelY + 14);
    });
  }, []);

  const scheduleNextFrame = useCallback(() => {
    if (!activeRef.current) return;
    timerRef.current = setTimeout(async () => {
      if (!activeRef.current || inFlightRef.current) {
        scheduleNextFrame();
        return;
      }

      const video = videoRef.current;
      if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        scheduleNextFrame();
        return;
      }

      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const captureCanvas = captureCanvasRef.current;
      captureCanvas.width = video.videoWidth;
      captureCanvas.height = video.videoHeight;

      const ctx = captureCanvas.getContext("2d");
      if (!ctx) {
        scheduleNextFrame();
        return;
      }
      ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

      inFlightRef.current = true;
      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const blob = await new Promise((resolve) =>
          captureCanvas.toBlob(resolve, "image/jpeg", 0.85)
        );
        if (!blob || !activeRef.current) {
          return;
        }
        const payload = await detectWebcamFrame(blob, {
          scoreThreshold,
          signal: controller.signal,
        });
        if (!activeRef.current) return;

        setStats({
          faceCount: payload.face_count,
          processingTimeMs: payload.processing_time_ms,
          detections: payload.detections || [],
        });
        drawDetectionsOnOverlay(
          payload.detections || [],
          payload.image_width,
          payload.image_height
        );
      } catch (err) {
        if (err.name !== "AbortError" && activeRef.current) {
          setError(err.message || "Webcam frame detection failed.");
        }
      } finally {
        inFlightRef.current = false;
        if (activeRef.current) {
          scheduleNextFrame();
        }
      }
    }, CAPTURE_INTERVAL_MS);
  }, [drawDetectionsOnOverlay, scoreThreshold]);

  async function startCamera() {
    setError("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError("Camera access is not supported in this browser or context (HTTPS/localhost required).");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
        audio: false,
      });

      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      activeRef.current = true;
      setIsRunning(true);
      scheduleNextFrame();
    } catch (err) {
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        setError("Camera permission was denied. Allow camera access in your browser to use webcam mode.");
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        setError("No camera device was found on this system.");
      } else {
        setError(err.message || "Unable to start webcam.");
      }
      stopCamera();
    }
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2>Live Webcam Detection</h2>
          <p className="muted">
            Camera access is requested only when you click Start Camera. Frames are analyzed
            locally at a controlled rate and are never recorded or stored.
          </p>
        </div>
        <div className="action-row">
          {!isRunning ? (
            <button type="button" className="btn btn-primary" onClick={startCamera}>
              Start Camera
            </button>
          ) : (
            <button type="button" className="btn btn-danger" onClick={stopCamera}>
              Stop Camera
            </button>
          )}
        </div>
      </div>

      <div className="webcam-toolbar">
        <label className="threshold-inline">
          <span>Confidence threshold:</span>
          <input
            type="range"
            min="0.3"
            max="0.95"
            step="0.05"
            value={scoreThreshold}
            onChange={(e) => onScoreThresholdChange(parseFloat(e.target.value))}
          />
          <span className="mono">{scoreThreshold.toFixed(2)}</span>
        </label>

        <div className="webcam-stats mono">
          <span>Faces: {isRunning ? stats.faceCount : "—"}</span>
          <span>
            Latency: {isRunning && stats.processingTimeMs !== null ? `${stats.processingTimeMs} ms` : "—"}
          </span>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      <div className="webcam-stage">
        <div className="webcam-frame">
          <video ref={videoRef} className="webcam-video" muted playsInline />
          <canvas ref={overlayCanvasRef} className="webcam-overlay" />
        </div>
        {!isRunning && (
          <div className="webcam-placeholder">
            <p>Camera is inactive.</p>
            <p className="muted small">Click Start Camera above to begin live face detection.</p>
          </div>
        )}
      </div>
    </section>
  );
}
