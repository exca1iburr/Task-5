import React, { useEffect, useState } from "react";
import DetectionResults from "../components/DetectionResults";
import ImageUploader from "../components/ImageUploader";
import WebcamPanel from "../components/WebcamPanel";
import { checkHealth, detectFaces } from "../services/detectionApi";

export default function Home() {
  const [mode, setMode] = useState("upload");
  const [backendStatus, setBackendStatus] = useState("checking");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [scoreThreshold, setScoreThreshold] = useState(0.6);
  const [isLoading, setIsLoading] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [apiError, setApiError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    let active = true;
    checkHealth()
      .then(() => {
        if (active) setBackendStatus("online");
      })
      .catch(() => {
        if (active) setBackendStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleFileSelected(file) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setApiError("");
  }

  function handleReset() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setValidationError("");
    setApiError("");
  }

  async function handleDetect() {
    if (!selectedFile) return;
    setIsLoading(true);
    setApiError("");
    try {
      const data = await detectFaces(selectedFile, {
        scoreThreshold,
        annotate: true,
      });
      setResult(data);
      setBackendStatus("online");
    } catch (err) {
      setApiError(err.message || "Failed to detect faces.");
      setResult(null);
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="header-inner">
          <div>
            <span className="eyebrow">Computer Vision Workbench</span>
            <h1>Face Detection System</h1>
            <p className="subtitle">
              Detects and locates visible human faces in images or live camera frames using local
              OpenCV YuNet inference.
            </p>
          </div>
          <div className="status-pill-wrap">
            <span className={`status-pill status-${backendStatus}`}>
              <span className="status-dot" />
              Backend: {backendStatus}
            </span>
          </div>
        </div>

        <nav className="mode-tabs" aria-label="Detection mode">
          <button
            type="button"
            className={`tab-btn ${mode === "upload" ? "tab-active" : ""}`}
            onClick={() => setMode("upload")}
          >
            Image Upload
          </button>
          <button
            type="button"
            className={`tab-btn ${mode === "webcam" ? "tab-active" : ""}`}
            onClick={() => setMode("webcam")}
          >
            Live Webcam
          </button>
        </nav>
      </header>

      <main className="main-content">
        {mode === "upload" ? (
          <>
            <ImageUploader
              selectedFile={selectedFile}
              previewUrl={previewUrl}
              scoreThreshold={scoreThreshold}
              onScoreThresholdChange={setScoreThreshold}
              onFileSelected={handleFileSelected}
              onDetect={handleDetect}
              onReset={handleReset}
              isLoading={isLoading}
              validationError={validationError}
              onValidationError={setValidationError}
            />

            {isLoading && (
              <div className="panel loading-panel" role="status">
                <div className="spinner" />
                <span>Running YuNet face detection...</span>
              </div>
            )}

            {apiError && (
              <div className="alert alert-error" role="alert">
                {apiError}
              </div>
            )}

            <DetectionResults
              result={result}
              originalUrl={previewUrl}
              originalFilename={selectedFile?.name}
              onReset={handleReset}
            />
          </>
        ) : (
          <WebcamPanel
            scoreThreshold={scoreThreshold}
            onScoreThresholdChange={setScoreThreshold}
          />
        )}

        <footer className="scope-footer">
          <strong>Scope notice:</strong> This application performs <em>face detection</em>{" "}
          (locating bounding boxes) only. It does not identify individuals, compare identities, or
          infer personal attributes, and it does not store uploaded images or webcam video.
        </footer>
      </main>
    </div>
  );
}
