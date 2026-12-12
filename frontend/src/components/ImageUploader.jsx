import React, { useRef, useState } from "react";

const ALLOWED_TYPES = new Set(["image/jpeg", "image/jpg", "image/png"]);
const ALLOWED_EXTENSIONS = /\.(jpe?g|png)$/i;
const MAX_SIZE_BYTES = 10 * 1024 * 1024;

export function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function ImageUploader({
  selectedFile,
  previewUrl,
  scoreThreshold,
  onScoreThresholdChange,
  onFileSelected,
  onDetect,
  onReset,
  isLoading,
  validationError,
  onValidationError,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  function handleCandidateFile(file) {
    if (!file) return;

    const validMime = file.type ? ALLOWED_TYPES.has(file.type.toLowerCase()) : true;
    const validExt = ALLOWED_EXTENSIONS.test(file.name || "");

    if (!validExt || !validMime) {
      onValidationError("Unsupported file format. Please choose a JPG, JPEG, or PNG image.");
      return;
    }

    if (file.size <= 0) {
      onValidationError("The selected file is empty.");
      return;
    }

    if (file.size > MAX_SIZE_BYTES) {
      onValidationError(
        `File is too large (${formatFileSize(file.size)}). Maximum allowed size is 10 MB.`
      );
      return;
    }

    onValidationError("");
    onFileSelected(file);
  }

  function handleInputChange(event) {
    const file = event.target.files?.[0];
    handleCandidateFile(file);
    event.target.value = "";
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    handleCandidateFile(file);
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2>Upload Image</h2>
          <p className="muted">
            Select a JPG, JPEG, or PNG photo (up to 10 MB) to locate visible faces.
          </p>
        </div>
        {selectedFile && (
          <button
            type="button"
            className="btn btn-ghost"
            onClick={onReset}
            disabled={isLoading}
          >
            Clear
          </button>
        )}
      </div>

      <div
        className={`dropzone ${isDragging ? "dropzone-active" : ""} ${
          previewUrl ? "dropzone-compact" : ""
        }`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,image/jpeg,image/png"
          onChange={handleInputChange}
          hidden
          aria-label="Choose an image file"
        />
        <div className="dropzone-content">
          <span className="dropzone-badge">JPG / PNG</span>
          <p className="dropzone-title">
            {selectedFile
              ? "Click or drop another image to replace"
              : "Drag and drop an image here, or click to browse"}
          </p>
          <p className="muted small">
            Images are processed locally and are not stored on the server.
          </p>
        </div>
      </div>

      {validationError && (
        <div className="alert alert-error" role="alert">
          {validationError}
        </div>
      )}

      {previewUrl && selectedFile && (
        <div className="preview-card">
          <div className="preview-image-wrap">
            <img src={previewUrl} alt="Selected upload preview" className="preview-image" />
          </div>
          <div className="preview-controls">
            <div className="file-meta">
              <div className="meta-row">
                <span className="meta-label">File</span>
                <span className="mono">{selectedFile.name}</span>
              </div>
              <div className="meta-row">
                <span className="meta-label">Size</span>
                <span className="mono">{formatFileSize(selectedFile.size)}</span>
              </div>
            </div>

            <label className="threshold-control">
              <div className="threshold-header">
                <span>Confidence threshold</span>
                <span className="mono">{scoreThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.3"
                max="0.95"
                step="0.05"
                value={scoreThreshold}
                onChange={(e) => onScoreThresholdChange(parseFloat(e.target.value))}
                disabled={isLoading}
              />
              <span className="muted small">
                Lower values catch harder faces but may increase false positives.
              </span>
            </label>

            <div className="action-row">
              <button
                type="button"
                className="btn btn-primary"
                onClick={onDetect}
                disabled={isLoading}
              >
                {isLoading ? "Detecting faces..." : "Detect Faces"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={onReset}
                disabled={isLoading}
              >
                Reset
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
