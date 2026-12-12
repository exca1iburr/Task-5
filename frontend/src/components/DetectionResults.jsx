import React from "react";

export default function DetectionResults({
  result,
  originalUrl,
  originalFilename,
  onReset,
}) {
  if (!result) return null;

  const mimeType = result.image_mime_type || "image/jpeg";
  const annotatedDataUrl = result.annotated_image
    ? `data:${mimeType};base64,${result.annotated_image}`
    : null;

  function handleDownload() {
    if (!annotatedDataUrl) return;
    const ext = mimeType === "image/png" ? "png" : "jpg";
    const baseName = (originalFilename || "image").replace(/\.[^.]+$/, "");
    const link = document.createElement("a");
    link.href = annotatedDataUrl;
    link.download = `${baseName}_detected.${ext}`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  return (
    <section className="panel results-panel" aria-live="polite">
      <div className="panel-header">
        <div>
          <h2>Detection Results</h2>
          <p className="muted">
            Bounding boxes and confidence values produced by {result.model || "OpenCV YuNet"}.
          </p>
        </div>
        <div className="action-row">
          {annotatedDataUrl && (
            <button type="button" className="btn btn-primary" onClick={handleDownload}>
              Download Annotated Image
            </button>
          )}
          <button type="button" className="btn btn-secondary" onClick={onReset}>
            Detect Another Image
          </button>
        </div>
      </div>

      <div className="metrics-grid">
        <div className="metric-card">
          <span className="metric-label">Faces Detected</span>
          <span className="metric-value mono">{result.face_count}</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Processing Time</span>
          <span className="metric-value mono">{result.processing_time_ms} ms</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Image Resolution</span>
          <span className="metric-value mono">
            {result.image_width} × {result.image_height}
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Detector</span>
          <span className="metric-value">{result.model || "OpenCV YuNet"}</span>
        </div>
      </div>

      {result.face_count === 0 && (
        <div className="alert alert-info">
          <strong>No faces detected.</strong> The detector found 0 visible faces at the current
          confidence threshold. Extreme side angles, heavy occlusion, blur, or low lighting can
          prevent detection.
        </div>
      )}

      <div className="comparison-grid">
        <figure className="image-frame">
          <figcaption>Original Image</figcaption>
          <div className="frame-body">
            <img src={originalUrl} alt="Original uploaded input" />
          </div>
        </figure>
        <figure className="image-frame">
          <figcaption>
            Annotated Output{" "}
            <span className="badge-count mono">{result.face_count} found</span>
          </figcaption>
          <div className="frame-body">
            {annotatedDataUrl ? (
              <img src={annotatedDataUrl} alt="Annotated detection output with bounding boxes" />
            ) : (
              <p className="muted">No annotated image returned.</p>
            )}
          </div>
        </figure>
      </div>

      {result.detections && result.detections.length > 0 && (
        <div className="detections-table-wrap">
          <h3>Detected Bounding Boxes</h3>
          <table className="detections-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Origin (x, y)</th>
                <th>Size (w × h)</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>
              {result.detections.map((det, idx) => (
                <tr key={`${det.x}-${det.y}-${idx}`}>
                  <td className="mono">Face {idx + 1}</td>
                  <td className="mono">
                    ({det.x}, {det.y})
                  </td>
                  <td className="mono">
                    {det.width} × {det.height}
                  </td>
                  <td className="mono">
                    {typeof det.confidence === "number"
                      ? `${(det.confidence * 100).toFixed(1)}% (${det.confidence.toFixed(4)})`
                      : "N/A"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
