const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) {
    throw new Error("Backend health check failed.");
  }
  return response.json();
}

export async function detectFaces(file, { scoreThreshold = 0.6, annotate = true } = {}) {
  const formData = new FormData();
  formData.append("image", file);
  formData.append("score_threshold", String(scoreThreshold));
  formData.append("annotate", annotate ? "true" : "false");

  let response;
  try {
    response = await fetch(`${API_BASE}/api/detect`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      "Unable to reach the detection backend. Make sure the Flask server is running on port 5000."
    );
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const message =
      (payload && payload.error) ||
      `Detection request failed (HTTP ${response.status}).`;
    throw new Error(message);
  }

  return payload;
}

export async function detectWebcamFrame(blob, { scoreThreshold = 0.6, signal } = {}) {
  const formData = new FormData();
  formData.append("image", blob, "webcam-frame.jpg");
  formData.append("score_threshold", String(scoreThreshold));
  formData.append("annotate", "false");

  const response = await fetch(`${API_BASE}/api/detect`, {
    method: "POST",
    body: formData,
    signal,
  });

  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error((payload && payload.error) || `Frame detection failed (${response.status}).`);
  }
  return payload;
}
