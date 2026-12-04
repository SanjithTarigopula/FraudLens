const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
const DEFAULT_TIMEOUT_MS = 15000;

async function request(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), DEFAULT_TIMEOUT_MS);

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: options.signal || controller.signal,
    });
    const contentType = res.headers.get("content-type") || "";
    const isJson = contentType.includes("application/json");
    const data = isJson ? await res.json() : await res.text();

    if (!res.ok) {
      const detail =
        (isJson && (data?.detail || data?.message)) ||
        (typeof data === "string" && data) ||
        `Request failed with status ${res.status}`;
      throw new Error(detail);
    }
    return data;
  } catch (err) {
    if (err?.name === "AbortError") {
      throw new Error("Request timed out while waiting for the FraudLens API.");
    }
    if (err instanceof TypeError) {
      throw new Error("Unable to reach the FraudLens API server. Verify the backend is running.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  health: () => request("/api/health"),
  getDatasetStats: () => request("/api/dataset/stats"),
  getDatasetPreview: (classFilter = "all", limit = 25) =>
    request(`/api/dataset/preview?class_filter=${encodeURIComponent(classFilter)}&limit=${limit}`),
  getDatasetPresets: () => request("/api/dataset/presets"),
  getSampleTransaction: (rowIndex) => request(`/api/dataset/sample/${rowIndex}`),

  predictSingle: (payload) =>
    request("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  predictCompare: (payload) =>
    request("/api/predict/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  parsePrompt: (payload) =>
    request("/api/predict/parse-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  explainTransaction: (payload) =>
    request("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getModelMetrics: () => request("/api/models/metrics"),
  evaluateThreshold: (threshold) => request(`/api/threshold/evaluate?threshold=${threshold}`),

  predictBatchCsv: (file, threshold = 0.5) => {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("threshold", String(threshold));
    return request("/api/batch/predict", {
      method: "POST",
      body: formData,
    });
  },

  sampleBatchCsvUrl: `${API_BASE}/api/batch/sample-csv`,

  getHistory: ({ search = "", prediction = "All", limit = 200 } = {}) =>
    request(
      `/api/history?search=${encodeURIComponent(search)}&prediction=${encodeURIComponent(prediction)}&limit=${limit}`
    ),
  getHistorySummary: () => request("/api/history/summary"),
  getHistoryDetail: (analysisId) => request(`/api/history/${encodeURIComponent(analysisId)}`),
  clearHistory: () => request("/api/history", { method: "DELETE" }),
};
