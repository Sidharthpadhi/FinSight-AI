/**
 *API Service Layer
 * ----------------------------------------
 * All HTTP calls to the FastAPI backend live here.
 * Components import these functions instead of calling fetch/axios directly.
 * This is the "service layer" pattern — separation of concerns.
 */
import axios from "axios";
import API_BASE from "./config";

// Default timeout: 3 min for most requests (upload, health, etc.)
// Ollama local inference is much slower than OpenAI — each agent step ~30-90s.
const DEFAULT_TIMEOUT = 180_000;   // 3 minutes
const ANALYZE_TIMEOUT = 600_000;   // 10 minutes — full 5-agent pipeline with local LLM

const api = axios.create({
  baseURL: API_BASE,
  timeout: DEFAULT_TIMEOUT,
  headers: {
    "Content-Type": "application/json",
    "X-API-Key": "finsight-secret-key-123",
  },
});


/** Start a multi-agent analysis pipeline.
 * Uses extended timeout — Ollama local models run 5 agents sequentially,
 * each taking 30-90s inference time. Total: 3-8 minutes is normal. */
export const startAnalysis = (query, sessionId = null) =>
  api.post("/api/analyze", { query, session_id: sessionId }, { timeout: ANALYZE_TIMEOUT }).then((r) => r.data);

/** Submit human approval or rejection (HITL) */
export const submitApproval = (sessionId, approved, feedback = "") =>
  api.post("/api/approve", { session_id: sessionId, approved, feedback }).then((r) => r.data);

/** Upload a document to the RAG knowledge base */
export const uploadDocument = (file) => {
  const form = new FormData();
  form.append("file", file);

  // Use axios directly instead of the 'api' instance.
  // The 'api' instance forces Content-Type: application/json globally,
  // which prevents the browser from setting the multipart/form-data boundary.
  return axios.post(`${API_BASE}/api/upload-document`, form, {
    headers: {
      "X-API-Key": "finsight-secret-key-123",
    }
  }).then((r) => r.data);
};

/** Health check */
export const checkHealth = () =>
  api.get("/api/health").then((r) => r.data);
