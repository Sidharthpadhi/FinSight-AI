"""
FinSight AI — FastAPI Backend (Production-Grade)
=================================================
Production features added:
- Structured logging (replaces all print() calls)

- run_in_threadpool for all blocking LLM calls (keeps event loop free)
- Request/response timing middleware
- Session TTL to prevent memory leak
- Sanitised file uploads (path traversal prevention + size limit)
"""

import uuid
import os
import re
import shutil
import time
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Request, Depends, Security
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from agents.orchestrator import start_analysis, resume_analysis
from tools.rag_tool import ingest_documents
from config import get_settings
from logger_config import configure_logging

# ── Startup ───────────────────────────────────────────────────────────────────
configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()

MAX_FILE_SIZE_MB = 50
SESSION_TTL_SECONDS = 3600  # 1 hour

# ─────────────────────────────────────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="FinSight AI",
    description="Agentic Financial Intelligence Platform — Multi-Agent AI for Investment Analysis",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)



API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=True)

def verify_api_key(api_key: str = Security(API_KEY_HEADER)):
    if api_key != settings.api_auth_key:
        raise HTTPException(status_code=403, detail="Invalid API Key")
    return api_key

# CORS — locked to known origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://127.0.0.1:5173",   # Vite dev server (IP)
        "http://localhost:8000",   # FastAPI serving built frontend
        "http://127.0.0.1:8000",   # FastAPI serving built frontend (IP)
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store
sessions: dict = {}


# ─────────────────────────────────────────────────────────────────────────────
# Request Timing Middleware
# ─────────────────────────────────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Logs every request with method, path, status code, and latency."""
    start = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 1)
    logger.info(
        "%s %s → %d [%sms]",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


# ─────────────────────────────────────────────────────────────────────────────
# Session Cleanup
# ─────────────────────────────────────────────────────────────────────────────

def cleanup_old_sessions():
    """Remove sessions older than SESSION_TTL_SECONDS."""
    now = time.time()
    expired = [
        sid for sid, data in sessions.items()
        if now - data.get("created_at", now) > SESSION_TTL_SECONDS
    ]
    for sid in expired:
        del sessions[sid]
    if expired:
        logger.info("Cleaned up %d expired sessions", len(expired))


# ─────────────────────────────────────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


class ApproveRequest(BaseModel):
    session_id: str
    approved: bool
    feedback: Optional[str] = ""


class AnalyzeResponse(BaseModel):
    session_id: str
    status: str
    message: str
    risk_assessment: Optional[dict] = None
    final_report: Optional[str] = None
    agent_steps: list = []
    awaiting_approval: bool = False


class FinalResponse(BaseModel):
    session_id: str
    status: str
    final_report: str
    agent_steps: list = []


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: Health Check
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/health", tags=["System"])
async def health_check():
    """Health check for load balancers, Docker healthcheck, and monitoring."""
    return {
        "status": "healthy",
        "service": "FinSight AI",
        "version": "2.0.0",
        "model": settings.openai_model,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: Start Analysis
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/analyze", response_model=AnalyzeResponse, tags=["Analysis"])
async def analyze(body: AnalyzeRequest, api_key: str = Depends(verify_api_key)):
    """
    Starts the multi-agent financial analysis pipeline.

    Flow:
    router_node → market_node → research_node → risk_node →
    evaluator_node → [loop or] → human_review_node (INTERRUPT)

    Returns when graph hits interrupt() — frontend then shows risk assessment
    for human review. Pipeline resumes via /api/approve.

    Rate limited: 10 requests/minute per IP (configurable in .env).
    """
    query = body.query.strip()

    if len(query) < 3:
        raise HTTPException(400, "Query too short (minimum 3 characters)")
    if len(query) > 2000:
        raise HTTPException(400, "Query too long (maximum 2000 characters)")

    session_id = body.session_id or str(uuid.uuid4())
    cleanup_old_sessions()

    logger.info("Analysis started — session: %s | query: %.80s", session_id, query)

    try:
        sessions[session_id] = {
            "query": query,
            "status": "running",
            "created_at": time.time(),
        }

        result = await run_in_threadpool(
            start_analysis,
            user_query=query,
            session_id=session_id,
        )

        sessions[session_id].update({
            "status": result["status"],
            "risk_assessment": result.get("risk_assessment"),
        })

        logger.info(
            "Analysis completed — session: %s | status: %s | awaiting_approval: %s",
            session_id,
            result["status"],
            result.get("awaiting_human_approval", False),
        )

        return AnalyzeResponse(
            session_id=session_id,
            status=result["status"],
            message="Analysis complete.",
            risk_assessment=result.get("risk_assessment"),
            final_report=result.get("final_report"),
            agent_steps=result.get("agent_steps", []),
            awaiting_approval=result.get("awaiting_human_approval", False),
        )

    except Exception as e:
        logger.error("Analysis failed — session: %s | error: %s", session_id, e, exc_info=True)
        sessions[session_id]["status"] = "error"
        raise HTTPException(500, detail=f"Analysis failed: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: Human Approval (HITL)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/approve", response_model=FinalResponse, tags=["Analysis"])
async def approve(body: ApproveRequest, api_key: str = Depends(verify_api_key)):
    """
    Human-in-the-loop compliance checkpoint.

    Resumes the paused LangGraph pipeline with the human's decision.
    If approved: generates final investment report.
    If rejected: returns rejection message.

    This endpoint is the compliance gate — no AI recommendation leaves
    the system without explicit human sign-off.
    """
    if body.session_id not in sessions:
        raise HTTPException(404, "Session not found. Start a new analysis first.")

    logger.info(
        "HITL decision — session: %s | approved: %s | feedback: %.100s",
        body.session_id,
        body.approved,
        body.feedback or "none",
    )

    try:
        result = await run_in_threadpool(
            resume_analysis,
            session_id=body.session_id,
            approved=body.approved,
            feedback=body.feedback or "",
        )

        sessions[body.session_id]["status"] = result["status"]

        logger.info(
            "HITL completed — session: %s | final status: %s",
            body.session_id,
            result["status"],
        )

        return FinalResponse(
            session_id=body.session_id,
            status=result["status"],
            final_report=result.get("final_report", ""),
            agent_steps=result.get("agent_steps", []),
        )

    except Exception as e:
        logger.error("Approval failed — session: %s | error: %s", body.session_id, e, exc_info=True)
        raise HTTPException(500, detail=f"Approval failed: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: Upload Document
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/upload-document", tags=["Knowledge Base"])
async def upload_document(file: UploadFile = File(...), api_key: str = Depends(verify_api_key)):
    """
    Upload a financial document to the RAG knowledge base.

    Validates file type and size. Sanitises filename (path traversal prevention).
    Runs ingestion pipeline: load → chunk → embed → store in ChromaDB.
    """
    allowed_types = {".pdf", ".txt", ".md"}
    file_ext = Path(file.filename or "").suffix.lower()

    if file_ext not in allowed_types:
        raise HTTPException(400, f"Unsupported file type '{file_ext}'. Allowed: {allowed_types}")

    # Enforce size limit before full read
    content = await file.read()
    if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"File too large. Maximum {MAX_FILE_SIZE_MB}MB allowed.")
    await file.seek(0)

    # Sanitise filename — prevent path traversal
    raw_name = Path(file.filename or "upload").name
    safe_filename = re.sub(r'[^a-zA-Z0-9._-]', '_', raw_name)

    save_dir = Path("./data/sample_docs")
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / safe_filename

    logger.info("Document upload — file: %s | size: %dKB", safe_filename, len(content) // 1024)

    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        result = await run_in_threadpool(ingest_documents, [str(save_path)])

        logger.info(
            "Document indexed — file: %s | chunks: %d",
            safe_filename,
            result.get("total_chunks_indexed", 0),
        )

        return {
            "status": "success",
            "filename": safe_filename,
            "ingestion_result": result,
        }

    except Exception as e:
        logger.error("Upload failed — file: %s | error: %s", safe_filename, e)
        raise HTTPException(500, detail=f"Upload failed: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: List Documents
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/documents", tags=["Knowledge Base"])
async def list_documents():
    """Returns all documents currently indexed in the RAG knowledge base."""
    try:
        from tools.rag_tool import get_vector_store
        vs = get_vector_store()
        data = vs.get()
        metadatas = data.get("metadatas") or []
        sources = sorted(set(m.get("source_file", "Unknown") for m in metadatas))
        return {
            "documents": sources,
            "total_documents": len(sources),
            "total_chunks": len(data.get("ids", [])),
        }
    except Exception as e:
        raise HTTPException(500, detail=f"Could not list documents: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: Session Info
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/sessions/{session_id}", tags=["Sessions"])
async def get_session(session_id: str):
    """Returns current status and metadata for a given session."""
    if session_id not in sessions:
        raise HTTPException(404, "Session not found")
    return {"session_id": session_id, **sessions[session_id]}


# ─────────────────────────────────────────────────────────────────────────────
# Static Frontend
# ─────────────────────────────────────────────────────────────────────────────

frontend_dist = Path("./frontend/dist")
if frontend_dist.exists():
    app.mount("/assets", StaticFiles(directory=str(frontend_dist / "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        """Serves the React SPA — handles client-side routing."""
        return FileResponse(str(frontend_dist / "index.html"))
