"""
FinSight AI — Application Entry Point
=======================================
Run this file to start the FastAPI backend server.

Usage:
    python run.py

The server will start at http://localhost:8000
- API docs available at: http://localhost:8000/docs
- Frontend runs separately at: http://localhost:5173 (npm run dev)
"""

import uvicorn
from config import get_settings

settings = get_settings()

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════╗
║           FinSight AI — Starting Up                  ║
║                                                      ║
║  Backend API:  http://localhost:8000                 ║
║  API Docs:     http://localhost:8000/docs            ║
║  Frontend:     cd frontend && npm run dev            ║
╚══════════════════════════════════════════════════════╝
    """)

    uvicorn.run(
        "api.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,   # Hot reload in dev mode
        log_level="info",
    )
