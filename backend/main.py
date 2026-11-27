"""PRISM Backend Server Entry Point."""

from __future__ import annotations

import os
from pathlib import Path
import uvicorn
from fastapi.staticfiles import StaticFiles

from prism.studio.api import app, PHOTOS_DIR, AUDIO_DIR

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists() and not any(r.path == "/assets" for r in app.routes if hasattr(r, "path")):
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend_assets")


def main():
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "127.0.0.1")
    uvicorn.run("backend.main:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    main()
