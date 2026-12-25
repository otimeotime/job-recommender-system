"""FastAPI app. Run from the repo root:

    uvicorn api.main:app --reload

API docs at http://localhost:8000/docs. If the frontend has been built (web/dist), it is served
at / too, so one process is enough for a demo.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api import config, dw
from api.db import init_db
from api.routers import employer, info, jobs, recommend


@asynccontextmanager
async def lifespan(app):
    init_db()
    dw.sync_if_needed()  # the warehouse follows the jobs table even if jobs were loaded by another tool
    yield


app = FastAPI(title="Job Recommender API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

for module in (jobs, recommend, info, employer):
    app.include_router(module.router, prefix="/api")


@app.get("/api/health")
def health():
    return {"ok": True}


if config.FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        """Any other path is a page of the single-page app."""
        file = config.FRONTEND_DIST / path
        if path and file.is_file() and config.FRONTEND_DIST in file.resolve().parents:
            return FileResponse(file)
        return FileResponse(config.FRONTEND_DIST / "index.html")
