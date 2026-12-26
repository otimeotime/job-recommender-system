"""Start the web app. Run it with `uvicorn api.main:app --reload`; the list of addresses is then at
http://localhost:8000/docs. If the website is built (web/dist), it is served at
http://localhost:8000.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api import config, dw
from api.db import init_db
from api.recommender import get_recommender
from api.routers import employer, info, jobs, recommend


@asynccontextmanager
async def lifespan(app):
    """Usage: Prepare the database and the warehouse when the server starts.
    Input: app.
    Output: none (the server runs at yield).
    """
    init_db()
    get_recommender()  # loaded once here: a missing model file stops the start, and no user waits for it
    dw.sync_if_needed()  # the warehouse follows the jobs table even if jobs were loaded by another tool
    yield


app = FastAPI(title="Job Recommender API", version="0.1.0", lifespan=lifespan)  # the web application
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

for module in (jobs, recommend, info, employer):
    app.include_router(module.router, prefix="/api")


@app.get("/api/health")
def health():
    """Usage: Tell that the server is running.
    Input: none.
    Output: {"ok": True}.
    """
    return {"ok": True}


if config.FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        """Usage: Serve a file of the website, or its main page for any other path.
        Input: path.
        Output: the file.
        """
        file = config.FRONTEND_DIST / path
        if path and file.is_file() and config.FRONTEND_DIST in file.resolve().parents:
            return FileResponse(file)
        return FileResponse(config.FRONTEND_DIST / "index.html")
