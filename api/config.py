"""Settings for the web API, read from environment variables or a .env file in the repo root.

DATABASE_URL   SQLite file by default; a PostgreSQL URL works the same way later.
RECOMMENDER    "mock" (default), or "package.module:ClassName" for the real model.
CORS_ORIGINS   Comma-separated frontend origins allowed to call the API.
MAX_UPLOAD_MB  Largest CV file accepted.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(ROOT / 'data' / 'app.db').as_posix()}")
RECOMMENDER = os.getenv("RECOMMENDER", "mock")
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "5"))
FRONTEND_DIST = ROOT / "web" / "dist"
