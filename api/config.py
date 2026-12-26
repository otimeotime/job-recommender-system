"""Settings of the web app. They are read from environment variables or from a .env file in the
project folder; .env.example lists them.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent  # project folder, used to build the other paths
load_dotenv(ROOT / ".env")

# address of the database, a SQLite file by default
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(ROOT / 'data' / 'app.db').as_posix()}")
# model to use: "mock" or "package.module:ClassName"
RECOMMENDER = os.getenv("RECOMMENDER", "recommender.tfidf.online:TfidfRecommender")
# websites allowed to call the API
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "5"))  # largest uploaded file accepted, in MB
FRONTEND_DIST = ROOT / "web" / "dist"  # folder of the built website, served by main.py
