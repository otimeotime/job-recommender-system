"""Database tables and session for the web app.

The jobs table keeps the columns of the team's jobs.parquet that the web shows (see the data
dictionary in docs/preprocessing_report.md, section 6), plus is_active for jobs that are no
longer listed. Uploaded CVs are never stored: recommendation_log keeps only filters and results.
"""
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine, Boolean, Index, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from api import config


def utcnow():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source: Mapped[str] = mapped_column(String(32), default="")
    company_key: Mapped[str] = mapped_column(String(256), default="", index=True)
    company_name: Mapped[str] = mapped_column(String(256), default="")
    title: Mapped[str] = mapped_column(String(512), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    family: Mapped[str] = mapped_column(String(64), default="", index=True)
    department_raw: Mapped[str] = mapped_column(String(256), default="")
    location_raw: Mapped[str] = mapped_column(String(512), default="")
    locations: Mapped[list] = mapped_column(JSON, default=list)
    country: Mapped[str] = mapped_column(String(8), default="", index=True)
    region: Mapped[str] = mapped_column(String(16), default="")
    workplace_type: Mapped[str] = mapped_column(String(16), default="unknown", index=True)
    employment_type: Mapped[str] = mapped_column(String(32), default="unknown", index=True)
    salary_min_year: Mapped[float | None] = mapped_column(Float, nullable=True)
    salary_max_year: Mapped[float | None] = mapped_column(Float, nullable=True)
    salary_currency: Mapped[str] = mapped_column(String(8), default="")
    posted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    n_postings: Mapped[int] = mapped_column(Integer, default=1)
    url: Mapped[str] = mapped_column(String(1024), default="")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    job_id: Mapped[str] = mapped_column(String(128), index=True)
    vote: Mapped[int] = mapped_column(Integer)  # +1 relevant, -1 not relevant
    model_version: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RecommendationLog(Base):
    __tablename__ = "recommendation_log"

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    model_version: Mapped[str] = mapped_column(String(64), default="")
    filters: Mapped[dict] = mapped_column(JSON, default=dict)
    predicted_family: Mapped[str] = mapped_column(String(64), default="")
    job_ids: Mapped[list] = mapped_column(JSON, default=list)
    scores: Mapped[list] = mapped_column(JSON, default=list)


class JobSubmission(Base):
    """A posting sent by an employer (form or file row): the raw input and what the pipeline did."""
    __tablename__ = "job_submissions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(String(64), default="", index=True)  # one uploaded file
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    company_name: Mapped[str] = mapped_column(String(256), default="")
    title: Mapped[str] = mapped_column(String(512), default="")
    raw: Mapped[dict] = mapped_column(JSON, default=dict)        # as sent, never changed
    status: Mapped[str] = mapped_column(String(16), default="processing")  # published|updated|rejected|duplicate|error
    message: Mapped[str] = mapped_column(String(512), default="")
    job_id: Mapped[str] = mapped_column(String(128), default="")
    steps: Mapped[list] = mapped_column(JSON, default=list)      # one entry per pipeline step


Index("ix_jobs_active_family_posted", Job.is_active, Job.family, Job.posted_at)


def _make_engine(url):
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        # SQLite has no schemas: the warehouse tables (schema "dw", api/dw.py) sit in the one database
        return create_engine(url, connect_args={"check_same_thread": False}).execution_options(
            schema_translate_map={"dw": None})
    return create_engine(url, pool_pre_ping=True)


engine = _make_engine(config.DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db(bind=None):
    bind = bind or engine
    import api.dw  # noqa: F401  (registers the warehouse tables)
    if bind.dialect.name == "postgresql":
        with bind.begin() as conn:
            conn.execute(text("CREATE SCHEMA IF NOT EXISTS dw"))
    Base.metadata.create_all(bind)


def get_session():
    """FastAPI dependency: one session per request."""
    with SessionLocal() as session:
        yield session
