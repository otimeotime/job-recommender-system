"""Tables and connection of the web database. The jobs table keeps the columns of jobs.parquet that
the website shows. Uploaded CVs are never stored.
"""
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine, Boolean, Index, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from api import config


def utcnow():
    """Usage: Give the current time.
    Input: none.
    Output: the time in UTC.
    """
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Parent class of all tables."""

    pass


class Job(Base):
    """Table of jobs, used by search and recommendations."""

    __tablename__ = "jobs"  # table name in the database

    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)  # unique id of the job
    source: Mapped[str] = mapped_column(String(32), default="")  # site the job came from
    company_key: Mapped[str] = mapped_column(String(256), default="", index=True)  # board name, identifies the company
    company_name: Mapped[str] = mapped_column(String(256), default="")  # name to show, "" if unknown
    title: Mapped[str] = mapped_column(String(512), default="")  # job title
    description: Mapped[str] = mapped_column(Text, default="")  # full text of the posting
    family: Mapped[str] = mapped_column(String(64), default="", index=True)  # job family, "" if not labelled
    department_raw: Mapped[str] = mapped_column(String(256), default="")  # department as written by the company
    location_raw: Mapped[str] = mapped_column(Text, default="")  # location as written by the company; can list many places
    locations: Mapped[list] = mapped_column(JSON, default=list)  # all locations of the merged postings
    country: Mapped[str] = mapped_column(String(8), default="", index=True)  # two-letter country code, "" if unknown
    region: Mapped[str] = mapped_column(String(16), default="")  # state or province code
    # remote, hybrid, onsite or unknown
    workplace_type: Mapped[str] = mapped_column(String(16), default="unknown", index=True)
    employment_type: Mapped[str] = mapped_column(String(32), default="unknown", index=True)  # full_time, contract, ...
    salary_min_year: Mapped[float | None] = mapped_column(Float, nullable=True)  # lowest yearly salary
    salary_max_year: Mapped[float | None] = mapped_column(Float, nullable=True)  # highest yearly salary
    salary_currency: Mapped[str] = mapped_column(String(8), default="")  # currency of the salary
    # time of posting, used for sorting
    posted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    n_postings: Mapped[int] = mapped_column(Integer, default=1)  # number of postings merged into this job
    url: Mapped[str] = mapped_column(String(1024), default="")  # link to the original posting
    # True if the job is open, used as a filter
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)


class Feedback(Base):
    """Table of the votes users give to recommended jobs."""

    __tablename__ = "feedback"  # table name in the database

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)  # row number
    request_id: Mapped[str] = mapped_column(String(64), default="", index=True)  # recommendation the vote belongs to
    job_id: Mapped[str] = mapped_column(String(128), index=True)  # job that was voted on
    vote: Mapped[int] = mapped_column(Integer)  # +1 relevant, -1 not relevant
    model_version: Mapped[str] = mapped_column(String(64), default="")  # model that recommended the job
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)  # time of the vote


class RecommendationLog(Base):
    """Table of past recommendations: filters and results, never the CV."""

    __tablename__ = "recommendation_log"  # table name in the database

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)  # unique id of the recommendation
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)  # time of the recommendation
    model_version: Mapped[str] = mapped_column(String(64), default="")  # model that was used
    filters: Mapped[dict] = mapped_column(JSON, default=dict)  # filters chosen by the user
    predicted_family: Mapped[str] = mapped_column(String(64), default="")  # job family guessed from the CV
    job_ids: Mapped[list] = mapped_column(JSON, default=list)  # recommended jobs, best first
    scores: Mapped[list] = mapped_column(JSON, default=list)  # score of each job in job_ids


class JobSubmission(Base):
    """Table of postings sent by employers: the original input and the result of each step."""

    __tablename__ = "job_submissions"  # table name in the database

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)  # row number
    batch_id: Mapped[str] = mapped_column(String(64), default="", index=True)  # one uploaded file
    # time the posting was sent
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    company_name: Mapped[str] = mapped_column(String(256), default="")  # company written in the posting
    title: Mapped[str] = mapped_column(String(512), default="")  # job title written in the posting
    raw: Mapped[dict] = mapped_column(JSON, default=dict)        # as sent, never changed
    status: Mapped[str] = mapped_column(String(16), default="processing")  # published|updated|rejected|duplicate|error
    message: Mapped[str] = mapped_column(String(512), default="")  # result or reason shown to the employer
    job_id: Mapped[str] = mapped_column(String(128), default="")  # id of the job in the jobs table
    steps: Mapped[list] = mapped_column(JSON, default=list)      # one entry per pipeline step


Index("ix_jobs_active_family_posted", Job.is_active, Job.family, Job.posted_at)


def _make_engine(url):
    """Usage: Connect to the database.
    Input: url (address of the database).
    Output: a database engine.
    """
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        # SQLite has no schemas: the warehouse tables (schema "dw", api/dw.py) sit in the one database
        return create_engine(url, connect_args={"check_same_thread": False}).execution_options(
            schema_translate_map={"dw": None})
    return create_engine(url, pool_pre_ping=True)


engine = _make_engine(config.DATABASE_URL)  # connection to the database, shared by the app
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)  # opens a new database session


def init_db(bind=None):
    """Usage: Create all tables that do not exist yet.
    Input: bind (engine, default the app's engine).
    Output: none.
    """
    bind = bind or engine
    import api.dw  # noqa: F401  (registers the warehouse tables)
    if bind.dialect.name == "postgresql":
        with bind.begin() as conn:
            conn.execute(text("CREATE SCHEMA IF NOT EXISTS dw"))
    Base.metadata.create_all(bind)


def get_session():
    """Usage: Open a database session for one web request.
    Input: none.
    Output: yields the session and closes it afterwards.
    """
    with SessionLocal() as session:
        yield session
