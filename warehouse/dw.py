#!/usr/bin/env python3
"""Data warehouse: a star schema of the job postings, for analysis.

    python -m warehouse.dw          # build it (a few seconds)

Reads  data/preprocessed/jobs/08_final/jobs.parquet
Writes data/warehouse/warehouse.db     SQLite database with the five tables below
       data/warehouse/load_log.json    row counts, checks and timing

One fact table (one row per job) and four dimension tables (what a job is counted by):

    dim_company        company_key, company_name
    dim_family         one row per job family (pipeline/families.py), "" = not labelled
    dim_country        one row per country code, "" = unknown
    dim_date           one row per posting day: year, quarter, month
    fact_job_posting   one row per job: a key into each dimension, workplace, employment, salary

The tables and columns are those of api/dw.py on the feature/web branch, so a query written for
one works on the other. There the warehouse is filled from the web app's jobs table; here it is
filled from the final job table of preprocessing (J7). Titles and descriptions stay in
jobs.parquet: the warehouse holds what is counted, and job_id leads back to the text.

The warehouse is always rebuilt in full. The new database replaces the old one only
when it is complete and checked, so the website never sees a half-filled warehouse.

To use PostgreSQL instead, set WAREHOUSE_URL (postgresql+psycopg://user:password@host/db). The
tables then live in their own schema, dw. SQLite has no schemas, so there they have no prefix.
"""
import os
import shutil
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import (Boolean, Date, Float, ForeignKey, Integer, String, create_engine, delete, func, insert,
                        select, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import NullPool

from pipeline.stage import Timer, write_log

JOBS_FILE = Path("data/preprocessed/jobs/08_final/jobs.parquet")
DB_FILE = Path("data/warehouse/warehouse.db")
SCHEMA = "dw"
BATCH = 5000

# The columns the warehouse needs. Descriptions are left out: they are most of the file's size.
COLUMNS = ["job_id", "source", "company_key", "company_name", "family", "country", "workplace_type",
           "employment_type", "salary_min_year", "salary_max_year", "salary_currency", "posted_at", "n_postings"]


# ---------- tables --------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class DimCompany(Base):
    __tablename__ = "dim_company"
    __table_args__ = {"schema": SCHEMA}
    company_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_key: Mapped[str] = mapped_column(String(256), unique=True)
    company_name: Mapped[str] = mapped_column(String(256), default="")


class DimFamily(Base):
    __tablename__ = "dim_family"
    __table_args__ = {"schema": SCHEMA}
    family_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)


class DimCountry(Base):
    __tablename__ = "dim_country"
    __table_args__ = {"schema": SCHEMA}
    country_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(8), unique=True)


class DimDate(Base):
    __tablename__ = "dim_date"
    __table_args__ = {"schema": SCHEMA}
    date_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)  # yyyymmdd
    day: Mapped[date] = mapped_column(Date)
    year: Mapped[int] = mapped_column(Integer)
    quarter: Mapped[int] = mapped_column(Integer)
    month: Mapped[int] = mapped_column(Integer)
    month_key: Mapped[str] = mapped_column(String(7), index=True)  # "YYYY-MM"


class FactJobPosting(Base):
    __tablename__ = "fact_job_posting"
    __table_args__ = {"schema": SCHEMA}
    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.dim_company.company_id"), index=True)
    family_id: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.dim_family.family_id"), index=True)
    country_id: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.dim_country.country_id"), index=True)
    posted_date_id: Mapped[int | None] = mapped_column(ForeignKey(f"{SCHEMA}.dim_date.date_id"), index=True)
    source: Mapped[str] = mapped_column(String(32), default="")
    workplace_type: Mapped[str] = mapped_column(String(16), default="unknown")
    employment_type: Mapped[str] = mapped_column(String(32), default="unknown")
    salary_min_year: Mapped[float | None] = mapped_column(Float)
    salary_max_year: Mapped[float | None] = mapped_column(Float)
    salary_currency: Mapped[str] = mapped_column(String(8), default="")
    n_postings: Mapped[int] = mapped_column(Integer, default=1)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)


TABLES = [DimCompany, DimFamily, DimCountry, DimDate, FactJobPosting]  # dimensions before the fact


# ---------- connection ----------------------------------------------------------------------

def sqlite_engine(path):
    # NullPool closes the file after each use, so a rebuild can replace it while the website runs
    return create_engine(f"sqlite:///{Path(path).as_posix()}", poolclass=NullPool).execution_options(
        schema_translate_map={SCHEMA: None})


def open_warehouse():
    """Engine for reading. Raises FileNotFoundError when the warehouse has not been built."""
    if url := os.getenv("WAREHOUSE_URL"):
        return create_engine(url)
    if not DB_FILE.exists():
        raise FileNotFoundError(DB_FILE)
    return sqlite_engine(DB_FILE)


def built_at():
    """A value that changes when the SQLite file is rebuilt, for caching. None for PostgreSQL."""
    return DB_FILE.stat().st_mtime if DB_FILE.exists() and not os.getenv("WAREHOUSE_URL") else None


# ---------- build ---------------------------------------------------------------------------

def make_star(jobs):
    """Split the flat job table into {table: frame}, replacing repeated values by keys."""
    jobs = jobs.copy()
    for c in ["source", "company_key", "company_name", "family", "country", "salary_currency"]:
        jobs[c] = jobs[c].astype(object).fillna("")
    for c in ["workplace_type", "employment_type"]:
        jobs[c] = jobs[c].astype(object).fillna("").replace("", "unknown")

    def dimension(key, id_column, name_column):
        values = sorted(jobs[key].unique())
        return pd.DataFrame({id_column: range(1, len(values) + 1), name_column: values})

    companies = dimension("company_key", "company_id", "company_key")
    # Only Greenhouse gives a display name; max() picks it over the empty string
    companies["company_name"] = companies["company_key"].map(jobs.groupby("company_key")["company_name"].max())
    families = dimension("family", "family_id", "name")
    countries = dimension("country", "country_id", "code")

    posted = pd.to_datetime(jobs["posted_at"], utc=True)
    date_id = (posted.dt.year * 10000 + posted.dt.month * 100 + posted.dt.day).astype("Int64")
    days = pd.Series(sorted(posted.dropna().dt.date.unique()), dtype=object)
    dates = pd.DataFrame({"date_id": [d.year * 10000 + d.month * 100 + d.day for d in days], "day": days,
                          "year": [d.year for d in days], "quarter": [(d.month - 1) // 3 + 1 for d in days],
                          "month": [d.month for d in days], "month_key": [f"{d:%Y-%m}" for d in days]})

    fact = pd.DataFrame({
        "job_id": jobs["job_id"],
        "company_id": jobs["company_key"].map(companies.set_index("company_key")["company_id"]),
        "family_id": jobs["family"].map(families.set_index("name")["family_id"]),
        "country_id": jobs["country"].map(countries.set_index("code")["country_id"]),
        "posted_date_id": date_id,
        **{c: jobs[c] for c in ["source", "workplace_type", "employment_type", "salary_min_year",
                                "salary_max_year", "salary_currency"]},
        "n_postings": jobs["n_postings"].fillna(1).astype(int),
        "is_active": True,  # every collected posting was open when it was collected
    })
    return dict(zip(TABLES, [companies, families, countries, dates, fact]))


def fill(engine, star):
    """Create the tables if needed and replace their contents, in one transaction."""
    with engine.begin() as conn:
        if engine.dialect.name == "postgresql":
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}"))
        Base.metadata.create_all(conn)
        for table in reversed(TABLES):
            conn.execute(delete(table))
        for table, frame in star.items():
            for start in range(0, len(frame), BATCH):
                part = frame.iloc[start:start + BATCH].astype(object)
                conn.execute(insert(table), part.where(part.notna(), None).to_dict("records"))


def check(engine, n_jobs):
    """Row counts per table. Fails if a job was lost, or has a key that is in no dimension."""
    posting = flat()
    with engine.connect() as conn:
        rows = {t.__tablename__: conn.scalar(select(func.count()).select_from(t)) for t in TABLES}
        joined = conn.scalar(select(func.count()).select_from(posting))
        undated = conn.scalar(select(func.count()).select_from(posting).where(posting.c.posted_day.is_(None)))
    if not rows["fact_job_posting"] == joined == n_jobs:
        raise ValueError(f"{n_jobs:,} jobs read, {rows['fact_job_posting']:,} loaded, {joined:,} after the joins")
    return {"rows": rows, "jobs_without_a_date": undated}


def build(jobs, db_file=None):
    """Load a job table into the warehouse; returns the counts."""
    star = make_star(jobs)
    if db_file is None and (url := os.getenv("WAREHOUSE_URL")):
        engine = create_engine(url)
        fill(engine, star)
        return check(engine, len(jobs))
    db_file = Path(db_file or DB_FILE)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    part = db_file.with_name(db_file.name + ".part")
    # Built in the system's temporary folder, then copied: SQLite makes many small writes, which
    # are slow on a Windows drive seen from WSL (/mnt/d)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / db_file.name
        engine = sqlite_engine(local)
        fill(engine, star)
        counts = check(engine, len(jobs))
        shutil.copyfile(local, part)
    os.replace(part, db_file)
    return counts


# ---------- query ---------------------------------------------------------------------------

def flat():
    """The star joined back into one row per job: the starting point of every statistic."""
    F = FactJobPosting
    return (select(F.job_id, F.is_active, F.source, F.workplace_type, F.employment_type, F.salary_min_year,
                   F.salary_max_year, F.salary_currency, DimFamily.name.label("family"),
                   DimCountry.code.label("country"), DimCompany.company_key, DimCompany.company_name,
                   DimDate.day.label("posted_day"), DimDate.month_key.label("month"))
            .join(DimFamily, DimFamily.family_id == F.family_id)
            .join(DimCountry, DimCountry.country_id == F.country_id)
            .join(DimCompany, DimCompany.company_id == F.company_id)
            .outerjoin(DimDate, DimDate.date_id == F.posted_date_id)  # outer: some jobs have no date
            .subquery("posting"))


def main():
    timer = Timer()
    if not JOBS_FILE.exists():
        raise SystemExit(f"{JOBS_FILE} not found: see \"Getting the data\" in README.md")
    counts = build(pd.read_parquet(JOBS_FILE, columns=COLUMNS))
    output = "WAREHOUSE_URL (PostgreSQL)" if os.getenv("WAREHOUSE_URL") else str(DB_FILE)
    log = {"input": str(JOBS_FILE), "output": output, **counts, **timer.stamp()}
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_log(DB_FILE.parent / "load_log.json", log)
    for table, n in counts["rows"].items():
        print(f"{table:<18}{n:>9,} rows")
    print(f"Warehouse written to {output} in {log['seconds']} s")
    return log


if __name__ == "__main__":
    main()
