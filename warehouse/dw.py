#!/usr/bin/env python3
"""Build the data warehouse: one table of jobs linked to company, family, country and date tables.
Run it with `python -m warehouse.dw`; it reads the final job table and writes
data/warehouse/warehouse.db. Set WAREHOUSE_URL to use PostgreSQL instead of SQLite.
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

JOBS_FILE = Path("data/preprocessed/jobs/08_final/jobs.parquet")  # final job table, the input
DB_FILE = Path("data/warehouse/warehouse.db")  # SQLite database, the output
SCHEMA = "dw"  # schema name of the tables in PostgreSQL
BATCH = 5000  # rows inserted at a time

COLUMNS = [  # columns read from JOBS_FILE
    "job_id", "source", "company_key", "company_name", "family", "country", "workplace_type",
    "employment_type", "salary_min_year", "salary_max_year", "salary_currency", "posted_at", "n_postings"]


# ---------- tables --------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Parent class of all tables."""

    pass


class DimCompany(Base):
    """Table of companies."""

    __tablename__ = "dim_company"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    company_id: Mapped[int] = mapped_column(Integer, primary_key=True)  # row number, used by the fact table
    company_key: Mapped[str] = mapped_column(String(256), unique=True)  # board name, identifies the company
    company_name: Mapped[str] = mapped_column(String(256), default="")  # name to show, "" if unknown


class DimFamily(Base):
    """Table of job families."""

    __tablename__ = "dim_family"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    family_id: Mapped[int] = mapped_column(Integer, primary_key=True)  # row number, used by the fact table
    name: Mapped[str] = mapped_column(String(64), unique=True)  # family name, "" if not labelled


class DimCountry(Base):
    """Table of countries."""

    __tablename__ = "dim_country"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    country_id: Mapped[int] = mapped_column(Integer, primary_key=True)  # row number, used by the fact table
    code: Mapped[str] = mapped_column(String(8), unique=True)  # two-letter country code, "" if unknown


class DimDate(Base):
    """Table of posting days."""

    __tablename__ = "dim_date"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    date_id: Mapped[int] = mapped_column(  # the day as yyyymmdd, used by the fact table
        Integer, primary_key=True, autoincrement=False)
    day: Mapped[date] = mapped_column(Date)  # the full date
    year: Mapped[int] = mapped_column(Integer)  # year, for grouping
    quarter: Mapped[int] = mapped_column(Integer)  # quarter 1-4, for grouping
    month: Mapped[int] = mapped_column(Integer)  # month 1-12, for grouping
    month_key: Mapped[str] = mapped_column(String(7), index=True)  # "YYYY-MM", for counts per month


class FactJobPosting(Base):
    """Main table, one row per job."""

    __tablename__ = "fact_job_posting"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)  # job id, leads back to the job text
    company_id: Mapped[int] = mapped_column(  # link to the company
        ForeignKey(f"{SCHEMA}.dim_company.company_id"), index=True)
    family_id: Mapped[int] = mapped_column(  # link to the job family
        ForeignKey(f"{SCHEMA}.dim_family.family_id"), index=True)
    country_id: Mapped[int] = mapped_column(  # link to the country
        ForeignKey(f"{SCHEMA}.dim_country.country_id"), index=True)
    posted_date_id: Mapped[int | None] = mapped_column(  # link to the posting day, empty if unknown
        ForeignKey(f"{SCHEMA}.dim_date.date_id"), index=True)
    source: Mapped[str] = mapped_column(String(32), default="")  # site the job came from
    workplace_type: Mapped[str] = mapped_column(String(16), default="unknown")  # remote, hybrid, onsite or unknown
    employment_type: Mapped[str] = mapped_column(String(32), default="unknown")  # full_time, contract, ...
    salary_min_year: Mapped[float | None] = mapped_column(Float)  # lowest yearly salary
    salary_max_year: Mapped[float | None] = mapped_column(Float)  # highest yearly salary
    salary_currency: Mapped[str] = mapped_column(String(8), default="")  # currency of the salary
    n_postings: Mapped[int] = mapped_column(Integer, default=1)  # number of postings merged into this job
    is_active: Mapped[bool] = mapped_column(  # True if the job is open, used as a filter
        Boolean, default=True, index=True)


TABLES = [DimCompany, DimFamily, DimCountry, DimDate, FactJobPosting]  # all tables, dimensions before the fact table


# ---------- connection ----------------------------------------------------------------------

def sqlite_engine(path):
    """Usage: Connect to a SQLite file.
    Input: path (the database file).
    Output: a database engine.
    """
    # NullPool closes the file after each use, so a rebuild can replace it while it is being read
    return create_engine(f"sqlite:///{Path(path).as_posix()}", poolclass=NullPool).execution_options(
        schema_translate_map={SCHEMA: None})


def open_warehouse():
    """Usage: Connect to the warehouse for reading.
    Input: none.
    Output: a database engine; raises FileNotFoundError if the warehouse is not built.
    """
    if url := os.getenv("WAREHOUSE_URL"):
        return create_engine(url)
    if not DB_FILE.exists():
        raise FileNotFoundError(DB_FILE)
    return sqlite_engine(DB_FILE)


def built_at():
    """Usage: Tell when the warehouse was built, so cached data can be refreshed.
    Input: none.
    Output: the file time, or None for PostgreSQL or a missing file.
    """
    return DB_FILE.stat().st_mtime if DB_FILE.exists() and not os.getenv("WAREHOUSE_URL") else None


# ---------- build ---------------------------------------------------------------------------

def make_star(jobs):
    """Usage: Split the job table into the warehouse tables.
    Input: jobs (the job table).
    Output: a dict of table class -> rows.
    """
    jobs = jobs.copy()
    for c in ["source", "company_key", "company_name", "family", "country", "salary_currency"]:
        jobs[c] = jobs[c].astype(object).fillna("")
    for c in ["workplace_type", "employment_type"]:
        jobs[c] = jobs[c].astype(object).fillna("").replace("", "unknown")

    def dimension(key, id_column, name_column):
        """Usage: Make a small table with one row per distinct value.
        Input: key (column to read), id_column and name_column (names of the new columns).
        Output: the new table.
        """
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
    """Usage: Create the tables and replace their contents.
    Input: engine (database), star (output of make_star).
    Output: none.
    """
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
    """Usage: Check that no job was lost while loading.
    Input: engine (database), n_jobs (expected number of jobs).
    Output: a dict of row counts; raises ValueError if they do not match.
    """
    posting = flat()
    with engine.connect() as conn:
        rows = {t.__tablename__: conn.scalar(select(func.count()).select_from(t)) for t in TABLES}
        joined = conn.scalar(select(func.count()).select_from(posting))
        undated = conn.scalar(select(func.count()).select_from(posting).where(posting.c.posted_day.is_(None)))
    if not rows["fact_job_posting"] == joined == n_jobs:
        raise ValueError(f"{n_jobs:,} jobs read, {rows['fact_job_posting']:,} loaded, {joined:,} after the joins")
    return {"rows": rows, "jobs_without_a_date": undated}


def build(jobs, db_file=None):
    """Usage: Load a job table into the warehouse.
    Input: jobs (the job table), db_file (where to write, default DB_FILE).
    Output: a dict of row counts.
    """
    star = make_star(jobs)
    if db_file is None and (url := os.getenv("WAREHOUSE_URL")):
        engine = create_engine(url)
        fill(engine, star)
        return check(engine, len(jobs))
    db_file = Path(db_file or DB_FILE)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    part = db_file.with_name(db_file.name + ".part")
    # Built in a temporary folder, then copied: SQLite is slow on a Windows drive seen from WSL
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
    """Usage: Join all tables back into one row per job, the base of every statistic.
    Input: none.
    Output: an SQL subquery.
    """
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
    """Usage: Build the warehouse from JOBS_FILE and write a log.
    Input: none.
    Output: the log as a dict.
    """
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
