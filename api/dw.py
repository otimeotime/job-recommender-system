"""Data warehouse: a star schema of the job postings, for analysis (the Stats page reads it).

    python -m api.dw            # rebuild the warehouse from the jobs table

On PostgreSQL the tables live in their own schema, `dw`, next to the app's tables (`public`):

    dw.dim_company   one row per company (company_key, company_name)
    dw.dim_family    one row per job family (pipeline/families.py), "" = not labelled
    dw.dim_country   one row per country code, "" = unknown
    dw.dim_date      one row per posting day (yyyymmdd key, year, quarter, month)
    dw.fact_job_posting   one row per job: the keys above + workplace, employment, salary, ...

The jobs table stays the app's working table (search, detail, recommendations). The warehouse is
filled from it: in full by rebuild() after a bulk load (seed_demo, load_jobs), and one job at a
time by load_jobs() when an employer posts a job (api/ingest.py). SQLite (tests, local runs) has
no schemas, so there the same tables sit in the one database.
"""
from datetime import date

from sqlalchemy import Boolean, Date, Float, ForeignKey, Integer, String, delete, func, select
from sqlalchemy.orm import Mapped, mapped_column

from api.db import Base, Job, SessionLocal, engine, init_db

SCHEMA = "dw"
BATCH = 5000


class DimCompany(Base):
    __tablename__ = "dim_company"
    __table_args__ = {"schema": SCHEMA}
    company_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_key: Mapped[str] = mapped_column(String(256), unique=True)
    company_name: Mapped[str] = mapped_column(String(256), default="")


class DimFamily(Base):
    __tablename__ = "dim_family"
    __table_args__ = {"schema": SCHEMA}
    family_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)


class DimCountry(Base):
    __tablename__ = "dim_country"
    __table_args__ = {"schema": SCHEMA}
    country_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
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
    posted_date_id: Mapped[int | None] = mapped_column(ForeignKey(f"{SCHEMA}.dim_date.date_id"), nullable=True, index=True)
    source: Mapped[str] = mapped_column(String(32), default="")
    workplace_type: Mapped[str] = mapped_column(String(16), default="unknown")
    employment_type: Mapped[str] = mapped_column(String(32), default="unknown")
    salary_min_year: Mapped[float | None] = mapped_column(Float, nullable=True)
    salary_max_year: Mapped[float | None] = mapped_column(Float, nullable=True)
    salary_currency: Mapped[str] = mapped_column(String(8), default="")
    n_postings: Mapped[int] = mapped_column(Integer, default=1)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)


def create_schema(bind=None):
    """Create the dw schema (PostgreSQL only) and the warehouse tables; init_db does both."""
    init_db(bind or engine)


class _Dims:
    """Get-or-create dimension keys, cached for one load."""

    def __init__(self, session):
        self.s = session
        self.cache = {}

    def _get(self, model, column, value, **extra):
        key = (model, value)
        if key not in self.cache:
            found = self.s.scalar(select(model).where(getattr(model, column) == value))
            if found is None:
                found = model(**{column: value}, **extra)
                self.s.add(found)
                self.s.flush()
            elif extra.get("company_name") and not found.company_name:
                found.company_name = extra["company_name"]
            self.cache[key] = found
        return self.cache[key]

    def company(self, key, name):
        return self._get(DimCompany, "company_key", key or "", company_name=name or "").company_id

    def family(self, name):
        return self._get(DimFamily, "name", name or "").family_id

    def country(self, code):
        return self._get(DimCountry, "code", code or "").country_id

    def day(self, moment):
        if moment is None:
            return None
        d = moment.date()
        date_id = d.year * 10000 + d.month * 100 + d.day
        if ("date", date_id) not in self.cache:
            if self.s.get(DimDate, date_id) is None:
                self.s.add(DimDate(date_id=date_id, day=d, year=d.year, quarter=(d.month - 1) // 3 + 1,
                                   month=d.month, month_key=f"{d.year:04d}-{d.month:02d}"))
                self.s.flush()
            self.cache["date", date_id] = date_id
        return date_id


def _fact(job: Job, dims: _Dims):
    return dict(job_id=job.job_id, company_id=dims.company(job.company_key, job.company_name),
                family_id=dims.family(job.family), country_id=dims.country(job.country),
                posted_date_id=dims.day(job.posted_at), source=job.source,
                workplace_type=job.workplace_type or "unknown", employment_type=job.employment_type or "unknown",
                salary_min_year=job.salary_min_year, salary_max_year=job.salary_max_year,
                salary_currency=job.salary_currency or "", n_postings=job.n_postings or 1, is_active=job.is_active)


def load_jobs(session, jobs, dims=None):
    """Insert or update the fact rows of these jobs (the caller commits)."""
    dims = dims or _Dims(session)
    for job in jobs:
        session.merge(FactJobPosting(**_fact(job, dims)))


def rebuild(session=None):
    """Empty the fact table and fill it again from the jobs table. Returns the row count."""
    own = session is None
    session = session or SessionLocal()
    try:
        create_schema(session.get_bind())
        session.execute(delete(FactJobPosting))
        dims, n, last = _Dims(session), 0, ""
        while True:
            batch = session.scalars(select(Job).where(Job.job_id > last).order_by(Job.job_id).limit(BATCH)).all()
            if not batch:
                break
            session.add_all(FactJobPosting(**_fact(j, dims)) for j in batch)
            session.flush()
            n += len(batch)
            last = batch[-1].job_id
        session.commit()
        return n
    finally:
        if own:
            session.close()


def sync_if_needed():
    """Rebuild when the warehouse does not hold every job (e.g. jobs loaded by another tool)."""
    create_schema()
    with SessionLocal() as session:
        jobs = session.scalar(select(func.count()).select_from(Job))
        facts = session.scalar(select(func.count()).select_from(FactJobPosting))
        if jobs != facts:
            rebuild(session)


def flat():
    """The star joined back into one row per job: what the Stats page queries."""
    return (select(FactJobPosting.job_id, FactJobPosting.is_active, FactJobPosting.workplace_type,
                   FactJobPosting.employment_type, FactJobPosting.salary_min_year, FactJobPosting.salary_max_year,
                   FactJobPosting.salary_currency, DimFamily.name.label("family"), DimCountry.code.label("country"),
                   DimCompany.company_key, DimCompany.company_name, DimDate.day.label("posted_day"),
                   DimDate.month_key.label("month"))
            .join(DimFamily, DimFamily.family_id == FactJobPosting.family_id)
            .join(DimCountry, DimCountry.country_id == FactJobPosting.country_id)
            .join(DimCompany, DimCompany.company_id == FactJobPosting.company_id)
            .outerjoin(DimDate, DimDate.date_id == FactJobPosting.posted_date_id)
            .subquery("posting"))


if __name__ == "__main__":
    print(f"Warehouse rebuilt: {rebuild():,} job postings")
