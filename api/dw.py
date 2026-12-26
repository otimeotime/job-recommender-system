"""The data warehouse of the web app: one table of jobs linked to company, family, country and date
tables. It is filled from the jobs table, and the statistics page reads it. Rebuild it with `python
-m api.dw`.
"""
from datetime import date

from sqlalchemy import Boolean, Date, Float, ForeignKey, Integer, String, delete, func, select
from sqlalchemy.orm import Mapped, mapped_column

from api.db import Base, Job, SessionLocal, engine, init_db

SCHEMA = "dw"  # schema name of the tables in PostgreSQL
BATCH = 5000  # jobs read at a time in a rebuild


class DimCompany(Base):
    """Table of companies."""

    __tablename__ = "dim_company"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    # row number, used by the fact table
    company_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_key: Mapped[str] = mapped_column(String(256), unique=True)  # board name, identifies the company
    company_name: Mapped[str] = mapped_column(String(256), default="")  # name to show, "" if unknown


class DimFamily(Base):
    """Table of job families."""

    __tablename__ = "dim_family"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    # row number, used by the fact table
    family_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)  # family name, "" if not labelled


class DimCountry(Base):
    """Table of countries."""

    __tablename__ = "dim_country"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    # row number, used by the fact table
    country_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(8), unique=True)  # two-letter country code, "" if unknown


class DimDate(Base):
    """Table of posting days."""

    __tablename__ = "dim_date"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    date_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)  # yyyymmdd
    day: Mapped[date] = mapped_column(Date)  # the full date
    year: Mapped[int] = mapped_column(Integer)  # year, for grouping
    quarter: Mapped[int] = mapped_column(Integer)  # quarter 1-4, for grouping
    month: Mapped[int] = mapped_column(Integer)  # month 1-12, for grouping
    month_key: Mapped[str] = mapped_column(String(7), index=True)  # "YYYY-MM"


class FactJobPosting(Base):
    """Main table, one row per job."""

    __tablename__ = "fact_job_posting"  # table name in the database
    __table_args__ = {"schema": SCHEMA}  # puts the table in SCHEMA
    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)  # job id, leads back to the jobs table
    # link to the company
    company_id: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.dim_company.company_id"), index=True)
    # link to the job family
    family_id: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.dim_family.family_id"), index=True)
    # link to the country
    country_id: Mapped[int] = mapped_column(ForeignKey(f"{SCHEMA}.dim_country.country_id"), index=True)
    # link to the posting day, empty if unknown
    posted_date_id: Mapped[int | None] = mapped_column(ForeignKey(f"{SCHEMA}.dim_date.date_id"), nullable=True, index=True)
    source: Mapped[str] = mapped_column(String(32), default="")  # site the job came from
    workplace_type: Mapped[str] = mapped_column(String(16), default="unknown")  # remote, hybrid, onsite or unknown
    employment_type: Mapped[str] = mapped_column(String(32), default="unknown")  # full_time, contract, ...
    salary_min_year: Mapped[float | None] = mapped_column(Float, nullable=True)  # lowest yearly salary
    salary_max_year: Mapped[float | None] = mapped_column(Float, nullable=True)  # highest yearly salary
    salary_currency: Mapped[str] = mapped_column(String(8), default="")  # currency of the salary
    n_postings: Mapped[int] = mapped_column(Integer, default=1)  # number of postings merged into this job
    # True if the job is open, used as a filter
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)


def create_schema(bind=None):
    """Usage: Create the warehouse tables that do not exist yet.
    Input: bind (engine, default the app's engine).
    Output: none.
    """
    init_db(bind or engine)


class _Dims:
    """Finds or adds the rows of the four small tables, and remembers them during one load."""

    def __init__(self, session):
        """Usage: Start with an empty memory.
        Input: session (database session).
        Output: none.
        """
        self.s = session  # database session
        self.cache = {}  # rows already found or added

    def _get(self, model, column, value, **extra):
        """Usage: Find a row, or add it if it is missing.
        Input: model (table), column and value (what to look for), extra (other fields of a new
        row).
        Output: the row.
        """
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
        """Usage: Get the number of a company.
        Input: key (board name), name (name to show).
        Output: company_id.
        """
        return self._get(DimCompany, "company_key", key or "", company_name=name or "").company_id

    def family(self, name):
        """Usage: Get the number of a job family.
        Input: name.
        Output: family_id.
        """
        return self._get(DimFamily, "name", name or "").family_id

    def country(self, code):
        """Usage: Get the number of a country.
        Input: code.
        Output: country_id.
        """
        return self._get(DimCountry, "code", code or "").country_id

    def day(self, moment):
        """Usage: Get the number of a posting day.
        Input: moment (time of posting, or None).
        Output: date_id, or None if the time is unknown.
        """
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
    """Usage: Turn a job into a row of the main table.
    Input: job, dims (from _Dims).
    Output: a dict of column -> value.
    """
    return dict(job_id=job.job_id, company_id=dims.company(job.company_key, job.company_name),
                family_id=dims.family(job.family), country_id=dims.country(job.country),
                posted_date_id=dims.day(job.posted_at), source=job.source,
                workplace_type=job.workplace_type or "unknown", employment_type=job.employment_type or "unknown",
                salary_min_year=job.salary_min_year, salary_max_year=job.salary_max_year,
                salary_currency=job.salary_currency or "", n_postings=job.n_postings or 1, is_active=job.is_active)


def load_jobs(session, jobs, dims=None):
    """Usage: Add or update some jobs in the warehouse. The caller saves the changes.
    Input: session, jobs (list of Job), dims (default a new _Dims).
    Output: none.
    """
    dims = dims or _Dims(session)
    for job in jobs:
        session.merge(FactJobPosting(**_fact(job, dims)))


def rebuild(session=None):
    """Usage: Empty the main table and fill it again from the jobs table.
    Input: session (default a new one).
    Output: the number of jobs.
    """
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
    """Usage: Rebuild the warehouse if it does not have the same number of jobs as the jobs table.
    Input: none.
    Output: none.
    """
    create_schema()
    with SessionLocal() as session:
        jobs = session.scalar(select(func.count()).select_from(Job))
        facts = session.scalar(select(func.count()).select_from(FactJobPosting))
        if jobs != facts:
            rebuild(session)


def flat():
    """Usage: Join the tables back into one row per job, for the statistics page.
    Input: none.
    Output: an SQL subquery.
    """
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
