"""The questions the Statistics page asks the data warehouse. Each function is one query.

Every query starts from dw.flat(): the fact table joined to its dimensions, one row per job.
"""
import pandas as pd
from sqlalchemy import func, select

from warehouse import dw

MIN_SALARIES = 30  # a job family needs this many USD salaries before its quartiles are shown


def _read(engine, query):
    with engine.connect() as conn:
        return pd.DataFrame(conn.execute(query).mappings().all())


def overview(engine):
    """Headline numbers over all open jobs."""
    P = dw.flat()
    row = _read(engine, select(
        func.count().label("jobs"),
        func.count(func.distinct(P.c.company_key)).label("companies"),
        func.count(func.distinct(func.nullif(P.c.country, ""))).label("countries"),
        func.count(P.c.salary_max_year).label("with_salary"),
        func.count(func.nullif(P.c.workplace_type == "remote", False)).label("remote"),
        func.max(P.c.posted_day).label("newest"),
    ).where(P.c.is_active)).iloc[0]
    return row.to_dict()


def count_by(engine, column, limit=None):
    """Jobs per value of one column, most frequent first; empty values are left out."""
    P = dw.flat()
    value = P.c[column]
    query = (select(value.label(column), func.count().label("jobs")).where(P.c.is_active, value != "")
             .group_by(value).order_by(func.count().desc(), value).limit(limit))
    return _read(engine, query)


def top_companies(engine, limit=15):
    """Companies with the most jobs, by display name, or board name when there is none."""
    P = dw.flat()
    query = (select(P.c.company_key, P.c.company_name, func.count().label("jobs")).where(P.c.is_active)
             .group_by(P.c.company_key, P.c.company_name).order_by(func.count().desc(), P.c.company_key).limit(limit))
    out = _read(engine, query)
    out["company"] = out["company_name"].where(out["company_name"] != "", out["company_key"])
    return out[["company", "jobs"]]


def by_month(engine, months=18):
    """Jobs per posting month, for the latest months."""
    P = dw.flat()
    query = (select(P.c.month, func.count().label("jobs")).where(P.c.is_active, P.c.month.is_not(None))
             .group_by(P.c.month).order_by(P.c.month.desc()).limit(months))
    return _read(engine, query).iloc[::-1].reset_index(drop=True)


def family_by_workplace(engine):
    """Two-way table: jobs per family and workplace type, with the share within the family."""
    P = dw.flat()
    query = (select(P.c.family, P.c.workplace_type, func.count().label("jobs"))
             .where(P.c.is_active, P.c.family != "").group_by(P.c.family, P.c.workplace_type))
    out = _read(engine, query)
    out["share"] = out["jobs"] / out.groupby("family")["jobs"].transform("sum")
    return out


def salary_by_family(engine):
    """Quartiles of the yearly USD salary per family. A posting's salary is the middle of its range.

    The query picks the rows; pandas does the quartiles, because SQLite has no median function."""
    P = dw.flat()
    rows = _read(engine, select(P.c.family, P.c.salary_min_year, P.c.salary_max_year).where(
        P.c.is_active, P.c.family != "", P.c.salary_currency == "USD", P.c.salary_max_year.is_not(None)))
    rows["salary"] = (rows["salary_min_year"].fillna(rows["salary_max_year"]) + rows["salary_max_year"]) / 2
    out = rows.groupby("family")["salary"].describe(percentiles=[.25, .5, .75])
    out = out.rename(columns={"25%": "p25", "50%": "median", "75%": "p75", "count": "jobs"})
    out = out.loc[out["jobs"] >= MIN_SALARIES, ["p25", "median", "p75", "jobs"]]
    return out.astype({"jobs": int}).sort_values("median", ascending=False).reset_index()
