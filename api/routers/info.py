"""Addresses for the filter lists, the statistics page and the votes of users. The statistics are
read from the data warehouse (api/dw.py).
"""
from collections import Counter, defaultdict
from datetime import timedelta
from statistics import median, quantiles

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session

from api import dw, recommend_flow
from api.db import Feedback, Job, get_session
from api.recommender import Recommender, get_recommender
from api.schemas import Cell, Count, FeedbackIn, Meta, SalaryRange, Stats
from pipeline.families import FAMILIES

router = APIRouter(tags=["info"])  # group of addresses for general information

WORKPLACE_TYPES = ["remote", "hybrid", "onsite", "unknown"]  # values of the workplace filter
# values of the employment filter
EMPLOYMENT_TYPES = ["full_time", "part_time", "full_or_part_time", "contract", "internship", "temporary", "unknown"]
# lower limits of the bars in the salary chart, in USD
SALARY_BUCKETS = [0, 50_000, 75_000, 100_000, 125_000, 150_000, 200_000, 250_000]
TOP_FAMILIES, TOP_COUNTRIES = 10, 10  # rows shown in the two-way tables
MIN_SALARIES = 5  # a family needs this many USD salaries to get a salary range


def _midpoint(low, high):
    """Usage: Get the middle of a salary range.
    Input: low (may be empty), high.
    Output: the middle value.
    """
    return ((low or high) + high) / 2


def _quartiles(values):
    """Usage: Get the 25%, 50% and 75% points of a list.
    Input: values (sorted).
    Output: three numbers.
    """
    if len(values) < 2:
        return values[0], values[0], values[0]
    q1, q2, q3 = quantiles(values, n=4)
    return q1, q2, q3


def _counts(session, column, limit=None, where=None, source=None):
    """Usage: Count jobs by the values of a column.
    Input: session, column, limit (most rows), where (conditions, default open jobs), source (table
    to read, default jobs).
    Output: a list of Count, largest first.
    """
    if where is None:
        where = (Job.is_active.is_(True),)
    # Group by position: PostgreSQL rejects repeating an expression that holds bound parameters.
    query = select(column, func.count())
    if source is not None:
        query = query.select_from(source)
    query = query.where(*where).group_by(literal_column("1")).order_by(func.count().desc())
    if limit:
        query = query.limit(limit)
    return [Count(key=k or "", count=n) for k, n in session.execute(query)]


@router.get("/meta", response_model=Meta)
def meta(session: Session = Depends(get_session), recommender: Recommender = Depends(get_recommender)):
    """Usage: Give the values of the filters and information about the model.
    Input: session, recommender.
    Output: a Meta.
    """
    total = session.scalar(select(func.count()).select_from(Job).where(Job.is_active.is_(True)))
    demo = session.scalar(select(func.count()).select_from(Job).where(Job.source == "demo")) > 0
    countries = [c for c in _counts(session, Job.country) if c.key]
    return Meta(families=FAMILIES, countries=countries, workplace_types=WORKPLACE_TYPES,
                employment_types=EMPLOYMENT_TYPES, model_name=recommender.name,
                model_version=recommender.version, total_jobs=total, demo_data=demo,
                pipeline=recommend_flow.plan(recommender))


@router.get("/stats", response_model=Stats)
def stats(session: Session = Depends(get_session)):
    """Usage: Compute everything the statistics page shows.
    Input: session.
    Output: a Stats.
    """
    P = dw.flat()
    active = P.c.is_active.is_(True)

    def counts(column, limit=None, where=()):
        """Usage: Count open jobs in the warehouse.
        Input: column, limit (most rows), where (extra conditions).
        Output: a list of Count.
        """
        return _counts(session, column, limit, where=(active, *where), source=P)

    total = session.scalar(select(func.count()).select_from(P).where(active))
    companies = session.scalar(select(func.count(func.distinct(P.c.company_key))).where(active))
    remote = session.scalar(select(func.count()).select_from(P).where(active, P.c.workplace_type == "remote"))
    with_salary = session.scalar(select(func.count()).select_from(P).where(active, P.c.salary_max_year.is_not(None)))
    by_month = sorted(counts(P.c.month, where=(P.c.month.is_not(None),)), key=lambda c: c.key)[-18:]

    usd = session.execute(select(P.c.family, P.c.salary_min_year, P.c.salary_max_year).where(
        active, P.c.salary_currency == "USD", P.c.salary_max_year.is_not(None))).all()
    buckets = [0] * len(SALARY_BUCKETS)
    by_family_salary = defaultdict(list)
    for family, low, high in usd:
        middle = _midpoint(low, high)
        index = max(i for i, edge in enumerate(SALARY_BUCKETS) if middle >= edge)
        buckets[index] += 1
        if family:
            by_family_salary[family].append(middle)
    salary_by_family = sorted(
        (SalaryRange(key=f, p25=q[0], median=q[1], p75=q[2], n=len(v))
         for f, v in by_family_salary.items() if len(v) >= MIN_SALARIES for q in [_quartiles(sorted(v))]),
        key=lambda r: -r.median)
    all_mid = [_midpoint(l, h) for _, l, h in usd]

    # Two-way tables, counted in Python from three short columns
    rows = session.execute(select(P.c.family, P.c.workplace_type, P.c.country).where(active)).all()
    families = [f for f, _ in Counter(r.family for r in rows if r.family).most_common(TOP_FAMILIES)]
    countries = [c for c, _ in Counter(r.country for r in rows if r.country).most_common(TOP_COUNTRIES)]
    fw = Counter((r.family, r.workplace_type) for r in rows if r.family in families)
    cf = Counter((r.country, r.family) for r in rows if r.country in countries and r.family in families[:8])
    family_workplace = [Cell(row=f, col=w, count=fw[f, w]) for f in families for w in WORKPLACE_TYPES]
    country_family = [Cell(row=c, col=f, count=cf[c, f]) for c in countries for f in families[:8]]

    newest = session.scalar(select(func.max(P.c.posted_day)).where(active))
    new_last_30d = session.scalar(select(func.count()).select_from(P).where(
        active, P.c.posted_day > newest - timedelta(days=30))) if newest else 0
    labels = [f"{a // 1000}k–{b // 1000}k" for a, b in zip(SALARY_BUCKETS, SALARY_BUCKETS[1:])] + \
             [f"{SALARY_BUCKETS[-1] // 1000}k+"]

    return Stats(total_jobs=total, total_companies=companies, remote_share=remote / total if total else 0.0,
                 with_salary=with_salary,
                 by_family=counts(P.c.family), by_country=counts(P.c.country, 15),
                 by_workplace=counts(P.c.workplace_type), by_employment=counts(P.c.employment_type),
                 top_companies=counts(func.coalesce(func.nullif(P.c.company_name, ""), P.c.company_key), 15),
                 by_month=by_month, salary_usd=[Count(key=l, count=n) for l, n in zip(labels, buckets)],
                 median_salary_usd=median(all_mid) if all_mid else None, new_last_30d=new_last_30d,
                 family_workplace=family_workplace, country_family=country_family,
                 salary_by_family=salary_by_family)


@router.post("/feedback", status_code=201)
def feedback(body: FeedbackIn, session: Session = Depends(get_session)):
    """Usage: Save a vote on a recommended job.
    Input: body (job, vote and model), session.
    Output: {"ok": True}; raises HTTPException if the vote or job is not valid.
    """
    if body.vote not in (1, -1):
        raise HTTPException(422, "vote phải là 1 hoặc -1")
    if session.get(Job, body.job_id) is None:
        raise HTTPException(404, "Không tìm thấy công việc")
    session.add(Feedback(request_id=body.request_id, job_id=body.job_id, vote=body.vote,
                         model_version=body.model_version))
    session.commit()
    return {"ok": True}
