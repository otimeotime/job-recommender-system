"""Addresses for searching jobs, opening one job and finding similar jobs.
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from api.db import Job, get_session
from api.recommender import Recommender, get_recommender
from api.schemas import JobDetail, JobPage, JobSummary, ScoredJob, SimilarResponse

router = APIRouter(prefix="/jobs", tags=["jobs"])  # group of addresses under /api/jobs

# sort option -> columns to sort by
SORTS = {"newest": (Job.posted_at.desc(), Job.job_id), "salary": (Job.salary_max_year.desc(), Job.job_id),
         "title": (Job.title, Job.job_id)}


def load_jobs(session, job_ids):
    """Usage: Read jobs by id.
    Input: session, job_ids.
    Output: the jobs in the same order; missing ids are skipped.
    """
    if not job_ids:
        return []
    by_id = {j.job_id: j for j in session.scalars(select(Job).where(Job.job_id.in_(job_ids)))}
    return [by_id[i] for i in job_ids if i in by_id]


@router.get("", response_model=JobPage)
def search_jobs(
    q: str | None = Query(None, description="Words in the title or company"),
    family: str | None = None,
    country: str | None = None,
    workplace_type: str | None = None,
    employment_type: str | None = None,
    min_salary: float | None = None,
    sort: str = Query("newest", pattern="^(newest|salary|title)$"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    session: Session = Depends(get_session),
):
    """Usage: Search the open jobs.
    Input: q (words in the title or company), family, country, workplace_type, employment_type,
    min_salary, sort, page, page_size, session.
    Output: a JobPage.
    """
    query = select(Job).where(Job.is_active.is_(True))
    if q and q.strip():
        for word in q.split()[:5]:
            like = f"%{word}%"
            query = query.where(or_(Job.title.ilike(like), Job.company_key.ilike(like), Job.company_name.ilike(like)))
    for column, value in (("family", family), ("country", country), ("workplace_type", workplace_type),
                          ("employment_type", employment_type)):
        if value:
            query = query.where(getattr(Job, column) == value)
    if min_salary:
        query = query.where(Job.salary_max_year >= min_salary)
    if sort == "salary":
        query = query.where(Job.salary_max_year.is_not(None))

    total = session.scalar(select(func.count()).select_from(query.subquery()))
    rows = session.scalars(query.order_by(*SORTS[sort]).offset((page - 1) * page_size).limit(page_size)).all()
    return JobPage(total=total, page=page, page_size=page_size, items=[JobSummary.model_validate(r) for r in rows])


@router.get("/{job_id}", response_model=JobDetail)
def get_job(job_id: str, session: Session = Depends(get_session)):
    """Usage: Read one job.
    Input: job_id, session.
    Output: a JobDetail; raises HTTPException if it does not exist.
    """
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "Không tìm thấy công việc")
    return JobDetail.model_validate(job)


@router.get("/{job_id}/similar", response_model=SimilarResponse)
def similar_jobs(job_id: str, k: int = Query(6, ge=1, le=20), session: Session = Depends(get_session),
                 recommender: Recommender = Depends(get_recommender)):
    """Usage: Find jobs similar to one job.
    Input: job_id, k (number of jobs), session, recommender.
    Output: a SimilarResponse; raises HTTPException if the job does not exist.
    """
    if session.get(Job, job_id) is None:
        raise HTTPException(404, "Không tìm thấy công việc")
    recs = recommender.similar(job_id, k)
    jobs = {j.job_id: j for j in load_jobs(session, [r.job_id for r in recs])}
    items = [ScoredJob(job=JobSummary.model_validate(jobs[r.job_id]), score=r.score,
                       matched_skills=r.matched_skills, reason=r.reason) for r in recs if r.job_id in jobs]
    return SimilarResponse(model_version=recommender.version, items=items)
