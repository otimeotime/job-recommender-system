"""What a recommendation model must offer to the web app. A model is a class with the methods of
Recommender below; it is chosen with `RECOMMENDER=package.module:ClassName` in the .env file. The
model returns only job ids, scores and reasons, and the web app reads the rest from its database.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Protocol

from sqlalchemy import select

from api.db import Job
from api.skills import find_skills


@dataclass
class Filters:
    """Filters chosen by the user; None means any value."""

    country: str | None = None          # two-letter country code, e.g. "US"
    workplace_type: str | None = None   # remote, hybrid, onsite or unknown
    employment_type: str | None = None  # full_time, part_time, contract, internship, ...
    family: str | None = None           # one of the 19 job families
    min_salary: float | None = None     # yearly, in the job's own currency

    def as_dict(self):
        """Usage: List the filters that are set. Input: none. Output: a dict of filter -> value."""
        return {k: v for k, v in asdict(self).items() if v not in (None, "")}


def open_jobs(query, filters):
    """Usage: Limit a database query to open jobs that pass the filters.
    Input: query (on the jobs table), filters.
    Output: the query.
    """
    query = query.where(Job.is_active.is_(True))
    for column in ("country", "workplace_type", "employment_type", "family"):
        value = getattr(filters, column)
        if value:
            query = query.where(getattr(Job, column) == value)
    if filters.min_salary:
        query = query.where(Job.salary_max_year >= filters.min_salary)
    return query


@dataclass
class Recommendation:
    """One recommended job."""

    job_id: str                                         # id of the job in the jobs table
    score: float                                        # 0 to 1, higher is better
    matched_skills: list[str] = field(default_factory=list)  # skills in both the CV and the job
    reason: str = ""                                    # one short sentence for the user


def explain_jobs(session, job_ids, scores, skills, family):
    """Usage: Add the shared skills and a short reason to the chosen jobs.
    Input: session, job_ids (best first), scores (0 to 1), skills and family (of the CV, or of the
    job they are compared with).
    Output: a list of Recommendation.
    """
    query = select(Job.job_id, Job.title, Job.family, Job.description).where(Job.job_id.in_(job_ids))
    jobs = {j.job_id: j for j in session.execute(query)}
    items = []
    for job_id, score in zip(job_ids, scores):
        job = jobs[job_id]
        matched = sorted(skills & find_skills(f"{job.title}\n{job.description}"))
        parts = [f"same family {job.family}"] if family and job.family == family else []
        parts += [f"{len(matched)} matching skills"] if matched else []
        reason = " · ".join(parts) or "similar content"
        items.append(Recommendation(job_id, round(min(max(float(score), 0), 1), 3), matched, reason[0].upper() + reason[1:]))
    return items


@dataclass
class RecommendResult:
    """The answer of a model for one CV."""

    predicted_family: str | None                        # job family of the CV as the model sees it
    items: list[Recommendation]                         # recommended jobs, best first
    cv_skills: list[str] = field(default_factory=list)  # skills the model found in the CV


class Progress(Protocol):
    """Reports the steps of a model to the website."""

    def step(self, step_id: str):
        """Usage: Report one step, used as `with progress.step(id) as s`.
        Input: step_id.
        Output: gives a dict; the step writes its result in "detail" and "facts".
        """
        ...


class NullProgress:
    """Used when nobody watches the steps: nothing is reported."""

    @contextmanager
    def step(self, step_id):
        """Usage: Run a step without reporting it. Input: step_id. Output: yields an empty dict."""
        yield {}


class Recommender(Protocol):
    """The methods every model must have."""

    # A model may also have `stages`, a list of (id, name, explanation) for its own steps.
    # recommend() then also takes `progress`, to report them.
    name: str     # name shown on the website
    version: str  # saved with each result and vote, to compare models later

    def recommend(self, cv_text: str, filters: Filters, k: int = 20) -> RecommendResult:
        """Usage: Recommend jobs for a CV.
        Input: cv_text (clean text without contact details), filters, k (most jobs to return).
        Output: a RecommendResult; its jobs must be open, exist in the jobs table and pass the filters.
        """
        ...

    def similar(self, job_id: str, k: int = 6) -> list[Recommendation]:
        """Usage: Find jobs similar to one job.
        Input: job_id, k (most jobs to return).
        Output: a list of Recommendation, best first.
        """
        ...
