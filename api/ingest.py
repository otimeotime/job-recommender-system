"""Take in a job posting from an employer. It passes through the same preprocessing functions as the
collected jobs (stages J1 to J7), then goes into the jobs table and the data warehouse. Sending the
same company and job code again updates the job.
"""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select

from api import dw
from api.db import Job, JobSubmission
from api.recommend_flow import Progress
from pipeline.clean_jobs import clean_row
from pipeline.dedup_jobs import NEAR_THRESHOLD, core_title, minhash
from pipeline.filter_jobs import MIN_CHARS, reason_for
from pipeline.label_jobs import label
from pipeline.normalize_jobs import normalize
from pipeline.text import norm_for_hash, norm_key
from pipeline.unify_jobs import COLUMNS

SOURCE = "employer"  # source name of jobs posted by employers
PLAN = [  # steps in order: (id, name shown, group, explanation shown)
    ("receive", "Receive posting", "input", "Store the posting exactly as the employer sent it (job_submissions table), unchanged."),
    ("unify", "J1 · Unify schema", "pipeline", "Map the form fields to the shared schema (unify_jobs)."),
    ("clean", "J2 · Clean text", "pipeline", "Strip HTML, fix broken characters, normalize Unicode and whitespace (clean_jobs)."),
    ("filter", "J3 · Filter", "pipeline", "Drop test postings, general talent pools, and descriptions that are too short or not in English (filter_jobs)."),
    ("dedup", "J4 · Check duplicates", "pipeline", "Compare with the company's open postings: exact match or ≥ 90% similar (dedup_jobs)."),
    ("normalize", "J5 · Normalize fields", "pipeline", "Workplace type, employment type, country, salary converted to yearly (normalize_jobs)."),
    ("label", "J6 · Assign family", "pipeline", "Assign 1 of 19 job families from the title, then the department (label_jobs)."),
    ("finalize", "J7 · Check types", "pipeline", "Cast numbers and dates and check required columns (finalize_jobs)."),
    ("load", "Write jobs table", "output", "Insert or update the posting in the jobs table: available right away in Jobs and Recommendations."),
    ("warehouse", "Update data warehouse", "output", "Write the fact table and dimensions in the dw schema (Statistics page)."),
]
# group of steps -> name shown
LANES = {"input": "Intake", "pipeline": "Preprocessing · team pipeline", "output": "Load into the system"}
# salary period -> form used by the pipeline
PERIODS = {"year": "1 YEAR", "month": "1 MONTH", "week": "1 WEEK", "day": "1 DAY", "hour": "1 HOUR"}
REASONS = {  # reason code of the filter stage -> message shown
    "demo_board": "Demo job board", "test_posting": "Test posting (test / template)",
    "not_a_job": "Not a specific position (talent pool, general application)", "unlisted": "Unlisted posting",
    "too_short": f"Description too short (at least {MIN_CHARS} characters needed)", "not_english": "Description is not in English",
}
# columns accepted in the form and in files
FIELDS = ["company_name", "title", "description", "location", "country", "workplace_type", "employment_type",
          "department", "salary_min", "salary_max", "salary_currency", "salary_period", "url", "external_id"]


class JobPostIn(BaseModel):
    """A posting as sent by the employer, with checks on each field."""

    company_name: str = Field(min_length=2, max_length=200)  # company name
    title: str = Field(min_length=2, max_length=300)  # job title
    description: str = Field(min_length=1, max_length=60_000)  # text of the posting
    location: str = Field("", max_length=300)  # city or address, free text
    country: str = Field("", max_length=60)  # country name or code
    workplace_type: str = ""      # remote | hybrid | onsite | "" (not said)
    employment_type: str = Field("", max_length=60)  # free text, e.g. "Full-time", "Contract"
    department: str = Field("", max_length=200)  # department, helps to label the job family
    salary_min: float | None = None  # lowest salary, None if not given
    salary_max: float | None = None  # highest salary, None if not given
    salary_currency: str = Field("USD", max_length=8)  # currency of the salary
    salary_period: str = ""       # year | month | week | day | hour
    url: str = Field("", max_length=1000)  # link to the posting
    external_id: str = Field("", max_length=120)  # the company's own job code; resend it to update

    @field_validator("*", mode="before")
    @classmethod
    def blank_to_default(cls, v, info):
        """Usage: Trim text, and read an empty salary as not given.
        Input: v (value), info (which field it is).
        Output: the value to check.
        """
        if isinstance(v, str):
            v = v.strip()
            if v == "" and info.field_name in ("salary_min", "salary_max"):
                return None
        return v

    @field_validator("workplace_type")
    @classmethod
    def check_workplace(cls, v):
        """Usage: Check the workplace type.
        Input: v (value).
        Output: the value in lowercase; raises ValueError if it is not allowed.
        """
        v = v.lower()
        if v not in ("", "remote", "hybrid", "onsite"):
            raise ValueError("workplace_type must be remote, hybrid, onsite or empty")
        return v

    @field_validator("salary_period")
    @classmethod
    def check_period(cls, v):
        """Usage: Check the salary period.
        Input: v (value).
        Output: the value in lowercase; raises ValueError if it is not allowed.
        """
        v = v.lower()
        if v not in ("", *PERIODS):
            raise ValueError("salary_period must be year, month, week, day, hour or empty")
        return v


class Rejected(ValueError):
    """Error raised to stop a posting that must not be published."""

    def __init__(self, status, message):
        """Usage: Store the reason.
        Input: status (result code), message (shown to the employer).
        Output: none.
        """
        super().__init__(message)
        self.status = status  # result code saved with the submission


def plan():
    """Usage: List the steps for the diagram on the website.
    Input: none.
    Output: a list of dicts, one per step.
    """
    return [{"id": i, "label": l, "group": g, "hint": h} for i, l, g, h in PLAN]


def job_id_for(post: JobPostIn):
    """Usage: Make the id of a posting from the company and the job code, or from the title and
    location if there is no code.
    Input: post.
    Output: the job id.
    """
    code = norm_key(post.external_id) or hashlib.md5(f"{post.title}|{post.location}".lower().encode()).hexdigest()[:12]
    return f"{SOURCE}:{norm_key(post.company_name)}:{code}"


def _now():
    """Usage: Give the current time.
    Input: none.
    Output: the time in UTC.
    """
    return datetime.now(timezone.utc)


def _unify(post: JobPostIn, job_id, now):
    """Usage: Stage J1: put the posting into the common schema, with all values as text.
    Input: post, job_id, now (current time).
    Output: a dict of column -> text.
    """
    row = dict.fromkeys(COLUMNS, "")
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    row.update(
        job_id=job_id, source=SOURCE, source_id=post.external_id, company_key=norm_key(post.company_name),
        company_name=post.company_name, title=post.title, description=post.description,
        department_raw=post.department, location_raw=post.location,
        all_locations_raw=json.dumps([post.location]) if post.location else "", country_raw=post.country,
        workplace_type_raw=post.workplace_type, is_remote_raw="True" if post.workplace_type == "remote" else "",
        employment_type_raw=post.employment_type,
        salary_min="" if post.salary_min is None else str(post.salary_min),
        salary_max="" if post.salary_max is None else str(post.salary_max),
        salary_currency=post.salary_currency.upper() if (post.salary_min or post.salary_max) else "",
        salary_interval_raw=PERIODS.get(post.salary_period, ""), posted_at=stamp, updated_at=stamp,
        url=post.url, is_listed="True", scraped_at=stamp,
    )
    return row


def _duplicate_of(session, row):
    """Usage: Stage J4: look for the same or a very similar open job of the same company.
    Input: session, row (from the stages before).
    Output: (job id, "exact" or "near", similarity), or (None, number of jobs compared, 0) if there
    is none.
    """
    others = session.execute(select(Job.job_id, Job.title, Job.description).where(
        Job.company_key == row["company_key"], Job.is_active.is_(True), Job.job_id != row["job_id"])).all()
    digest = hashlib.md5(norm_for_hash(row["description"]).encode()).digest()
    title, signature = core_title(row["title"]), None
    for other in others:
        if hashlib.md5(norm_for_hash(other.description).encode()).digest() == digest:
            return other.job_id, "exact", 1.0
        if core_title(other.title) == title:
            signature = minhash(row["description"]) if signature is None else signature
            similarity = float(np.mean(minhash(other.description) == signature))
            if similarity >= NEAR_THRESHOLD:
                return other.job_id, "near", similarity
    return None, len(others), 0.0


def _money(v):
    """Usage: Write a salary for the website.
    Input: v (amount or empty).
    Output: the text, or a dash if empty.
    """
    return f"{v:,.0f}" if v else "—"


def process(session, post: JobPostIn, batch_id=""):
    """Usage: Run one posting through all steps and save the result.
    Input: session, post, batch_id (id of the uploaded file, "" for the form).
    Output: the saved JobSubmission.
    """
    steps = {}
    progress = Progress(lambda _event, data: steps.__setitem__(data["id"], data))
    now = _now()
    job_id = job_id_for(post)
    submission = JobSubmission(batch_id=batch_id, company_name=post.company_name, title=post.title,
                               raw=post.model_dump(), status="processing", job_id=job_id)
    try:
        with progress.step("receive") as s:
            session.add(submission)
            session.flush()
            s["detail"] = f"Original #{submission.id}"
            s["facts"] = [("Submission ID", submission.id), ("Company", post.company_name),
                          ("Description length", f"{len(post.description):,} characters"), *([("Batch", batch_id[:8])] if batch_id else [])]

        with progress.step("unify") as s:
            row = _unify(post, job_id, now)
            existing = session.get(Job, job_id)
            s["detail"] = "Update existing posting" if existing else "New posting"
            s["facts"] = [("job_id", job_id), ("source", SOURCE), ("company_key", row["company_key"]),
                          ("Action", "update (same job ID)" if existing else "insert")]

        with progress.step("clean") as s:
            before = len(row["description"])
            clean_row(row, {})
            s["detail"] = f"{before:,} → {len(row['description']):,} characters"
            s["facts"] = [("Description before", f"{before:,} characters"), ("Description after", f"{len(row['description']):,} characters"),
                          ("Title", row["title"])]

        with progress.step("filter") as s:
            reason, detail = reason_for(row)
            if reason:
                raise Rejected("rejected", f"{REASONS.get(reason, reason)}" + (f" ({detail})" if detail else ""))
            row["language"] = detail
            s["detail"] = "Valid"
            s["facts"] = [("Result", "kept"), ("Language", detail), ("Length", f"{len(row['description']):,} characters")]

        with progress.step("dedup") as s:
            other, how, similarity = _duplicate_of(session, row)
            if other:
                kind = "exact match" if how == "exact" else f"{similarity:.0%} similar"
                raise Rejected("duplicate", f"Duplicate of posting {other} ({kind})")
            s["detail"] = f"No duplicate ({how} postings from the same company)"
            s["facts"] = [("Compared with", f"{how} open postings from the company"), ("Near-duplicate threshold", f"{NEAR_THRESHOLD:.0%}")]

        with progress.step("normalize") as s:
            row["locations"] = json.dumps([post.location] if post.location else [])
            normalize(row)
            s["detail"] = f"{row['workplace_type']} · {row['employment_type']} · {row['country'] or '?'}"
            s["facts"] = [("Workplace", row["workplace_type"]), ("Employment type", row["employment_type"]),
                          ("Country", row["country"] or "unknown"),
                          ("Salary / year", f"{_money(row['salary_min_year'])} – {_money(row['salary_max_year'])} {row['salary_currency']}".strip())]

        with progress.step("label") as s:
            row["family"], row["family_from"], row["family_rule"] = label(row)
            s["detail"] = row["family"] or "No family assigned"
            s["facts"] = [("Family", row["family"] or "unassigned"), ("Based on", row["family_from"] or "—"),
                          ("Matched rule", row["family_rule"] or "—")]

        with progress.step("finalize") as s:
            values = dict(
                job_id=job_id, source=SOURCE, company_key=row["company_key"], company_name=row["company_name"],
                title=row["title"], description=row["description"], family=row["family"],
                department_raw=row["department_raw"], location_raw=row["location_raw"],
                locations=json.loads(row["locations"]), country=row["country"], region=row["region"],
                workplace_type=row["workplace_type"], employment_type=row["employment_type"],
                salary_min_year=float(row["salary_min_year"]) if row["salary_min_year"] else None,
                salary_max_year=float(row["salary_max_year"]) if row["salary_max_year"] else None,
                salary_currency=row["salary_currency"], url=row["url"], n_postings=1, is_active=True,
                posted_at=existing.posted_at if existing else now,
            )
            s["detail"] = f"{len(values)} columns"
            s["facts"] = [("Columns", len(values)), ("Posted on", values["posted_at"].strftime("%Y-%m-%d"))]

        with progress.step("load") as s:
            if existing:
                for key, value in values.items():
                    setattr(existing, key, value)
                job = existing
            else:
                job = Job(**values)
                session.add(job)
            session.flush()
            s["detail"] = "Updated" if existing else "Inserted"
            s["facts"] = [("Table", "jobs"), ("job_id", job_id), ("Action", "UPDATE" if existing else "INSERT")]

        with progress.step("warehouse") as s:
            dw.load_jobs(session, [job])
            s["detail"] = "fact_job_posting + dim"
            s["facts"] = [("Schema", "dw"), ("Fact table", "fact_job_posting"),
                          ("Dimension", "company, family, country, date")]

        submission.status = "updated" if existing else "published"
        submission.message = "Posting updated" if existing else "Posting published"
    except Rejected as e:
        submission.status, submission.message = e.status, str(e)
    except Exception:  # an unexpected error stops this posting only
        session.rollback()
        session.add(submission)
        submission.status, submission.message = "error", "Server error while processing the posting"
    submission.steps = [steps[i] for i, *_ in PLAN if i in steps]
    session.commit()
    return submission
