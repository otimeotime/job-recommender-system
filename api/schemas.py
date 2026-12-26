"""The data sent and received by the web API. Each class is the form of one answer or request;
web/src/api.ts has the same types.
"""
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator


class JobSummary(BaseModel):
    """A job as shown in a list."""

    model_config = ConfigDict(from_attributes=True)  # lets the class be filled from a database row

    job_id: str  # unique id of the job
    title: str  # job title
    company_key: str  # board name, identifies the company
    company_name: str  # name to show, "" if unknown
    family: str  # job family, "" if not labelled
    location_raw: str  # location as written by the company
    country: str  # two-letter country code
    region: str  # state or province code
    workplace_type: str  # remote, hybrid, onsite or unknown
    employment_type: str  # full_time, contract, ...
    salary_min_year: float | None  # lowest yearly salary
    salary_max_year: float | None  # highest yearly salary
    salary_currency: str  # currency of the salary
    posted_at: datetime | None  # time of posting
    url: str  # link to the original posting

    @field_validator("posted_at")
    @classmethod
    def _as_utc(cls, value):
        """Usage: Mark the time as UTC, because SQLite does not store the time zone.
        Input: value (time or None).
        Output: the time with its time zone.
        """
        return value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else value


class JobDetail(JobSummary):
    """A job with all information, for its own page."""

    description: str  # full text of the posting
    department_raw: str  # department as written by the company
    locations: list[str]  # all locations of the job
    n_postings: int  # number of postings merged into this job
    source: str  # site the job came from
    is_active: bool  # True if the job is open


class JobPage(BaseModel):
    """One page of search results."""

    total: int  # number of jobs found
    page: int  # page number, starts at 1
    page_size: int  # jobs per page
    items: list[JobSummary]  # jobs of this page


class ScoredJob(BaseModel):
    """A recommended job."""

    job: JobSummary  # the job
    score: float  # match score from 0 to 1
    matched_skills: list[str]  # skills in both the CV and the job
    reason: str  # short reason shown to the user


class RecommendResponse(BaseModel):
    """The answer to a CV."""

    request_id: str  # id of this recommendation, sent back with votes
    model_name: str  # model that was used
    model_version: str  # version of the model
    predicted_family: str | None  # job family guessed from the CV
    cv_skills: list[str]  # skills found in the CV
    filters: dict  # filters that were applied
    warnings: list[str]  # notes for the user, such as a CV that was cut
    items: list[ScoredJob]  # recommended jobs, best first


class SimilarResponse(BaseModel):
    """Jobs similar to one job."""

    model_version: str  # version of the model
    items: list[ScoredJob]  # similar jobs, best first


class FeedbackIn(BaseModel):
    """A vote sent by the user."""

    request_id: str = ""  # recommendation the vote belongs to
    job_id: str  # job that was voted on
    vote: int = Field(..., description="+1 relevant, -1 not relevant")  # 1 if the job fits, -1 if not
    model_version: str = ""  # model that recommended the job


class Count(BaseModel):
    """A value and how many jobs have it."""

    key: str  # the value
    count: int  # number of jobs


class Cell(BaseModel):
    """One cell of a two-way table."""

    row: str  # row name
    col: str  # column name
    count: int  # number of jobs


class SalaryRange(BaseModel):
    """Yearly USD salaries of one job family."""

    key: str  # job family
    p25: float  # a quarter of the salaries are below this
    median: float  # half of the salaries are below this
    p75: float  # three quarters of the salaries are below this
    n: int  # number of jobs with a salary


class Stats(BaseModel):
    """Everything shown on the statistics page."""

    total_jobs: int  # number of open jobs
    total_companies: int  # number of companies
    remote_share: float  # share of remote jobs, 0 to 1
    with_salary: int  # number of jobs with a salary
    by_family: list[Count]  # jobs per family
    by_country: list[Count]  # jobs per country
    by_workplace: list[Count]  # jobs per workplace type
    by_employment: list[Count]  # jobs per employment type
    top_companies: list[Count]  # companies with the most jobs
    by_month: list[Count]  # jobs per posting month
    salary_usd: list[Count]  # jobs per salary range
    median_salary_usd: float | None = None  # middle yearly salary, None if there is none
    new_last_30d: int = 0          # posted in the 30 days up to the newest posting
    family_workplace: list[Cell] = []   # top families x workplace type
    country_family: list[Cell] = []     # top countries x top families
    salary_by_family: list[SalaryRange] = []  # salaries per family


class PipelineNode(BaseModel):
    """One box of a step diagram."""

    id: str  # id of the step
    label: str  # name shown
    group: str  # "web" or "model"
    hint: str = ""  # what the step does, one sentence (shown on hover)


class Meta(BaseModel):
    """Values of the filters and information about the model."""

    families: list[str]  # all job families
    countries: list[Count]  # countries and their number of jobs
    workplace_types: list[str]  # all workplace types
    employment_types: list[str]  # all employment types
    model_name: str  # model in use
    model_version: str  # version of the model
    total_jobs: int  # number of open jobs
    demo_data: bool  # True if demo jobs are loaded, shows a banner
    pipeline: list[PipelineNode]  # steps of the recommendation diagram


class StepOut(BaseModel):
    """The result of one step."""

    id: str  # id of the step
    status: str  # running, done or error
    ms: float | None = None  # duration in milliseconds
    detail: str = ""  # short result shown in the diagram
    facts: list[list[str]] = []  # full result, as (name, value) pairs


class SubmissionOut(BaseModel):
    """The result of one employer posting."""

    model_config = {"from_attributes": True}  # lets the class be filled from a database row
    id: int | None = None  # number of the submission
    batch_id: str = ""  # id of the uploaded file, "" for the form
    created_at: datetime | None = None  # time the posting was sent
    company_name: str  # company written in the posting
    title: str  # job title written in the posting
    status: str  # published, updated, rejected, duplicate, invalid or error
    message: str  # result or reason shown to the employer
    job_id: str  # id of the job in the jobs table
    steps: list[StepOut] = []  # result of each step

    @field_validator("created_at")
    @classmethod
    def utc(cls, v):
        """Usage: Mark the time as UTC, because SQLite does not store the time zone.
        Input: v (time or None).
        Output: the time with its time zone.
        """
        return v.replace(tzinfo=timezone.utc) if v and v.tzinfo is None else v


class BatchOut(BaseModel):
    """The result of one uploaded file."""

    batch_id: str  # id of the file
    total: int  # number of rows
    counts: dict[str, int]  # status -> number of rows
    items: list[SubmissionOut]  # result of each row


class SubmissionPage(BaseModel):
    """One page of past submissions."""

    total: int  # number of submissions
    page: int  # page number, starts at 1
    page_size: int  # submissions per page
    items: list[SubmissionOut]  # submissions of this page


class IngestPlan(BaseModel):
    """Steps and columns shown on the employer page."""

    nodes: list[PipelineNode]  # boxes of the diagram
    lanes: dict[str, str]  # group of steps -> name shown
    fields: list[str]  # columns accepted in files
