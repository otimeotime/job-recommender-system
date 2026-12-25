"""Response shapes of the API. web/src/api.ts mirrors these types."""
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator


class JobSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    job_id: str
    title: str
    company_key: str
    company_name: str
    family: str
    location_raw: str
    country: str
    region: str
    workplace_type: str
    employment_type: str
    salary_min_year: float | None
    salary_max_year: float | None
    salary_currency: str
    posted_at: datetime | None
    url: str

    @field_validator("posted_at")
    @classmethod
    def _as_utc(cls, value):
        """SQLite drops the time zone; stored times are UTC, so say so in the JSON."""
        return value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else value


class JobDetail(JobSummary):
    description: str
    department_raw: str
    locations: list[str]
    n_postings: int
    source: str
    is_active: bool


class JobPage(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[JobSummary]


class ScoredJob(BaseModel):
    job: JobSummary
    score: float
    matched_skills: list[str]
    reason: str


class RecommendResponse(BaseModel):
    request_id: str
    model_name: str
    model_version: str
    predicted_family: str | None
    cv_skills: list[str]
    filters: dict
    warnings: list[str]
    items: list[ScoredJob]


class SimilarResponse(BaseModel):
    model_version: str
    items: list[ScoredJob]


class FeedbackIn(BaseModel):
    request_id: str = ""
    job_id: str
    vote: int = Field(..., description="+1 relevant, -1 not relevant")
    model_version: str = ""


class Count(BaseModel):
    key: str
    count: int


class Cell(BaseModel):
    """One cell of a two-way count table (row x column)."""
    row: str
    col: str
    count: int


class SalaryRange(BaseModel):
    """Yearly USD salary spread of one group: quartiles of the salary-range midpoints."""
    key: str
    p25: float
    median: float
    p75: float
    n: int


class Stats(BaseModel):
    total_jobs: int
    total_companies: int
    remote_share: float
    with_salary: int
    by_family: list[Count]
    by_country: list[Count]
    by_workplace: list[Count]
    by_employment: list[Count]
    top_companies: list[Count]
    by_month: list[Count]
    salary_usd: list[Count]
    median_salary_usd: float | None = None
    new_last_30d: int = 0          # posted in the 30 days up to the newest posting
    family_workplace: list[Cell] = []   # top families x workplace type
    country_family: list[Cell] = []     # top countries x top families
    salary_by_family: list[SalaryRange] = []


class PipelineNode(BaseModel):
    id: str
    label: str
    group: str  # "web" or "model"
    hint: str = ""  # what the step does, one sentence (shown on hover)


class Meta(BaseModel):
    families: list[str]
    countries: list[Count]
    workplace_types: list[str]
    employment_types: list[str]
    model_name: str
    model_version: str
    total_jobs: int
    demo_data: bool
    pipeline: list[PipelineNode]


class StepOut(BaseModel):
    id: str
    status: str
    ms: float | None = None
    detail: str = ""
    facts: list[list[str]] = []


class SubmissionOut(BaseModel):
    model_config = {"from_attributes": True}
    id: int | None = None
    batch_id: str = ""
    created_at: datetime | None = None
    company_name: str
    title: str
    status: str
    message: str
    job_id: str
    steps: list[StepOut] = []

    @field_validator("created_at")
    @classmethod
    def utc(cls, v):
        return v.replace(tzinfo=timezone.utc) if v and v.tzinfo is None else v


class BatchOut(BaseModel):
    batch_id: str
    total: int
    counts: dict[str, int]
    items: list[SubmissionOut]


class SubmissionPage(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[SubmissionOut]


class IngestPlan(BaseModel):
    nodes: list[PipelineNode]
    lanes: dict[str, str]
    fields: list[str]
