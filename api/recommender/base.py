"""The contract between the web app and the recommendation model.

The web only talks to a Recommender. Today that is MockRecommender (api/recommender/mock.py);
the real model implements the same class shape and is switched on with one setting:

    RECOMMENDER=model.recommender:RealRecommender     (in .env)

What a recommender must provide:
- `name` and `version`: shown in the web and saved with each result and feedback, so results
  from the mock and from each model version can be told apart.
- `__init__(self, session_factory)`: receives a SQLAlchemy sessionmaker for the web database.
  A model that keeps its own index may ignore it.
- `recommend(cv_text, filters, k)`: the CV text has already been cleaned and stripped of
  emails, phone numbers and links. Return at most k jobs, best first. Every returned job_id
  must exist in the jobs table with is_active true and must satisfy the filters (a filter left
  as None means "any value").
- `similar(job_id, k)`: jobs similar to one job, for the job detail page.

The model returns only ids, scores and short reasons. The web loads everything else (title,
company, description...) from the database itself.

Optional, for the live pipeline diagram on the recommendation page:
- `stages`: list of (id, label) or (id, label, hint) for the model's own steps, in order;
  hint is one sentence on what the step does, shown when hovering the node.
- `recommend(..., progress=None)`: when given, wrap each step in `with progress.step(id) as s:`
  and set `s["detail"]` to a short result ("12 kỹ năng", "3,000 ứng viên") and, optionally,
  `s["facts"]` to a list of (label, value) pairs: the full result, shown on hover. The web streams
  each step's start, end, duration and detail to the browser as it happens.
A model without `stages` still works: the diagram then shows it as a single "Mô hình" node.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Protocol


@dataclass
class Filters:
    country: str | None = None          # ISO code, e.g. "US"
    workplace_type: str | None = None   # remote | hybrid | onsite | unknown
    employment_type: str | None = None  # full_time | part_time | contract | internship | ...
    family: str | None = None           # one of the 19 job families
    min_salary: float | None = None     # yearly, in the job's own currency

    def as_dict(self):
        return {k: v for k, v in asdict(self).items() if v not in (None, "")}


@dataclass
class Recommendation:
    job_id: str
    score: float                                        # 0 to 1, higher is better
    matched_skills: list[str] = field(default_factory=list)
    reason: str = ""                                    # one short sentence for the user


@dataclass
class RecommendResult:
    predicted_family: str | None                        # the CV's field as the model sees it
    items: list[Recommendation]
    cv_skills: list[str] = field(default_factory=list)  # skills the model found in the CV


class Progress(Protocol):
    def step(self, step_id: str): ...  # context manager yielding a dict; set its "detail" (and "facts")


class NullProgress:
    """Used when nobody is watching: steps run, nothing is reported."""

    @contextmanager
    def step(self, step_id):
        yield {}


class Recommender(Protocol):
    name: str
    version: str

    def recommend(self, cv_text: str, filters: Filters, k: int = 20) -> RecommendResult: ...

    def similar(self, job_id: str, k: int = 6) -> list[Recommendation]: ...
