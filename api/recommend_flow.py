"""Run all steps from an uploaded CV to a list of jobs, and report each step while it runs. The
website draws these steps as a diagram. The steps are: receive, extract, pii, the steps of the
model, save.
"""
import uuid
from contextlib import contextmanager
from time import perf_counter

from api.cv import check_length, extract_text, scrub
from api.db import RecommendationLog
from api.recommender import Filters, NullProgress, Recommender
from api.routers.jobs import load_jobs
from api.schemas import JobSummary, RecommendResponse, ScoredJob

WEB_BEFORE = [  # steps before the model: (id, name shown, explanation shown)
    ("receive", "Receive CV", "Accept a PDF/TXT file or pasted text; kept in memory only."),
    ("extract", "Extract text", "Read the text from the PDF (or use the pasted text as is) and normalize whitespace."),
    ("pii", "Hide personal info", "Replace emails, phone numbers and links with [EMAIL], [PHONE], [URL] before the model sees the text."),
]
# steps after the model
WEB_AFTER = [("save", "Save results", "Store the recommended job IDs and scores for later evaluation; the CV itself is not stored.")]
PII_NAMES = {"[EMAIL]": "Email", "[PHONE]": "Phone number", "[URL]": "Link"}  # mark in the text -> name shown


class Progress:
    """Reports when each step starts and ends."""

    def __init__(self, emit):
        """Usage: Store where to send the reports.
        Input: emit (function called with an event name and its data).
        Output: none.
        """
        self.emit = emit  # function that receives the reports

    @contextmanager
    def step(self, step_id):
        """Usage: Report one step as running, then as done or failed.
        Input: step_id.
        Output: yields a dict; the step writes its result in "detail" and "facts".
        """
        info = {"detail": "", "facts": []}
        self.emit("step", {"id": step_id, "status": "running"})
        started = perf_counter()
        try:
            yield info
        except Exception as e:
            self.emit("step", {"id": step_id, "status": "error", "ms": _ms(started),
                               "detail": str(e) if isinstance(e, ValueError) else "Server error"})
            raise
        self.emit("step", {"id": step_id, "status": "done", "ms": _ms(started), "detail": info["detail"],
                           "facts": [[str(k), str(v)] for k, v in info.get("facts") or []]})


def _ms(started):
    """Usage: Measure the time since a step started.
    Input: started (from perf_counter).
    Output: milliseconds.
    """
    return round((perf_counter() - started) * 1000, 1)


def model_stages(recommender):
    """Usage: List the steps of the model.
    Input: recommender.
    Output: its own steps, or one step called "model".
    """
    return list(getattr(recommender, "stages", None) or [("model", "Model", "Job recommendation model.")])


def _node(stage, group):
    """Usage: Turn a step into a box of the diagram.
    Input: stage (id, name, explanation), group ("web" or "model").
    Output: a dict.
    """
    sid, label, *rest = stage
    return {"id": sid, "label": label, "group": group, "hint": rest[0] if rest else ""}


def plan(recommender):
    """Usage: List all boxes of the diagram.
    Input: recommender.
    Output: a list of dicts, in order.
    """
    return ([_node(s, "web") for s in WEB_BEFORE] + [_node(s, "model") for s in model_stages(recommender)]
            + [_node(s, "web") for s in WEB_AFTER])


def run(recommender: Recommender, session_factory, *, text, filename, data, filters: Filters, k,
        progress=None) -> RecommendResponse:
    """Usage: Run every step for one CV.
    Input: recommender, session_factory (opens a database session), text (pasted CV) or filename and
    data (uploaded file), filters, k (number of jobs), progress (default no reports).
    Output: a RecommendResponse; raises CVError if the CV cannot be used.
    """
    progress = progress or NullProgress()
    use_text = bool(text and text.strip())

    with progress.step("receive") as s:
        if use_text:
            s["detail"] = f"Pasted text, {len(text):,} characters"
            s["facts"] = [("Source", "Pasted text"), ("Length", f"{len(text):,} characters")]
        else:
            s["detail"] = f"{filename}, {len(data) / 1024:.0f} KB"
            s["facts"] = [("Source", "File upload"), ("File name", filename), ("Size", f"{len(data) / 1024:.1f} KB")]

    with progress.step("extract") as s:
        if use_text:
            raw, pages = text, None
        else:
            raw, pages = extract_text(filename, data)
        s["detail"] = f"Read {len(raw):,} characters" + (f" from {pages} PDF pages" if pages else "")
        s["facts"] = [("Method", "Extracted text from PDF" if pages else "Used the text as is"),
                      *([("Pages", pages)] if pages else []),
                      ("Characters", f"{len(raw):,}"), ("Lines", f"{len(raw.splitlines()):,}"),
                      ("Words", f"{len(raw.split()):,}")]

    with progress.step("pii") as s:
        cleaned, counts = scrub(raw)
        cleaned, warnings = check_length(cleaned, from_pdf=pages is not None)
        found = [f"{n} {token.strip('[]').lower()}" for token, n in counts.items() if n]
        s["detail"] = "Hid " + ", ".join(found) if found else "No emails, phone numbers or links found"
        s["facts"] = [*((PII_NAMES.get(t, t), f"{n} → {t}" if n else "none") for t, n in counts.items()),
                      ("Remaining", f"{len(cleaned):,} characters sent to the model"), *(("Note", w) for w in warnings)]

    if getattr(recommender, "stages", None):
        result = recommender.recommend(cleaned, filters, k, progress=progress)
    else:
        with progress.step("model") as s:
            result = recommender.recommend(cleaned, filters, k)
            s["detail"] = f"{len(result.items)} recommendations"
            s["facts"] = [("Model", f"{recommender.name} {recommender.version}"), ("Recommendations", len(result.items))]

    with progress.step("save") as s:
        with session_factory() as session:
            jobs = {j.job_id: j for j in load_jobs(session, [r.job_id for r in result.items])}
            items = [ScoredJob(job=JobSummary.model_validate(jobs[r.job_id]), score=r.score,
                               matched_skills=r.matched_skills, reason=r.reason)
                     for r in result.items if r.job_id in jobs]
            request_id = uuid.uuid4().hex
            session.add(RecommendationLog(request_id=request_id, model_version=recommender.version,
                                          filters=filters.as_dict(), predicted_family=result.predicted_family or "",
                                          job_ids=[i.job.job_id for i in items], scores=[i.score for i in items]))
            session.commit()
        s["detail"] = f"Saved {len(items)} recommendations (CV not stored)"
        s["facts"] = [("Request ID", request_id[:12]), ("Stored", "job IDs, scores, filters, predicted family"),
                      ("Not stored", "CV content, file name"), ("Recommendations", len(items))]

    return RecommendResponse(request_id=request_id, model_name=recommender.name, model_version=recommender.version,
                             predicted_family=result.predicted_family, cv_skills=result.cv_skills,
                             filters=filters.as_dict(), warnings=warnings, items=items)
