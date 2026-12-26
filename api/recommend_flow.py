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
    ("receive", "Nhận CV", "Nhận file PDF/TXT hoặc văn bản dán vào; chỉ giữ trong bộ nhớ."),
    ("extract", "Trích xuất văn bản", "Đọc chữ từ PDF (hoặc lấy nguyên văn bản), chuẩn hoá khoảng trắng."),
    ("pii", "Ẩn thông tin cá nhân", "Thay email, số điện thoại, đường link bằng [EMAIL], [PHONE], [URL] trước khi đưa vào mô hình."),
]
# steps after the model
WEB_AFTER = [("save", "Ghi kết quả", "Lưu mã các việc được gợi ý và điểm để đánh giá sau; không lưu nội dung CV.")]
PII_NAMES = {"[EMAIL]": "Email", "[PHONE]": "Số điện thoại", "[URL]": "Đường link"}  # mark in the text -> name shown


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
                               "detail": str(e) if isinstance(e, ValueError) else "Lỗi máy chủ"})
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
    return list(getattr(recommender, "stages", None) or [("model", "Mô hình", "Mô hình gợi ý việc làm.")])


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
            s["detail"] = f"Văn bản dán vào, {len(text):,} ký tự"
            s["facts"] = [("Nguồn", "Văn bản dán vào"), ("Độ dài", f"{len(text):,} ký tự")]
        else:
            s["detail"] = f"{filename}, {len(data) / 1024:.0f} KB"
            s["facts"] = [("Nguồn", "Tải file"), ("Tên file", filename), ("Kích thước", f"{len(data) / 1024:.1f} KB")]

    with progress.step("extract") as s:
        if use_text:
            raw, pages = text, None
        else:
            raw, pages = extract_text(filename, data)
        s["detail"] = f"Đọc được {len(raw):,} ký tự" + (f" từ {pages} trang PDF" if pages else "")
        s["facts"] = [("Cách đọc", "Trích chữ từ PDF" if pages else "Dùng nguyên văn bản"),
                      *([("Số trang", pages)] if pages else []),
                      ("Số ký tự", f"{len(raw):,}"), ("Số dòng", f"{len(raw.splitlines()):,}"),
                      ("Số từ", f"{len(raw.split()):,}")]

    with progress.step("pii") as s:
        cleaned, counts = scrub(raw)
        cleaned, warnings = check_length(cleaned, from_pdf=pages is not None)
        found = [f"{n} {token.strip('[]').lower()}" for token, n in counts.items() if n]
        s["detail"] = "Đã ẩn " + ", ".join(found) if found else "Không thấy email, điện thoại, link"
        s["facts"] = [*((PII_NAMES.get(t, t), f"{n} → {t}" if n else "không có") for t, n in counts.items()),
                      ("Còn lại", f"{len(cleaned):,} ký tự đưa vào mô hình"), *(("Lưu ý", w) for w in warnings)]

    if getattr(recommender, "stages", None):
        result = recommender.recommend(cleaned, filters, k, progress=progress)
    else:
        with progress.step("model") as s:
            result = recommender.recommend(cleaned, filters, k)
            s["detail"] = f"{len(result.items)} gợi ý"
            s["facts"] = [("Mô hình", f"{recommender.name} {recommender.version}"), ("Số gợi ý", len(result.items))]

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
        s["detail"] = f"Đã lưu {len(items)} gợi ý (không lưu CV)"
        s["facts"] = [("Mã yêu cầu", request_id[:12]), ("Đã lưu", "mã việc, điểm, bộ lọc, ngành đoán được"),
                      ("Không lưu", "nội dung CV, tên file"), ("Số gợi ý", len(items))]

    return RecommendResponse(request_id=request_id, model_name=recommender.name, model_version=recommender.version,
                             predicted_family=result.predicted_family, cv_skills=result.cv_skills,
                             filters=filters.as_dict(), warnings=warnings, items=items)
