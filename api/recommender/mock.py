"""A simple rule-based recommender, used until a real model is connected. Its score is 0.55 x shared
skills + 0.30 x same job family + 0.15 x title words found in the CV. The same CV always gives the
same result.
"""
import re
from collections import Counter

from sqlalchemy import case, func, select

from api.db import Job
from api.recommender.base import Filters, NullProgress, Progress, Recommendation, RecommendResult
from api.skills import find_skills
from pipeline.families import family_of

CANDIDATES = 3000  # most jobs scored for one CV
DESCRIPTION_CHARS = 4000   # only the start of each description is scanned, to stay fast
MAX_PER_COMPANY = 2  # most jobs shown per company
WORD_RE = re.compile(r"[a-z][a-z+#.]{2,}")  # finds the words of a title or CV
# title words that say nothing about the occupation
TITLE_STOP = {"senior", "junior", "lead", "staff", "principal", "intern", "and", "the", "for", "with",
              "remote", "hybrid", "contract", "full", "time", "part", "level", "associate", "head"}


def guess_family(cv_text):
    """Usage: Guess the job family of a CV.
    Input: cv_text.
    Output: the family, or None.
    """
    return explain_family(cv_text)[0]


def explain_family(cv_text):
    """Usage: Guess the job family from the first short lines, else from the most common family of
    all short lines.
    Input: cv_text.
    Output: (family or None, list of facts shown on the website).
    """
    lines = [l.strip() for l in cv_text.split("\n") if 2 < len(l.strip()) <= 80]
    for i, line in enumerate(lines[:8]):
        family, matched = family_of(line)
        if family:
            return family, [("Ngành", family), ("Căn cứ", f"dòng {i + 1} của CV: “{line}”"),
                            ("Khớp luật", f"chứa “{matched.lower()}” → {family}"),
                            ("Cách đoán", "luật tiêu đề của nhóm (pipeline/families.py) trên 8 dòng đầu")]
    votes = Counter(f for f, _ in map(family_of, lines) if f)
    if not votes:
        return None, [("Ngành", "không xác định"), ("Lý do", "không dòng nào khớp luật ngành nghề")]
    family, n = votes.most_common(1)[0]
    return family, [("Ngành", family), ("Căn cứ", f"{n} dòng trong CV khớp ngành này, nhiều nhất"),
                    ("Các ngành khác", ", ".join(f"{f} ({c})" for f, c in votes.most_common(4)[1:]) or "không có")]


def title_words(title):
    """Usage: Get the useful words of a job title.
    Input: title.
    Output: a set of words.
    """
    return {w for w in WORD_RE.findall((title or "").lower()) if w not in TITLE_STOP}


class MockRecommender:
    """Rule-based recommender with the methods listed in base.py."""

    name = "mock"  # name shown on the website
    version = "mock-0.1"  # version saved with each result
    stages = [  # steps for the diagram: (id, name shown, explanation shown)
        ("family", "Đoán ngành", "Đoán nhóm ngành nghề của CV (1 trong 19 nhóm, vd. Data & AI) từ dòng tiêu đề."),
        ("skills", "Trích kỹ năng", "Tìm các kỹ năng (Python, SQL, AWS…) có trong CV theo từ điển kỹ năng."),
        ("retrieve", "Lọc ứng viên", f"Lấy tối đa {CANDIDATES:,} tin còn hạn khớp bộ lọc, ưu tiên cùng ngành, mới nhất."),
        ("score", "Chấm điểm", "Điểm = 0,55 × trùng kỹ năng + 0,30 × cùng ngành + 0,15 × từ tiêu đề có trong CV."),
        ("diversify", "Đa dạng hoá", f"Giữ tối đa {MAX_PER_COMPANY} việc mỗi công ty để danh sách không bị một công ty chiếm."),
    ]

    def __init__(self, session_factory):
        """Usage: Store the database access.
        Input: session_factory (opens a database session).
        Output: none.
        """
        self.session_factory = session_factory  # opens a database session

    def _candidates(self, session, filters, prefer_family, exclude=None, limit=CANDIDATES):
        """Usage: Read the newest open jobs that pass the filters.
        Input: session, filters, prefer_family (family listed first), exclude (job id to leave out),
        limit (most jobs).
        Output: a list of rows.
        """
        query = select(Job.job_id, Job.title, Job.company_key, Job.family,
                       func.substr(Job.description, 1, DESCRIPTION_CHARS).label("text")
                       ).where(Job.is_active.is_(True))
        for column in ("country", "workplace_type", "employment_type", "family"):
            value = getattr(filters, column)
            if value:
                query = query.where(getattr(Job, column) == value)
        if filters.min_salary:
            query = query.where(Job.salary_max_year >= filters.min_salary)
        if exclude:
            query = query.where(Job.job_id != exclude)
        order = [Job.posted_at.desc(), Job.job_id]
        if prefer_family:
            order.insert(0, case((Job.family == prefer_family, 0), else_=1))
        return session.execute(query.order_by(*order).limit(limit)).all()

    def _score(self, rows, skills, family, words):
        """Usage: Score the jobs for a CV.
        Input: rows (from _candidates), skills and words (of the CV), family (of the CV).
        Output: a list of (score, row, shared skills, same family), best first.
        """
        scored = []
        for row in rows:
            job_skills = find_skills(f"{row.title}\n{row.text}")
            matched = sorted(skills & job_skills)
            skill_part = min(1.0, len(matched) / max(3, min(len(skills), 8))) if skills else 0.0
            same_family = bool(family) and row.family == family
            title = title_words(row.title)
            title_part = len(title & words) / len(title) if title else 0.0
            score = 0.55 * skill_part + 0.30 * same_family + 0.15 * title_part
            scored.append((round(score, 3), row, matched, same_family))
        scored.sort(key=lambda s: (-s[0], s[1].job_id))
        return scored

    def _diversify(self, scored, k, stats=None):
        """Usage: Pick the best jobs with a limit per company, and write a reason for each.
        Input: scored (from _score), k (number of jobs), stats (dict that receives the number of
        skipped jobs).
        Output: a list of Recommendation.
        """
        items, per_company = [], Counter()
        for score, row, matched, same_family in scored:
            if per_company[row.company_key] >= MAX_PER_COMPANY:
                if stats is not None:
                    stats["skipped"] = stats.get("skipped", 0) + 1
                continue
            per_company[row.company_key] += 1
            parts = []
            if same_family:
                parts.append(f"Cùng ngành {row.family}")
            if matched:
                parts.append(f"trùng {len(matched)} kỹ năng")
            reason = " · ".join(parts) or "Mới đăng, phù hợp bộ lọc"
            items.append(Recommendation(row.job_id, score, matched, reason[0].upper() + reason[1:]))
            if len(items) == k:
                break
        return items

    def recommend(self, cv_text, filters: Filters, k=20, progress: Progress | None = None):
        """Usage: Recommend jobs for a CV.
        Input: cv_text, filters, k (number of jobs), progress (reports the steps).
        Output: a RecommendResult.
        """
        progress = progress or NullProgress()
        with progress.step("family") as s:
            family, s["facts"] = explain_family(cv_text)
            s["detail"] = f"Ngành: {family}" if family else "Không đoán được ngành"
        with progress.step("skills") as s:
            skills = find_skills(cv_text)
            words = set(WORD_RE.findall(cv_text.lower()))
            names = sorted(skills)
            s["detail"] = f"Tìm thấy {len(skills)} kỹ năng" + (f": {', '.join(names[:3])}…" if len(names) > 3 else
                                                              f": {', '.join(names)}" if names else "")
            s["facts"] = [("Số kỹ năng", len(names)), ("Danh sách", ", ".join(names) or "không có"),
                          ("Từ điển", "api/skills.py, khớp theo cụm 1–3 từ")]
        with progress.step("retrieve") as s:
            with self.session_factory() as session:
                rows = self._candidates(session, filters, prefer_family=family)
            same = sum(r.family == family for r in rows) if family else 0
            s["detail"] = f"Lấy {len(rows):,} tin để chấm" + (f", {same:,} cùng ngành" if family else "")
            s["facts"] = [("Số tin lấy ra", f"{len(rows):,} (tối đa {CANDIDATES:,})"),
                          *([("Cùng ngành", f"{same:,} tin {family}")] if family else []),
                          ("Bộ lọc", ", ".join(f"{k}={v}" for k, v in filters.as_dict().items()) or "không có"),
                          ("Thứ tự", "cùng ngành trước, rồi tin mới nhất")]
        with progress.step("score") as s:
            scored = self._score(rows, skills, family, words)
            s["detail"] = (f"Chấm {len(scored):,} tin, cao nhất {scored[0][0]:.2f}: {scored[0][1].title}"
                           if scored else "Không có tin nào để chấm")
            s["facts"] = [("Công thức", "0,55 × kỹ năng + 0,30 × cùng ngành + 0,15 × tiêu đề"),
                          ("Số tin chấm", f"{len(scored):,}"),
                          *((f"#{i + 1}  {sc:.2f}", f"{row.title} · trùng {len(m)} kỹ năng")
                            for i, (sc, row, m, _) in enumerate(scored[:3]))]
        with progress.step("diversify") as s:
            stats = {}
            items = self._diversify(scored, k, stats)
            companies = len({r.company_key for _, r, _, _ in scored if r.job_id in {i.job_id for i in items}})
            s["detail"] = f"Giữ {len(items)} việc từ {companies} công ty"
            s["facts"] = [("Kết quả", f"{len(items)} việc (k={k})"), ("Số công ty", companies),
                          ("Bỏ qua", f"{stats.get('skipped', 0)} tin vì công ty đã đủ {MAX_PER_COMPANY} việc")]
        return RecommendResult(family, items, sorted(skills))

    def similar(self, job_id, k=6):
        """Usage: Find jobs similar to one job.
        Input: job_id, k (number of jobs).
        Output: a list of Recommendation, empty if the job does not exist.
        """
        with self.session_factory() as session:
            job = session.get(Job, job_id)
            if job is None:
                return []
            rows = self._candidates(session, Filters(family=job.family or None), prefer_family=None,
                                    exclude=job_id, limit=1000)
        skills = find_skills(f"{job.title}\n{job.description[:DESCRIPTION_CHARS]}")
        return self._diversify(self._score(rows, skills, job.family, title_words(job.title)), k)
