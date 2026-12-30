"""A simple rule-based recommender that needs no index, used by the tests. Its score is 0.55 x shared
skills + 0.30 x same job family + 0.15 x title words found in the CV. The same CV always gives the
same result.
"""
import re
from collections import Counter

from sqlalchemy import case, func, select

from api.db import Job
from api.recommender.base import Filters, NullProgress, Progress, Recommendation, RecommendResult, open_jobs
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
            return family, [("Family", family), ("Based on", f"CV line {i + 1}: \"{line}\""),
                            ("Rule match", f"contains \"{matched.lower()}\" → {family}"),
                            ("Method", "team title rules (pipeline/families.py) on the first 8 lines")]
    votes = Counter(f for f, _ in map(family_of, lines) if f)
    if not votes:
        return None, [("Family", "unknown"), ("Reason", "no line matches a job family rule")]
    family, n = votes.most_common(1)[0]
    return family, [("Family", family), ("Based on", f"{n} CV lines match this family, the most of any"),
                    ("Other families", ", ".join(f"{f} ({c})" for f, c in votes.most_common(4)[1:]) or "none")]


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
        ("family", "Guess family", "Guess the CV's job family (1 of 19, e.g. Data & AI) from its title lines."),
        ("skills", "Extract skills", "Find skills (Python, SQL, AWS…) in the CV using the skill dictionary."),
        ("retrieve", "Find candidates", f"Take up to {CANDIDATES:,} open jobs matching the filters, same family and newest first."),
        ("score", "Score", "Score = 0.55 × skill overlap + 0.30 × same family + 0.15 × title words found in the CV."),
        ("diversify", "Diversify", f"Keep at most {MAX_PER_COMPANY} jobs per company so no single company dominates the list."),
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
        query = open_jobs(select(Job.job_id, Job.title, Job.company_key, Job.family,
                                 func.substr(Job.description, 1, DESCRIPTION_CHARS).label("text")), filters)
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
                parts.append(f"Same family {row.family}")
            if matched:
                parts.append(f"{len(matched)} matching skills")
            reason = " · ".join(parts) or "Recently posted, matches filters"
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
            s["detail"] = f"Family: {family}" if family else "Could not guess the family"
        with progress.step("skills") as s:
            skills = find_skills(cv_text)
            words = set(WORD_RE.findall(cv_text.lower()))
            names = sorted(skills)
            s["detail"] = f"Found {len(skills)} skills" + (f": {', '.join(names[:3])}…" if len(names) > 3 else
                                                              f": {', '.join(names)}" if names else "")
            s["facts"] = [("Skills", len(names)), ("List", ", ".join(names) or "none"),
                          ("Dictionary", "api/skills.py, matches 1–3 word phrases")]
        with progress.step("retrieve") as s:
            with self.session_factory() as session:
                rows = self._candidates(session, filters, prefer_family=family)
            same = sum(r.family == family for r in rows) if family else 0
            s["detail"] = f"Took {len(rows):,} jobs to score" + (f", {same:,} in the same family" if family else "")
            s["facts"] = [("Jobs taken", f"{len(rows):,} (max {CANDIDATES:,})"),
                          *([("Same family", f"{same:,} {family} jobs")] if family else []),
                          ("Filters", ", ".join(f"{k}={v}" for k, v in filters.as_dict().items()) or "none"),
                          ("Order", "same family first, then newest")]
        with progress.step("score") as s:
            scored = self._score(rows, skills, family, words)
            s["detail"] = (f"Scored {len(scored):,} jobs, best {scored[0][0]:.2f}: {scored[0][1].title}"
                           if scored else "No jobs to score")
            s["facts"] = [("Formula", "0.55 × skills + 0.30 × same family + 0.15 × title"),
                          ("Jobs scored", f"{len(scored):,}"),
                          *((f"#{i + 1}  {sc:.2f}", f"{row.title} · {len(m)} matching skills")
                            for i, (sc, row, m, _) in enumerate(scored[:3]))]
        with progress.step("diversify") as s:
            stats = {}
            items = self._diversify(scored, k, stats)
            companies = len({r.company_key for _, r, _, _ in scored if r.job_id in {i.job_id for i in items}})
            s["detail"] = f"Kept {len(items)} jobs from {companies} companies"
            s["facts"] = [("Result", f"{len(items)} jobs (k={k})"), ("Companies", companies),
                          ("Skipped", f"{stats.get('skipped', 0)} jobs because the company already had {MAX_PER_COMPANY}")]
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
