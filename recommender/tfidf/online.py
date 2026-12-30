"""The TF-IDF model for the website: it compares one new CV with every open job by cosine similarity.
It is the default model of the website. It uses the index made by `python -m recommender.tfidf`; if
there is none, it makes one from the jobs in the web database.
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sqlalchemy import select

from api.cv import CVError
from api.db import Job
from api.recommender.base import Filters, NullProgress, RecommendResult, explain_jobs, open_jobs
from api.skills import find_skills
from recommender.tfidf import model

MAX_PER_COMPANY = 2  # most jobs shown per company
MAX_NEW = 2000  # most jobs outside the index scored for one CV
FAMILY_JOBS = 20  # best jobs that decide the family of a CV
MIN_WORDS = 15  # known words a CV needs
MAX_ACCENTED = 0.1  # share of words with accented letters; more means the CV is not in English (ours have 0.01)


class TfidfRecommender:
    """TF-IDF model with the methods listed in api/recommender/base.py."""

    name = "tfidf"  # name shown on the website
    version = "tfidf-1.0"  # version saved with each result
    stages = [  # steps for the diagram: (id, name shown, explanation shown)
        ("words", "Compute TF-IDF", "Turn the CV into word weights: words that are rare across job postings weigh more."),
        ("retrieve", "Filter jobs", "Keep only open jobs that match the filters."),
        ("score", "Score", "Score = cosine similarity between the CV and each job posting."),
        ("diversify", "Diversify", f"Keep at most {MAX_PER_COMPANY} jobs per company and never repeat the same title."),
    ]

    def __init__(self, session_factory):
        """Usage: Load the index, or make one from the web database.
        Input: session_factory (opens a database session).
        Output: none; raises RuntimeError if there is no index and no job.
        """
        self.session_factory = session_factory  # opens a database session
        if (model.MODEL_DIR / "jobs_meta.parquet").exists():
            index = model.Recommender.load(model.MODEL_DIR)
            self.vectorizer, self.matrix, jobs = index.vectorizer, index.matrix, index.jobs
        else:
            with session_factory() as session:
                rows = session.execute(select(Job.job_id, Job.title, Job.family, Job.description)).all()
            if not rows:
                raise RuntimeError("No jobs yet: run `python -m api.seed_demo` or `python -m api.load_jobs` first")
            self.vectorizer = model.TfidfVectorizer(**model.VECTORIZER_SETTINGS)  # turns text into TF-IDF values
            # TF-IDF values, one row per job
            self.matrix = self.vectorizer.fit_transform(model.job_text(r.title, r.description) for r in rows).tocsr()
            jobs = pd.DataFrame(rows, columns=["job_id", "title", "family", "description"])
        self.job_ids = pd.Index(jobs.job_id.astype(str))  # id of each matrix row
        self.families = jobs.family.fillna("").to_numpy()  # family of each matrix row
        self.words_of = self.vectorizer.build_analyzer()  # splits a text into words

    def _vector(self, text):
        """Usage: Turn a CV into TF-IDF values.
        Input: text.
        Output: (matrix with one row, known words, all words); raises CVError if the CV is too short
        or not in English.
        """
        text = model.model_text(text)
        words = self.words_of(text)
        known = sum(w in self.vectorizer.vocabulary_ for w in words)
        if sum(not w.isascii() for w in words) > MAX_ACCENTED * len(words):
            raise CVError("The CV does not seem to be in English. Only English CVs are supported for now.")
        if known < MIN_WORDS:
            raise CVError(f"CV is too short: only {known} usable words, at least {MIN_WORDS} needed. "
                          "Please add experience, skills and education.")
        return self.vectorizer.transform([text]), known, len(words)

    def _candidates(self, session, filters):
        """Usage: Find the open jobs that pass the filters, and the TF-IDF values of those not in the index.
        Input: session, filters.
        Output: (table with job_id, company_key, title and row, matrix of the new jobs); the row of a
        new job follows those of the index.
        """
        jobs = pd.DataFrame(session.execute(open_jobs(select(Job.job_id, Job.company_key, Job.title), filters)).all(),
                            columns=["job_id", "company_key", "title"])
        jobs["row"] = self.job_ids.get_indexer(jobs.job_id)
        new = jobs.index[jobs.row < 0][:MAX_NEW]  # such as jobs just added by employers
        texts = {}
        for start in range(0, len(new), 500):  # SQLite limits the values of one query
            query = select(Job.job_id, Job.title, Job.description).where(Job.job_id.in_(jobs.job_id[new[start:start + 500]].tolist()))
            texts |= {j.job_id: model.job_text(j.title, j.description) for j in session.execute(query)}
        extra = (self.vectorizer.transform([texts[i] for i in jobs.job_id[new]]) if len(new)
                 else sparse.csr_matrix((0, self.matrix.shape[1]), dtype=np.float32))
        jobs.loc[new, "row"] = np.arange(len(new)) + len(self.job_ids)
        return jobs[jobs.row >= 0], extra

    def _scores(self, vector, extra):
        """Usage: Compare one text with every job.
        Input: vector (its TF-IDF values), extra (matrix of the new jobs).
        Output: one cosine similarity per row, the new jobs last.
        """
        return np.concatenate([(m @ vector.T).toarray().ravel() for m in (self.matrix, extra)])

    @staticmethod
    def _pick(jobs, k):
        """Usage: Pick the best jobs with a limit per company, each company and title once.
        Input: jobs (table with score), k (number of jobs).
        Output: a smaller table, best first.
        """
        chosen, companies, shown = [], Counter(), set()
        ranked = jobs[jobs.score > 0].sort_values(["score", "job_id"], ascending=[False, True])
        for job in ranked.itertuples():
            posting = (job.company_key, job.title.lower().strip())
            if companies[job.company_key] >= MAX_PER_COMPANY or posting in shown:
                continue
            companies[job.company_key] += 1
            shown.add(posting)
            chosen.append(job.Index)
            if len(chosen) == k:
                break
        return ranked.loc[chosen]

    def recommend(self, cv_text, filters: Filters, k=20, progress=None):
        """Usage: Recommend jobs for a CV.
        Input: cv_text, filters, k (number of jobs), progress (reports the steps).
        Output: a RecommendResult; raises CVError if the CV is too short or not in English.
        """
        progress = progress or NullProgress()
        with progress.step("words") as s:
            vector, known, total = self._vector(cv_text)
            terms = self.vectorizer.get_feature_names_out()[vector.indices[np.argsort(-vector.data)[:8]]]
            s["detail"] = f"{known:,}/{total:,} words found in the vocabulary"
            s["facts"] = [("Vocabulary", f"{self.matrix.shape[1]:,} words"), ("Top words", ", ".join(terms))]
        with self.session_factory() as session:
            with progress.step("retrieve") as s:
                jobs, extra = self._candidates(session, filters)
                s["detail"] = f"{len(jobs):,} jobs match the filters"
                s["facts"] = [("Filters", ", ".join(f"{a}={b}" for a, b in filters.as_dict().items()) or "none"),
                              ("New jobs outside the index", f"{extra.shape[0]:,}")]
            with progress.step("score") as s:
                scores = self._scores(vector, extra)
                jobs = jobs.assign(score=scores[jobs.row])
                near = np.argsort(-scores[:len(self.job_ids)])[:FAMILY_JOBS]
                votes = Counter(f for f in self.families[near] if f).most_common(1)
                family = votes[0][0] if votes else None
                s["detail"] = f"Best {jobs.score.max():.2f}" if len(jobs) else "No jobs match the filters"
                s["facts"] = [("Jobs scored", f"{len(jobs):,}"),
                              ("Predicted family", f"{family}, from the {FAMILY_JOBS} jobs closest to the CV" if family else "unknown")]
            with progress.step("diversify") as s:
                best = self._pick(jobs, k)
                skills = find_skills(cv_text)
                items = explain_jobs(session, best.job_id.tolist(), best.score, skills, family)
                s["detail"] = f"Kept {len(items)} jobs from {best.company_key.nunique()} companies"
                s["facts"] = [("Result", f"{len(items)} jobs (k={k})"), ("Companies", best.company_key.nunique())]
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
            vector = self.vectorizer.transform([model.job_text(job.title, job.description)])
            jobs, extra = self._candidates(session, Filters())
            jobs = jobs.assign(score=self._scores(vector, extra)[jobs.row])
            same = (jobs.company_key == job.company_key) & (jobs.title.str.lower().str.strip() == job.title.lower().strip())
            best = self._pick(jobs[~same & (jobs.job_id != job_id)], k)
            return explain_jobs(session, best.job_id.tolist(), best.score, find_skills(f"{job.title}\n{job.description}"), job.family)
