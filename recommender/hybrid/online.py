"""The hybrid model for the website: it recommends jobs for one new CV, with the same three scores and
weights as fuse.py. Turn it on with `RECOMMENDER=recommender.hybrid.online:HybridRecommender` in the
.env file. It needs the trained files in data/models/ and the real jobs in the web database.
"""
import json
import threading
from collections import Counter

import numpy as np
import pandas as pd
from sqlalchemy import select

from api.cv import CVError
from api.db import Job
from api.recommender.base import Filters, NullProgress, RecommendResult, explain_jobs, open_jobs
from api.skills import find_skills
from recommender.hybrid import embed, finetune, recommend
from recommender.hybrid.fuse import DENSE, DENSE_POOL, z
from recommender.hybrid.recommender import POOL, top_k

W_DENSE, W_TITLE = 3, 1  # weights of MiniLM and JobBERT, chosen by fuse.py; the word model has weight 1
WEIGHT_SUM = 1 + W_DENSE + W_TITLE  # used to bring the final score to one scale
ENCODER = ("runs", "ft-ab-dev", "epoch1")  # folder of the fine-tuned MiniLM inside data/models/finetune/


def best_rows(scores, allowed, n):
    """Usage: Find the best jobs that pass the filters.
    Input: scores (one per job), allowed (True or False per job), n (most jobs).
    Output: job rows, best first.
    """
    rows = np.flatnonzero(allowed)
    if len(rows) > n:
        rows = rows[np.argpartition(-scores[rows], n)[:n]]
    return rows[np.argsort(-scores[rows], kind="stable")]


def fuse_scores(base, dense, title, allowed):
    """Usage: Combine the three scores of one CV, as fuse.py does.
    Input: base (word model), dense (MiniLM), title (function: job rows -> JobBERT scores), allowed
    (True or False per job).
    Output: (job rows, final scores, number of jobs found only by MiniLM).
    """
    words = best_rows(base, allowed, POOL)
    if not len(words):
        return words, np.zeros(0), 0
    extra = np.setdiff1d(best_rows(dense, allowed, DENSE_POOL), words)
    rows = np.concatenate([words, extra])
    word_scores = np.concatenate([base[words], np.full(len(extra), base[words].min())])
    return rows, z(word_scores) + W_DENSE * z(dense[rows]) + W_TITLE * z(title(rows)), len(extra)


def to_unit(fused):
    """Usage: Bring final scores between 0 and 1 for the website; 0.5 is an average candidate of the CV.
    Input: fused (final scores).
    Output: an array.
    """
    return 1 / (1 + np.exp(-np.asarray(fused, dtype=float) / WEIGHT_SUM))


class HybridRecommender:
    """Hybrid model with the methods listed in api/recommender/base.py."""

    name = "hybrid"  # name shown on the website
    version = f"hybrid-{DENSE}"  # version saved with each result
    stages = [  # steps for the diagram: (id, name shown, explanation shown)
        ("words", "Word match", "Score every job by wording: TF-IDF, BM25, LSA, job family, title and seniority."),
        ("meaning", "Meaning match", "Compare the CV with job descriptions using MiniLM fine-tuned on the team's data."),
        ("titles", "Title match", "Compare job titles with the jobs closest to the CV using JobBERT-v2."),
        ("score", "Combine scores", f"Normalize, then add: words + {W_DENSE} × meaning + {W_TITLE} × title."),
        ("diversify", "Diversify", "Keep at most 2 jobs per company and never repeat the same title."),
    ]

    def __init__(self, session_factory):
        """Usage: Load the trained files (up to a minute, about 3 GB of memory).
        Input: session_factory (opens a database session).
        Output: none; raises FileNotFoundError if a trained file is missing.
        """
        encoder = finetune.OUT.joinpath(*ENCODER)
        needed = [recommend.MODEL_FILE, encoder] + [embed.EMB / name / file for name in (DENSE, "minilm", "jobbert")
                                                    for file in ("jobs.npy", "job_ids.json")]
        missing = [str(p) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError("The hybrid model needs these trained files (README, Section 5): " + ", ".join(missing))
        self.session_factory = session_factory  # opens a database session
        self.words = recommend.load_model(recommend.MODEL_FILE)  # word model
        self.job_ids = pd.Index(self.words.jobs.job_id.astype(str))  # id of each job row
        self.dense = self._vectors(DENSE).astype(np.float32)  # job vectors of the fine-tuned MiniLM
        self.first = self._vectors(embed.FIRST_STAGE).astype(np.float32)  # job vectors of the original MiniLM
        self.titles = self._vectors("jobbert")  # title vectors of JobBERT, read from disk when needed
        spec = embed.SPECS[embed.FIRST_STAGE]
        self.dense_encoder = embed.load_encoder(str(encoder), finetune.MAX_LEN)  # fine-tuned MiniLM
        self.first_encoder = embed.load_encoder(spec["id"], spec["max_len"])  # original MiniLM
        self.lock = threading.Lock()  # the encoders read one text at a time

    def _vectors(self, name):
        """Usage: Open the job vectors of one language model, and check their order.
        Input: name (folder in data/models/emb/).
        Output: an array with one row per job; raises ValueError if the jobs differ.
        """
        folder = embed.EMB / name
        if json.loads((folder / "job_ids.json").read_text(encoding="utf-8")) != self.job_ids.tolist():
            raise ValueError(f"{folder} was made from other jobs than {recommend.MODEL_FILE}")
        return np.load(folder / "jobs.npy", mmap_mode="r")

    def _allowed(self, session, filters):
        """Usage: Find the job rows that are open and pass the filters.
        Input: session, filters.
        Output: True or False per job row.
        """
        rows = self.job_ids.get_indexer(session.scalars(open_jobs(select(Job.job_id), filters)).all())
        allowed = np.zeros(len(self.job_ids), dtype=bool)
        allowed[rows[rows >= 0]] = True  # -1 is a job added after the training, which has no vectors
        return allowed

    def _check(self, text):
        """Usage: Refuse a CV that the model cannot read.
        Input: text.
        Output: none; raises CVError with a message for the user.
        """
        known, total = self.words.known_words(text)
        if total and known / total < self.words.min_english:
            raise CVError(f"The model only understands {known}/{total} words in the CV. Only English CVs are supported for now.")
        if known < self.words.min_words:
            raise CVError(f"CV is too short: only {known} usable words, at least {self.words.min_words} needed. "
                          "Please add experience, skills and education.")

    def recommend(self, cv_text, filters: Filters, k=20, progress=None):
        """Usage: Recommend jobs for a CV.
        Input: cv_text, filters, k (number of jobs), progress (reports the steps).
        Output: a RecommendResult; raises CVError if the CV is too short or not in English.
        """
        progress = progress or NullProgress()
        words, title = self.words, self.words.jobs.title
        with progress.step("words") as s:
            self._check(cv_text)
            parts = words.cv_parts([cv_text])
            base = words.combine(words.similarities(parts))[0]
            chances = parts["family"][0]
            top = np.argsort(-chances)[:3]
            family = str(words.classifier.classes_[top[0]])
            s["detail"] = f"Scored {len(base):,} jobs, family: {family}"
            s["facts"] = [("Jobs scored", f"{len(base):,}"), ("Top match", title.iloc[int(base.argmax())]),
                          ("Predicted family", ", ".join(f"{words.classifier.classes_[i]} ({chances[i]:.0%})" for i in top))]
        with progress.step("meaning") as s:
            with self.lock:
                dense = self.dense @ embed.encode_cvs(self.dense_encoder, [cv_text])[0]
            s["detail"] = f"Closest in meaning: {title.iloc[int(dense.argmax())]}"
            s["facts"] = [("Model", "all-MiniLM-L6-v2, fine-tuned"), ("Highest similarity", f"{dense.max():.2f}")]
        with progress.step("titles") as s:
            with self.lock:
                first = self.first @ embed.encode_cvs(self.first_encoder, [cv_text])[0]
            near = best_rows(first, np.ones(len(first), dtype=bool), embed.PRF_DOCS)
            cv_title = embed.title_channel(self.titles, near[None, :])[0]
            common = [t for t, _ in Counter(title.iloc[near]).most_common(3)]
            s["detail"] = f"Title closest to the CV: {common[0]}"
            s["facts"] = [("Model", "JobBERT-v2"), ("Based on", f"{len(near)} jobs closest to the CV"),
                          ("Common titles", ", ".join(common))]
        with self.session_factory() as session:
            with progress.step("score") as s:
                allowed = self._allowed(session, filters)
                rows, fused, extra = fuse_scores(base, dense, lambda r: self.titles[r].astype(np.float32) @ cv_title, allowed)
                s["detail"] = (f"Combined scores for {len(rows):,} candidates" if len(rows) else "No jobs match the filters")
                s["facts"] = [("Jobs matching filters", f"{allowed.sum():,}"),
                              ("Filters", ", ".join(f"{a}={b}" for a, b in filters.as_dict().items()) or "none"),
                              ("Candidates", f"{len(rows):,}, of which {extra} found only by MiniLM")]
            with progress.step("diversify") as s:
                best = (top_k(fused[None, :], words.companies[rows], k, words.company_cap, words.postings[rows])[0]
                        if len(rows) else np.zeros(0, dtype=int))
                skills = find_skills(cv_text)
                items = explain_jobs(session, self.job_ids[rows[best]].tolist(), to_unit(fused[best]), skills, family)
                companies = len(set(words.companies[rows[best]]))
                s["detail"] = f"Kept {len(items)} jobs from {companies} companies"
                s["facts"] = [("Result", f"{len(items)} jobs (k={k})"), ("Companies", companies)]
        return RecommendResult(family, items, sorted(skills))

    def similar(self, job_id, k=6):
        """Usage: Find jobs similar to one job, by the vectors of the fine-tuned MiniLM.
        Input: job_id, k (number of jobs).
        Output: a list of Recommendation, empty if the job does not exist.
        """
        with self.session_factory() as session:
            job = session.get(Job, job_id)
            if job is None:
                return []
            row = int(self.job_ids.get_indexer([job_id])[0])
            if row >= 0:
                vector = self.dense[row]
            else:  # a job added after the training: make its vector now
                text = embed.job_text(job.title, job.description, finetune.TEXT_CHARS)
                with self.lock:
                    vector = embed.encode(self.dense_encoder, [text], 1)[0]
            allowed = self._allowed(session, Filters())
            if row >= 0:  # leave out the job itself and its copies in other cities
                allowed &= self.words.postings != self.words.postings[row]
            scores = self.dense @ vector
            rows = best_rows(scores, allowed, POOL)
            if not len(rows):
                return []
            best = rows[top_k(scores[rows][None, :], self.words.companies[rows], k, self.words.company_cap,
                              self.words.postings[rows])[0]]
            skills = find_skills(f"{job.title}\n{job.description}")
            return explain_jobs(session, self.job_ids[best].tolist(), scores[best], skills, job.family)
