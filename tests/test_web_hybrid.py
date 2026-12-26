"""Tests for the hybrid model on the website, with a small made-up model and random text vectors, so
no trained file is needed. Run them with `python -m unittest tests.test_web_hybrid`.
"""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")  # keeps the tests away from the real database

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfTransformer  # noqa: E402
from sklearn.preprocessing import normalize  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from api.cv import CVError  # noqa: E402
from api.db import Base, Job  # noqa: E402
from api.recommender.base import Filters  # noqa: E402
from recommender.hybrid import candidates, embed, finetune, fuse, recommend  # noqa: E402
from recommender.hybrid.online import HybridRecommender, best_rows, to_unit  # noqa: E402
from recommender.hybrid.recommender import (Recommender, bm25_matrix, count_words, first_components,  # noqa: E402
                                            fit_family_classifier, fit_lsa, make_vectorizer, tfidf_matrix)
from recommender.hybrid.text import LEVEL_RANK, level  # noqa: E402

N = 900  # number of made-up jobs, more than the 300 + 300 candidates
FAMILIES = {  # job family -> words of its jobs
    "Data & AI": "python sql statistics tableau models pandas analytics dashboards experiments forecasting".split(),
    "Sales": "salesforce crm negotiation quota prospects accounts pipeline revenue territory outreach".split(),
    "Healthcare": "nursing patient care clinic medication hospital triage charting vitals therapy".split()}
TITLES = {"Data & AI": ["Data Analyst", "Senior Data Scientist", "ML Engineer"],  # job family -> its titles
          "Sales": ["Account Executive", "Sales Lead", "Junior Sales Representative"],
          "Healthcare": ["Registered Nurse", "Clinic Director", "Nursing Intern"]}
# two made-up CVs, one per field
CVS = ["Analyst with 4 years of experience. Python, SQL, Tableau dashboards, statistics, pandas and forecasting models.",
       "Two years closing accounts: Salesforce CRM, negotiation, prospects, outreach, revenue and territory pipeline."]


def make_jobs(rng):
    """Usage: Make the job table. Input: rng (random numbers). Output: a table with descriptions."""
    rows = []
    for i in range(N):
        family = list(FAMILIES)[i % 3]
        rows.append({"job_id": f"j{i}", "company_key": f"c{rng.integers(200)}", "company_name": "", "family": family,
                     "title": str(rng.choice(TITLES[family])), "location_raw": "", "workplace_type": "remote" if i % 2 else "onsite",
                     "employment_type": "full_time", "country": "VN" if i % 50 == 0 else "US", "url": "",
                     "description": " ".join(rng.choice(FAMILIES[family], 12)) + " " + " ".join(rng.choice(sum(FAMILIES.values(), []), 4))})
    return pd.DataFrame(rows)


def make_word_model(jobs):
    """Usage: Build a small word model with every part of the real one. Input: jobs. Output: a Recommender."""
    vec = make_vectorizer(min_df=1).fit(jobs.description + " " + jobs.title)
    desc, title = count_words(jobs.description, vec), count_words(jobs.title, vec)
    tfidf, X = tfidf_matrix(desc, title, 5)
    components, L, _ = fit_lsa(X, 5)
    Xd, families = tfidf.transform(desc), jobs.family.to_numpy()
    clf = fit_family_classifier(Xd, families, np.arange(N))
    weights = {"tfidf": 1, "family": 1, "title": 1, "level": 0.8, "lsa": 0.5, "bm25": 0.25}
    return Recommender(jobs.drop(columns="description"), vec, tfidf, X, *first_components(components, L, 5), clf,
                       clf.predict_proba(Xd).astype(np.float32), weights, 2, bm25_matrix(desc + 5 * title),
                       normalize(TfidfTransformer(sublinear_tf=True).fit_transform(title)).astype(np.float32),
                       np.array([LEVEL_RANK[level(t) or "mid"] for t in jobs.title]), min_words=5)


def fake_vectors(encoder, texts):
    """Usage: Stand in for a language model: the same text always gets the same random vector.
    Input: encoder ("dense" or "first"), texts.
    Output: an array with one row per text.
    """
    seeds = [sum(map(ord, encoder + t)) for t in texts]
    return normalize(np.array([np.random.default_rng(s).normal(size=16) for s in seeds])).astype(np.float32)


class HybridOnTheWebsite(unittest.TestCase):
    """Tests for online.py."""

    @classmethod
    def setUpClass(cls):
        """Usage: Write the made-up trained files, fill a database and load the model once. Input: none. Output: none."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        models = Path(folder.name)
        for target, name, value in ((embed, "EMB", models / "emb"), (finetune, "OUT", models / "finetune"),
                                    (candidates, "SHARED", models), (recommend, "MODEL_FILE", models / "recommender.joblib"),
                                    (embed, "load_encoder", lambda folder, length: "dense" if "ft-ab-dev" in folder else "first"),
                                    (embed, "encode_cvs", fake_vectors),
                                    (embed, "encode", lambda enc, texts, batch: fake_vectors(enc, texts))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            cls.addClassCleanup(patch.stop)
        rng = np.random.default_rng(0)
        cls.jobs = make_jobs(rng)  # made-up jobs
        cls.words = make_word_model(cls.jobs)  # word model
        cls.words.save(recommend.MODEL_FILE)
        finetune.OUT.joinpath("runs", "ft-ab-dev", "epoch1").mkdir(parents=True)
        ids = ["cv0", "cv1"]
        for name, encoder, size in ((fuse.DENSE, "dense", 16), ("minilm", "first", 16), ("jobbert", "", 24)):
            vectors = normalize(rng.normal(size=(N, size)))
            embed.save(name, vectors, fake_vectors(encoder, CVS) if encoder else None, ids, cls.jobs.job_id, {})

        engine = create_engine("sqlite:///" + str(models / "web.db"))
        cls.addClassCleanup(engine.dispose)
        Base.metadata.create_all(engine, tables=[Job.__table__])
        cls.sessions = sessionmaker(bind=engine)  # opens the test database
        with cls.sessions() as session:
            session.add_all(Job(**row, salary_max_year=100_000 if i % 4 == 0 else None)
                            for i, row in enumerate(cls.jobs.to_dict("records")))
            session.add(Job(job_id="new", company_key="new", title="Data Analyst", family="Data & AI", description="python sql"))
            session.commit()
        cls.model = HybridRecommender(cls.sessions)  # the model under test

    @unittest.skipUnless(importlib.util.find_spec("torch"), "fuse.py needs torch")
    def test_same_jobs_as_fuse(self):
        """Usage: Check that the website gives the jobs of the evaluated model. Input: none. Output: none."""
        cvs = pd.DataFrame({"cv_id": ["cv0", "cv1"], "text_title_hidden": CVS})
        pool, _ = candidates.build(self.words, cvs, "test")
        np.savez(candidates.SHARED / "candidates_test.npz", **pool)
        jobs = self.words.jobs
        embed.save("jobbert", None, embed.jobbert_cvs(jobs)[0], ["cv0", "cv1"], jobs.job_id, {})
        rows = fuse.candidate_rows("test", cvs, fuse.DENSE, jobs, embed.load("jobbert", jobs))
        self.assertGreater(min(r["outside"] for r in rows), 0)
        expected = fuse.rank(rows, 3, 1, *embed.job_keys(jobs))
        for text, best in zip(CVS, expected):
            items = self.model.recommend(text, Filters(), 10).items
            self.assertEqual([i.job_id for i in items], jobs.job_id.iloc[best].tolist())

    def test_result(self):
        """Usage: Check the scores, the family, the skills and the company limit. Input: none. Output: none."""
        result = self.model.recommend(CVS[0], Filters(), 20)
        scores = [i.score for i in result.items]
        self.assertEqual((result.predicted_family, len(scores)), ("Data & AI", 20))
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= s <= 1 for s in scores))
        self.assertIn("Python", result.cv_skills)
        companies = self.jobs.set_index("job_id").company_key[[i.job_id for i in result.items]]
        self.assertLessEqual(companies.value_counts().max(), 2)

    def test_filters_and_closed_jobs(self):
        """Usage: Check that only open jobs that pass every filter are returned. Input: none. Output: none."""
        wanted = Filters(country="VN", family="Data & AI", workplace_type="onsite", employment_type="full_time", min_salary=90_000)
        with self.sessions() as session:
            first = self.model.recommend(CVS[0], wanted, 20).items
            self.assertTrue(first)
            for item in first:
                job = session.get(Job, item.job_id)
                self.assertEqual((job.country, job.family, job.workplace_type, job.salary_max_year),
                                 ("VN", "Data & AI", "onsite", 100_000))
            session.get(Job, first[0].job_id).is_active = False
            session.commit()
            try:
                self.assertNotIn(first[0].job_id, [i.job_id for i in self.model.recommend(CVS[0], wanted, 20).items])
            finally:
                session.get(Job, first[0].job_id).is_active = True
                session.commit()
        self.assertEqual(self.model.recommend(CVS[0], Filters(country="FR"), 20).items, [])

    def test_refused_cvs(self):
        """Usage: Check the errors for short and non-English CVs. Input: none. Output: none."""
        for text in ("python sql", "Kế toán viên ba năm kinh nghiệm, lập báo cáo tài chính và quyết toán thuế"):
            with self.assertRaises(CVError):
                self.model.recommend(text, Filters())

    def test_similar(self):
        """Usage: Check similar jobs, also for a job added after the training. Input: none. Output: none."""
        for job_id in ("j3", "new"):
            items = self.model.similar(job_id, 6)
            self.assertEqual(len(items), 6)
            self.assertNotIn(job_id, [i.job_id for i in items])
        self.assertEqual(self.model.similar("missing"), [])

    def test_missing_files(self):
        """Usage: Check the error when a trained file is missing. Input: none. Output: none."""
        with mock.patch.object(recommend, "MODEL_FILE", Path("nowhere/recommender.joblib")):
            with self.assertRaisesRegex(FileNotFoundError, "recommender.joblib"):
                HybridRecommender(self.sessions)

    def test_helpers(self):
        """Usage: Check the filtered ranking and the 0 to 1 scale. Input: none. Output: none."""
        scores, allowed = np.array([0.1, 0.9, 0.5, 0.7]), np.array([True, False, True, True])
        self.assertEqual(best_rows(scores, allowed, 2).tolist(), [3, 2])
        self.assertEqual(best_rows(scores, allowed, 10).tolist(), [3, 2, 0])
        self.assertEqual(to_unit([0])[0], 0.5)


if __name__ == "__main__":
    unittest.main()
