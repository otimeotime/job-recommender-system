"""Tests for the TF-IDF model on the website, on a temporary database with made-up jobs. Run them
with `python -m unittest tests.test_web_tfidf`.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")  # keeps the tests away from the real database

import numpy as np  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from api.cv import CVError  # noqa: E402
from api.db import Base, Job  # noqa: E402
from api.recommender.base import Filters  # noqa: E402
from recommender.tfidf import model  # noqa: E402
from recommender.tfidf.online import TfidfRecommender  # noqa: E402

DATA = "python sql statistics tableau pandas analytics dashboards experiments forecasting reporting".split()  # words of data jobs
CARE = "nursing patient clinic medication hospital triage charting vitals therapy ward".split()  # words of care jobs
CV = "Analyst. " + " ".join(DATA) + ". Built dashboards and reporting with python, sql and tableau."  # made-up CV


def make_job(i, **values):
    """Usage: Make one job. Input: i (number), values (fields to change). Output: a Job."""
    words, title, family = (DATA, "Data Analyst", "Data & AI") if i % 2 else (CARE, "Registered Nurse", "Healthcare")
    text = " ".join(np.random.default_rng(i).choice(words, 8))
    fields = dict(job_id=f"j{i}", title=f"{title} {i % 7}", family=family, company_key=f"c{i % 15}", description=text,
                  country="VN" if i % 3 == 0 else "US", salary_max_year=90_000 if i % 5 == 0 else None)
    return Job(**fields | values)


class TfidfOnTheWebsite(unittest.TestCase):
    """Tests for online.py."""

    def setUp(self):
        """Usage: Fill a database, and load the model without a saved index. Input: none. Output: none."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)  # temporary folder
        patch = mock.patch.object(model, "MODEL_DIR", self.folder / "index")
        patch.start()
        self.addCleanup(patch.stop)
        engine = create_engine(f"sqlite:///{self.folder / 'web.db'}")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine, tables=[Job.__table__])
        self.sessions = sessionmaker(bind=engine)  # opens the test database
        self.add(*(make_job(i) for i in range(120)))
        self.model = TfidfRecommender(self.sessions)  # the model under test

    def add(self, *jobs):
        """Usage: Save jobs in the database. Input: jobs. Output: none."""
        with self.sessions() as session:
            session.add_all(jobs)
            session.commit()

    def test_result(self):
        """Usage: Check the family, the order, the scores and the limits. Input: none. Output: none."""
        result = self.model.recommend(CV, Filters(), 10)
        scores = [i.score for i in result.items]
        self.assertEqual((result.predicted_family, len(scores)), ("Data & AI", 10))
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 < s <= 1 for s in scores))
        self.assertIn("Python", result.cv_skills)
        with self.sessions() as session:
            jobs = [session.get(Job, i.job_id) for i in result.items]
        companies = [j.company_key for j in jobs]
        self.assertLessEqual(max(map(companies.count, companies)), 2)
        self.assertEqual(len({(j.company_key, j.title) for j in jobs}), 10)

    def test_step_popups(self):
        """Usage: Check that each model step reports what it read, what it produced and its table.
        Input: none. Output: none.
        """
        from api.recommend_flow import Progress
        done = {}
        progress = Progress(lambda _event, data: done.__setitem__(data["id"], data) if data["status"] == "done" else None)
        result = self.model.recommend(CV, Filters(), 10, progress=progress)
        self.assertEqual(set(done), {"words", "retrieve", "score", "diversify"})
        self.assertTrue(all(s["input"] and s["output"] for s in done.values()))
        self.assertTrue(all(len(s["how"]) >= 3 for s in done.values()))
        self.assertEqual(done["words"]["tables"][0]["head"], ["Word", "Times in CV", "TF", "IDF", "Weight"])
        why = done["score"]["tables"][1]  # the words behind the best score add up to it
        self.assertAlmostEqual(sum(float(r[3]) for r in why["rows"]), float(done["score"]["tables"][0]["rows"][0][3]), delta=0.02)
        final = done["diversify"]["tables"][0]["rows"]
        self.assertEqual(len(final), len(result.items))
        self.assertEqual([float(r[3]) for r in final], [round(i.score, 3) for i in result.items])

    def test_scores_match_the_model(self):
        """Usage: Check that a score is the cosine similarity of the TF-IDF model. Input: none. Output: none."""
        with self.sessions() as session:
            for item in self.model.recommend(CV, Filters(), 5).items:
                job = session.get(Job, item.job_id)
                a, b = self.model.vectorizer.transform([CV, model.job_text(job.title, job.description)])
                self.assertAlmostEqual(item.score, float((a @ b.T).toarray()[0, 0]), places=2)

    def test_filters_and_closed_jobs(self):
        """Usage: Check that only open jobs that pass the filters are returned. Input: none. Output: none."""
        self.add(make_job(301, is_active=False, country="FR"))
        self.assertEqual(self.model.recommend(CV, Filters(country="FR")).items, [])
        items = self.model.recommend(CV, Filters(country="VN", family="Data & AI", min_salary=80_000)).items
        self.assertTrue(items)
        with self.sessions() as session:
            for job in (session.get(Job, i.job_id) for i in items):
                self.assertEqual((job.country, job.family, job.salary_max_year), ("VN", "Data & AI", 90_000))

    def test_new_job_is_recommended_at_once(self):
        """Usage: Check a job added after the index was made. Input: none. Output: none."""
        self.add(make_job(1, job_id="new", company_key="new", description=" ".join(DATA)))
        self.assertEqual(self.model.recommend(CV, Filters(), 5).items[0].job_id, "new")
        self.assertEqual(len(self.model.similar("new", 4)), 4)

    def test_refused_cvs(self):
        """Usage: Check the errors for short and non-English CVs. Input: none. Output: none."""
        for text, error in (("python sql", "too short"), ("Kế toán viên, lập báo cáo tài chính. " + CV, "English")):
            with self.assertRaisesRegex(CVError, error):
                self.model.recommend(text, Filters())

    def test_similar(self):
        """Usage: Check the similar jobs of one job. Input: none. Output: none."""
        items = self.model.similar("j1", 5)
        self.assertEqual(len(items), 5)
        self.assertNotIn("j1", [i.job_id for i in items])
        self.assertEqual(self.model.similar("missing"), [])

    def test_saved_index_and_empty_database(self):
        """Usage: Check that a saved index is used, and the error without jobs. Input: none. Output: none."""
        jobs = [(f"nurse {' '.join(CARE)}", dict.fromkeys(model.META_COLUMNS, "") | {"job_id": f"x{i}"}) for i in range(4)]
        jobs += [(f"analyst {' '.join(DATA)}", dict.fromkeys(model.META_COLUMNS, "") | {"job_id": f"y{i}"}) for i in range(4)]
        model.save_index(*model.build_index(jobs), folder=model.MODEL_DIR)
        self.assertEqual(TfidfRecommender(self.sessions).job_ids[0], "x0")
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine, tables=[Job.__table__])
        with mock.patch.object(model, "MODEL_DIR", self.folder / "none"), self.assertRaises(RuntimeError):
            TfidfRecommender(sessionmaker(bind=engine))


if __name__ == "__main__":
    unittest.main()
