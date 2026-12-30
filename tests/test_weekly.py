"""Tests for the weekly run (collectors/weekly.py) without the network. Run them with
`python -m unittest tests.test_weekly`.
"""
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

_TMP = tempfile.TemporaryDirectory()  # temporary folder of the test database and files
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(Path(_TMP.name) / 'test.db').as_posix()}")
os.environ["RECOMMENDER"] = "mock"

import pandas as pd  # noqa: E402
from sqlalchemy import insert, select  # noqa: E402

from api import recommender  # noqa: E402
from api.db import Job, SessionLocal, init_db  # noqa: E402
from collectors import weekly  # noqa: E402


def setUpModule():
    """Usage: Make sure the test database can be opened. When all tests run together, the database
    named by another test module may already be deleted with that module's folder.
    Input: none. Output: none.
    """
    from api.db import engine
    engine.dispose()
    if engine.url.database and engine.url.database != ":memory:":
        Path(engine.url.database).parent.mkdir(parents=True, exist_ok=True)
    init_db()


def tearDownModule():
    """Usage: Close the test database. Its folder is deleted when Python exits, since other test
    modules may still use the same database. Input: none. Output: none.
    """
    from api.db import engine
    engine.dispose()


class NextTime(unittest.TestCase):
    def test_next_monday_two_am(self):
        wed = datetime(2026, 12, 30, 19, 0, tzinfo=timezone.utc)
        self.assertEqual(weekly.next_time(wed, 0, 2), datetime(2027, 1, 4, 2, 0, tzinfo=timezone.utc))

    def test_same_day_before_and_after_the_hour(self):
        early = datetime(2027, 1, 4, 1, 0, tzinfo=timezone.utc)
        self.assertEqual(weekly.next_time(early, 0, 2), datetime(2027, 1, 4, 2, 0, tzinfo=timezone.utc))
        late = datetime(2027, 1, 4, 2, 0, tzinfo=timezone.utc)
        self.assertEqual(weekly.next_time(late, 0, 2), datetime(2027, 1, 11, 2, 0, tzinfo=timezone.utc))


def job(job_id, source):
    """Usage: Make a job row for the final table. Input: job_id, source. Output: a dict."""
    return {"job_id": job_id, "source": source, "company_key": "acme", "company_name": "Acme",
            "title": "Data Analyst", "description": "Analyse data with SQL and Python. " * 20,
            "family": "Data & AI", "country": "US", "workplace_type": "remote",
            "employment_type": "full_time", "locations": "[]", "posted_at": "2026-12-01T00:00:00Z"}


class Load(unittest.TestCase):
    def test_closes_greenhouse_and_lever_jobs_that_are_gone(self):
        init_db()
        with SessionLocal() as session:
            session.execute(insert(Job), [
                {"job_id": "lever:old", "source": "lever", "title": "Old", "is_active": True},
                {"job_id": "ashby:keep", "source": "ashby", "title": "Ashby", "is_active": True},
                {"job_id": "employer:acme:1", "source": "employer", "title": "Posted", "is_active": True}])
            session.commit()
        run_dir = Path(_TMP.name) / "run"
        (run_dir / weekly.FINAL).parent.mkdir(parents=True)
        pd.DataFrame([job("greenhouse:1", "greenhouse"), job("lever:2", "lever")]).to_parquet(run_dir / weekly.FINAL)

        loaded, closed = weekly.load(run_dir)

        self.assertEqual((loaded, closed), (2, 1))
        with SessionLocal() as session:
            active = dict(session.execute(select(Job.job_id, Job.is_active)).all())
        self.assertFalse(active["lever:old"])  # taken down
        self.assertTrue(active["ashby:keep"])  # Ashby is not collected, so it is left alone
        self.assertTrue(active["employer:acme:1"])  # employer postings are left alone
        self.assertTrue(active["greenhouse:1"] and active["lever:2"])


class Reload(unittest.TestCase):
    def test_model_reloads_when_the_index_changes(self):
        index = Path(_TMP.name) / "jobs_meta.parquet"
        with mock.patch.object(recommender, "INDEX_FILE", index), \
                mock.patch.object(recommender, "load_recommender", side_effect=lambda spec: object()):
            recommender._loaded.clear()
            first = recommender.get_recommender()
            self.assertIs(recommender.get_recommender(), first)  # no index: loaded once
            index.write_bytes(b"new")
            self.assertIsNot(recommender.get_recommender(), first)  # a new index: loaded again
        recommender._loaded.clear()


if __name__ == "__main__":
    unittest.main()
