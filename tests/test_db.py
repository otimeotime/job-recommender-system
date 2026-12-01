"""Database tests. They need an EMPTY, throwaway PostgreSQL database, because they drop and
recreate its public schema. They are skipped unless TEST_DATABASE_URL is set, for example:

    TEST_DATABASE_URL=postgresql://jobrec:<password>@localhost:5432/jobrec_test python -m unittest tests.test_db

Never point TEST_DATABASE_URL at your real jobrec database.
"""
import os
import tempfile
import unittest
from pathlib import Path

URL = os.environ.get("TEST_DATABASE_URL")


@unittest.skipUnless(URL, "TEST_DATABASE_URL not set")
class DatabaseTests(unittest.TestCase):
    def setUp(self):
        import psycopg
        from db import manage
        self.manage = manage
        self.conn = psycopg.connect(URL)
        self.conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        self.conn.commit()
        self.addCleanup(self.conn.close)

    def test_migrate_applies_once(self):
        self.assertEqual(self.manage.migrate(self.conn), ["001_initial"])
        self.assertEqual(self.manage.migrate(self.conn), [])
        tables = {r[0] for r in self.conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")}
        self.assertTrue({"jobs", "cvs", "companies", "families", "relevance_ratings"} <= tables)

    def test_constraints(self):
        import psycopg
        self.manage.migrate(self.conn)
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.conn.execute("INSERT INTO relevance_ratings (cv_id, job_id, rater, rating) VALUES ('c', 'j', 'me', 5)")
        self.conn.rollback()

    def test_ratings_round_trip_keeps_newest(self):
        self.manage.migrate(self.conn)
        self.conn.execute("""INSERT INTO relevance_ratings (cv_id, job_id, rater, rating, rated_at)
                             VALUES ('c1', 'j1', 'an', 2, '2026-12-01'), ('c1', 'j2', 'an', 0, '2026-12-01')""")
        self.conn.commit()
        with tempfile.TemporaryDirectory() as tmp:
            self.manage.RATINGS_DIR = Path(tmp)
            self.manage.ROOT = Path(tmp).parent
            self.assertEqual(self.manage.export_ratings(self.conn, "an"), 2)
            # a newer rating in the database must not be overwritten by the older file
            self.conn.execute("UPDATE relevance_ratings SET rating = 1, rated_at = '2026-12-05' WHERE job_id = 'j1'")
            self.conn.execute("DELETE FROM relevance_ratings WHERE job_id = 'j2'")
            self.conn.commit()
            self.assertEqual(self.manage.import_ratings(self.conn), 2)
        rows = dict(self.conn.execute("SELECT job_id, rating FROM relevance_ratings ORDER BY job_id").fetchall())
        self.assertEqual(rows, {"j1": 1, "j2": 0})


if __name__ == "__main__":
    unittest.main()
