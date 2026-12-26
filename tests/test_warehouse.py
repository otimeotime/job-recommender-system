"""Tests for the data warehouse and its statistics on four small jobs. Run them with
`python -m unittest tests.test_warehouse`.
"""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from warehouse import dw, stats

DAY = pd.Timestamp("2026-10-31 23:30", tz="UTC")  # posting day of two test jobs

JOBS = pd.DataFrame([  # test jobs, with the columns of dw.COLUMNS
    ("g:1", "greenhouse", "acme", "Acme Inc", "Data & AI", "US", "remote", "full_time", 100e3, 140e3, "USD", DAY, 1),
    ("g:2", "greenhouse", "acme", "Acme Inc", "Data & AI", "GB", "onsite", "full_time", None, None, "", DAY, 3),
    ("l:1", "lever", "acme", "", "Healthcare", "US", "onsite", "unknown", None, 90e3, "USD", None, 1),
    ("a:1", "ashby", "globex", "", "", "", None, None, None, 50e3, "EUR", pd.Timestamp("2026-11-01", tz="UTC"), 1),
], columns=dw.COLUMNS)


class WarehouseTests(unittest.TestCase):
    """Tests for dw.py and stats.py."""

    @classmethod
    def setUpClass(cls):
        """Usage: Build a test warehouse once for all tests. Input: none. Output: none."""
        cls.tmp = tempfile.TemporaryDirectory()  # temporary folder
        cls.db = Path(cls.tmp.name) / "dw/warehouse.db"  # test database file
        cls.counts = dw.build(JOBS, cls.db)  # row counts returned by the build
        cls.engine = dw.sqlite_engine(cls.db)  # connection to the test database

    @classmethod
    def tearDownClass(cls):
        """Usage: Delete the temporary folder. Input: none. Output: none."""
        cls.tmp.cleanup()

    def rows(self):
        """Usage: Read all jobs from the warehouse.
        Input: none.
        Output: a table with job_id as index.
        """
        return stats._read(self.engine, dw.select(dw.flat())).set_index("job_id")

    def test_one_fact_per_job_and_one_row_per_distinct_value(self):
        """Usage: Check the row count of each table. Input: none. Output: none."""
        self.assertEqual(self.counts["rows"], {"dim_company": 2, "dim_family": 3, "dim_country": 3,
                                               "dim_date": 2, "fact_job_posting": 4})
        self.assertEqual(self.counts["jobs_without_a_date"], 1)

    def test_join_gives_back_the_job_table(self):
        """Usage: Check that the joined values are correct. Input: none. Output: none."""
        rows = self.rows()
        self.assertEqual(rows.loc["g:2", ["family", "country", "company_name", "month"]].tolist(),
                         ["Data & AI", "GB", "Acme Inc", "2026-10"])
        self.assertEqual(str(rows.loc["g:1", "posted_day"]), "2026-10-31")
        self.assertEqual(rows.loc["a:1", ["family", "country", "workplace_type", "employment_type"]].tolist(),
                         ["", "", "unknown", "unknown"])

    def test_company_name_is_shared_across_sources(self):
        """Usage: Check that sources share one company name. Input: none. Output: none."""
        self.assertEqual(self.rows().loc["l:1", "company_name"], "Acme Inc")

    def test_job_without_a_date_is_kept(self):
        """Usage: Check that a job without a date is kept. Input: none. Output: none."""
        self.assertTrue(pd.isna(self.rows().loc["l:1", "posted_day"]))

    def test_rebuild_replaces_the_old_contents(self):
        """Usage: Check that a second build replaces the first. Input: none. Output: none."""
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "warehouse.db"
            dw.build(JOBS, db)
            stats.overview(dw.sqlite_engine(db))  # a reader must not block the rebuild
            self.assertEqual(dw.build(JOBS.head(2), db)["rows"]["fact_job_posting"], 2)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["warehouse.db"])

    def test_check_catches_missing_jobs(self):
        """Usage: Check that a lost job is an error. Input: none. Output: none."""
        with self.assertRaises(ValueError):
            dw.check(self.engine, len(JOBS) + 1)

    def test_overview(self):
        """Usage: Check the main numbers. Input: none. Output: none."""
        out = stats.overview(self.engine)
        self.assertEqual((out["jobs"], out["companies"], out["countries"], out["with_salary"], out["remote"]),
                         (4, 2, 2, 3, 1))
        self.assertEqual(str(out["newest"]), "2026-11-01")

    def test_counts_leave_out_empty_values(self):
        """Usage: Check that empty values are not counted. Input: none. Output: none."""
        self.assertEqual(stats.count_by(self.engine, "family").values.tolist(), [["Data & AI", 2], ["Healthcare", 1]])
        self.assertEqual(stats.count_by(self.engine, "country", limit=1).values.tolist(), [["US", 2]])

    def test_top_companies_fall_back_to_the_board_name(self):
        """Usage: Check the company names shown. Input: none. Output: none."""
        self.assertEqual(stats.top_companies(self.engine).values.tolist(), [["Acme Inc", 3], ["globex", 1]])

    def test_months_are_in_order(self):
        """Usage: Check that months go from old to new. Input: none. Output: none."""
        self.assertEqual(stats.by_month(self.engine).values.tolist(), [["2026-10", 2], ["2026-11", 1]])

    def test_workplace_shares_add_up_to_one(self):
        """Usage: Check that the shares add up to 1. Input: none. Output: none."""
        out = stats.family_by_workplace(self.engine)
        self.assertTrue((out.groupby("family")["share"].sum() == 1).all())

    def test_salary_uses_the_middle_of_the_range_and_only_usd(self):
        """Usage: Check the salary numbers. Input: none. Output: none."""
        many = pd.concat([JOBS.assign(job_id=JOBS["job_id"] + f"-{i}") for i in range(stats.MIN_SALARIES)])
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "warehouse.db"
            dw.build(many, db)
            out = stats.salary_by_family(dw.sqlite_engine(db)).set_index("family")
        self.assertEqual(out["median"].to_dict(), {"Data & AI": 120e3, "Healthcare": 90e3})
        self.assertTrue(stats.salary_by_family(self.engine).empty)  # too few salaries


if __name__ == "__main__":
    unittest.main()
