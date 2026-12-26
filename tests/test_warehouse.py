import tempfile
import unittest
from pathlib import Path

import pandas as pd

from warehouse import dw, stats

DAY = pd.Timestamp("2026-10-31 23:30", tz="UTC")

# job_id, source, company_key, company_name, family, country, workplace, employment, min, max, currency, posted, n
JOBS = pd.DataFrame([
    ("g:1", "greenhouse", "acme", "Acme Inc", "Data & AI", "US", "remote", "full_time", 100e3, 140e3, "USD", DAY, 1),
    ("g:2", "greenhouse", "acme", "Acme Inc", "Data & AI", "GB", "onsite", "full_time", None, None, "", DAY, 3),
    ("l:1", "lever", "acme", "", "Healthcare", "US", "onsite", "unknown", None, 90e3, "USD", None, 1),
    ("a:1", "ashby", "globex", "", "", "", None, None, None, 50e3, "EUR", pd.Timestamp("2026-11-01", tz="UTC"), 1),
], columns=dw.COLUMNS)


class WarehouseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "dw/warehouse.db"
        cls.counts = dw.build(JOBS, cls.db)
        cls.engine = dw.sqlite_engine(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self):
        return stats._read(self.engine, dw.select(dw.flat())).set_index("job_id")

    def test_one_fact_per_job_and_one_row_per_distinct_value(self):
        self.assertEqual(self.counts["rows"], {"dim_company": 2, "dim_family": 3, "dim_country": 3,
                                               "dim_date": 2, "fact_job_posting": 4})
        self.assertEqual(self.counts["jobs_without_a_date"], 1)

    def test_join_gives_back_the_job_table(self):
        rows = self.rows()
        self.assertEqual(rows.loc["g:2", ["family", "country", "company_name", "month"]].tolist(),
                         ["Data & AI", "GB", "Acme Inc", "2026-10"])
        self.assertEqual(str(rows.loc["g:1", "posted_day"]), "2026-10-31")
        self.assertEqual(rows.loc["a:1", ["family", "country", "workplace_type", "employment_type"]].tolist(),
                         ["", "", "unknown", "unknown"])

    def test_company_name_is_shared_across_sources(self):
        self.assertEqual(self.rows().loc["l:1", "company_name"], "Acme Inc")

    def test_job_without_a_date_is_kept(self):
        self.assertTrue(pd.isna(self.rows().loc["l:1", "posted_day"]))

    def test_rebuild_replaces_the_old_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "warehouse.db"
            dw.build(JOBS, db)
            stats.overview(dw.sqlite_engine(db))  # a reader must not block the rebuild
            self.assertEqual(dw.build(JOBS.head(2), db)["rows"]["fact_job_posting"], 2)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["warehouse.db"])

    def test_check_catches_missing_jobs(self):
        with self.assertRaises(ValueError):
            dw.check(self.engine, len(JOBS) + 1)

    def test_overview(self):
        out = stats.overview(self.engine)
        self.assertEqual((out["jobs"], out["companies"], out["countries"], out["with_salary"], out["remote"]),
                         (4, 2, 2, 3, 1))
        self.assertEqual(str(out["newest"]), "2026-11-01")

    def test_counts_leave_out_empty_values(self):
        self.assertEqual(stats.count_by(self.engine, "family").values.tolist(), [["Data & AI", 2], ["Healthcare", 1]])
        self.assertEqual(stats.count_by(self.engine, "country", limit=1).values.tolist(), [["US", 2]])

    def test_top_companies_fall_back_to_the_board_name(self):
        self.assertEqual(stats.top_companies(self.engine).values.tolist(), [["Acme Inc", 3], ["globex", 1]])

    def test_months_are_in_order(self):
        self.assertEqual(stats.by_month(self.engine).values.tolist(), [["2026-10", 2], ["2026-11", 1]])

    def test_workplace_shares_add_up_to_one(self):
        out = stats.family_by_workplace(self.engine)
        self.assertTrue((out.groupby("family")["share"].sum() == 1).all())

    def test_salary_uses_the_middle_of_the_range_and_only_usd(self):
        many = pd.concat([JOBS.assign(job_id=JOBS["job_id"] + f"-{i}") for i in range(stats.MIN_SALARIES)])
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "warehouse.db"
            dw.build(many, db)
            out = stats.salary_by_family(dw.sqlite_engine(db)).set_index("family")
        self.assertEqual(out["median"].to_dict(), {"Data & AI": 120e3, "Healthcare": 90e3})
        self.assertTrue(stats.salary_by_family(self.engine).empty)  # too few salaries


if __name__ == "__main__":
    unittest.main()
