import csv
import json
import tempfile
import unittest
from pathlib import Path

from pipeline.convert_to_csv import convert_jsonl, copy_csv, verify
from pipeline.unify_jobs import lever_description, to_utc, unify

ROWS = [
    {"_source": "x", "id": 1, "text": 'line one\nline "two", with comma\r\nend', "tags": ["a", "é"],
     "info": {"team": "Data", "n": None}, "flag": True},
    {"_source": "x", "id": 2, "text": None, "price": 71269.1, "flag": False},
    {"_source": "x", "id": 3, "text": "", "html": "<p>Hi &amp; bye</p>"},
]


class ConvertTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src = self.dir / "in.jsonl"
        self.dst = self.dir / "out.csv"
        self.src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ROWS), encoding="utf-8")

    def read(self):
        with open(self.dst, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_keeps_every_row_and_the_union_of_fields(self):
        result = convert_jsonl(self.src, self.dst)
        self.assertEqual((result["rows_in"], result["rows_out"]), (3, 3))
        self.assertEqual(result["columns"], ["_source", "id", "text", "tags", "info", "flag", "price", "html"])
        self.assertEqual(len(self.read()), 3)

    def test_values_survive_unchanged(self):
        convert_jsonl(self.src, self.dst)
        first, second, third = self.read()
        self.assertEqual(first["text"], ROWS[0]["text"])
        self.assertEqual(json.loads(first["tags"]), ["a", "é"])
        self.assertEqual(json.loads(first["info"]), {"team": "Data", "n": None})
        self.assertEqual(first["flag"], "True")
        self.assertEqual(second["price"], "71269.1")
        self.assertEqual(third["html"], "<p>Hi &amp; bye</p>")

    def test_null_and_missing_become_empty_cells(self):
        convert_jsonl(self.src, self.dst)
        first, second, third = self.read()
        self.assertEqual(second["text"], "")
        self.assertEqual(third["text"], "")
        self.assertEqual(first["price"], "")

    def test_verify_catches_a_changed_cell_or_extra_row(self):
        result = convert_jsonl(self.src, self.dst)
        original = self.dst.read_text(encoding="utf-8")
        self.dst.write_text(original.replace("71269.1", "71269.2"), encoding="utf-8")
        with self.assertRaises(ValueError):
            verify(self.src, self.dst, result["columns"])
        self.dst.write_text(original + "x,9,,,,,,\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            verify(self.src, self.dst, result["columns"])

    def test_copy_csv_is_identical_and_counts_rows(self):
        convert_jsonl(self.src, self.dst)
        copied = self.dir / "copy.csv"
        result = copy_csv(self.dst, copied)
        self.assertEqual(copied.read_bytes(), self.dst.read_bytes())
        self.assertEqual(result["rows_out"], 3)


class UnifyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write_csv(self, name, rows):
        with open(self.dir / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_to_utc_handles_offsets_milliseconds_and_bad_values(self):
        self.assertEqual(to_utc("2026-10-29T10:42:09-04:00"), "2026-10-29T14:42:09Z")
        self.assertEqual(to_utc("2026-08-17T03:58:42.064+00:00"), "2026-08-17T03:58:42Z")
        self.assertEqual(to_utc("1763662158323"), "2025-11-20T18:09:18Z")
        self.assertEqual(to_utc(""), "")
        self.assertIsNone(to_utc("2026-01-01T00:00:00"))  # no time zone
        self.assertIsNone(to_utc("soon"))

    def test_lever_description_joins_text_lists_and_additional(self):
        row = {"descriptionPlain": "About us.", "additionalPlain": "Benefits.",
               "lists": json.dumps([{"text": "Requirements", "content": "<li>SQL</li><li>Python &amp; R</li>"}])}
        self.assertEqual(lever_description(row), "About us.\n\nRequirements\n- SQL\n- Python & R\n\nBenefits.")
        self.assertEqual(lever_description({"descriptionPlain": "", "lists": "", "additionalPlain": ""}), "")

    def test_lever_description_falls_back_to_html_when_plain_is_empty(self):
        row = {"descriptionPlain": "", "description": "<div><p>AI &amp; you.</p></div>", "lists": "[]",
               "additionalPlain": "", "additional": "<p>Perks</p>"}
        self.assertEqual(lever_description(row), "AI & you.\n\nPerks")
        row["descriptionPlain"] = "Plain wins."
        self.assertEqual(lever_description(row), "Plain wins.\n\nPerks")

    def test_unify_maps_every_source_and_keeps_every_row(self):
        self.write_csv("greenhouse", [{"id": "1", "board": "acme", "company": "Acme", "title": "Analyst",
            "location": "NYC", "department": "Data", "office": "US", "url": "u1",
            "updated_at": "2026-10-29T10:42:09-04:00", "first_published": "", "requisition_id": "r",
            "description": "Gh text", "scraped_at": "2026-11-04T05:00:00+00:00"}])
        self.write_csv("lever", [{"_source": "lever", "_key": "beta", "_scraped_at": "2026-11-04T05:00:00+00:00",
            "id": "1", "text": "Engineer", "descriptionPlain": "Build.", "additionalPlain": "",
            "lists": "", "categories": json.dumps({"team": "Eng", "commitment": "Full-time",
            "location": "Paris", "allLocations": ["Paris", "Lyon"]}), "country": "FR",
            "workplaceType": "hybrid", "salaryRange": json.dumps({"min": 1, "max": 2, "currency": "EUR",
            "interval": "per-year-salary"}), "createdAt": "1763662158323", "hostedUrl": "u2"}])
        self.write_csv("ashby", [{"_source": "ashby", "_key": "gamma", "_scraped_at": "2026-11-04T05:00:00+00:00",
            "id": "x", "title": "Designer", "descriptionPlain": "Design.", "department": "Design",
            "team": "", "location": "Remote", "secondaryLocations": json.dumps([{"location": "Berlin"}]),
            "address": json.dumps({"postalAddress": {"addressCountry": "Germany"}}),
            "workplaceType": "Remote", "isRemote": "True", "employmentType": "FullTime",
            "compensation": json.dumps({"summaryComponents": [{"compensationType": "EquityPercentage"},
                {"compensationType": "Salary", "minValue": 5, "maxValue": 6, "currencyCode": "USD",
                 "interval": "1 YEAR"}]}),
            "publishedAt": "2026-08-17T03:58:42.064+00:00", "jobUrl": "u3", "isListed": "True"}])
        log = unify(self.dir, self.dir / "out")
        self.assertEqual(log["total_rows"], 3)
        with open(self.dir / "out" / "jobs.csv", encoding="utf-8", newline="") as f:
            rows = {r["source"]: r for r in csv.DictReader(f)}
        gh, lv, ab = rows["greenhouse"], rows["lever"], rows["ashby"]
        self.assertEqual((gh["job_id"], gh["company_name"], gh["updated_at"], gh["posted_at"]),
                         ("greenhouse:1", "Acme", "2026-10-29T14:42:09Z", ""))
        self.assertEqual((lv["job_id"], lv["title"], lv["team_raw"], lv["country_raw"], lv["salary_currency"]),
                         ("lever:1", "Engineer", "Eng", "FR", "EUR"))
        self.assertEqual(json.loads(lv["all_locations_raw"]), ["Paris", "Lyon"])
        self.assertEqual(lv["posted_at"], "2025-11-20T18:09:18Z")
        self.assertEqual((ab["salary_min"], ab["salary_interval_raw"], ab["country_raw"], ab["is_remote_raw"]),
                         ("5", "1 YEAR", "Germany", "True"))
        self.assertEqual(json.loads(ab["all_locations_raw"]), ["Remote", "Berlin"])
        self.assertEqual(log["sources"]["greenhouse"]["empty_cells"]["posted_at"], 1)

    def test_duplicate_job_id_stops_the_run(self):
        row = {"id": "1", "board": "a", "company": "A", "title": "t", "location": "", "department": "",
               "url": "", "updated_at": "", "first_published": "", "description": "", "scraped_at": ""}
        self.write_csv("greenhouse", [row, row])
        with self.assertRaises(ValueError):
            unify(self.dir, self.dir / "out", sources=("greenhouse",))
        self.assertFalse((self.dir / "out" / "jobs.csv").exists())


if __name__ == "__main__":
    unittest.main()
