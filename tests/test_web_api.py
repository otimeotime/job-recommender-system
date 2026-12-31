"""Tests for the web API on a temporary database with made-up jobs. Run them with `python -m
unittest tests.test_web_api`.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TMP = tempfile.TemporaryDirectory()  # temporary folder of the test database
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(Path(_TMP.name) / 'test.db').as_posix()}")
os.environ["RECOMMENDER"] = "mock"  # use the rule-based model

from fastapi.testclient import TestClient  # noqa: E402

from api import seed_demo  # noqa: E402
from api.cv import CVError, prepare_cv  # noqa: E402
from api.main import app  # noqa: E402
from api.recommender import Filters, load_recommender  # noqa: E402
from api.skills import find_skills  # noqa: E402
from tests.pdf_helpers import make_pdf  # noqa: E402

# test CV with contact details
CV = """Data Scientist
[city], CA · jane.doe@example.com · +1 (415) 555-0199 · linkedin.com/in/janedoe
Summary
Data scientist with 5 years of experience building machine learning models in Python and SQL.
Experience
- Built churn models with scikit-learn and Pandas; deployed on AWS with Docker.
- Created Tableau dashboards and ran A/B testing for the growth team.
"""


def setUpModule():
    """Usage: Fill the test database once for all tests. Input: none. Output: none."""
    seed_demo.main(["--n", "400", "--seed", "1"])


def tearDownModule():
    """Usage: Close and delete the test database. Input: none. Output: none."""
    from api.db import engine
    engine.dispose()
    _TMP.cleanup()


class SkillsAndCV(unittest.TestCase):
    """Tests for skills.py and cv.py."""

    def test_skills_keep_symbols_and_skip_lookalikes(self):
        """Usage: Check skill names such as C++ and JavaScript. Input: none. Output: none."""
        self.assertEqual(find_skills("C++, C# and .NET; Node.js; JavaScript"), {"C++", "C#", ".NET", "Node.js", "JavaScript"})
        self.assertNotIn("Java", find_skills("JavaScript only"))
        self.assertNotIn("Git", find_skills("see github.com"))

    def test_personal_details_removed(self):
        """Usage: Check that contact details are replaced. Input: none. Output: none."""
        text, _ = prepare_cv(text=CV)
        self.assertNotIn("jane.doe@example.com", text)
        self.assertNotIn("555-0199", text)
        self.assertNotIn("linkedin.com/in", text)
        self.assertIn("[EMAIL]", text)

    def test_short_cv_rejected(self):
        """Usage: Check the error for a CV that is too short. Input: none. Output: none."""
        with self.assertRaises(CVError):
            prepare_cv(text="Python")


class MockRecommender(unittest.TestCase):
    """Tests for the rule-based model."""

    def setUp(self):
        """Usage: Load the model. Input: none. Output: none."""
        self.rec = load_recommender("mock")  # the model

    def test_family_skills_and_deterministic(self):
        """Usage: Check the guessed family, and that results repeat. Input: none. Output: none."""
        first = self.rec.recommend(CV, Filters(), k=10)
        self.assertEqual(first.predicted_family, "Data & AI")
        self.assertIn("Python", first.cv_skills)
        self.assertEqual(len(first.items), 10)
        self.assertEqual([i.job_id for i in first.items], [i.job_id for i in self.rec.recommend(CV, Filters(), k=10).items])
        scores = [i.score for i in first.items]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_filters_and_company_cap(self):
        """Usage: Check the filters and the limit per company. Input: none. Output: none."""
        from api.db import Job, SessionLocal
        result = self.rec.recommend(CV, Filters(country="US", workplace_type="remote"), k=20)
        with SessionLocal() as s:
            jobs = [s.get(Job, i.job_id) for i in result.items]
        self.assertTrue(all(j.country == "US" and j.workplace_type == "remote" and j.is_active for j in jobs))
        companies = [j.company_key for j in jobs]
        self.assertLessEqual(max(companies.count(c) for c in companies), 2)


class Api(unittest.TestCase):
    """Tests for the addresses of the API."""

    @classmethod
    def setUpClass(cls):
        """Usage: Start a test client once for all tests. Input: none. Output: none."""
        cls.client = TestClient(app)  # sends requests to the app
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        """Usage: Stop the test client. Input: none. Output: none."""
        cls.client.__exit__(None, None, None)

    def test_meta_and_stats(self):
        """Usage: Check the filter values and the statistics. Input: none. Output: none."""
        meta = self.client.get("/api/meta").json()
        self.assertTrue(meta["demo_data"])
        self.assertEqual(meta["model_name"], "mock")
        self.assertEqual(len(meta["families"]), 19)
        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["total_jobs"], meta["total_jobs"])
        self.assertEqual(sum(c["count"] for c in stats["by_family"]), stats["total_jobs"])
        # two-way tables are full grids; salary ranges are ordered quartiles
        families = {c["row"] for c in stats["family_workplace"]}
        self.assertEqual(len(stats["family_workplace"]), len(families) * 4)
        self.assertTrue(all(r["p25"] <= r["median"] <= r["p75"] and r["n"] >= 5 for r in stats["salary_by_family"]))
        self.assertGreater(stats["new_last_30d"], 0)

    def test_search_detail_similar(self):
        """Usage: Check the search, one job and similar jobs. Input: none. Output: none."""
        page = self.client.get("/api/jobs", params={"q": "engineer", "page_size": 5}).json()
        self.assertGreater(page["total"], 0)
        self.assertTrue(all("engineer" in j["title"].lower() for j in page["items"]))
        job_id = page["items"][0]["job_id"]
        self.assertIn("description", self.client.get(f"/api/jobs/{job_id}").json())
        similar = self.client.get(f"/api/jobs/{job_id}/similar").json()["items"]
        self.assertNotIn(job_id, [s["job"]["job_id"] for s in similar])
        self.assertEqual(self.client.get("/api/jobs/nope").status_code, 404)

    def test_recommend_text_file_and_feedback(self):
        """Usage: Check a pasted CV, a file and a vote. Input: none. Output: none."""
        r = self.client.post("/api/recommend", data={"text": CV, "k": "5", "country": ""})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(len(body["items"]), 5)
        self.assertEqual(body["filters"], {})
        r = self.client.post("/api/recommend", files={"file": ("cv.txt", CV.encode(), "text/plain")})
        self.assertEqual(r.status_code, 200, r.text)
        fb = {"request_id": body["request_id"], "job_id": body["items"][0]["job"]["job_id"], "vote": 1}
        self.assertEqual(self.client.post("/api/feedback", json=fb).status_code, 201)
        self.assertEqual(self.client.post("/api/feedback", json=dict(fb, vote=3)).status_code, 422)

    def _stream(self, **kwargs):
        """Usage: Send a CV and read the events.
        Input: kwargs (form of the request).
        Output: a list of (event name, data).
        """
        r = self.client.post("/api/recommend/stream", **kwargs)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        events = []
        for block in r.text.strip().split("\n\n"):
            lines = dict(line.split(": ", 1) for line in block.split("\n"))
            events.append((lines["event"], json.loads(lines["data"])))
        return events

    def test_stream_reports_every_step(self):
        """Usage: Check that every step is reported in order. Input: none. Output: none."""
        events = self._stream(data={"text": CV, "k": "5"})
        kinds = [e for e, _ in events]
        self.assertEqual(kinds[0], "plan")
        self.assertEqual(kinds[-1], "result")
        nodes = [n["id"] for n in events[0][1]["nodes"]]
        self.assertEqual(nodes, ["receive", "extract", "pii", "family", "skills", "retrieve", "score", "diversify", "save"])
        steps = [p for e, p in events if e == "step"]
        # each node: running, then done, in plan order
        self.assertEqual([(s["id"], s["status"]) for s in steps],
                         [(n, st) for n in nodes for st in ("running", "done")])
        done = {s["id"]: s for s in steps if s["status"] == "done"}
        self.assertEqual(done["family"]["detail"], "Family: Data & AI")
        # every step explains itself: a hint on the node, the full result as facts
        self.assertTrue(all(n["hint"] for n in events[0][1]["nodes"]))
        self.assertTrue(all(s["facts"] for s in done.values()))
        family_facts = dict(done["family"]["facts"])
        self.assertEqual(family_facts["Family"], "Data & AI")
        self.assertIn("Data Scientist", family_facts["Based on"])
        self.assertIn("email", done["pii"]["detail"])
        # the popup of a web step: what it read, what it produced, and the text itself
        for sid in ("receive", "extract", "pii", "save"):
            self.assertTrue(done[sid]["input"] and done[sid]["output"] and done[sid]["how"], sid)
        self.assertEqual([r[2] for r in done["pii"]["tables"][0]["rows"]].count("[EMAIL]"), 1)
        self.assertIn("[EMAIL]", done["pii"]["text"]["body"])
        self.assertNotIn("[EMAIL]", done["extract"]["text"]["body"])
        self.assertTrue(all(s["ms"] >= 0 for s in done.values()))
        self.assertEqual(len(events[-1][1]["items"]), 5)
        meta_nodes = [n["id"] for n in self.client.get("/api/meta").json()["pipeline"]]
        self.assertEqual(meta_nodes, nodes)

    def test_stream_error_marks_the_failing_step(self):
        """Usage: Check the report of a CV that is too short. Input: none. Output: none."""
        events = self._stream(files={"file": ("cv.txt", b"too short", "text/plain")})
        self.assertEqual(events[-1][0], "error")
        failed = [p for e, p in events if e == "step" and p["status"] == "error"]
        self.assertEqual([f["id"] for f in failed], ["pii"])
        self.assertIn("too short", events[-1][1]["message"])

    def test_model_without_stages_is_one_node(self):
        """Usage: Check a model that does not list its steps. Input: none. Output: none."""
        from api import recommend_flow
        from api.recommender.base import RecommendResult

        class Plain:
            """A model without steps."""

            name, version = "plain", "plain-1"  # name and version of the model

            def recommend(self, cv_text, filters, k=20):
                """Usage: Recommend nothing.
                Input: cv_text, filters, k (all unused).
                Output: an empty RecommendResult.
                """
                return RecommendResult(None, [])

        self.assertEqual([n["id"] for n in recommend_flow.plan(Plain()) if n["group"] == "model"], ["model"])
        seen = []
        progress = recommend_flow.Progress(lambda e, p: seen.append((p["id"], p["status"])))
        from api.db import SessionLocal
        out = recommend_flow.run(Plain(), SessionLocal, text=CV, filename=None, data=None,
                                 filters=Filters(), k=5, progress=progress)
        self.assertEqual(out.items, [])
        self.assertIn(("model", "done"), seen)

    def test_recommend_errors(self):
        """Usage: Check the errors for a missing CV and a wrong file type.
        Input: none.
        Output: none.
        """
        self.assertEqual(self.client.post("/api/recommend", data={}).status_code, 422)
        r = self.client.post("/api/recommend", files={"file": ("cv.docx", b"PK\x03\x04", "application/octet-stream")})
        self.assertEqual(r.status_code, 422)

    def test_pdf_cv(self):
        """Usage: Check that a PDF with text is read by the team's CV parser, without OCR.
        Input: none.
        Output: none.
        """
        pdf = make_pdf([CV.replace("·", "|").splitlines()])
        done = {p["id"]: p for e, p in self._stream(files={"file": ("cv.pdf", pdf, "application/pdf")})
                if e == "step" and p["status"] == "done"}
        self.assertEqual(dict(done["extract"]["facts"])["Method"], "Team CV parser")
        self.assertIn("churn models", done["extract"]["text"]["body"])
        self.assertIn("1 email", done["pii"]["detail"])

    def test_scanned_pdf_cv_is_read_by_ocr(self):
        """Usage: Check that a PDF page without text is read with OCR (the OCR model is replaced by
        fixed words, so the test stays fast).
        Input: none.
        Output: none.
        """
        words = [{"text": w, "x0": 50 + 40 * j, "x1": 85 + 40 * j, "top": 50 + 14 * i, "bottom": 60 + 14 * i, "size": 10}
                 for i, line in enumerate(CV.splitlines()) for j, w in enumerate(line.split())]
        with mock.patch("recommender.cv_parser.ocr_words", return_value=words) as ocr:
            events = self._stream(files={"file": ("scan.pdf", make_pdf([[]]), "application/pdf")})
        ocr.assert_called_once()
        done = {p["id"]: p for e, p in events if e == "step" and p["status"] == "done"}
        self.assertEqual(dict(done["extract"]["facts"])["Pages read by OCR"], "1")
        self.assertIn("Scientist", done["extract"]["text"]["body"])
        self.assertTrue(any("OCR" in w for w in events[-1][1]["warnings"]))
        self.assertEqual(len(events[-1][1]["items"]), 20)


if __name__ == "__main__":
    unittest.main()


class EmployerIngest(unittest.TestCase):
    """Tests for postings sent by employers."""

    @classmethod
    def setUpClass(cls):
        """Usage: Start a test client once for all tests. Input: none. Output: none."""
        cls.client = TestClient(app)  # sends requests to the app

    def post(self, **changes):
        """Usage: Send the example posting with some changes.
        Input: changes (field -> new value).
        Output: the answer of the API.
        """
        from api.routers.employer import EXAMPLE
        body = dict(EXAMPLE, **changes)
        return self.client.post("/api/employer/jobs", json=body).json()

    def test_posting_is_preprocessed_and_loaded(self):
        """Usage: Check a new posting, then an update of it. Input: none. Output: none."""
        before = self.client.get("/api/stats").json()["total_jobs"]
        out = self.post(company_name="Ingest Test Co", external_id="T-1")
        self.assertEqual(out["status"], "published", out["message"])
        self.assertEqual([s["id"] for s in out["steps"]],
                         ["receive", "unify", "clean", "filter", "dedup", "normalize", "label", "finalize", "load", "warehouse"])
        self.assertTrue(all(s["status"] == "done" for s in out["steps"]))
        job = self.client.get(f"/api/jobs/{out['job_id']}").json()
        self.assertEqual(job["family"], "Data & AI")       # J6 from the title
        self.assertEqual(job["workplace_type"], "hybrid")  # J5
        self.assertEqual(job["country"], "US")
        self.assertEqual(job["salary_max_year"], 125000)
        self.assertEqual(self.client.get("/api/stats").json()["total_jobs"], before + 1)  # warehouse updated

        again = self.post(company_name="Ingest Test Co", external_id="T-1", title="Lead Data Analyst")
        self.assertEqual(again["status"], "updated")
        self.assertEqual(again["job_id"], out["job_id"])
        self.assertEqual(self.client.get("/api/stats").json()["total_jobs"], before + 1)

    def test_duplicate_and_filtered_postings_are_not_loaded(self):
        """Usage: Check that bad postings are refused. Input: none. Output: none."""
        first = self.post(company_name="Dup Test Co", external_id="A")
        self.assertEqual(first["status"], "published")
        dup = self.post(company_name="Dup Test Co", external_id="B")
        self.assertEqual(dup["status"], "duplicate")
        self.assertIn(first["job_id"], dup["message"])
        short = self.post(company_name="Dup Test Co", external_id="C", description="Too short.")
        self.assertEqual(short["status"], "rejected")
        self.assertEqual(short["steps"][-1]["id"], "filter")
        self.assertEqual(short["steps"][-1]["status"], "error")
        self.assertEqual(self.client.get(f"/api/jobs/{short['job_id']}").status_code, 404)

    def test_file_upload_uses_the_template(self):
        """Usage: Check a file with one good and one bad row. Input: none. Output: none."""
        template = self.client.get("/api/employer/template.csv").text.lstrip("\ufeff")
        rows = template.strip().splitlines()
        bad = rows[1].replace("Example Analytics", "", 1)  # no company name
        upload = "\n".join([rows[0], rows[1].replace("Example Analytics", "File Test Co"), bad]).encode()
        out = self.client.post("/api/employer/upload", files={"file": ("jobs.csv", upload, "text/csv")}).json()
        self.assertEqual(out["total"], 2)
        self.assertEqual(out["counts"], {"published": 1, "invalid": 1})
        listed = self.client.get("/api/employer/submissions").json()
        self.assertGreaterEqual(listed["total"], 1)
