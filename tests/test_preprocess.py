"""Tests for the later preprocessing steps: cleaning, filtering, merging, normalizing, labelling and
CVs. Run them with `python -m unittest tests.test_preprocess`.
"""
import unittest

import numpy as np

from pipeline.dedup_jobs import core_title, minhash, near_pairs
from pipeline.families import family_of
from pipeline.filter_jobs import reason_for
from pipeline.geo import country_from_text
from pipeline.normalize_jobs import employment_type, salary, workplace_type
from pipeline.prepare_cvs import hide_title, remove_personal
from pipeline.text import clean_line, clean_text, guess_language

ENGLISH = (  # English text long enough for a job description
    "We are looking for an engineer to join our team. You will work with the product team and "
    "our customers to build tools that are used by thousands of people every day. ") * 3


def job(**kw):
    """Usage: Make a normal test job.
    Input: kw (fields to change).
    Output: the job as a dict.
    """
    row = {"source": "greenhouse", "company_key": "acme", "title": "Software Engineer",
           "description": ENGLISH, "is_listed": ""}
    row.update(kw)
    return row


class CleanTextTests(unittest.TestCase):
    """Tests for clean_text() and clean_line()."""

    def test_removes_markup_but_keeps_programming_tokens(self):
        """Usage: Check that C++, C# and .NET are kept. Input: none. Output: none."""
        out = clean_text("<p>Use C++, C# and .NET&nbsp;daily</p><br><b>Node.js</b>")
        self.assertIn("C++, C# and .NET daily", out)
        self.assertIn("Node.js", out)
        self.assertNotIn("<", out)

    def test_keeps_placeholders_written_in_angle_brackets(self):
        """Usage: Check that <Python> is kept. Input: none. Output: none."""
        self.assertIn("<Python>", clean_text("Backend <Python> engineer"))

    def test_repairs_broken_characters_and_whitespace(self):
        """Usage: Check that broken characters are fixed. Input: none. Output: none."""
        self.assertEqual(clean_text("TowerÂ®  breaks​\r\n\n\n\nnext"), "Tower® breaks\n\nnext")

    def test_drops_urls_and_linkedin_tags(self):
        """Usage: Check that links and LinkedIn tags are removed. Input: none. Output: none."""
        self.assertEqual(clean_text("See https://x.com/jobs now #LI-Remote"), "See now")

    def test_clean_line_is_one_line(self):
        """Usage: Check that a title becomes one line. Input: none. Output: none."""
        self.assertEqual(clean_line("  Senior\n Engineer  "), "Senior Engineer")


class LanguageTests(unittest.TestCase):
    """Tests for guess_language()."""

    def test_languages(self):
        """Usage: Check the language of example texts. Input: none. Output: none."""
        self.assertEqual(guess_language(ENGLISH)[0], "en")
        self.assertEqual(guess_language("Somos una empresa con experiencia y buscamos personas para el equipo de trabajo")[0], "es")
        self.assertEqual(guess_language("Você vai trabalhar com uma equipe que não para de crescer e é muito mais")[0], "pt")
        self.assertEqual(guess_language("システムソフトウェアエンジニアの開発")[0], "non_latin")
        self.assertEqual(guess_language("Python Go")[0], "unknown")
        polish = "Jesteś urodzonym sprzedawcą? Masz pasję do technologii i uwielbiasz kontakt z ludźmi? " * 6
        self.assertEqual(guess_language(polish)[0], "other_latin")


class FilterTests(unittest.TestCase):
    """Tests for reason_for()."""

    def test_keeps_a_normal_job(self):
        """Usage: Check that a normal job is kept. Input: none. Output: none."""
        self.assertEqual(reason_for(job())[0], None)

    def test_real_test_engineering_jobs_are_kept(self):
        """Usage: Check that real "Test" jobs are kept. Input: none. Output: none."""
        for title in ("Hardware Test Engineer", "Software Engineer in Test", "Test Technician, 2nd shift"):
            self.assertIsNone(reason_for(job(title=title))[0], title)

    def test_reasons(self):
        """Usage: Check the reason for each kind of bad row. Input: none. Output: none."""
        self.assertEqual(reason_for(job(company_key="levertest", source="lever"))[0], "demo_board")
        self.assertEqual(reason_for(job(title="Test Job 123"))[0], "test_posting")
        self.assertEqual(reason_for(job(title="[TEST] Magic Director"))[0], "test_posting")
        self.assertIsNone(reason_for(job(title="Staff Propulsion Engineer (Test)"))[0])
        self.assertEqual(reason_for(job(description="TEST BOARD\n\nTest\n\nTEST BOARD" + ENGLISH))[0], "test_posting")
        self.assertEqual(reason_for(job(title="Join our Talent Community"))[0], "not_a_job")
        self.assertEqual(reason_for(job(title="General Application"))[0], "not_a_job")
        self.assertEqual(reason_for(job(is_listed="False"))[0], "unlisted")
        self.assertEqual(reason_for(job(description="Short."))[0], "too_short")
        self.assertEqual(reason_for(job(description="Somos una empresa con experiencia y buscamos personas para el equipo. " * 5))[0], "not_english")

    def test_talent_roles_are_jobs(self):
        """Usage: Check that jobs about talent are kept. Input: none. Output: none."""
        self.assertIsNone(reason_for(job(title="Talent Community Lead, Engineering"))[0])
        self.assertIsNone(reason_for(job(title="Research Intern, Speculative Decoding"))[0])


class DedupTests(unittest.TestCase):
    """Tests for dedup_jobs.py."""

    def test_core_title(self):
        """Usage: Check that city and notes are removed from a title. Input: none. Output: none."""
        self.assertEqual(core_title("Physician Assistant (PA) - Austin, TX"), "physician assistant")

    def test_minhash_separates_near_and_different(self):
        """Usage: Check that only similar texts are paired. Input: none. Output: none."""
        a = ENGLISH + " Based in Austin."
        b = ENGLISH + " Based in Dallas."
        c = "Completely different words about cooking pasta and baking bread in a small kitchen every day " * 3
        sigs = np.vstack([minhash(a), minhash(b), minhash(c)])
        pairs = {(i, j) for i, j, _ in near_pairs(np.array([0, 1, 2]), sigs, threshold=0.8)}
        self.assertEqual(pairs, {(0, 1)})


class NormalizeTests(unittest.TestCase):
    """Tests for normalize_jobs.py and geo.py."""

    def test_country(self):
        """Usage: Check the country found in location texts. Input: none. Output: none."""
        self.assertEqual(country_from_text("Austin, TX"), ("US", "TX"))
        self.assertEqual(country_from_text("London, United Kingdom"), ("GB", ""))
        self.assertEqual(country_from_text("Toronto, ON"), ("CA", "ON"))
        self.assertEqual(country_from_text("Remote"), ("", ""))

    def test_employment_type(self):
        """Usage: Check the employment type. Input: none. Output: none."""
        self.assertEqual(employment_type("Full-time", ""), ("full_time", "field"))
        self.assertEqual(employment_type("Contract Full time", ""), ("contract", "field"))
        self.assertEqual(employment_type("", "Software Engineering Intern"), ("internship", "title"))
        self.assertEqual(employment_type("", "Stage Manager"), ("unknown", ""))

    def test_workplace(self):
        """Usage: Check the workplace type. Input: none. Output: none."""
        base = {"workplace_type_raw": "", "is_remote_raw": "", "location_raw": "", "title": "", "locations": ""}
        self.assertEqual(workplace_type({**base, "workplace_type_raw": "OnSite"}), "onsite")
        self.assertEqual(workplace_type({**base, "location_raw": "Remote - US"}), "remote")
        self.assertEqual(workplace_type(base), "unknown")

    def test_salary_to_year(self):
        """Usage: Check the yearly salary. Input: none. Output: none."""
        row = {"salary_interval_raw": "per-hour-wage", "salary_min": "20", "salary_max": "25"}
        self.assertEqual(salary(row), ("hour", 41600, 52000))
        row = {"salary_interval_raw": "1 YEAR", "salary_min": "150000", "salary_max": "120000"}
        self.assertEqual(salary(row), ("year", 120000, 150000))


class FamilyTests(unittest.TestCase):
    """Tests for family_of()."""

    def test_examples(self):
        """Usage: Check the family of example titles. Input: none. Output: none."""
        cases = {
            "Senior Software Engineer": "Software & IT", "Data Engineer": "Data & AI",
            "Account Executive": "Sales & Business Development", "Registered Nurse": "Healthcare",
            "Warehouse Associate - Allentown, PA": "Operations & Supply Chain",
            "Mechanical Engineer": "Engineering (non-software)", "Barista": "Hospitality, Retail & Food Service",
            "Recruiter": "HR & Recruiting", "Data Entry Clerk": "Administrative & Office",
        }
        for title, family in cases.items():
            self.assertEqual(family_of(title)[0], family, title)
        self.assertEqual(family_of("Stay-at-Home Mom")[0], "")


class CvTests(unittest.TestCase):
    """Tests for prepare_cvs.py."""

    def test_personal_details_removed(self):
        """Usage: Check that name and contact details are removed. Input: none. Output: none."""
        cv = {"name": "Amelia Miller", "text": "Amelia Miller\nQA Analyst\n+1-(234)-555-1234\nhelp@enhancv.com\nlinkedin.com\nSummary"}
        out = remove_personal(cv, counter := __import__("collections").Counter())
        self.assertEqual(out["text"], "QA Analyst\n[PHONE]\n[EMAIL]\n[URL]\nSummary")
        self.assertNotIn("name", out)

    def test_title_hidden(self):
        """Usage: Check that the target job title is removed. Input: none. Output: none."""
        cv = {"site": "enhancv", "title": "QA Analyst", "headline": "QA Analyst | Testing",
              "text": "QA Analyst | Testing\nSummary\nDriven QA analyst with 7 years.\nQA Analysts team lead"}
        self.assertEqual(hide_title(cv), "Summary\nDriven with 7 years.\nteam lead")


if __name__ == "__main__":
    unittest.main()
