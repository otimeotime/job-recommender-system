"""Tests for the TF-IDF recommender on six small jobs. Run them with
`python -m unittest tests.test_tfidf`.
"""
import tempfile
import unittest

import numpy as np

from recommender.tfidf import EmptyCVError, Recommender, build_index, clean_pasted_cv, model_text, save_index

SETTINGS = dict(  # model settings without word limits, as the test data is small
    stop_words="english", sublinear_tf=True, norm="l2", dtype=np.float32)

JOBS = [  # test jobs: title, description, company, country, workplace
    ("Data Analyst", "SQL dashboards Tableau reporting statistics", "acme", "US", "remote"),
    ("Senior Data Analyst", "SQL Python dashboards reporting", "acme", "US", "onsite"),
    ("BI Analyst", "SQL Tableau dashboards reporting", "acme", "GB", "hybrid"),
    ("Reporting Analyst", "SQL reporting Excel dashboards", "globex", "GB", "remote"),
    ("Registered Nurse", "patient care hospital nursing shifts", "health-co", "US", "onsite"),
    ("Pastry Chef", "kitchen baking pastry restaurant", "bistro", "FR", "onsite"),
]


def corpus():
    """Usage: Give the test jobs in the form build_index() needs.
    Input: none.
    Output: yields (text, dict of job fields).
    """
    for i, (title, description, company, country, workplace) in enumerate(JOBS):
        meta = {"job_id": f"test:{i}", "title": title, "company_name": "", "company_key": company,
                "country": country, "workplace_type": workplace, "snippet": description}
        yield f"{title}\n{description}", meta


class TfidfTests(unittest.TestCase):
    """Tests for the Recommender class."""

    @classmethod
    def setUpClass(cls):
        """Usage: Build the model once for all tests. Input: none. Output: none."""
        cls.model = Recommender(*build_index(corpus(), SETTINGS))  # recommender built from JOBS, shared by all tests

    def test_rows_have_length_one(self):
        """Usage: Check that every job row has length 1. Input: none. Output: none."""
        lengths = np.sqrt(self.model.matrix.multiply(self.model.matrix).sum(axis=1)).A1
        np.testing.assert_allclose(lengths, 1, rtol=1e-5)

    def test_company_falls_back_to_board_name(self):
        """Usage: Check the company when no name is given. Input: none. Output: none."""
        self.assertEqual(self.model.jobs["company"].tolist()[:2], ["acme", "acme"])

    def test_scores_are_cosine_similarities(self):
        """Usage: Check that scores are between 0 and 1. Input: none. Output: none."""
        cv = "SQL dashboards Tableau"
        scores = self.model.scores(self.model.vectorize(cv))
        self.assertEqual(scores.shape, (len(JOBS),))
        self.assertTrue(((scores >= 0) & (scores <= 1 + 1e-6)).all())
        self.assertEqual(scores[4], 0)                      # the nurse shares no word

    def test_best_job_first(self):
        """Usage: Check that the best job comes first. Input: none. Output: none."""
        out = self.model.recommend("Registered nurse, patient care in a hospital", k=3)
        self.assertEqual(out.loc[0, "title"], "Registered Nurse")
        self.assertEqual(out["rank"].tolist(), list(range(1, len(out) + 1)))
        self.assertTrue((np.diff(out["score"]) <= 0).all())
        self.assertIn("patient", out.loc[0, "shared_terms"])

    def test_jobs_with_no_shared_word_are_left_out(self):
        """Usage: Check that jobs with score 0 are left out. Input: none. Output: none."""
        out = self.model.recommend("pastry baking", k=10, max_per_company=None)
        self.assertEqual(out["title"].tolist(), ["Pastry Chef"])

    def test_company_cap(self):
        """Usage: Check the limit of jobs per company. Input: none. Output: none."""
        cv = "SQL dashboards reporting Tableau analyst"
        capped = self.model.recommend(cv, k=10, max_per_company=1)
        self.assertEqual(sorted(capped["company"]), ["acme", "globex"])
        uncapped = self.model.recommend(cv, k=10, max_per_company=None)
        self.assertEqual((uncapped["company"] == "acme").sum(), 3)

    def test_filters(self):
        """Usage: Check the country and workplace filters. Input: none. Output: none."""
        cv = "SQL dashboards reporting"
        out = self.model.recommend(cv, k=10, max_per_company=None, countries=["GB"])
        self.assertEqual(set(out["country"]), {"GB"})
        out = self.model.recommend(cv, k=10, max_per_company=None, workplace_types=["remote"])
        self.assertEqual(set(out["workplace_type"]), {"remote"})

    def test_unknown_words_raise(self):
        """Usage: Check the error for a CV with no known words. Input: none. Output: none."""
        with self.assertRaises(EmptyCVError):
            self.model.recommend("zzqx wvvk")

    def test_save_and_load(self):
        """Usage: Check that a loaded model gives the same scores. Input: none. Output: none."""
        with tempfile.TemporaryDirectory() as folder:
            save_index(self.model.vectorizer, self.model.matrix, self.model.jobs, folder)
            loaded = Recommender.load(folder)
            cv = "SQL dashboards Tableau"
            np.testing.assert_allclose(loaded.scores(loaded.vectorize(cv)),
                                       self.model.scores(self.model.vectorize(cv)))


class TextTests(unittest.TestCase):
    """Tests for the text functions."""

    def test_placeholders_and_bullets_are_not_words(self):
        """Usage: Check that [EMAIL] and bullets are removed. Input: none. Output: none."""
        self.assertEqual(model_text("[EMAIL]\n• SQL").split(), ["SQL"])

    def test_pasted_cv_is_cleaned_like_training_cvs(self):
        """Usage: Check the cleaning of a pasted CV. Input: none. Output: none."""
        text = clean_pasted_cv("Data analyst\n\n\njane@example.com\n  SQL &amp; Python  ")
        self.assertEqual(text.split("\n"), ["Data analyst", "[EMAIL]", "SQL & Python"])


if __name__ == "__main__":
    unittest.main()
