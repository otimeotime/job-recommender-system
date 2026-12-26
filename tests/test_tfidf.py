import tempfile
import unittest

import numpy as np

from recommender.tfidf import EmptyCVError, Recommender, build_index, clean_pasted_cv, model_text, save_index

# min_df=1 and no max_df: the test corpus is far too small for the real thresholds
SETTINGS = dict(stop_words="english", sublinear_tf=True, norm="l2", dtype=np.float32)

JOBS = [
    ("Data Analyst", "SQL dashboards Tableau reporting statistics", "acme", "US", "remote"),
    ("Senior Data Analyst", "SQL Python dashboards reporting", "acme", "US", "onsite"),
    ("BI Analyst", "SQL Tableau dashboards reporting", "acme", "GB", "hybrid"),
    ("Reporting Analyst", "SQL reporting Excel dashboards", "globex", "GB", "remote"),
    ("Registered Nurse", "patient care hospital nursing shifts", "health-co", "US", "onsite"),
    ("Pastry Chef", "kitchen baking pastry restaurant", "bistro", "FR", "onsite"),
]


def corpus():
    for i, (title, description, company, country, workplace) in enumerate(JOBS):
        meta = {"job_id": f"test:{i}", "title": title, "company_name": "", "company_key": company,
                "country": country, "workplace_type": workplace, "snippet": description}
        yield f"{title}\n{description}", meta


class TfidfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Recommender(*build_index(corpus(), SETTINGS))

    def test_rows_have_length_one(self):
        lengths = np.sqrt(self.model.matrix.multiply(self.model.matrix).sum(axis=1)).A1
        np.testing.assert_allclose(lengths, 1, rtol=1e-5)

    def test_company_falls_back_to_board_name(self):
        self.assertEqual(self.model.jobs["company"].tolist()[:2], ["acme", "acme"])

    def test_scores_are_cosine_similarities(self):
        cv = "SQL dashboards Tableau"
        scores = self.model.scores(self.model.vectorize(cv))
        self.assertEqual(scores.shape, (len(JOBS),))
        self.assertTrue(((scores >= 0) & (scores <= 1 + 1e-6)).all())
        self.assertEqual(scores[4], 0)                      # the nurse shares no word

    def test_best_job_first(self):
        out = self.model.recommend("Registered nurse, patient care in a hospital", k=3)
        self.assertEqual(out.loc[0, "title"], "Registered Nurse")
        self.assertEqual(out["rank"].tolist(), list(range(1, len(out) + 1)))
        self.assertTrue((np.diff(out["score"]) <= 0).all())
        self.assertIn("patient", out.loc[0, "shared_terms"])

    def test_jobs_with_no_shared_word_are_left_out(self):
        out = self.model.recommend("pastry baking", k=10, max_per_company=None)
        self.assertEqual(out["title"].tolist(), ["Pastry Chef"])

    def test_company_cap(self):
        cv = "SQL dashboards reporting Tableau analyst"
        capped = self.model.recommend(cv, k=10, max_per_company=1)
        self.assertEqual(sorted(capped["company"]), ["acme", "globex"])
        uncapped = self.model.recommend(cv, k=10, max_per_company=None)
        self.assertEqual((uncapped["company"] == "acme").sum(), 3)

    def test_filters(self):
        cv = "SQL dashboards reporting"
        out = self.model.recommend(cv, k=10, max_per_company=None, countries=["GB"])
        self.assertEqual(set(out["country"]), {"GB"})
        out = self.model.recommend(cv, k=10, max_per_company=None, workplace_types=["remote"])
        self.assertEqual(set(out["workplace_type"]), {"remote"})

    def test_unknown_words_raise(self):
        with self.assertRaises(EmptyCVError):
            self.model.recommend("zzqx wvvk")

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as folder:
            save_index(self.model.vectorizer, self.model.matrix, self.model.jobs, folder)
            loaded = Recommender.load(folder)
            cv = "SQL dashboards Tableau"
            np.testing.assert_allclose(loaded.scores(loaded.vectorize(cv)),
                                       self.model.scores(self.model.vectorize(cv)))


class TextTests(unittest.TestCase):
    def test_placeholders_and_bullets_are_not_words(self):
        self.assertEqual(model_text("[EMAIL]\n• SQL").split(), ["SQL"])

    def test_pasted_cv_is_cleaned_like_training_cvs(self):
        text = clean_pasted_cv("Data analyst\n\n\njane@example.com\n  SQL &amp; Python  ")
        self.assertEqual(text.split("\n"), ["Data analyst", "[EMAIL]", "SQL & Python"])


if __name__ == "__main__":
    unittest.main()
