"""Tests for the hybrid model and the evaluation measures on eight small jobs. Run them with `python
-m unittest tests.test_hybrid`.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from recommender.hybrid.data import split_cvs
from recommender.hybrid.evaluate import Judge, bootstrap, paired_difference
from recommender.hybrid import recommender
from recommender.hybrid.recommender import (CVError, Recommender, _keep_largest, bm25_matrix, count_words,
                                            first_components, fit_family_classifier, fit_lsa, make_vectorizer,
                                            tfidf_matrix, top_k, training_rows)
from recommender.hybrid.text import LEVEL_RANK, TOKEN, clean_cv, content_words, cv_level, level, strip_boilerplate

JOBS = pd.DataFrame({  # test jobs
    "job_id": [f"j{i}" for i in range(8)],
    "company_key": ["a", "a", "a", "b", "c", "d", "e", "f"],
    "title": ["Python Developer", "Senior Python Developer", "Python Engineer", "Java Developer",
              "Nurse", "Registered Nurse", "Accountant", "Sales Manager"],
    "family": ["Software & IT"] * 4 + ["Healthcare"] * 2 + ["Finance & Accounting", ""],
    "country": ["VN", "US", "US", "VN", "US", "GB", "US", ""],
    "workplace_type": ["remote", "onsite", "hybrid", "onsite", "onsite", "onsite", "remote", "unknown"],
    "employment_type": ["internship", "full_time", "full_time", "full_time", "part_time", "full_time",
                        "full_time", "unknown"],
})
# description of each test job
DESCRIPTIONS = ["python django flask api", "python django api services", "python flask services",
                "java spring api services", "patient care hospital shifts", "patient care nursing hospital",
                "ledger tax audit reports", "sales quota clients pipeline"]


class TextTests(unittest.TestCase):
    """Tests for text.py."""

    def test_tokens_keep_programming_names_and_drop_numbers(self):
        """Usage: Check that words like C++ stay whole. Input: none. Output: none."""
        self.assertEqual(TOKEN.findall("C++, C#, Node.js and S3 for 5+ years in 2026."),
                         ["C++", "C#", "Node.js", "and", "S3", "for", "years", "in"])

    def test_boilerplate_lines_are_dropped(self):
        """Usage: Check that standard lines are removed. Input: none. Output: none."""
        text = "Build APIs in Python.\nWe are an equal opportunity employer.\nVisa sponsorship is not available."
        self.assertEqual(strip_boilerplate(text), "Build APIs in Python.")

    def test_cv_placeholders_and_title_words(self):
        """Usage: Check that [EMAIL] and common words are removed. Input: none. Output: none."""
        self.assertNotIn("PHONE", clean_cv("[PHONE]\n[EMAIL]\nQA work"))
        self.assertEqual(content_words("Head of UX/UI Design"), ["head", "ux", "ui", "design"])


class TopKTests(unittest.TestCase):
    """Tests for the choice of the best jobs."""

    def test_company_cap(self):
        """Usage: Check the limit of jobs per company. Input: none. Output: none."""
        scores = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]])
        companies = np.array([0, 0, 0, 1, 2])
        self.assertEqual(top_k(scores, companies, k=4, cap=2)[0].tolist(), [0, 1, 3, 4])

    def test_falls_back_when_pool_is_one_company(self):
        """Usage: Check the case where one company fills the best 300. Input: none. Output: none."""
        scores = np.linspace(1, 0, 400)[None, :]
        companies = np.r_[np.zeros(350, int), np.arange(1, 51)]
        picked = top_k(scores, companies, k=5, cap=1)[0]
        self.assertEqual(len(picked), 5)
        self.assertEqual(len(set(companies[picked])), 5)

    def test_same_title_at_same_company_shown_once(self):
        """Usage: Check that a job in two cities is shown once. Input: none. Output: none."""
        scores = np.array([[0.9, 0.8, 0.7, 0.6]])
        companies = np.array([0, 0, 1, 2])
        postings = np.array([0, 0, 1, 2])  # jobs 0 and 1: one company, one title, two cities
        self.assertEqual(top_k(scores, companies, k=3, cap=2, postings=postings)[0].tolist(), [0, 2, 3])


class JudgeTests(unittest.TestCase):
    """Tests for the simple measures."""

    def setUp(self):
        """Usage: Prepare the labels of the test jobs. Input: none. Output: none."""
        self.judge = Judge(JOBS)  # Judge made from JOBS

    def test_unlabelled_jobs_neither_match_nor_miss(self):
        """Usage: Check that jobs without a family are not counted. Input: none. Output: none."""
        self.assertEqual(self.judge.family_precision(np.array([0, 4, 7]), "Software & IT"), 0.5)

    def test_role_needs_every_title_word(self):
        """Usage: Check the search for jobs with the same title. Input: none. Output: none."""
        self.assertEqual(self.judge.role_jobs("Python Developer").tolist(), [0, 1])
        self.assertEqual(self.judge.role_jobs("Rust Developer").tolist(), [])

    def test_random_baseline_is_the_family_share(self):
        """Usage: Check the score of random jobs. Input: none. Output: none."""
        facts = {"family": np.array(["Healthcare"]), "roles": [None]}
        self.assertAlmostEqual(self.judge.random_baseline(facts)["family_p10"], round(2 / 7, 4))


class DetailTests(unittest.TestCase):
    """Tests for the full measures."""

    def setUp(self):
        """Usage: Prepare the labels of one test CV. Input: none. Output: none."""
        self.judge = Judge(JOBS)  # Judge made from JOBS
        # labels of the test CV
        self.facts = {"family": np.array(["Software & IT"]), "roles": [self.judge.role_jobs("Python Developer")],
                      "levels": ["senior"], "skills": [["Python", "C++"]]}

    def test_levels(self):
        """Usage: Check the seniority read from titles. Input: none. Output: none."""
        self.assertEqual([level(t) for t in ["Senior Director of Sales", "QA Lead", "Sr. Nurse", "Nurse"]],
                         ["executive", "lead", "senior", ""])

    def test_ndcg_mrr_level_and_skills(self):
        """Usage: Check four measures against values worked out by hand.
        Input: none.
        Output: none.
        """
        text = {0: "Python and Django", 1: "C++ and python", 4: "patient care"}
        d = self.judge.details([np.array([4, 1, 0])], self.facts, text)
        gains, ideal, disc = np.array([0, 2, 2]), np.array([2, 2, 1]), 1 / np.log2([2, 3, 4])
        self.assertAlmostEqual(d["ndcg10"][0], (gains * disc).sum() / (ideal * disc).sum())
        self.assertAlmostEqual(d["mrr"][0], 0.5)
        self.assertAlmostEqual(d["level_match"][0], 1 / 3)
        self.assertAlmostEqual(d["skill_cover"][0], (0 + 1 + 0.5) / 3)

    def test_bootstrap_and_paired_difference(self):
        """Usage: Check that empty values are skipped. Input: none. Output: none."""
        a, b = np.array([1.0, 1.0, np.nan, 0.0]), np.array([0.0, 0.0, 1.0, 0.0])
        self.assertEqual(bootstrap(a)["cvs"], 3)
        self.assertAlmostEqual(paired_difference(a, b)["difference"], 2 / 3, places=4)


class SplitTests(unittest.TestCase):
    """Tests for the split of the CVs."""

    def test_duplicate_groups_stay_together(self):
        """Usage: Check that copies of a CV stay on one side. Input: none. Output: none."""
        cvs = pd.DataFrame({"family": ["A", "A", "B", "B"] * 10, "group": [f"g{i // 2}" for i in range(40)]})
        dev, test = split_cvs(cvs)
        self.assertEqual(len(dev) + len(test), 40)
        self.assertFalse(set(dev.group) & set(test.group))


class RecommenderTests(unittest.TestCase):
    """Tests for the word model."""

    def test_end_to_end(self):
        """Usage: Check a full model: scores, filters and refused CVs. Input: none. Output: none."""
        vec = make_vectorizer(min_df=1)
        vec.max_df = 1.0
        vec.fit(DESCRIPTIONS)
        C_desc, C_title = count_words(DESCRIPTIONS, vec, batch_size=3), count_words(JOBS.title, vec)
        tfidf, X = tfidf_matrix(C_desc, C_title, 2)
        components, L, _ = fit_lsa(X, 3)
        Xd = tfidf.transform(C_desc)
        families = JOBS.family.to_numpy()
        clf = fit_family_classifier(Xd, families, training_rows(families, JOBS.company_key.to_numpy()))
        rec = Recommender(JOBS, vec, tfidf, X, *first_components(components, L, 2), clf,
                          clf.predict_proba(Xd), weights={"tfidf": 1, "lsa": 0.5, "family": 0.2})
        rec.min_words = 3  # the toy vocabulary is tiny
        table = rec.recommend("[EMAIL] I build python django api services", k=3)
        self.assertEqual(table.job_id.iloc[0], "j1")
        self.assertLessEqual(table.company_key.value_counts().max(), 2)
        self.assertEqual(list(table.columns[-3:]), ["sim_tfidf", "sim_lsa", "sim_family"])

        # Second-round parts.
        rec.B = bm25_matrix(C_desc + 2 * C_title)
        rec.T = normalize(TfidfTransformer().fit_transform(C_title))
        rec.job_levels = np.array([LEVEL_RANK.get(level(t), -1) for t in JOBS.title])
        rec.prf_docs, rec.prf_terms = 2, 5
        rec.weights = {"bm25": 1, "prf": 1, "title": 0.2, "level": 0.1}
        table = rec.recommend("Python django api services, 1 year of experience", k=3)
        self.assertIn(table.job_id.iloc[0], {"j0", "j1"})
        self.assertEqual(table.sim_bm25.max(), 1.0)
        # 1 year -> junior (rank 1); "Senior Python Developer" is senior (rank 3): -(3 - 1) / 5.
        self.assertAlmostEqual(table.set_index("job_id").sim_level["j1"], -0.4, places=4)

        # Filters, and CVs that can't be matched.
        table = rec.recommend("python django api services", k=5, countries=["VN"])
        self.assertEqual(set(table.job_id), {"j0", "j3"})
        table = rec.recommend("python django api services", k=5, countries=["US"], employment=["full_time"])
        self.assertTrue(set(table.job_id) <= {"j1", "j2", "j6"})
        self.assertTrue(rec.recommend("python django api", k=5, countries=["FR"]).empty)
        for text in ["", "python", "Kế toán viên ba năm kinh nghiệm, lập báo cáo tài chính"]:
            with self.assertRaises(CVError):
                rec.recommend(text)


class SavedModelTests(unittest.TestCase):
    """Tests for saving and loading the word model."""

    def setUp(self):
        """Usage: Build a small model and choose a temporary file. Input: none. Output: none."""
        vec = make_vectorizer(min_df=1).fit(DESCRIPTIONS)
        # small model to save
        self.rec = Recommender(JOBS, vec, *tfidf_matrix(count_words(DESCRIPTIONS, vec), None, 0), min_words=1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "recommender.joblib"  # file to save it in

    def check_loaded(self):
        """Usage: Check that the loaded model gives the same jobs. Input: none. Output: none."""
        text = "python django api services"
        pd.testing.assert_frame_equal(Recommender.load(self.path).recommend(text), self.rec.recommend(text))

    def test_save_and_load(self):
        """Usage: Check saving and loading. Input: none. Output: none."""
        self.rec.save(self.path)
        self.check_loaded()

    def test_load_a_file_saved_when_the_code_was_in_model(self):
        """Usage: Check that files with the old module name load. Input: none. Output: none."""
        with (mock.patch.dict(sys.modules, {"model": recommender, "model.recommender": recommender}),
              mock.patch.object(Recommender, "__module__", "model.recommender")):
            self.rec.save(self.path)
        self.check_loaded()
        self.assertNotIn("model", sys.modules)


class SecondRoundTests(unittest.TestCase):
    """Tests for the parts added by improve.py."""

    def test_cv_level_from_years(self):
        """Usage: Check the seniority read from years. Input: none. Output: none."""
        self.assertEqual([cv_level(t) for t in ["Over 7 years of experience", "2 yrs in sales", "Summary", "12+ years"]],
                         ["senior", "junior", "", "lead"])
        self.assertEqual(cv_level("With eight years of experience in data entry"), "senior")

    def test_cv_level_of_students_and_career_changers(self):
        """Usage: Check the special cases of seniority. Input: none. Output: none."""
        self.assertEqual(cv_level("Final-year student seeking a Data Analyst internship. GPA 3.4"), "intern")
        self.assertEqual(cv_level("Summary: eager analyst.\nExperience\nData Analyst Intern, 2025"), "junior")
        self.assertEqual(cv_level("Teacher, 7 years, transitioning to UX design"), "junior")
        # Not a student: "student engagement" in a teacher's CV, an intern role next to 6 years of work.
        self.assertEqual(cv_level("Teacher with 6 years of experience improving student engagement"), "senior")
        self.assertEqual(cv_level("6 years in marketing. Marketing Intern, 2015"), "senior")
        # Not a career change: moving systems, not jobs.
        self.assertEqual(cv_level("4 years; led transitioning five systems to AWS"), "mid")

    def test_bm25_rewards_rarer_words_and_shorter_jobs(self):
        """Usage: Check the order of BM25 values. Input: none. Output: none."""
        counts = sparse.csr_matrix(np.array([[1, 1, 0], [1, 0, 0], [1, 0, 5]], dtype=np.float32))
        B = bm25_matrix(counts).toarray()
        self.assertGreater(B[0, 1], B[0, 0])  # word 1 is in one job, word 0 in all
        self.assertGreater(B[1, 0], B[2, 0])  # same count, shorter job

    def test_keep_largest(self):
        """Usage: Check that only the largest values stay. Input: none. Output: none."""
        M = sparse.csr_matrix(np.array([[0.1, 0.5, 0.3, 0.0], [0.2, 0.0, 0.0, 0.0]], dtype=np.float32))
        self.assertEqual(_keep_largest(M, 2).toarray().tolist(),
                         [[0.0, 0.5, 0.30000001192092896, 0.0], [0.20000000298023224, 0.0, 0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
