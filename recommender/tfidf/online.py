"""The TF-IDF model for the website: it compares one new CV with every open job by cosine similarity.
It is the default model of the website. It uses the index made by `python -m recommender.tfidf`; if
there is none, it makes one from the jobs in the web database.
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sqlalchemy import func, select

from api.cv import CVError
from api.db import Job
from api.recommender.base import Filters, NullProgress, RecommendResult, explain_jobs, open_jobs
from api.skills import find_skills
from recommender.tfidf import model

MAX_PER_COMPANY = 2  # most jobs shown per company
MAX_NEW = 2000  # most jobs outside the index scored for one CV
FAMILY_JOBS = 20  # best jobs that decide the family of a CV
MIN_WORDS = 15  # known words a CV needs
MAX_ACCENTED = 0.1  # share of words with accented letters; more means the CV is not in English (ours have 0.01)


class TfidfRecommender:
    """TF-IDF model with the methods listed in api/recommender/base.py."""

    name = "tfidf"  # name shown on the website
    version = "tfidf-1.0"  # version saved with each result
    stages = [  # steps for the diagram: (id, name shown, explanation shown)
        ("words", "Compute TF-IDF", "Turn the CV into word weights: words that are rare across job postings weigh more."),
        ("retrieve", "Filter jobs", "Keep only open jobs that match the filters."),
        ("score", "Score", "Score = cosine similarity between the CV and each job posting."),
        ("diversify", "Diversify", f"Keep at most {MAX_PER_COMPANY} jobs per company and never repeat the same title."),
    ]

    def __init__(self, session_factory):
        """Usage: Load the index, or make one from the web database.
        Input: session_factory (opens a database session).
        Output: none; raises RuntimeError if there is no index and no job.
        """
        self.session_factory = session_factory  # opens a database session
        if (model.MODEL_DIR / "jobs_meta.parquet").exists():
            index = model.Recommender.load(model.MODEL_DIR)
            self.vectorizer, self.matrix, jobs = index.vectorizer, index.matrix, index.jobs
        else:
            with session_factory() as session:
                rows = session.execute(select(Job.job_id, Job.title, Job.family, Job.description)).all()
            if not rows:
                raise RuntimeError("No jobs yet: run `python -m api.seed_demo` or `python -m api.load_jobs` first")
            self.vectorizer = model.TfidfVectorizer(**model.VECTORIZER_SETTINGS)  # turns text into TF-IDF values
            # TF-IDF values, one row per job
            self.matrix = self.vectorizer.fit_transform(model.job_text(r.title, r.description) for r in rows).tocsr()
            jobs = pd.DataFrame(rows, columns=["job_id", "title", "family", "description"])
        self.job_ids = pd.Index(jobs.job_id.astype(str))  # id of each matrix row
        self.families = jobs.family.fillna("").to_numpy()  # family of each matrix row
        self.words_of = self.vectorizer.build_analyzer()  # splits a text into words

    def _vector(self, text):
        """Usage: Turn a CV into TF-IDF values.
        Input: text.
        Output: (matrix with one row, known words, all words); raises CVError if the CV is too short
        or not in English.
        """
        text = model.model_text(text)
        words = self.words_of(text)
        known = sum(w in self.vectorizer.vocabulary_ for w in words)
        if sum(not w.isascii() for w in words) > MAX_ACCENTED * len(words):
            raise CVError("The CV does not seem to be in English. Only English CVs are supported for now.")
        if known < MIN_WORDS:
            raise CVError(f"CV is too short: only {known} usable words, at least {MIN_WORDS} needed. "
                          "Please add experience, skills and education.")
        return self.vectorizer.transform([text]), known, len(words)

    def _candidates(self, session, filters):
        """Usage: Find the open jobs that pass the filters, and the TF-IDF values of those not in the index.
        Input: session, filters.
        Output: (table with job_id, company_key, title and row, matrix of the new jobs); the row of a
        new job follows those of the index.
        """
        jobs = pd.DataFrame(session.execute(open_jobs(select(Job.job_id, Job.company_key, Job.title), filters)).all(),
                            columns=["job_id", "company_key", "title"])
        jobs["row"] = self.job_ids.get_indexer(jobs.job_id)
        new = jobs.index[jobs.row < 0][:MAX_NEW]  # such as jobs just added by employers
        texts = {}
        for start in range(0, len(new), 500):  # SQLite limits the values of one query
            query = select(Job.job_id, Job.title, Job.description).where(Job.job_id.in_(jobs.job_id[new[start:start + 500]].tolist()))
            texts |= {j.job_id: model.job_text(j.title, j.description) for j in session.execute(query)}
        extra = (self.vectorizer.transform([texts[i] for i in jobs.job_id[new]]) if len(new)
                 else sparse.csr_matrix((0, self.matrix.shape[1]), dtype=np.float32))
        jobs.loc[new, "row"] = np.arange(len(new)) + len(self.job_ids)
        return jobs[jobs.row >= 0], extra

    def _scores(self, vector, extra):
        """Usage: Compare one text with every job.
        Input: vector (its TF-IDF values), extra (matrix of the new jobs).
        Output: one cosine similarity per row, the new jobs last.
        """
        return np.concatenate([(m @ vector.T).toarray().ravel() for m in (self.matrix, extra)])

    @staticmethod
    def _pick(jobs, k, skipped=None):
        """Usage: Pick the best jobs with a limit per company, each company and title once.
        Input: jobs (table with score), k (number of jobs), skipped (list that receives (row, reason)
        for each job passed over, or None).
        Output: a smaller table, best first.
        """
        chosen, companies, shown = [], Counter(), set()
        ranked = jobs[jobs.score > 0].sort_values(["score", "job_id"], ascending=[False, True])
        for job in ranked.itertuples():
            posting = (job.company_key, job.title.lower().strip())
            if companies[job.company_key] >= MAX_PER_COMPANY or posting in shown:
                if skipped is not None:
                    skipped.append((job.Index, "same title already shown" if posting in shown
                                    else f"company already has {MAX_PER_COMPANY} jobs"))
                continue
            companies[job.company_key] += 1
            shown.add(posting)
            chosen.append(job.Index)
            if len(chosen) == k:
                break
        return ranked.loc[chosen]

    def _row(self, row, extra):
        """Usage: Get the TF-IDF values of one job.
        Input: row (row number from _candidates), extra (matrix of the new jobs).
        Output: dict of word number -> value.
        """
        m = self.matrix[row] if row < len(self.job_ids) else extra[row - len(self.job_ids)]
        return dict(zip(m.indices, m.data))

    def recommend(self, cv_text, filters: Filters, k=20, progress=None):
        """Usage: Recommend jobs for a CV.
        Input: cv_text, filters, k (number of jobs), progress (reports the steps).
        Output: a RecommendResult; raises CVError if the CV is too short or not in English.
        """
        progress = progress or NullProgress()
        names = self.vectorizer.get_feature_names_out()
        n_index = len(self.job_ids)
        with progress.step("words") as s:
            vector, known, total = self._vector(cv_text)
            words = self.words_of(model.model_text(cv_text))
            counts = Counter(words)
            vocab, idf = self.vectorizer.vocabulary_, self.vectorizer.idf_
            unknown = sorted({w for w in words if w not in vocab})
            order = np.argsort(-vector.data)
            cv_weight = dict(zip(vector.indices, vector.data))
            terms = names[vector.indices[order[:8]]]
            top = names[vector.indices[order[0]]]
            common = min((w for w in counts if w in vocab), key=lambda w: idf[vocab[w]])
            s["detail"] = f"{known:,}/{total:,} words found in the vocabulary"
            s["facts"] = [("Vocabulary", f"{self.matrix.shape[1]:,} words"), ("Top words", ", ".join(terms))]
            s["input"] = [("CV text", f"{len(cv_text):,} characters, personal info hidden")]
            s["how"] = [
                f"Lowercased the CV, split it into words and dropped common English words (the, and, with …): {total:,} words left.",
                f"Kept the {known:,} words that are in the model's vocabulary of {self.matrix.shape[1]:,} words "
                f"(learned from {n_index:,} job postings); {total - known:,} are unknown and ignored.",
                f"TF: counted each word and took 1 + log(count). \"{top}\" appears {counts[top]} {"time" if counts[top] == 1 else "times"} → TF = "
                f"{1 + np.log(counts[top]):.2f}.",
                f"IDF: words that are rare across job postings weigh more. \"{top}\" IDF = {idf[vocab[top]]:.2f}, "
                f"while the common word \"{common}\" has IDF = {idf[vocab[common]]:.2f}.",
                f"Weight = TF × IDF, then the whole list is scaled to length 1 so a long CV is not favoured: "
                f"{vector.nnz:,} distinct words got a weight."]
            s["output"] = [("Words with a weight", f"{vector.nnz:,}"),
                           ("Highest weights", ", ".join(terms)),
                           ("Ignored (not in vocabulary)", ", ".join(unknown[:15]) + (" …" if len(unknown) > 15 else "") or "none")]
            s["tables"] = [("Weight of each word (top 15)", ["Word", "Times in CV", "TF", "IDF", "Weight"],
                            [(names[vector.indices[i]], counts[names[vector.indices[i]]],
                              f"{1 + np.log(counts[names[vector.indices[i]]]):.2f}",
                              f"{idf[vector.indices[i]]:.2f}", f"{vector.data[i]:.3f}") for i in order[:15]])]
        with self.session_factory() as session:
            with progress.step("retrieve") as s:
                n_open = session.scalar(select(func.count()).select_from(Job).where(Job.is_active.is_(True)))
                jobs, extra = self._candidates(session, filters)
                chosen = filters.as_dict()
                text = ", ".join(f"{a}={b}" for a, b in chosen.items()) or "none"
                s["detail"] = f"{len(jobs):,} jobs match the filters"
                s["facts"] = [("Filters", text), ("New jobs outside the index", f"{extra.shape[0]:,}")]
                s["input"] = [("Filters", text), ("Open jobs in the database", f"{n_open:,}")]
                s["how"] = [f"Started from the {n_open:,} open jobs in the database (is_active = true).",
                            *([f"Kept only jobs with {a} {'≥' if a == 'min_salary' else '='} {b}." for a, b in chosen.items()]
                              or ["No filter was chosen, so every open job stays."]),
                            f"{len(jobs):,} jobs remain: {len(jobs) - extra.shape[0]:,} already have TF-IDF weights in the "
                            f"saved index, {extra.shape[0]:,} new (for example just posted by an employer) got their "
                            "TF-IDF weights now."]
                s["output"] = [("Jobs to score", f"{len(jobs):,}"), ("From the index", f"{len(jobs) - extra.shape[0]:,}"),
                               ("New, weighted now", f"{extra.shape[0]:,}")]
            with progress.step("score") as s:
                scores = self._scores(vector, extra)
                jobs = jobs.assign(score=scores[jobs.row])
                near = np.argsort(-scores[:n_index])[:FAMILY_JOBS]
                all_votes = Counter(f for f in self.families[near] if f).most_common()
                family = all_votes[0][0] if all_votes else None
                positive = int((jobs.score > 0).sum())
                top = jobs.nlargest(10, "score")
                s["detail"] = f"Best {jobs.score.max():.2f}" if len(jobs) else "No jobs match the filters"
                s["facts"] = [("Jobs scored", f"{len(jobs):,}"),
                              ("Predicted family", f"{family}, from the {FAMILY_JOBS} jobs closest to the CV" if family else "unknown")]
                s["input"] = [("CV weights", f"{vector.nnz:,} words"), ("Jobs to compare", f"{len(jobs):,}")]
                how = [f"Compared the CV with each of the {len(jobs):,} jobs by cosine similarity: for every word the "
                       "CV and the job share, multiply their two weights, then add everything up (0 = no word in common, "
                       "1 = the same text).",
                       f"{positive:,} jobs share at least one word with the CV; the other {len(jobs) - positive:,} score 0."]
                tables = [("10 highest scores, before diversifying", ["#", "Job", "Company", "Score"],
                           [(i + 1, r.title, r.company_key, f"{r.score:.3f}") for i, r in enumerate(top.itertuples())])]
                if len(top):
                    best = top.iloc[0]
                    job_weight = self._row(int(best.row), extra)
                    shared = sorted(((cv_weight[w] * job_weight[w], w) for w in cv_weight if w in job_weight), reverse=True)
                    how.append(f"Best: \"{best.title}\" ({best.company_key}) with {best.score:.3f}, from "
                               f"{len(shared)} shared words. Median score {jobs.score.median():.3f}: values look small "
                               "because a CV and a job posting use many different words; only the order matters.")
                    tables.append((f"Why #1 scored {best.score:.3f}: the shared words that add the most",
                                   ["Word", "Weight in CV", "Weight in job", "CV × job"],
                                   [(names[w], f"{cv_weight[w]:.3f}", f"{job_weight[w]:.3f}", f"{c:.4f}") for c, w in shared[:10]]))
                if all_votes:
                    how.append(f"Family: among the {FAMILY_JOBS} jobs closest to the CV, {family} has the most "
                               f"({all_votes[0][1]} of {sum(n for _, n in all_votes)}), so it is the predicted family.")
                    tables.append((f"Family of the {FAMILY_JOBS} closest jobs", ["Family", "Jobs"], all_votes))
                s["how"] = how
                s["output"] = [("Jobs scored", f"{len(jobs):,}"), ("Sharing at least one word", f"{positive:,}"),
                               *([("Best score", f"{jobs.score.max():.3f}"), ("Median score", f"{jobs.score.median():.3f}")]
                                 if len(jobs) else []),
                               ("Predicted family", family or "unknown")]
                s["tables"] = tables
            with progress.step("diversify") as s:
                skipped = []
                best = self._pick(jobs, k, skipped)
                skills = find_skills(cv_text)
                items = explain_jobs(session, best.job_id.tolist(), best.score, skills, family)
                by_company = sum(r.startswith("company") for _, r in skipped)
                s["detail"] = f"Kept {len(items)} jobs from {best.company_key.nunique()} companies"
                s["facts"] = [("Result", f"{len(items)} jobs (k={k})"), ("Companies", best.company_key.nunique())]
                s["input"] = [("Jobs with a score above 0", f"{positive:,}, best first"), ("Jobs wanted", k)]
                s["how"] = [f"Went down the list from the highest score and kept a job unless its company already had "
                            f"{MAX_PER_COMPANY} jobs in the list or the same company and title were already shown.",
                            f"Looked at {len(best) + len(skipped):,} jobs: kept {len(best)}, skipped {by_company} because of "
                            f"the company limit and {len(skipped) - by_company} repeated titles.",
                            f"Stopped at {len(best)} jobs (k = {k}).",
                            f"Found {len(skills)} skills in the CV and, for each job, listed those its posting mentions, "
                            "to explain the match on the result cards."]
                s["output"] = [("Jobs kept", len(items)), ("Companies", best.company_key.nunique()),
                               ("Skipped", len(skipped)), ("Skills found in the CV", ", ".join(sorted(skills)[:15]) or "none")]
                s["tables"] = [("Final list", ["#", "Job", "Company", "Score"],
                                [(i + 1, r.title, r.company_key, f"{r.score:.3f}") for i, r in enumerate(best.itertuples())]),
                               ("Skipped jobs (first 10)", ["Job", "Company", "Score", "Why"],
                                [(jobs.at[i, "title"], jobs.at[i, "company_key"], f"{jobs.at[i, 'score']:.3f}", why)
                                 for i, why in skipped[:10]])]
        return RecommendResult(family, items, sorted(skills))

    def similar(self, job_id, k=6):
        """Usage: Find jobs similar to one job.
        Input: job_id, k (number of jobs).
        Output: a list of Recommendation, empty if the job does not exist.
        """
        with self.session_factory() as session:
            job = session.get(Job, job_id)
            if job is None:
                return []
            vector = self.vectorizer.transform([model.job_text(job.title, job.description)])
            jobs, extra = self._candidates(session, Filters())
            jobs = jobs.assign(score=self._scores(vector, extra)[jobs.row])
            same = (jobs.company_key == job.company_key) & (jobs.title.str.lower().str.strip() == job.title.lower().strip())
            best = self._pick(jobs[~same & (jobs.job_id != job_id)], k)
            return explain_jobs(session, best.job_id.tolist(), best.score, find_skills(f"{job.title}\n{job.description}"), job.family)
