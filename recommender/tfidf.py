#!/usr/bin/env python3
"""Version 1 of the recommender: compare a CV with every job using TF-IDF and cosine similarity. Run
`python -m recommender.tfidf` once to build the index in data/model/tfidf/. The website then loads
the index and calls Recommender.recommend().
"""
import json
import re
from collections import Counter
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from pipeline.prepare_cvs import remove_personal
from pipeline.text import clean_text

JOBS_FILE = Path("data/preprocessed/jobs/08_final/jobs.parquet")  # final job table, the input
MODEL_DIR = Path("data/model/tfidf")  # folder of the saved index
SNIPPET_CHARS = 600  # characters of the description shown on the website
BATCH_ROWS = 5000  # jobs read at a time, to save memory

VECTORIZER_SETTINGS = dict(  # settings of the TF-IDF model
    lowercase=True,
    stop_words="english",
    min_df=3,                # a word must appear in at least 3 jobs
    max_df=0.5,              # and in at most half of them
    sublinear_tf=True,       # 1 + log(count) in place of the raw count
    norm="l2",               # rows of length 1, so a dot product is a cosine
    dtype=np.float32,
)

TOKEN_RE = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")  # finds [EMAIL], [PHONE] and [URL]
META_COLUMNS = [  # job columns kept for the website
    "job_id", "title", "company_name", "company_key", "location_raw", "country",
    "workplace_type", "employment_type", "family", "salary_min_year", "salary_max_year",
    "salary_currency", "posted_at", "url"]


def model_text(text):
    """Usage: Remove contact marks and bullets, which are not real words.
    Input: text.
    Output: the text for the model.
    """
    return TOKEN_RE.sub(" ", text or "").replace("•", " ")


def job_text(title, description):
    """Usage: Join the title and description of a job.
    Input: title, description.
    Output: the text for the model.
    """
    return model_text(f"{title or ''}\n{description or ''}")


def clean_pasted_cv(text):
    """Usage: Clean a pasted CV in the same way as the prepared CVs.
    Input: text.
    Output: the clean text without contact details.
    """
    text = clean_text(text, drop_urls=False)
    text = "\n".join(line for line in text.split("\n") if line.strip())
    return remove_personal({"text": text, "name": ""}, Counter())["text"]


# ---------- build ---------------------------------------------------------------------------

def read_jobs(path=JOBS_FILE):
    """Usage: Read the jobs one by one.
    Input: path (the job table).
    Output: yields (job text, dict of job fields).
    """
    columns = list(dict.fromkeys(META_COLUMNS + ["description"]))
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=columns):
        frame = batch.to_pandas()
        for row in frame.itertuples(index=False):
            meta = {c: getattr(row, c) for c in META_COLUMNS}
            meta["snippet"] = (row.description or "")[:SNIPPET_CHARS]
            yield job_text(row.title, row.description), meta


def build_index(jobs, settings=None):
    """Usage: Train TF-IDF on the jobs.
    Input: jobs (pairs of text and fields), settings (default VECTORIZER_SETTINGS).
    Output: (vectorizer, matrix with one row per job, table of job fields).
    """
    metas = []

    def texts():
        """Usage: Pass the job texts on and store the job fields.
        Input: none.
        Output: yields one text per job.
        """
        for text, meta in jobs:
            metas.append(meta)
            yield text

    vectorizer = TfidfVectorizer(**(settings or VECTORIZER_SETTINGS))
    matrix = vectorizer.fit_transform(texts()).tocsr()
    meta = pd.DataFrame(metas)
    meta["company"] = meta["company_name"].fillna("").where(meta["company_name"].fillna("") != "",
                                                            meta["company_key"])
    return vectorizer, matrix, meta


def save_index(vectorizer, matrix, meta, folder=MODEL_DIR):
    """Usage: Save the index to disk.
    Input: vectorizer, matrix and meta (from build_index), folder.
    Output: none.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, folder / "vectorizer.joblib")
    sparse.save_npz(folder / "jobs_matrix.npz", matrix, compressed=False)  # faster to load
    meta.to_parquet(folder / "jobs_meta.parquet", index=False)


def main():
    """Usage: Build and save the index, and write a log. Input: none. Output: none."""
    start = time.time()
    vectorizer, matrix, meta = build_index(read_jobs())
    fitted = time.time()
    save_index(vectorizer, matrix, meta)
    nnz_per_job = np.diff(matrix.indptr)
    log = {
        "input": str(JOBS_FILE), "output": str(MODEL_DIR),
        "jobs": int(matrix.shape[0]), "vocabulary": int(matrix.shape[1]),
        "words_per_job": {"median": float(np.median(nnz_per_job)), "min": int(nnz_per_job.min()),
                          "max": int(nnz_per_job.max())},
        "jobs_with_no_words": int((nnz_per_job == 0).sum()),
        "matrix_mb": round((matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 2**20, 1),
        "settings": {k: (v.__name__ if isinstance(v, type) else v) for k, v in VECTORIZER_SETTINGS.items()},
        "seconds_fit": round(fitted - start, 1), "seconds_total": round(time.time() - start, 1),
    }
    (MODEL_DIR / "build_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=2, default=str))


# ---------- recommend -----------------------------------------------------------------------

class EmptyCVError(ValueError):
    """Error raised when a CV shares no words with the jobs."""


@dataclass
class Recommender:
    """Finds the best jobs for a CV."""

    vectorizer: TfidfVectorizer  # turns text into TF-IDF values
    matrix: sparse.csr_matrix  # TF-IDF values, one row per job
    jobs: pd.DataFrame  # job fields, same row order as matrix

    def __post_init__(self):
        """Usage: Prepare the word list and the company list. Input: none. Output: none."""
        self.terms = self.vectorizer.get_feature_names_out()  # word of each matrix column
        self._company = self.jobs["company"].to_numpy()  # company of each job, for the company limit

    @classmethod
    def load(cls, folder=MODEL_DIR):
        """Usage: Load a saved index.
        Input: folder.
        Output: a Recommender.
        """
        folder = Path(folder)
        return cls(joblib.load(folder / "vectorizer.joblib"),
                   sparse.load_npz(folder / "jobs_matrix.npz").tocsr(),
                   pd.read_parquet(folder / "jobs_meta.parquet"))

    def vectorize(self, cv_text):
        """Usage: Turn a CV into TF-IDF values.
        Input: cv_text.
        Output: a matrix with one row; raises EmptyCVError if no word is known.
        """
        vector = self.vectorizer.transform([model_text(cv_text)])
        if vector.nnz == 0:
            raise EmptyCVError("None of the CV's words appear in the job postings, so no job can be scored.")
        return vector

    def scores(self, vector):
        """Usage: Compare the CV with every job.
        Input: vector (from vectorize).
        Output: one similarity per job, from 0 to 1.
        """
        return (self.matrix @ vector.T).toarray().ravel()

    def shared_terms(self, vector, row, n=8):
        """Usage: Find the words that add most to a job's score.
        Input: vector (the CV), row (job number), n (how many words).
        Output: a list of words.
        """
        product = self.matrix[row].multiply(vector).tocsr()
        top = np.argsort(-product.data)[:n]
        return [self.terms[product.indices[i]] for i in top]

    def recommend(self, cv_text, k=10, max_per_company=2, countries=None, workplace_types=None,
                  n_terms=8):
        """Usage: Find the best jobs for a CV.
        Input: cv_text, k (number of jobs), max_per_company (None = no limit), countries and
        workplace_types (values to keep, None = all), n_terms (shared words per job).
        Output: a table with rank, score, shared_terms and the job fields, best first.
        """
        vector = self.vectorize(cv_text)
        scores = self.scores(vector)
        keep = scores > 0
        if countries:
            keep &= self.jobs["country"].isin(countries).to_numpy()
        if workplace_types:
            keep &= self.jobs["workplace_type"].isin(workplace_types).to_numpy()
        candidates = np.flatnonzero(keep)
        order = candidates[np.argsort(-scores[candidates], kind="stable")]

        chosen, per_company = [], {}
        for row in order:
            company = self._company[row]
            if max_per_company and per_company.get(company, 0) >= max_per_company:
                continue
            per_company[company] = per_company.get(company, 0) + 1
            chosen.append(row)
            if len(chosen) == k:
                break

        result = self.jobs.iloc[chosen].copy()
        result.insert(0, "rank", range(1, len(chosen) + 1))
        result.insert(1, "score", scores[chosen])
        result["shared_terms"] = [self.shared_terms(vector, row, n_terms) for row in chosen]
        result["row"] = chosen
        return result.reset_index(drop=True)


if __name__ == "__main__":
    main()
