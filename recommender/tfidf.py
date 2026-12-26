#!/usr/bin/env python3
"""Version 1 of the recommender: TF-IDF vectors and cosine similarity.

Build (once, about 5 minutes):

    python -m recommender.tfidf

Reads  data/preprocessed/jobs/08_final/jobs.parquet
Writes data/model/tfidf/
         vectorizer.joblib   the fitted TfidfVectorizer (vocabulary and IDF weights)
         jobs_matrix.npz     one TF-IDF row per job (sparse, float32, rows have length 1)
         jobs_meta.parquet   what the web app shows for each job, in the same row order
         build_log.json      counts, settings and timings

How a CV is matched:
  1. Each job becomes one text: its title, then its description.
  2. TF-IDF turns each text into a vector with one weight per word. A word weighs more when
     it is frequent in this job (log-scaled, so repeating a word 20 times does not count 20
     times as much) and rare across all jobs (IDF), so "kubernetes" outweighs "team".
     English stop words, words in fewer than 3 jobs (typos, ids) and words in more than half
     of all jobs (boilerplate such as "experience" or "opportunity") are dropped.
  3. Every vector is scaled to length 1, so the dot product of two vectors is their cosine
     similarity: 0 = no shared words, 1 = the same word profile. Long postings are not
     favoured over short ones.
  4. The CV goes through the same vectorizer (with the IDF learnt from the jobs), and every job
     gets score = cosine(CV, job). The highest scores are recommended, with at most a few jobs
     per company (decision 2 of docs/preprocessing_report.md: the cap is applied at ranking).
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

JOBS_FILE = Path("data/preprocessed/jobs/08_final/jobs.parquet")
MODEL_DIR = Path("data/model/tfidf")
SNIPPET_CHARS = 600          # description shown on the website; the full text is behind the link
BATCH_ROWS = 5000            # the job file is read in batches: full descriptions don't fit in RAM

VECTORIZER_SETTINGS = dict(
    lowercase=True,
    stop_words="english",
    min_df=3,                # a word must appear in at least 3 jobs
    max_df=0.5,              # and in at most half of them
    sublinear_tf=True,       # 1 + log(count) in place of the raw count
    norm="l2",               # rows of length 1, so a dot product is a cosine
    dtype=np.float32,
)

TOKEN_RE = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")
META_COLUMNS = ["job_id", "title", "company_name", "company_key", "location_raw", "country",
                "workplace_type", "employment_type", "family", "salary_min_year", "salary_max_year",
                "salary_currency", "posted_at", "url"]


def model_text(text):
    """The text the vectorizer reads: placeholders such as [EMAIL] and bullet marks removed."""
    return TOKEN_RE.sub(" ", text or "").replace("•", " ")


def job_text(title, description):
    return model_text(f"{title or ''}\n{description or ''}")


def clean_pasted_cv(text):
    """Clean CV text pasted into the website the way preprocessing cleaned the training CVs
    (stage C1 clean_text, stage C2 contact details). The name can't be found in plain text."""
    text = clean_text(text, drop_urls=False)
    text = "\n".join(line for line in text.split("\n") if line.strip())
    return remove_personal({"text": text, "name": ""}, Counter())["text"]


# ---------- build ---------------------------------------------------------------------------

def read_jobs(path=JOBS_FILE):
    """Yield (job text, metadata row) one job at a time, reading the Parquet file in batches."""
    columns = list(dict.fromkeys(META_COLUMNS + ["description"]))
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=columns):
        frame = batch.to_pandas()
        for row in frame.itertuples(index=False):
            meta = {c: getattr(row, c) for c in META_COLUMNS}
            meta["snippet"] = (row.description or "")[:SNIPPET_CHARS]
            yield job_text(row.title, row.description), meta


def build_index(jobs, settings=None):
    """Fit TF-IDF on an iterable of (text, meta) pairs. Returns (vectorizer, matrix, meta frame).

    The texts are consumed once, as a stream, so they never all sit in memory together."""
    metas = []

    def texts():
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
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, folder / "vectorizer.joblib")
    sparse.save_npz(folder / "jobs_matrix.npz", matrix, compressed=False)  # faster to load
    meta.to_parquet(folder / "jobs_meta.parquet", index=False)


def main():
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
    """The CV shares no words with the job vocabulary, so nothing can be scored."""


@dataclass
class Recommender:
    vectorizer: TfidfVectorizer
    matrix: sparse.csr_matrix      # jobs x words, rows of length 1
    jobs: pd.DataFrame             # same row order as matrix

    def __post_init__(self):
        self.terms = self.vectorizer.get_feature_names_out()
        self._company = self.jobs["company"].to_numpy()

    @classmethod
    def load(cls, folder=MODEL_DIR):
        folder = Path(folder)
        return cls(joblib.load(folder / "vectorizer.joblib"),
                   sparse.load_npz(folder / "jobs_matrix.npz").tocsr(),
                   pd.read_parquet(folder / "jobs_meta.parquet"))

    def vectorize(self, cv_text):
        vector = self.vectorizer.transform([model_text(cv_text)])
        if vector.nnz == 0:
            raise EmptyCVError("None of the CV's words appear in the job postings, so no job can be scored.")
        return vector

    def scores(self, vector):
        """Cosine similarity of the CV with every job (both sides have length 1)."""
        return (self.matrix @ vector.T).toarray().ravel()

    def shared_terms(self, vector, row, n=8):
        """The words that contribute most to one job's score: largest CV weight x job weight."""
        product = self.matrix[row].multiply(vector).tocsr()
        top = np.argsort(-product.data)[:n]
        return [self.terms[product.indices[i]] for i in top]

    def recommend(self, cv_text, k=10, max_per_company=2, countries=None, workplace_types=None,
                  n_terms=8):
        """Return the k best jobs for a CV as a DataFrame (rank, score, shared terms, job fields).

        max_per_company: at most this many jobs from one company (None = no limit).
        countries, workplace_types: keep only jobs with these values (None or empty = all)."""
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
