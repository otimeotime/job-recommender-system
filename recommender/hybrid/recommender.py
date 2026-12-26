"""The word model: it scores every job for a CV with a weighted sum of similarities, and returns the
best jobs with a limit per company. The similarities are tfidf, bm25, lsa (related words), family
(same field), prf (words of the best jobs), title and level (seniority). It learns only from our own
job data.
"""
import sys
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from recommender.hybrid.text import LEVEL_RANK, TOKEN_PATTERN, clean_cv, content_words, cv_level

POOL = 300  # candidates sorted per CV before the company cap is applied
# Below this score a job matches the CV weakly. With the saved weights and no filter, the 10th job of 99% of
# development CVs scores higher; filters that leave few jobs in the CV's field give scores well below it.
WEAK_SCORE = 1.0


class CVError(ValueError):
    """Error raised for a CV that is empty, too short or not in English."""


def make_vectorizer(min_df=3):
    """Usage: Make the word counter.
    Input: min_df (a word must be in at least this many jobs).
    Output: a CountVectorizer.
    """
    # max_df drops words found in over half of all jobs ("experience", "team", "work").
    return CountVectorizer(token_pattern=TOKEN_PATTERN, stop_words="english", min_df=min_df, max_df=0.5,
                           dtype=np.float32)


def count_words(texts, vectorizer, batch_size=20000):
    """Usage: Count the words of many texts in batches, to save memory.
    Input: texts, vectorizer, batch_size.
    Output: a matrix with one row per text.
    """
    blocks, batch = [], []
    for text in texts:
        batch.append(text)
        if len(batch) == batch_size:
            blocks.append(vectorizer.transform(batch))
            batch = []
    if batch:
        blocks.append(vectorizer.transform(batch))
    return sparse.vstack(blocks, format="csr")


def tfidf_matrix(desc_counts, title_counts, title_weight):
    """Usage: Compute the TF-IDF values of all jobs.
    Input: desc_counts and title_counts (word counts), title_weight (extra times the title is
    counted).
    Output: (fitted TfidfTransformer, matrix).
    """
    counts = desc_counts + title_weight * title_counts if title_weight else desc_counts
    tfidf = TfidfTransformer(sublinear_tf=True)
    return tfidf, tfidf.fit_transform(counts).astype(np.float32)


def fit_lsa(X, n_components=300, seed=0):
    """Usage: Find groups of related words with LSA.
    Input: X (TF-IDF matrix), n_components, seed.
    Output: (components, job vectors, share of variance), most important first.
    """
    svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=seed)
    L = svd.fit_transform(X)
    return svd.components_.astype(np.float32), L.astype(np.float32), svd.explained_variance_ratio_


def first_components(components, L, k):
    """Usage: Make a smaller LSA from the first components.
    Input: components, L (job vectors), k (number to keep).
    Output: (components, job vectors of length 1).
    """
    return components[:k], normalize(L[:, :k]).astype(np.float32)


def training_rows(families, companies, per_company=200, seed=0):
    """Usage: Choose the labelled jobs that train the family classifier, with a limit per company.
    Input: families, companies, per_company, seed.
    Output: row numbers.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(families))
    seen, rows = {}, []
    for i in order:
        if families[i] and seen.get(companies[i], 0) < per_company:
            seen[companies[i]] = seen.get(companies[i], 0) + 1
            rows.append(i)
    return np.sort(np.array(rows))


def fit_family_classifier(Xd, families, rows, C=4.0, class_weight=None):
    """Usage: Train a classifier that finds the job family from the description. The title is left
    out, because the labels were made from it.
    Input: Xd (TF-IDF of descriptions), families, rows (jobs to train on), C and class_weight
    (settings).
    Output: the classifier.
    """
    clf = LogisticRegression(C=C, max_iter=300, class_weight=class_weight)
    clf.fit(Xd[rows], families[rows])
    return clf


def top_k(scores, companies, k=10, cap=2, postings=None):
    """Usage: Pick the best jobs of each CV.
    Input: scores (one row per CV), companies, k (number of jobs), cap (jobs per company), postings
    (company and title number, so the same job in two cities is shown once).
    Output: a list of job rows per CV.
    """
    pool = min(POOL, scores.shape[1] - 1)
    candidates = np.argpartition(-scores, pool, axis=1)[:, :pool]
    results = []
    for row, cand in zip(scores, candidates):
        cand = cand[np.argsort(-row[cand], kind="stable")]
        picked = _capped(cand, companies, k, cap, postings)
        if len(picked) < k:  # one company filled the whole pool: fall back to a full sort
            picked = _capped(np.argsort(-row, kind="stable"), companies, k, cap, postings)
        results.append(np.array(picked, dtype=int))
    return results


def _capped(order, companies, k, cap, postings=None):
    """Usage: Go down a ranking and keep the jobs that respect the limits.
    Input: order (job rows, best first), companies, k, cap, postings.
    Output: a list of job rows.
    """
    picked, seen, shown = [], {}, set()
    for j in order:
        c = companies[j]
        if seen.get(c, 0) < cap and (postings is None or postings[j] not in shown):
            seen[c] = seen.get(c, 0) + 1
            picked.append(j)
            if postings is not None:
                shown.add(postings[j])
            if len(picked) == k:
                break
    return picked


def bm25_matrix(counts, k1=1.2, b=0.75):
    """Usage: Compute the BM25 value of every word in every job.
    Input: counts (word counts), k1 and b (BM25 settings).
    Output: a matrix.
    """
    counts = counts.tocsr().astype(np.float32)
    n = counts.shape[0]
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    length = np.asarray(counts.sum(axis=1)).ravel()
    norm = k1 * (1 - b + b * length / length.mean())
    tf = counts.data
    rows = np.repeat(np.arange(n), np.diff(counts.indptr))
    data = idf[counts.indices] * tf * (k1 + 1) / (tf + norm[rows])
    return sparse.csr_matrix((data.astype(np.float32), counts.indices, counts.indptr), shape=counts.shape)


def _dot(q, M):
    """Usage: Multiply CVs with jobs. The order of the product avoids converting the large job
    matrix.
    Input: q (CV matrix), M (job matrix).
    Output: an array with one row per CV.
    """
    return (M @ q.T.tocsr()).T.toarray()


def _row_means(M, rows):
    """Usage: Average some rows of a matrix for each CV.
    Input: M (job matrix), rows (job rows per CV).
    Output: a matrix with one row per CV.
    """
    n, k = rows.shape
    pick = sparse.csr_matrix((np.full(n * k, 1 / k, np.float32), rows.ravel(), np.arange(0, n * k + 1, k)),
                             shape=(n, M.shape[0]))
    return pick @ M


def _keep_largest(M, n):
    """Usage: Keep the largest values of each row.
    Input: M (matrix), n (values per row).
    Output: a matrix.
    """
    M = M.tocsr()
    rows = []
    for i in range(M.shape[0]):
        start, end = M.indptr[i], M.indptr[i + 1]
        data, cols = M.data[start:end], M.indices[start:end]
        if len(data) > n:
            keep = np.argpartition(-data, n)[:n]
            data, cols = data[keep], cols[keep]
        rows.append(sparse.csr_matrix((data, cols, [0, len(cols)]), shape=(1, M.shape[1])))
    return sparse.vstack(rows, format="csr")


@dataclass
class Recommender:
    """The word model with its data and weights."""

    jobs: pd.DataFrame                        # what is shown for each job (no descriptions)
    vectorizer: CountVectorizer  # counts the words of a text
    tfidf: TfidfTransformer  # turns word counts into TF-IDF values
    X: sparse.csr_matrix                      # jobs x words, TF-IDF, rows of length 1
    lsa: np.ndarray | None = None             # LSA components x words
    L: np.ndarray | None = None               # jobs x LSA components, rows of length 1
    classifier: LogisticRegression | None = None  # finds the job family from a text
    P: np.ndarray | None = None               # jobs x families, classifier probabilities
    weights: dict = field(default_factory=lambda: {"tfidf": 1.0})  # similarity -> its weight in the sum
    company_cap: int = 2  # most jobs shown per company
    # Second-round parts (improve.py). Plain defaults, so models saved before them still load.
    B: sparse.csr_matrix | None = None        # jobs x words, BM25 weights
    T: sparse.csr_matrix | None = None        # jobs x words, TF-IDF of the title only, rows of length 1
    job_levels: np.ndarray | None = None      # seniority rank of each job title (no level word = mid)
    prf_docs: int = 20                        # best jobs used for feedback
    prf_terms: int = 300                      # words kept from their average
    prf_beta: float = 1.0                     # how far the CV vector moves toward them
    # Checks on the CV before recommending. Every CV in the data has at least 60 known words and a known
    # share of at least 0.79; a CV in Vietnamese has about 0.05.
    min_words: int = 15                       # words the vocabulary knows
    min_english: float = 0.5                  # share of the CV's words the vocabulary knows

    def __post_init__(self):
        """Usage: Number the companies, and the pairs of company and title.
        Input: none.
        Output: none.
        """
        self.companies = pd.factorize(self.jobs.company_key)[0]  # company number of each job
        # company and title number of each job
        self.postings = pd.factorize(self.jobs.company_key + "|" + self.jobs.title.str.lower().str.strip())[0]

    def known_words(self, text):
        """Usage: Count the words of a CV, and those the model knows.
        Input: text.
        Output: (known words, all words).
        """
        words = content_words(clean_cv(text))
        return sum(w in self.vectorizer.vocabulary_ for w in words), len(words)

    def cv_problem(self, text):
        """Usage: Check if a CV can be used. Mostly unknown words mean it is probably not in
        English.
        Input: text.
        Output: the problem, or "" if there is none.
        """
        known, total = self.known_words(text)
        if total and known / total < self.min_english:
            return (f"Only {known} of the CV's {total} words are known to the model. "
                    "Is it in English? The model only works with English CVs.")
        if known < self.min_words:
            return (f"The CV is too short: {known} usable words, at least {self.min_words} are needed. "
                    "Add your experience, skills and education.")
        return ""

    def allowed(self, countries=None, workplaces=None, employment=None):
        """Usage: Find the jobs that pass the filters. A job without a value does not pass.
        Input: countries, workplaces, employment (values to keep, None = all).
        Output: True or False per job, or None without filters.
        """
        keep = None
        for column, values in (("country", countries), ("workplace_type", workplaces),
                               ("employment_type", employment)):
            if values:
                passes = self.jobs[column].isin(values).to_numpy()
                keep = passes if keep is None else keep & passes
        return keep

    def cv_parts(self, texts):
        """Usage: Compute the CV side of each similarity.
        Input: texts.
        Output: a dict of part -> values.
        """
        texts = [clean_cv(t) for t in texts]
        counts = self.vectorizer.transform(texts)
        q = self.tfidf.transform(counts).astype(np.float32)
        parts = {"tfidf": q, "counts": counts}
        if self.lsa is not None:
            parts["lsa"] = normalize(np.asarray(q @ self.lsa.T)).astype(np.float32)
        if self.classifier is not None:
            parts["family"] = self.classifier.predict_proba(q).astype(np.float32)
        if self.job_levels is not None:
            parts["level"] = np.array([LEVEL_RANK.get(cv_level(t), -1) for t in texts])
        return parts

    def available(self):
        """Usage: List the similarities this model can compute.
        Input: none.
        Output: a list of names.
        """
        names = ["tfidf"] + [n for n, m in (("lsa", self.L), ("family", self.P), ("bm25", self.B)) if m is not None]
        if self.prf_beta:
            names.append("prf")
        if self.T is not None:
            names.append("title")
        if self.job_levels is not None:
            names.append("level")
        return names

    def similarities(self, parts, names=None):
        """Usage: Compute each similarity between CVs and jobs.
        Input: parts (from cv_parts), names (default those with a weight).
        Output: name -> array with one row per CV.
        """
        names = set(names or [n for n, w in self.weights.items() if w])
        q = parts["tfidf"]
        out = {"tfidf": _dot(q, self.X)}
        if "lsa" in names:
            out["lsa"] = parts["lsa"] @ self.L.T
        if "family" in names:
            out["family"] = parts["family"] @ self.P.T
        if "bm25" in names:
            s = _dot(parts["counts"].log1p(), self.B)
            out["bm25"] = s / s.max(axis=1, keepdims=True).clip(1e-9)  # 1 for the best job, like a cosine
        if names & {"prf", "title"}:
            best = np.argpartition(-out["tfidf"], self.prf_docs, axis=1)[:, :self.prf_docs]
            if "prf" in names:
                centroid = _keep_largest(_row_means(self.X, best), self.prf_terms)
                out["prf"] = _dot(normalize(q + self.prf_beta * centroid), self.X)
            if "title" in names:
                titles = normalize(_keep_largest(_row_means(self.T, best), self.prf_terms))
                out["title"] = _dot(titles, self.T)
        if "level" in names:
            cv, job = parts["level"][:, None], self.job_levels[None, :]
            known = (cv >= 0) & (job >= 0)
            out["level"] = np.where(known, -np.abs(cv - job) / 5, 0).astype(np.float32)
        return out

    def combine(self, sims, weights=None):
        """Usage: Add the similarities with their weights.
        Input: sims (from similarities), weights (default the model's).
        Output: an array of scores.
        """
        weights = weights or self.weights
        return sum(w * sims[name] for name, w in weights.items() if w)

    def recommend(self, text, k=10, countries=None, workplaces=None, employment=None):
        """Usage: Find the best jobs for one CV.
        Input: text, k (number of jobs), countries, workplaces, employment (values to keep, None =
        all).
        Output: a table with the score and each similarity, best first; raises CVError if the CV
        cannot be used.
        """
        problem = self.cv_problem(text)
        if problem:
            raise CVError(problem)
        sims = self.similarities(self.cv_parts([text]))
        scores = self.combine(sims)
        keep = self.allowed(countries, workplaces, employment)
        if keep is not None:
            scores = np.where(keep, scores, -np.inf)
        best = top_k(scores, self.companies, k, self.company_cap, self.postings)[0]
        best = best[np.isfinite(scores[0, best])]
        table = self.jobs.iloc[best].reset_index(drop=True)
        table.insert(0, "score", scores[0, best].round(4))
        for name, w in self.weights.items():
            if w:
                table[f"sim_{name}"] = sims[name][0, best].round(4)
        return table

    def save(self, path):
        """Usage: Save the model to one file.
        Input: path.
        Output: none.
        """
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        """Usage: Load a saved model.
        Input: path.
        Output: a Recommender.
        """
        # Files saved before this code moved from model/ to recommender/hybrid/ name the class
        # model.recommender.Recommender, so that name points here while the file is read.
        added = [name for name in ("model", "model.recommender") if name not in sys.modules]
        sys.modules.update({name: sys.modules[__name__] for name in added})
        try:
            model = joblib.load(path)
        finally:
            for name in added:
                del sys.modules[name]
        model.__post_init__()  # models saved before `postings` existed lack it
        return model
