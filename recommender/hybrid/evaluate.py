"""The measures used to test the models against the labels of the CVs. Family P@10, role P@10,
nDCG@10, MRR, level match and skill cover are computed for each CV; bootstrap() and
paired_difference() add 95% intervals. The CV text given to a model never contains the target title.
"""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from recommender.hybrid.text import LEVELS, TOKEN_PATTERN, content_words, level


def skill_rule(skill):
    """Usage: Make a pattern that finds a skill as a whole word.
    Input: skill.
    Output: the pattern.
    """
    return re.compile(r"(?<![\w+#])" + re.escape(skill.strip()) + r"(?![\w+#])", re.I)


class Judge:
    """Compares recommended jobs with the labels of the CVs."""

    def __init__(self, jobs):
        """Usage: Prepare the labels and titles of all jobs.
        Input: jobs.
        Output: none.
        """
        self.family = jobs.family.to_numpy()  # family of each job, "" if not labelled
        labelled = self.family[self.family != ""]
        # family -> its share of the labelled jobs
        self.family_share = {f: n / len(labelled) for f, n in zip(*np.unique(labelled, return_counts=True))}
        # turns titles into words
        self.titles = CountVectorizer(token_pattern=TOKEN_PATTERN, stop_words="english", binary=True)
        self.T = self.titles.fit_transform(jobs.title).tocsc()  # words of each job title, one row per job
        self.levels = np.array([level(t) for t in jobs.title])  # seniority of each job title
        self.companies = jobs.company_key.to_numpy()  # company of each job

    def role_jobs(self, cv_title):
        """Usage: Find the jobs whose title has every word of the CV title.
        Input: cv_title.
        Output: their row numbers.
        """
        words = list(dict.fromkeys(content_words(cv_title)))
        vocab = self.titles.vocabulary_
        if not words or any(w not in vocab for w in words):
            return np.array([], dtype=int)
        hits = np.asarray(self.T[:, [vocab[w] for w in words]].sum(axis=1)).ravel()
        return np.flatnonzero(hits == len(words))

    def family_precision(self, picked, cv_family):
        """Usage: Compute the share of jobs in the family of the CV. Jobs without a family are not
        counted.
        Input: picked (job rows), cv_family.
        Output: the share, 0 to 1.
        """
        labels = self.family[picked]
        labels = labels[labels != ""]
        return float(np.mean(labels == cv_family)) if len(labels) else 0.0

    def prepare(self, cvs):
        """Usage: Collect the family and the matching jobs of each CV. Only Enhancv CVs have a
        target title.
        Input: cvs.
        Output: a dict of lists.
        """
        roles = [self.role_jobs(t) if s == "enhancv" else None for t, s in zip(cvs.title, cvs.site)]
        return {"family": cvs.family.to_numpy(), "roles": roles}

    def score(self, recommendations, facts):
        """Usage: Compute the mean family P@10 and role P@10.
        Input: recommendations (jobs per CV), facts (from prepare).
        Output: a dict.
        """
        fam = [self.family_precision(p, f) for p, f in zip(recommendations, facts["family"])]
        role = [np.isin(p, r).mean() for p, r in zip(recommendations, facts["roles"]) if r is not None]
        return {"family_p10": _mean(fam), "role_p10": _mean(role)}

    def per_family(self, recommendations, facts):
        """Usage: Compute family P@10 for each CV family.
        Input: recommendations, facts.
        Output: a dict of family -> results.
        """
        out = {}
        for f in np.unique(facts["family"]):
            rows = [p for p, g in zip(recommendations, facts["family"]) if g == f]
            out[f] = {"cvs": len(rows), "family_p10": round(float(np.mean([self.family_precision(p, f) for p in rows])), 4),
                      "random": round(self.family_share[f], 4)}
        return out

    def random_baseline(self, facts):
        """Usage: Compute the expected scores of 10 random jobs.
        Input: facts.
        Output: a dict.
        """
        n_jobs = len(self.family)
        fam = [self.family_share[f] for f in facts["family"]]
        role = [len(r) / n_jobs for r in facts["roles"] if r is not None]
        return {"family_p10": _mean(fam), "role_p10": _mean(role)}

    def majority_baseline(self, facts):
        """Usage: Compute the score of always recommending the most common CV family.
        Input: facts.
        Output: a dict.
        """
        values, counts = np.unique(facts["family"], return_counts=True)
        return {"family_p10": round(float(counts.max() / counts.sum()), 4), "field": str(values[counts.argmax()])}


    # Fuller measures for the final report.

    def details(self, recommendations, facts, job_text=None):
        """Usage: Compute every measure for each CV. For nDCG, a job of the right role counts 2 and
        a job of the right family counts 1.
        Input: recommendations, facts (from prepare_details), job_text (row -> description, only for
        skill cover).
        Output: a dict of measure -> values, NaN if a measure does not apply to a CV.
        """
        out = {k: [] for k in ("family_p10", "role_p10", "ndcg10", "mrr", "level_match", "skill_cover")}
        discount = 1 / np.log2(np.arange(2, 12))
        for i, picked in enumerate(recommendations):
            fam, roles = facts["family"][i], facts["roles"][i]
            family_hit = self.family[picked] == fam
            role_hit = np.isin(picked, roles) if roles is not None else np.zeros(len(picked), bool)
            gains = np.where(role_hit, 2, family_hit.astype(int))
            n_role = min(len(picked), len(roles)) if roles is not None else 0
            ideal = np.r_[np.full(n_role, 2), np.ones(len(picked) - n_role)]
            d = discount[:len(picked)]
            out["family_p10"].append(self.family_precision(picked, fam))
            out["role_p10"].append(role_hit.mean() if roles is not None else np.nan)
            out["ndcg10"].append(float((gains * d).sum() / (ideal * d).sum()))
            first = np.flatnonzero(family_hit)
            out["mrr"].append(1 / (first[0] + 1) if len(first) else 0.0)
            cv_level = facts["levels"][i]
            out["level_match"].append(np.mean(self.levels[picked] == cv_level) if cv_level else np.nan)
            skills = facts["skills"][i]
            if skills and job_text is not None:
                rules = [skill_rule(k) for k in skills]
                out["skill_cover"].append(np.mean([np.mean([bool(r.search(job_text[j])) for r in rules])
                                                   for j in picked]))
            else:
                out["skill_cover"].append(np.nan)
        return {k: np.array(v, dtype=float) for k, v in out.items()}

    def coverage(self, recommendations):
        """Usage: Measure how varied the recommendations are.
        Input: recommendations.
        Output: the share of all jobs that were recommended, and the companies per CV.
        """
        jobs = np.concatenate(recommendations)
        companies = [len(set(self.companies[p])) for p in recommendations]
        return {"jobs_recommended_share": round(len(np.unique(jobs)) / len(self.family), 4),
                "distinct_companies_per_cv": round(float(np.mean(companies)), 2)}

    def random_details(self, facts, sample_texts):
        """Usage: Compute the expected level match and skill cover of random jobs.
        Input: facts, sample_texts (descriptions of random jobs).
        Output: a dict.
        """
        level_share = {name: np.mean(self.levels == name) for name, _ in LEVELS}
        lv = [level_share[l] for l in facts["levels"] if l]
        sk = [np.mean([np.mean([bool(skill_rule(k).search(t)) for k in skills]) for t in sample_texts])
              for skills in facts["skills"] if skills]
        return {"level_match": _mean(lv), "skill_cover": _mean(sk)}


def prepare_details(judge, cvs):
    """Usage: Collect everything details() needs: prepare(), the seniority and the skills of each
    CV.
    Input: judge, cvs.
    Output: a dict of lists.
    """
    facts = judge.prepare(cvs)
    facts["levels"] = [level(t) if s == "enhancv" else "" for t, s in zip(cvs.title, cvs.site)]
    facts["skills"] = [[k for k in json.loads(x) if k.strip()] if x else [] for x in cvs.skills]
    return facts


def bootstrap(values, n=2000, seed=0):
    """Usage: Compute a mean and its 95% interval over the CVs.
    Input: values (one per CV, NaN is skipped), n (number of samples), seed.
    Output: a dict.
    """
    values = values[~np.isnan(values)]
    if not len(values):
        return {"mean": None, "low": None, "high": None, "cvs": 0}
    means = np.random.default_rng(seed).choice(values, (n, len(values))).mean(axis=1)
    return {"mean": round(float(values.mean()), 4), "low": round(float(np.percentile(means, 2.5)), 4),
            "high": round(float(np.percentile(means, 97.5)), 4), "cvs": int(len(values))}


def paired_difference(a, b, n=2000, seed=0):
    """Usage: Compare two systems on the same CVs.
    Input: a and b (values per CV), n (number of samples), seed.
    Output: a dict with the mean of a - b, its 95% interval and the p-value.
    """
    keep = ~(np.isnan(a) | np.isnan(b))
    diff = a[keep] - b[keep]
    means = np.random.default_rng(seed).choice(diff, (n, len(diff))).mean(axis=1)
    p = 2 * min(np.mean(means <= 0), np.mean(means >= 0))
    return {"difference": round(float(diff.mean()), 4), "low": round(float(np.percentile(means, 2.5)), 4),
            "high": round(float(np.percentile(means, 97.5)), 4), "p_value": round(float(min(p, 1.0)), 4)}


def _mean(values):
    """Usage: Compute a rounded mean.
    Input: values.
    Output: the mean, 0 if there are no values.
    """
    return round(float(np.mean(values)), 4) if len(values) else 0.0
