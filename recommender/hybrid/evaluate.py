"""Checking recommendations against the CV labels.

Two automatic measures, both averaged over CVs:

  family P@10  share of the top 10 jobs in the same field as the CV (the planned measure). Jobs with
               no family label count neither as a match nor as a miss.
  role P@10    share of the top 10 jobs whose title contains every word of the CV's target title
               ("QA Analyst" -> jobs titled "Senior QA Analyst", "QA Analyst II"). Stricter than the
               family; only for Enhancv CVs, whose title is the role the CV was written for.

Both are compared with what 10 random jobs would score. The CV text given to the model is
text_title_hidden, so the model cannot read the target title (step C5).

Fuller measures, used for the final report (Judge.details, see report.py):

  nDCG@10      graded relevance: 2 = right role, 1 = right field only, 0 = neither; rewards putting
               the best jobs first, not just having them somewhere in the 10
  MRR          1 / rank of the first job in the right field (1.0 = the very first job is right)
  level match  share of the top 10 at the CV's seniority (intern, junior, senior, lead, executive),
               for CVs whose title states one ("Senior Accountant", "Marketing Director")
  skill cover  share of the CV's listed skills (Enhancv) that the recommended job descriptions mention
  coverage     share of all jobs recommended to at least one CV, and distinct companies per top 10

Every mean comes with a 95% bootstrap interval over CVs, and two models are compared with a paired
bootstrap on the same CVs (report.py).
"""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from recommender.hybrid.text import LEVELS, TOKEN_PATTERN, content_words, level


def skill_rule(skill):
    return re.compile(r"(?<![\w+#])" + re.escape(skill.strip()) + r"(?![\w+#])", re.I)


class Judge:
    def __init__(self, jobs):
        self.family = jobs.family.to_numpy()
        labelled = self.family[self.family != ""]
        self.family_share = {f: n / len(labelled) for f, n in zip(*np.unique(labelled, return_counts=True))}
        self.titles = CountVectorizer(token_pattern=TOKEN_PATTERN, stop_words="english", binary=True)
        self.T = self.titles.fit_transform(jobs.title).tocsc()
        self.levels = np.array([level(t) for t in jobs.title])
        self.companies = jobs.company_key.to_numpy()

    def role_jobs(self, cv_title):
        """Indices of the jobs whose title contains every word of the CV title (empty if a word never appears)."""
        words = list(dict.fromkeys(content_words(cv_title)))
        vocab = self.titles.vocabulary_
        if not words or any(w not in vocab for w in words):
            return np.array([], dtype=int)
        hits = np.asarray(self.T[:, [vocab[w] for w in words]].sum(axis=1)).ravel()
        return np.flatnonzero(hits == len(words))

    def family_precision(self, picked, cv_family):
        labels = self.family[picked]
        labels = labels[labels != ""]
        return float(np.mean(labels == cv_family)) if len(labels) else 0.0

    def prepare(self, cvs):
        """Per-CV facts the measures need, computed once per CV set."""
        roles = [self.role_jobs(t) if s == "enhancv" else None for t, s in zip(cvs.title, cvs.site)]
        return {"family": cvs.family.to_numpy(), "roles": roles}

    def score(self, recommendations, facts):
        fam = [self.family_precision(p, f) for p, f in zip(recommendations, facts["family"])]
        role = [np.isin(p, r).mean() for p, r in zip(recommendations, facts["roles"]) if r is not None]
        return {"family_p10": _mean(fam), "role_p10": _mean(role)}

    def per_family(self, recommendations, facts):
        out = {}
        for f in np.unique(facts["family"]):
            rows = [p for p, g in zip(recommendations, facts["family"]) if g == f]
            out[f] = {"cvs": len(rows), "family_p10": round(float(np.mean([self.family_precision(p, f) for p in rows])), 4),
                      "random": round(self.family_share[f], 4)}
        return out

    def random_baseline(self, facts):
        """Expected scores of 10 random jobs, worked out exactly rather than sampled."""
        n_jobs = len(self.family)
        fam = [self.family_share[f] for f in facts["family"]]
        role = [len(r) / n_jobs for r in facts["roles"] if r is not None]
        return {"family_p10": _mean(fam), "role_p10": _mean(role)}

    def majority_baseline(self, facts):
        """Always recommending the most common CV field: family P@10 is that field's share of CVs."""
        values, counts = np.unique(facts["family"], return_counts=True)
        return {"family_p10": round(float(counts.max() / counts.sum()), 4), "field": str(values[counts.argmax()])}


    # Fuller measures for the final report.

    def details(self, recommendations, facts, job_text=None):
        """Per-CV values of every measure (NaN where a measure does not apply to that CV).
        job_text maps a job index to its description; it is needed for skill cover only."""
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
        jobs = np.concatenate(recommendations)
        companies = [len(set(self.companies[p])) for p in recommendations]
        return {"jobs_recommended_share": round(len(np.unique(jobs)) / len(self.family), 4),
                "distinct_companies_per_cv": round(float(np.mean(companies)), 2)}

    def random_details(self, facts, sample_texts):
        """Expected level match and skill cover of random jobs (the other measures: random_baseline)."""
        level_share = {name: np.mean(self.levels == name) for name, _ in LEVELS}
        lv = [level_share[l] for l in facts["levels"] if l]
        sk = [np.mean([np.mean([bool(skill_rule(k).search(t)) for k in skills]) for t in sample_texts])
              for skills in facts["skills"] if skills]
        return {"level_match": _mean(lv), "skill_cover": _mean(sk)}


def prepare_details(judge, cvs):
    """judge.prepare() plus the CV level and skills that the fuller measures need."""
    facts = judge.prepare(cvs)
    facts["levels"] = [level(t) if s == "enhancv" else "" for t, s in zip(cvs.title, cvs.site)]
    facts["skills"] = [[k for k in json.loads(x) if k.strip()] if x else [] for x in cvs.skills]
    return facts


def bootstrap(values, n=2000, seed=0):
    """Mean and 95% interval over CVs, ignoring NaN."""
    values = values[~np.isnan(values)]
    if not len(values):
        return {"mean": None, "low": None, "high": None, "cvs": 0}
    means = np.random.default_rng(seed).choice(values, (n, len(values))).mean(axis=1)
    return {"mean": round(float(values.mean()), 4), "low": round(float(np.percentile(means, 2.5)), 4),
            "high": round(float(np.percentile(means, 97.5)), 4), "cvs": int(len(values))}


def paired_difference(a, b, n=2000, seed=0):
    """Mean of a - b over the same CVs, its 95% interval, and a two-sided bootstrap p-value."""
    keep = ~(np.isnan(a) | np.isnan(b))
    diff = a[keep] - b[keep]
    means = np.random.default_rng(seed).choice(diff, (n, len(diff))).mean(axis=1)
    p = 2 * min(np.mean(means <= 0), np.mean(means >= 0))
    return {"difference": round(float(diff.mean()), 4), "low": round(float(np.percentile(means, 2.5)), 4),
            "high": round(float(np.percentile(means, 97.5)), 4), "p_value": round(float(min(p, 1.0)), 4)}


def _mean(values):
    return round(float(np.mean(values)), 4) if len(values) else 0.0
