#!/usr/bin/env python3
"""Second round: directions beyond the original plan, tried on the development CVs.

  bm25   BM25 instead of, or next to, TF-IDF cosine
  prf    pseudo-relevance feedback (Rocchio): the CV vector moves toward the average of its 20 best jobs
  title  jobs whose titles look like the titles of the CV's best jobs (a guess at the CV's role)
  level  a penalty when the job's seniority is far from the CV's (estimated from its years of experience)

Starting from the round-one model (experiments.py), the feedback strength is chosen first, then each
weight is changed in turn, keeping a change only if it raises the development objective, for two rounds
(coordinate search). The test CVs are scored once, at the end. The objective adds a quarter of the level
match to the round-one objective (family P@10 + role P@10), so seniority counts but less than field and role.

Writes data/models/improve.json          every number, for the report
       data/models/recommender.joblib    the improved model (the round-one model is kept as recommender_round1.joblib)

    python -m recommender.hybrid.improve  # about 30 minutes; run python -m recommender.hybrid.experiments first
"""
import json
import shutil

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from recommender.hybrid.data import MODELS, load_cvs, split_cvs
from recommender.hybrid.evaluate import Judge, paired_difference, prepare_details
from recommender.hybrid.experiments import CACHE, log, run
from recommender.hybrid.recommend import MODEL_FILE, load_model
from recommender.hybrid.recommender import Recommender, bm25_matrix
from recommender.hybrid.text import LEVEL_RANK, cv_level, level

ROUND1_FILE = MODELS / "recommender_round1.joblib"

BETAS = [0.5, 1, 2, 4]
TRIES = {"tfidf": [0, 0.5, 1, 2], "bm25": [0, 0.25, 0.5, 1], "prf": [0, 0.5, 1, 2],
         "lsa": [0, 0.25, 0.5, 1], "family": [0, 0.2, 0.35, 0.5, 0.75, 1, 1.5],
         "title": [0, 0.05, 0.1, 0.2, 0.3, 0.5], "level": [0, 0.05, 0.1, 0.2, 0.4]}
ROUNDS = 2


def objective(s):
    return s["family_p10"] + s["role_p10"] + 0.25 * s["level_match"]


def main():
    round1 = json.loads((MODELS / "experiments.json").read_text(encoding="utf-8"))
    if not ROUND1_FILE.exists():  # first run: the saved model is the round-one model
        shutil.copy(MODEL_FILE, ROUND1_FILE)
    old = load_model(ROUND1_FILE)
    title_weight = round1["tfidf_best"]["title_weight"]
    log("building BM25, title and level parts")
    C_desc, C_title = sparse.load_npz(CACHE / "desc_stripped.npz"), sparse.load_npz(CACHE / "title.npz")
    B = bm25_matrix(C_desc + title_weight * C_title)
    del C_desc
    T = normalize(TfidfTransformer(sublinear_tf=True).fit_transform(C_title)).astype(np.float32)
    # A title with no seniority word ("Accountant") is usually a mid-level job. Leaving such jobs out of the
    # penalty instead pushed every job that does state a level below them, and lowered the level match.
    job_levels = np.array([LEVEL_RANK[level(t) or "mid"] for t in old.jobs.title])
    rec = Recommender(old.jobs, old.vectorizer, old.tfidf, old.X, old.lsa, old.L, old.classifier, old.P,
                      dict(old.weights), old.company_cap, B, T, job_levels)

    dev, test = split_cvs(load_cvs())
    judge = Judge(rec.jobs)
    facts = {"dev": prepare_details(judge, dev), "test": prepare_details(judge, test)}
    sets = {"dev": dev, "test": test}

    def evaluate(grid, on="dev"):
        out = []
        for recs in run(rec, sets[on], grid):
            d = judge.details(recs, facts[on])
            out.append({m: round(float(np.nanmean(d[m])), 4) for m in ("family_p10", "role_p10", "level_match", "ndcg10")})
        return out

    results = {"round1_weights": dict(old.weights)}
    # How well the CV level is guessed, on development CVs whose title states a level.
    guessed = [cv_level(t) for t in dev.text_title_hidden]
    pairs = [(g, t) for g, t in zip(guessed, facts["dev"]["levels"]) if t]
    close = [abs(LEVEL_RANK[g] - LEVEL_RANK[t]) <= 1 for g, t in pairs if g]
    results["cv_level"] = {"dev_cvs_with_level_in_title": len(pairs), "guessed": len(close),
                           "within_one_step": round(float(np.mean(close)), 4) if close else None,
                           "dev_cvs_guessed_overall": sum(1 for g in guessed if g)}
    log(f"cv level guess: {results['cv_level']}")

    log("each part alone")
    alone = ["tfidf", "bm25", "prf", "title"]
    results["alone"] = dict(zip(alone, evaluate([{n: 1} for n in alone])))
    log(f"alone: {results['alone']}")

    log("feedback strength")
    results["prf_beta"] = {}
    for beta in BETAS:
        rec.prf_beta = beta
        results["prf_beta"][beta] = evaluate([{"prf": 1}])[0]
        log(f"prf beta={beta}: {results['prf_beta'][beta]}")
    rec.prf_beta = max(BETAS, key=lambda b: objective(results["prf_beta"][b]))

    best_w = dict(old.weights)
    best_s = evaluate([best_w])[0]
    results["start"] = {"weights": dict(best_w), "dev": best_s}
    log(f"start {best_w}: {best_s}")
    results["search"] = []
    for r in range(ROUNDS):
        for name, values in TRIES.items():
            tried, changed = {}, False
            while values:
                grid = [w for w in (best_w | {name: v} for v in values) if any(w.values())]
                scores = evaluate(grid)
                tried |= {str(w[name]): s for w, s in zip(grid, scores)}
                i = max(range(len(grid)), key=lambda i: objective(scores[i]))
                if objective(scores[i]) > objective(best_s) + 1e-4:
                    best_w, best_s, changed = grid[i], scores[i], True
                # The best weight is the largest tried: try larger ones too.
                top = max(values)
                values = [top * 1.5, top * 2, top * 3] if changed and best_w[name] == top else []
            results["search"].append({"round": r + 1, "part": name, "tried": tried,
                                      "kept": best_w.get(name, 0), "changed": changed})
            log(f"round {r + 1} {name}: kept {best_w.get(name, 0)} -> {best_s}")
    best_w = {k: v for k, v in best_w.items() if v}
    results["final"] = {"weights": best_w, "prf_beta": rec.prf_beta, "dev": best_s}

    # Test CVs, scored once: round-one model against the improved model.
    log("test")
    recs_old, recs_new = run(rec, test, [dict(old.weights), best_w])
    d_old, d_new = judge.details(recs_old, facts["test"]), judge.details(recs_new, facts["test"])
    summary = lambda d: {m: round(float(np.nanmean(v)), 4) for m, v in d.items() if m != "skill_cover"}
    results["test"] = {"round1": summary(d_old), "improved": summary(d_new),
                       "improved_minus_round1": {m: paired_difference(d_new[m], d_old[m])
                                                 for m in ("family_p10", "role_p10", "ndcg10", "mrr", "level_match")}}
    log(f"test round1 {results['test']['round1']}")
    log(f"test improved {results['test']['improved']}")
    (MODELS / "improve.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")

    # Keep only the parts the chosen weights use, so the saved model is no bigger than it needs to be.
    rec.weights = best_w
    if "bm25" not in best_w:
        rec.B = None
    if "title" not in best_w:
        rec.T = None
    if "level" not in best_w:
        rec.job_levels = None
    if "lsa" not in best_w:
        rec.lsa = rec.L = None
    if "family" not in best_w:
        rec.classifier = rec.P = None
    rec.save(MODEL_FILE)
    log("saved data/models/improve.json and data/models/recommender.joblib")


if __name__ == "__main__":
    main()
