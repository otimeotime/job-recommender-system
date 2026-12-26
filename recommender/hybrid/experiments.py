#!/usr/bin/env python3
"""Model experiments: each layer is added on the development CVs and kept only if it helps.
Settings are chosen on the development CVs only; the test CVs are only ever scored, never used to choose.
The chosen model is saved for the web app.

Steps
  1. Version 1: TF-IDF of the raw descriptions + cosine similarity, top 10 with at most 2 jobs per company
  2. Boilerplate lines removed, and the job title counted extra times (title_weight)
  3. Company cap: 1, 2, 3 or none
  4. LSA (TruncatedSVD) with 100, 200 or 300 components
  5. Job family classifier (logistic regression on description TF-IDF)
  6. Weighted sum of the three similarities, weights chosen by grid search

Writes data/models/experiments.json   every number below, for the report
       data/models/recommender.joblib the chosen model (load with Recommender.load)
       data/models/cache/*.npz        word counts, so a rerun skips the slow counting

    python -m recommender.hybrid.experiments  # about 30-40 minutes the first time
"""
import json
import time

import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from recommender.hybrid.data import MODELS, descriptions, load_cvs, load_jobs, split_cvs
from recommender.hybrid.evaluate import Judge
from recommender.hybrid.recommender import (Recommender, count_words, first_components, fit_family_classifier,
                                            fit_lsa, make_vectorizer, tfidf_matrix, top_k, training_rows)
from recommender.hybrid.text import strip_boilerplate

CACHE = MODELS / "cache"
VOCAB_SAMPLE = 60000  # jobs used to build the vocabulary; counts and IDF then use all jobs
TITLE_WEIGHTS = [0, 1, 2, 3, 5]
CAPS = [1, 2, 3, 10]
LSA_SIZES = [100, 200, 300]
GRID = ([{"tfidf": 1, "lsa": l, "family": f} for l in (0, 0.25, 0.5, 1, 2) for f in (0, 0.05, 0.1, 0.2, 0.3, 0.5)]
        + [{"tfidf": 0, "lsa": 1, "family": f} for f in (0, 0.1, 0.2, 0.3, 0.5, 1)])
STARTED = time.time()


def log(msg):
    print(f"[{(time.time() - STARTED) / 60:5.1f} min] {msg}", flush=True)


def run(rec, cvs, grid, cap=2, batch=100):
    """Top 10 jobs for every CV under each weight setting; the similarities are computed once per batch."""
    texts = cvs.text_title_hidden.tolist()
    names = {n for weights in grid for n, w in weights.items() if w}
    out = [[] for _ in grid]
    for s in range(0, len(texts), batch):
        sims = rec.similarities(rec.cv_parts(texts[s:s + batch]), names)
        for i, weights in enumerate(grid):
            out[i] += top_k(rec.combine(sims, weights), rec.companies, 10, cap, rec.postings)
    return out


def objective(scores):
    """What the development CVs are tuned for: both measures count, the stricter role measure as much."""
    return scores["family_p10"] + scores["role_p10"]


def vocabulary(texts_fn, n_jobs, seed=0):
    keep = set(np.random.default_rng(seed).choice(n_jobs, VOCAB_SAMPLE, replace=False).tolist())
    vectorizer = make_vectorizer()
    vectorizer.fit([t for i, t in enumerate(texts_fn()) if i in keep])
    return vectorizer


def cached(name, build):
    path = CACHE / f"{name}.npz"
    if path.exists():
        return sparse.load_npz(path).tocsr()
    matrix = build()
    CACHE.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(path, matrix, compressed=False)
    return matrix


def main():
    results = {}
    jobs = load_jobs()
    cvs = load_cvs()
    dev, test = split_cvs(cvs)
    judge = Judge(jobs)
    facts = {"dev": judge.prepare(dev), "test": judge.prepare(test)}
    sets = {"dev": dev, "test": test}
    results["data"] = {"jobs": len(jobs), "dev_cvs": len(dev), "test_cvs": len(test),
                       "dev_enhancv": int((dev.site == "enhancv").sum()), "test_enhancv": int((test.site == "enhancv").sum())}
    results["baselines"] = {s: {"random": judge.random_baseline(facts[s]), "majority": judge.majority_baseline(facts[s])}
                            for s in sets}
    log(f"data: {results['data']}")
    log(f"baselines: {results['baselines']}")

    def score(rec, name, grid=None, cap=2, on=("dev",)):
        grid = grid or [rec.weights]
        out = {}
        for s in on:
            recs = run(rec, sets[s], grid, cap)
            out[s] = [judge.score(r, facts[s]) for r in recs]
        for s in on:
            if len(grid) == 1:
                log(f"{name} [{s}] {out[s][0]}")
        return out

    # 1. Version 1: raw descriptions.
    log("counting words in the raw descriptions")
    vec_raw = vocabulary(descriptions, len(jobs))
    C_raw = cached("desc_raw", lambda: count_words(descriptions(), vec_raw))
    tfidf, X = tfidf_matrix(C_raw, None, 0)
    v1 = Recommender(jobs, vec_raw, tfidf, X)
    s = score(v1, "v1 tfidf raw", on=("dev", "test"))
    results["v1"] = {"dev": s["dev"][0], "test": s["test"][0], "vocabulary": len(vec_raw.vocabulary_)}
    del C_raw, X, v1, tfidf

    # 2. Boilerplate removed, title counted extra times.
    log("counting words in the descriptions without boilerplate")
    removed = {"lines": 0, "chars_before": 0, "chars_after": 0}

    def stripped(stats=None):
        for d in descriptions():
            s = strip_boilerplate(d)
            if stats is not None:
                stats["chars_before"] += len(d)
                stats["chars_after"] += len(s)
                stats["lines"] += d.count("\n") - s.count("\n")
            yield s

    vec = vocabulary(lambda: stripped(removed), len(jobs))
    results["boilerplate"] = removed | {"share_removed": round(1 - removed["chars_after"] / removed["chars_before"], 4)}
    log(f"boilerplate: {results['boilerplate']}")
    C_desc = cached("desc_stripped", lambda: count_words(stripped(), vec))
    C_title = cached("title", lambda: count_words(jobs.title, vec))
    results["title_weight"] = {}
    for w in TITLE_WEIGHTS:
        tfidf, X = tfidf_matrix(C_desc, C_title, w)
        results["title_weight"][w] = score(Recommender(jobs, vec, tfidf, X), f"tfidf stripped title_weight={w}")["dev"][0]
    best_w = max(TITLE_WEIGHTS, key=lambda w: objective(results["title_weight"][w]))
    tfidf, X = tfidf_matrix(C_desc, C_title, best_w)
    base = Recommender(jobs, vec, tfidf, X)
    s = score(base, f"tfidf stripped title_weight={best_w}", on=("test",))
    results["tfidf_best"] = {"title_weight": best_w, "dev": results["title_weight"][best_w], "test": s["test"][0]}

    # 3. Company cap (reported, not tuned: the cap is a choice about what users should see).
    results["company_cap"] = {}
    for cap, recs in zip(CAPS, [run(base, dev, [base.weights], cap)[0] for cap in CAPS]):
        companies = np.mean([len(set(base.companies[r])) for r in recs])
        results["company_cap"][cap] = judge.score(recs, facts["dev"]) | {"distinct_companies": round(float(companies), 2)}
        log(f"cap={cap} {results['company_cap'][cap]}")

    # 4. LSA. One 300-component SVD; smaller sizes use its first components.
    log("fitting LSA")
    components, L, variance = fit_lsa(X, max(LSA_SIZES))
    results["lsa"] = {"explained_variance": {k: round(float(variance[:k].sum()), 4) for k in LSA_SIZES}}
    for k in LSA_SIZES:
        rec = Recommender(jobs, vec, tfidf, X, *first_components(components, L, k), weights={"lsa": 1})
        results["lsa"][k] = score(rec, f"lsa k={k}")["dev"][0]
    best_k = max(LSA_SIZES, key=lambda k: objective(results["lsa"][k]))
    results["lsa"]["best"] = best_k
    lsa, L = first_components(components, L, best_k)

    # 5. Family classifier.
    log("training the family classifier")
    Xd = tfidf.transform(C_desc).astype(np.float32)
    del C_desc
    families = jobs.family.to_numpy()
    companies = jobs.company_key.to_numpy()
    rows = training_rows(families, companies)
    train, held = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(rows, groups=companies[rows]))
    results["classifier"] = {"training_jobs": len(rows)}
    for cw in (None, "balanced"):
        clf = fit_family_classifier(Xd, families, rows[train], class_weight=cw)
        pred = clf.predict(Xd[rows[held]])
        cv_pred = clf.predict(base.cv_parts(dev.text_title_hidden.tolist())["tfidf"])
        results["classifier"][str(cw)] = {
            "unseen_companies_accuracy": round(accuracy_score(families[rows[held]], pred), 4),
            "unseen_companies_macro_f1": round(f1_score(families[rows[held]], pred, average="macro"), 4),
            "dev_cv_accuracy": round(accuracy_score(dev.family, cv_pred), 4),
            "dev_cv_macro_f1": round(f1_score(dev.family, cv_pred, average="macro"), 4)}
        log(f"classifier class_weight={cw}: {results['classifier'][str(cw)]}")
    best_cw = max((None, "balanced"), key=lambda cw: results["classifier"][str(cw)]["dev_cv_macro_f1"])
    results["classifier"]["chosen_class_weight"] = str(best_cw)
    clf = fit_family_classifier(Xd, families, rows, class_weight=best_cw)
    P = clf.predict_proba(Xd).astype(np.float32)
    del Xd
    test_pred = clf.predict(base.cv_parts(test.text_title_hidden.tolist())["tfidf"])
    results["classifier"]["test_cv_accuracy"] = round(accuracy_score(test.family, test_pred), 4)
    results["classifier"]["test_cv_macro_f1"] = round(f1_score(test.family, test_pred, average="macro"), 4)

    # 6. Weighted sum, grid search on the development CVs.
    log(f"grid search over {len(GRID)} weight settings")
    full = Recommender(jobs, vec, tfidf, X, lsa, L, clf, P)
    grid_scores = score(full, "grid", GRID)["dev"]
    results["grid"] = [w | s for w, s in zip(GRID, grid_scores)]
    best = max(range(len(GRID)), key=lambda i: objective(grid_scores[i]))
    full.weights = {k: v for k, v in GRID[best].items() if v}
    results["final"] = {"weights": full.weights, "dev": grid_scores[best]}
    log(f"best weights {full.weights}: dev {grid_scores[best]}")

    # Final model on the test CVs, scored once.
    test_recs = run(full, test, [full.weights])[0]
    results["final"]["test"] = judge.score(test_recs, facts["test"])
    results["final"]["test_per_family"] = judge.per_family(test_recs, facts["test"])
    for name, w in (("lsa_only", {"lsa": 1}), ("tfidf_plus_lsa", {"tfidf": 1, "lsa": GRID[best]["lsa"] or 1})):
        results.setdefault("test_ablation", {})[name] = judge.score(run(full, test, [w])[0], facts["test"])
    log(f"final test {results['final']['test']}")

    results["examples"] = [{"cv_title": t, "cv_family": f,
                            "top5": [f"{j.title} | {j.company_key} | {j.family}" for j in full.recommend(x, 5).itertuples()]}
                           for t, f, x in test[test.site == "enhancv"].head(5)[["title", "family", "text_title_hidden"]].values]
    results["minutes"] = round((time.time() - STARTED) / 60, 1)
    (MODELS / "experiments.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    full.save(MODELS / "recommender.joblib")
    log("saved data/models/experiments.json and data/models/recommender.joblib")


if __name__ == "__main__":
    main()
