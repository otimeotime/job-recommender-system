#!/usr/bin/env python3
"""Hand rating of recommendations: the evaluation that checks real fit, not just the field label.

1. Make a sheet: for a few test CVs, the top 10 jobs of two systems (TF-IDF alone and the final model)
   are pooled, shuffled and shown without saying which system found them, so the rater is not biased.

       python -m recommender.hybrid.rating_sheet make --cvs 10

   Writes data/models/rating/sheet.csv (open in Excel) and key.csv (which system ranked which job; don't open
   it while rating). Each CV has at most 20 jobs, usually fewer because the systems overlap.

2. Rate: fill the `rating` column for every row. 0 = not relevant, 1 = partly relevant (right field,
   wrong level or specialty), 2 = a good fit someone with this CV could apply to. A second person can fill
   `rating_2` on some or all rows without looking at `rating`.

3. Score:

       python -m recommender.hybrid.rating_sheet score

   Prints P@10 (rating 1 or 2), strict P@10 (rating 2), nDCG@10 per system, the paired difference between
   the two systems, and agreement between the raters (weighted Cohen's kappa) if `rating_2` is filled.

The sheets hold CV text, so they stay under data/, which is not in git.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from recommender.hybrid.data import MODELS, job_descriptions, load_cvs, split_cvs
from recommender.hybrid.experiments import run
from recommender.hybrid.recommend import load_model
from recommender.hybrid.text import strip_boilerplate

FOLDER = MODELS / "rating"
SYSTEMS = {"A": {"tfidf": 1}}  # "B" is the final model, added from the saved weights


def make(n_cvs, seed=0):
    model = load_model()
    _, test = split_cvs(load_cvs())
    # One CV per field first, so the sample is not almost all Software & IT.
    chosen = test.sample(frac=1, random_state=seed).drop_duplicates("family").head(n_cvs)
    systems = SYSTEMS | {"B": model.weights}
    recs = dict(zip(systems, run(model, chosen, list(systems.values()))))
    key = pd.DataFrame([{"cv_id": cv, "job_row": int(j), "system": s, "rank": rank + 1}
                        for s, lists in recs.items() for cv, picked in zip(chosen.cv_id, lists)
                        for rank, j in enumerate(picked)])
    pairs = key[["cv_id", "job_row"]].drop_duplicates().sample(frac=1, random_state=seed)
    pairs = pairs.sort_values("cv_id", kind="stable")
    text = job_descriptions(pairs.job_row)
    jobs, cvs = model.jobs, chosen.set_index("cv_id")
    sheet = pd.DataFrame({
        "cv_id": pairs.cv_id.to_numpy(),
        "cv_title": [cvs.title[c] for c in pairs.cv_id],
        "cv_text": [cvs.text[c][:1500] for c in pairs.cv_id],
        "job_row": pairs.job_row.to_numpy(),
        "job_title": jobs.title.to_numpy()[pairs.job_row],
        "company": jobs.company_key.to_numpy()[pairs.job_row],
        "location": jobs.location_raw.to_numpy()[pairs.job_row],
        "job_text": [strip_boilerplate(text[j])[:1200] for j in pairs.job_row],
        "url": jobs.url.to_numpy()[pairs.job_row],
        "rating": "", "rating_2": ""})
    FOLDER.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(FOLDER / "sheet.csv", index=False, encoding="utf-8-sig")
    key.to_csv(FOLDER / "key.csv", index=False)
    print(f"{len(sheet)} rows for {len(chosen)} CVs in {FOLDER / 'sheet.csv'}")


def score():
    sheet = pd.read_csv(FOLDER / "sheet.csv", encoding="utf-8-sig")
    key = pd.read_csv(FOLDER / "key.csv")
    rated = sheet[pd.to_numeric(sheet.rating, errors="coerce").notna()].copy()
    rated["rating"] = rated.rating.astype(int)
    print(f"{len(rated)} of {len(sheet)} rows rated")
    merged = key.merge(rated[["cv_id", "job_row", "rating"]], on=["cv_id", "job_row"])
    per_cv = {}
    for (system, cv), g in merged.groupby(["system", "cv_id"]):
        g = g.sort_values("rank")
        best = np.sort(rated.rating[rated.cv_id == cv].to_numpy())[::-1][:len(g)]
        d = 1 / np.log2(np.arange(2, len(g) + 2))
        ideal = (best * d).sum()
        per_cv.setdefault(system, {})[cv] = {
            "p10": (g.rating >= 1).mean(), "strict_p10": (g.rating == 2).mean(),
            "ndcg10": (g.rating.to_numpy() * d).sum() / ideal if ideal else 0.0}
    for system, rows in per_cv.items():
        table = pd.DataFrame(rows).T
        print(f"system {system} ({len(table)} CVs): " + ", ".join(f"{c} {table[c].mean():.3f}" for c in table))
    if {"A", "B"} <= per_cv.keys():
        common = sorted(per_cv["A"].keys() & per_cv["B"].keys())
        for m in ("p10", "strict_p10", "ndcg10"):
            diff = np.array([per_cv["B"][c][m] - per_cv["A"][c][m] for c in common])
            print(f"B - A {m}: {diff.mean():+.3f} over {len(common)} CVs ({(diff > 0).sum()} better, {(diff < 0).sum()} worse)")
    both = sheet[pd.to_numeric(sheet.rating, errors="coerce").notna() & pd.to_numeric(sheet.rating_2, errors="coerce").notna()]
    if len(both):
        kappa = cohen_kappa_score(both.rating.astype(int), both.rating_2.astype(int), weights="linear")
        print(f"rater agreement on {len(both)} rows: weighted kappa {kappa:.3f} (above 0.6 is good)")


def main():
    parser = argparse.ArgumentParser(description="Hand rating of recommendations")
    parser.add_argument("step", choices=["make", "score"])
    parser.add_argument("--cvs", type=int, default=10)
    args = parser.parse_args()
    make(args.cvs) if args.step == "make" else score()


if __name__ == "__main__":
    main()
