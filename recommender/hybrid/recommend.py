#!/usr/bin/env python3
"""Recommend jobs for one CV with the saved model (made by experiments.py, then improve.py).

    python -m recommender.hybrid.recommend path/to/cv.pdf  # or a .txt file
    python -m recommender.hybrid.recommend path/to/cv.txt -k 20
    python -m recommender.hybrid.recommend cv.pdf --country VN SG --workplace remote hybrid --employment internship

From code (for example the web app):

    from recommender.hybrid.recommend import load_model
    model = load_model()                  # 10-20 s and about 1.5 GB; load once, reuse for every CV
    table = model.recommend(cv_text, k=10, countries=["VN"])   # raises CVError for an unusable CV
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from recommender.hybrid.data import JOB_COLUMNS, MODELS, load_jobs
from recommender.hybrid.recommender import WEAK_SCORE, CVError, Recommender

MODEL_FILE = MODELS / "recommender.joblib"


def load_model(path=MODEL_FILE):
    model = Recommender.load(path)
    missing = [c for c in JOB_COLUMNS if c not in model.jobs]
    if missing:  # models saved before these columns were added to JOB_COLUMNS
        extra = load_jobs(["job_id"] + missing)
        assert (extra.job_id.to_numpy() == model.jobs.job_id.to_numpy()).all(), "job table changed since training"
        model.jobs = model.jobs.assign(**{c: extra[c].to_numpy() for c in missing})
    return model


def read_cv(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    return path.read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cv", help="CV file, .pdf or .txt")
    parser.add_argument("-k", type=int, default=10, help="number of jobs (default 10)")
    parser.add_argument("--country", nargs="+", help="country codes to keep, e.g. VN US")
    parser.add_argument("--workplace", nargs="+", help="remote, hybrid and/or onsite")
    parser.add_argument("--employment", nargs="+", help="full_time, part_time, internship, contract, temporary")
    args = parser.parse_args()
    try:
        table = load_model().recommend(read_cv(args.cv), args.k, args.country, args.workplace, args.employment)
    except CVError as e:
        sys.exit(f"Can't recommend for this CV: {e}")
    if table.empty:
        sys.exit("No job passes these filters.")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(table[["score", "title", "company_key", "family", "location_raw", "workplace_type",
                     "employment_type", "url"]].to_string(index=False))
    weak = int((table.score < WEAK_SCORE).sum())
    if weak:
        print(f"\nNote: {weak} of these jobs match the CV weakly (score below {WEAK_SCORE}).")


if __name__ == "__main__":
    main()
