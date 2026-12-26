#!/usr/bin/env python3
"""Recommend jobs for one CV with the saved word model.
Run it with `python -m recommender.hybrid.recommend my_cv.pdf`; -k, --country, --workplace and
--employment are optional. From code, call load_model() once and then model.recommend(text).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from recommender.hybrid.data import JOB_COLUMNS, MODELS, load_jobs
from recommender.hybrid.recommender import WEAK_SCORE, CVError, Recommender

MODEL_FILE = MODELS / "recommender.joblib"  # saved word model


def load_model(path=MODEL_FILE):
    """Usage: Load the saved model (10-20 seconds, 1.5 GB of memory).
    Input: path.
    Output: a Recommender.
    """
    model = Recommender.load(path)
    missing = [c for c in JOB_COLUMNS if c not in model.jobs]
    if missing:  # models saved before these columns were added to JOB_COLUMNS
        extra = load_jobs(["job_id"] + missing)
        assert (extra.job_id.to_numpy() == model.jobs.job_id.to_numpy()).all(), "job table changed since training"
        model.jobs = model.jobs.assign(**{c: extra[c].to_numpy() for c in missing})
    return model


def read_cv(path):
    """Usage: Read the text of a CV file.
    Input: path (PDF or text file).
    Output: the text.
    """
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    return path.read_text(encoding="utf-8")


def main():
    """Usage: Print the best jobs for a CV.
    Input: none (reads the command line).
    Output: none.
    """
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
