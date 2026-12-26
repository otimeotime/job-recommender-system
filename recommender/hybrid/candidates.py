#!/usr/bin/env python3
"""Save the 300 best jobs of each CV under the word model, for fuse.py and finetune.py.
Run it with `python -m recommender.hybrid.candidates` after report.py; it takes about 5 minutes. It
writes data/models/shared/candidates_dev.npz and candidates_test.npz, and checks that the results
match report.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from recommender.hybrid.data import MODELS, job_descriptions, load_cvs, load_jobs, split_cvs
from recommender.hybrid.embed import COMPARE, MEASURES, log, save_compare
from recommender.hybrid.evaluate import Judge, prepare_details
from recommender.hybrid.recommender import POOL, _capped, top_k

SHARED = MODELS / "shared"  # folder of the saved candidates
COMPONENTS = ["tfidf", "bm25", "lsa", "family", "title", "level", "prf"]  # similarities saved for each candidate
BATCH = 100              # CVs scored against all jobs at once
THREADS = 8              # BLAS threads: the lsa and family products sum in a thread-dependent order, so another
                         # count moves their values by about 1e-6 and swaps near-tied jobs in the pools
TOLERANCE = 0.0006       # the reference's means against report.json, which rounds them to 4 decimals


def build(model, cvs, split):
    """Usage: Find the candidates and the top 10 jobs of each CV.
    Input: model (word model), cvs, split ("dev" or "test", for the log).
    Output: (dict of arrays with one row per CV, list of top 10 jobs per CV).
    """
    texts = cvs.text_title_hidden.tolist()
    out = {k: [] for k in ["cand", "base"] + COMPONENTS + ["cv_family_proba", "cv_level"]}
    recs = []
    for s in range(0, len(texts), BATCH):
        parts = model.cv_parts(texts[s:s + BATCH])
        sims = model.similarities(parts, COMPONENTS)
        score = model.combine(sims)
        recs += top_k(score, model.companies, 10, model.company_cap, model.postings)
        cand = np.argpartition(-score, POOL, axis=1)[:, :POOL]
        cand = np.stack([c[np.argsort(-row[c], kind="stable")] for row, c in zip(score, cand)])
        out["cand"].append(cand.astype(np.int32))
        out["base"].append(np.take_along_axis(score, cand, 1).astype(np.float32))
        for c in COMPONENTS:
            out[c].append(np.take_along_axis(sims[c], cand, 1).astype(np.float32))
        out["cv_family_proba"].append(parts["family"].astype(np.float32))
        out["cv_level"].append(parts["level"].astype(np.int8))
        log(f"{split}: {min(s + BATCH, len(texts))}/{len(texts)} CVs")
    pool = {k: np.concatenate(out[k]) for k in ["cand", "base"] + COMPONENTS}
    pool["cv_id"] = cvs.cv_id.to_numpy(str)
    pool |= {k: np.concatenate(out[k]) for k in ("cv_family_proba", "cv_level")}
    return pool, recs


def load(split, cvs):
    """Usage: Read the saved candidates.
    Input: split ("dev" or "test"), cvs (used to check the order).
    Output: the saved arrays.
    """
    pool = np.load(SHARED / f"candidates_{split}.npz")
    assert pool["cv_id"].tolist() == cvs.cv_id.tolist(), f"{split}: pool CV order differs from split_cvs"
    return pool


def main():
    """Usage: Save the candidates of both CV sets and check them.
    Input: none (reads the command line).
    Output: none.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="write the three files to this folder instead (to check a rerun)")
    args = parser.parse_args()
    shared, compare = (Path(args.out), Path(args.out)) if args.out else (SHARED, COMPARE)
    shared.mkdir(parents=True, exist_ok=True)
    threadpool_limits(THREADS)
    from recommender.hybrid.recommend import load_model
    log("loading the final model")
    model = load_model()
    assert (model.jobs.job_id.to_numpy() == load_jobs(["job_id"]).job_id.to_numpy()).all(), \
        "the model's job order differs from jobs.parquet"
    sets = dict(zip(("dev", "test"), split_cvs(load_cvs())))
    recs = {}
    for split, cvs in sets.items():
        pool, recs[split] = build(model, cvs, split)
        capped = [_capped(c, model.companies, 10, model.company_cap, model.postings) for c in pool["cand"]]
        assert all(np.array_equal(c, r) for c, r in zip(capped, recs[split])), f"{split}: pool differs from top_k"
        np.savez(shared / f"candidates_{split}.npz", **pool, family_classes=model.classifier.classes_.astype(str),
                 weights=np.array(json.dumps(model.weights)))
        log(f"{split}: pools saved; the capped pool is the final model's top 10 for all {len(cvs)} CVs")

    judge = Judge(model.jobs)
    test = sets["test"]
    details = judge.details(recs["test"], prepare_details(judge, test),
                            job_descriptions(np.unique(np.concatenate(recs["test"]))))
    save_compare("current_final", recs["test"], details, test.cv_id, compare)
    report = json.loads((MODELS / "report.json").read_text(encoding="utf-8"))["models"]["final"]
    check = {m: (round(float(np.nanmean(details[m])), 4), report[m]["mean"]) for m in MEASURES}
    log(f"current_final against report.json (mean, report): {check}")
    if any(abs(a - b) > TOLERANCE for a, b in check.values()):
        sys.exit("current_final.npz does not reproduce report.json")
    log("done")


if __name__ == "__main__":
    main()
