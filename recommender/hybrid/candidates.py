#!/usr/bin/env python3
"""Stage 1 of the hybrid (fuse.py): for each CV, the final model's 300 best jobs.

The final model (recommender.py, weights from improve.py) scores all 203,298 jobs for a CV. Its 300
best jobs are kept with the value of every similarity for them, so that fuse.py and finetune.py can
fuse scores over the same pool without loading the 850 MB model.

  pool       the 300 best jobs by the final model's combined score, chosen and sorted exactly as
             recommender.top_k does before the company cap (argpartition to 300, then a stable sort by
             score), so the company cap applied to a pool in this order gives the final model's top 10
  values     the combined score and each similarity (tfidf, bm25, lsa, family, title, level, and prf, which
             the final weights do not use), all computed over every job before the 300 were taken; the family
             classifier's probabilities for the CV and the CV's seniority rank
  reference  the final model's own top 10 for the test CVs (top_k over all jobs, as report.py ranks them)
             with every per-CV measure: the system the hybrid is compared with
  checks     the capped pool equals top_k's top 10 for every CV (no CV needs top_k's full-sort fallback), and
             the reference reproduces the final model's test measures in data/models/report.json

Writes data/models/shared/candidates_{dev,test}.npz   the pools (format: data/models/shared/README.md)
       data/models/compare/current_final.npz         the reference: recs + per-CV measures, test CVs

    python -m recommender.hybrid.candidates  # about 5 minutes, 1.5 GB of memory for the final model
    python -m recommender.hybrid.candidates --out DIR  # the three files in DIR instead (to check a rerun)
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

SHARED = MODELS / "shared"
COMPONENTS = ["tfidf", "bm25", "lsa", "family", "title", "level", "prf"]
BATCH = 100              # CVs scored against all jobs at once
THREADS = 8              # BLAS threads: the lsa and family products sum in a thread-dependent order, so another
                         # count moves their values by about 1e-6 and swaps near-tied jobs in the pools
TOLERANCE = 0.0006       # the reference's means against report.json, which rounds them to 4 decimals


def build(model, cvs, split):
    """The pool of every CV (in `cvs` order), and the final model's top 10 for each."""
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
    """The saved pool of one CV set ("dev" or "test"), checked against the CVs it should hold."""
    pool = np.load(SHARED / f"candidates_{split}.npz")
    assert pool["cv_id"].tolist() == cvs.cv_id.tolist(), f"{split}: pool CV order differs from split_cvs"
    return pool


def main():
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
