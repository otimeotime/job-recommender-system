#!/usr/bin/env python3
"""The hybrid: the final model's score fused with the fine-tuned MiniLM cosine and the JobBERT-v2 title channel.

  final       the final model's combined score (tfidf, bm25, lsa, family classifier, title feedback, level;
              recommender.py), from its candidate pools (data/models/shared/candidates_*.npz, candidates.py)
  dense       the cosine of CV and job text under MiniLM fine-tuned by finetune.py (emb/ft-minilm-ab)
  jobbert     the cosine of the job's JobBERT-v2 title vector and the CV's (emb/jobbert, embed.py)
  candidates  per CV, the union of the final model's 300 best jobs and the dense model's 300 best jobs over all
              203,298 jobs. A job outside the final model's pool gets the pool's lowest final score: its true score
              is at most that, and computing it would mean loading the 850 MB model
  score       z(final) + w z(dense) + v z(jobbert), each z-normalised over the CV's candidates
  top 10      recommender.top_k over the candidates, at most 2 jobs per company
  tuning      w and v on a grid over development CVs the dense model never saw: the 20% held-out part
              (finetune.heldout_split), scored with the same recipe trained on the other 80% (the
              selection_emb of the dense model's meta.json, emb/ft-minilm-ab-dev80). Objective family P@10 + role
              P@10 + 1/4 level match, as improve.py; a weight whose best value is the largest one tried is
              then raised further (x1.5 at a time) while the objective rises. The test CVs are scored once, with
              the settings fixed and the dense model retrained on all development CVs
  chosen      w = 3, v = 1 (held-out objective 1.1213)

Writes data/models/compare/hybrid_ft-minilm-ab_jobbert.npz   the test CVs: recs + per-CV measures
       data/models/fuse/summary.json   grid, chosen weights, dev and test measures, paired differences with
                                       compare/current_final.npz (the final model alone), per-site split
       data/models/fuse/fuse.log

    python -m recommender.hybrid.fuse  # after candidates, embed and finetune encode; 2 min
    python -m recommender.hybrid.fuse --out DIR  # every file in DIR instead (to check a rerun)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from recommender.hybrid import candidates, embed
from recommender.hybrid.data import MODELS, load_cvs, load_jobs, split_cvs
from recommender.hybrid.embed import (COMPARE, EMB, MEASURES, Scorer, by_site, full_measures, job_keys, log,
                                      objective, quick, rows_of, save_compare, summarize)
from recommender.hybrid.evaluate import Judge, paired_difference, prepare_details
from recommender.hybrid.finetune import heldout_split, subset_facts
from recommender.hybrid.recommender import top_k

OUT = MODELS / "fuse"
DENSE = "ft-minilm-ab"
DENSE_POOL = 300
W = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3]       # weight of z(dense) next to z(final) = 1
V = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3]            # weight of z(jobbert)


def z(x):
    return (x - x.mean()) / max(x.std(), 1e-9)


def candidate_rows(split, cvs, dense, jobs, title):
    """Per CV: the candidate job rows (the final model's pool, then the dense model's best jobs not in it) and the
    z-scores of their final, dense and JobBERT scores."""
    pool = candidates.load(split, cvs)
    cand, base = pool["cand"].astype(np.int64), pool["base"]
    J, C, ids, _ = embed.load(dense, jobs)
    TJ, TC, tids, _ = title
    Q = C[rows_of(ids, cvs.cv_id)].astype(np.float32)
    TQ = TC[rows_of(tids, cvs.cv_id)].astype(np.float32)
    scorer = Scorer(J)
    rows = []
    for s, scores in scorer.batches(Q):
        best = np.argpartition(-scores, DENSE_POOL, axis=1)[:, :DENSE_POOL]
        for i in range(len(scores)):
            r = s + i
            extra = np.setdiff1d(best[i], cand[r])
            U = np.concatenate([cand[r], extra])
            final = np.concatenate([base[r], np.full(len(extra), base[r].min())])
            rows.append({"U": U, "outside": len(extra), "z_final": z(final), "z_dense": z(scores[i, U]),
                         "z_jobbert": z(TJ[U].astype(np.float32) @ TQ[r])})
    scorer.free()
    return rows


def rank(rows, w, v, companies, postings):
    recs = []
    for row in rows:
        U = row["U"]
        fused = row["z_final"] + w * row["z_dense"] + v * row["z_jobbert"]
        recs.append(U[top_k(fused[None, :], companies[U], 10, 2, postings[U])[0]])
    return recs


def tune(rows, judge, facts, companies, postings):
    """The best (w, v) of the grid on the given CVs. A weight whose best value is the largest one tried is then
    raised further (x1.5 at a time, the other fixed) while the objective rises, as in improve.py."""
    results = []

    def score(cfg):
        s = quick(judge, rank(rows, cfg["w"], cfg["v"], companies, postings), facts)
        results.append({"config": cfg, **s, "objective": round(objective(s), 4)})
        return results[-1]

    for w in W:
        for v in V:
            score({"w": w, "v": v})
    best = max(results, key=lambda r: r["objective"])
    for key in ("w", "v"):
        tried = [r["config"][key] for r in results]
        if best["config"][key] != max(tried) or best["config"][key] == 0:
            continue
        for _ in range(6):
            trial = score(best["config"] | {key: round(best["config"][key] * 1.5, 3)})
            if trial["objective"] <= best["objective"]:
                break
            best = trial
    return best, results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dense", default=DENSE, help="fine-tuned model under data/models/emb (trained on all "
                        "development CVs, with a selection_emb in its meta.json)")
    parser.add_argument("--out", help="write every file to this folder instead (to check a rerun)")
    args = parser.parse_args()
    out_npz, out = (Path(args.out), Path(args.out)) if args.out else (COMPARE, OUT)
    out.mkdir(parents=True, exist_ok=True)
    embed.LOG_FILE = out / "fuse.log"
    log(f"python -m recommender.hybrid.fuse {' '.join(sys.argv[1:])}")
    name = f"hybrid_{args.dense}_jobbert"
    meta = json.loads((EMB / args.dense / "meta.json").read_text(encoding="utf-8"))
    selection = meta.get("training", {}).get("selection_emb")
    if not selection:
        sys.exit(f"{args.dense}: no selection_emb in meta.json (python -m recommender.hybrid.finetune encode ... --selection-emb)")
    sel_training = json.loads((EMB / selection / "meta.json").read_text(encoding="utf-8"))["training"]
    assert sel_training["fold"] == "dev80", f"{selection} was trained on the held-out development CVs"

    jobs = load_jobs()
    dev, test = split_cvs(load_cvs())
    judge = Judge(jobs)
    facts = {"dev": prepare_details(judge, dev), "test": prepare_details(judge, test)}
    companies, postings = job_keys(jobs)
    _, held_idx = heldout_split(dev)
    title = embed.load("jobbert", jobs)
    log(f"JobBERT CV side from first stage {title[3].get('first_stage')}; tuning on {len(held_idx)} held-out "
        f"development CVs with {selection}")

    # Tuning on the held-out part. Check: with w = v = 0 the union gives back the final model's top 10.
    rows = candidate_rows("dev", dev, selection, jobs, title)
    pool = candidates.load("dev", dev)
    final_dev = [c[top_k(b[None, :], companies[c], 10, 2, postings[c])[0]] for c, b in
                 zip(pool["cand"].astype(np.int64), pool["base"])]
    same = np.mean([np.array_equal(a, b) for a, b in zip(rank(rows, 0, 0, companies, postings), final_dev)])
    outside = float(np.mean([r["outside"] for r in rows]))
    log(f"on average {outside:.0f} of the dense top {DENSE_POOL} are outside the final pool; "
        f"check, w = v = 0: {same:.1%} of top 10s equal the final model's")
    rows = [rows[i] for i in held_idx]
    best, results = tune(rows, judge, subset_facts(facts["dev"], held_idx), companies, postings)
    w, v = best["config"]["w"], best["config"]["v"]
    log(f"held-out dev best w={w} v={v}: family {best['family_p10']:.4f} role {best['role_p10']:.4f} "
        f"ndcg {best['ndcg10']:.4f} level {best['level_match']:.4f} objective {best['objective']:.4f}")

    # The test CVs, once.
    recs = rank(candidate_rows("test", test, args.dense, jobs, title), w, v, companies, postings)
    details = full_measures(judge, {name: recs}, facts["test"])[name]
    save_compare(name, recs, details, test.cv_id, out_npz)
    reference = np.load(COMPARE / "current_final.npz")
    order = rows_of(reference["cv_id"].tolist(), test.cv_id)
    report = {"settings": {"dense": args.dense, "selection_emb": selection, "jobbert_first_stage":
                           title[3].get("first_stage"), "tuning_cvs": int(len(held_idx)), "dense_pool": DENSE_POOL,
                           "W": W, "V": V, "objective": "family_p10 + role_p10 + 0.25 level_match (held-out dev)",
                           "outside_pool_final_score": "the pool's lowest final score"},
              "outside_pool_dev": round(outside, 1), "check_w0_v0_equals_final_dev": round(float(same), 4),
              "dev": {"best": best, "grid": results}, "test": summarize(judge, recs, details),
              "test_vs_current_final": {m: paired_difference(details[m], reference[m][order]) for m in MEASURES},
              "test_by_site": by_site(details, test.site.to_numpy()), "versions": embed.library_versions()}
    (out / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    t, d = report["test"], report["test_vs_current_final"]
    print(f"{name} w={w} v={v}")
    print("   test " + "  ".join(f"{m} {t[m]['mean']}" for m in MEASURES))
    print("   vs final " + "  ".join(f"{m} {d[m]['difference']:+.4f} [{d[m]['low']:+.4f},{d[m]['high']:+.4f}]"
                                     for m in MEASURES))
    log("done")


if __name__ == "__main__":
    main()
