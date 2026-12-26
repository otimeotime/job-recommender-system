"""Score every system with the grades of the judges, on the top 5 jobs. It also reports how often
two judges agree, and how often the labels agree with the judges. Run it with `python -m
recommender.hybrid.judge_score JUDGE_DIR`; it writes judge_scores.json there.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from recommender.hybrid.evaluate import Judge, paired_difference
from recommender.hybrid.data import load_cvs, load_jobs, split_cvs

judge_dir = sys.argv[1]  # folder made by judge_pool.py
info = json.load(open(os.path.join(judge_dir, "pool.json"), encoding="utf-8"))  # content of pool.json
key_of = info["job_keys"]                      # job row -> job_id
row_of = {v: int(k) for k, v in key_of.items()}  # job_id -> job row

labels = defaultdict(dict)   # judge letter -> {(cv, row): score}
for f in sorted(glob.glob(os.path.join(judge_dir, "labels_*.jsonl"))):
    who = os.path.basename(f)[:-6].split("_")[-1]
    for line in open(f, encoding="utf-8"):
        line = line.strip()
        if line:
            o = json.loads(line)
            labels[who][(o["cv_id"], row_of[o["job_key"]])] = int(o["score"])
primary = labels["A"]  # grades of judge A, used for the scores

# Agreement between judges A and B on the doubly judged pairs.
both = [k for k in labels.get("B", {}) if k in primary]
if both:
    a = np.array([primary[k] for k in both]); b = np.array([labels["B"][k] for k in both])
    def kappa(a, b, weights=None):
        """Usage: Measure how much two judges agree beyond chance.
        Input: a and b (their grades), weights ("quadratic" makes large differences count more).
        Output: the kappa value, 1 for full agreement.
        """
        cats = [0, 1, 2]
        O = np.array([[np.sum((a == i) & (b == j)) for j in cats] for i in cats], float)
        E = np.outer(O.sum(1), O.sum(0)) / O.sum()
        W = np.array([[(i - j) ** 2 if weights == "quadratic" else float(i != j) for j in cats] for i in cats])
        return 1 - (W * O).sum() / (W * E).sum()
    print(f"agreement on {len(both)} pairs: exact {np.mean(a == b):.3f}, kappa {kappa(a, b):.3f}, "
          f"quadratic-weighted kappa {kappa(a, b, 'quadratic'):.3f}, binary(>=1) agreement {np.mean((a>=1)==(b>=1)):.3f}")

missing = [k for k in info["pool"] if (k.split("|")[0], int(k.split("|")[1])) not in primary]  # pairs without a grade
print(f"judged {len(primary)} of {len(info['pool'])} pooled pairs; missing {len(missing)}")

# Per-system scores over the sampled CVs, top 5.
cv_ids, top = info["cv_ids"], info["top"]
_, test = split_cvs(load_cvs())  # test CVs
test_rows = {c: i for i, c in enumerate(test.cv_id)}  # CV id -> row in the test table
discount = 1 / np.log2(np.arange(2, top + 2))  # weight of each rank for nDCG
def per_cv(recs):
    """Usage: Compute the measures of one system for each CV.
    Input: recs (jobs per CV).
    Output: a dict of measure -> values.
    """
    p_good, p_any, ndcg = [], [], []
    for c in cv_ids:
        picked = recs[test_rows[c]][:top]
        g = np.array([primary.get((c, int(j)), np.nan) for j in picked], float)
        pool_gains = sorted([s for (cc, _), s in primary.items() if cc == c], reverse=True)[:top]
        ideal = (np.array(pool_gains + [0] * (top - len(pool_gains))) * discount).sum()
        p_good.append(np.nanmean(g == 2)); p_any.append(np.nanmean(g >= 1))
        ndcg.append(np.nansum(np.nan_to_num(g) * discount) / ideal if ideal else 0.0)
    return {"good@5": np.array(p_good), "relevant@5": np.array(p_any), "ndcg@5": np.array(ndcg)}

# systems that have grades and results
systems = sorted({os.path.basename(f)[:-4] for f in glob.glob("data/models/compare/*.npz")} & set(info["systems"]))
results = {s: per_cv(np.load(f"data/models/compare/{s}.npz")["recs"]) for s in systems}  # system -> its measures
ref = results["current_final"]  # measures of the word model, the reference
print(f"\n{len(cv_ids)} test CVs, judged top {top}. Columns: mean (paired diff vs current_final, p)")
print(f"{'system':44s}{'good@5 (score 2)':>26s}{'relevant@5 (>=1)':>26s}{'nDCG@5':>26s}")
table = {}  # results to save
for s in sorted(systems, key=lambda s: -results[s]["ndcg@5"].mean()):
    cells, table[s] = [], {}
    for m in ("good@5", "relevant@5", "ndcg@5"):
        v = results[s][m]
        if s == "current_final":
            cells.append(f"{v.mean():>12.3f}{'(ref)':>14s}"); table[s][m] = {"mean": float(v.mean())}
        else:
            d = paired_difference(v, ref[m])
            cells.append(f"{v.mean():>8.3f} ({d['difference']:+.3f}, p={d['p_value']:.2f})")
            table[s][m] = {"mean": float(v.mean())} | d
    print(f"{s:44s}" + "".join(cells))

# Do the rule labels agree with the judges? Family / role match vs judged score, over all judged pairs.
jobs = load_jobs(["job_id", "company_key", "title", "family"])
judge = Judge(jobs)  # gives the labels of the jobs
cvs = test.set_index("cv_id")  # test CVs, found by id
rows = []  # (grade, same family, same role) of each pair
for (c, j), s in primary.items():
    fam = jobs.family[j]
    roles = judge.role_jobs(cvs.title[c]) if cvs.site[c] == "enhancv" else None
    rows.append((s, fam == cvs.family[c] if fam else None, (j in set(roles)) if roles is not None else None))
print("\nJudged score by rule label (share of pairs):")
for name, idx in (("same family", 1), ("role match", 2)):
    for val in (True, False):
        sc = np.array([r[0] for r in rows if r[idx] is val])
        if len(sc):
            print(f"  {name}={val!s:5s}  n={len(sc):4d}  score 2: {np.mean(sc == 2):.2f}  score>=1: {np.mean(sc >= 1):.2f}")

json.dump(table, open(os.path.join(judge_dir, "judge_scores.json"), "w"), indent=1)
