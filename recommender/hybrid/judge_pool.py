"""Prepare the files for judging recommendations by hand or by a language model: 40 test CVs with
the top 5 jobs of each system, mixed and without system names. Run it with `python -m
recommender.hybrid.judge_pool OUT_DIR SYSTEM ...`. Running it again with more systems only adds the
new pairs.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from recommender.hybrid.data import job_descriptions, load_cvs, load_jobs, split_cvs
from recommender.hybrid.text import strip_boilerplate

N_CVS, TOP, PER_BATCH, SEED = 40, 5, 5, 7  # test CVs, jobs per system, CVs per file, random seed
CV_CHARS, JOB_CHARS = 2500, 900  # longest CV and job text shown, in characters

# instructions for the judges, saved as RUBRIC.md
RUBRIC = '''# Relevance judging rubric: CV → job posting

You are an experienced recruiter. Each batch file has several CVs. Each CV is followed by the job postings a job-recommendation system might show to that candidate. The jobs come in random order. You do not know which system proposed which job, and you must not try to find out.

For EVERY (CV, job) pair, answer one question: **would this candidate be a sensible person to recommend this job to, right now?** Score it 0, 1 or 2:

- **2 — Good fit.**
  - Same occupation or function as the candidate's background: what they have done and are clearly aiming for.
  - The seniority is plausible: within about one step of their experience. For example, a mid-level person shown Senior is fine; a student shown Director is not.
  - The core skills overlap.
  - The candidate could realistically apply and be considered.
- **1 — Partial fit.** Any one of these:
  - A related or adjacent role. For example, a Data Analyst shown a Data Engineer or BI Developer job, or a nurse shown a clinic coordinator job.
  - The right occupation at a clearly wrong level: two or more steps away, e.g. junior ↔ director, or intern ↔ senior.
  - The right broad function but a very different specialization, where the candidate would need major retraining.
- **0 — Not relevant.** A different occupation or function. The candidate would not reasonably apply.

## Rules
- Judge each pair independently. Do not compare jobs with each other, and do not use any quota of 2s per CV.
- Ignore location, remote/onsite, visa, salary, company size and posting language unless the posting makes the job impossible for anyone with this background. Ignore the quality of the writing.
- `[EMAIL]`, `[PHONE]` and `[URL]` are redaction tokens. Ignore them.
- Some CVs, from site "hireitpeople", are long, older IT resumes. Judge them on their main role and skills.
- Read the job's title AND its description text. Titles can mislead: a "Consultant" can be a sales job.
- Be consistent across CVs. When in doubt between two scores, choose the lower one.
- Do NOT open any other file: not `pool.json`, nothing in the repo, no other batch. Do not search the web. Only read your batch file and this rubric.

## Output
Write a JSON Lines file at the path given in your task. Each line is one object with exactly these fields:

`{"cv_id": "...", "job_key": "...", "score": 0|1|2, "why": "<= 12 words"}`

- `cv_id` is the text after "## CV ".
- `job_key` is the value shown in "(job_key: ...)".

Cover every pair in the batch, exactly once. When you have finished, count the lines and check that the count equals the number of pairs given in the batch file's first line.
'''

out_dir, systems = sys.argv[1], sys.argv[2:]  # output folder and system names from the command line
os.makedirs(out_dir, exist_ok=True)
pool_file = os.path.join(out_dir, "pool.json")  # file that remembers which system found which job
open(os.path.join(out_dir, "RUBRIC.md"), "w", encoding="utf-8").write(RUBRIC)
# content of that file from an earlier run, or None
old = json.load(open(pool_file, encoding="utf-8")) if os.path.exists(pool_file) else None

_, test = split_cvs(load_cvs())  # test CVs
if old:
    rows = [int(np.flatnonzero(test.cv_id.to_numpy() == c)[0]) for c in old["cv_ids"]]
else:
    # Stratified: Enhancv CVs spread over families, plus HireItPeople CVs in proportion (about 1 in 5).
    rng = np.random.default_rng(SEED)  # random generator that mixes the jobs
    order = rng.permutation(len(test))
    picked, seen = [], {}
    n_hip = round(N_CVS * (test.site != "enhancv").mean())
    for i in order:  # round-robin over families for Enhancv
        if test.site[i] == "enhancv" and seen.get(test.family[i], 0) < 3 and len(picked) < N_CVS - n_hip:
            picked.append(int(i)); seen[test.family[i]] = seen.get(test.family[i], 0) + 1
    picked += [int(i) for i in order if test.site[i] != "enhancv"][:n_hip]
    rows = picked
cv_ids = [str(test.cv_id[i]) for i in rows]  # ids of the chosen CVs

recs = {s: np.load(f"data/models/compare/{s}.npz")["recs"] for s in systems}  # system -> its jobs for every test CV
pool = old["pool"] if old else {}  # "CV id and job row" -> rank given by each system
new_pairs = {}  # CV id -> jobs that are not judged yet
for cv_row, cv_id in zip(rows, cv_ids):
    for s, r in recs.items():
        for rank, j in enumerate(r[cv_row][:TOP], 1):
            key = f"{cv_id}|{int(j)}"
            if key not in pool:
                pool[key] = {}
                new_pairs.setdefault(cv_id, []).append(int(j))
            pool[key][s] = rank

# job fields shown to the judges
jobs = load_jobs(["job_id", "title", "company_name", "location_raw", "employment_type"])
wanted = sorted({j for js in new_pairs.values() for j in js})  # jobs whose description is needed
desc = job_descriptions(wanted)  # job row -> description

def job_block(j, n):
    """Usage: Write one job for the judges.
    Input: j (job row), n (number shown).
    Output: the text.
    """
    d = " ".join(strip_boilerplate(desc[j]).split())[:JOB_CHARS]
    row = jobs.iloc[j]
    return (f"### Job {n} (job_key: {row.job_id})\n**Title:** {row.title}  \n**Company:** {row.company_name}  \n"
            f"**Location:** {row.location_raw} | **Type:** {row.employment_type or 'not stated'}\n\n{d}\n")

prefix = "extra" if old else "batch"  # start of the file names, "extra" for a later run
k0 = len([f for f in os.listdir(out_dir) if f.startswith(prefix)])  # number of files already written
groups = [cv_ids[i:i + PER_BATCH] for i in range(0, len(cv_ids), PER_BATCH)]  # CVs of each file
rng = np.random.default_rng(SEED + 1)  # random generator that mixes the jobs
written = []  # files written, with their number of pairs
for k, group in enumerate(groups, k0 + 1):
    parts, n_pairs = [], 0
    for cv_id in group:
        js = list(new_pairs.get(cv_id, []))
        if not js:
            continue
        rng.shuffle(js)
        cv = test[test.cv_id == cv_id].iloc[0]
        text = " ".join(str(cv.text).split())[:CV_CHARS]
        parts.append(f"\n---\n## CV {cv_id}\n\n{text}\n\n" + "\n".join(job_block(j, n) for n, j in enumerate(js, 1)))
        n_pairs += len(js)
    if parts:
        path = os.path.join(out_dir, f"{prefix}_{k}.md")
        open(path, "w", encoding="utf-8").write(f"# Judging batch {prefix} {k}: {n_pairs} CV-job pairs\n" + "".join(parts))
        written.append((path, n_pairs))

json.dump({"cv_ids": cv_ids, "systems": sorted(set((old or {}).get("systems", [])) | set(systems)),
           "top": TOP, "pool": pool, "job_keys": {str(j): str(jobs.job_id[j]) for j in
                                                   {int(k.split('|')[1]) for k in pool}}},
          open(pool_file, "w", encoding="utf-8"), indent=0)
print("CVs:", len(cv_ids), "sites:", pd.Series([test.site[i] for i in rows]).value_counts().to_dict())
print("pairs in pool:", len(pool), "new:", sum(len(v) for v in new_pairs.values()))
for p, n in written:
    print(p, n, "pairs", os.path.getsize(p) // 1024, "KB")
