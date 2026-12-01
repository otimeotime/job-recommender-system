#!/usr/bin/env python3
"""Draw random samples from the preprocessing outputs so each rule can be checked by hand.

Writes CSV files to data/preprocessed/checks/ (inside data/, so they stay private):
  filter_<reason>.csv     30 random rows removed for each reason (J3)
  filter_kept_borderline.csv  30 kept rows whose English share was lowest (J3)
  dedup_near_pairs.csv    40 random near-duplicate merges: kept and merged titles and text starts (J4)
  dedup_exact_titles.csv  40 random exact merges whose titles differ (J4)

    python -m scripts.sample_checks
"""
import random
from collections import defaultdict

from pipeline.stage import JOBS, read_rows, row_writer
from pipeline.text import STOPWORDS, WORD_RE

OUT = JOBS.parent / "checks"
rng = random.Random(11)


def reservoir(items, k):
    sample = []
    for n, item in enumerate(items, 1):
        if len(sample) < k:
            sample.append(item)
        elif (j := rng.randrange(n)) < k:
            sample[j] = item
    return sample


def english_share(text):
    hits = defaultdict(int)
    for w in WORD_RE.findall(text[:20000].lower()):
        for lang, words in STOPWORDS.items():
            if w in words:
                hits[lang] += 1
    total = sum(hits.values())
    return hits["en"] / total if total else 1.0


def filter_samples():
    by_reason = defaultdict(list)
    for row in read_rows(JOBS / "04_filtered/removed.csv"):
        by_reason[row["reason"]].append(row)
    for reason, rows in by_reason.items():
        with row_writer(OUT / f"filter_{reason}.csv", ["job_id", "title", "detail", "description_start", "correct (y/n)"]) as w:
            for row in rng.sample(rows, min(30, len(rows))):
                w(row)
    # kept rows with the lowest English share among a random 20,000
    kept = reservoir(({"job_id": r["job_id"], "title": r["title"], "description": r["description"]}
                      for r in read_rows(JOBS / "04_filtered/jobs.csv")), 20000)
    kept.sort(key=lambda r: english_share(r["description"]))
    with row_writer(OUT / "filter_kept_borderline.csv", ["job_id", "title", "english_share", "description_start", "correct (y/n)"]) as w:
        for r in kept[:30]:
            w({"job_id": r["job_id"], "title": r["title"], "english_share": round(english_share(r["description"]), 2),
               "description_start": r["description"][:400]})


def dedup_samples():
    pairs = list(read_rows(JOBS / "05_deduplicated/merge_map.csv"))
    near = rng.sample([p for p in pairs if p["match"] == "near"], 40)
    exact = [p for p in pairs if p["match"] == "exact"]
    need = {p["job_id"] for p in near} | {p["kept_job_id"] for p in near}
    need |= {p["job_id"] for p in exact} | {p["kept_job_id"] for p in exact}
    info = {}
    for r in read_rows(JOBS / "04_filtered/jobs.csv"):
        if r["job_id"] in need:
            info[r["job_id"]] = (r["title"], r["location_raw"], r["description"][:250])
    cols = ["kept_job_id", "kept_title", "kept_location", "merged_job_id", "merged_title", "merged_location",
            "kept_text_start", "merged_text_start", "same job (y/n)"]

    def item(p):
        k, m = info[p["kept_job_id"]], info[p["job_id"]]
        return {"kept_job_id": p["kept_job_id"], "kept_title": k[0], "kept_location": k[1], "merged_job_id": p["job_id"],
                "merged_title": m[0], "merged_location": m[1], "kept_text_start": k[2], "merged_text_start": m[2]}

    with row_writer(OUT / "dedup_near_pairs.csv", cols) as w:
        for p in near:
            w(item(p))
    differing = [p for p in exact if info[p["job_id"]][0].lower() != info[p["kept_job_id"]][0].lower()]
    with row_writer(OUT / "dedup_exact_titles.csv", cols) as w:
        for p in rng.sample(differing, min(40, len(differing))):
            w(item(p))
    print(f"exact merges with a different title: {len(differing)} of {len(exact)}")


if __name__ == "__main__":
    import sys
    if "filter" in sys.argv[1:] or len(sys.argv) == 1:
        filter_samples()
    if "dedup" in sys.argv[1:] or len(sys.argv) == 1:
        dedup_samples()
