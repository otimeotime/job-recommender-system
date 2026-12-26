#!/usr/bin/env python3
"""Step 07 (J6): give each job a family from its title, or from its department if the title is no
help. Run it with `python -m pipeline.label_jobs`. It also saves a random sample to check the labels
by hand.
"""
import random
import re
from collections import Counter, defaultdict
from itertools import chain

from pipeline.families import FAMILIES, family_of
from pipeline.stage import JOBS, Timer, progress, read_rows, row_writer, write_log

IN = JOBS / "06_normalized/jobs.csv"  # normalized job table, the input
OUT_DIR = JOBS / "07_labelled"  # output folder
SOFTWARE_DEPT_RE = re.compile(  # finds software departments
    r"software|platform|infrastructure|backend|frontend|front-end|back-end|web|mobile|"
    r"product engineering|\bit\b|devops|security|cloud|r&d engineering|engineering$", re.I)
DATA_DEPT_RE = re.compile(r"\bdata\b|\bai\b|machine learning|\bml\b|research", re.I)  # finds data and AI departments
HARDWARE_DEPT_RE = re.compile(  # finds hardware departments
    r"hardware|mechanical|electrical|manufactur|\btest\b|avionics|propulsion", re.I)
GENERIC = {"engineer", "engineering"}  # words too general to decide the family alone
SAMPLE_SIZE = 200  # jobs in the sample to check by hand
SEED = 8  # makes the sample repeatable (the first check used 7)


def label(row):
    """Usage: Find the family of one job.
    Input: row (job as a dict).
    Output: (family, where it was found, matched words).
    """
    family, rule = family_of(row["title"])
    dept = " / ".join(x for x in (row["department_raw"], row["team_raw"]) if x)
    if family and rule.lower() in GENERIC and not HARDWARE_DEPT_RE.search(dept):
        if DATA_DEPT_RE.search(dept):
            return "Data & AI", "title+department", f"{rule} + {dept}"
        if SOFTWARE_DEPT_RE.search(dept):
            return "Software & IT", "title+department", f"{rule} + {dept}"
        return family, "title", rule
    if family:
        return family, "title", rule
    for field in ("department_raw", "team_raw"):
        family, rule = family_of(row[field])
        if family:
            return family, "department", f"{field}: {rule}"
    return "", "", ""


def main():
    """Usage: Label all jobs and write the sample and the log.
    Input: none.
    Output: the log as a dict.
    """
    timer = Timer()
    counts = defaultdict(Counter)
    via = defaultdict(Counter)
    rng = random.Random(SEED)
    sample, seen = [], 0
    rows = read_rows(IN)
    first = next(rows)
    with row_writer(OUT_DIR / "jobs.csv", list(first) + ["family", "family_from", "family_rule"]) as write:
        for n, row in enumerate(chain([first], rows), 1):
            row["family"], row["family_from"], row["family_rule"] = label(row)
            counts[row["source"]][row["family"]] += 1
            via[row["source"]][row["family_from"]] += 1
            if row["family"]:  # reservoir sample of labelled rows for the hand check
                seen += 1
                item = {k: row[k] for k in ("job_id", "title", "department_raw", "family", "family_from", "family_rule")}
                if len(sample) < SAMPLE_SIZE:
                    sample.append(item)
                elif (j := rng.randrange(seen)) < SAMPLE_SIZE:
                    sample[j] = item
            write(row)
            progress(n)
    with row_writer(OUT_DIR / "label_check_sample.csv",
                    ["job_id", "title", "department_raw", "family", "family_from", "family_rule",
                     "correct (y/n)", "right family if wrong"]) as write:
        for item in sorted(sample, key=lambda x: x["family"]):
            write(item)
    total = Counter()
    for c in counts.values():
        total.update(c)
    log = {"input": str(IN), "output": str(OUT_DIR / "jobs.csv"), "rows": n, "families": FAMILIES,
           "by_family": {f or "(unlabelled)": total[f] for f in FAMILIES + [""]},
           "by_source": {s: {f or "(unlabelled)": c[f] for f in FAMILIES + [""]} for s, c in counts.items()},
           "label_from": {s: dict(c) for s, c in via.items()}, **timer.stamp()}
    write_log(OUT_DIR / "label_log.json", log)
    return log


if __name__ == "__main__":
    main()
