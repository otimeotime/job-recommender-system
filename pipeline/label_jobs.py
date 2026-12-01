#!/usr/bin/env python3
"""Stage 07 (J6): give each job a field ("job family") from its title, then its department.

Reads  data/preprocessed/jobs/06_normalized/jobs.csv
Writes data/preprocessed/jobs/07_labelled/jobs.csv, label_log.json and
       label_check_sample.csv (random labelled jobs for checking the rules by hand)

Columns added:
  family       one of pipeline/families.py FAMILIES, or "" when no rule matched
  family_from  title | department | title+department | ""
  family_rule  the words that decided it (so a wrong label can be traced to its rule)

Order of evidence:
  1. Title rules (pipeline/families.py).
  2. If the title only matched the generic word "engineer"/"engineering", the department or team
     decides between software and other engineering ("Platform", "Software", "Data" -> software),
     unless the department names hardware work ("Hardware Platform", "Mechanical", "Test").
  3. If the title matched nothing, the same rules are tried on the department, then the team.
     Departments with no meaning ("Other", "All Departments", "222") match no rule and stay "".

    python -m pipeline.label_jobs
"""
import random
import re
from collections import Counter, defaultdict
from itertools import chain

from pipeline.families import FAMILIES, family_of
from pipeline.stage import JOBS, Timer, progress, read_rows, row_writer, write_log

IN = JOBS / "06_normalized/jobs.csv"
OUT_DIR = JOBS / "07_labelled"
SOFTWARE_DEPT_RE = re.compile(r"software|platform|infrastructure|backend|frontend|front-end|back-end|web|mobile|"
                              r"product engineering|\bit\b|devops|security|cloud|r&d engineering|engineering$", re.I)
DATA_DEPT_RE = re.compile(r"\bdata\b|\bai\b|machine learning|\bml\b|research", re.I)
HARDWARE_DEPT_RE = re.compile(r"hardware|mechanical|electrical|manufactur|\btest\b|avionics|propulsion", re.I)
GENERIC = {"engineer", "engineering"}
SAMPLE_SIZE = 200
SEED = 8  # first check used seed 7; a new seed gives a fresh sample after the rule fixes


def label(row):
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
