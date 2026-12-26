#!/usr/bin/env python3
"""Step 03 (J2): clean the text of every job. Run it with `python -m pipeline.clean_jobs`. No rows
are removed.
"""
from collections import Counter
from itertools import chain

from pipeline.stage import JOBS, Timer, progress, read_rows, row_writer, write_log
from pipeline.text import (ENTITY_RE, HTML_TAG_RE, INVISIBLE_RE, LINKEDIN_TAG_RE, MOJIBAKE,
                           STRAY_A_RE, URL_RE, clean_line, clean_text)

IN = JOBS / "02_unified/jobs.csv"  # unified job table, the input
OUT_DIR = JOBS / "03_clean"  # output folder
LINE_FIELDS = ("title", "department_raw", "team_raw", "location_raw", "company_name")  # fields cleaned as one line

CHECKS = {  # problem -> test that finds it, used to count fixes
    "html_tags": HTML_TAG_RE.search,
    "html_entities": ENTITY_RE.search,
    "broken_characters": lambda t: STRAY_A_RE.search(t) or "�" in t or any(m in t for m in MOJIBAKE),
    "invisible_characters": INVISIBLE_RE.search,
    "non_breaking_spaces": lambda t: "\u00a0" in t or "\u202f" in t,
    "urls": URL_RE.search,
    "linkedin_tags": LINKEDIN_TAG_RE.search,
}


def main():
    """Usage: Clean all jobs and write the log.
    Input: none.
    Output: the log as a dict.
    """
    timer = Timer()
    stats = {}
    rows = read_rows(IN)
    first = next(rows)
    with row_writer(OUT_DIR / "jobs.csv", list(first)) as write:
        for n, row in enumerate(chain([first], rows), 1):
            clean_row(row, stats)
            write(row)
            progress(n)
    for s in stats.values():
        s["fixes"] = dict(s["fixes"].most_common())
        s["field_changed"] = dict(s["field_changed"])
    log = {"input": str(IN), "output": str(OUT_DIR / "jobs.csv"), "rows_in": n, "rows_out": n,
           "by_source": stats, **timer.stamp()}
    write_log(OUT_DIR / "clean_log.json", log)
    return log


def clean_row(row, stats):
    """Usage: Clean one job in place and count what changed.
    Input: row (job as a dict), stats (counts per source, updated here).
    Output: none.
    """
    s = stats.setdefault(row["source"], {"rows": 0, "description_changed": 0, "chars_before": 0,
                                         "chars_after": 0, "fixes": Counter(), "field_changed": Counter()})
    s["rows"] += 1
    before = row["description"]
    for name, check in CHECKS.items():
        if before and check(before):
            s["fixes"][name] += 1
    after = clean_text(before)
    s["chars_before"] += len(before)
    s["chars_after"] += len(after)
    s["description_changed"] += after != before
    row["description"] = after
    for field in LINE_FIELDS:
        cleaned = clean_line(row[field])
        s["field_changed"][field] += cleaned != row[field]
        row[field] = cleaned


if __name__ == "__main__":
    main()
