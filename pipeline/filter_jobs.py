#!/usr/bin/env python3
"""Stage 04 (J3): remove rows that are not real, usable job postings.

Reads  data/preprocessed/jobs/03_clean/jobs.csv
Writes data/preprocessed/jobs/04_filtered/jobs.csv      kept rows, plus a `language` column
       data/preprocessed/jobs/04_filtered/removed.csv   every removed row with its reason
       data/preprocessed/jobs/04_filtered/filter_log.json

Each row gets the first reason that applies, checked in this order:
  1. demo_board     the whole company board is a demo, sandbox or test account (list below,
                    each one checked by reading its postings)
  2. test_posting   the title or description says it is a test, template or placeholder
  3. not_a_job      talent pools, general/open applications, "future opportunities" and
                    similar posts that collect CVs without a specific open job
  4. unlisted       Ashby marks the job as not publicly listed
  5. too_short      description shorter than MIN_CHARS characters after cleaning (includes empty)
  6. not_english    description is mostly in another language (pipeline/text.py, guess_language)

    python -m pipeline.filter_jobs
"""
import re
from collections import Counter, defaultdict
from itertools import chain

from pipeline.stage import JOBS, Timer, progress, read_rows, row_writer, write_log
from pipeline.text import guess_language

IN = JOBS / "03_clean/jobs.csv"
OUT_DIR = JOBS / "04_filtered"
MIN_CHARS = 200
KEEP_LANGUAGES = {"en", "unknown"}  # "unknown" = too few common words to tell; such texts are short

# source:company_key -> what we saw when reading the board's postings (2026-12-02).
DEMO_BOARDS = {
    "lever:levertest": "Lever's own test board ('# Test Job 123')",
    "lever:leverdemo": "Lever demo board ('This is a test')",
    "lever:leverdemo-8": "Lever demo board ('[TEMPLATE]', 'This is a test')",
    "lever:leverdemo193": "Lever demo board ('Lorem ipsum')",
    "lever:leverdemo956": "Lever demo board (Lever's own 2019 sample postings)",
    "lever:leverdemo93321": "Lever demo board ('Ice cream eater', 'test test test')",
    "lever:salesdemo-jr": "Lever sales demo board (Lever's own 2019 sample postings)",
    "greenhouse:examplecorpsandbox": "Greenhouse sandbox ('01. Marketing Template', template intro text)",
    "greenhouse:example": "Greenhouse example board ('DemoCORP', Latin filler text)",
    "greenhouse:seisandbox": "Sandbox copy of 2022 postings",
    "greenhouse:builtinintegrationsandbox": "Integration sandbox ('Test Job RISE-5099')",
    "greenhouse:testcanonical123": "Test board ('Req Framework Test Job')",
    "greenhouse:studioghiblitest": "Test board ('FAKE JOB DO NOT APPLY')",
    "greenhouse:testestone": "Test board ('[TESTES] Inscrição')",
    "ashby:reteam": "Every description is framed by 'TEST BOARD'",
    "ashby:demo.uipath.com": "Demo organisation with 2024 sample postings",
    "ashby:demo.talentlink": "Demo organisation ('Example org is a leading software company')",
    "ashby:ashby-embed-demo-org": "Ashby demo organisation ('Example org ...')",
    "ashby:krakensandbox": "Sandbox ('Basic Job Template', 'Admin Assistant Testing')",
}

TEST_TITLE_RE = re.compile(
    r"\b(test|testing|dummy|fake|sample|demo)\s+(job|posting|position|role|req|requisition|opening|listing|post)\b"
    r"|^\W*(test|testing|teste|testes|dummy|draft)\W*\d*\W*$"
    r"|\[\s*(test|testes|template|draft|do not use)\s*\]|\(\s*(template|draft|do not use)\s*\)"
    r"|\bdo not (apply|use|delete)\b|\bplease ignore\b|\b(posting|job) template\b|^\W*template\b",
    re.I)
TEST_TEXT_RE = re.compile(
    r"^\W*TEST BOARD\b|lorem ipsum|\baliquam\b|\basdf|^\W*(this is a test|test test)\b|^\W*test( job)?\W*$",
    re.I)

NOT_A_JOB_RE = re.compile(
    r"talent (network|community|pool|pipeline|pools)(?!\s*(lead|manager|coordinator|specialist|partner|acquisition|&|and\b))"
    r"|general (application|applications|interest)|open (application|applications|resume submission)"
    r"|spontan|initiativbewerbung|candidature libre|speculative appl|speculatively"
    r"|expression of interest|express (your )?interest|future (opportunit|openings|roles|job|career)"
    r"|submit (your|a) (resume|cv|application)|resume drop|cv drop|don'?t see (a|the|what|your|an)"
    r"|apply anyway|not seeing|stay (connected|in touch)|join our talent|portfolio company role"
    r"|candidate registration|^\W*surprise us\b|^\W*(undefined|unsolicited|exploratory)\W",
    re.I)

REMOVED_COLUMNS = ["job_id", "source", "company_key", "title", "reason", "detail", "description_start"]


def reason_for(row):
    """Return (reason, detail) for a row that should be removed, or (None, language)."""
    title, text = row["title"], row["description"]
    board = f"{row['source']}:{row['company_key']}"
    if board in DEMO_BOARDS:
        return "demo_board", DEMO_BOARDS[board]
    m = TEST_TITLE_RE.search(title) or TEST_TEXT_RE.search(text[:2000])
    if m:
        return "test_posting", m.group(0)
    m = NOT_A_JOB_RE.search(title)
    if m:
        return "not_a_job", m.group(0)
    if row["is_listed"] == "False":
        return "unlisted", ""
    if len(text) < MIN_CHARS:
        return "too_short", str(len(text))
    language, hits = guess_language(text)
    if language not in KEEP_LANGUAGES:
        return "not_english", language
    return None, language


def main():
    timer = Timer()
    counts = defaultdict(Counter)
    languages = defaultdict(Counter)
    rows = read_rows(IN)
    first = next(rows)
    columns = list(first) + ["language"]
    with row_writer(OUT_DIR / "jobs.csv", columns) as keep, \
            row_writer(OUT_DIR / "removed.csv", REMOVED_COLUMNS) as drop:
        for n, row in enumerate(chain([first], rows), 1):
            source = row["source"]
            counts[source]["rows_in"] += 1
            reason, detail = reason_for(row)
            if reason == "not_english":
                languages[source][detail] += 1
            if reason:
                counts[source][reason] += 1
                drop({**row, "reason": reason, "detail": detail,
                      "description_start": row["description"][:300]})
            else:
                counts[source]["rows_out"] += 1
                row["language"] = detail
                keep(row)
            progress(n)
    total = Counter()
    for c in counts.values():
        total.update(c)
    log = {"input": str(IN), "output": str(OUT_DIR / "jobs.csv"), "min_chars": MIN_CHARS,
           "reasons_in_order": ["demo_board", "test_posting", "not_a_job", "unlisted", "too_short", "not_english"],
           "by_source": {s: dict(c) for s, c in counts.items()}, "total": dict(total),
           "not_english_languages": {s: dict(c.most_common()) for s, c in languages.items()},
           "demo_boards": DEMO_BOARDS, **timer.stamp()}
    write_log(OUT_DIR / "filter_log.json", log)
    return log


if __name__ == "__main__":
    main()
