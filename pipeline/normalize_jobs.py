#!/usr/bin/env python3
"""Stage 06 (J5): turn the sources' own field values into one short list of values each.

Reads  data/preprocessed/jobs/05_deduplicated/jobs.csv
Writes data/preprocessed/jobs/06_normalized/jobs.csv and normalize_log.json

New columns (the *_raw columns stay next to them):
  workplace_type   remote | hybrid | onsite | unknown
  employment_type  full_time | part_time | full_or_part_time | contract | internship | temporary | unknown
  employment_type_from  field (the source gave it) | title (found in the title) | "" (unknown)
  country          ISO 3166 two-letter code, or "" when it can't be told
  region           US state, Canadian province or Australian state code, when found
  country_from     field | location (parsed from location text with pipeline/geo.py) | ""
  salary_period    year | month | week | day | hour | one_time | other | ""
  salary_min_year, salary_max_year   salary converted to a yearly amount in its own currency
                   (hour x 2080, day x 260, week x 52, two weeks x 26, half month x 24, month x 12);
                   empty for one-time or unclear periods. Currencies are not converted.
  posted_year      year of posted_at

Rules never guess: when a value can't be read from the data it stays unknown.

    python -m pipeline.normalize_jobs
"""
import re
from collections import Counter, defaultdict
from itertools import chain

from pipeline.geo import COUNTRY_BY_NAME, HYBRID_RE, REMOTE_RE, country_from_text
from pipeline.stage import JOBS, Timer, progress, read_rows, row_writer, write_log

IN = JOBS / "05_deduplicated/jobs.csv"
OUT_DIR = JOBS / "06_normalized"
NEW_COLUMNS = ["workplace_type", "employment_type", "employment_type_from", "country", "region",
               "country_from", "salary_period", "salary_min_year", "salary_max_year", "posted_year"]

WORKPLACE = {"onsite": "onsite", "remote": "remote", "hybrid": "hybrid"}

EMPLOYMENT_RULES = [  # applied to the source's employment field; first match wins
    ("internship", r"\bintern(ship)?s?\b|\bco-?op\b|\bstagiair|\bpraktik|\bwerkstudent|\bestágio"),
    ("full_or_part_time", r"full[- ]?time\s*(or|/|&|and)\s*part[- ]?time|part[- ]?time\s*(or|/|&|and)\s*full[- ]?time"),
    ("temporary", r"\btemp(orary)?\b|\bseasonal\b|\bfixed[- ]term\b|\bcdd\b|\bper diem\b|\bprn\b|\bon[- ]call\b"),
    ("contract", r"\bcontract(or|ual)?\b|\bfreelanc|\b1099\b|\bindependent contractor\b|\bc2c\b"),
    ("part_time", r"part[- ]?time|\bparttime\b|temps partiel|teilzeit"),
    ("full_time", r"full[- ]?time|\bfulltime\b|\bpermanent\b|\bregular\b|\bcdi\b|temps plein|vollzeit|\bsalaried\b"),
]
EMPLOYMENT_RULES = [(label, re.compile(rx, re.I)) for label, rx in EMPLOYMENT_RULES]
TITLE_RULES = [  # stricter, for titles: only words that clearly state the type
    ("internship", r"\bintern(ship)?s?\b|\bco-?op\b|\bstagiaire?\b|\bpraktikant|\bwerkstudent|\bestágio"),
    ("part_time", r"\bpart[- ]?time\b"),
    ("contract", r"\bcontract(or)?\b|\bfreelance(r)?\b|\b1099\b"),
    ("temporary", r"\btemporary\b|\bseasonal\b|\bfixed[- ]term\b"),
]
TITLE_RULES = [(label, re.compile(rx, re.I)) for label, rx in TITLE_RULES]


SALARY_PERIOD = {
    "per-year-salary": "year", "1 YEAR": "year", "per-month-salary": "month", "1 MONTH": "month",
    "per-week-salary": "week", "1 WEEK": "week", "per-day-wage": "day", "1 DAY": "day",
    "per-hour-wage": "hour", "1 HOUR": "hour", "one-time": "one_time", "1 TIME": "one_time",
    "bi-week-salary": "two_weeks", "semi-month-salary": "half_month", "bi-month-salary": "other",
}
PER_YEAR = {"year": 1, "month": 12, "half_month": 24, "two_weeks": 26, "week": 52, "day": 260, "hour": 2080}


def employment_type(raw, title):
    for label, rx in EMPLOYMENT_RULES:
        if raw and rx.search(raw):
            return label, "field"
    for label, rx in TITLE_RULES:
        if rx.search(title or ""):
            return label, "title"
    return "unknown", ""


def workplace_type(row):
    raw = (row["workplace_type_raw"] or "").lower()
    if raw in WORKPLACE:
        return WORKPLACE[raw]
    if row["is_remote_raw"] == "True":
        return "remote"
    text = " ".join([row["location_raw"], row["title"], row["locations"]])
    if HYBRID_RE.search(text):
        return "hybrid"
    if REMOTE_RE.search(text):
        return "remote"
    return "unknown"


def country(row):
    raw = (row["country_raw"] or "").strip()
    if raw:
        code = raw.upper() if len(raw) == 2 and raw.isalpha() else COUNTRY_BY_NAME.get(raw.lower(), "")
        if code:
            region = ""
            if row["region_raw"]:
                _, region = country_from_text(f"{row['region_raw']}, {code}")
            return code, region, "field"
    for text in [row["location_raw"], row["city_raw"]]:
        code, region = country_from_text(text)
        if code:
            return code, region, "location"
    return "", "", ""


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def salary(row):
    period = SALARY_PERIOD.get(row["salary_interval_raw"], "other" if row["salary_interval_raw"] else "")
    low, high = number(row["salary_min"]), number(row["salary_max"])
    if low and high and low > high:
        low, high = high, low
    factor = PER_YEAR.get(period)
    yearly = lambda v: round(v * factor) if v and factor else None
    return period, yearly(low), yearly(high)


def normalize(row):
    row["workplace_type"] = workplace_type(row)
    row["employment_type"], row["employment_type_from"] = employment_type(row["employment_type_raw"], row["title"])
    row["country"], row["region"], row["country_from"] = country(row)
    row["salary_period"], row["salary_min_year"], row["salary_max_year"] = salary(row)
    row["posted_year"] = row["posted_at"][:4]
    return row


def main():
    timer = Timer()
    dist = defaultdict(lambda: defaultdict(Counter))
    unmatched_locations = Counter()
    rows = read_rows(IN)
    first = next(rows)
    with row_writer(OUT_DIR / "jobs.csv", list(first) + NEW_COLUMNS) as write:
        for n, row in enumerate(chain([first], rows), 1):
            normalize(row)
            s = row["source"]
            for col in ("workplace_type", "employment_type", "employment_type_from", "country_from",
                        "salary_period", "salary_currency", "posted_year"):
                dist[col][s][row[col]] += 1
            dist["country"][s][row["country"]] += 1
            dist["has_yearly_salary"][s][bool(row["salary_min_year"] or row["salary_max_year"])] += 1
            if not row["country"]:
                unmatched_locations[row["location_raw"]] += 1
            write(row)
            progress(n)
    log = {"input": str(IN), "output": str(OUT_DIR / "jobs.csv"), "rows": n, "new_columns": NEW_COLUMNS,
           "distributions": {col: {s: dict(c.most_common(25)) for s, c in by.items()} for col, by in dist.items()},
           "most_common_unmatched_locations": unmatched_locations.most_common(40), **timer.stamp()}
    write_log(OUT_DIR / "normalize_log.json", log)
    return log


if __name__ == "__main__":
    main()
