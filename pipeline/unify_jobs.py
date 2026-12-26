#!/usr/bin/env python3
"""Step 02 (J1): put the jobs of all sources into one table with the same columns. Run it with
`python -m pipeline.unify_jobs`. Every row is kept, and columns ending in _raw hold the value as the
source gave it.
"""
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from collectors.cvs import html_to_text
from pipeline.convert_to_csv import cell

IN_DIR = Path("data/preprocessed/jobs/01_csv")  # folder with the CSV files of step 01
OUT_DIR = Path("data/preprocessed/jobs/02_unified")  # output folder

COLUMNS = [  # columns of the unified table
    "job_id", "source", "source_id", "company_key", "company_name", "title", "description",
    "department_raw", "team_raw", "location_raw", "all_locations_raw", "city_raw", "region_raw",
    "country_raw", "workplace_type_raw", "is_remote_raw", "employment_type_raw",
    "salary_min", "salary_max", "salary_currency", "salary_interval_raw",
    "posted_at", "updated_at", "url", "is_listed", "scraped_at",
]
DATE_COLUMNS = ("posted_at", "updated_at", "scraped_at")  # columns changed to UTC

csv.field_size_limit(sys.maxsize)


def js(text):
    """Usage: Read a JSON cell.
    Input: text (JSON or "").
    Output: the value, or None if the cell is empty.
    """
    return json.loads(text) if text else None


def to_utc(value):
    """Usage: Change a date to UTC.
    Input: value (ISO date or milliseconds).
    Output: "YYYY-MM-DDTHH:MM:SSZ", "" if empty, or None if it cannot be read.
    """
    if value in ("", None):
        return ""
    text = str(value)
    try:
        if text.isdigit():
            moment = datetime.fromtimestamp(int(text) / 1000, timezone.utc)
        else:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, OverflowError, OSError):
        return None
    if moment.tzinfo is None:
        return None  # no time zone given, so converting would be a guess
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def from_greenhouse(r):
    """Usage: Map a Greenhouse row to the unified columns.
    Input: r (row).
    Output: a dict.
    """
    return {
        "source_id": r["id"], "company_key": r["board"], "company_name": r["company"],
        "title": r["title"], "description": r["description"],
        "department_raw": r["department"], "location_raw": r["location"],
        "posted_at": r["first_published"], "updated_at": r["updated_at"],
        "url": r["url"], "scraped_at": r["scraped_at"],
    }


def plain_or_html(r, plain, html):
    """Usage: Get a text field, or its HTML version if the text is empty.
    Input: r (row), plain (text field), html (HTML field).
    Output: plain text.
    """
    return (r.get(plain) or "").strip() or html_to_text(r.get(html) or "")


def lever_description(r):
    """Usage: Join the parts of a Lever description into one text.
    Input: r (row).
    Output: the full description.
    """
    parts = [plain_or_html(r, "descriptionPlain", "description")]
    for section in js(r.get("lists")) or []:
        heading = (section.get("text") or "").strip()
        items = [f"- {line}" for line in html_to_text(section.get("content") or "").splitlines()]
        parts.append("\n".join(([heading] if heading else []) + items))
    parts.append(plain_or_html(r, "additionalPlain", "additional"))
    return "\n\n".join(p for p in parts if p)


def from_lever(r):
    """Usage: Map a Lever row to the unified columns.
    Input: r (row).
    Output: a dict.
    """
    cats = js(r["categories"]) or {}
    salary = js(r["salaryRange"]) or {}
    return {
        "source_id": r["id"], "company_key": r["_key"], "title": r["text"],
        "description": lever_description(r),
        "department_raw": cats.get("department"), "team_raw": cats.get("team"),
        "location_raw": cats.get("location"), "all_locations_raw": cats.get("allLocations"),
        "country_raw": r["country"], "workplace_type_raw": r["workplaceType"],
        "employment_type_raw": cats.get("commitment"),
        "salary_min": salary.get("min"), "salary_max": salary.get("max"),
        "salary_currency": salary.get("currency"), "salary_interval_raw": salary.get("interval"),
        "posted_at": r["createdAt"], "url": r["hostedUrl"], "scraped_at": r["_scraped_at"],
    }


def from_ashby(r):
    """Usage: Map an Ashby row to the unified columns.
    Input: r (row).
    Output: a dict.
    """
    address = (js(r["address"]) or {}).get("postalAddress") or {}
    secondary = [s.get("location") for s in js(r["secondaryLocations"]) or [] if s.get("location")]
    locations = ([r["location"]] if r["location"] else []) + secondary
    components = (js(r["compensation"]) or {}).get("summaryComponents") or []
    salary = next((c for c in components if c.get("compensationType") == "Salary"), {})
    return {
        "source_id": r["id"], "company_key": r["_key"], "title": r["title"],
        "description": r["descriptionPlain"],
        "department_raw": r["department"], "team_raw": r["team"],
        "location_raw": r["location"], "all_locations_raw": locations or None,
        "city_raw": address.get("addressLocality"), "region_raw": address.get("addressRegion"),
        "country_raw": address.get("addressCountry"),
        "workplace_type_raw": r["workplaceType"], "is_remote_raw": r["isRemote"],
        "employment_type_raw": r["employmentType"],
        "salary_min": salary.get("minValue"), "salary_max": salary.get("maxValue"),
        "salary_currency": salary.get("currencyCode"), "salary_interval_raw": salary.get("interval"),
        "posted_at": r["publishedAt"], "url": r["jobUrl"], "is_listed": r["isListed"],
        "scraped_at": r["_scraped_at"],
    }


MAPPERS = {  # source -> function that maps its rows
    "greenhouse": from_greenhouse, "lever": from_lever, "ashby": from_ashby}


def unify(in_dir=IN_DIR, out_dir=OUT_DIR, sources=tuple(MAPPERS)):
    """Usage: Write the unified table and its log.
    Input: in_dir (input folder), out_dir (output folder), sources (names to include).
    Output: the log as a dict; raises ValueError if a job id repeats.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path, part = out_dir / "jobs.csv", out_dir / "jobs.csv.part"
    started = time.time()
    seen, log = set(), {"sources": {}}
    with open(part, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(COLUMNS)
        for source in sources:
            stats = {"rows_in": 0, "rows_out": 0, "empty_cells": Counter(), "dates_kept_as_is": Counter()}
            with open(Path(in_dir) / f"{source}.csv", encoding="utf-8", newline="") as f:
                for raw in csv.DictReader(f):
                    stats["rows_in"] += 1
                    row = MAPPERS[source](raw)
                    row["source"] = source
                    row["job_id"] = f"{source}:{row['source_id']}"
                    if row["job_id"] in seen:
                        raise ValueError(f"duplicate job_id {row['job_id']}")
                    seen.add(row["job_id"])
                    for column in DATE_COLUMNS:
                        converted = to_utc(row.get(column))
                        if converted is None:
                            stats["dates_kept_as_is"][column] += 1
                        else:
                            row[column] = converted
                    values = [cell(row.get(c)) for c in COLUMNS]
                    stats["empty_cells"].update(c for c, v in zip(COLUMNS, values) if v == "")
                    writer.writerow(values)
                    stats["rows_out"] += 1
            stats["empty_cells"] = {c: stats["empty_cells"][c] for c in COLUMNS if stats["empty_cells"][c]}
            stats["dates_kept_as_is"] = dict(stats["dates_kept_as_is"])
            log["sources"][source] = stats
            print(f"{source}: {stats['rows_out']} rows", file=sys.stderr, flush=True)
    os.replace(part, out_path)
    log.update(total_rows=len(seen), columns=COLUMNS, output=str(out_path),
               seconds=round(time.time() - started, 1),
               finished=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (out_dir / "unify_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    return log


if __name__ == "__main__":
    unify()
