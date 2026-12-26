"""Load the final job table into the web database and rebuild the data warehouse.
Run it with `python -m api.load_jobs`; it adds new jobs, updates existing ones and removes the demo
jobs. Another file, such as jobs_sample.csv, can be given after the command.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, insert

from api import dw
from api.db import Job, SessionLocal, init_db

DEFAULT = Path("data/preprocessed/jobs/08_final/jobs.parquet")  # final job table, the input
# text columns, saved as "" when empty
TEXT = ["source", "company_key", "company_name", "title", "description", "family", "department_raw",
        "location_raw", "country", "region", "workplace_type", "employment_type", "salary_currency", "url"]
BATCH = 5000  # jobs saved at a time


def value(v):
    """Usage: Turn the empty values of pandas into None.
    Input: v (any value).
    Output: the value, or None if it is empty.
    """
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return None
    return v


def to_job(row):
    """Usage: Turn a row of the job table into a row of the web database.
    Input: row (dict of column -> value).
    Output: a dict of column -> value.
    """
    locations = value(row.get("locations"))
    try:
        locations = json.loads(locations) if isinstance(locations, str) else list(locations or [])
    except json.JSONDecodeError:
        locations = [locations]
    posted = value(row.get("posted_at"))
    job = {c: value(row.get(c)) or "" for c in TEXT}
    job["workplace_type"] = job["workplace_type"] or "unknown"
    job["employment_type"] = job["employment_type"] or "unknown"
    return dict(job, job_id=row["job_id"], locations=locations,
                salary_min_year=value(row.get("salary_min_year")), salary_max_year=value(row.get("salary_max_year")),
                posted_at=pd.Timestamp(posted).to_pydatetime() if posted is not None else None,
                n_postings=int(value(row.get("n_postings")) or 1), is_active=True)


def main(argv=None):
    """Usage: Load the job table.
    Input: argv (command line words, default the real ones).
    Output: none.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", nargs="?", default=str(DEFAULT))
    args = parser.parse_args(argv)
    path = Path(args.path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Get preprocessed_final.zip from the team folder (see README).")

    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    init_db()
    with SessionLocal() as session:
        removed = session.execute(delete(Job).where(Job.source == "demo")).rowcount
        rows = frame.to_dict("records")
        for start in range(0, len(rows), BATCH):
            batch = [to_job(row) for row in rows[start:start + BATCH]]
            session.execute(delete(Job).where(Job.job_id.in_([j["job_id"] for j in batch])))
            session.execute(insert(Job), batch)
            session.commit()
            print(f"{min(start + BATCH, len(rows)):,} / {len(rows):,}")
    print(f"Loaded {len(rows):,} jobs from {path}; removed {removed} demo jobs")
    print(f"Warehouse rebuilt: {dw.rebuild():,} job postings")


if __name__ == "__main__":
    main()
