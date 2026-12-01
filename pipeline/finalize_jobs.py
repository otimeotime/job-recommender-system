#!/usr/bin/env python3
"""Stage 08 (J7): the final job table, with typed columns, saved as Parquet.

Reads  data/preprocessed/jobs/07_labelled/jobs.csv
Writes data/preprocessed/jobs/08_final/jobs.parquet       all columns below, typed
       data/preprocessed/jobs/08_final/jobs_sample.csv    1,000 random rows to open in a spreadsheet
       data/preprocessed/jobs/08_final/final_log.json

Columns that later stages no longer need are dropped here (they stay in the earlier stage files):
source_id, all_locations_raw, city_raw, region_raw, is_listed, salary_min, salary_max (the yearly
versions are kept), updated_at. The data dictionary is in docs/preprocessing_report.md.

    python -m pipeline.finalize_jobs
"""
import random

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.stage import JOBS, Timer, read_rows, write_log

IN = JOBS / "07_labelled/jobs.csv"
OUT_DIR = JOBS / "08_final"
TEXT = ["job_id", "source", "company_key", "company_name", "title", "description", "language",
        "family", "family_from", "family_rule", "department_raw", "team_raw",
        "location_raw", "locations", "titles", "country", "region", "country_from", "country_raw",
        "workplace_type", "workplace_type_raw", "is_remote_raw", "employment_type", "employment_type_from",
        "employment_type_raw", "salary_currency", "salary_period", "salary_interval_raw", "url"]
NUMBERS = ["salary_min_year", "salary_max_year"]
INTS = ["n_postings", "posted_year"]
DATES = ["posted_at", "scraped_at"]
COLUMNS = ["job_id", "source", "company_key", "company_name", "title", "description", "family",
           "family_from", "family_rule", "department_raw", "team_raw", "location_raw", "locations", "titles",
           "country", "region", "country_from", "country_raw", "workplace_type", "workplace_type_raw",
           "is_remote_raw", "employment_type", "employment_type_from", "employment_type_raw",
           "salary_min_year", "salary_max_year", "salary_currency", "salary_period", "salary_interval_raw",
           "posted_at", "posted_year", "scraped_at", "n_postings", "language", "url"]
BATCH = 20000


def to_frame(batch):
    df = pd.DataFrame(batch, columns=COLUMNS)
    for c in NUMBERS:
        df[c] = pd.to_numeric(df[c].replace("", None), errors="coerce").astype("float64")
    for c in INTS:
        df[c] = pd.to_numeric(df[c].replace("", None), errors="coerce").astype("Int64")
    for c in DATES:
        df[c] = pd.to_datetime(df[c].replace("", None), utc=True, errors="coerce")
    for c in TEXT:
        df[c] = df[c].astype("string")
    return df


def main():
    timer = Timer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    writer, batch, n = None, [], 0
    rng, sample, seen = random.Random(1), [], 0
    part = OUT_DIR / "jobs.parquet.part"
    for row in read_rows(IN):
        batch.append({c: row[c] for c in COLUMNS})
        seen += 1  # reservoir sample of 1,000 rows for jobs_sample.csv
        if len(sample) < 1000:
            sample.append(batch[-1])
        elif (j := rng.randrange(seen)) < 1000:
            sample[j] = batch[-1]
        if len(batch) == BATCH:
            table = pa.Table.from_pandas(to_frame(batch), preserve_index=False)
            writer = writer or pq.ParquetWriter(part, table.schema, compression="zstd")
            writer.write_table(table)
            n += len(batch)
            batch = []
    if batch:
        table = pa.Table.from_pandas(to_frame(batch), preserve_index=False)
        writer = writer or pq.ParquetWriter(part, table.schema, compression="zstd")
        writer.write_table(table)
        n += len(batch)
    writer.close()
    part.replace(OUT_DIR / "jobs.parquet")

    check = pd.read_parquet(OUT_DIR / "jobs.parquet", columns=["job_id", "source", "family", "country"])
    assert len(check) == n and check["job_id"].is_unique
    to_frame(sample).to_csv(OUT_DIR / "jobs_sample.csv", index=False)
    log = {"input": str(IN), "output": str(OUT_DIR / "jobs.parquet"), "rows": n, "columns": COLUMNS,
           "rows_by_source": check["source"].value_counts().to_dict(),
           "bytes": (OUT_DIR / "jobs.parquet").stat().st_size, **timer.stamp()}
    write_log(OUT_DIR / "final_log.json", log)
    return log


if __name__ == "__main__":
    main()
