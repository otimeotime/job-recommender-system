#!/usr/bin/env python3
"""Step 08 (J7): save the final job table as Parquet with the right column types. Run it with
`python -m pipeline.finalize_jobs`. It also saves 1,000 random rows as CSV to look at.
"""
import random

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.stage import JOBS, Timer, read_rows, write_log

IN = JOBS / "07_labelled/jobs.csv"  # labelled job table, the input
OUT_DIR = JOBS / "08_final"  # output folder
TEXT = ["job_id", "source", "company_key", "company_name", "title", "description", "language",  # text columns
        "family", "family_from", "family_rule", "department_raw", "team_raw",
        "location_raw", "locations", "titles", "country", "region", "country_from", "country_raw",
        "workplace_type", "workplace_type_raw", "is_remote_raw", "employment_type", "employment_type_from",
        "employment_type_raw", "salary_currency", "salary_period", "salary_interval_raw", "url"]
NUMBERS = ["salary_min_year", "salary_max_year"]  # decimal number columns
INTS = ["n_postings", "posted_year"]  # whole number columns
DATES = ["posted_at", "scraped_at"]  # date columns
COLUMNS = [  # columns of the final table, in order
    "job_id", "source", "company_key", "company_name", "title", "description", "family",
    "family_from", "family_rule", "department_raw", "team_raw", "location_raw", "locations", "titles",
    "country", "region", "country_from", "country_raw", "workplace_type", "workplace_type_raw",
    "is_remote_raw", "employment_type", "employment_type_from", "employment_type_raw",
    "salary_min_year", "salary_max_year", "salary_currency", "salary_period", "salary_interval_raw",
    "posted_at", "posted_year", "scraped_at", "n_postings", "language", "url"]
BATCH = 20000  # rows written at a time


def to_frame(batch):
    """Usage: Make a table with the right column types.
    Input: batch (list of dicts).
    Output: a DataFrame.
    """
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
    """Usage: Write the final table, the sample and the log.
    Input: none.
    Output: the log as a dict.
    """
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
