#!/usr/bin/env python3
"""Build and maintain the project's PostgreSQL database.

Each teammate has their own local database. It is rebuilt from the same two sources, so every
copy ends up identical:
  - the schema: numbered SQL files in db/migrations/ (in git);
  - the data: the preprocessing outputs under data/preprocessed/ (shared outside git).

The connection comes from DATABASE_URL, set in the environment or in the project's .env file:
    DATABASE_URL=postgresql://jobrec:<password>@localhost:5432/jobrec

Commands:
    python -m db.manage migrate                  apply migrations not yet applied, in order
    python -m db.manage load                     (re)load all data tables from data/preprocessed/
    python -m db.manage check                    compare row counts with the pipeline logs
    python -m db.manage export-ratings --rater X write X's ratings to ratings/X.csv (commit it)
    python -m db.manage import-ratings           read every ratings/*.csv into the database
    python -m db.manage pack                     zip the data files `load` needs, to share with the team

A reload replaces the data tables only. Ratings are never deleted by it.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import psycopg
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
MIGRATIONS = ROOT / "db" / "migrations"
RATINGS_DIR = ROOT / "ratings"
JOBS = ROOT / "data" / "preprocessed" / "jobs"
CVS = ROOT / "data" / "preprocessed" / "cv"
csv.field_size_limit(sys.maxsize)

DATA_TABLES = ["job_merges", "removed_jobs", "jobs", "cvs", "companies", "families", "pipeline_runs"]
JOB_COLUMNS = [
    "job_id", "source", "company_id", "title", "description", "family", "family_from", "family_rule",
    "department_raw", "team_raw", "location_raw", "locations", "titles", "country", "region",
    "country_from", "country_raw", "workplace_type", "workplace_type_raw", "is_remote_raw",
    "employment_type", "employment_type_from", "employment_type_raw", "salary_min_year",
    "salary_max_year", "salary_currency", "salary_period", "salary_interval_raw", "posted_at",
    "posted_year", "scraped_at", "n_postings", "language", "url",
]
CV_COLUMNS = ["cv_id", "site", "url", "label_raw", "title", "family", "family_rule", "skills", "headline",
              "text", "text_title_hidden", "n_words", "dup_group", "n_pages"]
JSON_COLUMNS = {"locations", "titles", "skills"}
RATING_COLUMNS = ["cv_id", "job_id", "rater", "rating", "method", "note", "rated_at"]


def database_url():
    url = os.environ.get("DATABASE_URL")
    env_file = ROOT / ".env"
    if not url and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("DATABASE_URL="):
                url = line.split("=", 1)[1].strip().strip("'\"")
    if not url:
        raise SystemExit("DATABASE_URL is not set. Add it to .env (see .env.example and docs/database.md).")
    return url


def connect():
    return psycopg.connect(database_url())


def say(text):
    print(text, file=sys.stderr, flush=True)


# ---------- migrate ----------------------------------------------------------------------------

def migrate(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
                        version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())""")
    done = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    conn.commit()
    applied = []
    for path in sorted(MIGRATIONS.glob("*.sql")):
        if path.stem in done:
            continue
        with conn.transaction():  # each migration applies completely or not at all
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
        applied.append(path.stem)
        say(f"applied {path.stem}")
    if not applied:
        say("schema is up to date")
    return applied


def require_schema(conn):
    pending = {p.stem for p in MIGRATIONS.glob("*.sql")}
    try:
        pending -= {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    except psycopg.errors.UndefinedTable:
        conn.rollback()
    if pending:
        raise SystemExit(f"Run `python -m db.manage migrate` first (pending: {', '.join(sorted(pending))}).")


# ---------- load ---------------------------------------------------------------------------------

def blank_to_none(value):
    return None if value == "" else value


def json_text(value):
    if value in (None, ""):
        return "[]"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def load_families(cur):
    from pipeline.families import FAMILIES
    with cur.copy("COPY families (name, sort_order) FROM STDIN") as copy:
        for i, name in enumerate(FAMILIES, 1):
            copy.write_row((name, i))
    return len(FAMILIES)


def load_companies(cur, parquet):
    names = {}
    for batch in pq.ParquetFile(parquet).iter_batches(columns=["company_key", "company_name"], batch_size=50000):
        for key, name in zip(*batch.to_pydict().values()):
            if key not in names or (not names[key] and name):
                names[key] = name or None
    with cur.copy("COPY companies (company_key, display_name) FROM STDIN") as copy:
        for key in sorted(names):
            copy.write_row((key, names[key]))
    return dict(cur.execute("SELECT company_key, company_id FROM companies").fetchall())


def load_jobs(cur, parquet, company_ids):
    n = 0
    columns = [c if c != "company_id" else "company_key" for c in JOB_COLUMNS]
    with cur.copy(f"COPY jobs ({', '.join(JOB_COLUMNS)}) FROM STDIN") as copy:
        for batch in pq.ParquetFile(parquet).iter_batches(columns=columns, batch_size=5000):
            data = batch.to_pydict()
            for i in range(batch.num_rows):
                row = []
                for col in JOB_COLUMNS:
                    if col == "company_id":
                        row.append(company_ids[data["company_key"][i]])
                    elif col in JSON_COLUMNS:
                        row.append(json_text(data[col][i]))
                    elif col in ("title", "description"):
                        row.append(data[col][i])
                    else:
                        row.append(blank_to_none(data[col][i]))
                copy.write_row(row)
            n += batch.num_rows
            if n % 50000 < 5000:
                say(f"  jobs: {n:,}")
    return n


def load_cvs(cur, parquet):
    table = pq.read_table(parquet, columns=CV_COLUMNS).to_pydict()
    with cur.copy(f"COPY cvs ({', '.join(CV_COLUMNS)}) FROM STDIN") as copy:
        for i in range(len(table["cv_id"])):
            copy.write_row([json_text(table[c][i]) if c in JSON_COLUMNS
                            else table[c][i] if c in ("text", "text_title_hidden")
                            else blank_to_none(table[c][i]) for c in CV_COLUMNS])
    return len(table["cv_id"])


def load_csv(cur, path, table, columns):
    n = 0
    with open(path, encoding="utf-8", newline="") as f, \
            cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as copy:
        for row in csv.DictReader(f):
            copy.write_row([blank_to_none(row[c]) for c in columns])
            n += 1
    return n


def load_logs(cur):
    logs = sorted(JOBS.glob("*/*_log.json")) + [CVS / "cv_log.json"]
    with cur.copy("COPY pipeline_runs (stage, log) FROM STDIN") as copy:
        for path in logs:
            if path.exists():
                stage = f"{path.parent.parent.name}/{path.parent.name}" if path.parent != CVS else "cv/all"
                copy.write_row((stage, path.read_text(encoding="utf-8")))
    return len(logs)


def load(conn):
    require_schema(conn)
    jobs_file, cvs_file = JOBS / "08_final" / "jobs.parquet", CVS / "06_final" / "cvs.parquet"
    for path in (jobs_file, cvs_file):
        if not path.exists():
            raise SystemExit(f"Missing {path.relative_to(ROOT)}. Run the pipeline or copy the shared data first.")
    started = time.time()
    counts = {}
    with conn.transaction(), conn.cursor() as cur:  # all or nothing: a failed load keeps the old data
        cur.execute(f"TRUNCATE {', '.join(DATA_TABLES)} RESTART IDENTITY")
        counts["families"] = load_families(cur)
        say("loading companies ...")
        company_ids = load_companies(cur, jobs_file)
        counts["companies"] = len(company_ids)
        say("loading jobs (the search column is computed as rows arrive; this is the slow part) ...")
        counts["jobs"] = load_jobs(cur, jobs_file, company_ids)
        counts["cvs"] = load_cvs(cur, cvs_file)
        counts["removed_jobs"] = load_csv(cur, JOBS / "04_filtered" / "removed.csv", "removed_jobs",
                                          ["job_id", "source", "company_key", "title", "reason", "detail",
                                           "description_start"])
        counts["job_merges"] = load_csv(cur, JOBS / "05_deduplicated" / "merge_map.csv", "job_merges",
                                        ["job_id", "kept_job_id", "match"])
        counts["pipeline_runs"] = load_logs(cur)
    conn.execute("ANALYZE")
    conn.commit()
    say(f"loaded in {time.time() - started:.0f} s: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    return counts


# ---------- check ------------------------------------------------------------------------------

def check(conn):
    """Compare table counts with the pipeline logs and report ratings that point at nothing."""
    require_schema(conn)
    final = json.loads((JOBS / "08_final" / "final_log.json").read_text())
    cv_log = json.loads((CVS / "cv_log.json").read_text())
    filt = json.loads((JOBS / "04_filtered" / "filter_log.json").read_text())
    dedup = json.loads((JOBS / "05_deduplicated" / "dedup_log.json").read_text())
    expected = {
        "jobs": final["rows"], "cvs": cv_log["C6_final"]["rows"],
        "removed_jobs": filt["total"]["rows_in"] - filt["total"]["rows_out"],
        "job_merges": dedup["rows_in"] - dedup["rows_out"],
    }
    ok = True
    for table, want in expected.items():
        got = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        ok &= got == want
        print(f"{'OK ' if got == want else 'BAD'} {table:<14} {got:>9,} (expected {want:,})")
    orphans = conn.execute("""SELECT count(*) FROM relevance_ratings r
                              WHERE NOT EXISTS (SELECT 1 FROM jobs j WHERE j.job_id = r.job_id)
                                 OR NOT EXISTS (SELECT 1 FROM cvs c WHERE c.cv_id = r.cv_id)""").fetchone()[0]
    total = conn.execute("SELECT count(*) FROM relevance_ratings").fetchone()[0]
    print(f"{'OK ' if not orphans else 'BAD'} ratings        {total:>9,} ({orphans} point at a job or CV not in the data)")
    return ok and not orphans


# ---------- pack -------------------------------------------------------------------------------

PACK_FILES = [
    "data/preprocessed/jobs/08_final/jobs.parquet",
    "data/preprocessed/jobs/04_filtered/removed.csv",
    "data/preprocessed/jobs/05_deduplicated/merge_map.csv",
    "data/preprocessed/cv/06_final/cvs.parquet",
    "data/preprocessed/cv/cv_log.json",
]


def pack():
    """Write data/db_inputs.zip: the final tables plus every stage log (a few hundred MB)."""
    import zipfile
    files = [ROOT / f for f in PACK_FILES] + sorted(JOBS.glob("*/*_log.json"))
    missing = [str(f.relative_to(ROOT)) for f in files if not f.exists()]
    if missing:
        raise SystemExit("Missing: " + ", ".join(missing))
    out = ROOT / "data" / "db_inputs.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    say(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.0f} MB, {len(files)} files). "
        "Share it privately; teammates unzip it in the project folder.")
    return out


# ---------- ratings ------------------------------------------------------------------------------

def export_ratings(conn, rater):
    rows = conn.execute(f"SELECT {', '.join(RATING_COLUMNS)} FROM relevance_ratings WHERE rater = %s "
                        "ORDER BY cv_id, job_id", (rater,)).fetchall()
    RATINGS_DIR.mkdir(exist_ok=True)
    path = RATINGS_DIR / f"{rater}.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(RATING_COLUMNS)
        for row in rows:
            writer.writerow(["" if v is None else v.isoformat() if hasattr(v, "isoformat") else v for v in row])
    say(f"wrote {len(rows)} ratings to {path.relative_to(ROOT)}")
    return len(rows)


def import_ratings(conn):
    n = 0
    with conn.transaction():
        for path in sorted(RATINGS_DIR.glob("*.csv")):
            with open(path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    # the newer rating wins when the same person rated the same pair twice
                    conn.execute(f"""
                        INSERT INTO relevance_ratings ({', '.join(RATING_COLUMNS)})
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (cv_id, job_id, rater) DO UPDATE SET
                            rating = EXCLUDED.rating, method = EXCLUDED.method,
                            note = EXCLUDED.note, rated_at = EXCLUDED.rated_at
                        WHERE EXCLUDED.rated_at > relevance_ratings.rated_at""",
                                 [blank_to_none(row[c]) for c in RATING_COLUMNS])
                    n += 1
    say(f"read {n} ratings from {RATINGS_DIR.relative_to(ROOT)}/")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["migrate", "load", "check", "export-ratings", "import-ratings", "pack"])
    p.add_argument("--rater", help="for export-ratings: whose ratings to write")
    args = p.parse_args()
    if args.command == "pack":
        pack()
        return
    with connect() as conn:
        if args.command == "migrate":
            migrate(conn)
        elif args.command == "load":
            load(conn)
        elif args.command == "check":
            sys.exit(0 if check(conn) else 1)
        elif args.command == "export-ratings":
            if not args.rater:
                p.error("export-ratings needs --rater")
            export_ratings(conn, args.rater)
        else:
            import_ratings(conn)


if __name__ == "__main__":
    main()
