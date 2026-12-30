#!/usr/bin/env python3
"""Collect the jobs again once a week and put them on the website. Run it once with
`python -m collectors.weekly`, or keep it running with `python -m collectors.weekly --schedule`
(every Monday at 02:00 UTC by default). Only Greenhouse and Lever are collected, no Ashby and no CVs.

One run, in data/weekly/<date>/:
  1. crawl       the Greenhouse and Lever collectors, both at once
  2. preprocess  the team's job steps 01-08 (convert, unify, clean, filter, dedup, normalize, label, finalize)
  3. load        the final table into the web database; Greenhouse and Lever jobs that are gone are closed,
                 and the data warehouse is rebuilt
  4. index       the TF-IDF index is rebuilt from the open jobs; the website picks it up by itself
A stopped run continues when it is started again on the same day.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository folder
WEEKLY_DIR = ROOT / "data" / "weekly"  # one folder per run
BOARDS = ROOT / "collectors" / "boards"  # board lists
SOURCES = ("greenhouse", "lever")  # sources collected each week
KEEP_RUNS = 2  # run folders kept; older ones are deleted, since the raw files are large
STEPS = ("crawl", "preprocess", "load", "index")
JOB_STEPS = ["pipeline.clean_jobs", "pipeline.filter_jobs", "pipeline.dedup_jobs",  # after unify
             "pipeline.normalize_jobs", "pipeline.label_jobs", "pipeline.finalize_jobs"]
FINAL = Path("data/preprocessed/jobs/08_final/jobs.parquet")  # final table, inside the run folder


def log(message):
    """Usage: Print a line with the time. Input: message. Output: none."""
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", file=sys.stderr, flush=True)


def python(args, cwd, wait=True):
    """Usage: Run a module of this repository with the same Python. Paths in the team's steps are
    relative ("data/raw", "data/preprocessed"), so running them inside the run folder keeps each
    run apart from the team's own data.
    Input: args (words after "python"), cwd (folder to run in), wait (False = return the process).
    Output: the process, or none; raises RuntimeError if it fails.
    """
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.Popen([sys.executable, *args], cwd=cwd, env=env)
    if not wait:
        return proc
    if proc.wait() != 0:
        raise RuntimeError(f"{' '.join(args)} failed with code {proc.returncode}")


def boards_file(source, run_dir, limit):
    """Usage: Give the board list of a source, cut to the first boards for a test run.
    Input: source, run_dir, limit (number of boards, None = all).
    Output: path of the list.
    """
    path = BOARDS / f"{source}.txt"
    if not limit:
        return path
    from collectors.common import read_tokens
    short = run_dir / f"boards_{source}.txt"
    short.write_text("\n".join(read_tokens(path)[:limit]) + "\n", encoding="utf-8")
    return short


def crawl(run_dir, limit=None):
    """Usage: Collect Greenhouse and Lever at the same time (different servers, so no extra load on
    either). Finished boards are skipped when a run is started again.
    Input: run_dir, limit (boards per source, None = all).
    Output: none.
    """
    out = {"greenhouse": ["--out", "data/raw/jobs/greenhouse/jobs.csv"], "lever": []}  # step 01 expects these files
    procs = {s: python(["-m", f"collectors.{s}", "--boards-file", str(boards_file(s, run_dir, limit)), *out[s]],
                       run_dir, wait=False) for s in SOURCES}
    failed = [s for s, p in procs.items() if p.wait() != 0]
    if failed:
        raise RuntimeError(f"collector failed: {', '.join(failed)}")


def preprocess(run_dir):
    """Usage: Run the team's job steps on the new raw files.
    Input: run_dir.
    Output: none.
    """
    python(["-m", "pipeline.convert_to_csv", *SOURCES, "--force"], run_dir)
    python(["-c", f"from pipeline.unify_jobs import unify; unify(sources={SOURCES!r})"], run_dir)
    for module in JOB_STEPS:
        log(module)
        python(["-m", module], run_dir)


def load(run_dir, close_missing=True):
    """Usage: Put the final table into the web database. Greenhouse and Lever jobs that are not in it
    any more have been taken down (or merged into another job), so they are closed.
    Input: run_dir, close_missing (False for a test run with few boards).
    Output: (jobs loaded, jobs closed).
    """
    import pandas as pd
    from sqlalchemy import select, update

    from api import dw, load_jobs
    from api.db import Job, SessionLocal

    path = run_dir / FINAL
    load_jobs.main([str(path)])
    kept = set(pd.read_parquet(path, columns=["job_id"]).job_id)
    closed = 0
    if close_missing and kept:
        with SessionLocal() as session:
            open_ids = session.scalars(select(Job.job_id).where(Job.source.in_(SOURCES), Job.is_active.is_(True))).all()
            gone = [j for j in open_ids if j not in kept]
            for start in range(0, len(gone), 500):  # SQLite limits the values of one query
                session.execute(update(Job).where(Job.job_id.in_(gone[start:start + 500])).values(is_active=False))
            session.commit()
            closed = len(gone)
        dw.rebuild()
    return len(kept), closed


def index():
    """Usage: Rebuild the TF-IDF index from the open jobs of the web database. The files are written
    to a temporary folder first and moved at the end, the meta file last, since the website reloads
    when that file changes.
    Input: none.
    Output: number of jobs in the index.
    """
    from sqlalchemy import select

    from api.db import Job, SessionLocal
    from recommender.tfidf import model

    def jobs():
        """Usage: Read the open jobs. Input: none. Output: yields (job text, dict of job fields)."""
        columns = [getattr(Job, c) for c in model.META_COLUMNS] + [Job.description]
        with SessionLocal() as session:
            for row in session.execute(select(*columns).where(Job.is_active.is_(True)).order_by(Job.job_id)).yield_per(5000):
                meta = {c: getattr(row, c) for c in model.META_COLUMNS}
                meta["snippet"] = (row.description or "")[:model.SNIPPET_CHARS]
                yield model.job_text(row.title, row.description), meta

    vectorizer, matrix, meta = model.build_index(jobs())
    folder = Path(model.MODEL_DIR)
    if not folder.is_absolute():
        folder = ROOT / folder
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        model.save_index(vectorizer, matrix, meta, tmp)
        for name in ("vectorizer.joblib", "jobs_matrix.npz", "jobs_meta.parquet"):
            os.replace(Path(tmp) / name, folder / name)
    return matrix.shape[0]


def clean_old_runs(keep=KEEP_RUNS):
    """Usage: Delete all but the newest run folders. Input: keep (folders kept). Output: none."""
    runs = sorted(p for p in WEEKLY_DIR.glob("20*") if p.is_dir())
    for old in runs[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
        log(f"deleted old run {old.name}")


def run(steps=STEPS, limit=None, day=None):
    """Usage: Do one weekly run and save its log in the run folder.
    Input: steps (which of STEPS to do), limit (boards per source, for a test), day (run folder name,
    default today).
    Output: the log as a dict.
    """
    os.chdir(ROOT)  # the web database and model paths are relative to the repository
    day = day or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    run_dir = WEEKLY_DIR / day
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {"run": day, "sources": list(SOURCES), "limit": limit, "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    started = time.time()
    try:
        if "crawl" in steps:
            log(f"crawl {', '.join(SOURCES)} -> {run_dir}")
            crawl(run_dir, limit)
        if "preprocess" in steps:
            log("preprocess")
            preprocess(run_dir)
        if "load" in steps:
            log("load into the web database")
            report["loaded"], report["closed"] = load(run_dir, close_missing=not limit)
        if "index" in steps:
            log("rebuild the TF-IDF index")
            report["indexed"] = index()
        report["status"] = "finished"
    except BaseException as exc:
        report["status"] = f"failed: {exc}" if isinstance(exc, Exception) else "interrupted"
        raise
    finally:
        report["minutes"] = round((time.time() - started) / 60, 1)
        (run_dir / "weekly_log.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        log(json.dumps(report))
    clean_old_runs()
    return report


def next_time(now, weekday, hour):
    """Usage: Find the next run time.
    Input: now (UTC time), weekday (0 = Monday), hour (UTC).
    Output: the UTC time of the next run.
    """
    when = now.replace(hour=hour, minute=0, second=0, microsecond=0) + timedelta(days=(weekday - now.weekday()) % 7)
    return when if when > now else when + timedelta(days=7)


def schedule(weekday, hour, **options):
    """Usage: Run once a week, for ever. A failed run is logged and the next week is tried again.
    Input: weekday (0 = Monday), hour (UTC), options (passed to run).
    Output: none.
    """
    while True:
        when = next_time(datetime.now(timezone.utc), weekday, hour)
        log(f"next run at {when:%Y-%m-%d %H:%M} UTC")
        time.sleep(max((when - datetime.now(timezone.utc)).total_seconds(), 0))
        try:
            run(**options)
        except Exception as exc:  # keep the schedule going
            log(f"run failed: {exc}")


def main(argv=None):
    """Usage: Read the command line. Input: argv (default the real one). Output: none."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--schedule", action="store_true", help="keep running and start a run every week")
    p.add_argument("--weekday", type=int, default=0, help="day of the scheduled run, 0 = Monday (default)")
    p.add_argument("--hour", type=int, default=2, help="hour of the scheduled run, UTC (default 2)")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS), help="steps to do (default all)")
    p.add_argument("--limit", type=int, help="only the first N boards of each source, for a test run")
    args = p.parse_args(argv)
    options = {"steps": args.steps, "limit": args.limit}
    if args.schedule:
        schedule(args.weekday, args.hour, **options)
    else:
        run(**options)


if __name__ == "__main__":
    main()
