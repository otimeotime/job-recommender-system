"""Shared code for the preprocessing steps: read and write CSV files row by row, write logs, and
show progress. Rows are streamed because the job files do not fit in memory.
"""
import csv
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

csv.field_size_limit(sys.maxsize)

JOBS = Path("data/preprocessed/jobs")  # folder of the job steps
CVS = Path("data/preprocessed/cv")  # folder of the CV steps


def read_rows(path):
    """Usage: Read a CSV file row by row.
    Input: path (the file).
    Output: yields one dict per row.
    """
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def cell(value):
    """Usage: Turn a value into text for a CSV cell.
    Input: value (any type).
    Output: the text; None becomes "", lists and dicts become JSON.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@contextmanager
def row_writer(path, columns):
    """Usage: Write a CSV file row by row. The file gets its final name only when it is complete.
    Input: path (the file), columns (column names).
    Output: yields a function that writes one dict.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        yield lambda row: writer.writerow([cell(row.get(c)) for c in columns])
    os.replace(part, path)


class Timer:
    """Measures how long a step takes."""

    def __init__(self):
        """Usage: Start the timer. Input: none. Output: none."""
        self.started = time.time()  # start time in seconds

    def stamp(self):
        """Usage: Get the time used so far.
        Input: none.
        Output: a dict with seconds and finished.
        """
        return {"seconds": round(time.time() - self.started, 1),
                "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def write_log(path, log):
    """Usage: Save a log as JSON.
    Input: path (the file), log (a dict).
    Output: none.
    """
    Path(path).write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def progress(n, every=50000, label="rows"):
    """Usage: Print a line every so many rows.
    Input: n (rows done), every (rows between lines), label (word after the number).
    Output: none.
    """
    if n % every == 0:
        print(f"  {n:,} {label}", file=sys.stderr, flush=True)
