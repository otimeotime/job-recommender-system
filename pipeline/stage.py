"""Small helpers for streaming a CSV stage: read rows, write rows, write the stage log.

Files are streamed row by row because the job files are 1-2 GB and the machine has ~7 GB RAM.
Outputs are written to a .part file and renamed at the end, so an interrupted run never
leaves a half-written file that looks finished.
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

JOBS = Path("data/preprocessed/jobs")
CVS = Path("data/preprocessed/cv")


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@contextmanager
def row_writer(path, columns):
    """Yield write(row_dict); the file appears under its final name only on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        yield lambda row: writer.writerow([cell(row.get(c)) for c in columns])
    os.replace(part, path)


class Timer:
    def __init__(self):
        self.started = time.time()

    def stamp(self):
        return {"seconds": round(time.time() - self.started, 1),
                "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def write_log(path, log):
    Path(path).write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def progress(n, every=50000, label="rows"):
    if n % every == 0:
        print(f"  {n:,} {label}", file=sys.stderr, flush=True)
