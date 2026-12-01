#!/usr/bin/env python3
"""Stage 01: put every source into CSV, changing the format only.

Reads data/raw/ (never modified) and writes data/preprocessed/<kind>/01_csv/<source>.csv.
Nothing is cleaned, filtered, filled in, or dropped:

- Each JSON field becomes a column; a field missing from a row becomes an empty cell.
- Nested values (objects and lists) stay as JSON text in their cell.
- null becomes an empty cell, so it can't be told apart from an empty string afterwards.

Every written row is compared with its source row before the file gets its final name,
and each conversion is recorded in conversion_log.jsonl next to the output.

    python -m pipeline.convert_to_csv                # everything not yet converted
    python -m pipeline.convert_to_csv lever --force  # redo one source
"""
import argparse
import csv
import filecmp
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/preprocessed")
STAGE = "01_csv"

csv.field_size_limit(sys.maxsize)

JSONL_SOURCES = {
    "lever": ("jobs", "jobs/lever/jobs.jsonl"),
    "ashby": ("jobs", "jobs/ashby/jobs.jsonl"),
    "enhancv": ("cv", "cv/enhancv/cvs.jsonl"),
    "hireitpeople": ("cv", "cv/hireitpeople/cvs.jsonl"),
}
CSV_SOURCES = {"greenhouse": ("jobs", "jobs/greenhouse/jobs.csv")}  # already CSV: copied byte for byte


def cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def read_jsonl(path):
    with open(path, encoding="utf-8", newline="\n") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def discover_columns(path):
    """Every field in the file, in order of first appearance, plus the row count."""
    columns, rows = {}, 0
    for row in read_jsonl(path):
        columns.update(dict.fromkeys(row))
        rows += 1
    return list(columns), rows


def verify(src, csv_path, columns):
    """Raise ValueError unless the CSV holds exactly the expected cells for every source row."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != columns:
            raise ValueError(f"{csv_path}: header differs from the source fields")
        count = 0
        for row in read_jsonl(src):
            count += 1
            if next(reader, None) != [cell(row.get(c)) for c in columns]:
                raise ValueError(f"{csv_path}: row {count} differs from the source")
        if next(reader, None) is not None:
            raise ValueError(f"{csv_path}: more rows than the source")
    return count


def convert_jsonl(src, dst):
    """Write src as CSV at dst, verified. A failed run leaves no file at dst."""
    columns, rows = discover_columns(src)
    part = Path(f"{dst}.part")
    with open(part, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for row in read_jsonl(src):
            writer.writerow([cell(row.get(c)) for c in columns])
    verified_rows = verify(src, part, columns)
    os.replace(part, dst)
    return {"method": "converted", "rows_in": rows, "rows_out": verified_rows, "columns": columns}


def copy_csv(src, dst):
    """Copy an existing CSV, verified byte for byte."""
    part = Path(f"{dst}.part")
    shutil.copyfile(src, part)
    if not filecmp.cmp(src, part, shallow=False):
        raise ValueError(f"{part}: copy differs from {src}")
    with open(part, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        columns = next(reader)
        rows = sum(1 for _ in reader)
    os.replace(part, dst)
    return {"method": "copied", "rows_in": rows, "rows_out": rows, "columns": columns}


def run_source(name, kind, src, dst_dir, action):
    dst = dst_dir / f"{name}.csv"
    started = time.time()
    result = action(src, dst)
    entry = {"source": name, "kind": kind, "input": str(src), "output": str(dst),
             "bytes_in": src.stat().st_size, "bytes_out": dst.stat().st_size,
             "seconds": round(time.time() - started, 1), "verified": True,
             "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}
    with open(dst_dir / "conversion_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"{name}: {result['rows_out']} rows, {len(result['columns'])} columns, "
          f"{entry['bytes_out'] / 1e6:.0f} MB, {entry['seconds']}s", file=sys.stderr, flush=True)
    return entry


def main():
    every = {**JSONL_SOURCES, **CSV_SOURCES}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="*", help=f"Default: all of {', '.join(sorted(every))}")
    p.add_argument("--force", action="store_true", help="Redo sources that already have a CSV")
    args = p.parse_args()
    unknown = set(args.sources) - set(every)
    if unknown:
        p.error(f"unknown sources: {', '.join(sorted(unknown))}")

    for name in args.sources or every:
        kind, rel = every[name]
        dst_dir = OUT / kind / STAGE
        dst_dir.mkdir(parents=True, exist_ok=True)
        if (dst_dir / f"{name}.csv").exists() and not args.force:
            print(f"{name}: already converted, skipping", file=sys.stderr, flush=True)
            continue
        action = copy_csv if name in CSV_SOURCES else convert_jsonl
        run_source(name, kind, RAW / rel, dst_dir, action)


if __name__ == "__main__":
    main()
