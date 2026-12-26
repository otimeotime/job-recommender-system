#!/usr/bin/env python3
"""Step 01: turn every raw file into CSV without changing the values. Run it with
`python -m pipeline.convert_to_csv`, or add a source name and --force to redo one source. Each file
is compared with its source before it is saved.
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

RAW = Path("data/raw")  # folder with the raw data, the input
OUT = Path("data/preprocessed")  # base folder of the output
STAGE = "01_csv"  # folder name of this step

csv.field_size_limit(sys.maxsize)

JSONL_SOURCES = {  # source -> (kind, file), to convert
    "lever": ("jobs", "jobs/lever/jobs.jsonl"),
    "ashby": ("jobs", "jobs/ashby/jobs.jsonl"),
    "enhancv": ("cv", "cv/enhancv/cvs.jsonl"),
    "hireitpeople": ("cv", "cv/hireitpeople/cvs.jsonl"),
}
CSV_SOURCES = {"greenhouse": ("jobs", "jobs/greenhouse/jobs.csv")}  # sources that are already CSV, only copied


def cell(value):
    """Usage: Turn a value into text for a CSV cell.
    Input: value (any type).
    Output: the text; None becomes "", lists and dicts become JSON.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def read_jsonl(path):
    """Usage: Read a JSONL file line by line.
    Input: path (the file).
    Output: yields one dict per line.
    """
    with open(path, encoding="utf-8", newline="\n") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def discover_columns(path):
    """Usage: Find all fields in a JSONL file.
    Input: path (the file).
    Output: (list of fields, number of rows).
    """
    columns, rows = {}, 0
    for row in read_jsonl(path):
        columns.update(dict.fromkeys(row))
        rows += 1
    return list(columns), rows


def verify(src, csv_path, columns):
    """Usage: Check that a CSV file has the same values as its source.
    Input: src (JSONL file), csv_path (CSV file), columns (expected columns).
    Output: the number of rows; raises ValueError if something differs.
    """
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
    """Usage: Convert a JSONL file to CSV and check it.
    Input: src (input file), dst (output file).
    Output: a dict with method, rows_in, rows_out and columns.
    """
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
    """Usage: Copy a CSV file and check it.
    Input: src (input file), dst (output file).
    Output: a dict with method, rows_in, rows_out and columns.
    """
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
    """Usage: Convert one source and log it.
    Input: name (source), kind ("jobs" or "cv"), src (input file), dst_dir (output folder), action
    (convert_jsonl or copy_csv).
    Output: the log entry as a dict.
    """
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
    """Usage: Read the command line and convert the chosen sources. Input: none. Output: none."""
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
