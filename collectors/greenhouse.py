#!/usr/bin/env python3
"""Collect job postings from the public Greenhouse API. Run it with
`python -m collectors.greenhouse --boards-file collectors/boards/greenhouse.txt`. A stopped run
continues when the same command is run again; --fresh starts over.
"""
import argparse
import csv
import html
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API_URL = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs"  # address of one company's job board
DEFAULT_BOARDS = ["stripe", "airbnb", "discord", "databricks", "figma", "robinhood"]  # boards used when none are given

FIELDS = [  # columns of the CSV output
    "id", "board", "company", "title", "location", "department", "office",
    "url", "updated_at", "first_published", "requisition_id", "description",
    "scraped_at",
]


def html_to_text(raw: str) -> str:
    """Usage: Turn a job description from HTML into plain text.
    Input: raw (escaped HTML).
    Output: plain text.
    """
    if not raw:
        return ""
    text = html.unescape(raw)  # undo the outer escaping
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|h[1-6]|tr)>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "\n- ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def fetch_board(session, token, retries=3, timeout=30):
    """Usage: Download all jobs of one company.
    Input: session (web session), token (board name), retries, timeout (seconds).
    Output: a list of jobs, or None if the board does not exist.
    """
    url = API_URL.format(token=token)
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, params={"content": "true"}, timeout=timeout)
        except requests.RequestException as exc:
            print(f"  [{token}] network error ({exc}), attempt {attempt}/{retries}", file=sys.stderr)
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = int(resp.headers.get("Retry-After", 2 ** attempt))
            print(f"  [{token}] HTTP {resp.status_code}, retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json().get("jobs", [])
    raise RuntimeError(f"Failed to fetch board '{token}' after {retries} attempts")


def normalize(job, token, scraped_at):
    """Usage: Keep only the needed fields of a job.
    Input: job (raw job), token (board name), scraped_at (collection time).
    Output: a dict with the keys in FIELDS.
    """
    depts = [d.get("name") for d in job.get("departments") or [] if d.get("name")]
    offices = [o.get("name") for o in job.get("offices") or [] if o.get("name")]
    return {
        "id": job.get("id"),
        "board": token,
        "company": job.get("company_name") or token,
        "title": job.get("title"),
        "location": (job.get("location") or {}).get("name"),
        "department": "; ".join(depts),
        "office": "; ".join(offices),
        "url": job.get("absolute_url"),
        "updated_at": job.get("updated_at"),
        "first_published": job.get("first_published"),
        "requisition_id": job.get("requisition_id"),
        "description": html_to_text(job.get("content", "")),
        "scraped_at": scraped_at,
    }


def serialize(rows, fmt, write_header):
    """Usage: Turn rows into bytes for the output file.
    Input: rows (list of dicts), fmt ("jsonl" or "csv"), write_header (True = add the CSV header).
    Output: bytes.
    """
    if fmt == "jsonl":
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    if write_header:
        writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def load_progress(progress_path):
    """Usage: Read the progress file.
    Input: progress_path (the file).
    Output: (finished boards as a dict, end position of the last finished board).
    """
    done, offset = {}, 0
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 3 and parts[2].isdigit():  # ignore a torn final line
                done[parts[0]] = parts[1]
                offset = int(parts[2])
    return done, offset


def main():
    """Usage: Read the command line and collect all boards. Input: none. Output: none."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boards", nargs="+", help="Greenhouse board tokens (default: a small sample list)")
    p.add_argument("--boards-file", help="Text file with one board token per line (# for comments)")
    p.add_argument("--out", default="data/raw/jobs/greenhouse/jobs.jsonl", help="Output file path")
    p.add_argument("--format", choices=["jsonl", "csv"], help="Output format (default: from --out extension)")
    p.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between boards (default 1.0)")
    p.add_argument("--fresh", action="store_true", help="Ignore previous progress and overwrite the output")
    args = p.parse_args()

    tokens = list(args.boards or [])
    if args.boards_file:
        for line in Path(args.boards_file).read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if line:
                tokens.append(line)
    tokens = list(dict.fromkeys(t.lower() for t in tokens)) or DEFAULT_BOARDS

    fmt = args.format or ("csv" if args.out.lower().endswith(".csv") else "jsonl")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    progress_path = out.with_name(out.name + ".progress")

    # Resume: drop any half-written data after the last completed board.
    if args.fresh or not progress_path.exists():
        if out.exists() and not args.fresh:
            print(f"Note: {out} exists without a progress file; overwriting it.", file=sys.stderr)
        out.write_bytes(b"")
        progress_path.write_text("", encoding="utf-8")
    done, offset = load_progress(progress_path)
    with open(out, "r+b") as f:
        f.truncate(offset)
    if done:
        print(f"Resuming: {len(done)} boards already done, skipping them.", file=sys.stderr)

    session = requests.Session()
    session.headers["User-Agent"] = "job-recommender-research/0.1"
    scraped_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    todo = [t for t in tokens if t not in done]
    total_jobs = sum(int(n) for n in done.values() if n.isdigit())
    n_missing = 0
    with open(out, "ab") as data_f, open(progress_path, "a", encoding="utf-8") as prog_f:
        for i, token in enumerate(todo):
            print(f"[{i + 1}/{len(todo)}] {token}", end="", file=sys.stderr, flush=True)
            try:
                jobs = fetch_board(session, token)
            except RuntimeError as exc:
                # Not recorded as done, so the next run will retry it.
                print(f"  FAILED: {exc}", file=sys.stderr)
                continue
            rows = [normalize(j, token, scraped_at) for j in jobs or []]
            if jobs is None:
                n_missing += 1
                print("  not found (404)", file=sys.stderr)
            else:
                print(f"  {len(rows)} jobs", file=sys.stderr)
            if rows:
                data_f.write(serialize(rows, fmt, write_header=(data_f.tell() == 0)))
                data_f.flush()
                total_jobs += len(rows)
            # Record completion only after the data is written.
            prog_f.write(f"{token}\t{len(rows) if jobs is not None else 'NA'}\t{data_f.tell()}\n")
            prog_f.flush()
            if i < len(todo) - 1:
                time.sleep(args.delay)

    print(f"\nTotal in {out}: {total_jobs} jobs ({n_missing} boards not found this run)", file=sys.stderr)


if __name__ == "__main__":
    main()
