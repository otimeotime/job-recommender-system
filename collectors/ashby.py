#!/usr/bin/env python3
"""Collect job postings from the public Ashby job board API. Run it with
`python -m collectors.ashby --boards-file collectors/boards/ashby.txt`.
"""
import argparse
from urllib.parse import quote

from collectors.common import fetch_json, make_session, read_tokens, run_boards

API_URL = "https://api.ashbyhq.com/posting-api/job-board/{token}"  # address of one company's job board


def fetch_board(session, token):
    """Usage: Download all jobs of one company.
    Input: session (web session), token (board name).
    Output: a list of jobs, or None if the board does not exist.
    """
    data = fetch_json(session, API_URL.format(token=quote(token, safe="")),
                      {"includeCompensation": "true"})
    if data is None:
        return None
    return data.get("jobs", [])


def main():
    """Usage: Read the command line and collect all boards. Input: none. Output: none."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boards", nargs="+", help="Ashby job board names")
    p.add_argument("--boards-file", help="Text file with one board name per line")
    p.add_argument("--delay", type=float, default=1.0, help="Seconds between companies (default 1.0)")
    p.add_argument("--fresh", action="store_true", help="Discard previous output and start over")
    args = p.parse_args()
    tokens = list(args.boards or [])
    if args.boards_file:
        tokens += read_tokens(args.boards_file)
    if not tokens:
        p.error("provide --boards or --boards-file")

    session = make_session()
    run_boards("ashby", list(dict.fromkeys(tokens)), lambda t: fetch_board(session, t),
               delay=args.delay, fresh=args.fresh, group="jobs")


if __name__ == "__main__":
    main()
