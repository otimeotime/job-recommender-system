#!/usr/bin/env python3
"""Collect job postings from the public Lever API. Run it with
`python -m collectors.lever --boards-file collectors/boards/lever.txt`. Board names are
case-sensitive.
"""
import argparse
from urllib.parse import quote

from collectors.common import fetch_json, make_session, read_tokens, run_boards

HOSTS = {  # region -> server; EU companies are on their own server
    "global": "https://api.lever.co", "eu": "https://api.eu.lever.co"}


def fetch_board(session, token):
    """Usage: Download all jobs of one company, trying each server in HOSTS.
    Input: session (web session), token (board name).
    Output: a list of jobs, or None if the board does not exist.
    """
    for region, host in HOSTS.items():
        jobs = fetch_json(session, f"{host}/v0/postings/{quote(token, safe='')}", {"mode": "json"})
        if jobs is not None:
            return [{"_region": region, **job} for job in jobs]
    return None


def main():
    """Usage: Read the command line and collect all boards. Input: none. Output: none."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boards", nargs="+", help="Lever site names")
    p.add_argument("--boards-file", help="Text file with one site name per line")
    p.add_argument("--delay", type=float, default=1.0, help="Seconds between companies (default 1.0)")
    p.add_argument("--fresh", action="store_true", help="Discard previous output and start over")
    args = p.parse_args()
    tokens = list(args.boards or [])
    if args.boards_file:
        tokens += read_tokens(args.boards_file)
    if not tokens:
        p.error("provide --boards or --boards-file")

    session = make_session()
    run_boards("lever", list(dict.fromkeys(tokens)), lambda t: fetch_board(session, t),
               delay=args.delay, fresh=args.fresh, group="jobs")


if __name__ == "__main__":
    main()
