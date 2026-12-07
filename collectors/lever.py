#!/usr/bin/env python3
"""Collect job postings from Lever's public postings API.

API docs: https://github.com/lever/postings-api
Lever site names are case-sensitive, and EU customers live on a separate host, so
a name missing from the global host is retried on the EU host.

Example:
    python -m collectors.lever --boards-file collectors/boards/lever.txt
"""
import argparse
from urllib.parse import quote

from collectors.common import fetch_json, make_session, read_tokens, run_boards

HOSTS = {"global": "https://api.lever.co", "eu": "https://api.eu.lever.co"}


def fetch_board(session, token):
    for region, host in HOSTS.items():
        jobs = fetch_json(session, f"{host}/v0/postings/{quote(token, safe='')}", {"mode": "json"})
        if jobs is not None:
            return [{"_region": region, **job} for job in jobs]
    return None


def main():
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
