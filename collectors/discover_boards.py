#!/usr/bin/env python3
"""Discover company board tokens from the Wayback Machine.

Greenhouse, Lever, and Ashby offer no "list all companies" endpoint. But each
company's careers page lives at <host>/<token>, and the Internet Archive's CDX
index records URLs it has seen. We list those URLs and extract the first path
segment.

Candidates are NOT guaranteed to be live boards (the index contains junk and
closed companies). The collectors skip 404 boards automatically.

Examples:
    python -m collectors.discover_boards                        # Greenhouse, board root pages only
    python -m collectors.discover_boards --deep                 # also mine job-page URLs (slower, more tokens)
    python -m collectors.discover_boards --source lever --deep  # writes collectors/boards/lever.txt
    python -m collectors.discover_boards --source ashby --deep  # writes collectors/boards/ashby.txt
"""
import argparse
import re
import sys
import time
from urllib.parse import unquote, urlsplit

import requests

CDX_URL = "https://web.archive.org/cdx/search/cdx"
COMMON_RESERVED = {"embed", "jobs", "api", "assets", "static", "favicon", "robots", "sitemap",
                   "login", "signup", "about"}
# keep_case: Lever site names are case-sensitive, so lowercasing would lose companies.
SOURCES = {
    "greenhouse": {
        "hosts": ["boards.greenhouse.io", "job-boards.greenhouse.io", "job-boards.eu.greenhouse.io"],
        "token_re": re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$"),
        "reserved": COMMON_RESERVED | {"v1", "boards", "job-boards"},
        "keep_case": False,
    },
    "lever": {
        "hosts": ["jobs.lever.co", "jobs.eu.lever.co"],
        "token_re": re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$"),
        "reserved": COMMON_RESERVED,
        "keep_case": True,
    },
    "ashby": {
        "hosts": ["jobs.ashbyhq.com"],
        "token_re": re.compile(r"^[a-z0-9][a-z0-9 _.-]{0,62}$"),
        "reserved": COMMON_RESERVED,
        "keep_case": False,
    },
}
# 32-character hex strings are job or asset IDs that appear where a company name would.
HEX_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")
# Build artifacts and site files that are not companies, e.g. root.<uuid> and ads.txt.
JUNK_RE = re.compile(r"^root\.|\.(txt|xml|json|html?|js|css|map|png|jpe?g|svg|ico)$", re.IGNORECASE)


def extract_token(url, source="greenhouse"):
    cfg = SOURCES[source]
    path = urlsplit(url).path
    seg = unquote(path.lstrip("/").split("/", 1)[0]).strip()
    if not cfg["keep_case"]:
        seg = seg.lower()
    if (seg.lower() in cfg["reserved"] or HEX_ID_RE.match(seg) or JUNK_RE.search(seg)
            or not cfg["token_re"].match(seg)):
        return None
    return seg


def cdx_pages(session, host, deep, page_size=20000, retries=4):
    """Yield URL lists, following the CDX resume key until exhausted."""
    params = {
        "url": f"{host}/*", "fl": "original", "collapse": "urlkey",
        "limit": page_size, "showResumeKey": "true",
    }
    if not deep:
        # Only board root pages, e.g. https://boards.greenhouse.io/stripe
        params["filter"] = [
            rf"original:https?://{re.escape(host)}/[^/?#]+/?",
            "!original:.*/(jobs|embed)/.*",
        ]
    resume = None
    while True:
        if resume:
            params["resumeKey"] = resume
        for attempt in range(1, retries + 1):
            try:
                resp = session.get(CDX_URL, params=params, timeout=180)
                if resp.status_code == 200:
                    break
                print(f"  HTTP {resp.status_code}, retry {attempt}/{retries}", file=sys.stderr)
            except requests.RequestException as exc:
                print(f"  {exc}, retry {attempt}/{retries}", file=sys.stderr)
            time.sleep(5 * attempt)
        else:
            raise RuntimeError(f"CDX query failed for {host}")

        lines = resp.text.split("\n")
        # With showResumeKey, the response ends with a blank line then the key.
        resume = None
        if "" in lines:
            idx = lines.index("")
            tail = [l for l in lines[idx + 1:] if l]
            lines = lines[:idx]
            resume = tail[0] if tail else None
        yield [l for l in lines if l]
        if not resume:
            return
        time.sleep(1.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=sorted(SOURCES), default="greenhouse", help="Job board platform")
    p.add_argument("--out", help="Output file, one token per line (default: collectors/boards/<source>.txt)")
    p.add_argument("--deep", action="store_true", help="Scan all URLs (incl. job pages) for more tokens; slower")
    args = p.parse_args()
    out = args.out or f"collectors/boards/{args.source}.txt"

    session = requests.Session()
    session.headers["User-Agent"] = "job-recommender-research/0.1"
    tokens = set()
    for host in SOURCES[args.source]["hosts"]:
        print(f"Scanning {host} ...", file=sys.stderr)
        for urls in cdx_pages(session, host, args.deep):
            before = len(tokens)
            for u in urls:
                t = extract_token(u, args.source)
                if t:
                    tokens.add(t)
            print(f"  {len(urls)} urls, {len(tokens) - before} new tokens ({len(tokens)} total)", file=sys.stderr)

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(tokens)) + "\n")
    print(f"Wrote {len(tokens)} candidate tokens to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
