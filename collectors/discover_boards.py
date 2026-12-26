#!/usr/bin/env python3
"""Find company board names in the Wayback Machine, because the job sites have no list of companies.
Run it with `python -m collectors.discover_boards --source lever --deep`; it writes
collectors/boards/<source>.txt. Some names found are no longer in use, and the collectors skip them.
"""
import argparse
import re
import sys
import time
from urllib.parse import unquote, urlsplit

import requests

CDX_URL = "https://web.archive.org/cdx/search/cdx"  # Wayback Machine search address
COMMON_RESERVED = {  # URL parts that are never a company name
    "embed", "jobs", "api", "assets", "static", "favicon", "robots", "sitemap",
    "login", "signup", "about"}
SOURCES = {  # settings per job site (keep_case: names are case-sensitive)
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
HEX_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")  # finds job or file ids, which are not company names
JUNK_RE = re.compile(  # finds site files such as ads.txt, which are not company names
    r"^root\.|\.(txt|xml|json|html?|js|css|map|png|jpe?g|svg|ico)$", re.IGNORECASE)


def extract_token(url, source="greenhouse"):
    """Usage: Get the company name from a job board URL.
    Input: url, source (job site).
    Output: the name, or None if the URL has no valid name.
    """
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
    """Usage: Search the Wayback Machine for URLs of one site, page by page.
    Input: session (web session), host (site), deep (True = include job pages), page_size (URLs per
    page), retries.
    Output: yields lists of URLs.
    """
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
    """Usage: Read the command line, collect the names and save them. Input: none. Output: none."""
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
