#!/usr/bin/env python3
"""Crawl CVs from the sites approved in docs/sources.md.

Every URL is checked against the site's robots.txt, and the crawl delay is never
shorter than the one robots.txt asks for. Each page is saved exactly as downloaded
to data/raw/cv/<site>/cvs.jsonl, which may contain personal details and must stay
private. The parse functions only confirm a page holds a CV during collection;
text extraction and contact removal happen later, in preprocessing.

Examples:
    python -m collectors.cvs enhancv --limit 50              # pilot
    python -m collectors.cvs hireitpeople --limit 50         # pilot
    python -m collectors.cvs enhancv                         # everything, resumes the pilot
"""
import argparse
import html
import json
import random
import re
import sys
import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from collectors.common import USER_AGENT, fetch_text, make_session, run_boards

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin\.com|github\.com)/\S+", re.IGNORECASE)
# 10-15 digits on one line, so year ranges and separate lines are not treated as phones.
PHONE_RE = re.compile(r"(?<![\d/])\+?\d(?:[ ().-]*\d){9,14}(?!\d)")
BLOCK_END_RE = re.compile(r"(?i)<br\s*/?>|</(?:p|div|li|ul|ol|tr|table|section|h[1-6])>")
NEXT_DATA_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.DOTALL)


def scrub_pii(text):
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = URL_RE.sub("[URL]", text)
    return PHONE_RE.sub("[PHONE]", text)


def html_to_text(raw):
    text = re.sub(r"(?is)<(script|style|noscript)\b[^>]*>.*?</\1>", " ", raw or "")
    text = BLOCK_END_RE.sub("\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text).replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def slug_of(url):
    return urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]


# --- Enhancv: one embedded example CV per job title page ---

def enhancv_urls(session, limit, seed, **_):
    xml = fetch_text(session, "https://enhancv.com/sitemaps/resume-examples-sitemap.xml") or ""
    urls = sorted(set(re.findall(r"<loc>([^<]+)</loc>", xml)))
    random.Random(seed).shuffle(urls)  # keeps a pilot spread across job titles
    return urls[:limit] if limit else urls


def parse_enhancv(page, url):
    match = NEXT_DATA_RE.search(page)
    if not match:
        return []
    try:
        data = json.loads(match.group(1))["props"]["pageProps"]["data"]
        fold = data["resumeFold"]
    except (ValueError, KeyError, TypeError):
        return []
    text = scrub_pii(html_to_text((fold or {}).get("resumeHTML")))
    if not text:
        return []
    skills = (fold.get("skills") or {}).get("hardSkills") or []
    return [{"id": slug_of(url), "url": url, "label": slug_of(url), "skills": skills, "text": text}]


# --- HireItPeople: IT CVs grouped into categories ---

HIP_ROOT = "https://www.hireitpeople.com/resume-database"
HIP_CATEGORY_RE = re.compile(re.escape(HIP_ROOT) + r"/(\d+-[a-z0-9-]+)(?=[\"'])")
HIP_BODY_RE = re.compile(r'class="single-post-body".*?(?=<[^<>]*id="userRating")', re.DOTALL)


def hireitpeople_urls(session, limit, seed, per_category=2, pages=1, wait=lambda: None):
    root = fetch_text(session, HIP_ROOT) or ""
    categories = sorted(set(HIP_CATEGORY_RE.findall(root)))
    print(f"{len(categories)} categories", file=sys.stderr)
    urls = []
    for category in categories:
        found = []
        for page in range(1, pages + 1):
            wait()
            listing = fetch_text(session, f"{HIP_ROOT}/{category}/page/{page}") or ""
            found += re.findall(re.escape(f"{HIP_ROOT}/{category}/") + r"\d+-[a-z0-9-]+(?=[\"'])", listing)
        urls += list(dict.fromkeys(found))[:per_category]
    random.Random(seed).shuffle(urls)
    return urls[:limit] if limit else urls


def parse_hireitpeople(page, url):
    match = HIP_BODY_RE.search(page)
    if not match:
        return []
    text = scrub_pii(html_to_text("<div " + match.group(0)))
    if not text:
        return []
    return [{"id": slug_of(url).split("-", 1)[0], "url": url, "label": url.split("/")[-2],
             "title_slug": slug_of(url), "text": text}]


SITES = {
    "enhancv": {"robots": "https://enhancv.com/robots.txt", "delay": 3.0,
                "urls": enhancv_urls, "parse": parse_enhancv},
    "hireitpeople": {"robots": "https://www.hireitpeople.com/robots.txt", "delay": 10.0,
                     "urls": hireitpeople_urls, "parse": parse_hireitpeople},
}


def load_robots(session, url):
    body = fetch_text(session, url)
    if body is None:
        raise SystemExit(f"Could not read {url}; not crawling without it.")
    robots = RobotFileParser()
    robots.parse(body.splitlines())
    return robots


def raw_records(page, url, parse):
    """Return the unmodified page if it holds a CV, otherwise nothing."""
    return [{"url": url, "raw_html": page}] if parse(page, url) else []


def check_yield(stats, minimum=0.5):
    """Fail loudly when pages download but few yield a CV: the site layout likely changed."""
    if stats["found"] and stats["new_jobs"] / stats["found"] < minimum:
        raise SystemExit(f"Only {stats['new_jobs']} CVs from {stats['found']} pages; check the parser.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("site", choices=sorted(SITES))
    p.add_argument("--limit", type=int, help="Maximum number of CV pages (for a pilot)")
    p.add_argument("--per-category", type=int, default=2, help="HireItPeople: CVs per category")
    p.add_argument("--pages", type=int, default=1, help="HireItPeople: listing pages per category")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fresh", action="store_true", help="Discard previous output and start over")
    args = p.parse_args()

    cfg = SITES[args.site]
    session = make_session()
    robots = load_robots(session, cfg["robots"])
    delay = max(cfg["delay"], robots.crawl_delay(USER_AGENT) or 0)

    urls = cfg["urls"](session, args.limit, args.seed, per_category=args.per_category,
                       pages=args.pages, wait=lambda: time.sleep(delay))
    allowed = [u for u in urls if robots.can_fetch(USER_AGENT, u)]
    print(f"{len(urls)} URLs, {len(urls) - len(allowed)} blocked by robots.txt, delay {delay}s",
          file=sys.stderr)

    def fetch(url):
        page = fetch_text(session, url)
        return None if page is None else raw_records(page, url, cfg["parse"])

    stats = run_boards(f"cv_{args.site}", allowed, fetch, delay=delay, fresh=args.fresh,
                       filename="cvs.jsonl", group="cv")
    check_yield(stats)


if __name__ == "__main__":
    main()
