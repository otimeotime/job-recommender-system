#!/usr/bin/env python3
"""Measure the raw data (rows, duplicates, missing values, lengths) without changing it. Run it with
`python -m collectors.profile_raw > docs/raw_data_profile.json`.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from collectors.cvs import EMAIL_RE, HIP_BODY_RE, NEXT_DATA_RE, PHONE_RE, URL_RE, html_to_text

RAW = Path("data/raw")  # folder with the raw data
csv.field_size_limit(10**9)

ENGLISH_WORDS = set(  # common English words, used to guess the language
    "the and of to a in for with is you we our will be as on are that this your".split())
NOISE_TITLE_RE = re.compile(  # finds titles that are not real jobs
    r"talent (network|community|pool)|general application|join our|future opportunit|"
    r"do not apply|\btest\b|expression of interest|speculative", re.I)
TAG_RE = re.compile(r"</?[a-z][^>]*>", re.I)  # finds HTML tags
ENTITY_RE = re.compile(r"&(?:amp|nbsp|lt|gt|quot|#\d+);")  # finds HTML codes such as &amp;
YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")  # finds years from 1980 to 2039


def norm(text):
    """Usage: Make text lower case with single spaces.
    Input: text.
    Output: the changed text.
    """
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def key(name):
    """Usage: Keep only letters and digits, to compare company names.
    Input: name.
    Output: the short name.
    """
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def quantiles(values):
    """Usage: Get the 10%, 50%, 90% and largest value.
    Input: values (list of numbers).
    Output: a dict, empty if there are no values.
    """
    if not values:
        return {}
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return {"p10": pick(0.10), "median": pick(0.5), "p90": pick(0.9), "max": values[-1]}


def english_fraction(text):
    """Usage: Measure how English a text looks.
    Input: text.
    Output: share of common English words, from 0 to 1.
    """
    words = re.findall(r"[a-zA-Z']+|\S", (text or "").lower())[:300]
    return sum(w in ENGLISH_WORDS for w in words) / len(words) if words else 0.0


def iso_year_month(value):
    """Usage: Get the year and month of a date.
    Input: value (ISO date).
    Output: "YYYY-MM", or None.
    """
    return str(value)[:7] if value else None


class JobStats:
    """Collects the same measurements for each job source."""

    def __init__(self, name):
        """Usage: Start with empty counts.
        Input: name (source name).
        Output: none.
        """
        self.name = name  # source name
        self.rows = 0  # number of rows
        self.ids = set()  # distinct job ids, to count them
        self.companies = Counter()  # jobs per company
        self.missing = Counter()  # empty values per field
        self.lengths = []  # description lengths, for the quantiles
        self.hashes = set()  # distinct descriptions, to find repeats
        self.dup_rows = 0  # rows with a repeated description
        self.html_rows = 0  # rows that still hold HTML
        self.non_english = 0  # rows that do not look English
        self.noise_titles = 0  # rows with a title that is not a real job
        self.dates = Counter()  # jobs per posting year
        self.extra = {}  # value counts of the other fields
        self.sample = None  # one example job for the report

    def add(self, row_id, company, title, description, date=None, **fields):
        """Usage: Add one job to the counts.
        Input: row_id, company, title, description, date, fields (other values to count).
        Output: none.
        """
        self.rows += 1
        self.ids.add(row_id)
        self.companies[company or ""] += 1
        if not (title or "").strip():
            self.missing["title"] += 1
        if not (description or "").strip():
            self.missing["description"] += 1
        else:
            self.lengths.append(len(description))
            digest = hashlib.md5(norm(description).encode("utf-8")).digest()
            if digest in self.hashes:
                self.dup_rows += 1
            self.hashes.add(digest)
            if TAG_RE.search(description) or ENTITY_RE.search(description):
                self.html_rows += 1
            if english_fraction(description) < 0.08:
                self.non_english += 1
        if NOISE_TITLE_RE.search(title or ""):
            self.noise_titles += 1
        if date:
            self.dates[iso_year_month(date)[:4]] += 1
        for name, value in fields.items():
            if value in (None, "", [], {}):
                self.missing[name] += 1
            else:
                self.extra.setdefault(name, Counter())[str(value)[:60]] += 1
        if self.sample is None and description and len(description) > 400:
            self.sample = {"title": title, "company": company, "description_start": description[:350]}

    def report(self, keep=("workplace", "employment", "country", "remote")):
        """Usage: Summarize the counts.
        Input: keep (fields whose value counts are shown).
        Output: a dict of measurements.
        """
        top = self.companies.most_common()
        rows = self.rows
        short = sum(1 for n in self.lengths if n < 200)
        return {
            "rows": rows,
            "unique_ids": len(self.ids),
            "companies": len(self.companies),
            "top1_company": top[0] if top else None,
            "top10_share_of_rows": round(sum(n for _, n in top[:10]) / rows, 4),
            "companies_over_500_jobs": sum(1 for _, n in top if n > 500),
            "rows_in_companies_over_500": sum(n for _, n in top if n > 500),
            "missing": dict(self.missing),
            "description_chars": quantiles(self.lengths),
            "descriptions_under_200_chars": short,
            "exact_duplicate_descriptions_rows": self.dup_rows,
            "duplicate_share": round(self.dup_rows / max(1, len(self.lengths)), 4),
            "descriptions_with_html_or_entities": self.html_rows,
            "probably_not_english_rows": self.non_english,
            "noise_title_rows": self.noise_titles,
            "posted_by_year": dict(sorted(self.dates.items())),
            "value_counts": {k: v.most_common(6) for k, v in self.extra.items()
                             if any(s in k for s in keep)},
            "sample": self.sample,
        }


def profile_greenhouse():
    """Usage: Measure the Greenhouse jobs.
    Input: none.
    Output: (JobStats, report dict).
    """
    s = JobStats("greenhouse")
    with open(RAW / "jobs/greenhouse/jobs.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            s.add(r["id"], r["board"], r["title"], r["description"],
                  date=r["first_published"] or r["updated_at"],
                  department=r["department"], location=r["location"], office=r["office"])
    return s, s.report()


def profile_lever():
    """Usage: Measure the Lever jobs.
    Input: none.
    Output: (JobStats, report dict).
    """
    s = JobStats("lever")
    salary = 0
    with open(RAW / "jobs/lever/jobs.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cats = r.get("categories") or {}
            created = r.get("createdAt")
            date = datetime.fromtimestamp(created / 1000, timezone.utc).isoformat() if created else None
            s.add(r["id"], r["_key"], r.get("text"), r.get("descriptionPlain"), date=date,
                  department=cats.get("department") or cats.get("team"),
                  location=cats.get("location"), workplace=r.get("workplaceType"),
                  country=r.get("country"), commitment=cats.get("commitment"))
            salary += bool((r.get("salaryRange") or {}).get("min"))
    out = s.report()
    out["with_salary_range"] = salary
    return s, out


def profile_ashby():
    """Usage: Measure the Ashby jobs.
    Input: none.
    Output: (JobStats, report dict).
    """
    s = JobStats("ashby")
    salary = unlisted = 0
    with open(RAW / "jobs/ashby/jobs.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            comp = r.get("compensation") or {}
            salary += bool(comp.get("summaryComponents") or comp.get("compensationTiers"))
            unlisted += r.get("isListed") is False
            s.add(r["id"], r["_key"], r.get("title"), r.get("descriptionPlain"),
                  date=r.get("publishedAt"), department=r.get("department"),
                  location=r.get("location"), employment=r.get("employmentType"),
                  workplace=r.get("workplaceType"), remote=r.get("isRemote"))
    out = s.report()
    out.update(with_salary_info=salary, unlisted_rows=unlisted)
    return s, out


def cv_flags(text):
    """Usage: Check what a CV contains.
    Input: text (of the CV).
    Output: a dict with sections found, latest year and contact counts.
    """
    low = text.lower()
    years = [int(y) for y in YEAR_RE.findall(text)]
    return {
        "has_experience": "experience" in low, "has_education": "education" in low,
        "has_skills": "skill" in low, "latest_year": max(years) if years else None,
        "emails": len(EMAIL_RE.findall(text)), "phones": len(PHONE_RE.findall(text)),
        "urls": len(URL_RE.findall(text)),
    }


def profile_cvs(site):
    """Usage: Measure the CVs of one site.
    Input: site (its name).
    Output: a dict of measurements.
    """
    path = RAW / f"cv/{site}/cvs.jsonl"
    rows, urls, texts = 0, set(), Counter()
    words, html_kb, flags, labels, years = [], [], Counter(), Counter(), Counter()
    title_in_text = skills = 0
    sample = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows += 1
            urls.add(r["url"])
            page = r["raw_html"]
            html_kb.append(len(page) // 1024)
            slug = r["url"].rstrip("/").rsplit("/", 1)[-1]
            if site == "enhancv":
                data = json.loads(NEXT_DATA_RE.search(page).group(1))["props"]["pageProps"]["data"]["resumeFold"]
                text = html_to_text(data.get("resumeHTML"))
                skills += bool((data.get("skills") or {}).get("hardSkills"))
                label = slug
                title_in_text += slug.replace("-", " ") in text.lower()
            else:
                match = HIP_BODY_RE.search(page)
                text = html_to_text("<div " + match.group(0))
                label = r["url"].split("/")[-2]
            labels[label] += 1
            texts[hashlib.md5(norm(text).encode()).hexdigest()] += 1
            words.append(len(text.split()))
            f_ = cv_flags(text)
            for k in ("has_experience", "has_education", "has_skills"):
                flags[k] += f_[k]
            for k in ("emails", "phones", "urls"):
                flags[k + "_found"] += f_[k]
                flags[k + "_cvs"] += f_[k] > 0
            if f_["latest_year"]:
                years[f_["latest_year"]] += 1
            if sample is None and len(text) > 500:
                sample = text[:400]
    return {
        "pages": rows, "unique_urls": len(urls), "unique_texts": len(texts),
        "pages_sharing_a_duplicate_text": sum(n for n in texts.values() if n > 1),
        "html_kb": quantiles(html_kb), "words": quantiles(words),
        "distinct_labels": len(labels), "labels_top": labels.most_common(8),
        "labels_smallest": labels.most_common()[-3:],
        "section_words_present": {k: v for k, v in flags.items() if k.startswith("has_")},
        "contact_details_in_unscrubbed_text": {k: v for k, v in flags.items() if not k.startswith("has_")},
        "latest_year_counts": dict(sorted(years.items())),
        "title_phrase_in_text": title_in_text if site == "enhancv" else None,
        "with_skill_list": skills if site == "enhancv" else None,
        "sample_text_start": sample,
    }


def overlaps(stats):
    """Usage: Count descriptions shared between sources.
    Input: stats (list of JobStats).
    Output: a dict of source pair -> count.
    """
    sets = {s.name: s.hashes for s in stats}
    names = list(sets)
    return {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(names) for b in names[i + 1:]}


def main():
    """Usage: Measure all sources and print the result as JSON. Input: none. Output: none."""
    profilers = {"greenhouse": profile_greenhouse, "lever": profile_lever,
                 "ashby": profile_ashby}
    result, stats = {"jobs": {}, "cv": {}}, []
    for name, fn in profilers.items():
        print(f"profiling {name}", file=sys.stderr)
        s, out = fn()
        result["jobs"][name] = out
        stats.append(s)
    company_keys = {s.name: {key(c) for c in s.companies if c} for s in stats}
    names = list(company_keys)
    result["job_overlap"] = {
        "same_description_across_sources": overlaps(stats),
        "same_company_name_across_sources": {
            f"{a}&{b}": len(company_keys[a] & company_keys[b])
            for i, a in enumerate(names) for b in names[i + 1:]},
    }
    for site in ("enhancv", "hireitpeople"):
        print(f"profiling cv {site}", file=sys.stderr)
        result["cv"][site] = profile_cvs(site)
    json.dump(result, sys.stdout, indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
