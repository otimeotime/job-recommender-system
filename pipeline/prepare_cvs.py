#!/usr/bin/env python3
"""CV stages C1-C6: from raw CV pages to one table of CVs ready for matching and evaluation.

Reads data/preprocessed/cv/01_csv/{enhancv,hireitpeople}.csv (raw HTML pages, one per row).
Each stage writes its own folder, so every step can be inspected:

  C1  02_text/cvs.csv            CV text taken out of the page, plus title, skills and label
  C2  03_no_personal/cvs.csv     emails, phone numbers and links replaced by [EMAIL], [PHONE],
                                 [URL]; the person's name removed
  C3  04_deduplicated/cvs.csv    one row per distinct CV text; dup_group records merged pages
  C4  05_labelled/cvs.csv        family (shared field list, pipeline/families.py)
  C5+C6 06_final/cvs.parquet     adds text_title_hidden (the CV with its target job title
                                 removed, for fair evaluation) and writes the final table

A log for all stages is written to data/preprocessed/cv/cv_log.json.

    python -m pipeline.prepare_cvs
"""
import hashlib
import json
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from collectors.cvs import EMAIL_RE, HIP_BODY_RE, NEXT_DATA_RE, PHONE_RE, URL_RE, html_to_text
from pipeline.dedup_jobs import minhash
from pipeline.families import family_of
from pipeline.stage import CVS, Timer, read_rows, row_writer, write_log
from pipeline.text import clean_text, norm_for_hash

SITES = ("enhancv", "hireitpeople")
NEAR_THRESHOLD = 0.9

# HireItPeople site categories -> family. Decided by hand from the category names.
# 79-other and 91-hot are not fields, so those CVs get no family.
HIP_FAMILY = {
    "63-net-developers-architects-resumes": "Software & IT",
    "64-java-developers-architects-resumes": "Software & IT",
    "65-informatica-developers-architects-resumes": "Data & AI",
    "66-business-analyst-resumes": "Product & Project Management",
    "67-quality-assurance-qa-resumes": "Software & IT",
    "68-network-and-systems-administrators-resumes": "Software & IT",
    "69-help-desk-support-resumes": "Software & IT",
    "70-oracle-developers-resumes": "Software & IT",
    "71-sap-resumes": "Software & IT",
    "72-web-developer-resumes": "Software & IT",
    "73-datawarehousing-etl-informatica-resumes": "Data & AI",
    "74-business-intelligence-business-object-resumes": "Data & AI",
    "75-mainframe-resumes": "Software & IT",
    "76-network-admin-resumes": "Software & IT",
    "77-oracle-resumes": "Software & IT",
    "78-oracle-dba-resumes": "Software & IT",
    "79-other-resumes": "",
    "80-peoplesoft-resumes": "Software & IT",
    "81-project-manager-resumes": "Product & Project Management",
    "82-quality-assurance-resumes": "Software & IT",
    "83-recruiter-resumes": "HR & Recruiting",
    "85-sas-resumes": "Data & AI",
    "86-sharepoint-resumes": "Software & IT",
    "87-sql-developers-resumes": "Data & AI",
    "88-technical-writers-resumes": "Design & Creative",
    "89-websphere-resumes": "Software & IT",
    "91-hot-resumes": "",
}

NAME_RE = re.compile(r'<div[^>]*class="[^"]*Header[A-Za-z]*-module_name[A-Za-z]*__[^"]*"[^>]*>(.*?)</div>', re.S)
HEADLINE_RE = re.compile(r'<div[^>]*class="[^"]*Header[A-Za-z]*-module_title__[^"]*"[^>]*>(.*?)</div>', re.S)
PAGE_TITLE_RE = re.compile(r"^\d+\s+(.*?)\s+Resume Examples.*$", re.I)
BARE_DOMAIN_RE = re.compile(r"^(?:[\w-]+\.)+(?:com|net|org|io|me|dev|co|ai)(?:/\S*)?$", re.I)
HIP_FOOTER = ("Hire Now", "Report an issue")

C1_COLUMNS = ["cv_id", "site", "url", "label_raw", "title", "skills", "name", "headline", "text"]


# ---------- C1: extract -------------------------------------------------------------------

def strip_tags(fragment):
    return clean_text(html_to_text(fragment), drop_urls=False).replace("\n", " ").strip()


def extract_enhancv(row):
    data = json.loads(NEXT_DATA_RE.search(row["raw_html"]).group(1))["props"]["pageProps"]["data"]
    fold = data["resumeFold"]
    html = fold.get("resumeHTML") or ""
    slug = urlsplit(row["url"]).path.rstrip("/").rsplit("/", 1)[-1]
    m = PAGE_TITLE_RE.match(fold.get("title") or "")
    title = m.group(1) if m else slug.replace("-resume", "").replace("-", " ")
    name = NAME_RE.search(html)
    headline = HEADLINE_RE.search(html)
    return {
        "cv_id": f"enhancv:{slug}", "site": "enhancv", "url": row["url"], "label_raw": slug,
        "title": title, "skills": (fold.get("skills") or {}).get("hardSkills") or [],
        "name": strip_tags(name.group(1)) if name else "",
        "headline": strip_tags(headline.group(1)) if headline else "",
        "text": clean_text(html_to_text(html), drop_urls=False),
    }


def extract_hireitpeople(row):
    body = HIP_BODY_RE.search(row["raw_html"]).group(0)
    lines = clean_text(html_to_text("<div " + body), drop_urls=False).split("\n")
    while lines and lines[-1].strip() in HIP_FOOTER:
        lines.pop()
    parts = urlsplit(row["url"]).path.rstrip("/").split("/")
    category, slug = parts[-2], parts[-1]
    page_id, _, rest = slug.partition("-")
    title = re.sub(r"-resume.*$", "", rest).replace("-", " ")
    return {"cv_id": f"hireitpeople:{page_id}", "site": "hireitpeople", "url": row["url"],
            "label_raw": category, "title": title, "skills": [], "name": "", "headline": "",
            "text": "\n".join(lines).strip()}


# ---------- C2: personal details ----------------------------------------------------------

def remove_personal(cv, counts):
    text = cv["text"]
    if cv["name"]:
        before = text
        text = "\n".join(l for l in text.split("\n") if l.strip() != cv["name"])
        text = re.sub(re.escape(cv["name"]), "", text, flags=re.I)
        counts["name_removed"] += text != before
    for token, rx in (("[EMAIL]", EMAIL_RE), ("[URL]", URL_RE), ("[PHONE]", PHONE_RE)):
        text, k = rx.subn(token, text)
        counts[token] += k
        counts[f"cvs_with_{token}"] += k > 0
    lines = []
    for line in text.split("\n"):
        if BARE_DOMAIN_RE.match(line.strip()):
            line = "[URL]"
            counts["[URL]"] += 1
        lines.append(line)
    out = dict(cv, text="\n".join(lines).strip())
    out.pop("name")
    return out


# ---------- C5: hide the target title --------------------------------------------------------

def title_pattern(title):
    words = [re.escape(w) for w in re.findall(r"[\w+#.&/-]+", title)]
    if not words:
        return None
    return re.compile(r"(?<!\w)" + r"[\s-]+".join(words) + r"(?:s|es)?(?!\w)", re.I)


def hide_title(cv):
    """Remove the headline line and every mention of the target title (Enhancv only)."""
    text = cv["text"]
    if cv["site"] != "enhancv":
        return text
    if cv["headline"]:
        text = "\n".join(l for l in text.split("\n") if l.strip() != cv["headline"])
    pattern = title_pattern(cv["title"])
    if pattern:
        text = pattern.sub("", text)
    lines = (re.sub(r"[^\S\n]{2,}", " ", line).strip() for line in text.split("\n"))
    return "\n".join(lines).strip()


# ---------- driver -----------------------------------------------------------------------------

def write_stage(folder, rows, columns):
    with row_writer(CVS / folder / "cvs.csv", columns) as write:
        for row in rows:
            write(row)


def main():
    timer = Timer()
    log = {}

    # C1
    cvs, failed = [], Counter()
    for site in SITES:
        extract = extract_enhancv if site == "enhancv" else extract_hireitpeople
        for row in read_rows(CVS / "01_csv" / f"{site}.csv"):
            try:
                cvs.append(extract(row))
            except (AttributeError, KeyError, TypeError, ValueError):
                failed[site] += 1
    write_stage("02_text", cvs, C1_COLUMNS)
    log["C1_extract"] = {
        "rows_out": dict(Counter(c["site"] for c in cvs)), "failed": dict(failed),
        "enhancv_with_name": sum(bool(c["name"]) for c in cvs),
        "enhancv_with_headline": sum(bool(c["headline"]) for c in cvs),
        "enhancv_with_skills": sum(bool(c["skills"]) for c in cvs),
        "words_median": {s: int(np.median([len(c["text"].split()) for c in cvs if c["site"] == s])) for s in SITES},
    }

    # C2
    counts = Counter()
    cvs = [remove_personal(c, counts) for c in cvs]
    columns = [c for c in C1_COLUMNS if c != "name"]
    write_stage("03_no_personal", cvs, columns)
    leftover = Counter()
    for c in cvs:
        leftover["email_left"] += bool(EMAIL_RE.search(c["text"]))
        leftover["phone_left"] += bool(PHONE_RE.search(c["text"]))
        leftover["555_placeholder_left"] += "555-1234" in c["text"]
    log["C2_personal"] = {**counts, **leftover}

    # C3: exact duplicates, then near duplicates (same method as the jobs, stage J4)
    groups, by_hash = {}, {}
    for c in cvs:
        key = (c["site"], hashlib.md5(norm_for_hash(c["text"]).encode()).hexdigest())
        groups[c["cv_id"]] = by_hash.setdefault(key, c["cv_id"])
    exact = sum(1 for k, v in groups.items() if k != v)
    reps = [c for c in cvs if groups[c["cv_id"]] == c["cv_id"]]
    sigs = np.vstack([minhash(c["text"]) for c in reps])
    near = 0
    for i in range(len(reps)):
        if groups[reps[i]["cv_id"]] != reps[i]["cv_id"]:
            continue
        agree = (sigs[i + 1:] == sigs[i]).mean(axis=1)
        for j in np.nonzero(agree >= NEAR_THRESHOLD)[0] + i + 1:
            if reps[j]["site"] == reps[i]["site"] and groups[reps[j]["cv_id"]] == reps[j]["cv_id"]:
                for cid, g in list(groups.items()):
                    if g == reps[j]["cv_id"]:
                        groups[cid] = reps[i]["cv_id"]
                near += 1
    group_size = Counter(groups.values())
    kept = []
    for c in cvs:
        if groups[c["cv_id"]] == c["cv_id"]:
            kept.append(dict(c, dup_group=c["cv_id"], n_pages=group_size[c["cv_id"]]))
    write_stage("04_deduplicated", kept, columns + ["dup_group", "n_pages"])
    with row_writer(CVS / "04_deduplicated" / "merge_map.csv", ["cv_id", "kept_cv_id"]) as write:
        for cid, g in groups.items():
            if cid != g:
                write({"cv_id": cid, "kept_cv_id": g})
    log["C3_dedup"] = {"rows_in": len(cvs), "rows_out": len(kept), "merged_exact": exact, "merged_near": near,
                       "rows_out_by_site": dict(Counter(c["site"] for c in kept))}
    cvs = kept

    # C4
    unlabelled = []
    for c in cvs:
        if c["site"] == "hireitpeople":
            c["family"], c["family_rule"] = HIP_FAMILY.get(c["label_raw"], ""), f"category: {c['label_raw']}"
        else:
            c["family"], c["family_rule"] = family_of(c["title"])
            if not c["family"]:
                unlabelled.append(c["title"])
    columns = columns + ["dup_group", "n_pages", "family", "family_rule"]
    write_stage("05_labelled", cvs, columns)
    log["C4_label"] = {
        "by_site_and_family": {s: dict(Counter(c["family"] or "(none)" for c in cvs if c["site"] == s).most_common())
                               for s in SITES},
        "enhancv_unlabelled_titles": sorted(unlabelled),
    }

    # C5 + C6
    still = Counter()
    for c in cvs:
        c["text_title_hidden"] = hide_title(c)
        if c["site"] == "enhancv":
            pattern = title_pattern(c["title"])
            still["title_in_text_before"] += bool(pattern and pattern.search(c["text"]))
            still["title_in_text_after"] += bool(pattern and pattern.search(c["text_title_hidden"]))
            head = (re.findall(r"\w+", c["title"]) or [""])[-1]
            still["last_title_word_after"] += bool(head and re.search(rf"(?i)\b{re.escape(head)}", c["text_title_hidden"]))
        c["n_words"] = len(c["text"].split())
    final_cols = ["cv_id", "site", "url", "label_raw", "title", "family", "family_rule", "skills", "headline",
                  "text", "text_title_hidden", "n_words", "dup_group", "n_pages"]
    out = CVS / "06_final"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: c[k] for k in final_cols} for c in cvs])
    df["skills"] = df["skills"].apply(lambda s: json.dumps(s, ensure_ascii=False))
    df.to_parquet(out / "cvs.parquet", index=False)
    df.to_csv(out / "cvs.csv", index=False)
    log["C5_title_hidden"] = {"enhancv_cvs": sum(c["site"] == "enhancv" for c in cvs), **still}
    log["C6_final"] = {"rows": len(df), "by_site": df["site"].value_counts().to_dict(),
                       "with_family": int((df["family"] != "").sum()), "columns": final_cols}
    log.update(timer.stamp())
    write_log(CVS / "cv_log.json", log)
    return log


if __name__ == "__main__":
    main()
