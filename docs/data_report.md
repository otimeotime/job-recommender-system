# Data Report: Collected Data and Preprocessing Strategy

Written 2026-11-05, after collection finished and **before any preprocessing**; updated 2026-11-26.

**Preprocessing finished on 2026-12-02.** Stages J2–J7 and C1–C6 below are done; their rules, results and checks are in `docs/preprocessing_report.md`. The final tables are `data/preprocessed/jobs/08_final/jobs.parquet` (203,298 jobs) and `data/preprocessed/cv/06_final/cvs.parquet` (1,664 CVs).

**Changes on 2026-11-26:** Adzuna was dropped from the project and its data deleted (raw files, CSV and collector), and the early Greenhouse test pull (`initial_collection.jsonl`, 2,212 rows) was discarded. Sections 2 to 4 still describe the data as collected, including Adzuna, so the collection step can be reported; the project now uses **324,858 jobs** from Greenhouse, Lever and Ashby. All numbers come from `collectors/profile_raw.py`, which only reads the raw files (full output: `docs/raw_data_profile.json`). Rerun it with `python -m collectors.profile_raw > docs/raw_data_profile.json`.

## 1. Where the data lives

```
data/
  raw/                      exactly as collected; never edited
    jobs/
      greenhouse/           jobs.csv, jobs.csv.progress
      lever/                jobs.jsonl, jobs.jsonl.progress, run_log.jsonl, collect.log
      ashby/                jobs.jsonl, jobs.jsonl.progress, run_log.jsonl, collect.log
      _company_discovery/   discover_lever.log, discover_ashby.log
    cv/
      enhancv/              cvs.jsonl (raw HTML pages), cvs.jsonl.progress, run_log.jsonl, collect.log
      hireitpeople/         cvs.jsonl (raw HTML pages), cvs.jsonl.progress, run_log.jsonl, collect.log
      _archive_scrubbed_pilots/   early pilot output that was cleaned during collection; not to be used
  preprocessed/             outputs of the preprocessing stages, one numbered folder per stage
    jobs/
      01_csv/               greenhouse, lever, ashby (.csv), conversion_log.jsonl
      02_unified/           jobs.csv (all sources in one schema), unify_log.json
    cv/
      01_csv/               enhancv, hireitpeople (.csv), conversion_log.jsonl
```

Notes on the layout:
- `*.progress` files let an interrupted crawl resume; `run_log.jsonl` is the per-run summary; `collect.log` is the console output.
- `conversion_log.jsonl` in `jobs/01_csv/` still lists the Adzuna and early Greenhouse conversions, as a record of what was done before they were dropped.
- The company lists used for collection are in `collectors/boards/`: `greenhouse.txt` (13,371), `lever.txt` (8,929) and `ashby.txt` (5,666). (Until 2026-12-07 they were `boards.txt`, `lever_boards.txt` and `ashby_boards.txt` in the project root.)

## 2. What was collected

| Source | Rows | Companies with jobs | Format | Raw? |
|---|---|---|---|---|
| Greenhouse | 182,966 | 5,287 | CSV, 1.0 GB | **No**: the scraper converted HTML to text, flattened departments and offices, and kept selected fields only |
| Lever | 76,404 | 2,084 | JSONL, 1.0 GB | Yes, API response plus `_source`, `_key`, `_scraped_at` |
| Ashby | 65,488 | 3,635 | JSONL, 0.9 GB | Yes |
| Adzuna | 1,058 | 314 | JSONL, 2 MB | Yes |
| **Jobs total** | **325,916** | | | |
| Enhancv CVs | 1,295 pages | | JSONL of raw HTML, 0.8 GB | Yes |
| HireItPeople CVs | 800 pages | | JSONL of raw HTML, 50 MB | Yes |

Company counts differ from the earlier "boards found" figures because a board can exist with no open jobs. Every row has a unique job ID within its source. No crawl had failures: Greenhouse 7,021 and Lever 6,206 and Ashby 1,646 tokens returned "not found", which is expected for old or invalid names.

## 3. What the job data looks like

### Fields available per source
| Concept | Greenhouse | Lever | Ashby | Adzuna |
|---|---|---|---|---|
| Title | `title` | `text` | `title` | `title` |
| Description | `description` (plain text) | `descriptionPlain`, plus `lists`, `additionalPlain` | `descriptionPlain` | `description` (cut to 500 characters) |
| Company | `company`, `board` | `_key` (board token) | `_key` | `company.display_name` |
| Department | `department` | `categories.department`/`team` | `department`, `team` | `category.label` (22 values) |
| Location | `location`, `office` (free text) | `categories.location`, `country` | `location`, `secondaryLocations` | `location.display_name`, latitude/longitude |
| Remote | none | `workplaceType` | `workplaceType`, `isRemote` | none |
| Employment type | none | `categories.commitment` | `employmentType` | `contract_time` |
| Posted date | `first_published`, `updated_at` | `createdAt` (milliseconds) | `publishedAt` | `created` |
| Salary | none | `salaryRange` | `compensation` | `salary_min/max` (mostly predicted) |
| URL | `url` | `hostedUrl` | `jobUrl` | `redirect_url` |

Example description openings (first characters, unchanged): Greenhouse "1021 Creative is a specialized content operations and cultural intelligence partner..."; Lever "We're looking for an AI Engineer to help us design, evaluate, and scale our next generation of LLM-powered agents..."; Ashby "ENTERPRISE BUSINESS DEVELOPMENT, AI INFRASTRUCTURE - APAC / ABOUT 0G ..." (note the mixed upper-case headings).

### Measured characteristics
| Measure | Greenhouse | Lever | Ashby | Adzuna |
|---|---|---|---|---|
| Median description length (characters) | 5,126 | 1,231 | 4,930 | 500 (cut) |
| 10th to 90th percentile | 2,760 to 8,417 | 502 to 3,369 | 2,724 to 7,960 | 500 to 500 |
| Longest | 42,791 | 49,474 | 490,027 | 500 |
| Empty main description | 37 | 7,688 (see below) | 0 | 0 |
| Under 200 characters | 477 | 1,029 | 134 | 0 |
| Exact duplicate descriptions (rows beyond the first copy) | 38,730 (21.2%) | 32,430 (47.2%) | 7,241 (11.1%) | 538 (50.9%, see below) |
| Posted in 2026 | 154,619 (84.5%) | 55,421 (72.5%) | 61,819 (94.4%) | 1,055 (99.7%) |
| Companies with more than 500 jobs | 35, holding 46,808 rows (25.6%) | 17, holding 30,239 rows (39.6%) | 2, holding 3,882 rows (5.9%) | 0 |
| Largest company | svetness, 5,032 | boxlunch, 4,668 | bjakcareer, 3,069 | 31 |
| Share of rows in the 10 largest companies | 15.1% | 33.2% | 11.1% | 25.1% |
| Titles that look like non-jobs (talent network, general application, test) | 2,449 | 1,139 | 802 | 1 |
| Probably not English (rough word-frequency proxy) | 9,147 | 3,875 | 2,350 | 39 |
| Remote / workplace information | none | 100% (onsite 37,527, remote 22,237, hybrid 15,620) | 87% (8,274 missing) | none |
| Salary information | none | 24,167 rows (31.6%) | 25,657 rows (39.2%) | 78 real, rest predicted |
| Posting country | free text only | US 55.6%, IN, CA, GB, FR, DE | free text only | US only |

### Problems found
1. **Duplicates are the biggest issue.** Roughly 79,000 rows repeat an earlier description in the same source. Many are the same posting listed once per city or store (Lever's `boxlunch`), and some boards contain the same text under different IDs. Adzuna's apparent duplicates are an artefact of the 500-character cut, which keeps only a shared company introduction.
2. **A few companies dominate.** The 54 companies with more than 500 jobs hold about 81,000 rows (25% of all jobs). Without a cap per company, a model learns those companies' wording.
3. **Lever descriptions are split across fields.** 7,688 rows have an empty `descriptionPlain`; 6,087 of those keep their text in `lists` (responsibilities, requirements) and 4,692 in `additionalPlain`. Even for rows with a description, `lists` is a separate section that is almost never repeated inside `descriptionPlain` (found in 81 of 49,224 rows), so requirements are missing unless the fields are combined. 643 rows have no text in any field.
4. **Some rows are not real jobs.** About 4,400 titles look like talent-community, general-application or test posts.
5. **Not all English.** Roughly 15,000 rows look non-English by a rough proxy; the real number needs a hand check on a sample.
6. **Inconsistent fields across sources.** Departments are free text with thousands of distinct values (Greenhouse 18,238, Lever 4,806, Ashby 3,278), including meaningless ones (`222`, `Others`, `All Departments`). Locations are free text. Dates, salary and employment type are in different shapes. Remote status is missing from Greenhouse and Adzuna.
7. **Greenhouse is not raw**, so some formatting information (HTML structure, nested departments) was already lost at collection.
8. **Different mix by source.** Adzuna is small, US only, and truncated; it adds little text but has category labels.

### Overlap between sources
Very little. Comparing exact descriptions, at most 4 are shared between any two sources. Comparing company tokens, only 10 to 44 companies appear in two sources (Adzuna uses display names, so its comparison is not meaningful). A company may still appear under different names, which a name-based check should confirm. Integration is therefore mostly **schema mapping**, not matching the same job across sources.

## 4. What the CV data looks like

| Measure | Enhancv | HireItPeople |
|---|---|---|
| Pages | 1,295 | 800 |
| Unique CV texts | 1,295 | 399 (591 pages share their text with another page) |
| Words per CV (median; 10th to 90th percentile) | 484 (447 to 525) | 1,508 (634 to 2,473), longest 6,151 |
| Labels | 1,295 different job titles from the page address | 27 site categories, 20 to 30 pages each |
| Field coverage | All kinds of professions | Almost entirely IT |
| Contains "experience" / "education" / "skills" | 100% / 99.9% / 99.6% | 100% / 6.9% / 97.4% |
| Latest year mentioned | 2023 to 2026 in 98% of CVs | After 2016 in only 5 of the 266 unique CVs that mention a year; 133 unique CVs mention none |
| Skill list | 822 CVs have a structured hard-skills list | none |

Observations:
- **Enhancv CVs are synthetic templates.** 198 distinct names appear across 1,295 CVs (one name 32 times). 1,269 contain the placeholder email `help@enhancv.com`, and 1,251 the placeholder phone `+1-(234)-555-1234`. The job title is in the text of 1,116 CVs (86%), so titles must be hidden for evaluation.
- **HireItPeople CVs look like real CVs** (long, uneven, little formatting) but appear to be at least ten years old, so their technology terms likely differ from 2026 job postings. The latest year is a rough signal, because product names such as "SQL Server 2008" also count as years. Contact details are mostly absent (8 phone numbers in 5 CVs, 4 links in 4 CVs). Half of the pages (401 of 800) repeat a text already seen. Labels `79-other` (30 pages) and `91-hot` (20) are not fields.
- Both CV sources may contain personal details, so they stay private and out of any public repository.

## 5. Preprocessing strategy

**Principles**
1. Raw files are never modified. Every stage reads the previous stage and writes to its own folder under `data/preprocessed/`, so each step can be inspected and reported separately.
2. Every stage logs rows in and rows out with the reason for each removal, which gives the numbers for the report.
3. Rules are simple and checkable; no pretrained models. Each rule that removes or labels data is checked on a hand-reviewed sample.
4. Large files are processed one source at a time and streamed, because the machine has about 7 GB of RAM and the biggest files are about 1 GB.

### Stage 01: one file format (done)
`pipeline/convert_to_csv.py` puts every source into CSV, changing the format only. Each field becomes a column, a field missing from a row becomes an empty cell, and nested values (Lever `categories`, `lists`, `salaryRange`; Ashby `address`, `compensation`, `secondaryLocations`; Adzuna `category`, `company`, `location`) stay as JSON text in their cell. Greenhouse was already CSV and is copied byte for byte. (Adzuna and the early Greenhouse file were also converted, then deleted on 2026-11-26.) Every row is compared with its source before the file is finalised, and results are logged in `conversion_log.jsonl`.

The one loss is that JSON `null` and an empty string both become an empty cell. The raw JSONL files remain the reference if that distinction is ever needed.

The stages below read these CSV files.

### Stage 02: one combined job dataset (J1, done)
`pipeline/unify_jobs.py` maps Greenhouse, Lever and Ashby onto one schema and writes `data/preprocessed/jobs/02_unified/jobs.csv`: **324,858 rows** (182,966 + 76,404 + 65,488), 26 columns, 1.8 GB. Every input row is kept, and the counts are in `unify_log.json`.

What this stage changes:
- **Lever descriptions are assembled** from `descriptionPlain`, the `lists` sections (responsibilities and requirements, written as `- item` lines) and `additionalPlain`. When a plain-text field is empty but its HTML version has text, the HTML is converted instead; this recovered 871 descriptions. Lever's median description grows from 1,231 to about 3,700 characters.
- **Dates are converted to UTC** in one format, `YYYY-MM-DDTHH:MM:SSZ`. All dates could be read.
- **Nested values are unpacked** into their own columns (salary, Ashby address, location lists).
- **Columns ending in `_raw` keep the source's own values** (for example `OnSite` versus `onsite`, `1 YEAR` versus `per-year-salary`). Standardizing them is stage J5.
- **Left out:** fields with no unified column (Greenhouse `office` and `requisition_id`, HTML copies, apply links, non-salary compensation). They remain in the raw files, reachable through `job_id`.

Still in the data, for later stages: 705 empty descriptions (Greenhouse 37, Lever 668), duplicates, non-jobs and non-English rows.

Share of rows with a value (– means the source has no such field):

| Column | Meaning | Greenhouse | Lever | Ashby |
|---|---|---|---|---|
| `job_id` | `<source>:<source_id>`, unique across the dataset | 100% | 100% | 100% |
| `source` | `greenhouse`, `lever` or `ashby` | 100% | 100% | 100% |
| `source_id` | The job's ID in its source | 100% | 100% | 100% |
| `company_key` | Board name used to collect the job (e.g. `stripe`) | 100% | 100% | 100% |
| `company_name` | Display name; only Greenhouse provides one | 100% | – | – |
| `title` | Job title (Lever's `text`) | 100% | 100% | 100% |
| `description` | Plain-text description; for Lever, assembled from description, lists and additional sections | 100% | 99% | 100% |
| `department_raw` | Department as given (Lever: `categories.department`) | 100% | 71% | 100% |
| `team_raw` | Team as given (Lever and Ashby) | – | 100% | 100% |
| `location_raw` | Main location, free text | 100% | 100% | 100% |
| `all_locations_raw` | JSON list of all locations (Lever `allLocations`; Ashby main + secondary) | – | 100% | 100% |
| `city_raw` | City from Ashby's address | – | – | 80% |
| `region_raw` | Region or state from Ashby's address | – | – | 76% |
| `country_raw` | Country as given: Lever uses codes (`US`), Ashby names or codes | – | 92% | 94% |
| `workplace_type_raw` | Onsite, remote or hybrid, in each source's spelling | – | 100% | 87% |
| `is_remote_raw` | Ashby's remote flag (`True`/`False`) | – | – | 87% |
| `employment_type_raw` | Lever `commitment` or Ashby `employmentType`, as given | – | 95% | 100% |
| `salary_min` | Lower salary bound | – | 33% | 39% |
| `salary_max` | Upper salary bound | – | 33% | 39% |
| `salary_currency` | Currency code (`USD`, `EUR`, ...) | – | 33% | 39% |
| `salary_interval_raw` | Pay period, as given (`per-year-salary`, `1 YEAR`, `1 HOUR`, ...) | – | 33% | 39% |
| `posted_at` | First published (Greenhouse), created (Lever) or published (Ashby), in UTC | 100% | 100% | 100% |
| `updated_at` | Last updated, in UTC; Greenhouse only | 100% | – | – |
| `url` | Link to the posting | 100% | 100% | 100% |
| `is_listed` | Whether Ashby lists the job publicly (`True`/`False`) | – | – | 100% |
| `scraped_at` | When we collected it, in UTC | 100% | 100% | 100% |

### Jobs
| Stage | What happens | Output of the stage |
|---|---|---|
| J1. Parse to one schema (**done**, see Stage 02 above) | Map each source to the unified columns (`job_id, source, source_id, company, title, description, location_raw, is_remote, department_raw, employment_type, salary_min, salary_max, salary_currency, posted_at, url`). Build the Lever description from `descriptionPlain` + `lists` + `additionalPlain`. Convert dates to one format. Keep the raw field values next to the cleaned ones. | One table per source, then one combined table |
| J2. Clean text (**done**) | Remove HTML tags and entities, fix encoding and whitespace, keep tokens such as `C++`, `C#`, `.NET`, `Node.js` intact. Lowercasing and stopword removal are left to the vectorizer. | Cleaned description |
| J3. Remove non-jobs and bad rows (**done**) | Drop talent-community/general-application/test posts, unlisted postings, empty or very short descriptions, and rows that are not English. Thresholds are set by reading a sample and stated in the report. | Filtered table plus a log of removals |
| J4. Deduplicate (**done**) | (a) Within a company, merge identical descriptions and keep all their locations; (b) near-duplicates by comparing word sets within a company; (c) cap jobs per company; (d) check the 4 to 44 cross-source overlaps and merge by normalised company name plus title. Hand-check about 100 merged pairs to report precision. | Deduplicated jobs |
| J5. Normalise fields (**done**) | Locations to city, region, country and remote flag, using rules and a small lookup table; employment type to a short list; salary kept with its currency. | Normalised jobs |
| J6. Job family label (**done**) | Rules on title, then department/category, to the shared list of about 15 fields. Ambiguous jobs stay unlabelled. Hand-check 100 to 200. | Jobs with `family` |
| J7. Final table (**done**) | Combine the sources into one table with a source column, and save it with a data dictionary. | `data/preprocessed/jobs/` |

Features for later layers (skills list, seniority) are **not** part of this first pass.

### CVs
| Stage | What happens |
|---|---|
| C1. Extract text | Enhancv: the resume HTML inside the page's embedded JSON, plus the hard-skills list. HireItPeople: the post body. Both reuse the parsing already written in `collectors/cvs.py`. |
| C2. Remove personal details | Emails, phone numbers and links become tokens; the name line is removed. Enhancv placeholders are removed this way too. |
| C3. Deduplicate | HireItPeople: keep one page per distinct text (399 of 800). Record which pages shared a text so they stay on the same side of any later split. |
| C4. Label | Map site categories and page-address titles to the shared list of fields. Exclude `79-other` and `91-hot`. Keep the label separate from the CV text. |
| C5. Evaluation copy | Make a version of each CV with its title phrase hidden (needed for 86% of Enhancv CVs). |
| C6. Final table | One row per CV: `cv_id, site, label, text, text_title_hidden`, saved in `data/preprocessed/cv/`. |

### Open decisions before starting
- **Libraries:** none are installed yet (pandas, scikit-learn, pyarrow, pdfplumber and so on). A `requirements.txt` and an environment are needed first. If Parquet is not wanted, the stage outputs can be CSV or JSONL.
- **The shared field list** (about 15) should be agreed before J6 and C4.
- **Cap per company** and the **short-description cut-off** are chosen after looking at a sample, and recorded.
- **Adzuna:** dropped on 2026-11-26.
- **Greenhouse early file:** discarded on 2026-11-26.
