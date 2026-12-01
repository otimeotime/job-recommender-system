# Preprocessing Report

Written 2026-12-02. This report covers every preprocessing stage after the two that already existed (format conversion and the unified job schema, described in `docs/data_report.md`). It states what each stage does, why, the rules used, the numbers it produced, and how each rule was checked.

## 1. Summary

### Jobs: 324,858 rows in, 203,298 distinct jobs out

| Stage | Script | Rows in | Rows out | What changed |
|---|---|---:|---:|---|
| J1. One schema (earlier) | `pipeline/unify_jobs.py` | 324,858 | 324,858 | Three sources mapped onto one table |
| J2. Clean text | `pipeline/clean_jobs.py` | 324,858 | 324,858 | Markup, broken characters, URLs and spacing fixed |
| J3. Remove bad rows | `pipeline/filter_jobs.py` | 324,858 | 305,148 | 19,710 removed: not English, not a job, demo boards, too short |
| J4. Merge duplicates | `pipeline/dedup_jobs.py` | 305,148 | 203,298 | 101,850 duplicate postings merged into the job they repeat |
| J5. Normalise fields | `pipeline/normalize_jobs.py` | 203,298 | 203,298 | Workplace, employment type, country and salary put into fixed values |
| J6. Job family | `pipeline/label_jobs.py` | 203,298 | 203,298 | 95.3% of jobs get one of 19 fields |
| J7. Final table | `pipeline/finalize_jobs.py` | 203,298 | 203,298 | Typed Parquet file, 35 columns, 226 MB |

### CVs: 2,095 pages in, 1,664 distinct CVs out

| Stage | Rows in | Rows out | What changed |
|---|---:|---:|---|
| C1. Extract text | 2,095 | 2,095 | CV text, title and skills taken out of the raw HTML |
| C2. Remove personal details | 2,095 | 2,095 | 648 names removed; every email, phone number and link replaced by a token |
| C3. Merge duplicates | 2,095 | 1,664 | 431 repeated HireItPeople pages merged |
| C4. Label | 1,664 | 1,664 | 1,544 CVs (92.8%) get a field |
| C5. Evaluation copy | 1,664 | 1,664 | Target job title hidden in every Enhancv CV |
| C6. Final table | 1,664 | 1,664 | `cvs.parquet`, 14 columns |

All CV stages run in one script, `pipeline/prepare_cvs.py`, but each writes its own folder.

### How the problems in the data report were handled

| Problem found in `docs/data_report.md` | Status after preprocessing |
|---|---|
| ~79,000 repeated descriptions | **Fixed**: 48,548 exact and 53,302 near-identical repeats merged (J4) |
| A few companies dominate (54 companies over 500 rows, holding 25% of rows) | **Much reduced**: 15 companies over 500 jobs; the 10 largest hold 7% of jobs. The rest is left to the ranking step (see 3.4) |
| Lever text split across fields | Fixed earlier, in J1 |
| ~4,400 non-job titles | **Fixed**: 2,347 talent pools and general applications, 1,865 demo-board rows and 34 test posts removed (J3). The first estimate counted real "Test Engineer" jobs, so it was too high |
| ~15,000 non-English rows | **Fixed**: 14,696 removed, with the language recorded for each (J3) |
| Free-text, inconsistent fields | **Fixed** for workplace type, employment type, country and salary (J5); departments are used for labelling (J6) |
| Greenhouse not raw | Unchanged (it happened at collection). It only means HTML structure is lost for Greenhouse |
| CVs: duplicates, personal details, title in text | **Fixed** (C2, C3, C5) |

## 2. How to run and inspect

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pipeline.clean_jobs        # J2, about 5 minutes
python -m pipeline.filter_jobs       # J3, about 6 minutes
python -m pipeline.dedup_jobs        # J4, about 6 minutes
python -m pipeline.normalize_jobs    # J5, about 4 minutes
python -m pipeline.label_jobs        # J6, about 4 minutes
python -m pipeline.finalize_jobs     # J7, about 3 minutes
python -m pipeline.prepare_cvs       # C1-C6, under 1 minute
python -m scripts.sample_checks      # random samples for the hand checks in section 5
python -m unittest discover tests    # 61 tests
```

Principles carried over from the data report:
- **Raw files are never changed.** Each stage reads the previous stage's file and writes its own numbered folder under `data/preprocessed/`.
- **Every stage writes a log** (`*_log.json`) with rows in, rows out and the reason for every change. All numbers in this report come from those logs.
- **Rules only, no trained model.** Each rule is a short, readable pattern, so it can be explained and checked. Rows removed in J3 are kept in `removed.csv` with their reason, and merged rows in J4 are listed in `merge_map.csv`, so any decision can be traced back to the original row.
- **Streaming.** Files are read one row at a time, because the machine has about 7 GB of RAM and each job file is 1–2 GB.

Output layout:

```
data/preprocessed/
  jobs/03_clean/          jobs.csv, clean_log.json
  jobs/04_filtered/       jobs.csv, removed.csv, filter_log.json
  jobs/05_deduplicated/   jobs.csv, merge_map.csv, dedup_log.json
  jobs/06_normalized/     jobs.csv, normalize_log.json
  jobs/07_labelled/       jobs.csv, label_check_sample.csv, label_log.json
  jobs/08_final/          jobs.parquet, jobs_sample.csv (1,000 rows), final_log.json
  cv/02_text/ ... cv/06_final/   one folder per CV stage, cv_log.json
  checks/                 the random samples used for the hand checks
```

## 3. Job stages

### 3.1 J2: Clean text (`pipeline/clean_jobs.py`, rules in `pipeline/text.py`)

**Why:** descriptions still contained leftover markup, broken characters, tracking tags and very uneven spacing. These add noise to any text model and make the data harder to read.

**What it does** (to every description; titles, departments, teams and locations get the same treatment but stay on one line):

| Step | Rule | Rows affected |
|---|---|---:|
| Remove HTML tags | Only real HTML tag names (`<p>`, `<img ...>`, `<b>`). Placeholders written in angle brackets, such as `<Python>` or `<Your Name>`, are words in the posting and are kept | 77 |
| Decode HTML entities | `&amp;` → `&`, `&#39;` → `'` | 173 |
| Repair broken characters | Text decoded with the wrong encoding: `Â®` → `®`, `â€™` → `’` | 22 |
| Unicode normalisation (NFKC) | One form for look-alike characters (full-width letters, ligatures) | all |
| Remove invisible characters | Zero-width spaces, soft hyphens, byte-order marks | 7,025 |
| Replace non-breaking spaces | With normal spaces | 97,937 |
| Remove URLs | Links and Ashby image placeholders `[https://...png]` carry no job content | 70,528 |
| Remove LinkedIn tracking tags | `#LI-Remote`, `#LI-DNI` | 38,729 |
| Tidy spacing | Collapse runs of spaces, trim each line, keep at most one blank line | all |

What is **kept on purpose**: letter case, punctuation and line breaks. Tokens such as `C++`, `C#`, `.NET` and `Node.js` survive, and later steps can still see paragraphs and bullet lists. Lowercasing and stopword removal are left to the model.

**Result:** no rows removed. Total description length fell by 1.25% (1.642 to 1.621 billion characters), which shows the step removed noise without cutting content.

### 3.2 J3: Remove rows that are not usable job postings (`pipeline/filter_jobs.py`)

Each row is given the **first** reason that applies, in this order:

| # | Reason | Rule | Greenhouse | Lever | Ashby | Total |
|---|---|---|---:|---:|---:|---:|
| 1 | `demo_board` | The whole company board is a demo, sandbox or test account. 19 boards, each confirmed by reading its postings; the evidence for each is written next to it in the script | 316 | 1,388 | 161 | **1,865** |
| 2 | `test_posting` | Title says test, template or "do not apply" (`Test Job 123`, `[TEST]`, `(Template)`), or the description is framed as a test (`TEST BOARD`, `lorem ipsum`) | 23 | 4 | 7 | **34** |
| 3 | `not_a_job` | Talent pools, talent communities, general or open applications, "future opportunities", "expression of interest", "don't see a role?" | 1,346 | 481 | 520 | **2,347** |
| 4 | `unlisted` | Ashby marks the job as not publicly listed | – | – | 5 | **5** |
| 5 | `too_short` | Description under 200 characters after cleaning (includes empty) | 459 | 260 | 44 | **763** |
| 6 | `not_english` | Description mostly in another language | 8,751 | 3,683 | 2,262 | **14,696** |
| | **Kept** | | 172,071 | 70,588 | 62,489 | **305,148** |

**How rules were chosen.** Each rule was written after reading samples, and several first ideas turned out wrong:
- A title rule on the word "test" would have removed about 2,700 real jobs such as "Hardware Test Engineer" and "Software Engineer in Test". The rule now needs an explicit marker (`Test Job`, `[TEST]`, a title that is only "Test").
- "Do not apply" appears inside ordinary sentences ("benefits do not apply", "please do not apply if you have zero English skills"). It is therefore only used in titles, never searched for in descriptions.
- "Test board" in SpaceX and Graphcore descriptions means a circuit board, so only the Ashby framing `TEST BOARD` at the very start of a description counts.
- "Talent Community Lead" and "Talent Network & Community Relations Coordinator" are real jobs, so the not-a-job rule skips titles where a role word follows.
- The 200-character cut-off came from reading descriptions under 500 characters. Those under 200 were almost all empty, a single "-", "Description here" or a one-line company name; between 200 and 500 there were real (short) postings.

**Language rule** (`guess_language` in `pipeline/text.py`). There is no trained language model, only short lists of very common words for English, Spanish, Portuguese, French, German, Dutch and Italian, built so that no word belongs to two lists. A description is assigned to the language whose words it uses most. Two extra checks:
- **non_latin:** if more than 30% of letters are from another script (Korean, Japanese, Chinese, Cyrillic, Arabic, ...), the text is not English.
- **other_latin:** if a text has 50 or more words but fewer than 4% of them are English list words, it is not English. This catches languages with no list here, such as Polish, Hungarian or Danish. It was added after the hand check found such texts being kept (section 5).

Removed by language: German 2,872, non-Latin scripts 2,820, French 4,248, Portuguese 2,353, Spanish 1,150, Italian 537, Dutch 379, other Latin-script languages 337. Bilingual postings where English is the larger part (common in Canada) are kept.

Every removed row is in `04_filtered/removed.csv`, with its reason and the start of its description.

### 3.3 J4: Merge duplicate postings (`pipeline/dedup_jobs.py`)

**Why:** many postings are the same job advertised once per city or store. For example, one personal-trainer advert appears in 4,379 locations. Left in, such copies would fill the top 10 results with the same job and give a few companies far too much weight.

**Rules.** Two postings are the same job when they belong to the same company and either:
- **(a) exact:** their descriptions are identical after lowercasing and collapsing spaces; or
- **(b) near:** they have the same *core title* and their descriptions are at least 90% similar. The core title is the title before ` - `, ` | `, `(` or `,`, which is where cities, stores and shifts usually appear: "Physician Assistant (PA) - Austin, TX" → "physician assistant".

"Same company" compares board names with everything except letters and digits removed, so the same company collected from two sources also merges.

**Measuring similarity (MinHash).** Each description is cut into overlapping 5-word sequences ("shingles"). The similarity of two descriptions is the share of shingles they have in common (Jaccard similarity). Comparing full shingle sets for 300,000 texts would not fit in memory, so each text is summarised by 64 numbers: for each of 64 different hash functions, the smallest hash value of any of its shingles. Two texts agree on a given number with probability equal to their Jaccard similarity, so the share of the 64 numbers that agree estimates it. Merges need an estimate of at least 0.90; merged pairs had a minimum of 0.906 and a median of 0.969. Comparisons only happen inside a company and core-title group (the largest had 963 postings), which keeps the run to about six minutes.

**Which row is kept:** the most recently posted one, then the longest. It gets three new columns:
- `n_postings`: how many postings were merged into it;
- `locations`: every distinct location of the merged postings, so no location is lost;
- `titles`: every distinct title of the merged postings. This keeps information when one company reused a text for differently titled roles (see the hand check).

**Results**

| | Greenhouse | Lever | Ashby | Total |
|---|---:|---:|---:|---:|
| Rows in | 172,071 | 70,588 | 62,489 | 305,148 |
| Merged, exact text | 21,256 | 21,687 | 5,605 | 48,548 |
| Merged, near-identical text | 35,360 | 11,331 | 6,611 | 53,302 |
| **Distinct jobs out** | **115,455** | **37,570** | **50,273** | **203,298** |

- 181,246 jobs (89%) had no duplicate. 1,394 were posted more than 10 times.
- The largest groups are the same advert in many places: Personal Trainer (svetness, 4,379 postings), Seasonal Sales Associate (BoxLunch, 1,535), two remote insurance-sales adverts (686 each) and Behavior Technician (Centria Autism, 684).
- Effect on company concentration: the largest companies now are pulse (2,316 jobs), spacex (2,294) and jobgether (2,150). Only 15 companies have more than 500 jobs (54 before), and the 10 largest hold 7% of jobs (11–33% per source before).

**No cap per company.** The data report planned a cap per company. It was not applied, because after merging, the remaining large companies (SpaceX, Anduril, a home-care provider) genuinely have that many distinct jobs, and removing real jobs would hurt a recommender. The cap belongs where it matters: limiting how many of the top 10 results can come from one company, and limiting each company's share in any training or evaluation sample.

### 3.4 J5: Normalise fields (`pipeline/normalize_jobs.py`, lookups in `pipeline/geo.py`)

**Principle:** a value is only filled when the data states it; otherwise it stays `unknown` or empty. The source's own value stays in the `*_raw` column next to it.

| New column | Values | Rule | Coverage |
|---|---|---|---|
| `workplace_type` | remote, hybrid, onsite, unknown | Lever/Ashby field; otherwise Ashby's remote flag; otherwise "remote"/"hybrid" in the location or title | Lever 99%, Ashby 89%, Greenhouse 15% (Greenhouse has no such field) |
| `employment_type` | full_time, part_time, full_or_part_time, contract, internship, temporary, unknown | Patterns on the Lever/Ashby field (Lever alone uses 1,299 different values, such as "Full-Time", "Full time", "CDI", "Temps plein- Permanent"); otherwise clear title words only ("Intern", "Part-time", "Contract") | Lever 87%, Ashby 100%, Greenhouse 5% (titles only) |
| `country`, `region` | ISO country code; US state, Canadian province or Australian state code | Lever/Ashby country field; otherwise parsed from the location text with a hand-written table of countries, states, provinces and 256 city names | 93.5% of all jobs (Greenhouse 90%) |
| `salary_period`, `salary_min_year`, `salary_max_year` | year/month/week/day/hour/one_time; yearly amount in the original currency | Hourly × 2,080, daily × 260, weekly × 52, two-weekly × 26, half-monthly × 24, monthly × 12; min and max swapped if reversed; currencies not converted | 34,563 jobs (17%); Greenhouse has no salary data |
| `posted_year` | year | From `posted_at` | 89.5% of jobs posted in 2026 |

Location examples: "Austin, Texas, United States" → US, TX; "Toronto, ON" → CA, ON; "US > Arizona > Phoenix" → US; "Remote" → empty. Two-letter codes only count when written in capitals, and US state codes win over clashing country codes ("CA" means California, not Canada). Of the 13,300 jobs with no country, most locations genuinely name no country: "Remote" (3,797), "Hybrid", "Europe", "Worldwide", "EMEA", "LATAM".

### 3.5 J6: Job family (`pipeline/label_jobs.py`, rules in `pipeline/families.py`)

**Why:** the evaluation plan (`docs/modeling_and_evaluation.md`) checks whether recommended jobs are in the same field as the CV. That needs one shared list of fields for jobs and CVs.

**Field list (provisional):** Software & IT; Data & AI; Engineering (non-software); Product & Project Management; Design & Creative; Marketing & Communications; Sales & Business Development; Customer Service & Success; Finance & Accounting; HR & Recruiting; Legal & Compliance; Healthcare; Education & Training; Operations & Supply Chain; Trades, Manufacturing & Construction; Hospitality, Retail & Food Service; Administrative & Office; Executive & Strategy; Science & Research.

This extends the 15-field example in the modeling plan. Non-software engineering, science and executive roles are common in the data (SpaceX, Anduril, biotech) and had no place in the 15-field list.

**Rules.** An ordered list of keyword patterns is checked against the title, and the first match wins, so specific phrases come before general ones: "Data Engineer" is caught by Data & AI before the general "engineer" rule. Then:
- if the title only matched the general word "engineer", the department decides between software and other engineering;
- if the title matched nothing, the same patterns are tried on the department, then the team.

Jobs with no match stay unlabelled: 9,572 jobs (4.7%). Each job stores the words that decided its label (`family_rule`), so a wrong label can be traced to its rule.

| Family | Jobs | | Family | Jobs |
|---|---:|---|---|---:|
| Software & IT | 37,249 | | Finance & Accounting | 10,748 |
| Sales & Business Development | 20,162 | | Marketing & Communications | 10,452 |
| Engineering (non-software) | 15,924 | | Product & Project Management | 10,311 |
| Healthcare | 15,417 | | Design & Creative | 9,537 |
| Data & AI | 14,378 | | Executive & Strategy | 6,977 |
| Operations & Supply Chain | 11,763 | | Trades, Manufacturing & Construction | 5,923 |
| Customer Service & Success | 4,933 | | HR & Recruiting | 4,323 |
| Legal & Compliance | 4,327 | | Education & Training | 3,317 |
| Administrative & Office | 3,206 | | Hospitality, Retail & Food Service | 2,447 |
| Science & Research | 2,332 | | (unlabelled) | 9,572 |

Label source: title 181,258 jobs; title plus department 2,866; department only 9,602.

Accuracy was measured twice on random samples of 200 labelled jobs (section 5): 88% before fixing the rules and 92% on a fresh sample afterwards.

### 3.6 J7: Final job table (`pipeline/finalize_jobs.py`)

`data/preprocessed/jobs/08_final/jobs.parquet`: 203,298 rows, 35 typed columns, 226 MB (compressed), plus `jobs_sample.csv` with 1,000 random rows that open in a spreadsheet. The script checks that the row count matches and that every `job_id` is unique. Columns that later steps don't need are dropped here (they stay in the earlier stage files): `source_id`, `all_locations_raw`, `city_raw`, `region_raw`, `is_listed`, the original `salary_min`/`salary_max` (yearly versions are kept), and `updated_at`.

Descriptions in the final table: median 5,207 characters (757 words); 10th to 90th percentile 2,761 to 8,364 characters.

## 4. CV stages (`pipeline/prepare_cvs.py`)

### 4.1 C1: Extract text
- **Enhancv:** the CV is the HTML inside the page's embedded JSON. The script takes its text, the hard-skills list (822 CVs have one), the person's name (in 648 CVs; recorded only so C2 can remove it), the headline under the name (761 CVs) and the target title, from the page title ("19 QA Analyst Resume Examples..." → "QA Analyst").
- **HireItPeople:** the post body, minus the site's "Hire Now / Report an issue" footer. The label is the site category; the title comes from the page address.
- Text is cleaned as in J2, except links are kept for C2 to replace.
- All 2,095 pages were extracted; none failed. Median length: Enhancv 484 words, HireItPeople 1,496 words.

### 4.2 C2: Remove personal details
- **Names:** the name line is removed, along with any other mention of the name: 648 CVs. Name positions come from the HTML class of the CV header, not from guessing.
- **Emails, links and phone numbers** become `[EMAIL]`, `[URL]` and `[PHONE]`: 1,295 emails, 1,747 links (184 CVs, including bare lines such as `linkedin.com`), 1,285 phone numbers (1,280 CVs). Most are Enhancv placeholders (`help@enhancv.com`, `+1-(234)-555-1234`), which are removed the same way.
- **Check afterwards:** no email address, no phone number and no `555-1234` placeholder is left in any CV. HireItPeople CVs contain no "Name:" lines.
- Kept: the city and state line, which identifies no one and may help with location matching later.

### 4.3 C3: Merge duplicate CVs
The same two rules as the jobs (J4): exact text, then near-identical text (MinHash, at least 0.90). 401 HireItPeople pages repeated another page exactly and 30 more nearly did, such as "senior net developer" and "net developer" with almost identical text. Result: HireItPeople 800 → 369 CVs; Enhancv keeps all 1,295. `dup_group` and `n_pages` record the merged pages, so pages that share a text can stay on the same side of any later split.

### 4.4 C4: Label
- **Enhancv:** the target title gets the same family rules as the jobs. 1,223 of 1,295 are labelled. The 72 left out are mostly not jobs ("Google", "MBA", "Career Change", "Stay-at-Home Mom") or too vague ("Business Manager", "Supervisor"), and are rightly excluded from family-based evaluation.
- **HireItPeople:** the 27 site categories were mapped by hand (table in the script). "Other" and "Hot" are not fields, so their 48 CVs get no label. Labelled: 321 of 369, nearly all Software & IT or Data & AI.
- **Total:** 1,544 of 1,664 CVs (92.8%).

### 4.5 C5: Evaluation copy with the title hidden
Enhancv CVs state their target title, so a model could "find" the right field just by reading it. `text_title_hidden` removes the headline line and every mention of the title phrase, including plurals. Before: the title phrase appears in 1,130 of 1,295 Enhancv CVs. After: 0.

The last word of the title (for example "Analyst") still appears in 728 CVs. Its other words are part of normal CV content and are kept, so the evaluation copy is fair but not leak-free. HireItPeople labels come from the site category, not the text, so their text is unchanged.

### 4.6 C6: Final CV table
`data/preprocessed/cv/06_final/cvs.parquet` (and `.csv`): 1,664 rows (Enhancv 1,295, HireItPeople 369). Columns are in section 6. The CV files contain processed text from real people (HireItPeople), so they stay private, under `data/`, which is excluded from version control.

## 5. Hand checks of the rules

Each rule that removes, merges or labels data was checked on a random sample. The samples are in `data/preprocessed/checks/` and `07_labelled/label_check_sample.csv`, with empty `correct (y/n)` columns. **These checks were done by the AI assistant (Claude) reading every sampled row. They should be repeated, at least in part, by a person before the numbers are quoted as final.**

| Rule | Sample | Result | Action taken |
|---|---|---|---|
| J3 not_a_job | 30 random removed rows | 30/30 correct | – |
| J3 test_posting | 30 random removed rows | 27/30. The 3 errors were real jobs in test-engineering teams, such as "Staff Propulsion Engineer (Test)" | `(Test)` no longer counts; only `[Test]` or explicit test titles. Removals fell from 37 to 34 |
| J3 too_short | 30 random removed rows | 30/30 empty or useless (for example "-", "Description here") | – |
| J3 not_english | 30 random removed rows | 30/30 not English | – |
| J3 kept rows | 30 kept rows with the lowest English share, out of 20,000 random kept rows | 5 were in languages with no word list (Hungarian, Lithuanian, Polish, Danish); the rest were English or bilingual with English | Added the "other_latin" density rule; non-English removals rose by 219 (337 rows are now labelled other_latin) |
| J4 near merges | 40 random merged pairs | 38/40 the same job in another place; 2 borderline (same text, different requirement: "ML Intern (PhD)" / "(Masters)") | – |
| J4 exact merges with different titles | 40 random pairs (25,557 of 48,548 exact merges had different titles) | About 33/40 the same job (only the city or store in the title differs); about 7 were different roles sharing one text, such as "Sales Internship" and "Business Analyst Internship" | Merge kept, because identical text is identical to a content-based model; all titles saved in the `titles` column |
| J5 country from location text | 60 random rows | 60/60 correct country. Rows listing several places get one country and one region | Limitation stated |
| J6 job family, first round | 200 random labelled jobs | 176/200 (88%) | Fixed rule order ("AI" no longer outranks "Product Manager" or "Software Engineer"), word fragments ("actor" in "Factors"), hardware departments, medical specialties |
| J6 job family, second round | 200 *new* random labelled jobs | 184/200 (92%; about ±4% at 95% confidence) | Fixed two more fragments afterwards ("Sales" in "Salesforce", "motion" in "Promotions"); the 92% is from before that fix |

The remaining family errors are mostly genuinely ambiguous titles: "Building Engineer" (a facilities job), "Senior RFP Analyst", "Threat Intelligence Specialist" in an Operations department.

## 6. Data dictionary

### Jobs: `data/preprocessed/jobs/08_final/jobs.parquet`

| Column | Type | Meaning |
|---|---|---|
| `job_id` | text | `<source>:<id in source>`, unique |
| `source` | text | greenhouse, lever or ashby |
| `company_key` | text | Board name used to collect the job |
| `company_name` | text | Display name (Greenhouse only) |
| `title` | text | Cleaned title of the kept posting |
| `description` | text | Cleaned description (J2) |
| `family`, `family_from`, `family_rule` | text | Field (J6), where it came from, and the words that decided it |
| `department_raw`, `team_raw` | text | As given by the source, cleaned |
| `location_raw` | text | Main location as given |
| `locations` | JSON text | All distinct locations of the merged postings (J4) |
| `titles` | JSON text | All distinct titles of the merged postings (J4) |
| `country`, `region`, `country_from` | text | ISO country, state/province code, and whether it came from a field or the location text (J5) |
| `country_raw` | text | As given (Lever, Ashby) |
| `workplace_type`, `workplace_type_raw`, `is_remote_raw` | text | Normalised value and source values (J5) |
| `employment_type`, `employment_type_from`, `employment_type_raw` | text | Normalised value, its source, and the source value (J5) |
| `salary_min_year`, `salary_max_year` | float | Yearly salary in `salary_currency` (J5) |
| `salary_currency`, `salary_period`, `salary_interval_raw` | text | Currency code, normalised period, source value |
| `posted_at`, `scraped_at` | timestamp (UTC) | When posted, when collected |
| `posted_year` | integer | Year of `posted_at` |
| `n_postings` | integer | Number of postings merged into this job (1 = no duplicates) |
| `language` | text | `en`, or `unknown` for texts with too few common words to tell (J3) |
| `url` | text | Link to the kept posting |

### CVs: `data/preprocessed/cv/06_final/cvs.parquet`

| Column | Meaning |
|---|---|
| `cv_id` | `<site>:<page id>` |
| `site` | enhancv or hireitpeople |
| `url` | Page address |
| `label_raw` | Enhancv page name, or HireItPeople category |
| `title` | Target job title (Enhancv) or title from the page address (HireItPeople) |
| `family`, `family_rule` | Field (C4) and what decided it |
| `skills` | JSON list of hard skills (Enhancv, 822 CVs) |
| `headline` | Line under the name (Enhancv) |
| `text` | CV text with personal details replaced (C2) |
| `text_title_hidden` | Same text with the target title removed, for evaluation (C5) |
| `n_words` | Words in `text` |
| `dup_group`, `n_pages` | Merge group and number of pages merged into this CV (C3) |

## 7. Decisions to confirm

These choices were made with stated reasons, but they can reasonably go another way. Changing any of them means rerunning only the stage concerned and those after it.

1. **The 19-field list** (J6, C4). Merging or splitting fields only needs edits to `pipeline/families.py`.
2. **No cap per company in the dataset** (J4); the cap moves to ranking and sampling.
3. **Exact-text duplicates merge even when titles differ** (J4), with all titles kept.
4. **English only** (J3). The CVs are English, and most models used later handle English best. 14,696 non-English jobs are kept in `removed.csv` if a multilingual version is wanted later.
5. **200-character minimum** for descriptions (J3).

## 8. Known limitations

- **Hand checks were done by an AI assistant** and should be repeated in part by a person (section 5).
- **Greenhouse jobs lack structured fields:** workplace type is unknown for 85% and employment type for 95%, because Greenhouse does not provide them. Salary is missing for all Greenhouse jobs.
- **Country and region** are a single value. Postings listing several places ("US or Canada") get one of them.
- **Family labels are about 92% accurate** on the second sample, and 4.7% of jobs have none. Evaluation numbers based on families can only be as reliable as these labels.
- **Old postings stay in:** 10.5% were first posted before 2026 (some in 2015–2019), but they were still listed when collected, so they are treated as open.
- **The evaluation copy of Enhancv CVs** still contains single words of the title in 728 CVs (section 4.5).
- **HireItPeople CVs** are older and almost all IT (section 4 of the data report); preprocessing does not change that.
- **Boilerplate** (equal-opportunity statements, benefits lists) is still in descriptions. It was not removed because it is hard to do reliably with rules. A model that only reads the first part of a text (for example a 512-token embedding model) should be given the title and the requirements section first.
