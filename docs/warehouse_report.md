# Data Warehouse Report

The data warehouse holds the 203,298 jobs of the final job table in a form made for counting and comparing. This report describes the version in `warehouse/`, which works on its own with SQLite. The website uses the same tables, built by `api/dw.py`.

```bash
python -m warehouse.dw       # build it: data/warehouse/warehouse.db and load_log.json
```

## 1. Where it fits

```
collection → preprocessing (J1–J7) → jobs.parquet ─┬→ warehouse/dw.py → warehouse.db → Statistics page
                                                   └→ recommender/tfidf/ → index → job recommendations
```

`jobs.parquet` is one wide table: every row repeats its company, family and country as text, next to a long description. That suits the model, which reads the descriptions. The warehouse suits analysis: it keeps only what is counted, and stores each repeated value once. Both are built from the same file and share `job_id`.

## 2. Star schema

One **fact** table has one row per job (its *grain*). Four **dimension** tables describe what jobs are grouped by. The fact table points to each dimension with a number (a *key*).

```mermaid
erDiagram
    dim_company  ||--o{ fact_job_posting : company_id
    dim_family   ||--o{ fact_job_posting : family_id
    dim_country  ||--o{ fact_job_posting : country_id
    dim_date     |o--o{ fact_job_posting : posted_date_id
```

| Table | Rows | Columns |
|---|---|---|
| `fact_job_posting` | 203,298 | `job_id`, the four keys, `source`, `workplace_type`, `employment_type`, `salary_min_year`, `salary_max_year`, `salary_currency`, `n_postings`, `is_active` |
| `dim_company` | 10,563 | `company_id`, `company_key` (board name), `company_name` (display name) |
| `dim_family` | 20 | `family_id`, `name`: the 19 families, and `""` for jobs with no label |
| `dim_country` | 135 | `country_id`, `code`: 134 countries, and `""` for unknown |
| `dim_date` | 2,172 | `date_id` (yyyymmdd), `day`, `year`, `quarter`, `month`, `month_key` (YYYY-MM) |

Design choices:

- **Unknown family or country is a row (`""`), not a missing key**, so joining never drops a job. The date is the exception: 48 jobs have no posting date, so their key is empty and the join to `dim_date` must be a `LEFT JOIN`.
- **Workplace, employment type and source stay in the fact table.** They have a handful of values and no attributes of their own, so a dimension would add a join and nothing else.
- **`is_active` is true for every job here**, because every collected posting was open at collection time. It is kept for the web app on the `feature/web` branch, which can close jobs.
- **Descriptions are left out.** `job_id` leads back to `jobs.parquet`.

## 3. Loading

`warehouse/dw.py`:

1. **Extract:** read 13 of the 35 columns of `jobs.parquet`.
2. **Transform:** list the distinct companies, families, countries and days, number them, and replace the text in each job by those numbers.
3. **Load:** fill the dimensions, then the fact table, in one transaction.
4. **Check:** the build fails unless jobs read = fact rows = rows after joining all dimensions.
5. **Replace:** the finished file takes the place of the old one, so the website never reads a half-filled warehouse.

It is a full rebuild each time. That takes about 4 seconds and 0.5 GB of RAM, so loading only the changes is not worth the extra code.

The database is SQLite, a single file that needs no server. With `WAREHOUSE_URL=postgresql+psycopg://user:password@host/db`, the same code fills a PostgreSQL schema called `dw`.

## 4. Example query

Every chart except the salary one is a `GROUP BY` over the star. For example, the remote share by family (SQLite):

```sql
SELECT f.name, COUNT(*) AS jobs, AVG(p.workplace_type = 'remote') AS remote_share
FROM fact_job_posting p
JOIN dim_family f ON f.family_id = p.family_id
WHERE f.name <> ''
GROUP BY f.name
ORDER BY remote_share DESC;
```

The page's queries are in `warehouse/stats.py`. Salary quartiles are computed in pandas, because SQLite has no median function.

## 5. Checks

- **Tests:** `tests/test_warehouse.py` has 12 tests on a small made-up job table. They cover the row counts, the joins, jobs with missing values, rebuilding, and every query.
- **Against pandas:** the totals, jobs by family, jobs by month and median salaries equal the same numbers computed directly from `jobs.parquet`.
- **Against the `feature/web` warehouse:** all 203,298 jobs were compared column by column with the warehouse built by that branch's code. Everything is equal except the company name of 3,330 jobs at 37 companies, which is blank there and filled here (see section 6).
- **PostgreSQL:** a build on a temporary PostgreSQL server gave the same answers as SQLite for every query on the page.

## 6. Relation to the `feature/web` branch

The design comes from `api/dw.py` on that branch, and the tables and columns have the same names. What differs:

| | `feature/web` | Here |
|---|---|---|
| Filled from | the web app's `jobs` table | `jobs.parquet`, directly |
| Updates | full rebuild, or one job when an employer posts | full rebuild |
| Company names | blank when the first posting read has no display name | taken from any posting that has one |

The one-job update was not brought over, because this site has no page for posting jobs.

## 7. Limitations

- **A company is its board name**, the same rule as deduplication (J4). 57 board names appear on more than one source. Some are one company (Binance, Kalshi), others are not (`momentic` is a software company on Ashby and a fitness studio on Greenhouse). 641 jobs (0.3%) at 44 companies take their display name from another source, and some of those names are wrong.
- **Months are not a hiring trend.** Only postings still open at collection were collected, so older months are nearly empty, and November 2026 is incomplete.
- **Salaries cover a minority of jobs.** 17% of jobs state a salary, and the page shows only those in US dollars. A few values are clearly wrong at the source (from 1 dollar to 416 million a year), so the page shows medians and quartiles, never averages.
- **Workplace type is missing for many jobs**, shown as "Not stated".
