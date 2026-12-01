# Project Database (PostgreSQL)

For: everyone on the team. Installing PostgreSQL itself is covered in `docs/postgres_setup.md`.

## How the team shares one database design

Everyone runs **their own local database**. Nobody needs a shared server, and nobody can break someone else's copy. All copies stay identical because each is built the same way from the same inputs:

| What | Where it lives | Shared how |
|---|---|---|
| **Schema**: tables, columns, indexes, views | `db/migrations/NNN_name.sql` | git |
| **Build script** | `db/manage.py` | git |
| **Data**: preprocessed jobs and CVs | `data/preprocessed/...` (private, not in git) | `data/db_inputs.zip`, shared privately (e.g. a Google Drive folder only the team can open) |
| **Hand ratings**: the only data created *inside* the database | `ratings/<name>.csv` | git, one file per person |
| **Connection details** | `.env` (personal, not in git) | not shared; `.env.example` shows the format |

Every ID comes from the data (`greenhouse:8004516003`, `enhancv:qa-analyst`), not from the database, so a rating made on one teammate's database means the same thing on everyone else's.

## First-time setup for a teammate

1. Install PostgreSQL 16 and create the `jobrec` database: `docs/postgres_setup.md`, steps 1–5.
2. `git pull`, then get `db_inputs.zip` from the shared folder and unzip it in the project folder. It creates `data/preprocessed/...`.
3. Build:
   ```bash
   . .venv/bin/activate && pip install -r requirements.txt
   python -m db.manage migrate
   python -m db.manage load          # about 4 minutes
   python -m db.manage import-ratings
   python -m db.manage check
   ```

## Everyday workflow

| Situation | Who | Commands |
|---|---|---|
| Pulled new commits | everyone | `python -m db.manage migrate` (does nothing if there is nothing new) |
| The pipeline changed the data | the person who ran it: `python -m db.manage pack`, upload `data/db_inputs.zip` | everyone else: unzip the new file, then `python -m db.manage load` |
| You rated some jobs | you | `python -m db.manage export-ratings --rater <yourname>`, then commit `ratings/<yourname>.csv` |
| Others committed ratings | everyone | `git pull`, then `python -m db.manage import-ratings` |

## Changing the schema

1. **Never edit a migration that has been committed.** Teammates have already applied it, and an edit would not reach their databases.
2. Add a new file with the next number, for example `db/migrations/002_add_recommendations.sql`, containing only the change (`CREATE TABLE ...`, `ALTER TABLE ... ADD COLUMN ...`).
3. Run `python -m db.manage migrate` and test it.
4. If the change adds a column that `load` should fill, update `db/manage.py` in the same commit.
5. Commit both. Teammates get it with `git pull` and `migrate`.

Each migration runs in one transaction, so a failing migration changes nothing. `schema_migrations` records which ones are applied.

## What `load` does

- It replaces the data tables (`families`, `companies`, `jobs`, `cvs`, `removed_jobs`, `job_merges`, `pipeline_runs`) with the contents of `data/preprocessed/`, in one transaction: if anything fails, the old data stays.
- It **never touches `relevance_ratings`**. For that reason ratings have no foreign keys to `jobs` or `cvs`: a reload must not delete people's work. `check` reports any rating whose job or CV is no longer in the data, for example after the pipeline drops a job.
- It takes about 4 minutes. Most of that is computing the full-text search column for 203,298 jobs.

## Tables

| Table | Rows | Contents |
|---|---:|---|
| `jobs` | 203,298 | The final job table (preprocessing report, section 6), plus `search`, a full-text index over the title and description |
| `companies` | 10,563 | One row per company board; `jobs.company_id` points here |
| `families` | 19 | The shared field list; `jobs.family` and `cvs.family` point here |
| `cvs` | 1,664 | The final CV table, including `text_title_hidden` for evaluation |
| `removed_jobs` | 19,710 | Rows removed in stage J3, with the reason |
| `job_merges` | 101,850 | Duplicate postings merged in J4: `job_id` was merged into `kept_job_id` |
| `pipeline_runs` | 8 | The log of every preprocessing stage, as JSON |
| `relevance_ratings` | – | Hand ratings: `cv_id`, `job_id`, `rater`, `rating` (0 not relevant, 1 partly, 2 good fit), `method` (which model suggested the job), `note`, `rated_at` |
| `schema_migrations` | – | Which migration files have been applied |

Views: `job_family_counts`, `evaluation_cvs` (CVs that have a field), `rating_summary` (share of relevant jobs per method and rater).

## Example queries

```sql
-- Full-text search, best matches first (about 50 ms)
SELECT job_id, title, ts_rank(search, q) AS rank
FROM jobs, websearch_to_tsquery('english', 'python data engineer spark') AS q
WHERE search @@ q
ORDER BY rank DESC LIMIT 10;

-- Remote data jobs in the US with a salary
SELECT title, salary_min_year, salary_max_year, salary_currency, url
FROM jobs
WHERE family = 'Data & AI' AND country = 'US' AND workplace_type = 'remote' AND salary_min_year IS NOT NULL;

-- Why rows were removed (for the report)
SELECT reason, count(*) FROM removed_jobs GROUP BY reason ORDER BY 2 DESC;

-- All postings merged into one job
SELECT job_id, match FROM job_merges WHERE kept_job_id = 'greenhouse:4783596007';

-- Record a rating
INSERT INTO relevance_ratings (cv_id, job_id, rater, rating, method)
VALUES ('enhancv:qa-analyst', 'greenhouse:8004516003', 'an', 2, 'tfidf-v1');
```

## Privacy

`cvs` holds processed text from real CVs (HireItPeople). It contains no names, emails or phone numbers, but it should still stay inside the team: share `db_inputs.zip` only through a private folder, and never put it, or a database dump, in a public place. Ratings files contain only IDs and scores, so they are safe to commit.

## Tests

`tests/test_db.py` tests migrations, constraints and the rating round trip. It needs a separate, empty database, because it **deletes everything in it**:

```bash
sudo -u postgres createdb --owner=jobrec jobrec_test
TEST_DATABASE_URL=postgresql://jobrec:YOUR_PASSWORD@localhost:5432/jobrec_test python -m unittest tests.test_db
```

Without `TEST_DATABASE_URL`, these tests are skipped.
