# Job Recommender System

A data science course project. You give it a CV, and it recommends relevant jobs. The work covers the full data pipeline (collection, preprocessing, integration, analysis), then a model and a web app. All data was collected by the team.

## Status

| Stage | Status | Details |
|---|---|---|
| Data collection | Done | 324,858 job postings (Greenhouse, Lever, Ashby) and 2,095 CV pages (Enhancv, HireItPeople): `docs/data_report.md`, `docs/sources.md` |
| Preprocessing | Done | 203,298 distinct jobs and 1,664 distinct CVs: `docs/preprocessing_report.md` |
| Model and evaluation | Planned | |
| Web app | In progress | FastAPI (`api/`) + Vue (`web/`), running on a mock recommender until the model is ready: see "Web app" below |

## Repository layout

```
collectors/        job collectors (Greenhouse, Lever, Ashby), CV collector, board discovery (discover_boards.py)
  boards/          company board names used for collection, one file per platform
pipeline/          preprocessing stages, one script per stage (see docs/preprocessing_report.md)
scripts/           data profiling and hand-check sampling
tests/             unit tests: python -m unittest discover tests
api/, web/         web app backend and frontend (see "Web app")
docs/              reports and guides
data/              NOT in git: raw and preprocessed data (see "Getting the data")
```

## Getting started

```bash
git clone https://github.com/otimeotime/job-recommender-system.git
cd job-recommender-system
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests
```

Python 3.13 is the tested version.

## Getting the data

`data/` is too large for git (about 16 GB) and contains CV text, so it is kept out of the repository. To work with the final job and CV tables you only need `preprocessed_final.zip` (about 240 MB): get it from the team's private shared folder and unzip it in the project folder. The full raw data can be shared the same way on request.

## Web app

```
api/               FastAPI backend: database, CV upload, recommender contract, endpoints
  recommender/     base.py (the contract), mock.py (stand-in until the model exists)
web/               Vue 3 + TypeScript frontend (Vite, Tabler icons, ECharts); design tokens in web/src/styles/theme.css
```

Pages: recommendations from a CV (PDF/TXT upload or pasted text, with filters and 👍/👎 feedback), job search, job detail with similar jobs, data statistics, and an about page.

### Run it with Docker (PostgreSQL)

```bash
docker compose up -d --build                     # http://localhost:8000; 800 demo jobs on first start
docker compose exec app python -m api.load_jobs  # optional: real jobs from data/preprocessed/jobs/08_final/jobs.parquet
docker compose down                              # stop (add -v to also delete the database)
```

PostgreSQL is reachable from the host on port 5433 (user, password and database: `jobs`). To run the API tests on it: create a database `jobs_test`, then `DATABASE_URL=postgresql+psycopg://jobs:jobs@localhost:5433/jobs_test python -m unittest tests.test_web_api`.

### Run it without Docker (SQLite)

```bash
pip install -r requirements.txt             # in the .venv from "Getting started"
python -m api.seed_demo                     # 800 made-up jobs into data/app.db
#   or the real data:  python -m api.load_jobs   (reads data/preprocessed/jobs/08_final/jobs.parquet)
uvicorn api.main:app --reload               # API on http://localhost:8000, docs at /docs

cd web && npm install && npm run dev        # web on http://localhost:5173
```

`npm run build` writes `web/dist`; the API then serves the site itself at http://localhost:8000, so one process is enough for a demo. Settings are in `.env` (copy `.env.example`). The database is SQLite by default; set `DATABASE_URL` to use PostgreSQL. Uploaded CVs are cleaned the same way as the CV data (emails, phones and links replaced) and are never stored.

### Plugging in the real model

The web only calls the interface in `api/recommender/base.py`. To replace the mock:

1. Write a class with `name`, `version`, `__init__(self, session_factory)`, `recommend(cv_text, filters, k)` and `similar(job_id, k)`, returning the dataclasses from `base.py` (job ids, scores 0–1, matched skills, a short reason). The docstring in `base.py` lists the rules: returned jobs must exist, be active and satisfy the filters.
2. Set `RECOMMENDER=yourpackage.module:YourClass` in `.env` and restart the API. Nothing in the web changes.
3. `model_version` is saved with every recommendation (`recommendation_log`) and every 👍/👎 (`feedback`), so the mock and each model version can be compared afterwards.

### Employer postings (new data pipeline)

Employers post jobs on the **Đăng tin** page, one by form or many from a CSV/JSON file (`/api/employer/template.csv` is the template; no login). Each posting goes through `api/ingest.py`, which calls the same functions as the batch preprocessing, so a posted job ends up as it would after stages J1–J7:

receive (raw kept in `job_submissions`) → J1 unify → J2 clean → J3 filter → J4 dedup (against the company's open jobs) → J5 normalize → J6 label → J7 finalize → `jobs` table → data warehouse.

A posting that fails J3 or J4 is not loaded; the page shows the reason. Sending the same company and job code again updates the job.

### Data warehouse

`api/dw.py` keeps a star schema in the PostgreSQL schema `dw`: `fact_job_posting` with `dim_company`, `dim_family`, `dim_country` and `dim_date`. It is rebuilt from `jobs` after `seed_demo` and `load_jobs` (or `python -m api.dw`), updated one job at a time by employer postings, and the Stats page reads from it.

Tests: `python -m unittest tests.test_web_api` (API on a throwaway database), `cd web && npm run build` (type check).

## Secrets

API keys and passwords live in `.env`, which each person creates for themselves and which is never committed.
