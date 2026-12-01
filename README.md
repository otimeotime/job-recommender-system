# Job Recommender System

A data science course project. You give it a CV, and it recommends relevant jobs. The work covers the full data pipeline (collection, preprocessing, integration, analysis), then a model and a web app. All data was collected by the team.

## Status

| Stage | Status | Details |
|---|---|---|
| Data collection | Done | 324,858 job postings (Greenhouse, Lever, Ashby) and 2,095 CV pages (Enhancv, HireItPeople): `docs/data_report.md`, `docs/sources.md` |
| Preprocessing | Done | 203,298 distinct jobs and 1,664 distinct CVs: `docs/preprocessing_report.md` |
| Database | Built, being set up by the team | PostgreSQL 16: `docs/database.md`, `docs/postgres_setup.md` |
| Model and evaluation | Planned | `docs/modeling_and_evaluation.md` |
| Web app | Planned | |

## Repository layout

```
collectors/        job and CV collectors (Lever, Ashby, CV sites); greenhouse_scraper.py, discover_boards.py
pipeline/          preprocessing stages, one script per stage (see docs/preprocessing_report.md)
db/                database schema (migrations/) and build script (manage.py)
scripts/           data profiling and hand-check sampling
tests/             unit tests: python -m unittest discover tests
docs/              reports and guides
ratings/           hand relevance ratings, one CSV per person (created when the first one is exported)
*_boards.txt       company board names used for collection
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

`data/` is too large for git (about 16 GB) and contains CV text, so it is kept out of the repository. To build the database you only need `db_inputs.zip` (about 240 MB): get it from the team's private shared folder and unzip it in the project folder. The full raw data can be shared the same way on request. Details are in `docs/github_setup.md`.

## Secrets

Connection details and API keys live in `.env`, which is never committed. `.env.example` shows the format.
