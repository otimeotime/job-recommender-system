# Job Recommender System

A data science course project. You give it a CV, and it recommends relevant jobs. The work covers the full data pipeline (collection, preprocessing, integration, analysis), then a model and a web app. All data was collected by the team.

## Status

| Stage | Status | Details |
|---|---|---|
| Data collection | Done | 324,858 job postings (Greenhouse, Lever, Ashby) and 2,095 CV pages (Enhancv, HireItPeople): `docs/data_report.md`, `docs/sources.md` |
| Preprocessing | Done | 203,298 distinct jobs and 1,664 distinct CVs: `docs/preprocessing_report.md` |
| Model and evaluation | In progress | Version 1 (TF-IDF + cosine similarity): CV parser and model done, evaluation planned, `docs/model_report.md` |
| Web app | Version 1 | Streamlit site: upload a CV, get ranked jobs (`app.py`) |

## Repository layout

```
collectors/        job collectors (Greenhouse, Lever, Ashby), CV collector, board discovery (discover_boards.py)
  boards/          company board names used for collection, one file per platform
pipeline/          preprocessing stages, one script per stage (see docs/preprocessing_report.md)
app.py             the website (Streamlit): CV in, recommended jobs out
recommender/       model code: CV parser (cv_parser.py), TF-IDF model (tfidf.py); see docs/model_report.md
scripts/           data profiling, hand-check sampling, CV parser check (check_cv_parser.py)
tests/             unit tests: python -m unittest discover tests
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

## Running the website

Needs the final job table (see "Getting the data"). Build the TF-IDF index once, then start the site:

```bash
python -m recommender.tfidf      # about 1.5 minutes, 2.5 GB of RAM; writes data/model/tfidf/ (about 530 MB)
streamlit run app.py             # open http://localhost:8501
```

Upload a CV as a PDF, or paste its text. The sidebar sets the number of jobs, the most jobs shown from one company, and workplace and country filters. CVs are read in memory and never stored.

## Getting the data

`data/` is too large for git (about 16 GB) and contains CV text, so it is kept out of the repository. To work with the final job and CV tables you only need `preprocessed_final.zip` (about 240 MB): get it from the team's private shared folder and unzip it in the project folder. The full raw data can be shared the same way on request.

## Secrets

API keys and passwords live in `.env`, which each person creates for themselves and which is never committed.
