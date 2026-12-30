# Job Recommender System

## 1. Introduction

This is a data science course project repository. A user gives a CV, and the system returns the jobs that match it best. We collected 324,858 job postings from three job platforms and 2,095 CV pages from two websites. After cleaning, 203,298 jobs and 1,664 CVs are left. We built two models: a baseline that compares the words of the CV and the job with TF-IDF and cosine similarity, and a hybrid model that also uses pretrained language models. The result is a website that recommends jobs and shows statistics about the job market.

## 2. Contribution

| No. | Full Name | Student ID | Responsibilities |
|---:|---|---|---|
| 1 | Trinh Manh Quynh | 20226064 | Data Collection, Data Preprocessing |
| 2 | Le Nhu Ngoc Son | 20226066 | Exploratory Data Analysis |
| 3 | Bui Thi Thu Uyen | 20225537 | Machine Learning Development, Evaluation |
| 4 | Dang Trong Van | 20226072 | Exploratory Data Analysis |
| 5 | Phan Hoang Tu | 20226068 | Data Warehouse, Website Development |

## 3. Process

**Step 1: Collect data** (`collectors/`). Jobs come from the public APIs of Greenhouse, Lever and Ashby. CVs come from Enhancv and HireItPeople.

**Step 2: Preprocess data** (`pipeline/`). The data can be downloaded here: [preprocessed_final.zip](https://drive.google.com/file/d/1qs4U4o5xsJQMMR-_JY83N7h0Zmwdbiy7/view?usp=sharing).

- Jobs:
  1. Put all sources into one table.
  2. Clean the text.
  3. Remove rows that are not real jobs, are too short or are not in English.
  4. Merge repeated postings.
  5. Put country, salary, workplace and employment type into a fixed format.
  6. Give each job one of 19 job families, such as "Data & AI".
- CVs: take the text out of the web page, replace contact details, remove names, merge repeated CVs and add a job family.

**Step 3: Build the data warehouse** (`api/dw.py`). The jobs are stored in one main table and four tables for company, job family, country and date. The statistics page of the website reads from it. The folder `warehouse/` holds an earlier version that works on its own with SQLite.

**Step 4: Build the models** (`recommender/`). There are two models, each in its own folder:

- **TF-IDF** (`recommender/tfidf/`) turns each job into a list of word weights. A word counts more if it is common in that job but rare in the others. The CV is changed in the same way, and the jobs with the highest cosine similarity are recommended.
- **Hybrid** (`recommender/hybrid/`) adds up three scores: word similarities (TF-IDF, BM25, LSA, job family, title and seniority), the similarity of the texts under a MiniLM model that we fine-tuned, and the similarity of the job titles under JobBERT-v2.

The evaluation is in `recommender/hybrid/` too. Half of the 1,544 labelled CVs are used to choose the settings and the other 772 to test the models, with the target title of the CV hidden.

**Step 5: Build the website** (`api/`, `web/`). The server is written with FastAPI and the pages with Vue. Job seekers can upload a CV (PDF or text) to get matching jobs, or search the jobs themselves. Employers can post jobs, which pass through the same preprocessing steps as our own data. The website also shows statistics about the job market. An uploaded CV is not saved.

The website recommends jobs with the TF-IDF model (`recommender/tfidf/online.py`). The hybrid model can be used instead (`recommender/hybrid/online.py`), but it needs the trained files of Section 5. The setting `RECOMMENDER` in the `.env` file chooses the model.

## 4. Run the website

### With Docker

1. Get the code and start the website with its PostgreSQL database:

   ```bash
   git clone https://github.com/otimeotime/job-recommender-system.git
   cd job-recommender-system
   docker compose up -d --build
   ```

2. Open http://localhost:8000. The website starts with 800 made-up jobs.

3. To use the real jobs, download the data from the link in Step 2, put `jobs.parquet` in `data/preprocessed/jobs/08_final/`, and run:

   ```bash
   docker compose exec app python -m api.load_jobs
   docker compose exec app python -m recommender.tfidf    # builds the TF-IDF index
   docker compose restart app
   ```

`docker compose down` stops the website.

### Without Docker

You need Python 3.13 and Node.js 22.18 or later. The data are then stored in a SQLite file, `data/app.db`.

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd web && npm install && npm run build && cd ..
python -m api.seed_demo          # made-up jobs
uvicorn api.main:app
```

For the real jobs, run `python -m api.load_jobs` and `python -m recommender.tfidf` in place of `python -m api.seed_demo`.

Then open http://localhost:8000. The settings are explained in `.env.example`.

### Weekly crawl

`collectors/weekly.py` collects new jobs from Greenhouse and Lever once a week (no Ashby, no CVs), runs the job steps 01–08 on them, loads them into the website database, closes the Greenhouse and Lever jobs that were taken down, rebuilds the data warehouse and the TF-IDF index. The website reloads the new index by itself. Each run works in `data/weekly/<date>/`, and the two newest runs are kept. A full crawl takes several hours.

```bash
docker compose --profile crawl up -d          # with Docker: runs every Monday at 02:00 UTC
python -m collectors.weekly --schedule        # without Docker: same schedule, keep it running
python -m collectors.weekly                   # one run now
python -m collectors.weekly --limit 3         # quick test with 3 boards per source
```

### Tests

```bash
python -m unittest discover -s tests -t .
```

## 5. Train and evaluate the hybrid model

The website does not need this unless it uses the hybrid model. Training needs an NVIDIA graphics card and takes about two and a half hours in total. The whole data zip is needed, not only `jobs.parquet`.

1. Install the extra packages:

   ```bash
   pip install -r requirements.txt -r recommender/hybrid/requirements.txt
   ```

2. Choose the settings of the word similarities and test them:

   ```bash
   python -m recommender.hybrid.experiments
   python -m recommender.hybrid.improve
   python -m recommender.hybrid.report
   ```

   After this step, `python -m recommender.hybrid.recommend my_cv.pdf` recommends jobs for one CV with the word similarities.

3. Prepare the candidates and the text vectors, and fine-tune MiniLM:

   ```bash
   python -m recommender.hybrid.candidates
   python -m recommender.hybrid.embed cache
   python -m recommender.hybrid.embed encode minilm jobbert
   python -m recommender.hybrid.finetune data
   python -m recommender.hybrid.finetune train a-p1 --stage a
   python -m recommender.hybrid.finetune train a1-then-b --stage b --init a-p1 --fold dev80
   python -m recommender.hybrid.finetune train ft-ab-dev --stage b --init a-p1 --fold dev
   python -m recommender.hybrid.finetune encode a1-then-b ft-minilm-ab-dev80 --epoch 1
   python -m recommender.hybrid.finetune encode ft-ab-dev ft-minilm-ab --epoch 1 --selection-emb ft-minilm-ab-dev80
   ```

4. Combine the scores and compare the models:

   ```bash
   python -m recommender.hybrid.fuse
   python -m recommender.hybrid.compare
   ```

The results are saved in `data/models/`.

## 6. References

- Data: [Greenhouse Job Board API](https://developers.greenhouse.io/job-board.html), [Lever Postings API](https://github.com/lever/postings-api), [Ashby](https://www.ashbyhq.com), [Enhancv](https://enhancv.com), [HireItPeople](https://www.hireitpeople.com)
- TF-IDF: G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval", *Information Processing & Management*, 1988.
- Pretrained models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [JobBERT-v2](https://huggingface.co/TechWolf/JobBERT-v2)
- Finding repeated postings (MinHash): A. Broder, "On the resemblance and containment of documents", *Compression and Complexity of Sequences*, 1997.
- Main tools: [scikit-learn](https://scikit-learn.org), [FastAPI](https://fastapi.tiangolo.com), [Vue](https://vuejs.org), [pdfplumber](https://github.com/jsvine/pdfplumber), [RapidOCR](https://github.com/RapidAI/RapidOCR)
