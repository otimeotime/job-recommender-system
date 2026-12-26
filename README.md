# Job Recommender System

## 1. Introduction

This is a data science course project repository. A user gives a CV, and the system returns the jobs that match it best. We collected 324,858 job postings from three job platforms and 2,095 CV pages from two websites. After cleaning, 203,298 jobs and 1,664 CVs are left. The system compares the words in the CV with the words in each job, using TF-IDF and cosine similarity. The result is a website that recommends jobs and shows statistics about the job market.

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

**Step 3: Build the data warehouse** (`warehouse/`). The jobs are stored in a small SQLite database, with one main table and four tables for company, job family, country and date. The Statistics page reads from it.

**Step 4: Build the model** (`recommender/`). TF-IDF turns each job into a list of word weights. A word counts more if it is common in that job but rare in the others. The CV is changed in the same way, and the jobs with the highest cosine similarity are recommended. The model has not been evaluated yet.

**Step 5: Build the website** (`app.py`, `pages/`). The site is made with Streamlit. It reads a CV as a PDF or as pasted text, and uses OCR for scanned pages. The CV is not saved.

## 4. Run the website

You need Python 3.13 and about 2.5 GB of free memory.

1. Get the code and install the packages:

   ```bash
   git clone https://github.com/otimeotime/job-recommender-system.git
   cd job-recommender-system
   python3 -m venv .venv
   source .venv/bin/activate        # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Download the data from the link in Step 2 and put the zip file in the project folder. The website needs only one file from it:

   ```bash
   unzip preprocessed_data.zip data/preprocessed/jobs/08_final/jobs.parquet
   ```

   Without `unzip`, open the zip file and copy `jobs.parquet` to the same path in the project folder.

3. Build the data warehouse and the model. This is needed only once and takes about 2 minutes:

   ```bash
   python -m warehouse.dw
   python -m recommender.tfidf
   ```

4. Start the website and open http://localhost:8501:

   ```bash
   streamlit run app.py
   ```

Upload a CV or paste its text to get jobs. Open **Statistics** in the sidebar to see the charts.

## 5. References

- Data: [Greenhouse Job Board API](https://developers.greenhouse.io/job-board.html), [Lever Postings API](https://github.com/lever/postings-api), [Ashby](https://www.ashbyhq.com), [Enhancv](https://enhancv.com), [HireItPeople](https://www.hireitpeople.com)
- TF-IDF: G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval", *Information Processing & Management*, 1988.
- Finding repeated postings (MinHash): A. Broder, "On the resemblance and containment of documents", *Compression and Complexity of Sequences*, 1997.
- Main tools: [scikit-learn](https://scikit-learn.org), [Streamlit](https://streamlit.io), [pdfplumber](https://github.com/jsvine/pdfplumber), [RapidOCR](https://github.com/RapidAI/RapidOCR)
