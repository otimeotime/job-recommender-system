-- 001: first version of the job recommender database.
--
-- Data tables (families, companies, jobs, cvs, removed_jobs, job_merges, pipeline_runs) are
-- rebuilt from the preprocessing outputs by `python -m db.manage load`; never edit them by hand.
-- relevance_ratings holds work done inside the database (hand ratings), so it is never cleared
-- by a reload and has no foreign keys to the data tables: a reload must not delete ratings.

CREATE TABLE families (
    name        text PRIMARY KEY,
    sort_order  smallint NOT NULL
);

CREATE TABLE companies (
    company_id    serial PRIMARY KEY,
    company_key   text NOT NULL UNIQUE,      -- board name used to collect jobs, e.g. 'stripe'
    display_name  text                       -- only Greenhouse gives one
);

CREATE TABLE jobs (
    job_id               text PRIMARY KEY,   -- '<source>:<id in source>'
    source               text NOT NULL CHECK (source IN ('greenhouse', 'lever', 'ashby')),
    company_id           integer NOT NULL REFERENCES companies,
    title                text NOT NULL,
    description          text NOT NULL,
    family               text REFERENCES families,          -- NULL = no rule matched
    family_from          text,
    family_rule          text,
    department_raw       text,
    team_raw             text,
    location_raw         text,
    locations            jsonb NOT NULL DEFAULT '[]',       -- all locations of merged postings
    titles               jsonb NOT NULL DEFAULT '[]',       -- all titles of merged postings
    country              char(2),
    region               text,
    country_from         text,
    country_raw          text,
    workplace_type       text NOT NULL CHECK (workplace_type IN ('remote', 'hybrid', 'onsite', 'unknown')),
    workplace_type_raw   text,
    is_remote_raw        text,
    employment_type      text NOT NULL CHECK (employment_type IN
                         ('full_time', 'part_time', 'full_or_part_time', 'contract', 'internship', 'temporary', 'unknown')),
    employment_type_from text,
    employment_type_raw  text,
    salary_min_year      numeric(14, 2),
    salary_max_year      numeric(14, 2),
    salary_currency      char(3),
    salary_period        text,
    salary_interval_raw  text,
    posted_at            timestamptz,
    posted_year          smallint,
    scraped_at           timestamptz,
    n_postings           integer NOT NULL CHECK (n_postings >= 1),
    language             text,
    url                  text,
    -- Full-text search over title (weight A) and the first 20,000 characters of the description
    -- (weight B). The cut keeps every value under PostgreSQL's 1 MB tsvector limit.
    search               tsvector GENERATED ALWAYS AS (
                           setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                           setweight(to_tsvector('english', left(description, 20000)), 'B')
                         ) STORED,
    CHECK (salary_min_year IS NULL OR salary_max_year IS NULL OR salary_min_year <= salary_max_year)
);

CREATE TABLE cvs (
    cv_id              text PRIMARY KEY,     -- '<site>:<page id>'
    site               text NOT NULL CHECK (site IN ('enhancv', 'hireitpeople')),
    url                text,
    label_raw          text,
    title              text,
    family             text REFERENCES families,
    family_rule        text,
    skills             jsonb NOT NULL DEFAULT '[]',
    headline           text,
    text               text NOT NULL,
    text_title_hidden  text NOT NULL,
    n_words            integer,
    dup_group          text,
    n_pages            integer
);

-- Rows removed in stage J3, with the reason, for reporting.
CREATE TABLE removed_jobs (
    job_id             text PRIMARY KEY,
    source             text NOT NULL,
    company_key        text,
    title              text,
    reason             text NOT NULL,
    detail             text,
    description_start  text
);

-- Postings merged in stage J4: job_id was a duplicate of kept_job_id.
CREATE TABLE job_merges (
    job_id       text PRIMARY KEY,
    kept_job_id  text NOT NULL REFERENCES jobs,
    match        text NOT NULL CHECK (match IN ('exact', 'near'))
);

-- The log of every preprocessing stage, as written by the pipeline.
CREATE TABLE pipeline_runs (
    stage      text PRIMARY KEY,
    log        jsonb NOT NULL,
    loaded_at  timestamptz NOT NULL DEFAULT now()
);

-- Hand ratings of recommended jobs (evaluation plan, part B). Shared between teammates through
-- `python -m db.manage export-ratings` / `import-ratings` (CSV files in ratings/).
CREATE TABLE relevance_ratings (
    cv_id      text NOT NULL,
    job_id     text NOT NULL,
    rater      text NOT NULL,                -- short name of the person rating
    rating     smallint NOT NULL CHECK (rating IN (0, 1, 2)),  -- 0 not relevant, 1 partly, 2 good fit
    method     text,                         -- which model suggested the job, e.g. 'tfidf-v1'
    note       text,
    rated_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (cv_id, job_id, rater)
);

CREATE INDEX jobs_company_idx    ON jobs (company_id);
CREATE INDEX jobs_family_idx     ON jobs (family);
CREATE INDEX jobs_country_idx    ON jobs (country);
CREATE INDEX jobs_workplace_idx  ON jobs (workplace_type);
CREATE INDEX jobs_posted_idx     ON jobs (posted_at);
CREATE INDEX jobs_search_idx     ON jobs USING gin (search);
CREATE INDEX cvs_family_idx      ON cvs (family);
CREATE INDEX merges_kept_idx     ON job_merges (kept_job_id);
CREATE INDEX removed_reason_idx  ON removed_jobs (reason);
CREATE INDEX ratings_job_idx     ON relevance_ratings (job_id);

-- Convenience views for the report and the web app.
CREATE VIEW job_family_counts AS
    SELECT coalesce(family, '(unlabelled)') AS family, count(*) AS jobs
    FROM jobs GROUP BY 1 ORDER BY 2 DESC;

CREATE VIEW evaluation_cvs AS          -- CVs usable for family-based evaluation
    SELECT cv_id, site, family, text_title_hidden FROM cvs WHERE family IS NOT NULL;

CREATE VIEW rating_summary AS
    SELECT method, rater, count(*) AS ratings,
           round(avg((rating >= 1)::int), 3) AS share_relevant,
           round(avg(rating), 3) AS mean_rating
    FROM relevance_ratings GROUP BY method, rater;
