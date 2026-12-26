"""Read the final job and CV tables, and split the labelled CVs into a development half and a test
half. The other scripts of this folder all use these functions.
"""
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

JOBS_FILE = Path("data/preprocessed/jobs/08_final/jobs.parquet")  # final job table
CVS_FILE = Path("data/preprocessed/cv/06_final/cvs.parquet")  # final CV table
MODELS = Path("data/models")  # folder of all saved models and results

# Everything the recommender shows or needs, except the descriptions (read in batches, see descriptions()).
JOB_COLUMNS = ["job_id", "company_key", "company_name", "title", "family", "location_raw",
               "workplace_type", "employment_type", "country", "url"]
# CV columns that are read
CV_COLUMNS = ["cv_id", "site", "title", "family", "skills", "text", "text_title_hidden", "dup_group"]


def _strings(df):
    """Usage: Turn text columns into strings, with "" for empty values.
    Input: df (table).
    Output: the same table.
    """
    for c in df.columns:
        if df[c].dtype != "int64":
            df[c] = df[c].fillna("").astype(str)
    return df


def load_jobs(columns=JOB_COLUMNS):
    """Usage: Read the job table without the descriptions.
    Input: columns.
    Output: a table.
    """
    return _strings(pq.read_table(JOBS_FILE, columns=columns).to_pandas())


def descriptions(batch_size=20000):
    """Usage: Read the job descriptions in table order, without keeping them all in memory.
    Input: batch_size (rows read at a time).
    Output: yields one description per job.
    """
    for batch in pq.ParquetFile(JOBS_FILE).iter_batches(batch_size=batch_size, columns=["description"]):
        yield from (d or "" for d in batch.column(0).to_pylist())


def job_descriptions(indices):
    """Usage: Read the descriptions of some jobs.
    Input: indices (row numbers).
    Output: a dict of row number -> description.
    """
    wanted = set(int(i) for i in indices)
    return {i: d for i, d in enumerate(descriptions()) if i in wanted}


def load_cvs():
    """Usage: Read the CV table, and give copies of the same CV one group name.
    Input: none.
    Output: a table.
    """
    cvs = _strings(pq.read_table(CVS_FILE, columns=CV_COLUMNS).to_pandas())
    # Pages merged in step C3 share a dup_group; a CV with no duplicate is its own group.
    cvs["group"] = cvs.dup_group.where(cvs.dup_group != "", cvs.cv_id)
    return cvs


def split_cvs(cvs, seed=0):
    """Usage: Split the labelled CVs in half: development (to choose settings) and test (for the
    final scores). Families are spread evenly, and copies of a CV stay on the same side.
    Input: cvs, seed (random seed).
    Output: (development table, test table).
    """
    labelled = cvs[cvs.family != ""].reset_index(drop=True)
    folds = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    dev, test = next(folds.split(labelled, labelled.family, labelled.group))
    return labelled.iloc[dev].reset_index(drop=True), labelled.iloc[test].reset_index(drop=True)
