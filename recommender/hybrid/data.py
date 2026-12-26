"""Loading the final job and CV tables, and the development/test split of the CVs."""
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

JOBS_FILE = Path("data/preprocessed/jobs/08_final/jobs.parquet")
CVS_FILE = Path("data/preprocessed/cv/06_final/cvs.parquet")
MODELS = Path("data/models")

# Everything the recommender shows or needs, except the descriptions (read in batches, see descriptions()).
JOB_COLUMNS = ["job_id", "company_key", "company_name", "title", "family", "location_raw",
               "workplace_type", "employment_type", "country", "url"]
CV_COLUMNS = ["cv_id", "site", "title", "family", "skills", "text", "text_title_hidden", "dup_group"]


def _strings(df):
    for c in df.columns:
        if df[c].dtype != "int64":
            df[c] = df[c].fillna("").astype(str)
    return df


def load_jobs(columns=JOB_COLUMNS):
    return _strings(pq.read_table(JOBS_FILE, columns=columns).to_pandas())


def descriptions(batch_size=20000):
    """Yield job descriptions one at a time, in table order, without holding all 1.6 GB of text in memory."""
    for batch in pq.ParquetFile(JOBS_FILE).iter_batches(batch_size=batch_size, columns=["description"]):
        yield from (d or "" for d in batch.column(0).to_pylist())


def job_descriptions(indices):
    """{row index: description} for the given rows only, in one pass over the file."""
    wanted = set(int(i) for i in indices)
    return {i: d for i, d in enumerate(descriptions()) if i in wanted}


def load_cvs():
    cvs = _strings(pq.read_table(CVS_FILE, columns=CV_COLUMNS).to_pandas())
    # Pages merged in step C3 share a dup_group; a CV with no duplicate is its own group.
    cvs["group"] = cvs.dup_group.where(cvs.dup_group != "", cvs.cv_id)
    return cvs


def split_cvs(cvs, seed=0):
    """Split the labelled CVs in half: development (for choosing settings) and test (used once, at the end).

    The split is stratified by family, and CVs that share a dup_group stay on the same side.
    """
    labelled = cvs[cvs.family != ""].reset_index(drop=True)
    folds = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    dev, test = next(folds.split(labelled, labelled.family, labelled.group))
    return labelled.iloc[dev].reset_index(drop=True), labelled.iloc[test].reset_index(drop=True)
