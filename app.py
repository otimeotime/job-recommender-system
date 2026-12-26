"""The job recommender website: upload a CV (PDF) or paste its text and get the most similar jobs.
Build the job index once with `python -m recommender.tfidf`, then start the site with
`streamlit run app.py`.
"""
import re

import pandas as pd
import streamlit as st

from recommender.cv_parser import CVParseError, parse_cv
from recommender.tfidf import MODEL_DIR, SNIPPET_CHARS, EmptyCVError, Recommender, clean_pasted_cv

st.set_page_config(page_title="Job Recommender", page_icon="💼", layout="wide")

WORKPLACE_LABELS = {  # workplace code -> name shown on the page
    "remote": "Remote", "hybrid": "Hybrid", "onsite": "On-site", "unknown": "Not stated"}
EMPLOYMENT_LABELS = {  # employment code -> name shown on the page
    "full_time": "Full-time", "part_time": "Part-time", "contract": "Contract",
    "internship": "Internship", "temporary": "Temporary",
    "full_or_part_time": "Full- or part-time"}
MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|$<>~])")  # finds Markdown symbols, so md() can escape them


def md(text):
    """Usage: Escape Markdown symbols so a text is shown as it is.
    Input: text (any value).
    Output: the escaped text.
    """
    return MD_SPECIAL.sub(r"\\\1", str(text or ""))


@st.cache_resource(show_spinner="Loading the job index (about 5 seconds)...")
def load_model():
    """Usage: Load the recommender once and keep it in the cache.
    Input: none.
    Output: a Recommender.
    """
    return Recommender.load()


@st.cache_data(show_spinner=False, max_entries=20)
def parse_pdf(data):
    """Usage: Read an uploaded CV and cache the result.
    Input: data (the PDF as bytes).
    Output: (text, pages, words, pages read by OCR, warnings).
    """
    cv = parse_cv(data)
    return cv.text, cv.n_pages, cv.n_words, cv.ocr_pages, cv.warnings


def txt(value):
    """Usage: Turn a job field into text.
    Input: value (can be None or NaN).
    Output: the text, or "" when the value is missing.
    """
    return "" if value is None or pd.isna(value) else str(value)


def salary(job):
    """Usage: Write the yearly salary of a job as text.
    Input: job (one result row).
    Output: the salary text, or "" when there is no salary.
    """
    low, high, currency = job.salary_min_year, job.salary_max_year, txt(job.salary_currency)
    if pd.isna(low) and pd.isna(high):
        return ""
    parts = [f"{v:,.0f}" for v in (low, high) if not pd.isna(v)]
    return f"{currency} {' – '.join(dict.fromkeys(parts))} a year".strip()


def show_job(job):
    """Usage: Draw one job on the page.
    Input: job (one result row).
    Output: none.
    """
    with st.container(border=True):
        left, right = st.columns([5, 1])
        with left:
            st.markdown(f"**{job['rank']}. {md(txt(job.title))}**  \n{md(txt(job.company))}")
            details = [txt(job.location_raw) or txt(job.country),
                       WORKPLACE_LABELS.get(txt(job.workplace_type), "") if job.workplace_type != "unknown" else "",
                       EMPLOYMENT_LABELS.get(txt(job.employment_type), ""), salary(job), txt(job.family)]
            st.caption(" · ".join(md(d) for d in details if d))
        with right:
            st.metric("Match", f"{job.score:.2f}", help="Cosine similarity of the TF-IDF vectors "
                      "of your CV and this job: 0 = no shared words, 1 = the same word profile.")
        st.markdown("Shared keywords: " + ", ".join(f"`{t}`" for t in job.shared_terms))
        with st.expander("Description"):
            snippet = txt(job.snippet)
            st.text(snippet + ("…" if len(snippet) >= SNIPPET_CHARS else ""))
        if txt(job.url):
            st.link_button("Open the posting", txt(job.url))


def sidebar(model):
    """Usage: Draw the options in the sidebar.
    Input: model (a Recommender).
    Output: a dict of options for model.recommend().
    """
    st.sidebar.header("Options")
    k = st.sidebar.slider("Number of jobs", 5, 50, 10, step=5)
    cap = st.sidebar.selectbox("Most jobs from one company", [1, 2, 3, 5, "No limit"], index=1)
    workplace = st.sidebar.multiselect("Workplace", ["remote", "hybrid", "onsite"],
                                       format_func=WORKPLACE_LABELS.get,
                                       help="Leave empty for all jobs, including those that don't say.")
    counts = model.jobs["country"].replace("", pd.NA).dropna().value_counts()
    countries = st.sidebar.multiselect("Country", counts.index.tolist(),
                                       format_func=lambda c: f"{c} ({counts[c]:,} jobs)",
                                       help="Leave empty for all countries.")
    st.sidebar.divider()
    st.sidebar.caption(f"{len(model.jobs):,} jobs from Greenhouse, Lever and Ashby. "
                       "Ranked by TF-IDF cosine similarity (version 1).")
    return dict(k=k, max_per_company=None if cap == "No limit" else cap,
                countries=countries or None, workplace_types=workplace or None)


def read_cv():
    """Usage: Show the upload and paste tabs and read the CV.
    Input: none.
    Output: (CV text, info line, warnings), or None when there is no CV yet.
    """
    upload_tab, paste_tab = st.tabs(["Upload a PDF", "Paste text"])
    with upload_tab:
        file = st.file_uploader("Your CV as a PDF (up to 10 MB)", type=["pdf"])
    with paste_tab:
        pasted = st.text_area("Or paste the text of your CV", height=220)
        use_pasted = st.button("Find jobs", type="primary")

    if file is not None:
        with st.spinner("Reading the CV (scanned pages take a few seconds each)..."):
            text, n_pages, n_words, ocr_pages, warnings = parse_pdf(file.getvalue())
        info = f"{file.name}: {n_pages} page(s), {n_words:,} words" + (f", {ocr_pages} read by OCR" if ocr_pages else "")
        return text, info, warnings
    if use_pasted or pasted.strip():
        text = clean_pasted_cv(pasted)
        if not text:
            return None
        return text, f"Pasted text: {len(text.split()):,} words", []
    return None


def main():
    """Usage: Draw the whole page. Input: none. Output: none."""
    st.title("Job Recommender")
    st.write("Upload your CV and get the job postings whose wording is closest to it.")
    try:
        model = load_model()
    except FileNotFoundError:
        st.error(f"The job index is missing from `{MODEL_DIR}`. Build it once with "
                 "`python -m recommender.tfidf`, then reload this page.")
        st.stop()
    options = sidebar(model)

    try:
        cv = read_cv()
    except CVParseError as e:
        st.error(str(e))
        st.stop()
    if cv is None:
        st.info("Your CV is only used to find matches. It is not stored.")
        return
    text, info, warnings = cv
    st.caption(info)
    for warning in warnings:
        st.warning(warning)
    with st.expander("Text the model read from your CV"):
        st.text(text)

    try:
        jobs = model.recommend(text, **options)
    except EmptyCVError as e:
        st.error(str(e))
        return
    if jobs.empty:
        st.warning("No job matches these filters. Try removing some of them.")
        return
    st.subheader(f"Top {len(jobs)} jobs")
    for _, job in jobs.iterrows():
        show_job(job)


main()
