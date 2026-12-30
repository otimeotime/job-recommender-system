"""Addresses used by the employer page. Employers send one job by form or many jobs in a file, and
ingest.py processes each posting.
"""
import csv
import io
import json
import uuid
from collections import Counter

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api import config, ingest
from api.db import JobSubmission, get_session
from api.schemas import BatchOut, IngestPlan, SubmissionOut, SubmissionPage

router = APIRouter(prefix="/employer", tags=["employer"])  # group of addresses under /api/employer
MAX_ROWS = 500  # most jobs in one file
EXAMPLE = {  # example row of the template file
    "company_name": "Example Analytics", "title": "Senior Data Analyst",
    "description": "We are looking for a Senior Data Analyst to join our analytics team. You will build dashboards "
                   "in Tableau, write SQL and Python to analyse product data, and work with product managers to "
                   "design A/B tests. Requirements: 4+ years of experience with SQL and Python, statistics, and "
                   "clear communication with non-technical stakeholders.",
    "location": "Austin, TX", "country": "US", "workplace_type": "hybrid", "employment_type": "Full-time",
    "department": "Analytics", "salary_min": "95000", "salary_max": "125000", "salary_currency": "USD",
    "salary_period": "year", "url": "", "external_id": "DA-2026-01",
}


@router.get("/plan", response_model=IngestPlan)
def plan():
    """Usage: List the steps of the diagram and the accepted columns.
    Input: none.
    Output: an IngestPlan.
    """
    return IngestPlan(nodes=ingest.plan(), lanes=ingest.LANES, fields=ingest.FIELDS)


@router.post("/jobs", response_model=SubmissionOut)
def post_job(post: ingest.JobPostIn, session: Session = Depends(get_session)):
    """Usage: Take in one job from the form.
    Input: post, session.
    Output: the result of each step.
    """
    return ingest.process(session, post)


def _rows(filename, data):
    """Usage: Read the rows of an uploaded file.
    Input: filename, data (content of the file).
    Output: a list of dicts; raises HTTPException if the file cannot be read.
    """
    name = (filename or "").lower()
    text = data.decode("utf-8-sig", errors="replace")
    if name.endswith(".json"):
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as e:
            raise HTTPException(422, f"Could not read the JSON file: {e.msg} (line {e.lineno})")
        if isinstance(rows, dict):
            rows = rows.get("jobs", [rows])
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise HTTPException(422, "The JSON file must be a list of postings (objects)")
        return rows
    if name.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(text)))
    raise HTTPException(422, "Only CSV or JSON files are accepted")


@router.post("/upload", response_model=BatchOut)
async def upload(file: UploadFile = File(...), session: Session = Depends(get_session)):
    """Usage: Take in all jobs of a CSV or JSON file.
    Input: file, session.
    Output: a BatchOut with the result of each row.
    """
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB} MB")
    rows = _rows(file.filename, data)
    if not rows:
        raise HTTPException(422, "The file has no rows")
    if len(rows) > MAX_ROWS:
        raise HTTPException(422, f"At most {MAX_ROWS} postings per file (this file has {len(rows)})")

    batch_id = uuid.uuid4().hex
    items = []
    for n, raw in enumerate(rows, 1):
        try:
            post = ingest.JobPostIn(**{k: v for k, v in raw.items() if k in ingest.FIELDS and v is not None})
        except ValidationError as e:
            fields = ", ".join(str(err["loc"][0]) for err in e.errors())
            items.append(SubmissionOut(company_name=str(raw.get("company_name", "")), title=str(raw.get("title", "")),
                                       status="invalid", message=f"Row {n}: missing or invalid fields {fields}", job_id=""))
            continue
        items.append(SubmissionOut.model_validate(ingest.process(session, post, batch_id)))
    return BatchOut(batch_id=batch_id, total=len(items), counts=Counter(i.status for i in items), items=items)


@router.get("/submissions", response_model=SubmissionPage)
def submissions(page: int = 1, page_size: int = 20, session: Session = Depends(get_session)):
    """Usage: List the postings sent before, newest first.
    Input: page (starts at 1), page_size, session.
    Output: a SubmissionPage.
    """
    page, page_size = max(1, page), min(100, max(1, page_size))
    total = session.scalar(select(func.count()).select_from(JobSubmission))
    rows = session.scalars(select(JobSubmission).order_by(JobSubmission.id.desc())
                           .offset((page - 1) * page_size).limit(page_size)).all()
    return SubmissionPage(total=total, page=page, page_size=page_size, items=rows)


@router.get("/template.csv")
def template():
    """Usage: Give a CSV file that shows the columns to fill in.
    Input: none.
    Output: the file.
    """
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=ingest.FIELDS)
    writer.writeheader()
    writer.writerow(EXAMPLE)
    return Response("\ufeff" + out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="mau_dang_tin.csv"'})
