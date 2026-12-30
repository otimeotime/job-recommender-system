"""Addresses that take a CV and return recommended jobs. /api/recommend answers once;
/api/recommend/stream also sends each step while it runs, for the diagram on the website. The CV is
never stored.
"""
import json
import logging
import queue
import threading
from dataclasses import dataclass

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from api import config, recommend_flow
from api.cv import CVError
from api.db import SessionLocal
from api.recommender import Filters, Recommender, get_recommender
from api.schemas import RecommendResponse

router = APIRouter(tags=["recommend"])  # group of addresses for recommendations
log = logging.getLogger(__name__)  # writes server errors to the log


@dataclass
class CVInput:
    """The content of the CV form."""

    text: str | None  # pasted CV, None if a file is used
    filename: str | None  # name of the uploaded file
    data: bytes | None  # content of the uploaded file
    filters: Filters  # filters chosen by the user
    k: int  # number of jobs to return


def _blank_to_none(value):
    """Usage: Read an empty form field as not given.
    Input: value.
    Output: the value without outer spaces, or None.
    """
    return (value.strip() or None) if isinstance(value, str) else value


def cv_input(
    file: UploadFile | None = File(None, description="CV as PDF or TXT"),
    text: str | None = Form(None, description="CV text, used instead of a file"),
    country: str | None = Form(None),
    workplace_type: str | None = Form(None),
    employment_type: str | None = Form(None),
    family: str | None = Form(None),
    min_salary: float | None = Form(None),
    k: int = Form(20, ge=1, le=50),
) -> CVInput:
    """Usage: Read and check the form before any step runs.
    Input: file or text (the CV), country, workplace_type, employment_type, family, min_salary, k
    (number of jobs).
    Output: a CVInput; raises HTTPException if the CV is missing or too large.
    """
    data = None
    if file is not None and file.filename:
        limit = int(config.MAX_UPLOAD_MB * 1024 * 1024)
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB:g} MB")
    if not data and not (text and text.strip()):
        raise HTTPException(422, "Please upload a CV file or paste your CV text")
    filters = Filters(country=_blank_to_none(country), workplace_type=_blank_to_none(workplace_type),
                      employment_type=_blank_to_none(employment_type), family=_blank_to_none(family),
                      min_salary=min_salary or None)
    return CVInput(text=text, filename=file.filename if file else None, data=data, filters=filters, k=k)


def _run(inp: CVInput, recommender, progress=None):
    """Usage: Run the recommendation.
    Input: inp (CVInput), recommender, progress (reports the steps).
    Output: a RecommendResponse.
    """
    return recommend_flow.run(recommender, SessionLocal, text=inp.text, filename=inp.filename, data=inp.data,
                              filters=inp.filters, k=inp.k, progress=progress)


@router.post("/recommend", response_model=RecommendResponse)
def recommend(inp: CVInput = Depends(cv_input), recommender: Recommender = Depends(get_recommender)):
    """Usage: Recommend jobs for a CV in one answer.
    Input: inp (from cv_input), recommender.
    Output: a RecommendResponse; raises HTTPException if the CV cannot be used.
    """
    # plain def: FastAPI runs it in a thread, so a slow model does not block the server
    try:
        return _run(inp, recommender)
    except CVError as e:
        raise HTTPException(422, str(e)) from e


def _sse(event, payload):
    """Usage: Write one event in the format the browser reads.
    Input: event (name), payload (data).
    Output: the text.
    """
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/recommend/stream")
def recommend_stream(inp: CVInput = Depends(cv_input), recommender: Recommender = Depends(get_recommender)):
    """Usage: Recommend jobs and send each step while it runs.
    Input: inp (from cv_input), recommender.
    Output: a stream of events: plan, step (many), then result or error.
    """
    events = queue.Queue()

    def emit(event, payload):
        """Usage: Put an event in the queue.
        Input: event (name), payload (data).
        Output: none.
        """
        events.put((event, payload))

    def work():
        """Usage: Run the recommendation in a second thread.
        Input: none.
        Output: none (results go to the queue).
        """
        try:
            result = _run(inp, recommender, progress=recommend_flow.Progress(emit))
            emit("result", result.model_dump(mode="json"))
        except CVError as e:
            emit("error", {"message": str(e)})
        except Exception:
            log.exception("recommendation failed")
            emit("error", {"message": "Server error while recommending. Please try again later."})
        finally:
            events.put(None)

    emit("plan", {"nodes": recommend_flow.plan(recommender), "model_version": recommender.version})
    threading.Thread(target=work, daemon=True).start()

    def stream():
        """Usage: Send the events from the queue to the browser.
        Input: none.
        Output: yields the text of each event.
        """
        while (item := events.get()) is not None:
            yield _sse(*item)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
