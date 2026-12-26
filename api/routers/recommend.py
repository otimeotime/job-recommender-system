"""CV in, recommended jobs out. The CV itself is never stored.

POST /api/recommend          one JSON response
POST /api/recommend/stream   Server-Sent Events, for the live pipeline diagram:
    event: plan    {"nodes": [{"id", "label", "group": "web"|"model"}], "model_version"}
    event: step    {"id", "status": "running"|"done"|"error", "ms"?, "detail"?}   (one per change)
    event: result  the same JSON as /api/recommend
    event: error   {"message"}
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

router = APIRouter(tags=["recommend"])
log = logging.getLogger(__name__)


@dataclass
class CVInput:
    text: str | None
    filename: str | None
    data: bytes | None
    filters: Filters
    k: int


def _blank_to_none(value):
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
    """Read and check the form before any work starts (a streamed response cannot change its status)."""
    data = None
    if file is not None and file.filename:
        limit = int(config.MAX_UPLOAD_MB * 1024 * 1024)
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File lớn hơn {config.MAX_UPLOAD_MB:g} MB")
    if not data and not (text and text.strip()):
        raise HTTPException(422, "Hãy tải lên file CV hoặc dán nội dung CV")
    filters = Filters(country=_blank_to_none(country), workplace_type=_blank_to_none(workplace_type),
                      employment_type=_blank_to_none(employment_type), family=_blank_to_none(family),
                      min_salary=min_salary or None)
    return CVInput(text=text, filename=file.filename if file else None, data=data, filters=filters, k=k)


def _run(inp: CVInput, recommender, progress=None):
    return recommend_flow.run(recommender, SessionLocal, text=inp.text, filename=inp.filename, data=inp.data,
                              filters=inp.filters, k=inp.k, progress=progress)


@router.post("/recommend", response_model=RecommendResponse)
def recommend(inp: CVInput = Depends(cv_input), recommender: Recommender = Depends(get_recommender)):
    # plain def: FastAPI runs it in a thread, so a slow model does not block the server
    try:
        return _run(inp, recommender)
    except CVError as e:
        raise HTTPException(422, str(e)) from e


def _sse(event, payload):
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/recommend/stream")
def recommend_stream(inp: CVInput = Depends(cv_input), recommender: Recommender = Depends(get_recommender)):
    events = queue.Queue()

    def emit(event, payload):
        events.put((event, payload))

    def work():
        try:
            result = _run(inp, recommender, progress=recommend_flow.Progress(emit))
            emit("result", result.model_dump(mode="json"))
        except CVError as e:
            emit("error", {"message": str(e)})
        except Exception:
            log.exception("recommendation failed")
            emit("error", {"message": "Lỗi máy chủ khi gợi ý. Thử lại sau."})
        finally:
            events.put(None)

    emit("plan", {"nodes": recommend_flow.plan(recommender), "model_version": recommender.version})
    threading.Thread(target=work, daemon=True).start()

    def stream():
        while (item := events.get()) is not None:
            yield _sse(*item)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
