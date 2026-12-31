"""Run all steps from an uploaded CV to a list of jobs, and report each step while it runs. The
website draws these steps as a diagram. The steps are: receive, extract, pii, the steps of the
model, save.
"""
import re
import uuid
from contextlib import contextmanager
from time import perf_counter

from api import config
from api.cv import EMAIL_RE, PHONE_RE, URL_RE, ReadFile, check_length, extract_text, scrub
from api.db import RecommendationLog
from api.recommender import Filters, NullProgress, Recommender
from api.routers.jobs import load_jobs
from api.schemas import JobSummary, RecommendResponse, ScoredJob
from pipeline.text import clean_text

WEB_BEFORE = [  # steps before the model: (id, name shown, explanation shown)
    ("receive", "Receive CV", "Accept a PDF/TXT file or pasted text; kept in memory only."),
    ("extract", "Extract text", "Read the text from the PDF (or use the pasted text as is)."),
    ("pii", "Hide personal info", "Clean the text, then replace emails, phone numbers and links with [EMAIL], [PHONE], [URL] before the model sees it."),
]
# steps after the model
WEB_AFTER = [("save", "Save results", "Store the recommended job IDs and scores for later evaluation; the CV itself is not stored.")]
PII_NAMES = {"[EMAIL]": "Email", "[PHONE]": "Phone number", "[URL]": "Link"}  # mark in the text -> name shown
PII_PATTERNS = (("[EMAIL]", EMAIL_RE), ("[URL]", URL_RE), ("[PHONE]", PHONE_RE))  # same order as scrub
HEADING_RE = re.compile(r"^[A-Z][A-Z &/\-]{2,39}:?$")  # a line in capitals, such as "WORK EXPERIENCE"
PREVIEW = 1200  # characters of the CV shown in a step's popup


class Progress:
    """Reports when each step starts and ends."""

    def __init__(self, emit):
        """Usage: Store where to send the reports.
        Input: emit (function called with an event name and its data).
        Output: none.
        """
        self.emit = emit  # function that receives the reports

    @contextmanager
    def step(self, step_id):
        """Usage: Report one step as running, then as done or failed.
        Input: step_id.
        Output: yields a dict; the step writes its result in "detail" and "facts". For the step's
        popup it may add what it read ("input"), what it did with the real numbers ("how", a list of
        sentences), what it produced ("output"), a piece of text ("text": label, body) and tables
        ("tables": list of label, head, rows).
        """
        info = {"detail": "", "facts": []}
        self.emit("step", {"id": step_id, "status": "running"})
        started = perf_counter()
        try:
            yield info
        except Exception as e:
            self.emit("step", {"id": step_id, "status": "error", "ms": _ms(started),
                               "detail": str(e) if isinstance(e, ValueError) else "Server error"})
            raise
        event = {"id": step_id, "status": "done", "ms": _ms(started), "detail": info["detail"],
                 "facts": _pairs(info.get("facts"))}
        for key in ("input", "output"):
            if info.get(key):
                event[key] = _pairs(info[key])
        if info.get("how"):
            event["how"] = [str(line) for line in info["how"]]
        if info.get("text"):
            label, body = info["text"]
            event["text"] = {"label": str(label), "body": str(body)}
        if info.get("tables"):
            event["tables"] = [{"label": str(label), "head": [str(h) for h in head],
                                "rows": [[str(v) for v in row] for row in rows]}
                               for label, head, rows in info["tables"] if rows]
        self.emit("step", event)


def _ms(started):
    """Usage: Measure the time since a step started.
    Input: started (from perf_counter).
    Output: milliseconds.
    """
    return round((perf_counter() - started) * 1000, 1)


def _pairs(items):
    """Usage: Turn (name, value) pairs into lists of two strings.
    Input: items (list of pairs, or None).
    Output: a list of [name, value].
    """
    return [[str(k), str(v)] for k, v in items or []]


def _preview(text):
    """Usage: Cut a text for a step's popup.
    Input: text.
    Output: the start of the text, with "…" if it was cut.
    """
    text = text.strip()
    return text if len(text) <= PREVIEW else text[:PREVIEW].rstrip() + " …"


def _mask(value):
    """Usage: Hide most of a contact detail, so the popup shows what was found without repeating it.
    Input: value (an email, phone number or link).
    Output: the value with its middle replaced by dots.
    """
    value = value.strip()
    if len(value) <= 6:
        return "•" * len(value)
    keep = max(2, len(value) // 5)
    return value[:keep] + "•" * (len(value) - 2 * keep) + value[-keep:]


def _headings(text):
    """Usage: Find the section titles of a CV, such as EXPERIENCE or SKILLS.
    Input: text.
    Output: list of titles, in order.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return [line.rstrip(":") for line in lines[1:] if HEADING_RE.match(line)]  # the first line is the name


def _size(n_bytes):
    """Usage: Write a file size.
    Input: n_bytes.
    Output: text such as "120.4 KB".
    """
    return f"{n_bytes / 1024:.1f} KB"


def model_stages(recommender):
    """Usage: List the steps of the model.
    Input: recommender.
    Output: its own steps, or one step called "model".
    """
    return list(getattr(recommender, "stages", None) or [("model", "Model", "Job recommendation model.")])


def _node(stage, group):
    """Usage: Turn a step into a box of the diagram.
    Input: stage (id, name, explanation), group ("web" or "model").
    Output: a dict.
    """
    sid, label, *rest = stage
    return {"id": sid, "label": label, "group": group, "hint": rest[0] if rest else ""}


def plan(recommender):
    """Usage: List all boxes of the diagram.
    Input: recommender.
    Output: a list of dicts, in order.
    """
    return ([_node(s, "web") for s in WEB_BEFORE] + [_node(s, "model") for s in model_stages(recommender)]
            + [_node(s, "web") for s in WEB_AFTER])


def run(recommender: Recommender, session_factory, *, text, filename, data, filters: Filters, k,
        progress=None) -> RecommendResponse:
    """Usage: Run every step for one CV.
    Input: recommender, session_factory (opens a database session), text (pasted CV) or filename and
    data (uploaded file), filters, k (number of jobs), progress (default no reports).
    Output: a RecommendResponse; raises CVError if the CV cannot be used.
    """
    progress = progress or NullProgress()
    use_text = bool(text and text.strip())

    with progress.step("receive") as s:
        if use_text:
            s["detail"] = f"Pasted text, {len(text):,} characters"
            s["facts"] = [("Source", "Pasted text"), ("Length", f"{len(text):,} characters")]
            s["input"] = [("Source", "Text pasted in the form"), ("Characters", f"{len(text):,}"),
                          ("Lines", f"{len(text.splitlines()):,}")]
            s["how"] = [f"The form sent {len(text):,} characters of pasted text, so there is no file to open.",
                        "Checked that the text is not empty.",
                        "Kept the text in the server's memory for the next step. It is not written to disk or to the database."]
            s["output"] = [("Passed to Extract text", f"{len(text):,} characters of text")]
            s["text"] = ("What arrived", _preview(text))
        else:
            kind = "PDF" if filename.lower().endswith(".pdf") or data[:5] == b"%PDF-" else "text file"
            s["detail"] = f"{filename}, {len(data) / 1024:.0f} KB"
            s["facts"] = [("Source", "File upload"), ("File name", filename), ("Size", _size(len(data)))]
            s["input"] = [("Source", "File upload"), ("File name", filename), ("Type", kind), ("Size", _size(len(data)))]
            s["how"] = [f'The form sent the file "{filename}" ({_size(len(data))}).',
                        f"Checked the size: {_size(len(data))}, the limit is {config.MAX_UPLOAD_MB:g} MB.",
                        f"Recognised it as a {kind} from its name and first bytes.",
                        "Kept the file in the server's memory for the next step. It is not written to disk or to the database."]
            s["output"] = [("Passed to Extract text", f"a {kind} of {_size(len(data))}")]

    with progress.step("extract") as s:
        read = ReadFile(text, warnings=[]) if use_text else extract_text(filename, data)
        raw, pages, ocr = read.text, read.pages, read.ocr_pages
        heads = _headings(raw)
        filled = [line for line in raw.splitlines() if line.strip()]
        s["detail"] = (f"Read {len(raw):,} characters" + (f" from {read.pages_read} PDF pages" if pages else "")
                       + (f", {ocr} by OCR" if ocr else ""))
        s["facts"] = [("Method", "Team CV parser" + (" + OCR" if ocr else "") if pages else "Used the text as is"),
                      *([("Pages", pages)] if pages else []), *([("Pages read by OCR", ocr)] if ocr else []),
                      ("Characters", f"{len(raw):,}"), ("Lines", f"{len(raw.splitlines()):,}"),
                      ("Words", f"{len(raw.split()):,}")]
        s["input"] = ([("Pasted text", f"{len(text):,} characters")] if use_text
                      else [("File", filename), ("Size", _size(len(data)))])
        if use_text:
            how = ["The CV was pasted, so the text is used exactly as typed: nothing to convert."]
        elif pages:
            how = [f"Opened the PDF ({pages} pages) with the team's CV parser (recommender/cv_parser.py)"
                   + (f" and read the first {read.pages_read}." if read.pages_read < pages else "."),
                   f"Read the words of each page with their positions: {read.pages_read - ocr} page(s) had text inside.",
                   (f"{ocr} page(s) had no readable text (a scanned image), so they were turned into a picture and "
                    "read with OCR (RapidOCR); lines it was not sure about were dropped.") if ocr
                   else "No page needed OCR: every page had real text.",
                   "Put the words back in reading order: split columns, joined the lines of each paragraph, joined "
                   "words broken by a hyphen, and dropped page numbers and repeated headers or footers.",
                   f"Result: {len(raw):,} characters."]
        else:
            how = ["Decoded the text file (tried UTF-8, then UTF-16, then Windows-1252)."]
        how.append(f"Counted {len(raw.split()):,} words on {len(filled):,} lines with text "
                   f"({len(raw.splitlines()) - len(filled):,} empty lines).")
        how.append(f"Found {len(heads)} section titles: {', '.join(heads)}." if heads
                   else "Found no section titles written in capitals.")
        s["how"] = how
        s["output"] = [*([("PDF pages", pages)] if pages else []), *([("Read by OCR", f"{ocr} page(s)")] if ocr else []),
                       *(("Note", w) for w in read.warnings), ("Characters", f"{len(raw):,}"),
                       ("Lines with text", f"{len(filled):,}"), ("Words", f"{len(raw.split()):,}"),
                       ("Sections", ", ".join(heads) or "none found")]
        s["text"] = ("Text read from the CV", _preview(raw))

    with progress.step("pii") as s:
        tidy = clean_text(raw, drop_urls=False)
        found, rest = [], tidy
        for token, rx in PII_PATTERNS:  # same order as scrub, so a link inside an email is not counted twice
            found += [(PII_NAMES[token], _mask(m.group()), token) for m in rx.finditer(rest)]
            rest = rx.sub(token, rest)
        cleaned, counts = scrub(raw)
        cleaned, warnings = check_length(cleaned, from_pdf=pages is not None)
        warnings = read.warnings + warnings
        names = [f"{n} {token.strip('[]').lower()}" for token, n in counts.items() if n]
        s["detail"] = "Hid " + ", ".join(names) if names else "No emails, phone numbers or links found"
        s["facts"] = [*((PII_NAMES.get(t, t), f"{n} → {t}" if n else "none") for t, n in counts.items()),
                      ("Remaining", f"{len(cleaned):,} characters sent to the model"), *(("Note", w) for w in warnings)]
        s["input"] = [("Text", f"{len(raw):,} characters from Extract text")]
        s["how"] = [f"Cleaned the text: removed HTML tags, broken characters and extra spaces "
                    f"({len(raw):,} → {len(tidy):,} characters).",
                    *(f"Searched for {PII_NAMES[t].lower()}s: found {counts[t]}, each replaced by {t}." for t, _ in PII_PATTERNS),
                    f"Checked the length: {len(cleaned):,} characters, at least 100 are needed"
                    + (" (cut to the first 50,000)." if any("longer" in w for w in warnings) else ".")]
        s["output"] = [*((PII_NAMES.get(t, t), f"{n} replaced by {t}" if n else "none found") for t, n in counts.items()),
                       ("Sent to the model", f"{len(cleaned):,} characters"), *(("Note", w) for w in warnings)]
        s["tables"] = [("What was hidden (shown partly)", ["Type", "Found", "Replaced by"], found)]
        s["text"] = ("Text the model receives", _preview(cleaned))

    if getattr(recommender, "stages", None):
        result = recommender.recommend(cleaned, filters, k, progress=progress)
    else:
        with progress.step("model") as s:
            result = recommender.recommend(cleaned, filters, k)
            s["detail"] = f"{len(result.items)} recommendations"
            s["facts"] = [("Model", f"{recommender.name} {recommender.version}"), ("Recommendations", len(result.items))]

    with progress.step("save") as s:
        with session_factory() as session:
            jobs = {j.job_id: j for j in load_jobs(session, [r.job_id for r in result.items])}
            items = [ScoredJob(job=JobSummary.model_validate(jobs[r.job_id]), score=r.score,
                               matched_skills=r.matched_skills, reason=r.reason)
                     for r in result.items if r.job_id in jobs]
            request_id = uuid.uuid4().hex
            session.add(RecommendationLog(request_id=request_id, model_version=recommender.version,
                                          filters=filters.as_dict(), predicted_family=result.predicted_family or "",
                                          job_ids=[i.job.job_id for i in items], scores=[i.score for i in items]))
            session.commit()
        s["detail"] = f"Saved {len(items)} recommendations (CV not stored)"
        s["facts"] = [("Request ID", request_id[:12]), ("Stored", "job IDs, scores, filters, predicted family"),
                      ("Not stored", "CV content, file name"), ("Recommendations", len(items))]
        s["input"] = [("Recommended jobs", len(result.items)), ("Model", recommender.version)]
        s["how"] = [f"Looked up the {len(result.items)} recommended jobs in the jobs table to get their title, "
                    "company, place, salary and link for the result cards.",
                    f"Wrote one row to the table recommendation_logs (request {request_id[:12]}).",
                    "Stored only job IDs, scores, filters and the predicted family, so the team can evaluate "
                    "the model later. The CV text and the file name are not stored."]
        s["output"] = [("Table", "recommendation_logs"), ("Request ID", request_id[:12]),
                       ("Cards sent to the page", len(items)), ("Not stored", "CV content, file name")]
        shown = lambda values: ", ".join(map(str, values[:3])) + (f" … ({len(values)} in all)" if len(values) > 3 else "")
        s["tables"] = [("Row written to recommendation_logs", ["Column", "Value"],
                        [("request_id", request_id), ("model_version", recommender.version),
                         ("predicted_family", result.predicted_family or "(none)"),
                         ("filters", ", ".join(f"{a}={b}" for a, b in filters.as_dict().items()) or "(none)"),
                         ("job_ids", shown([i.job.job_id for i in items])),
                         ("scores", shown([f"{i.score:.3f}" for i in items]))])]

    return RecommendResponse(request_id=request_id, model_name=recommender.name, model_version=recommender.version,
                             predicted_family=result.predicted_family, cv_skills=result.cv_skills,
                             filters=filters.as_dict(), warnings=warnings, items=items)
