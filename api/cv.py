"""Turn an uploaded CV (PDF or text) into clean text without contact details. It uses the same
cleaning as the CV preprocessing, so the model sees all CVs in the same form. PDFs are read with the
team's CV parser (recommender/cv_parser.py): it follows columns, joins broken lines and reads pages
without text (scanned images) with OCR. Nothing is written to disk or to the database.
"""
from dataclasses import dataclass

from collectors.cvs import EMAIL_RE, PHONE_RE, URL_RE
from pipeline.text import clean_text

MIN_CHARS = 100  # a CV with fewer characters is refused
MAX_CHARS = 50_000  # longer CVs are cut here


class CVError(ValueError):
    """Error raised when a CV cannot be used; the message is shown to the user."""


@dataclass
class ReadFile:
    """The text of an uploaded file and how it was read."""

    text: str  # text of the file
    pages: int | None = None  # pages of a PDF, None for a text file
    pages_read: int = 0  # pages of a PDF that were read (the parser stops at MAX_PAGES)
    ocr_pages: int = 0  # pages read with OCR because they had no text
    warnings: list = None  # messages shown to the user


def is_pdf(filename, data):
    """Usage: Tell if a file is a PDF.
    Input: filename, data (content of the file).
    Output: True or False.
    """
    return (filename or "").lower().endswith(".pdf") or data[:5] == b"%PDF-"


def read_pdf(data):
    """Usage: Read a PDF with the team's CV parser, with OCR for pages that have no text. Contact
    details are left in, so the next step can hide them and show what it hid.
    Input: data (content of the file).
    Output: a ReadFile; raises CVError if the file cannot be read.
    """
    from recommender import cv_parser as parser  # loads pypdfium2; OCR loads only for a scanned page
    try:
        data = parser.read_bytes(data)
        pages, n_pages, ocr_pages = parser.extract_lines(data)
    except parser.CVParseError as e:
        raise CVError(str(e)) from e
    except Exception as e:  # the PDF libraries raise several types for broken files
        raise CVError("Could not read the PDF. The file may be damaged or password-protected.") from e
    lines = parser.join_across_breaks([line for page, _ in parser.drop_page_furniture(pages) for line in page])
    raw = "\n".join(line["text"] for line in lines if not parser.DOC_TITLE_RE.match(line["text"].strip()))
    warnings = []
    if n_pages > parser.MAX_PAGES:
        warnings.append(f"Only the first {parser.MAX_PAGES} of {n_pages} pages were read.")
    if ocr_pages:
        warnings.append(f"{ocr_pages} page(s) had no readable text and were read by OCR, so some words may be misread.")
    return ReadFile(parser.fix_pdf_text(parser.resolve_hyphens(raw)), n_pages, len(pages), ocr_pages, warnings)


def extract_text(filename, data):
    """Usage: Read the text of a CV file.
    Input: filename, data (content of the file).
    Output: a ReadFile. Raises CVError if the file cannot be read.
    """
    if is_pdf(filename, data):
        return read_pdf(data)
    if (filename or "").lower().endswith((".txt", ".md")) or not filename:
        for encoding in ("utf-8", "utf-16", "cp1252"):
            try:
                return ReadFile(data.decode(encoding), warnings=[])
            except UnicodeDecodeError:
                continue
    raise CVError("Only PDF or TXT files are accepted.")


def scrub(text):
    """Usage: Clean the text and replace emails, links and phone numbers with marks.
    Input: text.
    Output: (clean text, dict of mark -> how many were put in).
    """
    text = clean_text(text, drop_urls=False)
    counts = {}
    for token, rx in (("[EMAIL]", EMAIL_RE), ("[URL]", URL_RE), ("[PHONE]", PHONE_RE)):
        text, counts[token] = rx.subn(token, text)
    return text, counts


def check_length(cleaned, from_pdf=False):
    """Usage: Check that the CV has enough text, and cut it if it is too long.
    Input: cleaned (clean text), from_pdf (True for a PDF, changes the message).
    Output: (text, list of warnings); raises CVError if the text is too short.
    """
    if len(cleaned) < MIN_CHARS:
        if from_pdf:
            raise CVError("Almost no text could be read from the PDF, even with OCR. Please upload a clearer copy "
                          "or paste your CV into the text box.")
        raise CVError(f"CV is too short: at least {MIN_CHARS} characters are needed.")
    if len(cleaned) > MAX_CHARS:
        return cleaned[:MAX_CHARS], [f"CV is longer than {MAX_CHARS:,} characters, so only the first part is used."]
    return cleaned, []


def prepare_cv(text=None, filename=None, data=None):
    """Usage: Run all steps above on one CV.
    Input: text (pasted CV), or filename and data (uploaded file).
    Output: (clean text, list of warnings); raises CVError if the CV cannot be used.
    """
    raw = text if text and text.strip() else extract_text(filename, data or b"").text
    cleaned, _ = scrub(raw)
    return check_length(cleaned, from_pdf=bool(data) and (filename or "").lower().endswith(".pdf"))
