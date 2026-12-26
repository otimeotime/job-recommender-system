"""Turn an uploaded CV (PDF or text) into clean text without contact details. It uses the same
cleaning as the CV preprocessing, so the model sees all CVs in the same form. Nothing is written to
disk or to the database.
"""
import io

from collectors.cvs import EMAIL_RE, PHONE_RE, URL_RE
from pipeline.text import clean_text

MIN_CHARS = 100  # a CV with fewer characters is refused
MAX_CHARS = 50_000  # longer CVs are cut here


class CVError(ValueError):
    """Error raised when a CV cannot be used; the message is shown to the user."""


def extract_text(filename, data):
    """Usage: Read the text of a CV file.
    Input: filename, data (content of the file).
    Output: (text, number of pages); pages is None for a text file. Raises CVError if the file
    cannot be read.
    """
    name = (filename or "").lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        import pdfplumber
        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages), len(pdf.pages)
        except Exception as e:  # pdfplumber raises several types for broken files
            raise CVError("Không đọc được file PDF. File có thể bị hỏng hoặc có mật khẩu.") from e
    if name.endswith((".txt", ".md")) or not name:
        for encoding in ("utf-8", "utf-16", "cp1252"):
            try:
                return data.decode(encoding), None
            except UnicodeDecodeError:
                continue
    raise CVError("Chỉ nhận file PDF hoặc TXT.")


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
            raise CVError("PDF gần như không có chữ (có thể là ảnh scan). Hãy dán nội dung CV vào ô văn bản.")
        raise CVError(f"CV quá ngắn: cần ít nhất {MIN_CHARS} ký tự.")
    if len(cleaned) > MAX_CHARS:
        return cleaned[:MAX_CHARS], [f"CV dài hơn {MAX_CHARS:,} ký tự nên chỉ dùng phần đầu."]
    return cleaned, []


def prepare_cv(text=None, filename=None, data=None):
    """Usage: Run all steps above on one CV.
    Input: text (pasted CV), or filename and data (uploaded file).
    Output: (clean text, list of warnings); raises CVError if the CV cannot be used.
    """
    raw = text if text and text.strip() else extract_text(filename, data or b"")[0]
    cleaned, _ = scrub(raw)
    return check_length(cleaned, from_pdf=bool(data) and (filename or "").lower().endswith(".pdf"))
