#!/usr/bin/env python3
"""Parse an uploaded CV (PDF) into the clean text the recommender reads.

The output follows the format of the preprocessed CVs (data/preprocessed/cv/06_final, column
`text`), so the model sees the same kind of text in use as in evaluation:

- one logical unit per line: a paragraph or a bullet point is one line, however long;
- bullet points start with "• "; there are no blank lines;
- the person's name is removed, and emails, links and phone numbers become [EMAIL], [URL] and
  [PHONE], with the same function as preprocessing stage C2;
- text is cleaned with the same function as stage C1 (pipeline.text.clean_text).

Steps:
  1. Open     PDFium opens the file (it tolerates damaged files and handles passwords).
  2. Words    pdfplumber gives every word with its position and font size. A page with almost
              no text, or with text that the font can't decode, is read by OCR instead
              (RapidOCR, a pretrained model): scanned CVs, text drawn as shapes, broken fonts.
  3. Layout   recursive XY-cut: the page is split at empty vertical bands (columns, sidebars)
              and empty horizontal bands (sections), then each block is read top to bottom.
              This gives the reading order for one, two or three columns, with or without a
              full-width header.
  4. Lines    words become lines; lines that were wrapped at the edge of a column are joined
              back into one paragraph (a line-end hyphen is kept for compounds and removed for
              broken words); letter-spaced headings ("S U M M A R Y") are joined; bullets drawn
              as small shapes become "•".
  5. Clean    page numbers and headers or footers repeated on every page are removed, the name
              (the largest text at the top of page 1) is removed, bullets become "• ", icons
              are dropped, then clean_text and the C2 personal-details step run; contact
              details written on one line are put one per line, as in the Enhancv CVs.
  6. Sections and checks, as before.

The CV is read in memory and nothing is written to disk.

    python -m recommender.cv_parser my_cv.pdf            # summary
    python -m recommender.cv_parser my_cv.pdf --text     # also print the cleaned text
"""
import argparse
import io
import re
import statistics
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pdfplumber
import pypdfium2

from pipeline.prepare_cvs import remove_personal
from pipeline.text import clean_text, guess_language

MAX_BYTES = 10 * 1024 * 1024   # larger uploads are refused
MAX_PAGES = 10                 # CVs are rarely longer; later pages are ignored
MIN_WORDS = 80                 # below this the CV is accepted with a warning

# When a page is read by OCR
MIN_PAGE_CHARS = 30            # fewer letters and digits than this: the text layer is missing
MAX_BAD_SHARE = 0.05           # more "(cid:NN)" codes or unknown symbols than this: broken font
OCR_SCALE = 200 / 72           # render pages at 200 dots per inch for OCR
OCR_MIN_SCORE = 0.5            # OCR lines the model is less sure of are dropped

# Layout, in units of the page's typical word height (about the font size)
COLUMN_GAP = 0.9               # an empty vertical band at least this wide separates columns
PARAGRAPH_GAP = 0.8            # an empty horizontal band at least this tall separates blocks
LINE_GAP = 0.9                 # lines closer than this can belong to one paragraph
MIN_PARAGRAPH_WIDTH = 12       # narrower blocks (skill lists, dates) are never joined into paragraphs
PITCH_SLACK = 0.1              # a line step this much (x font size) above the usual line pitch starts a
PITCH_SLACK_OCR = 0.3          # new paragraph (paragraph spacing). Larger than the rounding of line
                               # positions to pixels (about 0.07); OCR positions are rougher

BULLETS = "•●▪■◦○◆◇►▸▹➢➤✓✔∙·*–—-"
BULLET_RE = re.compile(rf"^[ \t]*[{re.escape(BULLETS)}][ \t]*(?=\S)", re.M)
CID_RE = re.compile(r"\(cid:\d+\)")
PRIVATE_USE_RE = re.compile(r"[-]")       # icon fonts and Wingdings bullets
LEADING_ICON_RE = re.compile(r"^[ \t]*[-][ \t]*(?=(?:\S+\s+){3}\S)", re.M)
PAGE_NUMBER_RE = re.compile(r"^(?:page\s*)?[-–(]?\s*\d{1,3}\s*(?:(?:of|/)\s*\d{1,3})?\s*[-–)]?$", re.I)
DOC_TITLE_RE = re.compile(r"^(?:resume|résumé|cv|curriculum vitae)$", re.I)
NAME_PARTICLES = {"van", "von", "de", "da", "del", "della", "der", "den", "di", "du", "la", "le", "bin", "al", "el"}
JOB_WORDS = set("""analyst engineer developer manager designer scientist specialist consultant director
assistant intern officer coordinator administrator accountant nurse teacher architect lead head
representative associate executive technician writer editor marketer recruiter therapist
""".split())
CONTINUES_RE = re.compile(r"\b(?:of|the|and|to|in|for|with|a|an|on|at|by|from|or|as|into|that|"
                          r"which|including|such|their|our|its|across|through|using)$", re.I)
HYPHEN_MARK = "\u00ad"           # put where a line ended in "-"; resolved once the whole CV is known
SUFFIX_RE = re.compile(r"^[bcdfghjklmnpqrstvwxz]{0,2}(?:ment|tion|sion|ation|ing|ance|ence|ancy|ency|ity|ities|"
                       r"ness|ally|ical|ically|able|ible|ably|ure|ive|ively|ous|ously|ize|ized|izing|ise|ised|"
                       r"ising|ated|ating|ed|er|ers|ly|al|ial|ic|ics|ist|ism|ogy|ysis|ytics|ant|ent|ary|ory|ty|cy)s?$")
CONTACT_TOKEN_RE = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")
CONTACT_SEPARATOR_RE = re.compile(r"\s*[|·⋅•/]\s*|\s{2,}")
OCR_FIXES = [(re.compile(r"\bC\s?\+\s?\+"), "C++"), (re.compile(r"\bC\s#"), "C#"),
             (re.compile(r"\bF\s#"), "F#"), (re.compile(r"(?<=\w)\s\.NET\b"), " .NET")]

# Section headings, matched against a whole line (case ignored, trailing ":" allowed).
SECTION_HEADINGS = {
    "summary": "summary|professional summary|profile|professional profile|about me|objective|"
               "career objective|career summary|personal statement",
    "experience": "experience|work experience|professional experience|employment|employment history|"
                  "work history|career history|relevant experience|internships?",
    "education": "education|education and training|academic background|qualifications|"
                 "academic qualifications",
    "skills": "skills|technical skills|key skills|core skills|core competencies|competencies|"
              "technologies|tools|skills and tools|tech stack|expertise|areas of expertise",
    "projects": "projects|personal projects|academic projects|key projects",
    "certifications": "certifications?|certificates?|licenses?( and certifications)?|courses|training",
    "languages": "languages",
    "awards": "awards|honou?rs|achievements|awards and honou?rs|key achievements",
    "publications": "publications|research",
    "volunteering": "volunteering|volunteer experience|volunteer work",
    "interests": "interests|hobbies|hobbies and interests",
    "references": "references",
}
HEADING_RE = {name: re.compile(rf"^(?:{words})\s*:?$", re.I) for name, words in SECTION_HEADINGS.items()}


class CVParseError(ValueError):
    """The file can't be used as a CV. The message is written for the person uploading it."""


@dataclass
class ParsedCV:
    text: str                                    # what the model reads
    sections: dict = field(default_factory=dict) # section name -> text; "header" is the part before the first heading
    n_pages: int = 0                             # pages in the file
    n_words: int = 0
    language: str = ""                           # code from pipeline.text.guess_language
    ocr_pages: int = 0                           # pages read by OCR
    name_removed: bool = False
    warnings: list = field(default_factory=list)


# ---------- 1. open --------------------------------------------------------------------------

def read_bytes(source):
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        data = source.read()          # Streamlit's UploadedFile and other file-like objects
    if len(data) > MAX_BYTES:
        raise CVParseError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    if b"%PDF-" not in data[:1024]:
        raise CVParseError("The file is not a PDF.")
    return data


def open_pdf(data, password=None):
    try:
        return pypdfium2.PdfDocument(data, password=password)
    except pypdfium2.PdfiumError as exc:
        if "password" in str(exc).lower():
            raise CVParseError("The PDF is protected by a password. Please upload a copy without one.") from exc
        raise CVParseError("The PDF could not be read. It may be damaged.") from exc


# ---------- 2. words ---------------------------------------------------------------------------

def is_bad_char(ch):
    return unicodedata.category(ch) in ("Co", "Cn", "Cs") or ch == "�"


def needs_ocr(words):
    text = "".join(w["text"] for w in words)
    alnum = sum(ch.isalnum() for ch in CID_RE.sub("", text))
    if alnum < MIN_PAGE_CHARS:
        return True
    bad = len(CID_RE.findall(text)) + sum(is_bad_char(ch) for ch in text)
    upright = sum(w.get("upright", True) for w in words)
    return bad / max(1, len(text)) > MAX_BAD_SHARE or upright < 0.5 * len(words)


@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr import RapidOCR   # loaded only when a page needs OCR (about 1 second)
    return RapidOCR(params={"Global.log_level": "error"})


def ocr_words(pdfium_page):
    """Words of a page read by OCR, with positions in points like pdfplumber's."""
    image = pdfium_page.render(scale=OCR_SCALE).to_pil()
    result = ocr_engine()(image)
    if result.boxes is None:
        return []
    words = []
    for box, text, score in zip(result.boxes, result.txts, result.scores):
        if score < OCR_MIN_SCORE or not text.strip():
            continue
        xs, ys = [p[0] / OCR_SCALE for p in box], [p[1] / OCR_SCALE for p in box]
        x0, x1, top, bottom = min(xs), max(xs), min(ys), max(ys)
        per_char = (x1 - x0) / max(1, len(text))
        for m in re.finditer(r"\S+", text):   # split the line box into words by character share
            words.append({"text": m.group(), "x0": x0 + m.start() * per_char, "x1": x0 + m.end() * per_char,
                          "top": top, "bottom": bottom, "size": (bottom - top) * 0.8})
    return words


def shape_bullets(plumber_page, words):
    """Bullets drawn as small shapes (dots, squares) rather than as characters, as words "•".

    Browsers and Word draw list bullets this way. A shape counts as a bullet when it is small and
    roughly square, and the first word of a line follows it closely on the same line.
    """
    try:
        shapes = plumber_page.curves + plumber_page.rects
    except Exception:
        return []
    shapes = [s for s in shapes if 0 < s["height"] <= 8 and 0.5 <= s["width"] / s["height"] <= 2]
    if not shapes or len(shapes) > 500:          # none, or a drawing rather than a list
        return []
    found = {}
    for s in shapes:
        cy = (s["top"] + s["bottom"]) / 2
        same_line = [w for w in words if w["top"] <= cy <= w["bottom"]]
        after = [w for w in same_line if 0 <= w["x0"] - s["x1"] <= 2.5 * (w["bottom"] - w["top"])]
        if not after:
            continue
        target = min(after, key=lambda w: w["x0"])
        height = target["bottom"] - target["top"]
        if max(s["width"], s["height"]) > 0.6 * height:
            continue
        if any(w["x1"] <= s["x0"] and s["x0"] - w["x1"] < height for w in same_line):
            continue                                 # something written just before it: not a line start
        found.setdefault(id(target), {"text": "•", "x0": s["x0"], "x1": s["x1"], "top": target["top"],
                                      "bottom": target["bottom"], "size": target.get("size"), "upright": True})
    return list(found.values())


def page_words(plumber_page, pdfium_page):
    """Return (words, read_by_ocr) for one page."""
    words = []
    if plumber_page is not None:
        try:
            # Characters closer than 15% of the font size belong to one word. pdfplumber's
            # default (3 points) glues words together in tightly set text such as LaTeX.
            words = plumber_page.extract_words(x_tolerance_ratio=0.15, extra_attrs=["size"])
        except Exception:      # pdfminer fails on some damaged pages; OCR still works on the image
            words = []
    if needs_ocr(words):
        ocr = ocr_words(pdfium_page)
        if sum(len(w["text"]) for w in ocr) > sum(len(w["text"]) for w in words):
            return ocr, True
    words = [w for w in words if w.get("upright", True)]
    return words + shape_bullets(plumber_page, words), False


# ---------- 3. layout ----------------------------------------------------------------------------

def gaps(intervals, min_gap):
    """Empty stretches between the merged intervals that are at least min_gap long."""
    intervals = sorted(intervals)
    found, end = [], intervals[0][1]
    for start, stop in intervals[1:]:
        if start - end >= min_gap:
            found.append((end, start))
        end = max(end, stop)
    return found


def column_gaps(words, unit):
    return gaps([(w["x0"], w["x1"]) for w in words], COLUMN_GAP * unit) if len(words) > 1 else []


def centre_x(w):
    return (w["x0"] + w["x1"]) / 2


def centre_y(w):
    return (w["top"] + w["bottom"]) / 2


def header_or_footer(words, unit):
    """Split off a full-width band above (or below) the columns, as [band, rest] in reading order.

    Without this, a page with a short sidebar under a full-width header would be cut at the
    sidebar's edge first, and the header would be read after the sidebar.
    """
    rows = gaps([(w["top"], w["bottom"]) for w in words], 0.01)
    for order in (rows, rows[::-1]):                 # header first, then footer
        for a, b in order:
            y = (a + b) / 2
            edge = [w for w in words if (centre_y(w) < y) == (order is rows)]
            rest = [w for w in words if (centre_y(w) < y) != (order is rows)]
            if column_gaps(edge, unit):
                break                                # the columns already start in this band
            below = column_gaps(rest, unit)
            if not below:
                continue
            ga, gb = max(below, key=lambda g: g[1] - g[0])
            if min(w["x0"] for w in edge) < gb and max(w["x1"] for w in edge) > ga:
                return [edge, rest] if order is rows else [rest, edge]
    return None


def bounds(words):
    return min(w["x0"] for w in words), max(w["x1"] for w in words)


def xy_cut(words, unit, depth=0, edges=None):
    """Split words into blocks in reading order (recursive XY-cut).

    Returns (block, edges) pairs, where edges are the left and right edges of the column the
    block is in: a line is wrapped when it reaches the column's edge, not the block's.
    """
    edges = edges or bounds(words)
    if len(words) < 2 or depth > 60:
        return [(words, edges)]
    columns = column_gaps(words, unit)
    if columns:
        band = header_or_footer(words, unit)
        if band:
            return [b for part in band for b in xy_cut(part, unit, depth + 1, edges)]
        a, b = max(columns, key=lambda g: g[1] - g[0])
        mid = (a + b) / 2
        left = [w for w in words if centre_x(w) < mid]
        right = [w for w in words if centre_x(w) >= mid]
        return xy_cut(left, unit, depth + 1, bounds(left)) + xy_cut(right, unit, depth + 1, bounds(right))
    rows = gaps([(w["top"], w["bottom"]) for w in words], 0.01)
    cuts = [g for g in rows if g[1] - g[0] >= PARAGRAPH_GAP * unit]
    if not cuts:
        # No wide gap. A full-width header may sit just above two columns with a normal line
        # gap: cut at the first gap below which (or above which) the columns appear.
        for g in rows:
            y = (g[0] + g[1]) / 2
            above = [w for w in words if centre_y(w) < y]
            below = [w for w in words if centre_y(w) >= y]
            if column_gaps(above, unit) or column_gaps(below, unit):
                cuts = [g]
                break
    if not cuts:
        return [(words, edges)]
    blocks, rest = [], words
    for a, b in cuts:
        y = (a + b) / 2
        blocks.append([w for w in rest if centre_y(w) < y])
        rest = [w for w in rest if centre_y(w) >= y]
    blocks.append(rest)
    return [block for part in blocks if part for block in xy_cut(part, unit, depth + 1, edges)]


# ---------- 4. lines -----------------------------------------------------------------------------

def make_line(words):
    words = sorted(words, key=lambda w: w["x0"])
    texts = [w["text"] for w in words]
    if len(words) >= 3 and all((t.isalpha() and len(t) <= 2) or t in ":&/-" for t in texts) and \
            sum(len(t) == 1 and t.isalpha() for t in texts) >= max(3, 0.6 * len(texts)):
        # Letter-spaced heading ("S U M M A R Y", or "E D U C AT I O N" where the font kerns a
        # pair): join the letters, and keep a space where the gap is wider.
        spaces = [b["x0"] - a["x1"] for a, b in zip(words, words[1:])]
        usual = statistics.median(spaces)
        text = texts[0] + "".join((" " if s > 1.8 * usual + 0.5 else "") + t for s, t in zip(spaces, texts[1:]))
    else:
        text = " ".join(texts)
    return {"text": text, "x0": words[0]["x0"], "x1": max(w["x1"] for w in words),
            "top": min(w["top"] for w in words), "bottom": max(w["bottom"] for w in words),
            "size": statistics.median(w.get("size") or (w["bottom"] - w["top"]) for w in words),
            "first_width": words[0]["x1"] - words[0]["x0"]}


def block_lines(words):
    """Group a block's words into lines, top to bottom."""
    lines = []
    for w in sorted(words, key=centre_y):
        if lines and lines[-1][0]["top"] - 0.5 <= centre_y(w) <= max(x["bottom"] for x in lines[-1]) + 0.5:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [make_line(line) for line in lines]


def is_heading(text):
    return len(text) <= 40 and any(rx.match(text.strip()) for rx in HEADING_RE.values())


def fills_line(prev, cur, right, unit):
    """The first word of cur would not have fitted at the end of prev: prev was wrapped."""
    return prev["last_x1"] + 0.3 * unit + cur["first_width"] >= right - 0.5 * unit


def joins(prev, cur, left, right, unit, max_pitch=None, sentence_rule=True, rough=False):
    """Whether line cur continues the paragraph of line prev (prev was wrapped at the edge).

    left and right are the edges of the column the lines are in. max_pitch is the largest step
    from one line to the next, relative to the font size, that still counts as the same paragraph.
    sentence_rule: a line ending a sentence at the edge, followed by a capital, ends the paragraph.
    Always used when the page has no paragraph spacing to tell paragraphs apart; otherwise only
    when the next line is short (a title, not the rest of a paragraph).
    rough: positions come from OCR, whose boxes overlap a little and vary in height.
    """
    min_gap, size_change = (-0.4 * unit, 0.3) if rough else (0, 0.15)
    if is_heading(prev["text"] + " " + cur["text"]) and min_gap <= cur["top"] - prev["bottom"] <= LINE_GAP * unit:
        return True                                   # a heading wrapped in a narrow column ("KEY / ACHIEVEMENTS")
    if right - left < MIN_PARAGRAPH_WIDTH * unit or prev["last_x1"] - left < 0.5 * (right - left):
        return False
    if cur["x0"] > prev["last_x0"] + 2.5 * unit:
        return False                                  # indented further: a new item, or centred text
    if BULLET_RE.match(cur["text"]) or LEADING_ICON_RE.match(cur["text"]) or is_heading(prev["text"]) or is_heading(cur["text"]):
        return False
    if cur["text"].isupper() and len(cur["text"].split()) <= 4 and not prev["text"].isupper():
        return False                                  # a short line in capitals: a heading
    short = cur["x1"] < right - 0.25 * (right - left)
    if (sentence_rule or short) and re.search(r"[.!?]$", prev["text"]) and re.match(r"[A-Z]", cur["text"]):
        return False                                  # a sentence ended at the edge, next item starts
    if abs(prev["size"] - cur["size"]) > size_change * prev["size"]:
        return False
    if not min_gap <= cur["top"] - prev["bottom"] <= LINE_GAP * unit:
        return False
    if max_pitch and (cur["top"] - prev["last_top"]) / prev["size"] > max_pitch:
        return False                                  # extra space above: a new paragraph or item
    return fills_line(prev, cur, right, unit)


def usual_pitch(blocks):
    """The step from one line to the next inside a paragraph, relative to the font size.

    This is the smallest step that is common on the page, not the most common one: in a sidebar
    where every line is its own paragraph, most steps include paragraph spacing.
    """
    steps = Counter()
    for lines in blocks:
        for a, b in zip(lines, lines[1:]):
            if abs(a["size"] - b["size"]) <= 0.15 * a["size"] and 0 < (b["top"] - a["top"]) / a["size"] < 2.5:
                steps[round((b["top"] - a["top"]) / a["size"], 2)] += 1
    if sum(steps.values()) < 3:
        return None
    top = max(steps.values())
    if top < 2:
        return None                    # no step repeats (rough OCR positions): no usual pitch
    return min(step for step, n in steps.items() if n >= max(2, 0.2 * top))


def append_line(prev, line):
    """Add line to the paragraph prev."""
    if re.search(r"[^\W\d_]-$", prev["text"]) and re.match(r"[^\W\d_]", line["text"]):
        # A line ending in "-": a word broken in two, or a compound such as "data-driven".
        # Marked here and decided by resolve_hyphens, which sees the whole CV.
        prev["text"] = prev["text"][:-1] + HYPHEN_MARK + line["text"]
    else:
        prev["text"] += " " + line["text"]
    prev.update(last_x0=line["x0"], last_x1=line["x1"], last_top=line["top"], bottom=line["bottom"])


def paragraphs(lines, unit, edges, max_pitch=None, sentence_rule=True, rough=False):
    left, right = edges
    out = []
    for line in lines:
        if out and joins(out[-1], line, left, right, unit, max_pitch, sentence_rule, rough):
            append_line(out[-1], line)
        else:
            out.append(dict(line, last_x0=line["x0"], last_x1=line["x1"], last_top=line["top"],
                            right=right, unit=unit))
    return out


def page_lines(words, by_ocr=False):
    if not words:
        return []
    # The unit is the typical font size (OCR boxes are taller than the letters, so not their height).
    unit = statistics.median(w.get("size") or (w["bottom"] - w["top"]) for w in words) or 10
    blocks = [(block_lines(block), edges) for block, edges in xy_cut(words, unit)]
    pitch = usual_pitch([lines for lines, _ in blocks])
    max_pitch = pitch + (PITCH_SLACK_OCR if by_ocr else PITCH_SLACK) if pitch else None
    # Does this page set paragraphs apart with extra space? If not, fall back on sentence ends.
    spaced = max_pitch is not None and any(
        max_pitch < (b["top"] - a["top"]) / a["size"] < 2.5 and abs(a["size"] - b["size"]) <= 0.15 * a["size"]
        for lines, _ in blocks for a, b in zip(lines, lines[1:]))
    out = []
    for lines, edges in blocks:
        block = paragraphs(lines, unit, edges, max_pitch, sentence_rule=not spaced, rough=by_ocr)
        if block:
            block[0]["block_start"] = True
        out += block
    return out


def join_across_breaks(lines):
    """Join a paragraph that runs on into the next column or page.

    Only at the start of a block, when the previous line was full, does not end a sentence, and
    either the next one starts in lower case or the previous one ends in a word like "of" or "the".
    """
    out = []
    for line in lines:
        prev = out[-1] if out else None
        if (prev is not None and line.get("block_start")
                and (re.match(r"[a-z]", line["text"]) or CONTINUES_RE.search(prev["text"]))
                and not BULLET_RE.match(line["text"])
                and not re.search(r"[.!?:;]$", prev["text"]) and not is_heading(prev["text"])
                and "right" in prev and fills_line(prev, line, prev["right"], prev["unit"])):
            append_line(prev, line)
        else:
            out.append(dict(line))
    return out


# ---------- 5. clean -----------------------------------------------------------------------------

def drop_page_furniture(pages):
    """Remove page numbers and short lines repeated at the top or bottom of several pages."""
    def edge(line, height):
        return (line["top"] < 0.08 * height or line["bottom"] > 0.92 * height) and \
            len(line["text"].split()) <= 8 and not BULLET_RE.match(line["text"])

    def key(text):
        return re.sub(r"\d+", "#", text.lower()).strip()

    repeated = Counter()
    for lines, height in pages:
        repeated.update({key(l["text"]) for l in lines if edge(l, height)})
    out = []
    for lines, height in pages:
        out.append(([l for l in lines if not (edge(l, height) and (
            PAGE_NUMBER_RE.match(l["text"].strip()) or (len(pages) > 1 and repeated[key(l["text"])] > 1)))],
            height))
    return out


def is_name_token(token):
    """A word that can be part of a name: "Maria", "O'Neill", "McDonald", "Jean-Luc", "J.", "van"."""
    token = token.rstrip(",")
    if token.lower() in NAME_PARTICLES:
        return True
    return 0 < len(token) <= 20 and token[0].isupper() and all(c.isalpha() or c in "'’-." for c in token) \
        and any(c.isalpha() for c in token)


def find_name(lines, height):
    """Return the indexes of the name line(s) at the top of page 1, or []."""
    top = sorted(((i, l) for i, l in enumerate(lines) if l["top"] < 0.35 * height), key=lambda x: x[1]["top"])
    if not top:
        return []
    body = statistics.median(l["size"] for l in lines)
    biggest = max(l["size"] for _, l in top)
    if biggest >= 1.2 * body:
        chosen = [(i, l) for i, l in top if l["size"] >= 0.95 * biggest][:2]
    else:
        # Same size as the body: accept the first line only if contact details or a section
        # heading follow soon.
        i, first = top[0]
        following = lines[i + 1:i + 5]
        if not (re.search(r"@|\+?\d[\d ()-]{7,}", " ".join(l["text"] for l in following))
                or any(is_heading(l["text"]) for l in following)):
            return []
        chosen = [(i, first)]
    tokens = " ".join(l["text"] for _, l in chosen).split()
    if not 2 <= len(tokens) <= 4 or not all(is_name_token(t) for t in tokens):
        return []
    if any(t.lower().strip(".") in JOB_WORDS for t in tokens) or is_heading(" ".join(tokens)):
        return []
    return [i for i, _ in chosen]


def fix_pdf_text(text):
    """Remove noise that only PDFs produce, and mark bullet points the way preprocessing does."""
    text = CID_RE.sub(" ", text)
    text = LEADING_ICON_RE.sub("• ", text)        # a Wingdings-style bullet before a sentence
    text = PRIVATE_USE_RE.sub(" ", text)           # other icons (phone, mail, LinkedIn logos)
    for rx, good in OCR_FIXES:
        text = rx.sub(good, text)
    text = BULLET_RE.sub("• ", text)
    # Other symbols (envelope, phone, star icons) carry no meaning for the model.
    return "".join(ch for ch in text if ch == "®" or unicodedata.category(ch) != "So")


def resolve_hyphens(text):
    """Decide each line-end hyphen marked by paragraphs(): join the word, or keep the hyphen.

    Joined if the joined word appears elsewhere in the CV, or the second part is a word ending
    ("manage-ment", "organi-zation"); kept if the hyphenated form appears elsewhere, and by
    default, since compounds ("decision-making", "cross-functional") are common in CVs.
    """
    if HYPHEN_MARK not in text:
        return text
    rest = re.sub(rf"\w+{HYPHEN_MARK}\w+", " ", text).lower()
    plain = set(re.findall(r"\w+", rest))
    hyphenated = set(re.findall(r"\w+(?:-\w+)+", rest))

    def decide(m):
        a, b = m.group(1), m.group(2)
        if (a + b).lower() in plain:
            return a + b
        if f"{a}-{b}".lower() in hyphenated:
            return f"{a}-{b}"
        if b.islower() and len(a) >= 2 and SUFFIX_RE.match(b):
            return a + b
        return f"{a}-{b}"
    return re.sub(rf"(\w+){HYPHEN_MARK}(\w+)", decide, text).replace(HYPHEN_MARK, "-")


def split_contacts(text):
    """Put each [EMAIL], [PHONE] and [URL] on its own line, as in the preprocessed Enhancv CVs.

    PDFs often put the contact details on one line with separators ("[PHONE] | [EMAIL] | Denver").
    """
    out = []
    for line in text.split("\n"):
        stripped = re.sub(r"^•\s*", "", line.strip())
        if CONTACT_TOKEN_RE.search(stripped):
            parts = [p.strip(" ,;") for p in CONTACT_SEPARATOR_RE.split(stripped)]
            parts = [q for p in parts for q in (CONTACT_TOKEN_RE.findall(p)
                     if re.fullmatch(r"(?:\[(?:EMAIL|PHONE|URL)\][\s,;]*)+", p) else [p]) if q]
            if any(CONTACT_TOKEN_RE.fullmatch(p) for p in parts) and all(len(p.split()) <= 6 for p in parts):
                out.extend(parts)
                continue
        out.append(line)
    return "\n".join(out)


def split_sections(text):
    """Split text at heading lines. Repeated headings are joined; text before any heading is 'header'."""
    sections, current = {}, "header"
    for line in text.split("\n"):
        stripped = line.strip()
        name = next((n for n, rx in HEADING_RE.items() if len(stripped) <= 40 and rx.match(stripped)), None)
        if name:
            current = name
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items() if "\n".join(lines).strip()}


# ---------- driver -------------------------------------------------------------------------------

def extract_lines(data, password=None):
    """Return (pages as (lines, height), page count, pages read by OCR)."""
    document = open_pdf(data, password)
    n_pages = len(document)
    try:
        plumber = pdfplumber.open(io.BytesIO(data), password=password or "")
    except Exception:          # pdfminer can't read it, but PDFium can: every page goes to OCR
        plumber = None
    pages, ocr_pages = [], 0
    try:
        for i in range(min(n_pages, MAX_PAGES)):
            plumber_page = plumber.pages[i] if plumber is not None and i < len(plumber.pages) else None
            pdfium_page = document[i]
            words, by_ocr = page_words(plumber_page, pdfium_page)
            ocr_pages += by_ocr
            pages.append((page_lines(words, by_ocr), pdfium_page.get_height()))
    finally:
        if plumber is not None:
            plumber.close()
        document.close()
    return pages, n_pages, ocr_pages


def parse_cv(source, password=None):
    """Parse a CV PDF. Raises CVParseError if the file can't be used."""
    pages, n_pages, ocr_pages = extract_lines(read_bytes(source), password)
    pages = drop_page_furniture(pages)

    name = ""
    if pages and pages[0][0]:
        found = find_name(*pages[0])
        if found:
            name = " ".join(pages[0][0][i]["text"] for i in found)
            pages[0] = ([l for i, l in enumerate(pages[0][0]) if i not in found], pages[0][1])

    lines = join_across_breaks([l for page, _ in pages for l in page])
    raw = "\n".join(l["text"] for l in lines if not DOC_TITLE_RE.match(l["text"].strip()))
    text = clean_text(fix_pdf_text(resolve_hyphens(raw)), drop_urls=False)
    text = "\n".join(line for line in text.split("\n") if line.strip())
    text = split_contacts(remove_personal({"text": text, "name": name}, Counter())["text"])
    words = text.split()
    if not words:
        raise CVParseError("No text could be read from the PDF, even with OCR. "
                           "Please upload a clearer copy.")

    warnings = []
    if n_pages > MAX_PAGES:
        warnings.append(f"Only the first {MAX_PAGES} of {n_pages} pages were read.")
    if ocr_pages:
        warnings.append(f"{ocr_pages} page(s) had no readable text and were read by OCR, "
                        "so some words may be misread.")
    if len(words) < MIN_WORDS:
        warnings.append(f"The CV is short ({len(words)} words), so results may be less accurate.")
    language, _ = guess_language(text)
    if language not in ("en", "unknown"):
        warnings.append("The CV does not look like English. The jobs are in English, "
                        "so results may be poor.")

    return ParsedCV(text=text, sections=split_sections(text), n_pages=n_pages, n_words=len(words),
                    language=language, ocr_pages=ocr_pages, name_removed=bool(name), warnings=warnings)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdf", help="Path to a CV in PDF form")
    p.add_argument("--password", help="Password, if the PDF has one")
    p.add_argument("--text", action="store_true", help="Print the cleaned text too")
    args = p.parse_args()
    try:
        cv = parse_cv(args.pdf, password=args.password)
    except CVParseError as exc:
        sys.exit(f"Could not parse: {exc}")
    print(f"pages: {cv.n_pages}  OCR pages: {cv.ocr_pages}  words: {cv.n_words}  "
          f"language: {cv.language}  name removed: {cv.name_removed}")
    for name, body in cv.sections.items():
        print(f"  {name:<15} {len(body.split()):>5} words")
    for warning in cv.warnings:
        print(f"warning: {warning}")
    if args.text:
        print("\n" + cv.text)


if __name__ == "__main__":
    main()
