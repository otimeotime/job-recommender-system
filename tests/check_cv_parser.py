#!/usr/bin/env python3
"""Check how well the CV parser works on PDFs made in many ways. Run it with
`python -m tests.check_cv_parser`; it needs Chrome and XeLaTeX, and skips a PDF type if its tool is
missing. Each parsed text is compared with the clean CV it was made from, and the results go to
data/parser_check/.
"""
import argparse
import difflib
import html
import io
import json
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.cv_parser import HEADING_RE, parse_cv, split_sections
from tests.pdf_helpers import make_pdf

OUT = Path("data/parser_check")  # output folder
CVS = Path("data/preprocessed/cv/06_final/cvs.parquet")  # clean CVs used as the correct text
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")  # finds words the same way as TF-IDF does
CHROME = [  # places where Chrome may be installed
    "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
    "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "google-chrome", "chromium", "chromium-browser",
]
NAMES = [  # made-up names put in the PDFs
    "Maria Lopez", "Daniel Kim", "Aisha Rahman", "Tomás Herrera", "Emily Carter", "Jonas Weber",
    "Priya Nair", "Lucas Martin", "Grace O'Neill", "Hiroshi Tanaka", "Chloe Dubois", "Samuel Okafor",
    "Nina Petrova", "Oliver Brown", "Fatima Zahra", "Ethan Walker", "Sofia Rossi", "Liam Murphy",
    "Ava Johnson", "Mateo Silva"]
SIDEBAR = {  # sections placed in the side column
    "skills", "education", "languages", "interests", "certifications", "awards", "references"}


# ---------- CV structure -----------------------------------------------------------------------

def structure(text, seed):
    """Usage: Split a clean CV into parts and add a made-up name and contacts.
    Input: text (of the CV), seed (for the random choice).
    Output: a dict with name, header, contacts and sections.
    """
    rng = random.Random(seed)
    name = rng.choice(NAMES)
    slug = re.sub(r"[^a-z]+", ".", name.lower()).strip(".")
    fake = {"[EMAIL]": f"{slug}@mailbox.com", "[PHONE]": f"+1 (415) 555-{rng.randint(1000, 9999)}",
            "[URL]": f"linkedin.com/in/{slug.replace('.', '-')}"}
    header, contacts, sections, current = [], [], [], None
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped in fake:
            contacts.append(fake[stripped])
            continue
        if len(stripped) <= 40 and any(rx.match(stripped) for rx in HEADING_RE.values()):
            current = (stripped, [])
            sections.append(current)
        elif current is None:
            header.append(stripped)
        else:
            current[1].append(line.replace("[EMAIL]", fake["[EMAIL]"]).replace("[PHONE]", fake["[PHONE]"])
                              .replace("[URL]", fake["[URL]"]))
    if not sections:                                     # no headings at all: one untitled section
        sections, header = [("", header)], []
    return {"name": name, "header": header, "contacts": contacts, "sections": sections}


def section_key(heading):
    """Usage: Find which section a heading belongs to.
    Input: heading.
    Output: the section name, or "".
    """
    return next((n for n, rx in HEADING_RE.items() if rx.match(heading)), "")


# ---------- HTML makers (printed by Chrome) ----------------------------------------------------

def html_items(lines):
    """Usage: Turn lines into HTML paragraphs and lists.
    Input: lines.
    Output: HTML.
    """
    out, items = [], []
    for line in lines:
        if line.startswith("• "):
            items.append(f"<li>{html.escape(line[2:])}</li>")
            continue
        if items:
            out.append("<ul>" + "".join(items) + "</ul>")
            items = []
        out.append(f"<p>{html.escape(line)}</p>")
    if items:
        out.append("<ul>" + "".join(items) + "</ul>")
    return "".join(out)


def html_section(heading, lines):
    """Usage: Make one section in HTML.
    Input: heading, lines.
    Output: HTML.
    """
    return f"<section><h2>{html.escape(heading)}</h2>{html_items(lines)}</section>" if heading else html_items(lines)


def page(style, body):
    """Usage: Make a full HTML page.
    Input: style (CSS), body (HTML).
    Output: HTML.
    """
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><style>{style}</style></head>'
            f"<body>{body}</body></html>")


BASE = (  # page style shared by all HTML layouts
    "@page{size:A4;margin:14mm 14mm 16mm 14mm} body{margin:0;font-size:10.5pt;line-height:1.35} "
    "ul{margin:2px 0 4px 0;padding-left:16px} p{margin:2px 0} li{margin:1px 0}")


def web_classic(cv):
    """Usage: Make a CV with one column.
    Input: cv (from structure).
    Output: HTML.
    """
    style = BASE + ("body{font-family:Georgia,'Times New Roman',serif;text-align:justify;hyphens:auto} "
                    "h1{font-size:24pt;margin:0;text-align:center} .head{text-align:center;color:#444} "
                    "h2{font-size:11.5pt;text-transform:uppercase;border-bottom:1px solid #999;margin:10px 0 4px} "
                    ".foot{position:fixed;bottom:0;left:0;right:0;font-size:8pt;color:#777;text-align:center}")
    body = (f"<h1>{html.escape(cv['name'])}</h1>"
            + "".join(f'<div class="head">{html.escape(h)}</div>' for h in cv["header"])
            + f'<div class="head">{" &nbsp;|&nbsp; ".join(map(html.escape, cv["contacts"]))}</div>'
            + "".join(html_section(h, ls) for h, ls in cv["sections"])
            + f'<div class="foot">{html.escape(cv["name"])} - Curriculum Vitae</div>')
    return page(style, body)


def web_sidebar(cv):
    """Usage: Make a CV with a dark left side column.
    Input: cv (from structure).
    Output: HTML.
    """
    style = BASE + ("body{font-family:'Segoe UI',Calibri,Arial,sans-serif} .top{padding:4px 0 10px} "
                    "h1{font-size:28pt;margin:0;letter-spacing:1px} .headline{font-size:12pt;color:#2b6cb0} "
                    ".grid{display:grid;grid-template-columns:32% minmax(0,1fr);column-gap:18px} "
                    ".side{background:#1f2d3d;color:#fff;padding:10px 12px} .side h2{color:#9fd3ff} "
                    "h2{font-size:10.5pt;letter-spacing:0.3em;text-transform:uppercase;margin:12px 0 4px} "
                    ".c{margin:3px 0;font-size:9.5pt}")
    side = "".join(f'<div class="c">{icon} {html.escape(c)}</div>'
                   for icon, c in zip(["✉", "☎", "⌂", "★"], cv["contacts"]))
    side += "".join(html_section(h, ls) for h, ls in cv["sections"] if section_key(h) in SIDEBAR)
    main = "".join(html_section(h, ls) for h, ls in cv["sections"] if section_key(h) not in SIDEBAR)
    body = (f'<div class="top"><h1>{html.escape(cv["name"])}</h1>'
            + "".join(f'<div class="headline">{html.escape(h)}</div>' for h in cv["header"])
            + f'</div><div class="grid"><div class="side">{side}</div><div class="main">{main}</div></div>')
    return page(style, body)


def web_right(cv):
    """Usage: Make a CV with a right side column.
    Input: cv (from structure).
    Output: HTML.
    """
    style = BASE + ("body{font-family:Calibri,Arial,sans-serif} .grid{display:grid;grid-template-columns:64% 33%;"
                    "column-gap:3%} h1{font-size:22pt;margin:0 0 2px;text-transform:uppercase} "
                    "h2{font-size:11pt;color:#8a1538;margin:10px 0 3px} .side{border-left:2px solid #ddd;padding-left:10px} "
                    ".side ul{columns:2;column-gap:10px}")
    main = (f"<h1>{html.escape(cv['name'])}</h1>" + "".join(f"<p><b>{html.escape(h)}</b></p>" for h in cv["header"])
            + "".join(html_section(h, ls) for h, ls in cv["sections"] if section_key(h) not in SIDEBAR))
    side = ("".join(f"<p>{html.escape(c)}</p>" for c in cv["contacts"])
            + "".join(html_section(h, ls) for h, ls in cv["sections"] if section_key(h) in SIDEBAR))
    return page(style, f'<div class="grid"><div>{main}</div><div class="side">{side}</div></div>')


def web_three_col(cv):
    """Usage: Make a CV with three columns.
    Input: cv (from structure).
    Output: HTML.
    """
    style = BASE + ("body{font-family:Arial,sans-serif;font-size:9pt} h1{font-size:20pt;margin:0} "
                    ".flow{columns:3;column-gap:22px;margin-top:8px} h2{font-size:10pt;margin:8px 0 3px;"
                    "break-after:avoid} .head{color:#555}")
    body = (f"<h1>{html.escape(cv['name'])}</h1>"
            + "".join(f'<div class="head">{html.escape(h)}</div>' for h in cv["header"])
            + f'<div class="head">{" · ".join(map(html.escape, cv["contacts"]))}</div>'
            + '<div class="flow">' + "".join(html_section(h, ls) for h, ls in cv["sections"]) + "</div>")
    return page(style, body)


def find_chrome():
    """Usage: Find Chrome on this computer.
    Input: none.
    Output: its path, or None.
    """
    for candidate in CHROME:
        path = candidate if candidate.startswith("/") else shutil.which(candidate)
        if path and Path(path).exists():
            return path
    return None


def windows_path(path):
    """Usage: Change a WSL path to a Windows path.
    Input: path.
    Output: the Windows path as text.
    """
    return subprocess.run(["wslpath", "-w", str(path.resolve())], capture_output=True, text=True).stdout.strip()


def print_html(chrome, html_text, pdf_path):
    """Usage: Print HTML to PDF with Chrome.
    Input: chrome (its path), html_text, pdf_path (output file).
    Output: the PDF as bytes.
    """
    html_path = pdf_path.with_suffix(".html")
    html_path.write_text(html_text, encoding="utf-8")
    on_windows = chrome.startswith("/mnt/")
    src, dst = (windows_path(html_path), windows_path(pdf_path)) if on_windows else (str(html_path.resolve()), str(pdf_path))
    url = "file:///" + src.replace("\\", "/").lstrip("/")
    profile = "C:\\Temp\\cvparser-chrome" if on_windows else "/tmp/cvparser-chrome"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                    f"--print-to-pdf={dst}", url], capture_output=True, timeout=120)
    return pdf_path.read_bytes()


# ---------- other makers -------------------------------------------------------------------------

def tex_escape(text):
    """Usage: Escape the special characters of LaTeX.
    Input: text.
    Output: the escaped text.
    """
    out = text
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        out = out.replace(a, b) if a != "\\" else out.replace(a, "\x00")
    return out.replace("\x00", r"\textbackslash{}")


def latex(cv, pdf_path):
    """Usage: Make a CV with XeLaTeX.
    Input: cv (from structure), pdf_path (output file).
    Output: the PDF as bytes, or None if it failed.
    """
    if not shutil.which("xelatex"):
        return None
    body = []
    for heading, lines in cv["sections"]:
        if heading:
            body.append(rf"\section*{{\textsc{{{tex_escape(heading)}}}}}")
        items = []
        for line in lines + ["\x01"]:
            if line.startswith("• "):
                items.append(rf"\item {tex_escape(line[2:])}")
                continue
            if items:
                body.append(r"\begin{itemize}[leftmargin=*,itemsep=0pt,topsep=2pt]" + "\n".join(items) + r"\end{itemize}")
                items = []
            if line != "\x01":
                body.append(tex_escape(line) + r"\par")
    top = [r"{\Huge " + tex_escape(cv["name"]) + "}"] + [tex_escape(h) for h in cv["header"]]
    if cv["contacts"]:
        top.append(r"{\small " + r" $\cdot$ ".join(tex_escape(c) for c in cv["contacts"]) + "}")
    doc = (r"\documentclass[10pt]{article}\usepackage[margin=2cm]{geometry}\usepackage{fontspec}"
           r"\usepackage{enumitem}\usepackage{titlesec}\titlespacing*{\section}{0pt}{8pt}{3pt}"
           r"\setlength{\parindent}{0pt}\begin{document}\begin{center}" + r"\\[3pt]".join(top)
           + r"\end{center}" + "\n".join(body)
           + r"\end{document}")
    tex = pdf_path.with_suffix(".tex")
    tex.write_text(doc, encoding="utf-8")
    subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tex.parent,
                   capture_output=True, timeout=180)
    return pdf_path.read_bytes() if pdf_path.exists() else None


def wrapped_lines(cv, width):
    """Usage: Split a CV into short lines.
    Input: cv (from structure), width (characters per line).
    Output: a list of (kind, text).
    """
    import textwrap
    lines = [("name", cv["name"])] + [("text", h) for h in cv["header"]] + [("text", " | ".join(cv["contacts"]))]
    for heading, body in cv["sections"]:
        if heading:
            lines.append(("heading", heading))
        for line in body:
            for k, piece in enumerate(textwrap.wrap(line, width) or [""]):
                lines.append(("text", ("    " + piece) if k and line.startswith("• ") else piece))
    return lines


def matplotlib_pdf(cv, outlines):
    """Usage: Make a CV with matplotlib.
    Input: cv (from structure), outlines (True = draw the text as shapes).
    Output: the PDF as bytes.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    import matplotlib.pyplot as plt

    matplotlib.rcParams["pdf.fonttype"] = 3
    sizes = {"name": 20, "heading": 12, "text": 9.5}
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = ax = None
        y = 0
        for kind, text in wrapped_lines(cv, 100):
            step = sizes[kind] * 1.45
            if fig is None or y - step < 50:
                if fig is not None:
                    pdf.savefig(fig)
                    plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                ax = fig.add_axes([0, 0, 1, 1])
                ax.set_xlim(0, 595)
                ax.set_ylim(0, 842)
                ax.axis("off")
                y = 800
            y -= step
            if not text.strip():
                continue
            weight = "bold" if kind != "text" else "normal"
            if outlines:
                path = TextPath((50, y), text, size=sizes[kind], prop=FontProperties(family="DejaVu Sans", weight=weight))
                ax.add_patch(PathPatch(path, color="black", lw=0))
            else:
                ax.text(50, y, text, fontsize=sizes[kind], fontweight=weight, family="DejaVu Sans")
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


def scan(pdf_bytes, seed):
    """Usage: Make a PDF look like a scan: an image, slightly turned and noisy.
    Input: pdf_bytes, seed (for the noise).
    Output: the PDF as bytes.
    """
    import pypdfium2
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(seed)
    images = []
    document = pypdfium2.PdfDocument(pdf_bytes)
    for page in document:
        image = page.render(scale=150 / 72).to_pil().convert("L")
        image = image.rotate(float(rng.uniform(-1.0, 1.0)), expand=True, fillcolor=255)
        noisy = np.asarray(image, dtype=np.int16) + rng.normal(0, 12, (image.height, image.width)).astype(np.int16)
        image = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4))
        jpeg = io.BytesIO()
        image.save(jpeg, "JPEG", quality=60)
        images.append(Image.open(jpeg))
    document.close()
    out = io.BytesIO()
    images[0].save(out, "PDF", save_all=True, append_images=images[1:], resolution=150)
    return out.getvalue()


def simple(cv):
    """Usage: Make a CV with the PDF writer of the unit tests.
    Input: cv (from structure).
    Output: the PDF as bytes.
    """
    import textwrap
    lines = [line for _, text in wrapped_lines(cv, 95) for line in (textwrap.wrap(text, 95) or [""])]
    lines = [l.encode("cp1252", "replace").decode("cp1252") for l in lines]
    return make_pdf([lines[i:i + 60] for i in range(0, len(lines), 60)])


# ---------- comparison -----------------------------------------------------------------------------

def tokens(text):
    """Usage: Split a text into words.
    Input: text.
    Output: a list of words.
    """
    return TOKEN_RE.findall(text.lower())


def norm_line(line):
    """Usage: Make a line lower case with single spaces.
    Input: line.
    Output: the changed line.
    """
    return re.sub(r"\s+", " ", line.lower()).strip()


def compare(target, parsed, name):
    """Usage: Measure how close the parsed text is to the correct text.
    Input: target (correct text), parsed (ParsedCV), name (made-up name).
    Output: a dict of measurements.
    """
    t, p = Counter(tokens(target)), Counter(tokens(parsed.text))
    both = sum((t & p).values())
    target_lines = Counter(norm_line(l) for l in target.split("\n") if l.strip())
    parsed_lines = Counter(norm_line(l) for l in parsed.text.split("\n") if l.strip())
    seq = difflib.SequenceMatcher(None, tokens(target), tokens(parsed.text), autojunk=False)
    wanted = {k for k in split_sections(target) if k != "header"}
    found = {k for k in parsed.sections if k != "header"}
    contacts = sum(target.count(k) for k in ("[EMAIL]", "[PHONE]", "[URL]"))
    return {
        "token_recall": both / max(1, sum(t.values())), "token_precision": both / max(1, sum(p.values())),
        "line_match": sum((target_lines & parsed_lines).values()) / max(1, sum(target_lines.values())),
        "order": seq.ratio(),
        "sections": len(wanted & found) / len(wanted) if wanted else 1.0,
        "name_leaked": name.lower() in parsed.text.lower(),
        "contacts_found": sum(parsed.text.count(k) for k in ("[EMAIL]", "[PHONE]", "[URL]")),
        "contacts_expected": contacts,
        "ocr_pages": parsed.ocr_pages, "pages": parsed.n_pages,
    }


# ---------- driver ---------------------------------------------------------------------------------

MAKERS = [  # all PDF types
    "web_classic", "web_sidebar", "web_right", "web_three_col", "latex", "type3", "outlines", "scan", "simple"]


def main():
    """Usage: Read the command line, test all PDF types and print a summary. Input: none. Output: none."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--enhancv", type=int, default=20)
    p.add_argument("--hireitpeople", type=int, default=10)
    p.add_argument("--makers", nargs="+", default=MAKERS, choices=MAKERS)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    df = pd.read_parquet(CVS)
    sample = pd.concat([df[df.site == "enhancv"].sample(args.enhancv, random_state=args.seed),
                        df[df.site == "hireitpeople"].sample(args.hireitpeople, random_state=args.seed)])
    chrome = find_chrome()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (_, row) in enumerate(sample.iterrows()):
        cv = structure(row.text, seed=n)
        stem = re.sub(r"[^a-z0-9]+", "_", row.cv_id.lower())
        made = {}
        for maker in args.makers:
            pdf_path = OUT / maker / f"{stem}.pdf"
            pdf_path.parent.mkdir(exist_ok=True)
            try:
                if maker.startswith("web_"):
                    if chrome is None:
                        continue
                    data = print_html(chrome, globals()[maker](cv), pdf_path)
                elif maker == "latex":
                    data = latex(cv, pdf_path)
                elif maker in ("type3", "outlines"):
                    data = matplotlib_pdf(cv, outlines=maker == "outlines")
                elif maker == "scan":
                    source = made.get("web_sidebar") or (print_html(chrome, web_sidebar(cv), OUT / "scan" / f"{stem}_src.pdf") if chrome else None)
                    data = scan(source, n) if source else None
                else:
                    data = simple(cv)
            except Exception as exc:  # a maker failing is reported, not fatal
                print(f"{maker} {row.cv_id}: could not make the PDF ({exc})", file=sys.stderr)
                continue
            if not data:
                continue
            made[maker] = data
            pdf_path.write_bytes(data)
            started = time.time()
            try:
                parsed = parse_cv(data)
            except Exception as exc:
                rows.append({"maker": maker, "cv_id": row.cv_id, "site": row.site, "error": str(exc)})
                continue
            rows.append({"maker": maker, "cv_id": row.cv_id, "site": row.site,
                         "seconds": time.time() - started, **compare(row.text, parsed, cv["name"])})
        print(f"[{n + 1}/{len(sample)}] {row.cv_id}", file=sys.stderr, flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)
    ok = res[res.get("error").isna()] if "error" in res else res
    summary = ok.groupby("maker").agg(
        cvs=("cv_id", "count"), token_recall=("token_recall", "mean"), min_recall=("token_recall", "min"),
        token_precision=("token_precision", "mean"), line_match=("line_match", "mean"), order=("order", "mean"),
        sections=("sections", "mean"), name_leaked=("name_leaked", "sum"), contacts_found=("contacts_found", "sum"),
        contacts_expected=("contacts_expected", "sum"), ocr_pages=("ocr_pages", "sum"), pages=("pages", "sum"),
        seconds=("seconds", "mean")).reindex([m for m in MAKERS if m in set(ok.maker)])
    errors = res[res["error"].notna()] if "error" in res else res.iloc[0:0]
    (OUT / "summary.json").write_text(json.dumps({"summary": summary.round(3).reset_index().to_dict("records"),
                                                  "errors": errors.to_dict("records")}, indent=1, default=str),
                                      encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    if len(errors):
        print(f"\n{len(errors)} PDFs could not be parsed:")
        print(errors[["maker", "cv_id", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
