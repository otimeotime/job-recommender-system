# Model Report

Version 1 of the recommender: a CV (PDF) goes in, the 10 most similar jobs come out, ranked by TF-IDF cosine similarity. Each step is reported here as it is built.

## 1. CV parser (`recommender/cv_parser.py`)

**Job:** turn an uploaded CV in PDF form into the clean text the model reads.

**Requirement 1: the same format as the training CVs.** The model is evaluated on the crawled CVs after preprocessing (`data/preprocessed/cv/06_final/cvs.parquet`, column `text`). If uploaded CVs looked different, the model would see one kind of text in evaluation and another in use (training/serving skew). The parser therefore produces the same format:

- one paragraph or one bullet point per line, however long, with no blank lines;
- bullet points start with `• `;
- the person's name is removed;
- emails, links and phone numbers become `[EMAIL]`, `[URL]` and `[PHONE]`, each on its own line, as in the Enhancv CVs;
- the text is cleaned by the same functions as preprocessing: `clean_text` (stage C1) and `remove_personal` (stage C2) are imported from `pipeline/`, not copied.

**Requirement 2: any PDF.** CVs are made with Word, Google Docs, Canva, LaTeX, website builders, or are scanned. They may have one, two or three columns, sidebars, icons, bullets drawn as shapes, text drawn as outlines, or fonts that can't be decoded.

### Steps

| Step | What happens | Tool |
|---|---|---|
| 1. Open | Opens the file. Damaged files are tolerated; password-protected files are refused with a message. | `pypdfium2` (PDFium, the PDF engine in Chrome) |
| 2. Words | Every word with its position and font size. Characters closer than 15% of the font size belong to one word, so tightly set text (LaTeX) is not glued together. Bullets drawn as small shapes become `•`. | `pdfplumber` |
| 2b. OCR | A page with almost no readable text (a scan, text drawn as outlines, a broken font) is rendered at 200 dpi and read by OCR. | `rapidocr` (pretrained, see below) |
| 3. Reading order | Recursive XY-cut: the page is split at empty vertical bands (columns, sidebars) and empty horizontal bands (sections), and each block is read top to bottom. A full-width header above the columns is read first. | own code |
| 4. Paragraphs | Lines wrapped at the column edge are joined back into one line (see below). Letter-spaced headings (`S K I L L S`) and headings wrapped over two lines are joined. A line-end hyphen is kept for compounds (`decision-making`) and removed for broken words (`manage-ment`). | own code |
| 5. Clean | Page numbers and short lines repeated at the top or bottom of every page are removed; the name is removed; icons are dropped; `clean_text` and `remove_personal` run; contact details written on one line are put one per line. | shared with preprocessing |
| 6. Sections and checks | Lines such as "Experience" or "SKILLS:" split the text into 12 kinds of section (for display and later layers; TF-IDF uses the whole text). Refused: not a PDF, damaged, password-protected, over 10 MB, no text even with OCR. Warnings: over 10 pages, under 80 words, OCR used, not English. | own code |

The CV is processed in memory and never written to disk. `python -m recommender.cv_parser cv.pdf --text` shows the result for one file.

### How the main decisions are made

- **Columns.** A vertical band at least 0.9 × the font size wide that no word crosses separates two columns. In a one-column page every line crosses any such band, so none is found. The cut is applied again inside each part, so three columns and sidebars inside columns also work.
- **Joining wrapped lines.** Line B continues line A when all of these hold:
  - A reaches the column's right edge: B's first word would not have fitted at the end of A;
  - B is not a bullet or a heading;
  - the two lines are the same size;
  - B is not indented further than A;
  - the step from A to B is no larger than the page's usual line spacing. Most CV templates put extra space between paragraphs and items, so the step tells a new item from a wrapped line. The usual spacing is the smallest step that is common on the page.

  A paragraph that runs on into the next column or page is joined when A was full, does not end a sentence, and B starts in lower case or A ends in a word like "of" or "the".
- **The name.** It is the largest text in the top third of page 1, if it is at least 1.2 times the body size, has 2–4 words that look like a name (capitalised, `O'Neill`, `Jean-Luc`, `van`), and no job title word. If the name is the same size as the body, the first line is taken only when contact details or a section heading follow within 4 lines.
- **Hyphens at line ends.** These are decided once the whole CV is known. The hyphen is removed if the joined word appears elsewhere in the CV, or the second part is a word ending (`-ment`, `-tion`, `-zation`). It is kept if the hyphenated form appears elsewhere, and by default, because compounds are common in CVs ("cross-functional" appears 923 times in the crawled CVs).

### OCR, a pretrained component

`rapidocr` runs PaddleOCR's pretrained models (PP-OCR) through ONNX Runtime, on the CPU, with no internet connection. It works in three stages:

1. a detection network finds the boxes that contain text lines;
2. a small classifier turns upside-down lines the right way up;
3. a recognition network (a CNN followed by CTC decoding) reads the characters in each box.

We use it as it is, without training. Lines it is less than 50% sure of are dropped. A few known OCR slips are fixed: `C+ +` becomes `C++`, `C #` becomes `C#`. OCR is used only when a page has no usable text layer, because it is slower (about 4–7 seconds per page) and less exact.

### Results

**Unit tests:** 28 tests in `tests/test_cv_parser.py` on small generated PDFs. They cover:

- columns, headers and pages;
- paragraph spacing and paragraphs that run on to the next page;
- bullets drawn as shapes;
- hyphens and letter-spaced headings;
- the name, contact details and page furniture;
- every refusal and warning.

**Parity check:** `tests/check_cv_parser.py` measures how closely the parser reproduces the training text:

1. It takes 30 preprocessed CVs (20 Enhancv, 10 HireItPeople).
2. It puts back a made-up name, email, phone number and link.
3. It writes each CV as a PDF in 9 different ways.
4. It parses each PDF and compares the result with the preprocessed text it came from.

The 9 PDF makers:

| Maker | How the PDF is made |
|---|---|
| web_classic | Chrome: one column, justified and hyphenated, footer on every page |
| web_sidebar | Chrome: full-width header, dark left sidebar, letter-spaced headings, icons |
| web_right | Chrome: main column and right sidebar, skills in two sub-columns |
| web_three_col | Chrome: text flowing through three newspaper columns |
| latex | XeLaTeX: centred header, `\section*`, itemize |
| type3 | matplotlib: Type 3 fonts, lines wrapped by hand |
| outlines | text drawn as shapes: no text layer, so OCR |
| scan | the web_sidebar PDF as a noisy, slightly rotated 150 dpi scan: OCR |
| simple | the minimal writer used by the unit tests |

Measures:

- **Word recall and precision:** the share of the target's words found in the output, and the reverse. Words are counted with scikit-learn's TF-IDF token pattern, so this is what the model will see.
- **Line match:** the share of target lines reproduced exactly. This checks paragraphs and bullets.
- **Order:** the similarity of the word sequences (1 = same order).
- **Sections:** the share of the target's sections that were found.
- **Name leaked:** CVs in which the made-up name is still in the output.

| Maker | Word recall | Lowest recall | Word precision | Line match | Order | Sections | Name leaked | Seconds per CV |
|---|---|---|---|---|---|---|---|---|
| web_classic | 100.0% | 99.8% | 99.9% | 98.7% | 0.996 | 100% | 0 / 30 | 0.4 |
| web_sidebar | 100.0% | 100.0% | 100.0% | 93.2% | 0.815 | 98.7% | 0 / 30 | 0.3 |
| web_right | 100.0% | 100.0% | 100.0% | 95.8% | 0.953 | 100% | 0 / 30 | 0.2 |
| web_three_col | 100.0% | 99.8% | 100.0% | 98.6% | 0.996 | 100% | 0 / 30 | 0.2 |
| latex | 99.9% | 99.4% | 99.8% | 95.6% | 0.995 | 100% | 0 / 30 | 0.2 |
| type3 | 99.9% | 97.9% | 100.0% | 89.8% | 0.996 | 100% | 0 / 30 | 0.2 |
| outlines (OCR) | 99.9% | 97.9% | 99.9% | 88.2% | 0.995 | 100% | 0 / 30 | 15.3 |
| scan (OCR) | 99.8% | 98.9% | 99.8% | 65.9% | 0.806 | 94.8% | 0 / 30 | 10.2 |
| simple | 100.0% | 100.0% | 100.0% | 90.4% | 0.996 | 100% | 1 / 30 | 0.2 |

All 68 contact details were found and replaced in every maker, except one phone number in one scan. No PDF failed.

What the numbers mean:

- **Words:** at least 99.8% of the words the model uses are recovered for every kind of PDF, including scans and PDFs with no text layer.
- **Line match:**
  - 96–99% for web and LaTeX PDFs.
  - About 90% for type3 and simple. These makers wrap lines by character count in a proportional font, so a wrapped line can end well short of the column edge; real PDF tools wrap by width.
  - 66% for scans, mostly because OCR loses the bullet dots.
- **Order:** lower for sidebar layouts, as expected (see Limitations).
- **The one name leak:** a generator artifact. That CV's header has the text "([PHONE]" in place of a phone number, so no contact detail follows the name.

**How the parser got here:** the first version used pdfplumber's plain text with a simple two-column check, and refused scans. A trial of the check on that design showed six problems:

1. LaTeX words were glued together (word recall 86.7%).
2. Bullets drawn as shapes were lost.
3. Centred header lines were joined into one.
4. Compounds lost their hyphen ("decisionmaking").
5. The name stayed when the contact details were a few lines below it.
6. Short sidebar items were joined into one line.

Each was fixed with the rules described above, and each fix has a unit test.

### Limitations

- **Reading order of sidebars.** A sidebar is read as a whole before the main column (or after it, if it is on the right). Words and sections are all there, but the order differs from the Enhancv text, which lists sections in page order. TF-IDF ignores word order, so matching is not affected.
- **Scans.** OCR reads almost every word, but bullet dots are usually lost, and line breaks and reading order are rougher than for a real text layer. A page read by OCR takes 4–7 seconds on a laptop CPU.
- **Very small paragraph spacing.** If a template puts almost no extra space between items, short separate items in a narrow column can be joined into one line. This happens in the web_right PDFs, whose 2-pixel spacing is lost when Chrome rounds positions to whole pixels.
- **Password-protected PDFs** are refused; the person has to upload a copy without a password.
- **The check uses generated PDFs.** They cover many layouts and PDF producers, but they are not real CVs exported from Word or Canva. Real uploads should be spot-checked once the web app runs.
- **A quirk in the training data:** 9 Enhancv CVs still contain the original person's name, which preprocessing did not remove. The parser removes names from uploads, so these 9 CVs differ slightly from uploads.

## 2. TF-IDF model (`recommender/tfidf/`)

**Job:** score every job against a CV and return the best ones.

### How it works

1. **One text per job:** the title, then the full cleaned description (stage J2).
2. **TF-IDF.** Each text becomes a vector with one weight per word, where weight = term frequency × inverse document frequency:
   - **Term frequency** is `1 + log(count)` (`sublinear_tf`). A word repeated 20 times does not count 20 times as much.
   - **Inverse document frequency** is high for words found in few jobs. "kubernetes" outweighs "team".
3. **Dropped words:**
   - English stop words ("the", "and");
   - words in fewer than 3 jobs (typos, ids);
   - words in more than half of all jobs, such as "experience" or "work". These are mostly boilerplate.
4. **Cosine similarity.** Every vector is scaled to length 1. The dot product of two vectors is then their cosine similarity: 0 means no shared words, 1 means the same word profile. Because of the scaling, long postings are not favoured over short ones.
5. **The CV** goes through the same vectorizer, with the IDF weights learnt from the jobs. Placeholders (`[EMAIL]`, `[PHONE]`, `[URL]`) and bullet marks are removed first. Each job's score is its cosine with the CV, and the highest scores are returned.
6. **Company cap.** At most 2 jobs per company are shown by default. This is the cap that decision 2 of `docs/preprocessing_report.md` moved from the dataset to the ranking.
7. **Optional filters:** country and workplace type. Jobs that share no word with the CV are never shown.
8. **Explanation.** Each recommendation lists the words that add most to its score: the largest CV weight × job weight.

The settings were chosen by reasoning, not tuned. They should be tuned on the tuning half of the CVs once the evaluation exists.

### Build

`python -m recommender.tfidf` reads `data/preprocessed/jobs/08_final/jobs.parquet` in batches of 5,000 rows. The full descriptions don't fit in RAM at once. It writes `data/model/tfidf/`:

| File | Content |
|---|---|
| `vectorizer.joblib` | Vocabulary and IDF weights |
| `jobs_matrix.npz` | One TF-IDF row per job: 203,298 × 88,013, sparse, float32 |
| `jobs_meta.parquet` | Job fields shown on the website, plus the first 600 characters of the description |
| `build_log.json` | Counts, settings, timings |

Numbers from the log:

| Item | Value |
|---|---|
| Jobs | 203,298, none left without words |
| Vocabulary | 88,013 words |
| Distinct words per job | median 296 (12 to 1,147) |
| Matrix size | 468 MB |
| Build time | 77 s |
| Peak RAM | 2.4 GB |
| Website load time | 3.4 s |
| One recommendation | about 0.3 s |

### Examples

The model read `text_title_hidden`, so it never saw the target title.

| CV target | Top recommendations | Words that matched most |
|---|---|---|
| Art Teacher | Part-Time Art Teacher; ELA Teacher Training Development Specialist; Future Art Teacher Opportunities | art, students, artistic, classroom, school |
| Regional Operations Manager | Plant Manager; Logistics Manager; Junior Operations Manager | logistics, inventory, supply, chain, fulfillment |
| Oracle techno-functional consultant (HireItPeople) | Sr. Oracle Developer; Oracle Financials Developer; Oracle Data Conversion SME | r12, oracle, ebs, fndload, oaf |

### Tests

`tests/test_tfidf.py` has 11 tests on a small made-up job set. They cover:

- rows have length 1, and scores are cosines between 0 and 1;
- the best job comes first;
- jobs with no shared word are left out;
- the company cap and both filters;
- the error for a CV with no known word;
- saving and loading the index;
- the cleaning of pasted text.

### Limitations

- **Not evaluated yet.** The plan is the hidden-title evaluation: graded relevance from the CV's `title` and `family`, nDCG@10, a fixed tuning/test split, control rankers, bootstrap confidence intervals, and a small hand check.
- **Single words only.** "project manager" is two separate words, so a "project coordinator" job shares "project" with it. Word pairs (bigrams) would help but roughly triple the matrix size.
- **The default word pattern of scikit-learn** drops one-letter words and symbols: "C++", "C#" and "C" all disappear, and ".NET" becomes "net". It was kept because the CV parser check measures words with the same pattern.
- **The title counts like any other line.** A job's title is a strong signal, but in a long description it carries little weight.
- **Boilerplate is reduced, not removed.** Equal-opportunity and benefits text still adds words. Only words in more than half of all jobs are dropped.
- **Copies of a job on job-board aggregators** (e.g. jobgether) can appear next to the original, because they count as different companies.
- **Scores are relative.** Good matches typically score 0.2–0.4. The number is only meaningful for ordering jobs for one CV.

## 3. Website (`app.py`)

**This Streamlit site was removed on 2026-12-26.** The website is now the FastAPI and Vue app in `api/` and `web/`; this section is kept as a record.

A Streamlit site:

```
python -m recommender.tfidf     # once
streamlit run app.py            # http://localhost:8501
```

- **Input:**
  - a CV as a PDF (up to 10 MB), read by the parser in section 1;
  - or pasted text, cleaned with the same steps as the training CVs: `clean_text` (C1) and the contact-detail replacement (C2). A name in pasted text can't be detected.
- **Output:** the top jobs, each with:
  - title, company, location, workplace and employment type, salary when known, and field;
  - the match score;
  - the matched words;
  - the start of the description and a link to the posting.
  The text the model read from the CV can be shown, and the parser's warnings are displayed (short CV, OCR used, not English).
- **Options:** number of jobs (5–50), most jobs per company (1, 2, 3, 5 or no limit), workplace type, country.
- **Privacy:**
  - the CV is processed in memory and never written to disk;
  - Streamlit's usage statistics are switched off in `.streamlit/config.toml`.
- **Checked** with Streamlit's test harness, using the real index:
  - pasted text from a CV;
  - an uploaded PDF CV: name removed, nurse jobs returned;
  - a file that is not a PDF: the error message is shown;
  - the workplace filter and the company cap;
  - the server starting and answering its health check.
