"""Tests for the CV parser. Run them with `python -m unittest tests.test_cv_parser`. The PDFs are
made by tests/pdf_helpers.py.
"""
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recommender import cv_parser
from recommender.cv_parser import (CVParseError, fix_pdf_text, make_line, parse_cv, resolve_hyphens,
                                   split_contacts, split_sections)
from tests.pdf_helpers import make_pdf

BODY = (  # words of a normal CV paragraph
    "Built data pipelines in Python and SQL for reporting teams across the company, "
    "and maintained dashboards used by sales and finance managers every week.").split()
FILLER = [" ".join(BODY[i:i + 8]) for i in range(0, len(BODY), 8)] * 5  # lines that make a test CV long enough

CV_LINES = [  # a full test CV, line by line
    "Jane Doe",
    "jane.doe@example.com | +1 (415) 555-0199 | linkedin.com/in/janedoe",
    "Summary",
    "Data analyst with 4 years of experience in C++, C# and .NET reporting tools.",
    "Experience",
    *FILLER,
    "Education",
    "BSc Statistics, State University, 2019",
    "SKILLS:",
    "Python, SQL, Tableau, Excel",
]


class ParseTests(unittest.TestCase):
    """Tests for parse_cv() on whole CVs."""

    def test_reads_text_and_replaces_personal_details(self):
        """Usage: Check that contact details are replaced. Input: none. Output: none."""
        cv = parse_cv(make_pdf([CV_LINES]))
        self.assertIn("[EMAIL]", cv.text)
        self.assertIn("[PHONE]", cv.text)
        self.assertIn("[URL]", cv.text)
        self.assertNotIn("jane.doe@example.com", cv.text)
        self.assertNotIn("555-0199", cv.text)
        for token in ("C++", "C#", ".NET", "Tableau"):
            self.assertIn(token, cv.text)
        self.assertEqual((cv.n_pages, cv.language, cv.warnings), (1, "en", []))

    def test_accepts_path_bytes_and_file_objects(self):
        """Usage: Check that every input type gives the same text. Input: none. Output: none."""
        data = make_pdf([CV_LINES])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cv.pdf"
            path.write_bytes(data)
            texts = {parse_cv(path).text, parse_cv(str(path)).text, parse_cv(data).text,
                     parse_cv(io.BytesIO(data)).text}
        self.assertEqual(len(texts), 1)

    def test_finds_sections(self):
        """Usage: Check that the sections are found. Input: none. Output: none."""
        cv = parse_cv(make_pdf([CV_LINES]))
        self.assertEqual(list(cv.sections), ["header", "summary", "experience", "education", "skills"])
        self.assertEqual(cv.sections["skills"], "Python, SQL, Tableau, Excel")
        self.assertIn("State University", cv.sections["education"])

    def test_joins_pages(self):
        """Usage: Check that all pages are read. Input: none. Output: none."""
        cv = parse_cv(make_pdf([CV_LINES[:5], CV_LINES[5:]]))
        self.assertEqual(cv.n_pages, 2)
        self.assertIn("Tableau", cv.text)
        self.assertIn("Data analyst", cv.text)

    def test_two_columns_keep_all_words(self):
        """Usage: Check that no word is lost with two columns. Input: none. Output: none."""
        left = (50, 780, ["Skills", "Python", "SQL", "Tableau"])
        right = (320, 780, ["Experience", *FILLER])
        cv = parse_cv(make_pdf([[left, right]]))
        for word in ("Python", "SQL", "Tableau", "dashboards", "pipelines"):
            self.assertIn(word, cv.text)

    def test_two_columns_are_read_column_by_column_with_header_first(self):
        """Usage: Check the reading order. Input: none. Output: none."""
        header = (150, 780, ["Jane Doe - Senior Data Analyst at a large retail company"])
        left = (50, 740, ["Skills", "Python", "SQL", "Tableau", "Education", "BSc Statistics"])
        right = (320, 740, ["Experience", *FILLER])
        cv = parse_cv(make_pdf([[header, left, right]]))
        lines = cv.text.split("\n")
        self.assertEqual(lines[0], "Jane Doe - Senior Data Analyst at a large retail company")
        self.assertEqual(cv.sections["skills"], "Python\nSQL\nTableau")
        self.assertEqual(cv.sections["education"], "BSc Statistics")
        self.assertTrue(cv.sections["experience"].startswith("Built data pipelines"))

    def test_one_column_with_short_lines_is_not_split(self):
        """Usage: Check that one column stays one column. Input: none. Output: none."""
        lines = []
        for i in range(30):
            lines += [f"Skill number {i}", "Long line of experience text that runs across the whole page width easily."]
        words = parse_cv(make_pdf([lines])).text.split("\n")
        self.assertEqual(words[:2], ["Skill number 0", "Long line of experience text that runs across the whole page width easily."])

    def test_page_limit_warns(self):
        """Usage: Check the warning for too many pages. Input: none. Output: none."""
        pages = [CV_LINES] + [["More text here."]] * cv_parser.MAX_PAGES
        cv = parse_cv(make_pdf(pages))
        self.assertEqual(cv.n_pages, cv_parser.MAX_PAGES + 1)
        self.assertTrue(any("first" in w for w in cv.warnings))

    def test_short_cv_warns(self):
        """Usage: Check the warning for a short CV. Input: none. Output: none."""
        cv = parse_cv(make_pdf([["Data analyst", "Python, SQL"]]))
        self.assertTrue(any("short" in w for w in cv.warnings))

    def test_non_english_cv_warns(self):
        """Usage: Check the warning for another language. Input: none. Output: none."""
        lines = ["Erfahrung", "Ich bin Datenanalyst und arbeite mit der Abteilung für die Berichte und "
                 "die Planung, wir sind ein Team mit einer langen Erfahrung und den Kunden."] * 6
        cv = parse_cv(make_pdf([lines]))
        self.assertEqual(cv.language, "de")
        self.assertTrue(any("English" in w for w in cv.warnings))

    def test_wrapped_paragraph_is_joined_into_one_line(self):
        """Usage: Check that a wrapped paragraph becomes one line. Input: none. Output: none."""
        sentence = ("Led the migration of reporting to a cloud warehouse, cutting the monthly close from "
                    "five days to two and saving the finance team many hours of manual work every month")
        lines = ["Summary", sentence[:88], sentence[88:], "Experience", *FILLER]
        cv = parse_cv(make_pdf([lines]))
        self.assertEqual(cv.sections["summary"], sentence)

    def test_name_is_removed_when_contacts_come_a_few_lines_later(self):
        """Usage: Check that the name is removed. Input: none. Output: none."""
        lines = ["Jane Doe", "Senior Data Analyst", "Denver, Colorado",
                 "jane.doe@example.com | +1 (415) 555-0199", "Summary", *FILLER]
        cv = parse_cv(make_pdf([lines]))
        self.assertTrue(cv.name_removed)
        self.assertNotIn("Jane", cv.text)
        self.assertEqual(cv.text.split("\n")[:4], ["Senior Data Analyst", "Denver, Colorado", "[EMAIL]", "[PHONE]"])

    def test_bullets_drawn_as_shapes_become_bullet_characters(self):
        """Usage: Check that drawn bullets are found. Input: none. Output: none."""
        items = ["Built dashboards for the sales team", "Automated the weekly finance report"]
        block = (60, 700, ["Experience", *items])
        dots = " ".join(f"52 {700 - 12 * k + 1.5} 3 3 re f" for k in (1, 2))   # beside the two items
        cv = parse_cv(make_pdf([[block]], drawings=[dots]))
        self.assertEqual(cv.sections["experience"].split("\n"), [f"\u2022 {item}" for item in items])

    FULL = " ".join(["analysis"] * 11)  # a line that fills the page width

    def test_extra_space_between_lines_starts_a_new_paragraph(self):
        """Usage: Check that extra space splits paragraphs. Input: none. Output: none."""
        together = parse_cv(make_pdf([[(50, 700, ["Summary", *[self.FULL] * 5])]]))
        self.assertEqual(together.sections["summary"].count("\n"), 0)
        spaced = parse_cv(make_pdf([[(50, 700, ["Summary", *[self.FULL] * 3]), (50, 700 - 48 - 4, [self.FULL] * 2)]]))
        self.assertEqual(spaced.sections["summary"].split("\n"), [" ".join([self.FULL] * 3), " ".join([self.FULL] * 2)])

    def test_paragraph_continues_on_the_next_page(self):
        """Usage: Check that a paragraph is joined over two pages. Input: none. Output: none."""
        cv = parse_cv(make_pdf([["Summary", self.FULL, self.FULL], ["analysis ends here.", "Skills", "Python"]]))
        self.assertEqual(cv.sections["summary"], f"{self.FULL} {self.FULL} analysis ends here.")

    def test_only_short_lines_repeated_at_page_edges_are_removed(self):
        """Usage: Check that only page footers are removed. Input: none. Output: none."""
        long_line = "Wrote complex SQL queries in stored procedures and functions for the team"
        page = (50, 780, [long_line, "Experience", *FILLER[:4]])
        footer = (250, 40, ["Jane Doe - Resume"])
        cv = parse_cv(make_pdf([[page, footer], [page, footer]]))
        self.assertEqual(cv.text.count(long_line), 2)
        self.assertNotIn("Resume", cv.text)


class RefusalTests(unittest.TestCase):
    """Tests for files that must be refused."""

    def test_not_a_pdf(self):
        """Usage: Check that a text file is refused. Input: none. Output: none."""
        with self.assertRaisesRegex(CVParseError, "not a PDF"):
            parse_cv(b"hello, this is a text file")

    def test_broken_pdf(self):
        """Usage: Check that a damaged PDF is refused. Input: none. Output: none."""
        with self.assertRaisesRegex(CVParseError, "could not be read"):
            parse_cv(b"%PDF-1.4\nthis is not really a pdf")

    def test_pdf_without_text_is_refused_as_scanned(self):
        """Usage: Check that an empty PDF is refused. Input: none. Output: none."""
        with self.assertRaisesRegex(CVParseError, "No text could be read"):
            parse_cv(make_pdf([[]]))

    def test_too_large(self):
        """Usage: Check that a large file is refused. Input: none. Output: none."""
        with mock.patch.object(cv_parser, "MAX_BYTES", 100):
            with self.assertRaisesRegex(CVParseError, "larger"):
                parse_cv(make_pdf([CV_LINES]))


class HelperTests(unittest.TestCase):
    """Tests for the smaller functions of the parser."""

    def test_fix_pdf_text_removes_icon_glyphs_cid_codes_and_bullets(self):
        """Usage: Check the cleaning of icons and bullets. Input: none. Output: none."""
        text = fix_pdf_text("\uf095 +1 555\n(cid:127) item one\n\u2022 item two\n\u25aaitem three\n"
                            "\uf0b7 Led a team of five analysts\n- dash item")
        self.assertNotIn("\uf095", text)
        self.assertNotIn("cid", text)
        self.assertEqual([line.strip() for line in text.split("\n")[1:]],
                         ["item one", "\u2022 item two", "\u2022 item three",
                          "\u2022 Led a team of five analysts", "\u2022 dash item"])

    def test_fix_pdf_text_drops_icon_symbols(self):
        """Usage: Check that symbols such as a phone are removed. Input: none. Output: none."""
        self.assertEqual(fix_pdf_text("\u2709 mail\n\u260e phone\nExcel\u00ae"), " mail\n phone\nExcel\u00ae")

    def test_resolve_hyphens_keeps_compounds_and_joins_broken_words(self):
        """Usage: Check words split at a line end. Input: none. Output: none."""
        m = cv_parser.HYPHEN_MARK
        text = (f"decision{m}making, manage{m}ment, organi{m}zation, Cross{m}Functional, "
                f"spread{m}sheets and spreadsheets, real{m}time and real-time")
        self.assertEqual(resolve_hyphens(text), "decision-making, management, organization, Cross-Functional, "
                                                "spreadsheets and spreadsheets, real-time and real-time")

    def test_split_contacts_puts_each_contact_on_its_own_line(self):
        """Usage: Check how contact details are split. Input: none. Output: none."""
        text = "Data Analyst | Python | SQL\n[PHONE] | [EMAIL] \u00b7 [URL] | Denver, Colorado\n[EMAIL], [PHONE]\n" \
               "Wrote to [EMAIL] every week about the reports and the plans"
        self.assertEqual(split_contacts(text).split("\n"),
                         ["Data Analyst | Python | SQL", "[PHONE]", "[EMAIL]", "[URL]", "Denver, Colorado",
                          "[EMAIL]", "[PHONE]", "Wrote to [EMAIL] every week about the reports and the plans"])

    def test_make_line_joins_letter_spaced_headings(self):
        """Usage: Check that "S K I L L S" becomes "SKILLS". Input: none. Output: none."""
        def words(groups):
            """Usage: Make words with positions for the test.
            Input: groups (lists of texts; groups are further apart).
            Output: a list of words.
            """
            out, x = [], 50
            for group in groups:
                for token in group:
                    out.append({"text": token, "x0": x, "x1": x + 6 * len(token), "top": 0, "bottom": 10})
                    x += 6 * len(token) + 4
                x += 12
            return out
        self.assertEqual(make_line(words([["E", "D", "U", "C", "AT", "I", "O", "N"]]))["text"], "EDUCATION")
        self.assertEqual(make_line(words([["W", "O", "R", "K"], ["H", "I", "S", "T", "O", "R", "Y"]]))["text"],
                         "WORK HISTORY")
        self.assertEqual(make_line(words([["I"], ["am"], ["a"], ["IT"], ["lead"]]))["text"], "I am a IT lead")
        self.assertEqual(make_line(words([["S", "K", "I", "L", "L", "S", ":"]]))["text"], "SKILLS:")

    def test_heading_wrapped_over_two_lines_is_joined(self):
        """Usage: Check that a heading on two lines is joined. Input: none. Output: none."""
        side = (50, 700, ["KEY", "ACHIEVEMENTS", "Won the regional sales award", "TECHNICAL", "SKILLS", "Python"])
        main = (300, 700, ["Experience", *FILLER])
        cv = parse_cv(make_pdf([[side, main]]))
        self.assertEqual(cv.sections["awards"], "Won the regional sales award")
        self.assertEqual(cv.sections["skills"], "Python")

    def test_usual_pitch_needs_a_repeated_step(self):
        """Usage: Check when a normal line distance is found. Input: none. Output: none."""
        lines = [{"top": top, "size": 10} for top in (0, 12, 25, 39, 54)]   # every step different
        self.assertIsNone(cv_parser.usual_pitch([lines]))
        lines = [{"top": top, "size": 10} for top in (0, 12, 24, 36, 51)]
        self.assertEqual(cv_parser.usual_pitch([lines]), 1.2)

    def test_split_sections_ignores_long_lines_and_joins_repeats(self):
        """Usage: Check how a CV is split into sections. Input: none. Output: none."""
        text = "Header line\nSkills\nPython\nExperience in many projects using skills\nSkills:\nSQL"
        sections = split_sections(text)
        self.assertEqual(sections["skills"], "Python\nExperience in many projects using skills\nSQL")
        self.assertEqual(sections["header"], "Header line")


if __name__ == "__main__":
    unittest.main()
