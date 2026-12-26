"""Tests for the collectors: downloads, saving, board names and CV pages. Run them with
`python -m unittest tests.test_collectors`. No real website is contacted.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from collectors import ashby, cvs, lever
from collectors.common import (
    USER_AGENT, FetchError, RawStore, fetch_json, make_session, read_tokens, retry_wait, run_boards,
)
from collectors.discover_boards import extract_token


def response(status=200, body=b"{}", headers=None):
    """Usage: Make a fake web response.
    Input: status (HTTP code), body (bytes), headers.
    Output: a response.
    """
    resp = requests.Response()
    resp.status_code = status
    resp._content = body
    resp.headers.update(headers or {})
    return resp


def session_with(*items):
    """Usage: Make a fake web session.
    Input: items (responses or errors to give, in order).
    Output: a session.
    """
    session = mock.Mock()
    session.get.side_effect = list(items)
    return session


def no_sleep(_):
    """Usage: Replace the wait function, so tests are fast.
    Input: seconds (not used).
    Output: none.
    """
    pass


def read_jobs(path):
    """Usage: Read a JSONL file.
    Input: path (the file).
    Output: a list of dicts.
    """
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


class FetchJsonTests(unittest.TestCase):
    """Tests for fetch_json() and retry_wait()."""

    def test_returns_json(self):
        """Usage: Check that JSON is returned. Input: none. Output: none."""
        self.assertEqual(fetch_json(session_with(response(body=b'{"a": 1}')), "u", sleep=no_sleep), {"a": 1})

    def test_404_returns_none_without_retry(self):
        """Usage: Check that a 404 gives None at once. Input: none. Output: none."""
        session = session_with(response(404))
        self.assertIsNone(fetch_json(session, "u", sleep=no_sleep))
        self.assertEqual(session.get.call_count, 1)

    def test_retries_cut_off_json_then_succeeds(self):
        """Usage: Check that broken JSON is tried again. Input: none. Output: none."""
        session = session_with(response(body=b'[{"a": "cut'), response(body=b'[{"a": "whole"}]'))
        self.assertEqual(fetch_json(session, "u", sleep=no_sleep), [{"a": "whole"}])

    def test_retries_429_and_500_and_network_errors(self):
        """Usage: Check that temporary errors are tried again. Input: none. Output: none."""
        session = session_with(response(429), response(500), requests.ConnectionError("x"), response(body=b"[]"))
        self.assertEqual(fetch_json(session, "u", sleep=no_sleep), [])

    def test_raises_after_retries(self):
        """Usage: Check that it fails after the last retry. Input: none. Output: none."""
        session = session_with(*[response(500) for _ in range(4)])
        with self.assertRaises(FetchError):
            fetch_json(session, "u", sleep=no_sleep)

    def test_client_error_fails_immediately(self):
        """Usage: Check that a 401 is not tried again. Input: none. Output: none."""
        session = session_with(response(401))
        with self.assertRaises(FetchError):
            fetch_json(session, "u", sleep=no_sleep)
        self.assertEqual(session.get.call_count, 1)

    def test_errors_do_not_expose_secrets(self):
        """Usage: Check that errors do not show API keys. Input: none. Output: none."""
        error = requests.ConnectionError("failed: https://x?app_key=SECRET")
        session = session_with(*[error] * 4)
        with self.assertRaises(FetchError) as ctx:
            fetch_json(session, "https://x", {"app_key": "SECRET"}, sleep=no_sleep)
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_retry_after_formats(self):
        """Usage: Check the wait time for each header format. Input: none. Output: none."""
        self.assertEqual(retry_wait(response(headers={"Retry-After": "7"}), 1), 7)
        self.assertEqual(retry_wait(response(headers={"Retry-After": "99999"}), 1), 300)
        self.assertEqual(retry_wait(response(headers={"Retry-After": "soon"}), 2), 4)
        self.assertEqual(retry_wait(response(), 3), 8)
        self.assertEqual(retry_wait(response(headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}), 1), 0)


class RawStoreTests(unittest.TestCase):
    """Tests for RawStore."""

    def setUp(self):
        """Usage: Make a temporary folder before each test. Input: none. Output: none."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name  # temporary output folder

    def test_resume_drops_partial_data_and_torn_progress(self):
        """Usage: Check that half-written data is removed. Input: none. Output: none."""
        store = RawStore("s", raw_dir=self.dir)
        store.write("a", [{"id": 1}])
        store.close()
        path = Path(self.dir) / "s" / "jobs.jsonl"
        with open(path, "ab") as f:
            f.write(b'{"id": 2, "partial')
        with open(str(path) + ".progress", "a", encoding="utf-8") as f:
            f.write("b\t1")

        store = RawStore("s", raw_dir=self.dir)
        self.assertEqual(store.done, {"a": "1"})
        store.write("c", [{"id": 3}])
        store.close()
        self.assertEqual([j["id"] for j in read_jobs(path)], [1, 3])

    def test_missing_board_is_recorded_but_not_counted(self):
        """Usage: Check that a missing board adds no jobs. Input: none. Output: none."""
        store = RawStore("s", raw_dir=self.dir)
        store.write("gone", None)
        self.assertEqual(store.done["gone"], "NA")
        self.assertEqual(store.total_jobs(), 0)
        store.close()

    def test_fresh_discards_previous_output(self):
        """Usage: Check that fresh=True starts over. Input: none. Output: none."""
        store = RawStore("s", raw_dir=self.dir)
        store.write("a", [{"id": 1}])
        store.close()
        store = RawStore("s", raw_dir=self.dir, fresh=True)
        self.assertEqual(store.done, {})
        store.close()
        self.assertEqual((Path(self.dir) / "s" / "jobs.jsonl").read_bytes(), b"")

    def test_group_sets_folder_and_drops_prefix(self):
        """Usage: Check the folder name when a group is given. Input: none. Output: none."""
        store = RawStore("cv_site", raw_dir=self.dir, group="cv", filename="cvs.jsonl")
        store.write("k", [{"a": 1}])
        store.close()
        self.assertTrue((Path(self.dir) / "cv" / "site" / "cvs.jsonl").exists())
        self.assertEqual(json.loads((Path(self.dir) / "cv" / "site" / "cvs.jsonl").read_text())["_source"], "cv_site")


class RunBoardsTests(unittest.TestCase):
    """Tests for run_boards()."""

    def test_failed_board_is_retried_and_finished_boards_are_skipped(self):
        """Usage: Check what a second run collects. Input: none. Output: none."""
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def first(token):
                """Usage: Act as the download in the first run.
                Input: token (board name).
                Output: a list of jobs, None for "gone"; raises FetchError for "bad".
                """
                calls.append(token)
                if token == "bad":
                    raise FetchError("boom")
                return None if token == "gone" else [{"id": token}]

            stats = run_boards("s", ["ok", "bad", "gone"], first, raw_dir=tmp, sleep=no_sleep)
            self.assertEqual(stats, {"found": 1, "missing": 1, "failed": 1, "new_jobs": 1})

            calls.clear()
            run_boards("s", ["ok", "bad", "gone"], lambda t: calls.append(t) or [{"id": t}],
                       raw_dir=tmp, sleep=no_sleep)
            self.assertEqual(calls, ["bad"])
            jobs = read_jobs(Path(tmp) / "s" / "jobs.jsonl")
            self.assertEqual(sorted(j["id"] for j in jobs), ["bad", "ok"])
            self.assertEqual(jobs[0]["_source"], "s")
            log = read_jobs(Path(tmp) / "s" / "run_log.jsonl")
            self.assertEqual(len(log), 2)
            self.assertEqual(log[-1]["total_jobs"], 2)


    def test_crash_is_logged_as_crashed(self):
        """Usage: Check that a crash is written to the log. Input: none. Output: none."""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ZeroDivisionError):
                run_boards("s", ["a"], lambda t: 1 / 0, raw_dir=tmp, sleep=no_sleep)
            log = read_jobs(Path(tmp) / "s" / "run_log.jsonl")
            self.assertEqual(log[-1]["status"], "crashed")


class SessionTests(unittest.TestCase):
    """Tests for make_session()."""

    def test_only_requests_gzip(self):
        """Usage: Check that only gzip is asked for. Input: none. Output: none."""
        self.assertEqual(make_session().headers["Accept-Encoding"], "gzip")


class SourceTests(unittest.TestCase):
    """Tests for the Lever and Ashby collectors."""

    def test_lever_falls_back_to_eu_host(self):
        """Usage: Check that Lever also tries the EU server. Input: none. Output: none."""
        session = session_with(response(404), response(body=b'[{"id": "x"}]'))
        self.assertEqual(lever.fetch_board(session, "acme"), [{"_region": "eu", "id": "x"}])
        self.assertIn("api.eu.lever.co", session.get.call_args_list[1].args[0])

    def test_lever_missing_on_both_hosts(self):
        """Usage: Check that a missing Lever board gives None. Input: none. Output: none."""
        self.assertIsNone(lever.fetch_board(session_with(response(404), response(404)), "acme"))

    def test_ashby_encodes_token_and_requests_compensation(self):
        """Usage: Check the URL and options sent to Ashby. Input: none. Output: none."""
        session = session_with(response(body=b'{"jobs": [{"id": "x"}]}'))
        self.assertEqual(ashby.fetch_board(session, "my co"), [{"id": "x"}])
        self.assertIn("my%20co", session.get.call_args.args[0])
        self.assertEqual(session.get.call_args.kwargs["params"], {"includeCompensation": "true"})


class DiscoveryTests(unittest.TestCase):
    """Tests for extract_token()."""

    def test_lever_keeps_case(self):
        """Usage: Check that Lever names keep their case. Input: none. Output: none."""
        self.assertEqual(extract_token("https://jobs.lever.co/AcmeCo/123", "lever"), "AcmeCo")

    def test_greenhouse_and_ashby_lowercase(self):
        """Usage: Check that other names become lower case. Input: none. Output: none."""
        self.assertEqual(extract_token("https://boards.greenhouse.io/Stripe", "greenhouse"), "stripe")
        self.assertEqual(extract_token("https://jobs.ashbyhq.com/My%20Co/abc", "ashby"), "my co")

    def test_rejects_junk(self):
        """Usage: Check that URLs without a company give None. Input: none. Output: none."""
        self.assertIsNone(extract_token("https://jobs.lever.co/.well-known/x", "lever"))
        self.assertIsNone(extract_token("https://jobs.lever.co/robots", "lever"))
        self.assertIsNone(extract_token("https://jobs.lever.co/" + "a1" * 16, "lever"))
        self.assertIsNone(extract_token("https://jobs.ashbyhq.com/" + "x" * 200, "ashby"))
        self.assertIsNone(extract_token("https://jobs.ashbyhq.com/root.e1fa7176_8e27", "ashby"))
        self.assertIsNone(extract_token("https://jobs.ashbyhq.com/ads.txt", "ashby"))

    def test_keeps_company_names_with_dots(self):
        """Usage: Check that a name such as monday.com is kept. Input: none. Output: none."""
        self.assertEqual(extract_token("https://jobs.ashbyhq.com/monday.com/abc", "ashby"), "monday.com")


class CvTests(unittest.TestCase):
    """Tests for the CV collector."""

    def test_scrub_removes_contact_details(self):
        """Usage: Check that contact details are replaced. Input: none. Output: none."""
        text = cvs.scrub_pii("a.b+c@mail.co.uk (415) 555-0123 +1 415-555-0123 https://x.io/me linkedin.com/in/me")
        self.assertEqual(text, "[EMAIL] ([PHONE] [PHONE] [URL] [URL]")

    def test_scrub_keeps_dates_and_numbers(self):
        """Usage: Check that dates and numbers are kept. Input: none. Output: none."""
        for text in ("2015 - 2018", "01/2015 - 12/2018", "Grew revenue 25% to $1,200,000", "2014-2016\n2017-2019"):
            self.assertEqual(cvs.scrub_pii(text), text)

    def test_html_to_text_keeps_blocks_and_drops_scripts(self):
        """Usage: Check the text made from HTML. Input: none. Output: none."""
        raw = "<div>Skills<script>bad()</script></div><ul><li>SQL &amp; R</li></ul>"
        self.assertEqual(cvs.html_to_text(raw), "Skills\nSQL & R")

    def test_parse_enhancv(self):
        """Usage: Check that an Enhancv CV is read. Input: none. Output: none."""
        data = {"props": {"pageProps": {"data": {"resumeFold": {
            "resumeHTML": "<div>Jo</div><div>jo@x.com</div>", "skills": {"hardSkills": ["SQL"]}}}}}}
        page = f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(data)}</script>'
        rows = cvs.parse_enhancv(page, "https://enhancv.com/resume-examples/nurse/")
        self.assertEqual(rows, [{"id": "nurse", "url": "https://enhancv.com/resume-examples/nurse/",
                                 "label": "nurse", "skills": ["SQL"], "text": "Jo\n[EMAIL]"}])

    def test_parse_enhancv_without_cv_returns_nothing(self):
        """Usage: Check that a page without a CV gives nothing. Input: none. Output: none."""
        self.assertEqual(cvs.parse_enhancv("<html></html>", "https://x/y"), [])
        empty = '<script id="__NEXT_DATA__">{"props":{"pageProps":{"data":{"resumeFold":null}}}}</script>'
        self.assertEqual(cvs.parse_enhancv(empty, "https://x/y"), [])

    def test_parse_hireitpeople_ignores_page_chrome(self):
        """Usage: Check that only the CV part of the page is read. Input: none. Output: none."""
        page = ('<a>support@site.com</a><div class="single-post-body"><p>SUMMARY</p><p>4 years</p></div>'
                '<div id="userRating" class="x">Rate</div><footer>(800) 693-8939</footer>')
        url = "https://www.hireitpeople.com/resume-database/66-business-analyst-resumes/123-ba-resume"
        rows = cvs.parse_hireitpeople(page, url)
        self.assertEqual(rows[0]["text"], "SUMMARY\n4 years")
        self.assertEqual(rows[0]["id"], "123")
        self.assertEqual(rows[0]["label"], "66-business-analyst-resumes")

    def test_raw_records_keep_page_unchanged(self):
        """Usage: Check that the saved page is not changed. Input: none. Output: none."""
        page = '<a>me@x.com</a><div class="single-post-body">SUMMARY</div><div id="userRating"></div>'
        url = "https://www.hireitpeople.com/resume-database/66-ba/1-y"
        self.assertEqual(cvs.raw_records(page, url, cvs.parse_hireitpeople), [{"url": url, "raw_html": page}])
        self.assertEqual(cvs.raw_records("<html></html>", url, cvs.parse_hireitpeople), [])

    def test_low_yield_fails_loudly(self):
        """Usage: Check that too few CVs stop the run. Input: none. Output: none."""
        with self.assertRaises(SystemExit):
            cvs.check_yield({"found": 50, "new_jobs": 0})
        cvs.check_yield({"found": 50, "new_jobs": 50})
        cvs.check_yield({"found": 0, "new_jobs": 0})

    def test_robots_rules_block_and_set_delay(self):
        """Usage: Check that robots.txt is followed. Input: none. Output: none."""
        session = session_with(response(body=b"User-agent: *\nCrawl-delay: 10\nDisallow: /private/\n"))
        robots = cvs.load_robots(session, "https://x/robots.txt")
        self.assertFalse(robots.can_fetch(USER_AGENT, "https://x/private/a"))
        self.assertTrue(robots.can_fetch(USER_AGENT, "https://x/a"))
        self.assertEqual(robots.crawl_delay(USER_AGENT), 10)


class ReadTokensTests(unittest.TestCase):
    """Tests for read_tokens()."""

    def test_keeps_case_and_skips_comments_and_duplicates(self):
        """Usage: Check the names read from a file. Input: none. Output: none."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.txt"
            path.write_text("# header\nAcme\nacme  # note\n\nAcme\n", encoding="utf-8")
            self.assertEqual(read_tokens(path), ["Acme", "acme"])


if __name__ == "__main__":
    unittest.main()
