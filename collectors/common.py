"""Shared code for the collectors: download with retries, save raw rows, and log each run. Finished
boards are recorded in a progress file, so a stopped run can continue later.
"""
import json
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

USER_AGENT = "job-recommender-research/0.1"  # name sent to websites with each request
RAW_DIR = Path("data/raw")  # folder for all raw data
MAX_RETRY_WAIT = 300  # longest wait before a retry, in seconds


class FetchError(RuntimeError):
    """Error raised when a request fails after all retries."""


def utc_now():
    """Usage: Get the current time.
    Input: none.
    Output: UTC time as ISO text.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_session():
    """Usage: Create the web session used for all requests.
    Input: none.
    Output: a requests session.
    """
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    # Brotli decoding can fail on large responses (seen with Ashby), so only ask for gzip.
    session.headers["Accept-Encoding"] = "gzip"
    return session


def retry_wait(resp, attempt):
    """Usage: Decide how long to wait before a retry.
    Input: resp (the failed response), attempt (attempt number).
    Output: seconds to wait.
    """
    default = 2 ** attempt
    value = resp.headers.get("Retry-After")
    if not value:
        return default
    try:
        wait = float(value)
    except ValueError:
        try:
            wait = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return default
    return min(max(wait, 0), MAX_RETRY_WAIT)


def fetch_json(session, url, params=None, retries=4, timeout=60, sleep=time.sleep):
    """Usage: Download JSON.
    Input: session, url, params (query values), retries, timeout (seconds), sleep (wait function).
    Output: the parsed JSON, or None on a 404.
    """
    return _fetch(session, url, params, retries, timeout, sleep, lambda resp: resp.json())


def fetch_text(session, url, retries=4, timeout=60, sleep=time.sleep):
    """Usage: Download a page as text.
    Input: session, url, retries, timeout (seconds), sleep (wait function).
    Output: the text, or None on a 404.
    """
    return _fetch(session, url, None, retries, timeout, sleep, lambda resp: resp.text)


def _fetch(session, url, params, retries, timeout, sleep, decode):
    """Usage: Download a URL and retry on temporary errors. Error messages leave out the URL, since
    it can hold an API key.
    Input: same as fetch_json, plus decode (function that reads the response).
    Output: the decoded response, or None on a 404; raises FetchError if it fails.
    """
    last_error = "no attempts made"
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_error = f"network error ({type(exc).__name__})"
            sleep(2 ** attempt)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            sleep(retry_wait(resp, attempt))
            continue
        if resp.status_code >= 400:
            raise FetchError(f"HTTP {resp.status_code}")
        try:
            return decode(resp)
        except ValueError:
            last_error = "invalid response body"
            sleep(2 ** attempt)
    raise FetchError(f"{last_error} after {retries} attempts")


def read_tokens(path):
    """Usage: Read board names from a text file, without comments and repeats.
    Input: path (the text file).
    Output: a list of names.
    """
    tokens = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            tokens.append(line)
    return list(dict.fromkeys(tokens))


class RawStore:
    """Saves raw rows to a file and remembers which boards are finished."""

    def __init__(self, source, raw_dir=RAW_DIR, fresh=False, filename="jobs.jsonl", group=None):
        """Usage: Open the output files and remove half-written data.
        Input: source (name), raw_dir (base folder), fresh (True = start over), filename (output
        file), group ("jobs" or "cv" subfolder).
        Output: none.
        """
        self.source = source  # source name, added to every row
        name = source.removeprefix(f"{group}_") if group else source
        self.dir = Path(raw_dir) / group / name if group else Path(raw_dir) / source  # output folder of this source
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename  # file with the raw rows
        self.progress_path = self.dir / f"{filename}.progress"  # file listing the finished boards
        self.log_path = self.dir / "run_log.jsonl"  # file with one line per run
        if fresh:
            self.path.write_bytes(b"")
            self.progress_path.write_text("", encoding="utf-8")
        self.done, offset = self._load_progress()  # finished board -> job count, used to skip it
        self.path.touch()
        with open(self.path, "r+b") as f:
            f.truncate(offset)  # drop anything written after the last finished key
        self._data = open(self.path, "ab")  # open raw file, for adding rows
        self._progress = open(self.progress_path, "a", encoding="utf-8")  # open progress file, for adding boards

    def _load_progress(self):
        """Usage: Read the progress file.
        Input: none.
        Output: (finished boards as a dict, end position of the last finished board).
        """
        done, offset = {}, 0
        if self.progress_path.exists():
            for line in self.progress_path.read_text(encoding="utf-8").splitlines():
                parts = line.split("\t")
                if len(parts) == 3 and parts[2].isdigit():  # ignore a torn final line
                    done[parts[0]] = parts[1]
                    offset = int(parts[2])
        return done, offset

    def total_jobs(self):
        """Usage: Count all saved jobs.
        Input: none.
        Output: the number of jobs.
        """
        return sum(int(n) for n in self.done.values() if n.isdigit())

    def write(self, key, jobs):
        """Usage: Save the jobs of one board, then mark it as finished.
        Input: key (board name), jobs (list of dicts, None = board not found).
        Output: none.
        """
        scraped_at = utc_now()
        lines = [
            json.dumps({"_source": self.source, "_key": key, "_scraped_at": scraped_at, **job},
                       ensure_ascii=False) + "\n"
            for job in jobs or []
        ]
        self._data.write("".join(lines).encode("utf-8"))
        self._data.flush()
        count = "NA" if jobs is None else len(lines)
        self._progress.write(f"{key}\t{count}\t{self._data.tell()}\n")
        self._progress.flush()
        self.done[key] = str(count)

    def log_run(self, **summary):
        """Usage: Add one line to the run log.
        Input: summary (values to log).
        Output: none.
        """
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    def close(self):
        """Usage: Close the open files. Input: none. Output: none."""
        self._data.close()
        self._progress.close()


def run_boards(source, tokens, fetch_board, delay=1.0, raw_dir=RAW_DIR, fresh=False,
               sleep=time.sleep, filename="jobs.jsonl", group=None):
    """Usage: Collect every board once and skip finished ones. A failed board is tried again in the
    next run.
    Input: source (name), tokens (board names), fetch_board (function that returns a list of jobs or
    None), delay (seconds between boards), sleep (wait function), and the RawStore options.
    Output: a dict with found, missing, failed and new_jobs.
    """
    store = RawStore(source, raw_dir=raw_dir, fresh=fresh, filename=filename, group=group)
    started = utc_now()
    todo = [t for t in tokens if t not in store.done]
    if store.done:
        print(f"Resuming: {len(store.done)} boards already finished.", file=sys.stderr)
    stats = {"found": 0, "missing": 0, "failed": 0, "new_jobs": 0}
    failed = []
    status = "finished"
    try:
        for i, token in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {token}", end="", file=sys.stderr, flush=True)
            try:
                jobs = fetch_board(token)
            except FetchError as exc:
                stats["failed"] += 1
                failed.append(token)
                print(f"  FAILED: {exc}", file=sys.stderr)
            else:
                store.write(token, jobs)
                if jobs is None:
                    stats["missing"] += 1
                    print("  not found", file=sys.stderr)
                else:
                    stats["found"] += 1
                    stats["new_jobs"] += len(jobs)
                    print(f"  {len(jobs)} jobs", file=sys.stderr)
            if i < len(todo):
                sleep(delay)
    except KeyboardInterrupt:
        status = "interrupted"
        print("\nInterrupted. Rerun the same command to resume.", file=sys.stderr)
    except Exception:
        status = "crashed"
        raise
    finally:
        total = store.total_jobs()
        store.log_run(source=source, started=started, ended=utc_now(), status=status,
                      boards_requested=len(tokens), boards_attempted_this_run=len(todo),
                      total_jobs=total, failed_tokens=failed[:100], **stats)
        store.close()
    print(f"\n{source}: {total} jobs in total; this run: {stats}", file=sys.stderr)
    return stats
