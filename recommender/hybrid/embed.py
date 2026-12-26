#!/usr/bin/env python3
"""Turn jobs and CVs into vectors with the pretrained models MiniLM and JobBERT-v2.
Run `python -m recommender.hybrid.embed cache` once to prepare the job texts, then `python -m
recommender.hybrid.embed encode minilm jobbert`. The vectors are saved in data/models/emb/, and the
other functions here are shared by finetune.py and fuse.py.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.hybrid.data import MODELS, descriptions, job_descriptions, load_cvs, load_jobs
from recommender.hybrid.evaluate import bootstrap
from recommender.hybrid.text import clean_cv, strip_boilerplate

EMB = MODELS / "emb"  # folder of the saved vectors
COMPARE = MODELS / "compare"  # folder of the results compared by compare.py
MEASURES = ["family_p10", "role_p10", "ndcg10", "mrr", "level_match", "skill_cover"]  # measures of the evaluation
# Batch sizes were tuned on the RTX 2050 (4 GB) in fp16.
SPECS = {  # model -> its name on Hugging Face, longest input in tokens, and batch size
    "minilm": {"id": "sentence-transformers/all-MiniLM-L6-v2", "max_len": 256, "batch": 256},
    "jobbert": {"id": "TechWolf/JobBERT-v2", "max_len": 64, "batch": 512},
}
# The input format, fixed on development CVs (see "format" above): jobs as title + description, the CV truncated
# at the max length, the model's query instruction before the CV (all-MiniLM-L6-v2 has none).
JOB_INPUT = 'title + "\\n" + strip_boilerplate(description)'  # description of the job text, saved with the vectors
# description of the CV text, saved with the vectors
CV_INPUT = "clean_cv(text_title_hidden), truncated at the max length"
QUERY_PROMPT = ""  # text put before each CV; MiniLM needs none
FIRST_STAGE = "minilm"  # the zero-shot model whose best jobs make a CV's JobBERT vector
PRF_DOCS = 20           # first-stage jobs whose titles make a CV's JobBERT vector (as the final model's `title`)
CHARS_PER_TOKEN = 10    # job texts are cut at max_len * 10 characters before tokenising (tokens average ~4-5)
CV_CHARS = 5120         # CVs are cut here before tokenising, far beyond 256 tokens
CV_BATCH = 64  # CVs encoded at once
TEXT_CACHE = EMB / "cache" / "job_text.parquet"  # file of the prepared job texts
TEXT_CACHE_CHARS = 512 * CHARS_PER_TOKEN  # longest job text in the file, in characters
JOB_CHUNK = 16384       # jobs encoded per call; sentence-transformers sorts each call by length
SCORE_BATCH = 128       # CVs scored against all jobs at once
STARTED = time.time()  # start time, used by log()
LOG_FILE = None  # file that log() also writes to, None for screen only


def log(msg):
    """Usage: Print a message with the time since the start.
    Input: msg.
    Output: none.
    """
    line = f"[{(time.time() - STARTED) / 60:5.1f} min] {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# Encoding.

def load_encoder(model, max_len):
    """Usage: Load a language model, on the graphics card if there is one.
    Input: model (name or folder), max_len (longest input in tokens).
    Output: the model.
    """
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(model, device=device)
    if device == "cuda":
        enc.half()
    enc.max_seq_length = max_len
    return enc


def dimension(enc):
    """Usage: Get the length of the vectors of a model.
    Input: enc (model).
    Output: the length.
    """
    get = getattr(enc, "get_embedding_dimension", None) or enc.get_sentence_embedding_dimension
    return get()


def revision(model_id):
    """Usage: Find which version of a model was downloaded.
    Input: model_id.
    Output: the version, or "" if unknown.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        ref = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
        return ref.read_text().strip()
    except OSError:
        return ""


def encode(enc, texts, batch, prompt=""):
    """Usage: Turn texts into vectors of length 1. A second thread prepares the next texts while the
    graphics card works, and a batch that does not fit in memory is split.
    Input: enc (model), texts, batch (texts at once), prompt (text put before each one).
    Output: an array with one row per text.
    """
    import queue
    import threading

    import torch
    order = np.argsort([-len(t) for t in texts], kind="stable")
    tokenize = getattr(enc, "preprocess", None) or enc.tokenize
    ready = queue.Queue(maxsize=4)

    def produce():
        """Usage: Prepare the batches in a second thread.
        Input: none.
        Output: none (batches go to the queue).
        """
        try:
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                ready.put((idx, tokenize([prompt + texts[i] for i in idx])))
        except Exception as e:  # noqa: BLE001 - handed to the main thread
            ready.put(e)
        ready.put(None)

    def forward(features):
        """Usage: Run the model on one batch, in halves if memory runs out.
        Input: features (prepared batch).
        Output: the vectors.
        """
        try:
            return enc.forward(features)["sentence_embedding"].float().cpu().numpy()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            n = len(features["input_ids"])
            if n == 1:
                raise
            halves = [{k: v[a:b] if torch.is_tensor(v) else v for k, v in features.items()}
                      for a, b in ((0, n // 2), (n // 2, n))]
            return np.vstack([forward(h) for h in halves])

    threading.Thread(target=produce, daemon=True).start()
    out = np.zeros((len(texts), dimension(enc)), np.float32)
    with torch.inference_mode():
        while (item := ready.get()) is not None:
            if isinstance(item, Exception):
                raise item
            idx, features = item
            features = {k: v.to(enc.device) if torch.is_tensor(v) else v for k, v in features.items()}
            out[idx] = forward(features)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)


def job_text(title, description, max_chars):
    """Usage: Make the input text of a job: title, then the description without standard lines.
    Input: title, description, max_chars.
    Output: the text.
    """
    return (title + "\n" + strip_boilerplate(description))[:max_chars]


def _strip_batch(pairs):
    """Usage: Run job_text() on many jobs.
    Input: pairs (title and description).
    Output: a list of texts.
    """
    return [job_text(t, d, TEXT_CACHE_CHARS) for t, d in pairs]


def build_text_cache(jobs, workers=4, batch=4000):
    """Usage: Prepare the text of every job and save it. This is slow (about 5 ms per job), so it is
    done once, in several processes.
    Input: jobs, workers (processes), batch (jobs per task).
    Output: none.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from concurrent.futures import ProcessPoolExecutor
    TEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    titles = jobs.title.tolist()

    def pairs():
        """Usage: Group the jobs into tasks.
        Input: none.
        Output: yields lists of (title, description).
        """
        chunk = []
        for i, d in enumerate(descriptions()):
            chunk.append((titles[i], d))
            if len(chunk) == batch:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    start = time.time()
    tmp = TEXT_CACHE.with_suffix(".tmp")
    with pq.ParquetWriter(tmp, pa.schema([("job_id", pa.string()), ("text", pa.string())])) as out, \
            ProcessPoolExecutor(workers) as pool:
        done, pending = 0, []

        def write(texts):
            """Usage: Save the texts of one task.
            Input: texts.
            Output: none.
            """
            nonlocal done
            ids = jobs.job_id.iloc[done:done + len(texts)].astype(str).tolist()
            out.write_table(pa.table({"job_id": ids, "text": texts}))
            done += len(texts)
            if done % 40000 == 0:
                log(f"  job text cache: {done:,} jobs")

        for chunk in pairs():  # at most 2 batches per worker in flight, so memory stays small
            pending.append(pool.submit(_strip_batch, chunk))
            if len(pending) >= 2 * workers:
                write(pending.pop(0).result())
        for f in pending:
            write(f.result())
    tmp.replace(TEXT_CACHE)
    log(f"job text cache written in {(time.time() - start) / 60:.1f} min")


def cached_texts(jobs, max_chars):
    """Usage: Read the prepared job texts, and prepare them first if needed.
    Input: jobs, max_chars (cut texts here).
    Output: yields one text per job, in table order.
    """
    import pyarrow.parquet as pq
    assert max_chars <= TEXT_CACHE_CHARS
    if not TEXT_CACHE.exists():
        build_text_cache(jobs)
    done = 0
    for b in pq.ParquetFile(TEXT_CACHE).iter_batches(batch_size=20000, columns=["job_id", "text"]):
        ids = b.column(0).to_pylist()
        assert ids == jobs.job_id.iloc[done:done + len(ids)].astype(str).tolist(), "job text cache out of order"
        done += len(ids)
        yield from (t[:max_chars] for t in b.column(1).to_pylist())
    assert done == len(jobs)


def encode_jobs(enc, name, jobs, batch, titles_only=False):
    """Usage: Turn all jobs into vectors.
    Input: enc (model), name (for the log), jobs, batch, titles_only (True to use only the title).
    Output: (array with one row per job, seconds used).
    """
    max_chars = enc.max_seq_length * CHARS_PER_TOKEN
    texts = (t[:max_chars] for t in jobs.title) if titles_only else cached_texts(jobs, max_chars)
    out = np.zeros((len(jobs), dimension(enc)), np.float16)
    start, chunk, done = time.time(), [], 0
    for text in texts:
        chunk.append(text)
        if len(chunk) == JOB_CHUNK:
            out[done:done + len(chunk)] = encode(enc, chunk, batch)
            done += len(chunk)
            chunk = []
            rate = done / (time.time() - start)
            log(f"  {name}: {done:,} jobs, {rate:.0f}/s, about {(len(jobs) - done) / rate / 60:.1f} min left")
    if chunk:
        out[done:done + len(chunk)] = encode(enc, chunk, batch)
    return out, time.time() - start


def encode_cvs(enc, texts):
    """Usage: Turn CVs into vectors.
    Input: enc (model), texts.
    Output: an array with one row per CV.
    """
    return encode(enc, [clean_cv(t)[:CV_CHARS] for t in texts], CV_BATCH, QUERY_PROMPT)


def save(name, jobs_emb, cvs_emb, cv_ids, job_ids, meta):
    """Usage: Save the vectors of a model.
    Input: name (folder), jobs_emb and cvs_emb (vectors, None to skip), cv_ids, job_ids, meta (facts
    about the model).
    Output: none.
    """
    folder = EMB / name
    folder.mkdir(parents=True, exist_ok=True)
    if jobs_emb is not None:
        assert len(jobs_emb) == len(job_ids)
        np.save(folder / "jobs.npy", jobs_emb.astype(np.float16))
        (folder / "job_ids.json").write_text(json.dumps(list(map(str, job_ids))), encoding="utf-8")
    if cvs_emb is not None:
        assert len(cvs_emb) == len(cv_ids)
        np.save(folder / "cvs.npy", cvs_emb.astype(np.float16))
        (folder / "cv_ids.json").write_text(json.dumps(list(map(str, cv_ids))), encoding="utf-8")
    old = json.loads((folder / "meta.json").read_text(encoding="utf-8")) if (folder / "meta.json").exists() else {}
    (folder / "meta.json").write_text(json.dumps(old | meta, indent=1), encoding="utf-8")


def load(name, jobs=None):
    """Usage: Read the vectors of a model.
    Input: name (folder), jobs (used to check the order, None to skip).
    Output: (job vectors, CV vectors, CV ids, facts about the model).
    """
    folder = EMB / name
    J = np.load(folder / "jobs.npy")
    if jobs is not None:
        ids = json.loads((folder / "job_ids.json").read_text(encoding="utf-8"))
        assert len(J) == len(jobs) and ids == jobs.job_id.astype(str).tolist(), f"{name}: job order differs"
    C = np.load(folder / "cvs.npy") if (folder / "cvs.npy").exists() else None
    ids = json.loads((folder / "cv_ids.json").read_text(encoding="utf-8")) if (folder / "cv_ids.json").exists() else None
    return J, C, ids, json.loads((folder / "meta.json").read_text(encoding="utf-8"))


def library_versions():
    """Usage: List the versions of Python, the libraries and the graphics card.
    Input: none.
    Output: a dict.
    """
    import sentence_transformers
    import torch
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "dtype": "float16"}


# Scoring.

class Scorer:
    """Compares CV vectors with all job vectors, on the graphics card if there is one."""

    def __init__(self, J):
        """Usage: Load the job vectors.
        Input: J (job vectors).
        Output: none.
        """
        import torch
        self.torch = torch  # the torch library, imported only when needed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"  # "cuda" for the graphics card, else "cpu"
        self.J = torch.from_numpy(np.ascontiguousarray(J)).to(self.device, torch.float32)  # job vectors on that device

    def batches(self, Q, batch=SCORE_BATCH):
        """Usage: Score all jobs for each CV.
        Input: Q (CV vectors), batch (CVs at once).
        Output: yields (first row number, scores).
        """
        for s in range(0, len(Q), batch):
            q = self.torch.from_numpy(np.ascontiguousarray(Q[s:s + batch], dtype=np.float32)).to(self.device)
            yield s, (q @ self.J.T).cpu().numpy()

    def top(self, Q, k):
        """Usage: Find the best jobs of each CV, without a company limit.
        Input: Q (CV vectors), k (number of jobs).
        Output: an array of job rows, best first.
        """
        out = []
        for _, scores in self.batches(Q):
            part = np.argpartition(-scores, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1, kind="stable")
            out.append(np.take_along_axis(part, order, 1))
        return np.vstack(out)

    def free(self):
        """Usage: Free the memory of the graphics card. Input: none. Output: none."""
        del self.J
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def job_keys(jobs):
    """Usage: Number the companies, and the pairs of company and title.
    Input: jobs.
    Output: (company numbers, pair numbers), as in recommender.py.
    """
    companies = pd.factorize(jobs.company_key)[0]
    postings = pd.factorize(jobs.company_key + "|" + jobs.title.str.lower().str.strip())[0]
    return companies, postings


def objective(s):
    """Usage: Compute the value used to choose settings: family P@10 + role P@10 + a quarter of the
    level match.
    Input: s (dict of measures).
    Output: the value.
    """
    return s["family_p10"] + s["role_p10"] + 0.25 * s["level_match"]


def quick(judge, recs, facts):
    """Usage: Compute the mean of every measure except skill cover, which needs the descriptions.
    Input: judge, recs (jobs per CV), facts (from prepare_details).
    Output: a dict of measure -> mean.
    """
    d = judge.details(recs, facts)
    return {m: round(float(np.nanmean(d[m])), 4) for m in MEASURES if m != "skill_cover"}


def full_measures(judge, recs_by_name, facts):
    """Usage: Compute every measure for some systems, reading the descriptions once.
    Input: judge, recs_by_name (system -> jobs per CV), facts.
    Output: system -> values per CV.
    """
    wanted = np.unique(np.concatenate([np.concatenate(r) for r in recs_by_name.values()]))
    text = job_descriptions(wanted)
    return {n: judge.details(r, facts, text) for n, r in recs_by_name.items()}


def summarize(judge, recs, details):
    """Usage: Compute means with 95% intervals.
    Input: judge, recs (jobs per CV), details (values per CV).
    Output: a dict of measure -> result.
    """
    return {m: bootstrap(details[m]) for m in MEASURES} | judge.coverage(recs)


def by_site(details, sites):
    """Usage: Compute family and role P@10 for each CV website.
    Input: details (values per CV), sites (website of each CV).
    Output: a dict of website -> results.
    """
    return {s: {m: bootstrap(details[m][sites == s]) for m in ("family_p10", "role_p10")}
            for s in np.unique(sites)}


def save_compare(name, recs, details, cv_ids, folder=COMPARE):
    """Usage: Save the jobs and measures of a system for compare.py.
    Input: name, recs, details, cv_ids, folder.
    Output: none.
    """
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{name}.npz", recs=np.array(recs, dtype=np.int64), cv_id=np.array(cv_ids, dtype=str),
             **{m: details[m] for m in MEASURES})


def rows_of(ids, wanted):
    """Usage: Find the row numbers of some ids.
    Input: ids (all ids), wanted.
    Output: an array of row numbers.
    """
    index = {c: i for i, c in enumerate(ids)}
    return np.array([index[c] for c in wanted])


def title_channel(J_title, first_top):
    """Usage: Make the JobBERT vector of each CV: the mean title vector of its best jobs.
    Input: J_title (title vectors), first_top (best jobs of each CV).
    Output: an array with one row per CV.
    """
    out = np.zeros((len(first_top), J_title.shape[1]), np.float32)
    for s in range(0, len(first_top), 256):
        rows = first_top[s:s + 256]
        out[s:s + 256] = J_title[rows.ravel()].astype(np.float32).reshape(len(rows), rows.shape[1], -1).mean(axis=1)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)


def jobbert_cvs(jobs):
    """Usage: Make the JobBERT vectors of all CVs from their 20 best jobs under MiniLM.
    Input: jobs.
    Output: (array with one row per CV, CV ids).
    """
    J_title = load("jobbert", jobs)[0]
    J, C, ids, _ = load(FIRST_STAGE, jobs)
    scorer = Scorer(J)
    top = scorer.top(C.astype(np.float32), PRF_DOCS)
    scorer.free()
    return title_channel(J_title, top), ids


# Commands.

def cmd_encode(args):
    """Usage: Encode the jobs and CVs with the chosen models. Saved job vectors are kept unless
    --force is given.
    Input: args (command line).
    Output: none.
    """
    jobs = load_jobs(["job_id", "title"])
    cvs = load_cvs()
    for name in args.names:
        spec = SPECS[name]
        titles_only = name == "jobbert"
        if titles_only and not (EMB / FIRST_STAGE / "cvs.npy").exists():
            sys.exit(f"jobbert: the CV side needs {FIRST_STAGE} first (python -m recommender.hybrid.embed encode {FIRST_STAGE})")
        enc = load_encoder(spec["id"], spec["max_len"])
        meta = {"model_id": spec["id"], "revision": revision(spec["id"]), "max_length": spec["max_len"],
                "dim": dimension(enc), "query_prompt": QUERY_PROMPT, "passage_prompt": "",
                "pooling_and_norm": "the model's own sentence-transformers modules, then L2 normalisation",
                "job_input": "title only" if titles_only else f"{JOB_INPUT}, cut at {spec['max_len']} tokens",
                "cv_input": (f"mean of the JobBERT title vectors of the CV's {PRF_DOCS} best jobs by a first-stage "
                             "dense model (see first_stage)") if titles_only else CV_INPUT,
                "versions": library_versions()}
        J = None
        if (EMB / name / "jobs.npy").exists() and not args.force:
            log(f"{name}: jobs.npy exists, kept (use --force to re-encode)")
        else:
            log(f"{name}: encoding {len(jobs):,} jobs")
            J, seconds = encode_jobs(enc, name, jobs, spec["batch"], titles_only)
            meta |= {"encode_seconds_jobs": round(seconds), "jobs_per_second": round(len(jobs) / seconds, 1)}
            log(f"{name}: jobs done in {seconds / 60:.1f} min ({len(jobs) / seconds:.0f}/s)")
        C, ids = None, cvs.cv_id
        if not titles_only:
            t = time.time()
            C = encode_cvs(enc, cvs.text_title_hidden.tolist())
            meta |= {"encode_seconds_cvs": round(time.time() - t, 1)}
            log(f"{name}: {len(cvs):,} CVs in {time.time() - t:.0f} s")
        del enc
        import torch
        torch.cuda.empty_cache()
        save(name, J, C, ids, jobs.job_id, meta)
        if titles_only:
            C, ids = jobbert_cvs(jobs)
            save(name, None, C, ids, jobs.job_id, {"first_stage": FIRST_STAGE, "first_stage_docs": PRF_DOCS})
            log(f"jobbert: CV side from the {PRF_DOCS} best {FIRST_STAGE} jobs of {len(ids):,} CVs")


def main():
    """Usage: Run the command given on the command line. Input: none. Output: none."""
    global LOG_FILE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("encode")
    p.add_argument("names", nargs="+", choices=list(SPECS))
    p.add_argument("--force", action="store_true")
    sub.add_parser("cache")
    args = parser.parse_args()
    EMB.mkdir(parents=True, exist_ok=True)
    LOG_FILE = EMB / "embed.log"
    log(f"python -m recommender.hybrid.embed {' '.join(sys.argv[1:])}")
    if args.cmd == "cache":
        build_text_cache(load_jobs(["job_id", "title"]))
    else:
        cmd_encode(args)
    log("done")


if __name__ == "__main__":
    main()
