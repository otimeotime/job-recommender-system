#!/usr/bin/env python3
"""Sentence encoders for the hybrid (fuse.py): job texts, job and CV vectors, the JobBERT-v2 title channel.

Each model embeds every job and every CV; a job's score for a CV is the cosine of the two vectors.

  job text   JOB_INPUT: title + "\\n" + description without boilerplate lines (text.strip_boilerplate),
             cut at the model's max length. JobBERT-v2 reads the title only (it is a job-title model)
  CV text    CV_INPUT: clean_cv(text_title_hidden), truncated at the max length; the CV's own title is never read
  format     fixed on development CVs (the comparison is kept in data/models/emb/setup.json): title + description
             beat the title alone for jobs, and a truncated CV beat the mean of its max-length chunks. The model's
             query instruction goes before the CV; all-MiniLM-L6-v2 has none, so the CV goes in as it is
  minilm     zero-shot all-MiniLM-L6-v2, used only as the first stage of the JobBERT channel. The hybrid's dense
             part is MiniLM fine-tuned by finetune.py, which encodes with the functions here
  jobbert    a title channel: JobBERT-v2 embeds all 203,298 job titles; a CV is the mean JobBERT vector of the
             titles of its 20 best jobs by the zero-shot MiniLM cosine (a semantic version of the final model's
             `title` part, which does the same with TF-IDF title vectors)

Writes data/models/emb/<name>/jobs.npy      float16, L2-normalised, jobs.parquet row order (checked by job_id)
                              cvs.npy       float16, L2-normalised, every CV in cvs.parquet order
                              cv_ids.json   the CV of each row of cvs.npy; job_ids.json the job of each row
                              meta.json     model id and revision, max length, input format, prompts, times
       data/models/emb/cache/job_text.parquet  the job input texts, shared by every model
       data/models/emb/embed.log

    python -m recommender.hybrid.embed cache  # job texts without boilerplate, once (about 5 min)
    python -m recommender.hybrid.embed encode minilm jobbert  # MiniLM: jobs and CVs (6 min); JobBERT: titles, then CVs (2 min)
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

EMB = MODELS / "emb"
COMPARE = MODELS / "compare"
MEASURES = ["family_p10", "role_p10", "ndcg10", "mrr", "level_match", "skill_cover"]
# Batch sizes were tuned on the RTX 2050 (4 GB) in fp16.
SPECS = {
    "minilm": {"id": "sentence-transformers/all-MiniLM-L6-v2", "max_len": 256, "batch": 256},
    "jobbert": {"id": "TechWolf/JobBERT-v2", "max_len": 64, "batch": 512},
}
# The input format, fixed on development CVs (see "format" above): jobs as title + description, the CV truncated
# at the max length, the model's query instruction before the CV (all-MiniLM-L6-v2 has none).
JOB_INPUT = 'title + "\\n" + strip_boilerplate(description)'
CV_INPUT = "clean_cv(text_title_hidden), truncated at the max length"
QUERY_PROMPT = ""
FIRST_STAGE = "minilm"  # the zero-shot model whose best jobs make a CV's JobBERT vector
PRF_DOCS = 20           # first-stage jobs whose titles make a CV's JobBERT vector (as the final model's `title`)
CHARS_PER_TOKEN = 10    # job texts are cut at max_len * 10 characters before tokenising (tokens average ~4-5)
CV_CHARS = 5120         # CVs are cut here before tokenising, far beyond 256 tokens
CV_BATCH = 64
TEXT_CACHE = EMB / "cache" / "job_text.parquet"
TEXT_CACHE_CHARS = 512 * CHARS_PER_TOKEN
JOB_CHUNK = 16384       # jobs encoded per call; sentence-transformers sorts each call by length
SCORE_BATCH = 128       # CVs scored against all jobs at once
STARTED = time.time()
LOG_FILE = None


def log(msg):
    line = f"[{(time.time() - STARTED) / 60:5.1f} min] {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# Encoding.

def load_encoder(model, max_len):
    """A sentence-transformers model (hub id or local folder), in fp16 on the GPU when there is one."""
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(model, device=device)
    if device == "cuda":
        enc.half()
    enc.max_seq_length = max_len
    return enc


def dimension(enc):
    get = getattr(enc, "get_embedding_dimension", None) or enc.get_sentence_embedding_dimension
    return get()


def revision(model_id):
    """The commit of the cached model (from the Hugging Face cache's refs/main), or "" if unknown."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        ref = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
        return ref.read_text().strip()
    except OSError:
        return ""


def encode(enc, texts, batch, prompt=""):
    """L2-normalised float32 embeddings, the same as enc.encode(texts, prompt=prompt) but faster: texts are
    sorted by length (longest first), and a second thread tokenises the next batches while the GPU runs the
    current one (tokenising alone takes about as long as the GPU). A batch that runs out of GPU memory is
    split in two."""
    import queue
    import threading

    import torch
    order = np.argsort([-len(t) for t in texts], kind="stable")
    tokenize = getattr(enc, "preprocess", None) or enc.tokenize
    ready = queue.Queue(maxsize=4)

    def produce():
        try:
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                ready.put((idx, tokenize([prompt + texts[i] for i in idx])))
        except Exception as e:  # noqa: BLE001 - handed to the main thread
            ready.put(e)
        ready.put(None)

    def forward(features):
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
    return (title + "\n" + strip_boilerplate(description))[:max_chars]


def _strip_batch(pairs):
    return [job_text(t, d, TEXT_CACHE_CHARS) for t, d in pairs]


def build_text_cache(jobs, workers=4, batch=4000):
    """title + "\\n" + strip_boilerplate(description), cut at TEXT_CACHE_CHARS, for every job, saved once.
    Removing boilerplate takes about 5 ms a job (16 minutes for all of them in one process), so it is done
    once, in a few processes, and shared by every model. Same text as job_text(), only cut longer."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from concurrent.futures import ProcessPoolExecutor
    TEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    titles = jobs.title.tolist()

    def pairs():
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
    """Job input texts (title + description without boilerplate) from the cache, in table order."""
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
    """Every job's embedding (float16, jobs.parquet order) and the encode time in seconds. The text (JOB_INPUT,
    or the title alone) is cut at max length x CHARS_PER_TOKEN characters before tokenising."""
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
    """CV embeddings (float32) of CV_INPUT, with the query prompt."""
    return encode(enc, [clean_cv(t)[:CV_CHARS] for t in texts], CV_BATCH, QUERY_PROMPT)


def save(name, jobs_emb, cvs_emb, cv_ids, job_ids, meta):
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
    """(job matrix, CV matrix, cv_ids, meta) of a saved model; with `jobs`, the job order is checked."""
    folder = EMB / name
    J = np.load(folder / "jobs.npy")
    if jobs is not None:
        ids = json.loads((folder / "job_ids.json").read_text(encoding="utf-8"))
        assert len(J) == len(jobs) and ids == jobs.job_id.astype(str).tolist(), f"{name}: job order differs"
    C = np.load(folder / "cvs.npy") if (folder / "cvs.npy").exists() else None
    ids = json.loads((folder / "cv_ids.json").read_text(encoding="utf-8")) if (folder / "cv_ids.json").exists() else None
    return J, C, ids, json.loads((folder / "meta.json").read_text(encoding="utf-8"))


def library_versions():
    import sentence_transformers
    import torch
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "dtype": "float16"}


# Scoring.

class Scorer:
    """Cosine of CV vectors against all job vectors, on the GPU when there is one."""

    def __init__(self, J):
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.J = torch.from_numpy(np.ascontiguousarray(J)).to(self.device, torch.float32)

    def batches(self, Q, batch=SCORE_BATCH):
        for s in range(0, len(Q), batch):
            q = self.torch.from_numpy(np.ascontiguousarray(Q[s:s + batch], dtype=np.float32)).to(self.device)
            yield s, (q @ self.J.T).cpu().numpy()

    def top(self, Q, k):
        """The k jobs with the highest cosine for each row of Q, best first (no company cap)."""
        out = []
        for _, scores in self.batches(Q):
            part = np.argpartition(-scores, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1, kind="stable")
            out.append(np.take_along_axis(part, order, 1))
        return np.vstack(out)

    def free(self):
        del self.J
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def job_keys(jobs):
    """companies and postings exactly as Recommender.__post_init__ builds them."""
    companies = pd.factorize(jobs.company_key)[0]
    postings = pd.factorize(jobs.company_key + "|" + jobs.title.str.lower().str.strip())[0]
    return companies, postings


def objective(s):
    """The development objective of improve.py."""
    return s["family_p10"] + s["role_p10"] + 0.25 * s["level_match"]


def quick(judge, recs, facts):
    """Means of every measure except skill cover (which needs the descriptions)."""
    d = judge.details(recs, facts)
    return {m: round(float(np.nanmean(d[m])), 4) for m in MEASURES if m != "skill_cover"}


def full_measures(judge, recs_by_name, facts):
    """judge.details of every system, with one pass over the descriptions for skill cover."""
    wanted = np.unique(np.concatenate([np.concatenate(r) for r in recs_by_name.values()]))
    text = job_descriptions(wanted)
    return {n: judge.details(r, facts, text) for n, r in recs_by_name.items()}


def summarize(judge, recs, details):
    return {m: bootstrap(details[m]) for m in MEASURES} | judge.coverage(recs)


def by_site(details, sites):
    return {s: {m: bootstrap(details[m][sites == s]) for m in ("family_p10", "role_p10")}
            for s in np.unique(sites)}


def save_compare(name, recs, details, cv_ids, folder=COMPARE):
    """<folder>/<name>.npz: a system's top 10 on the test CVs and every per-CV measure (compare.py)."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{name}.npz", recs=np.array(recs, dtype=np.int64), cv_id=np.array(cv_ids, dtype=str),
             **{m: details[m] for m in MEASURES})


def rows_of(ids, wanted):
    index = {c: i for i, c in enumerate(ids)}
    return np.array([index[c] for c in wanted])


def title_channel(J_title, first_top):
    """A CV's JobBERT vector: the mean title vector of its first-stage best jobs, renormalised."""
    out = np.zeros((len(first_top), J_title.shape[1]), np.float32)
    for s in range(0, len(first_top), 256):
        rows = first_top[s:s + 256]
        out[s:s + 256] = J_title[rows.ravel()].astype(np.float32).reshape(len(rows), rows.shape[1], -1).mean(axis=1)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)


def jobbert_cvs(jobs):
    """The CV side of the JobBERT channel: each CV's PRF_DOCS best jobs by the first-stage cosine, then the mean of
    their JobBERT title vectors."""
    J_title = load("jobbert", jobs)[0]
    J, C, ids, _ = load(FIRST_STAGE, jobs)
    scorer = Scorer(J)
    top = scorer.top(C.astype(np.float32), PRF_DOCS)
    scorer.free()
    return title_channel(J_title, top), ids


# Commands.

def cmd_encode(args):
    """Each model's jobs (kept if already encoded, unless --force), then its CVs: MiniLM encodes the CV text,
    JobBERT builds the CV side from MiniLM's ranking (so minilm comes first)."""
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
